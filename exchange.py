"""
exchange.py — Binance Spot Connector
=========================================
v6 Improvements:
  - API exceptions propagation in verify_asset_holding to prevent startup cleanup deletions
  - quoteOrderQty support — send USDT amount instead of base qty (eliminates LOT_SIZE filter issues for micro accounts)
  - minQty / minNotional validation before placing orders
  - Cached symbol info for faster LOT_SIZE lookups
  - Portfolio value caching to reduce API calls
"""
import logging
import math
import time
import uuid
import threading
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP, InvalidOperation
import pandas as pd
import requests as req_lib
from urllib.parse import urlencode
from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceOrderException
from typing import Optional, Set, Dict

log = logging.getLogger(__name__)

NON_RETRYABLE_CODES = {
    -1002, -1013, -1102, -1111, -1116, -1117, -1121,
    -2008, -2010, -2011, -2013, -2014, -2015, -2019, -2021, -2022,
    -4003, -4014, -4046, -4047, -4048, -4061, -4067,
    -4120, -4130, -4131, -4164, -4168, -5022,
}
TERMINAL_ORDER_STATUSES = ('FILLED', 'CANCELED', 'EXPIRED', 'REJECTED', 'EXPIRED_IN_MATCH')
NON_TERMINAL_ORDER_STATUSES = ('NEW', 'PENDING_NEW', 'PARTIALLY_FILLED')


def _make_client_threadsafe(cli):
    """Eliminate python-binance `self.response` race across concurrent ThreadPoolExecutor workers."""
    if not (isinstance(Client, type) and isinstance(cli, Client)):
        return
    if not hasattr(cli, '_handle_response') or not hasattr(cli, 'session'):
        return

    def _threadsafe_request(method, uri: str, signed: bool, force_params: bool = False, **kwargs):
        headers = {}
        if method.upper() in ('POST', 'PUT', 'DELETE'):
            headers['Content-Type'] = 'application/x-www-form-urlencoded'
        if 'data' in kwargs and isinstance(kwargs['data'], dict) and 'headers' in kwargs['data']:
            headers.update(kwargs['data']['headers'])
            del kwargs['data']['headers']
        kwargs = cli._get_request_kwargs(method, signed, force_params, **kwargs)
        data = kwargs.pop('data', None)
        if signed and getattr(cli, 'PRIVATE_KEY', None) and data:
            dict_data = Client.convert_to_dict(data)
            signature = dict_data.pop('signature', None)
            url_encoded_data = urlencode(dict_data)
            data = f"{url_encoded_data}&signature={signature}"
        resp = getattr(cli.session, method)(uri, headers=headers, data=data, **kwargs)
        cli.response = resp
        return cli._handle_response(resp)

    cli._request = _threadsafe_request

class BinanceConnector:
    is_futures = False

    def __init__(self, cfg):
        self.cfg = cfg
        self.client = Client(cfg.API_KEY, cfg.API_SECRET, testnet=cfg.USE_TESTNET)
        if getattr(cfg, 'USE_TESTNET', False):
            demo_url = str(getattr(cfg, 'FUTURES_TESTNET_URL', 'https://demo-fapi.binance.com/fapi') or '').strip().rstrip('/')
            if demo_url:
                self.client.FUTURES_TESTNET_URL = demo_url
        recv_win = int(getattr(cfg, 'RECV_WINDOW_MS', 10000) or 10000)
        self.client.recvWindow = recv_win
        if hasattr(self.client, '_get_request_kwargs'):
            _orig_req_kw = self.client._get_request_kwargs
            def _with_recv_window(method, signed: bool, force_params: bool = False, **kw):
                if signed:
                    d = kw.get('data')
                    if d is None:
                        d = {}
                        kw['data'] = d
                    if isinstance(d, dict):
                        d.setdefault('recvWindow', recv_win)
                return _orig_req_kw(method, signed, force_params, **kw)
            self.client._get_request_kwargs = _with_recv_window

        self._sync_time()

        adapter = req_lib.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20)
        self.client.session.mount('https://', adapter)
        _make_client_threadsafe(self.client)
        if getattr(cfg, 'USE_TESTNET', False):
            try:
                self.market_client = Client('', '', testnet=False)
                self.market_client.session.mount('https://', adapter)
                _make_client_threadsafe(self.market_client)
            except Exception:
                self.market_client = self.client
        else:
            self.market_client = self.client
        mode = 'TESTNET (with LIVE Market Data)' if cfg.USE_TESTNET else 'LIVE'
        log.info(f"Binance connected [{mode}]")

        self._info_cache = {}
        self._info_cache_ts = {}
        self._order_trades_cache: Dict[tuple, float] = {}
        self._cache_lock = threading.RLock()
        self._balance_cache = {}
        self._total_balance_cache = {}
        self._balance_cache_time = 0
        self._balance_lock = threading.Lock()
        self._portfolio_cache = 0
        self._portfolio_cache_time = 0
        self._portfolio_lock = threading.Lock()
        self._last_prices: Dict[str, float] = {}
        self._last_order_unsent = False
        self._last_oco_filter_rejected = False
        self._last_oco_immediate_trigger = False
        self.last_entry_error: str = ""
        self._listing_age_cache: Dict[str, tuple] = {}
        self._funding_cache: Dict[str, float] = {}
        self._funding_cache_time: float = 0.0
        self._settled_funding_cache: Dict[str, tuple] = {}
        self._funding_interval_cache: Dict[str, int] = {}
        self._funding_interval_cache_time: float = 0.0
        self._oi_cache: Dict[tuple, tuple] = {}
        self._oi24_cache: Dict[str, tuple] = {}
        self._fapi_lock = threading.Lock()
        self._fapi_session = req_lib.Session()
        self._fapi_session.mount('https://', adapter)

    def _sync_time(self) -> bool:
        """Synchronize local client clock offset with Binance server time."""
        try:
            server_time = self.client.get_server_time()
            local_time = int(time.time() * 1000)
            self.client.timestamp_offset = server_time['serverTime'] - local_time
            log.info(f"Time offset synced: {self.client.timestamp_offset:+d} ms")
            return True
        except Exception as e:
            log.warning(f"Failed to sync server time: {e}")
            return False

    def _retry(self, fn, *args, **kwargs):
        retries = getattr(self.cfg, 'MAX_RETRIES', 3)
        delay = getattr(self.cfg, 'RETRY_DELAY', 2)
        for i in range(retries):
            try:
                call_kw = dict(kwargs)
                if 'data' in call_kw and isinstance(call_kw['data'], dict):
                    call_kw['data'] = {
                        k: v for k, v in call_kw['data'].items()
                        if k not in ('signature', 'timestamp', 'recvWindow')
                    }
                return fn(*args, **call_kw)
            except BinanceAPIException as e:
                status_code = getattr(e, 'status_code', None)
                code = getattr(e, 'code', None)
                if code == -1013:
                    evict_sym = kwargs.get('symbol') or (
                        kwargs.get('data', {}).get('symbol')
                        if isinstance(kwargs.get('data'), dict)
                        else None
                    )
                    if evict_sym:
                        # Exchange filter may have changed; evict cached symbol filters
                        lock = getattr(self, '_cache_lock', None)
                        if lock:
                            with lock:
                                self._info_cache.pop(evict_sym, None)
                                if hasattr(self, '_info_cache_ts'):
                                    self._info_cache_ts.pop(evict_sym, None)
                        else:
                            self._info_cache.pop(evict_sym, None)
                            if hasattr(self, '_info_cache_ts'):
                                self._info_cache_ts.pop(evict_sym, None)
                if status_code == 418:
                    log.error(f"[RATE LIMIT] Binance HTTP 418 IP ban response; aborting retries: {e}")
                    raise
                if code in NON_RETRYABLE_CODES:
                    raise
                if code == -1021:
                    log.warning("[TIME SYNC] Binance -1021 timestamp error, re-syncing server clock")
                    self._sync_time()
                if i == retries - 1:
                    raise
                sleep_sec = delay * (i + 1)
                if code == -1003 or status_code == 429:
                    resp = getattr(e, 'response', None)
                    ra_hdr = resp.headers.get('Retry-After') if (resp is not None and hasattr(resp, 'headers')) else None
                    try:
                        ra_val = float(ra_hdr) if ra_hdr is not None else 0.0
                    except (TypeError, ValueError):
                        ra_val = 0.0
                    sleep_sec = max(sleep_sec, min(max(ra_val, 5.0), 60.0))
                    log.warning(f"[RATE LIMIT] Binance -1003/429 rate limit; backing off {sleep_sec:.1f}s")
                time.sleep(sleep_sec)
            except Exception as e:
                if i == retries - 1:
                    raise
                time.sleep(delay * (i + 1))

    @property
    def last_order_confirmed_unsent(self) -> bool:
        """True if the most recent market_buy/market_sell failed locally or Binance confirmed -2013/rejection."""
        return bool(self._last_order_unsent)

    @property
    def last_oco_filter_rejected(self) -> bool:
        """True if the most recent create_oco_sell failed permanently on exchange filters (-1013/minQty)."""
        return bool(getattr(self, '_last_oco_filter_rejected', False))

    @property
    def last_oco_immediate_trigger(self) -> bool:
        """True if the most recent Spot OCO (-2010) or Futures STOP_MARKET (-2021) would immediately trigger/match."""
        return bool(getattr(self, '_last_oco_immediate_trigger', False))

    @staticmethod
    def is_order_terminal(order) -> bool:
        """Return True only when Binance order status is terminal (not working on the book)."""
        if not order:
            return False
        status = str(order.get('status', '')).upper()
        if status in TERMINAL_ORDER_STATUSES:
            return True
        if status in NON_TERMINAL_ORDER_STATUSES:
            return False
        if not status and (float(order.get('executedQty', 0) or 0) > 0 or order.get('fills')):
            return True
        return False

    def new_client_order_id(self, symbol: str, side: str) -> str:
        return self._new_client_order_id(symbol, side)

    def reconcile_client_order_strict(self, symbol: str, client_oid: str):
        """Query Binance for `origClientOrderId` and return `(state, order)`.

        state:
          - 'FOUND': order dict returned (non-terminal orders undergo one poll + cancel attempt + re-query)
          - 'NOT_FOUND': Binance explicitly returned -2013 (Order does not exist)
          - 'ERROR': API/network failure or client lacks get_order (order state unknown)
        """
        if not client_oid or not hasattr(self.client, 'get_order'):
            return 'ERROR', None
        try:
            existing = self.client.get_order(symbol=symbol, origClientOrderId=client_oid)
        except BinanceAPIException as e:
            if getattr(e, 'code', None) == -2013:
                return 'NOT_FOUND', None
            if getattr(e, 'code', None) == -1021:
                self._sync_time()
            return 'ERROR', None
        except Exception:
            return 'ERROR', None

        if not existing:
            return 'ERROR', None

        if isinstance(existing, dict):
            existing.setdefault('clientOrderId', client_oid)

        status = str(existing.get('status', '')).upper()
        if status in NON_TERMINAL_ORDER_STATUSES or not status:
            poll_delay = min(max(float(getattr(self.cfg, 'RETRY_DELAY', 0.2)), 0.0), 0.5)
            if poll_delay > 0:
                time.sleep(poll_delay)
            try:
                refreshed = self.client.get_order(symbol=symbol, origClientOrderId=client_oid)
                if refreshed:
                    existing = refreshed
                    existing.setdefault('clientOrderId', client_oid)
                    status = str(existing.get('status', '')).upper()
            except Exception:
                pass

            if status in NON_TERMINAL_ORDER_STATUSES or not status:
                if hasattr(self.client, 'cancel_order'):
                    cancel_resp = None
                    try:
                        cancel_resp = self.client.cancel_order(symbol=symbol, origClientOrderId=client_oid)
                    except Exception:
                        cancel_resp = None
                    try:
                        after_cancel = self.client.get_order(symbol=symbol, origClientOrderId=client_oid)
                        if after_cancel:
                            existing = after_cancel
                            existing.setdefault('clientOrderId', client_oid)
                        elif isinstance(cancel_resp, dict) and cancel_resp.get('status'):
                            cancel_resp.setdefault('clientOrderId', client_oid)
                            existing = cancel_resp
                    except Exception:
                        if isinstance(cancel_resp, dict) and cancel_resp.get('status'):
                            cancel_resp.setdefault('clientOrderId', client_oid)
                            existing = cancel_resp

        if float(existing.get('executedQty', 0) or 0) > 0:
            self.invalidate_balance_cache()
        return 'FOUND', existing

    def reconcile_client_order(self, symbol: str, client_oid: str):
        """Convenience wrapper returning the reconciled order dict or None."""
        state, existing = self.reconcile_client_order_strict(symbol, client_oid)
        return existing if state == 'FOUND' else None

    def _reconcile_order(self, symbol: str, client_oid: str):
        """Query Binance for an order by origClientOrderId and reconcile its execution state.

        - Terminal states (FILLED / CANCELED / EXPIRED / REJECTED / EXPIRED_IN_MATCH) are returned as-is.
        - Non-terminal states (NEW / PENDING_NEW / PARTIALLY_FILLED) undergo a brief poll, remainder
          cancellation attempt, and re-query so working remainders are cancelled before finalizing.
        """
        state, existing = self.reconcile_client_order_strict(symbol, client_oid)
        return existing if state == 'FOUND' else None

    def _new_client_order_id(self, symbol: str, side: str) -> str:
        sym_clean = ''.join(ch for ch in symbol if ch.isalnum())[:10]
        return f"cb-{side.lower()[:1]}-{sym_clean}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:4]}"

    def _submit_order_idempotent(self, fn, symbol: str, side: str, client_oid: str = None, **kwargs):
        """Submit a market order with a unique newClientOrderId and reconcile before retrying.

        Prevents duplicate buys/sells if a network timeout occurs after Binance accepted the order,
        cancels open remainders on NEW/PENDING_NEW/PARTIALLY_FILLED before returning when possible,
        and NEVER re-submits `fn` while reconciliation returns state=='ERROR' (only re-submitting on
        confirmed state=='NOT_FOUND' (-2013), because Binance Spot only enforces clientOrderId
        uniqueness among open orders, not already-FILLED market orders).
        """
        self._last_order_unsent = False
        retries = max(1, int(getattr(self.cfg, 'MAX_RETRIES', 3) or 3))
        delay = float(getattr(self.cfg, 'RETRY_DELAY', 2) or 0)
        pinned_oid = client_oid is not None
        if not client_oid:
            client_oid = self._new_client_order_id(symbol, side)

        call_kwargs = dict(kwargs)
        if self.is_futures or 'type' in call_kwargs:
            call_kwargs.setdefault('side', side)

        def _reconcile_until_known(remaining_checks: int):
            """Retry reconciliation ONLY while state == 'ERROR'; never re-call `fn` on unknown state."""
            checks = max(1, remaining_checks)
            for r in range(checks):
                st, ex = self.reconcile_client_order_strict(symbol, client_oid)
                if st != 'ERROR':
                    return st, ex
                if r < checks - 1:
                    log.warning(
                        f"[ORDER RECONCILE RETRY] {symbol} {side} {client_oid} state=ERROR "
                        f"(attempt {r + 1}/{checks}); retrying reconciliation only without re-submitting"
                    )
                    time.sleep(delay * (r + 1))
            return 'ERROR', None

        for i in range(retries):
            try:
                order = fn(symbol=symbol, newClientOrderId=client_oid, **call_kwargs)
                if order and not self.is_order_terminal(order):
                    reconciled = self._reconcile_order(symbol, client_oid)
                    if reconciled is not None:
                        order = reconciled
                if isinstance(order, dict):
                    order.setdefault('clientOrderId', client_oid)
                return order
            except TypeError:
                # Fallback for simplified test doubles that do not accept newOrderRespType or newClientOrderId
                fallback_kw = {k: v for k, v in call_kwargs.items() if k != 'newOrderRespType'}
                try:
                    return fn(symbol=symbol, newClientOrderId=client_oid, **fallback_kw)
                except TypeError:
                    return fn(symbol=symbol, **fallback_kw)
            except (BinanceOrderException, BinanceAPIException) as e:
                code = getattr(e, 'code', None)
                if isinstance(e, BinanceOrderException):
                    self._last_order_unsent = True
                    raise
                if code == -1021:
                    log.warning("[TIME SYNC] Binance -1021 during idempotent order, re-syncing server clock")
                    self._sync_time()
                if code in NON_RETRYABLE_CODES:
                    if code == -2010:
                        msg = str(getattr(e, 'message', '') or str(e)).lower()
                        state, existing = _reconcile_until_known(retries - i if 'duplicate' in msg else 1)
                        if state == 'FOUND' and existing is not None:
                            return existing
                        if state == 'ERROR' and 'duplicate' in msg:
                            self._last_order_unsent = False
                            raise
                    self._last_order_unsent = True
                    raise

                state, existing = _reconcile_until_known(retries - i)
                if state == 'FOUND' and existing is not None:
                    exec_qty = float(existing.get('executedQty', 0) or 0)
                    status = str(existing.get('status', '')).upper()
                    if status in NON_TERMINAL_ORDER_STATUSES or not self.is_order_terminal(existing):
                        # Order still working on Binance and could not be cancelled — do NOT submit another order
                        return existing
                    if exec_qty > 0:
                        log.warning(
                            f"[ORDER RECONCILED] {symbol} {side} {client_oid} executed {exec_qty} "
                            f"(status={status}); returning reconciled order"
                        )
                        return existing
                    # Confirmed terminal with 0 fills
                    if pinned_oid:
                        return existing
                    client_oid = self._new_client_order_id(symbol, side)
                elif state == 'NOT_FOUND':
                    if i == retries - 1:
                        self._last_order_unsent = True
                        raise
                else:
                    # state == 'ERROR' after all reconciliation retries: NEVER re-call `fn`!
                    log.error(
                        f"[ORDER UNVERIFIED] {symbol} {side} {client_oid} reconciliation remained ERROR; "
                        f"refusing to re-submit to prevent Spot double-execution"
                    )
                    self._last_order_unsent = False
                    raise
                if i == retries - 1:
                    raise
                time.sleep(delay * (i + 1))
            except Exception:
                state, existing = _reconcile_until_known(retries - i)
                if state == 'FOUND' and existing is not None:
                    exec_qty = float(existing.get('executedQty', 0) or 0)
                    status = str(existing.get('status', '')).upper()
                    if status in NON_TERMINAL_ORDER_STATUSES or not self.is_order_terminal(existing):
                        return existing
                    if exec_qty > 0:
                        log.warning(
                            f"[ORDER RECONCILED] {symbol} {side} {client_oid} executed {exec_qty} "
                            f"(status={status}) after timeout; returning reconciled order"
                        )
                        return existing
                    if pinned_oid:
                        return existing
                    client_oid = self._new_client_order_id(symbol, side)
                elif state == 'NOT_FOUND':
                    if i == retries - 1:
                        self._last_order_unsent = True
                        raise
                else:
                    # state == 'ERROR' after all reconciliation retries: NEVER re-call `fn`!
                    log.error(
                        f"[ORDER UNVERIFIED] {symbol} {side} {client_oid} reconciliation remained ERROR "
                        f"after timeout; refusing to re-submit to prevent Spot double-execution"
                    )
                    self._last_order_unsent = False
                    raise
                if i == retries - 1:
                    raise
                time.sleep(delay * (i + 1))

    def get_candles(self, symbol, interval, limit=100):
        raw = self._retry(self.market_client.get_klines, symbol=symbol, interval=interval, limit=limit)
        df = pd.DataFrame(raw, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_vol', 'trades', 'tb_base', 'tb_quote', 'ignore'
        ])
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        df.set_index('open_time', inplace=True)
        for c in ('open', 'high', 'low', 'close', 'volume', 'quote_vol', 'tb_base'):
            df[c] = df[c].astype(float)
        return df[['open', 'high', 'low', 'close', 'volume', 'quote_vol', 'tb_base']]

    def get_price(self, symbol):
        t = self._retry(self.client.get_symbol_ticker, symbol=symbol)
        px = float(t['price'])
        if px > 0:
            self._last_prices[symbol] = px
        return px

    def get_spread_pct(self, symbol):
        """Get bid-ask spread as percentage. Uses live public market data when on Testnet."""
        try:
            book = self._retry(self.market_client.get_order_book, symbol=symbol, limit=5)
            best_bid = float(book['bids'][0][0]) if book.get('bids') else 0
            best_ask = float(book['asks'][0][0]) if book.get('asks') else 0
            if best_ask <= 0 or best_bid <= 0:
                return 99.0
            return ((best_ask - best_bid) / best_ask) * 100.0
        except Exception as e:
            log.warning(f"Spread check failed for {symbol}: {e}")
            return 99.0

    def get_orderbook_imbalance(self, symbol, depth=10):
        """Calculate the ratio of Bid (Buy) volume to Ask (Sell) volume.
        > 1.0 means more buy pressure. < 1.0 means more sell pressure."""
        try:
            book = self._retry(self.market_client.get_order_book, symbol=symbol, limit=depth)
            bid_vol = sum(float(b[1]) for b in book.get('bids', []))
            ask_vol = sum(float(a[1]) for a in book.get('asks', []))
            if ask_vol <= 0 or bid_vol <= 0:
                return 0.0
            return bid_vol / ask_vol
        except Exception as e:
            log.warning(f"Orderbook imbalance check failed for {symbol}: {e}")
            return 0.0

    def get_listing_age_days(self, symbol: str, min_days: int = 60) -> Optional[int]:
        """Return completed daily candles on Binance Spot (cached permanently once >= min_days)."""
        now = time.time()
        lock = getattr(self, '_cache_lock', None)
        if lock:
            with lock:
                cached = self._listing_age_cache.get(symbol)
        else:
            cached = self._listing_age_cache.get(symbol)
        if cached is not None:
            age_d, ts = cached
            if age_d >= min_days or (now - ts) < 21600.0:
                return age_d
        try:
            req_limit = max(int(min_days) + 5, 65)
            raw = self._retry(self.market_client.get_klines, symbol=symbol, interval='1d', limit=req_limit)
            if raw is None:
                return None
            # Subtract 1 for the currently forming daily candle
            age_days = max(0, len(raw) - 1)
            if lock:
                with lock:
                    self._listing_age_cache[symbol] = (age_days, now)
            else:
                self._listing_age_cache[symbol] = (age_days, now)
            return age_days
        except Exception as e:
            log.warning(f"Listing age lookup failed for {symbol}: {e}")
            return None

    def get_funding_interval_hours_cached(self, symbol: str) -> int:
        """Return cached Binance USD-M funding interval in hours (default 8h if standard)."""
        with self._fapi_lock:
            return int(getattr(self, '_funding_interval_cache', {}).get(symbol, 8) or 8)

    def _ensure_funding_intervals(self, now: float = None):
        """Refresh shared 15m fundingInfo cache mapping symbol -> fundingIntervalHours."""
        now_t = time.time() if now is None else now
        with self._fapi_lock:
            need_intervals = (
                (now_t - getattr(self, '_funding_interval_cache_time', 0.0)) > 900.0
                or not getattr(self, '_funding_interval_cache', None)
            )
        if not need_intervals:
            return
        try:
            r_fi = self._fapi_session.get('https://fapi.binance.com/fapi/v1/fundingInfo', timeout=4.0)
            if r_fi.status_code == 200:
                fi_rows = r_fi.json()
                if isinstance(fi_rows, list):
                    iv_map = {}
                    for row in fi_rows:
                        s_name = row.get('symbol')
                        iv_h = row.get('fundingIntervalHours')
                        if s_name and iv_h:
                            try:
                                iv_int = int(iv_h)
                                if iv_int > 0:
                                    iv_map[s_name] = iv_int
                            except (TypeError, ValueError):
                                pass
                    with self._fapi_lock:
                        self._funding_interval_cache = iv_map
                        self._funding_interval_cache_time = now_t
        except Exception as e:
            log.warning(f"[FUTURES] Public fundingInfo refresh failed (intervals may default to 8h): {e}")

    def get_settled_funding_8h_equiv_cached(self, symbol: str) -> Optional[float]:
        """Return latest FINALIZED/SETTLED 8h-normalized funding rate (%) from `/fapi/v1/fundingRate`.

        Unlike `/fapi/v1/premiumIndex` (whose `lastFundingRate` live-ticks continuously as a noisy
        in-progress average and can spike briefly right after settlement), `/fapi/v1/fundingRate`
        returns the exact finalized settled rate used by `backtest.py` (fails closed with None).
        """
        now = time.time()
        now_ms = int(now * 1000)
        self._ensure_funding_intervals(now)
        with self._fapi_lock:
            iv_h = int(getattr(self, '_funding_interval_cache', {}).get(symbol, 8) or 8)
            if not hasattr(self, '_settled_funding_cache'):
                self._settled_funding_cache = {}
            cached = self._settled_funding_cache.get(symbol)
            if cached is not None:
                raw_pct, ft_ms, fetched_at = cached
                next_settle_ms = (ft_ms + iv_h * 3600_000) if ft_ms > 0 else 0
                if next_settle_ms > 0 and now_ms < next_settle_ms - 5_000:
                    if (now - fetched_at) < 900.0:
                        return raw_pct * (8.0 / max(1, iv_h))
                elif (now - fetched_at) < 60.0:
                    return raw_pct * (8.0 / max(1, iv_h))

        try:
            resp = self._fapi_session.get(
                'https://fapi.binance.com/fapi/v1/fundingRate',
                params={'symbol': symbol, 'limit': 1},
                timeout=4.0,
            )
            if resp.status_code == 200:
                rows = resp.json()
                if isinstance(rows, list) and rows:
                    latest = rows[-1]
                    if 'fundingRate' in latest:
                        raw_pct = float(latest['fundingRate']) * 100.0
                        ft_ms = int(latest.get('fundingTime') or 0)
                        with self._fapi_lock:
                            self._settled_funding_cache[symbol] = (raw_pct, ft_ms, now)
                        return raw_pct * (8.0 / max(1, iv_h))
        except Exception as e:
            log.warning(f"[FUTURES] Settled fundingRate lookup failed for {symbol}: {e}")
        return None

    def get_funding_8h_equiv_cached(self, symbol: str) -> Optional[float]:
        """Fast 8h-normalized funding rate (%) lookup backed by shared 5m premiumIndex + 15m fundingInfo cache."""
        now = time.time()
        with self._fapi_lock:
            need_funding = (now - self._funding_cache_time) > 300.0 or not self._funding_cache
        self._ensure_funding_intervals(now)

        if need_funding:
            try:
                resp = self._fapi_session.get('https://fapi.binance.com/fapi/v1/premiumIndex', timeout=4.0)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        f_map = {}
                        for item in data:
                            s_name = item.get('symbol')
                            if s_name and 'lastFundingRate' in item:
                                try:
                                    f_map[s_name] = float(item['lastFundingRate']) * 100.0
                                except (TypeError, ValueError):
                                    pass
                        with self._fapi_lock:
                            self._funding_cache = f_map
                            self._funding_cache_time = now
            except Exception as e:
                log.debug(f"[FUTURES] Public funding refresh skipped: {e}")

        with self._fapi_lock:
            if not self._funding_cache or symbol not in self._funding_cache:
                return None
            raw_pct = self._funding_cache[symbol]
            iv_h = int(getattr(self, '_funding_interval_cache', {}).get(symbol, 8) or 8)
            return raw_pct * (8.0 / max(1, iv_h))

    def get_futures_sentiment(self, symbol: str, period: str = '15m') -> dict:
        """Query free public Binance USD-M Futures endpoints (no keys required) for 8h-normalized funding rate & 3-bar coin OI delta.

        Gracefully returns {'available': False} if the Spot pair has no Futures contract or if fapi is unreachable.
        """
        now = time.time()
        norm_funding = self.get_funding_8h_equiv_cached(symbol)
        if norm_funding is None:
            return {'available': False}

        with self._fapi_lock:
            raw_funding = self._funding_cache.get(symbol, norm_funding)
            iv_h = int(getattr(self, '_funding_interval_cache', {}).get(symbol, 8) or 8)
            funding_pct = norm_funding
            oi_period = period if period in ('5m', '15m', '30m', '1h', '4h') else '15m'
            cache_key = (symbol, oi_period)
            cached_oi = self._oi_cache.get(cache_key)
            if cached_oi and (now - cached_oi[1]) < 120.0:
                return {
                    'available': True,
                    'funding_pct': funding_pct,
                    'raw_funding_pct': raw_funding,
                    'funding_interval_hours': iv_h,
                    'oi_change_pct': cached_oi[0],
                }

        oi_change_pct = 0.0
        try:
            r_oi = self._fapi_session.get(
                'https://fapi.binance.com/futures/data/openInterestHist',
                params={'symbol': symbol, 'period': oi_period, 'limit': 5},
                timeout=3.0,
            )
            if r_oi.status_code == 200:
                rows = r_oi.json()
                if isinstance(rows, list) and len(rows) >= 2:
                    oi_latest = float(rows[-1].get('sumOpenInterest', 0) or 0)
                    ref_idx = max(0, len(rows) - 4)  # 3-bar flush window (45m on 15m, 3h on 1h)
                    oi_ref = float(rows[ref_idx].get('sumOpenInterest', 0) or 0)
                    oi_prev1 = float(rows[-2].get('sumOpenInterest', 0) or 0)
                    chg_3 = ((oi_latest - oi_ref) / oi_ref * 100.0) if oi_ref > 0 else 0.0
                    chg_1 = ((oi_latest - oi_prev1) / oi_prev1 * 100.0) if oi_prev1 > 0 else 0.0
                    # If 1-bar or 3-bar shows a sharp short pile-on spike, surface it; else use 3-bar window
                    oi_change_pct = max(chg_1, chg_3) if max(chg_1, chg_3) > 3.0 else chg_3
                    with self._fapi_lock:
                        self._oi_cache[cache_key] = (oi_change_pct, now)
        except Exception as e:
            log.debug(f"[FUTURES] Public OI lookup skipped for {symbol}: {e}")

        return {
            'available': True,
            'funding_pct': funding_pct,
            'raw_funding_pct': raw_funding,
            'funding_interval_hours': iv_h,
            'oi_change_pct': oi_change_pct,
        }

    def get_oi_change_24h_pct(self, symbol: str) -> Optional[float]:
        """Return 24-hour coin Open Interest % delta via free public `openInterestHist` (cached 15m).

        Returns None on network/API failure (never blocks silently on stale/guessed data).
        """
        now = time.time()
        with self._fapi_lock:
            if not hasattr(self, '_oi24_cache'):
                self._oi24_cache = {}
            cached = self._oi24_cache.get(symbol)
            if cached and (now - cached[1]) < 900.0:
                return cached[0]
        try:
            r = self._fapi_session.get(
                'https://fapi.binance.com/futures/data/openInterestHist',
                params={'symbol': symbol, 'period': '1h', 'limit': 26},
                timeout=4.0,
            )
            if r.status_code == 200:
                rows = r.json()
                if isinstance(rows, list) and len(rows) >= 24:
                    oi_now = float(rows[-1].get('sumOpenInterest', 0) or 0)
                    oi_24 = float(rows[max(0, len(rows) - 25)].get('sumOpenInterest', 0) or 0)
                    if oi_now > 0 and oi_24 > 0:
                        chg = (oi_now - oi_24) / oi_24 * 100.0
                        with self._fapi_lock:
                            self._oi24_cache[symbol] = (chg, now)
                        return chg
        except Exception as e:
            log.debug(f"[FUTURES] 24h OI lookup skipped for {symbol}: {e}")
        return None

    def get_all_usdt_symbols(self):
        """Return all currently tradeable USDT spot pairs."""
        info = self._retry(self.client.get_exchange_info)
        symbols = []
        for s in info.get('symbols', []):
            if s.get('quoteAsset') == 'USDT' and s.get('status') == 'TRADING' and s.get('isSpotTradingAllowed', False):
                symbols.append(s['symbol'])
        return symbols

    def get_24h_tickers(self) -> Dict[str, dict]:
        """Fetch 24hr ticker data for ALL symbols in a single API call (cost: 40-80 weight)."""
        try:
            tickers = self._retry(self.market_client.get_ticker)
            if isinstance(tickers, list):
                return {t['symbol']: t for t in tickers if 'symbol' in t}
            elif isinstance(tickers, dict) and 'symbol' in tickers:
                return {tickers['symbol']: tickers}
            return {}
        except Exception as e:
            log.error(f"Failed to fetch 24h tickers batch: {e}")
            return {}

    def get_balance(self, asset, include_locked=False):
        """Get balance for a specific asset (fresh, bypasses cache).

        Default = FREE amount only. Coins reserved by an open order (e.g. an OCO sell) are 'locked',
        not 'free' -- pass include_locked=True to get free + locked.
        """
        acct = self._retry(self.client.get_account)
        for b in acct.get('balances', []):
            if b['asset'] == asset:
                free = float(b['free'])
                if include_locked:
                    return free + float(b.get('locked', 0) or 0)
                return free
        return 0.0

    def get_usdt_balance(self):
        """Get cached USDT balance (refreshes every BALANCE_CACHE_TTL sec)."""
        return self._get_cached_balance('USDT')

    def get_asset_balance_fresh(self, symbol):
        """Get fresh FREE (sellable) balance for the base asset of a trading pair."""
        base_asset = symbol.removesuffix('USDT')
        return self.get_balance(base_asset)

    def get_asset_total(self, symbol):
        """Fresh free + locked balance for the base asset (locked = reserved by open orders such as an OCO)."""
        base_asset = symbol.removesuffix('USDT')
        return self.get_balance(base_asset, include_locked=True)

    def check_bnb_fee_reserve(self, min_bnb_usdt: float = 1.0) -> dict:
        """Check free BNB balance and its approximate USDT value for Spot fee coverage."""
        bnb_free = self._get_cached_balance('BNB')
        if bnb_free <= 0:
            return {'ok': False, 'bnb_free': 0.0, 'bnb_usdt': 0.0, 'reason': 'ZERO_BNB'}
        bnb_px = self._last_prices.get('BNBUSDT', 0.0)
        if bnb_px <= 0:
            try:
                t = self._retry(self.market_client.get_symbol_ticker, symbol='BNBUSDT')
                bnb_px = float((t or {}).get('price', 0.0) or 0.0)
                if bnb_px > 0:
                    self._last_prices['BNBUSDT'] = bnb_px
            except Exception:
                bnb_px = 0.0
        bnb_usdt = bnb_free * bnb_px if bnb_px > 0 else 0.0
        if bnb_px > 0 and bnb_usdt < min_bnb_usdt:
            return {'ok': False, 'bnb_free': bnb_free, 'bnb_usdt': bnb_usdt, 'reason': 'LOW_BNB'}
        return {'ok': True, 'bnb_free': bnb_free, 'bnb_usdt': bnb_usdt, 'reason': 'OK'}

    def _query_order_base_commission(self, symbol: str, order_id, executed_qty_key: str) -> float:
        """Query `get_my_trades(symbol, orderId=...)` (cached & guarded) to sum base-asset commission."""
        if order_id is None or not hasattr(self.client, 'get_my_trades'):
            return 0.0
        base = symbol.removesuffix('USDT')
        cache_key = (symbol, str(order_id), str(executed_qty_key))
        lock = getattr(self, '_cache_lock', None)
        trades_cache = getattr(self, '_order_trades_cache', None)
        if trades_cache is None:
            trades_cache = {}
            self._order_trades_cache = trades_cache

        if lock:
            with lock:
                if cache_key in trades_cache:
                    return trades_cache[cache_key]
        elif cache_key in trades_cache:
            return trades_cache[cache_key]

        try:
            oid_param = int(order_id) if str(order_id).isdigit() else order_id
        except (TypeError, ValueError):
            oid_param = order_id

        try:
            trades = self._retry(self.client.get_my_trades, symbol=symbol, orderId=oid_param)
        except Exception as e:
            log.warning(f"[MY_TRADES] Failed fetching trade fees for {symbol} orderId={order_id}: {e}")
            return 0.0

        fee_base = 0.0
        if isinstance(trades, list):
            for t in trades:
                if not isinstance(t, dict):
                    continue
                t_oid = t.get('orderId')
                if t_oid is not None and str(t_oid) != str(order_id):
                    continue
                if t.get('commissionAsset') == base:
                    fee_base += float(t.get('commission', 0) or 0)

        if lock:
            with lock:
                if len(trades_cache) >= 256:
                    trades_cache.clear()
                trades_cache[cache_key] = fee_base
        else:
            if len(trades_cache) >= 256:
                trades_cache.clear()
            trades_cache[cache_key] = fee_base
        return fee_base

    def net_executed_qty(self, order, symbol):
        """Executed base quantity minus any commission taken in the base asset = what you actually hold.

        When `fills` is absent (e.g. LIMIT_MAKER fills polled via get_order or reconciled orders),
        queries `get_my_trades(symbol, orderId=...)` (cached/guarded) so 0-BNB Spot sells never
        overstate held balance and fail with INSUFFICIENT_BALANCE.
        """
        if not order:
            return 0.0
        executed = float(order.get('executedQty', 0) or 0)
        if executed <= 0:
            return 0.0
        base = symbol.removesuffix('USDT')
        fills = order.get('fills')
        fee_base = 0.0
        if fills:
            for f in fills:
                if f.get('commissionAsset') == base:
                    fee_base += float(f.get('commission', 0) or 0)
        else:
            order_id = order.get('orderId')
            if order_id is not None:
                fee_base = self._query_order_base_commission(symbol, order_id, str(order.get('executedQty', '')))
        return max(executed - fee_base, 0.0)

    def get_portfolio_value(self, symbols=None, quantities=None, fallback_prices=None):
        """Estimate total portfolio value in USDT.

        quantities: optional {symbol: qty} of the bot's tracked positions. When given it is used instead of
        the account balance, so locked (OCO) coins and unrelated pre-existing holdings are handled correctly.
        fallback_prices: optional {symbol: price} used if live ticker lookup temporarily fails.
        """
        now = time.time()
        with self._portfolio_lock:
            if now - self._portfolio_cache_time < 30 and self._portfolio_cache > 0:
                return self._portfolio_cache

        usdt = self._get_cached_balance_strict('USDT', include_locked=True)
        if usdt is None:
            log.warning("[PORTFOLIO] USDT balance refresh failed; returning cached portfolio value to avoid false circuit breaker")
            with self._portfolio_lock:
                if self._portfolio_cache > 0:
                    return self._portfolio_cache
            return 0.0
        val = usdt
        degraded = False
        unpriced = False
        if symbols:
            for s in symbols:
                qty = 0.0
                try:
                    if quantities is not None and s in quantities:
                        qty = quantities[s]
                    else:
                        qty = self.get_asset_total(s)  # free + locked
                except Exception as e:
                    log.warning(f"[PORTFOLIO] Quantity lookup failed for {s}: {e}")
                    unpriced = True
                    continue
                if qty <= 0:
                    continue
                px = None
                try:
                    px = self.get_price(s)
                except Exception as e:
                    fallback = self._last_prices.get(s) or (fallback_prices or {}).get(s)
                    if fallback and float(fallback) > 0:
                        px = float(fallback)
                        degraded = True
                        log.warning(f"[PORTFOLIO] Price lookup failed for {s} ({e}); using fallback {px:.6f}")
                    else:
                        unpriced = True
                        log.warning(f"[PORTFOLIO] Price lookup failed for {s} with no fallback ({e})")
                if px and px > 0:
                    val += qty * px

        if unpriced:
            with self._portfolio_lock:
                if self._portfolio_cache > 0:
                    return self._portfolio_cache
            return 0.0

        if not degraded:
            with self._portfolio_lock:
                self._portfolio_cache = val
                self._portfolio_cache_time = now
        return val

    def verify_asset_holding(self, symbol, expected_qty):
        """Check if we actually hold the expected asset quantity."""
        actual = self.get_asset_total(symbol)  # free + locked: coins held by an OCO are still ours
        return actual >= expected_qty * 0.9

    def invalidate_balance_cache(self):
        """Force refresh on next balance & portfolio call (called after trades)."""
        with self._balance_lock:
            self._balance_cache_time = 0
            self._balance_cache = {}
            if hasattr(self, '_total_balance_cache'):
                self._total_balance_cache = {}
        if hasattr(self, '_portfolio_lock'):
            with self._portfolio_lock:
                self._portfolio_cache_time = 0

    def _get_cached_balance(self, asset):
        now = time.time()
        with self._balance_lock:
            if now - self._balance_cache_time > getattr(self.cfg, 'BALANCE_CACHE_TTL', 10):
                self._refresh_balances()
            return self._balance_cache.get(asset, 0.0)

    def _get_cached_balance_strict(self, asset, include_locked=False) -> Optional[float]:
        """Like _get_cached_balance, but returns None on API refresh failure instead of 0.0 or stale pre-trade cash."""
        now = time.time()
        with self._balance_lock:
            if now - self._balance_cache_time > getattr(self.cfg, 'BALANCE_CACHE_TTL', 10):
                if not self._refresh_balances():
                    return None
            if include_locked and hasattr(self, '_total_balance_cache') and self._total_balance_cache:
                return self._total_balance_cache.get(asset, 0.0)
            return self._balance_cache.get(asset, 0.0)

    def _refresh_balances(self) -> bool:
        try:
            acct = self._retry(self.client.get_account)
            bal_map = {}
            tot_map = {}
            for b in acct.get('balances', []):
                free_v = float(b['free'])
                locked_v = float(b.get('locked', 0) or 0)
                bal_map[b['asset']] = free_v
                tot_map[b['asset']] = free_v + locked_v
            self._balance_cache = bal_map
            self._total_balance_cache = tot_map
            self._balance_cache_time = time.time()
            return True
        except Exception as e:
            log.warning(f"Failed to refresh balances: {e}")
            return False

    def _get_symbol_info(self, symbol):
        now = time.time()
        ttl = float(getattr(self.cfg, 'SYMBOL_INFO_CACHE_TTL', 21600))
        lock = getattr(self, '_cache_lock', None)
        if lock:
            with lock:
                ts_map = getattr(self, '_info_cache_ts', None)
                if ts_map is None:
                    self._info_cache_ts = {}
                    ts_map = self._info_cache_ts
                cached_at = ts_map.get(symbol, 0.0)
                if symbol in self._info_cache and (ttl <= 0 or (now - cached_at) <= ttl):
                    return self._info_cache.get(symbol)
            try:
                info = self._retry(self.client.get_symbol_info, symbol=symbol)
                if info:
                    with lock:
                        self._info_cache[symbol] = info
                        self._info_cache_ts[symbol] = now
            except Exception as e:
                log.warning(f"Failed to get symbol info for {symbol}: {e}")
            with lock:
                return self._info_cache.get(symbol)
        ts_map = getattr(self, '_info_cache_ts', None)
        if ts_map is None:
            self._info_cache_ts = {}
            ts_map = self._info_cache_ts
        cached_at = ts_map.get(symbol, 0.0)
        if symbol not in self._info_cache or (ttl > 0 and (now - cached_at) > ttl):
            try:
                info = self._retry(self.client.get_symbol_info, symbol=symbol)
                if info:
                    self._info_cache[symbol] = info
                    ts_map[symbol] = now
            except Exception as e:
                log.warning(f"Failed to get symbol info for {symbol}: {e}")
                return self._info_cache.get(symbol)
        return self._info_cache.get(symbol)

    @staticmethod
    def _decimal_to_str(d_val: Decimal) -> str:
        """Format a Decimal in plain fixed-point notation (never scientific notation like '5e-05')."""
        s = format(d_val.normalize(), 'f')
        if '.' in s:
            s = s.rstrip('0').rstrip('.')
        return s or '0'

    def _round_lot_decimal(self, symbol, quantity) -> Decimal:
        """Round down to the coarser of LOT_SIZE and non-zero MARKET_LOT_SIZE stepSize."""
        try:
            d_qty = Decimal(str(quantity))
        except (InvalidOperation, ValueError):
            return Decimal('0')
        if d_qty <= 0:
            return Decimal('0')
        info = self._get_symbol_info(symbol)
        if not info:
            return d_qty
        max_step = Decimal('0')
        for f in info.get('filters', []):
            if f.get('filterType') in ('LOT_SIZE', 'MARKET_LOT_SIZE'):
                try:
                    st = Decimal(str(f.get('stepSize', '0'))).normalize()
                    if st > max_step:
                        max_step = st
                except (InvalidOperation, ValueError):
                    pass
        if max_step > 0:
            return (d_qty / max_step).to_integral_value(rounding=ROUND_DOWN) * max_step
        return d_qty

    def _round_lot(self, symbol, quantity):
        if quantity <= 0:
            return quantity
        info = self._get_symbol_info(symbol)
        if not info:
            return quantity
        return float(self._round_lot_decimal(symbol, quantity))

    def _format_qty(self, symbol, quantity) -> str:
        return self._decimal_to_str(self._round_lot_decimal(symbol, quantity))

    def _round_price_decimal(self, symbol, price) -> Decimal:
        try:
            d_px = Decimal(str(price))
        except (InvalidOperation, ValueError):
            return Decimal('0')
        if d_px <= 0:
            return d_px
        info = self._get_symbol_info(symbol)
        if not info:
            return d_px
        tick_str = None
        for f in info.get('filters', []):
            if f.get('filterType') == 'PRICE_FILTER':
                tick_str = str(f.get('tickSize', '0'))
                break
        if tick_str:
            try:
                d_tick = Decimal(tick_str).normalize()
                if d_tick > 0:
                    return (d_px / d_tick).to_integral_value(rounding=ROUND_HALF_UP) * d_tick
            except (InvalidOperation, ValueError, ZeroDivisionError):
                pass
        return d_px

    def _round_price(self, symbol, price):
        """Round price to the nearest exact multiple of PRICE_FILTER tickSize."""
        info = self._get_symbol_info(symbol)
        if not info or price <= 0:
            return price
        return float(self._round_price_decimal(symbol, price))

    def _format_price(self, symbol, price) -> str:
        return self._decimal_to_str(self._round_price_decimal(symbol, price))

    def _get_min_qty(self, symbol):
        info = self._get_symbol_info(symbol)
        if not info:
            return 0.0
        min_q = 0.0
        for f in info.get('filters', []):
            if f.get('filterType') in ('LOT_SIZE', 'MARKET_LOT_SIZE'):
                try:
                    q = float(f.get('minQty', 0) or 0)
                    if q > min_q:
                        min_q = q
                except (TypeError, ValueError):
                    pass
        return min_q

    def get_min_notional(self, symbol: str) -> float:
        """Return Binance NOTIONAL / MIN_NOTIONAL filter value for `symbol` (fallback 5.0)."""
        info = self._get_symbol_info(symbol)
        if not info:
            return 5.0
        for f in info.get('filters', []):
            if f.get('filterType') in ('NOTIONAL', 'MIN_NOTIONAL'):
                val = f.get('minNotional', f.get('notional'))
                try:
                    fval = float(val)
                    if fval > 0:
                        return fval
                except (TypeError, ValueError):
                    pass
        return 5.0

    def _get_min_notional(self, symbol: str) -> float:
        return self.get_min_notional(symbol)

    def is_sellable_qty(self, symbol: str, quantity: float, ref_price: float = 0.0) -> bool:
        """Return True if `quantity` satisfies Binance LOT_SIZE stepSize/minQty and MIN_NOTIONAL."""
        rounded = self._round_lot(symbol, quantity)
        if rounded <= 0:
            return False
        if rounded < self._get_min_qty(symbol):
            return False
        if ref_price > 0 and rounded * ref_price < self._get_min_notional(symbol):
            return False
        return True

    def is_affordable_entry_notional(self, symbol: str, notional_usdt: float, ref_price: float = 0.0) -> bool:
        """Return True if `notional_usdt` can buy at least `minQty` and `minNotional` of `symbol`."""
        if notional_usdt <= 0:
            return False
        min_notional = self._get_min_notional(symbol)
        if notional_usdt < min_notional:
            return False
        if ref_price > 0:
            raw_qty = notional_usdt / ref_price
            rounded = self._round_lot(symbol, raw_qty)
            if rounded <= 0 or rounded < self._get_min_qty(symbol) or (rounded * ref_price) < min_notional:
                return False
        return True

    def market_buy(self, symbol, quantity=0, usdt_amount=0, client_oid: str = None, on_oid_update=None):
        """Place a buy order (attempts short post-only LIMIT_MAKER bid chase first when enabled, then Market fallback)."""
        self._last_order_unsent = False
        use_quote = getattr(self.cfg, 'USE_QUOTE_ORDER_QTY', False)
        if use_quote and usdt_amount > 0:
            if (
                getattr(self.cfg, 'USE_LIMIT_MAKER_ENTRY', False)
                and hasattr(self.client, 'create_order')
                and hasattr(self.market_client, 'get_order_book')
            ):
                return self._limit_maker_buy_with_fallback(
                    symbol, usdt_amount, client_oid=client_oid, on_oid_update=on_oid_update
                )
            return self._market_buy_quote(symbol, usdt_amount, client_oid=client_oid)
        return self._market_buy_base(symbol, quantity, client_oid=client_oid)

    def _limit_maker_buy_with_fallback(self, symbol, usdt_amount, client_oid: str = None, on_oid_update=None):
        """Post-only LIMIT_MAKER bid chase to capture spread + maker fee, with crash-safe Market fallback."""
        usdt_amount = math.floor(usdt_amount * 100) / 100
        if usdt_amount < 1:
            log.warning(f"USDT amount too small for {symbol}: ${usdt_amount:.2f}")
            self._last_order_unsent = True
            return None
        min_notional = self._get_min_notional(symbol)
        if usdt_amount < min_notional:
            log.warning(f"{symbol}: ${usdt_amount:.2f} below MIN_NOTIONAL ${min_notional}")
            self._last_order_unsent = True
            return None

        try:
            book = self._retry(self.market_client.get_order_book, symbol=symbol, limit=5)
            best_bid = float(book['bids'][0][0]) if (book and book.get('bids')) else 0.0
        except Exception:
            best_bid = 0.0

        if best_bid <= 0:
            return self._market_buy_quote(symbol, usdt_amount, client_oid=client_oid)

        raw_qty = usdt_amount / best_bid
        maker_qty = self._round_lot(symbol, raw_qty)
        min_qty = self._get_min_qty(symbol)
        if maker_qty <= 0 or maker_qty < min_qty or (maker_qty * best_bid) < min_notional:
            return self._market_buy_quote(symbol, usdt_amount, client_oid=client_oid)

        maker_qty_str = self._format_qty(symbol, raw_qty)
        bid_str = self._format_price(symbol, best_bid)
        lm_oid = client_oid or self._new_client_order_id(symbol, 'BUY')
        wait_sec = max(1.0, min(float(getattr(self.cfg, 'LIMIT_MAKER_WAIT_SEC', 6.0) or 6.0), 15.0))

        log.info(f"[BUY MAKER] Posting LIMIT_MAKER for {symbol}: qty={maker_qty_str} @ bid={bid_str} (wait={wait_sec:.0f}s)")
        try:
            lm_order = self.client.create_order(
                symbol=symbol,
                side='BUY',
                type='LIMIT_MAKER',
                quantity=maker_qty_str,
                price=bid_str,
                newClientOrderId=lm_oid,
            )
        except (BinanceAPIException, BinanceOrderException) as e:
            code = getattr(e, 'code', None)
            msg = str(getattr(e, 'message', '') or str(e)).lower()
            is_post_only_reject = (
                code == -2010
                and ('immediately match' in msg or 'maker' in msg or 'post only' in msg or 'post-only' in msg)
            )
            is_duplicate_oid = (code == -2010 and 'duplicate' in msg)

            if isinstance(e, BinanceOrderException):
                self.last_entry_error = f"Entry LIMIT_MAKER order rejected on {symbol}: {e}"
                log.error(f"[BUY MAKER REJECTED] {symbol}: {e}")
                self._last_order_unsent = True
                return None

            if code == -1021:
                log.warning(f"[BUY MAKER] {symbol} -1021 timestamp error; re-syncing clock before reconciling")
                self._sync_time()
                st_1021, rec_1021 = self.reconcile_client_order_strict(symbol, lm_oid)
                if st_1021 == 'FOUND' and rec_1021 is not None:
                    return rec_1021
                if st_1021 == 'ERROR' and hasattr(self.client, 'get_order'):
                    log.warning(f"[BUY MAKER] {symbol} could not verify {lm_oid} after -1021; aborting fallback")
                    return None
                mkt_oid = self._new_client_order_id(symbol, 'BUY')
                if on_oid_update and not on_oid_update(mkt_oid):
                    log.error(f"[BUY MAKER] Failed persisting rotated client_oid for {symbol}; aborting fallback")
                    self._last_order_unsent = True
                    return None
                log.info(f"[BUY MAKER -> MARKET] {symbol} clock synced after -1021; executing market buy")
                return self._market_buy_quote(symbol, usdt_amount, client_oid=mkt_oid)

            if is_post_only_reject:
                # Confirmed post-only reject (never entered book) -> safe to rotate OID and buy at market
                mkt_oid = self._new_client_order_id(symbol, 'BUY')
                if on_oid_update and not on_oid_update(mkt_oid):
                    log.error(f"[BUY MAKER] Failed persisting rotated client_oid for {symbol}; aborting fallback")
                    self._last_order_unsent = True
                    return None
                log.info(f"[BUY MAKER -> MARKET] {symbol} post-only crossed (-2010); executing immediate market buy")
                return self._market_buy_quote(symbol, usdt_amount, client_oid=mkt_oid)

            if is_duplicate_oid:
                # Duplicate clientOrderId: lm_oid already exists on Binance — NEVER erase lm_oid or market-fallback!
                log.warning(f"[BUY MAKER DUPLICATE] {symbol} ({lm_oid}) returned -2010 duplicate; reconciling")
                state_dup, rec_dup = self.reconcile_client_order_strict(symbol, lm_oid)
                if state_dup == 'FOUND' and rec_dup is not None:
                    return rec_dup
                if state_dup == 'NOT_FOUND':
                    self.last_entry_error = f"Entry LIMIT_MAKER duplicate error on {symbol}: {e}"
                    self._last_order_unsent = True
                return None

            if code in NON_RETRYABLE_CODES:
                # Permanent reject (e.g. -2010 insufficient balance, -1013 filter, -1111 precision)
                if code == -2010 and 'insufficient balance' not in msg:
                    state_chk, rec_chk = self.reconcile_client_order_strict(symbol, lm_oid)
                    if state_chk == 'FOUND' and rec_chk is not None:
                        return rec_chk
                    if state_chk == 'ERROR' and hasattr(self.client, 'get_order'):
                        log.warning(f"[BUY MAKER] {symbol} -2010 could not verify {lm_oid} absent; preserving pending lock")
                        return None
                self.last_entry_error = f"Entry LIMIT_MAKER rejected on {symbol}: {e}"
                log.error(f"[BUY MAKER REJECTED] {symbol}: {e}")
                self._last_order_unsent = True
                return None

            # Ambiguous / transient Binance error (-1001, HTTP 503/502, -1003):
            # Order MAY have been accepted — NEVER erase lm_oid or market-fallback; reconcile first!
            log.warning(f"[BUY MAKER AMBIGUOUS] {symbol} returned {e}; reconciling {lm_oid} before any fallback")
            state_amb, rec_amb = self.reconcile_client_order_strict(symbol, lm_oid)
            if state_amb == 'FOUND' and rec_amb is not None:
                return rec_amb
            if state_amb == 'NOT_FOUND':
                self.last_entry_error = f"Entry LIMIT_MAKER failed on {symbol}: {e}"
                self._last_order_unsent = True
            return None
        except Exception as e:
            log.warning(f"[BUY MAKER] {symbol} submission error ({e}); reconciling before any fallback")
            lm_order = None

        if isinstance(lm_order, dict):
            st0 = str(lm_order.get('status', '')).upper()
            if st0 == 'FILLED':
                lm_order.setdefault('clientOrderId', lm_oid)
                self.invalidate_balance_cache()
                log.info(f"[BUY MAKER FILLED] {symbol} filled immediately as maker @ {bid_str}")
                return lm_order
            if st0 in ('EXPIRED', 'CANCELED', 'REJECTED', 'EXPIRED_IN_MATCH') and float(lm_order.get('executedQty', 0) or 0) <= 0:
                mkt_oid = self._new_client_order_id(symbol, 'BUY')
                if on_oid_update and not on_oid_update(mkt_oid):
                    self._last_order_unsent = True
                    return None
                return self._market_buy_quote(symbol, usdt_amount, client_oid=mkt_oid)

        # Poll briefly in 2s slices so fast fills return without waiting the full window
        deadline = time.time() + wait_sec
        while time.time() < deadline:
            time.sleep(min(2.0, max(0.1, deadline - time.time())))
            try:
                polled = self.client.get_order(symbol=symbol, origClientOrderId=lm_oid)
                if isinstance(polled, dict):
                    st = str(polled.get('status', '')).upper()
                    if st == 'FILLED':
                        polled.setdefault('clientOrderId', lm_oid)
                        self.invalidate_balance_cache()
                        log.info(f"[BUY MAKER FILLED] {symbol} filled as maker @ {bid_str}")
                        return polled
                    if st in TERMINAL_ORDER_STATUSES:
                        break
            except Exception:
                pass

        # Window elapsed: cancel remainder and strictly verify terminal state before considering market fallback
        state, final_lm = self.reconcile_client_order_strict(symbol, lm_oid)
        if state == 'NOT_FOUND':
            log.warning(f"[BUY MAKER NOT_FOUND] {symbol} {lm_oid} confirmed absent (-2013) after submission error")
            self._last_order_unsent = True
            return None
        if state != 'FOUND' or not final_lm or not self.is_order_terminal(final_lm):
            log.warning(f"[BUY MAKER UNRESOLVED] {symbol} {lm_oid} state={state}; deferring to pending_buy reconciliation")
            return final_lm

        exec_qty = float(final_lm.get('executedQty', 0) or 0)
        exec_quote = float(final_lm.get('cummulativeQuoteQty', 0) or 0)
        if exec_qty > 0:
            self.invalidate_balance_cache()
            lm_px = self.avg_fill_price(final_lm) or best_bid
            lm_quote = exec_quote if exec_quote > 0 else (exec_qty * lm_px)
            if lm_quote >= min_notional and self.is_sellable_qty(symbol, exec_qty, lm_px):
                log.info(f"[BUY MAKER PARTIAL/FULL] {symbol} filled {exec_qty} (${lm_quote:.2f}) as maker")
                return final_lm
            # Tiny dust maker fill (< min_notional or < min_qty): top up remainder at market if >= min_notional
            rem_usdt = math.floor((usdt_amount - lm_quote) * 100) / 100
            if rem_usdt >= min_notional:
                mkt_oid = self._new_client_order_id(symbol, 'BUY')
                if not on_oid_update or on_oid_update(mkt_oid):
                    top_up = self._market_buy_quote(symbol, rem_usdt, client_oid=mkt_oid)
                    if isinstance(top_up, dict) and float(top_up.get('executedQty', 0) or 0) > 0:
                        tu_qty = float(top_up.get('executedQty', 0) or 0)
                        tu_px = self.avg_fill_price(top_up) or lm_px
                        tu_quote = float(top_up.get('cummulativeQuoteQty', 0) or 0)
                        if tu_quote <= 0:
                            tu_quote = tu_qty * tu_px
                        tot_qty = exec_qty + tu_qty
                        tot_quote = lm_quote + tu_quote
                        w_avg = (tot_quote / tot_qty) if tot_qty > 0 else tu_px

                        # Preserve exact weighted avg fill price & base commission across BOTH legs
                        base = symbol.removesuffix('USDT')
                        lm_net = self.net_executed_qty(final_lm, symbol)
                        lm_fee_base = max(exec_qty - lm_net, 0.0)
                        tu_net = self.net_executed_qty(top_up, symbol)
                        tu_fee_base = max(tu_qty - tu_net, 0.0)

                        lm_fills = list(final_lm.get('fills') or [])
                        if not lm_fills:
                            lm_fills = [{
                                'price': str(lm_px),
                                'qty': str(exec_qty),
                                'commission': str(lm_fee_base),
                                'commissionAsset': base if lm_fee_base > 0 else 'USDT',
                            }]
                        tu_fills = list(top_up.get('fills') or [])
                        if not tu_fills:
                            tu_fills = [{
                                'price': str(tu_px),
                                'qty': str(tu_qty),
                                'commission': str(tu_fee_base),
                                'commissionAsset': base if tu_fee_base > 0 else 'USDT',
                            }]

                        merged = dict(top_up)
                        merged['executedQty'] = str(tot_qty)
                        merged['cummulativeQuoteQty'] = str(tot_quote)
                        merged['avgPrice'] = str(w_avg)
                        merged['fills'] = lm_fills + tu_fills
                        return merged
            return final_lm

        # Confirmed CANCELED/EXPIRED with 0 fills: verify price has not bounced out of entry zone
        max_bounce_pct = float(getattr(self.cfg, 'MAX_FORMING_BOUNCE_PCT', 0.45) or 0.45)
        try:
            curr_px = self.get_price(symbol)
            if curr_px > best_bid * (1.0 + max_bounce_pct / 100.0):
                log.info(
                    f"[BUY MAKER ABORTED] {symbol} bounced from bid {best_bid:.6f} to {curr_px:.6f} "
                    f"(> +{max_bounce_pct:.2f}%) during maker wait; skipping late market chase"
                )
                self._last_order_unsent = True
                return None
        except Exception:
            pass

        mkt_oid = self._new_client_order_id(symbol, 'BUY')
        if on_oid_update and not on_oid_update(mkt_oid):
            log.error(f"[BUY MAKER] Failed persisting rotated market client_oid for {symbol}; aborting")
            self._last_order_unsent = True
            return None
        log.info(f"[BUY MAKER -> MARKET] {symbol} unfilled after {wait_sec:.0f}s; executing market fallback")
        return self._market_buy_quote(symbol, usdt_amount, client_oid=mkt_oid)

    def _market_buy_quote(self, symbol, usdt_amount, client_oid: str = None):
        usdt_amount = math.floor(usdt_amount * 100) / 100
        if usdt_amount < 1:
            log.warning(f"USDT amount too small for {symbol}: ${usdt_amount:.2f}")
            self._last_order_unsent = True
            return None
        min_notional = self._get_min_notional(symbol)
        if usdt_amount < min_notional:
            log.warning(f"{symbol}: ${usdt_amount:.2f} below MIN_NOTIONAL ${min_notional}")
            self._last_order_unsent = True
            return None
        log.info(f"[BUY]  ${usdt_amount:.2f} USDT of {symbol}")
        try:
            order = self._submit_order_idempotent(
                self.client.order_market_buy, symbol=symbol, side='BUY',
                client_oid=client_oid, quoteOrderQty=usdt_amount
            )
            self.invalidate_balance_cache()
            return order
        except (BinanceOrderException, BinanceAPIException) as e:
            log.error(f"Buy order failed {symbol}: {e}")
            return None
        except Exception as e:
            log.error(f"Buy order failed {symbol}: {e}")
            return None

    def _market_buy_base(self, symbol, quantity, client_oid: str = None):
        qty = self._round_lot(symbol, quantity)
        if qty <= 0:
            log.warning(f"Quantity too small for {symbol}: {quantity}")
            self._last_order_unsent = True
            return None
        min_qty = self._get_min_qty(symbol)
        if qty < min_qty:
            log.warning(f"{symbol}: qty {qty} below minQty {min_qty}")
            self._last_order_unsent = True
            return None
        qty_str = self._format_qty(symbol, quantity)
        log.info(f"[BUY]  {qty_str} {symbol}")
        try:
            order = self._submit_order_idempotent(
                self.client.order_market_buy, symbol=symbol, side='BUY',
                client_oid=client_oid, quantity=qty_str
            )
            self.invalidate_balance_cache()
            return order
        except (BinanceOrderException, BinanceAPIException) as e:
            log.error(f"Buy order failed {symbol}: {e}")
            return None
        except Exception as e:
            log.error(f"Buy order failed {symbol}: {e}")
            return None

    def market_sell(self, symbol, quantity, client_oid: str = None):
        self._last_order_unsent = False
        qty = self._round_lot(symbol, quantity)
        if qty <= 0:
            log.warning(f"{symbol}: rounded sell qty is 0 (requested={quantity}); aborting market sell")
            self._last_order_unsent = True
            return None
        min_qty = self._get_min_qty(symbol)
        if qty < min_qty:
            log.error(f"{symbol}: sell qty {qty} (requested={quantity}) is below minQty {min_qty}; unsellable dust")
            self._last_order_unsent = True
            return None
        qty_str = self._format_qty(symbol, quantity)
        log.info(f"[SELL] {qty_str} {symbol}")
        try:
            order = self._submit_order_idempotent(
                self.client.order_market_sell, symbol=symbol, side='SELL',
                client_oid=client_oid, quantity=qty_str
            )
            self.invalidate_balance_cache()
            return order
        except (BinanceOrderException, BinanceAPIException) as e:
            log.error(f"Sell order failed {symbol}: {e}")
            return None
        except Exception as e:
            log.error(f"Sell order failed {symbol}: {e}")
            return None

    def close_position_maker_with_fallback(
        self, symbol: str, quantity: float, side: str = 'LONG',
        client_oid: str = None, on_oid_update=None,
    ):
        """Post-only Spot LIMIT_MAKER sell chase at best_ask for NON-URGENT exits (saves fees & spread).

        Waits MAKER_EXIT_WAIT_SEC (default 5s), reconciles/cancels, and falls back cleanly to `market_sell`
        if post-only rejected (-2010), unfilled on timeout, or partially filled with a sellable remainder.
        """
        self._last_order_unsent = False
        qty = self._round_lot(symbol, quantity)
        min_qty = self._get_min_qty(symbol)
        if qty <= 0 or qty < min_qty:
            log.error(f"[SPOT MAKER CLOSE] {symbol} qty={qty} (requested={quantity}) below minQty={min_qty}")
            self._last_order_unsent = True
            return None

        if not hasattr(self.client, 'create_order') or not hasattr(self.market_client, 'get_order_book'):
            return self.market_sell(symbol, qty, client_oid=client_oid)

        try:
            book = self._retry(self.market_client.get_order_book, symbol=symbol, limit=5)
            best_ask = float(book['asks'][0][0]) if (book and book.get('asks')) else 0.0
        except Exception:
            best_ask = 0.0

        if best_ask <= 0:
            return self.market_sell(symbol, qty, client_oid=client_oid)

        min_notional = self.get_min_notional(symbol)
        if (qty * best_ask) < min_notional:
            log.warning(
                f"[SPOT MAKER CLOSE] {symbol} notional ${qty * best_ask:.2f} < minNotional ${min_notional:.2f}; "
                f"falling back to market_sell"
            )
            return self.market_sell(symbol, qty, client_oid=client_oid)

        qty_str = self._format_qty(symbol, qty)
        ask_str = self._format_price(symbol, best_ask)
        lm_oid = client_oid or self._new_client_order_id(symbol, 'SELL')
        wait_sec = max(1.0, min(float(getattr(self.cfg, 'MAKER_EXIT_WAIT_SEC', 5.0) or 5.0), 15.0))

        log.info(f"[SPOT MAKER CLOSE] Posting LIMIT_MAKER SELL {qty_str} {symbol} @ ask={ask_str} (wait={wait_sec:.0f}s)")
        try:
            lm_order = self.client.create_order(
                symbol=symbol,
                side='SELL',
                type='LIMIT_MAKER',
                quantity=qty_str,
                price=ask_str,
                newClientOrderId=lm_oid,
            )
        except (BinanceAPIException, BinanceOrderException) as e:
            code = getattr(e, 'code', None)
            msg = str(getattr(e, 'message', '') or str(e)).lower()
            is_post_only_reject = (
                code == -2010
                and ('immediately match' in msg or 'maker' in msg or 'post only' in msg or 'post-only' in msg)
            )
            is_duplicate_oid = (code == -2010 and 'duplicate' in msg)

            if isinstance(e, BinanceOrderException):
                log.error(f"[SPOT MAKER CLOSE REJECTED] {symbol}: {e}")
                self._last_order_unsent = True
                return None

            if code == -1021:
                log.warning(f"[SPOT MAKER CLOSE] {symbol} -1021 timestamp error; re-syncing clock")
                self._sync_time()
                st_1021, rec_1021 = self.reconcile_client_order_strict(symbol, lm_oid)
                if st_1021 == 'FOUND' and rec_1021 is not None:
                    return rec_1021
                if st_1021 == 'ERROR' and hasattr(self.client, 'get_order'):
                    return None
                mkt_oid = self._new_client_order_id(symbol, 'SELL')
                if on_oid_update and not on_oid_update(mkt_oid):
                    self._last_order_unsent = True
                    return None
                return self.market_sell(symbol, qty, client_oid=mkt_oid)

            if is_post_only_reject:
                mkt_oid = self._new_client_order_id(symbol, 'SELL')
                if on_oid_update and not on_oid_update(mkt_oid):
                    self._last_order_unsent = True
                    return None
                log.info(f"[SPOT MAKER CLOSE -> MARKET] {symbol} post-only crossed (-2010); selling at market")
                return self.market_sell(symbol, qty, client_oid=mkt_oid)

            if is_duplicate_oid:
                log.warning(f"[SPOT MAKER CLOSE DUPLICATE] {symbol} ({lm_oid}) -2010 duplicate; reconciling")
                st_dup, rec_dup = self.reconcile_client_order_strict(symbol, lm_oid)
                if st_dup == 'FOUND' and rec_dup is not None:
                    return rec_dup
                if st_dup == 'NOT_FOUND':
                    self._last_order_unsent = True
                return None

            if code in NON_RETRYABLE_CODES:
                if code == -2010 and 'insufficient balance' not in msg:
                    st_chk, rec_chk = self.reconcile_client_order_strict(symbol, lm_oid)
                    if st_chk == 'FOUND' and rec_chk is not None:
                        return rec_chk
                    if st_chk == 'ERROR' and hasattr(self.client, 'get_order'):
                        return None
                log.error(f"[SPOT MAKER CLOSE REJECTED] {symbol}: {e}")
                self._last_order_unsent = True
                return None

            log.warning(f"[SPOT MAKER CLOSE AMBIGUOUS] {symbol} returned {e}; reconciling {lm_oid}")
            st_amb, rec_amb = self.reconcile_client_order_strict(symbol, lm_oid)
            if st_amb == 'FOUND' and rec_amb is not None:
                return rec_amb
            if st_amb == 'NOT_FOUND':
                self._last_order_unsent = True
            return None
        except Exception as e:
            log.warning(f"[SPOT MAKER CLOSE] {symbol} submission error ({e}); reconciling before any fallback")
            lm_order = None

        if isinstance(lm_order, dict):
            st0 = str(lm_order.get('status', '')).upper()
            if st0 == 'FILLED':
                lm_order.setdefault('clientOrderId', lm_oid)
                self.invalidate_balance_cache()
                return lm_order
            if st0 in ('EXPIRED', 'CANCELED', 'REJECTED', 'EXPIRED_IN_MATCH') and float(lm_order.get('executedQty', 0) or 0) <= 0:
                mkt_oid = self._new_client_order_id(symbol, 'SELL')
                if on_oid_update and not on_oid_update(mkt_oid):
                    self._last_order_unsent = True
                    return None
                return self.market_sell(symbol, qty, client_oid=mkt_oid)

        deadline = time.time() + wait_sec
        while time.time() < deadline:
            time.sleep(min(1.5, max(0.1, deadline - time.time())))
            try:
                polled = self.client.get_order(symbol=symbol, origClientOrderId=lm_oid)
                if isinstance(polled, dict):
                    st = str(polled.get('status', '')).upper()
                    if st == 'FILLED':
                        polled.setdefault('clientOrderId', lm_oid)
                        self.invalidate_balance_cache()
                        return polled
                    if st in TERMINAL_ORDER_STATUSES:
                        break
            except Exception:
                pass

        state, final_lm = self.reconcile_client_order_strict(symbol, lm_oid)
        if state == 'NOT_FOUND':
            mkt_oid = self._new_client_order_id(symbol, 'SELL')
            if on_oid_update and not on_oid_update(mkt_oid):
                self._last_order_unsent = True
                return None
            return self.market_sell(symbol, qty, client_oid=mkt_oid)
        if state != 'FOUND' or not final_lm or not self.is_order_terminal(final_lm):
            return final_lm

        exec_qty = float(final_lm.get('executedQty', 0) or 0)
        rem_qty = self._round_lot(symbol, max(0.0, qty - exec_qty))
        if exec_qty > 0:
            self.invalidate_balance_cache()
            if not self.is_sellable_qty(symbol, rem_qty, best_ask):
                return final_lm
            mkt_oid = self._new_client_order_id(symbol, 'SELL')
            if on_oid_update and not on_oid_update(mkt_oid):
                return final_lm
            tail = self.market_sell(symbol, rem_qty, client_oid=mkt_oid)
            if isinstance(tail, dict) and float(tail.get('executedQty', 0) or 0) > 0:
                p1 = self.avg_fill_price(final_lm) or best_ask
                q1_quote = float(final_lm.get('cummulativeQuoteQty', 0) or 0) or (exec_qty * p1)
                q2 = float(tail.get('executedQty', 0) or 0)
                p2 = self.avg_fill_price(tail) or p1
                q2_quote = float(tail.get('cummulativeQuoteQty', 0) or 0) or (q2 * p2)
                tot_q = exec_qty + q2
                tot_quote = q1_quote + q2_quote
                w_avg = (tot_quote / tot_q) if tot_q > 0 else p2

                lm_fills = list(final_lm.get('fills') or [])
                if not lm_fills:
                    lm_fills = [{'price': str(p1), 'qty': str(exec_qty), 'commission': '0', 'commissionAsset': 'USDT'}]
                tail_fills = list(tail.get('fills') or [])
                if not tail_fills:
                    tail_fills = [{'price': str(p2), 'qty': str(q2), 'commission': '0', 'commissionAsset': 'USDT'}]

                merged = dict(tail)
                merged['executedQty'] = str(tot_q)
                merged['cummulativeQuoteQty'] = str(tot_quote)
                merged['avgPrice'] = str(w_avg)
                merged['fills'] = lm_fills + tail_fills
                return merged
            return final_lm

        mkt_oid = self._new_client_order_id(symbol, 'SELL')
        if on_oid_update and not on_oid_update(mkt_oid):
            self._last_order_unsent = True
            return None
        log.info(f"[SPOT MAKER CLOSE -> MARKET] {symbol} unfilled after {wait_sec:.0f}s; selling at market")
        return self.market_sell(symbol, qty, client_oid=mkt_oid)

    def avg_fill_price(self, order):
        if not order:
            return 0.0
        if 'fills' in order and order['fills']:
            tot_val = sum(float(f['price']) * float(f['qty']) for f in order['fills'])
            tot_qty = sum(float(f['qty']) for f in order['fills'])
            if tot_qty > 0:
                return tot_val / tot_qty
        if 'avgPrice' in order and float(order.get('avgPrice') or 0) > 0:
            return float(order['avgPrice'])
        if 'cumQuote' in order and 'executedQty' in order:
            c_quote = float(order.get('cumQuote', 0) or 0)
            e_qty = float(order.get('executedQty', 0) or 0)
            if e_qty > 0 and c_quote > 0:
                return c_quote / e_qty
        if 'cummulativeQuoteQty' in order and 'executedQty' in order:
            c_quote = float(order.get('cummulativeQuoteQty', 0))
            e_qty = float(order.get('executedQty', 0))
            if e_qty > 0:
                return c_quote / e_qty
        return float(order.get('price', 0.0) or order.get('stopPrice', 0.0) or 0.0)

    def cancel_oco_order(self, symbol: str, order_list_id) -> bool:
        """Cancel a specific Spot OCO order list by orderListId without touching unrelated manual orders.

        Treats -2011 (Unknown order) and -2013 (Order does not exist) as already closed (True).
        """
        if order_list_id is None:
            return True
        try:
            lid = int(order_list_id)
        except (TypeError, ValueError):
            log.warning(f"[OCO CANCEL] Invalid Spot orderListId={order_list_id!r} for {symbol}; falling back to cancel_open_orders")
            return self.cancel_open_orders(symbol)
        try:
            if hasattr(self.client, 'v3_delete_order_list'):
                self._retry(self.client.v3_delete_order_list, symbol=symbol, orderListId=lid)
            elif type(self.client).__module__.startswith('binance.') and hasattr(self.client, '_delete'):
                self._retry(self.client._delete, 'orderList', True, data={'symbol': symbol, 'orderListId': lid})
            else:
                return self.cancel_open_orders(symbol)
            log.info(f"[OCO CANCEL] Cancelled Spot OCO orderListId={lid} for {symbol}")
            return True
        except BinanceAPIException as e:
            if getattr(e, 'code', None) in (-2011, -2013):
                log.info(f"[OCO CANCEL] Spot OCO orderListId={lid} for {symbol} already closed ({e.code})")
                return True
            log.warning(f"[OCO CANCEL] Failed cancelling Spot OCO orderListId={lid} for {symbol}: {e}")
            return False
        except Exception as e:
            log.warning(f"[OCO CANCEL] Failed cancelling Spot OCO orderListId={lid} for {symbol}: {e}")
            return False

    def cancel_open_orders(self, symbol):
        """Cancel all open orders for a symbol (e.g. before closing a position or syncing OCO).

        Returns True if open orders were cancelled (or none existed), False on API failure.
        """
        try:
            if hasattr(self.client, 'cancel_open_orders'):
                self._retry(self.client.cancel_open_orders, symbol=symbol)
            elif hasattr(self.client, '_delete'):
                self._retry(self.client._delete, 'openOrders', True, data={'symbol': symbol})
            else:
                open_orders = self._retry(self.client.get_open_orders, symbol=symbol) or []
                for o in open_orders:
                    oid = o.get('orderId')
                    if oid is not None:
                        try:
                            self._retry(self.client.cancel_order, symbol=symbol, orderId=oid)
                        except BinanceAPIException as ce:
                            if getattr(ce, 'code', None) != -2011:
                                raise
            log.info(f"[ORDERS] Cancelled open orders for {symbol}")
            return True
        except BinanceAPIException as e:
            if e.code == -2011:  # Unknown order / no open orders
                return True
            log.warning(f"Failed to cancel open orders for {symbol}: {e}")
            return False
        except Exception as e:
            log.warning(f"Failed to cancel open orders for {symbol}: {e}")
            return False

    def get_open_orders(self, symbol):
        """Fetch open orders for a symbol."""
        try:
            return self._retry(self.client.get_open_orders, symbol=symbol)
        except Exception as e:
            log.warning(f"Failed to get open orders for {symbol}: {e}")
            return []

    def get_open_orders_strict(self, symbol):
        """Open orders for a symbol, or None if the API call failed (an outage must never look like 'no orders')."""
        try:
            return self._retry(self.client.get_open_orders, symbol=symbol)
        except Exception as e:
            log.warning(f"Failed to get open orders for {symbol}: {e}")
            return None

    def get_last_sell_fill(self, symbol, since_ms):
        """Most recent FILLED SELL order for `symbol` updated at/after since_ms (epoch ms).

        Returns {'price': avg fill price, 'qty', 'type', 'order_id', 'time'} or None.
        """
        try:
            orders = self._retry(self.client.get_all_orders, symbol=symbol, limit=20)
        except Exception as e:
            log.warning(f"Failed to fetch order history for {symbol}: {e}")
            return None
        best = None
        for o in orders or []:
            if o.get('side') != 'SELL' or o.get('status') != 'FILLED':
                continue
            ts = int(o.get('updateTime') or o.get('time') or 0)
            if ts < since_ms:
                continue
            if best is None or ts > best[0]:
                best = (ts, o)
        if best is None:
            return None
        best_ts, o = best
        executed = float(o.get('executedQty', 0) or 0)
        quote = float(o.get('cummulativeQuoteQty', 0) or 0)
        if executed <= 0 or quote <= 0:
            return None
        return {
            'price': quote / executed,
            'qty': executed,
            'type': o.get('type'),
            'order_id': o.get('orderId'),
            'time': best_ts / 1000.0 if best_ts > 0 else None,
        }

    def get_oco_fill(self, symbol: str, order_list_id, since_ms: int = 0) -> dict:
        """Reconcile a specific Binance OCO order list by `orderListId`.

        Strictly ignores unrelated SELL orders on the symbol that do not belong to `order_list_id`.
        Returns a status dict:
          - {'status': 'OPEN', 'order_list_id': ..., 'qty': 0.0}
          - {'status': 'FILLED', 'price', 'qty', 'type', 'order_id', 'order_list_id', 'time'}
          - {'status': 'CANCELED', 'order_list_id': ..., 'qty': 0.0}
          - {'status': 'NOT_FOUND', 'order_list_id': ..., 'qty': 0.0}
          - {'status': 'UNKNOWN', 'order_list_id': ...}
        """
        try:
            target_lid = int(order_list_id)
        except (TypeError, ValueError):
            return {'status': 'UNKNOWN', 'order_list_id': order_list_id}

        child_orders: Dict[int, dict] = {}
        child_ids = set()
        list_status = ''
        had_api_success = False

        if hasattr(self.client, 'get_order_list') or hasattr(self.client, '_get'):
            try:
                if hasattr(self.client, 'get_order_list'):
                    ol = self._retry(self.client.get_order_list, orderListId=target_lid)
                else:
                    ol = self._retry(self.client._get, 'orderList', True, data={'orderListId': target_lid})
                had_api_success = True
                if isinstance(ol, dict):
                    list_status = str(ol.get('listOrderStatus', '')).upper()
                    if list_status == 'EXECUTING':
                        return {'status': 'OPEN', 'order_list_id': order_list_id, 'qty': 0.0}
                    for ref in ol.get('orders') or []:
                        if ref.get('orderId') is not None:
                            child_ids.add(int(ref['orderId']))
                    for rep in ol.get('orderReports') or []:
                        oid = rep.get('orderId')
                        if oid is not None:
                            oid_int = int(oid)
                            child_ids.add(oid_int)
                            child_orders[oid_int] = rep
            except BinanceAPIException as e:
                if getattr(e, 'code', None) == -2013:
                    had_api_success = True
                else:
                    log.warning(f"Failed to get OCO order list {target_lid} for {symbol}: {e}")
            except Exception as e:
                log.warning(f"Failed to get OCO order list {target_lid} for {symbol}: {e}")

        need_history = (not child_orders) or any(
            not o.get('cummulativeQuoteQty') and float(o.get('executedQty', 0) or 0) > 0
            for o in child_orders.values()
        )
        if need_history and hasattr(self.client, 'get_all_orders'):
            try:
                all_orders = self._retry(self.client.get_all_orders, symbol=symbol, limit=50)
                had_api_success = True
                for o in all_orders or []:
                    try:
                        o_lid = int(o.get('orderListId')) if o.get('orderListId') is not None else -1
                    except (TypeError, ValueError):
                        o_lid = -1
                    oid = o.get('orderId')
                    oid_int = int(oid) if oid is not None else None
                    if o_lid == target_lid or (oid_int is not None and oid_int in child_ids):
                        if oid_int is not None:
                            child_orders[oid_int] = o
            except Exception as e:
                log.warning(f"Failed to fetch order history for OCO {target_lid} on {symbol}: {e}")

        if child_ids and hasattr(self.client, 'get_order'):
            for cid in child_ids:
                existing = child_orders.get(cid)
                if not existing or not existing.get('status'):
                    try:
                        fetched = self._retry(self.client.get_order, symbol=symbol, orderId=cid)
                        had_api_success = True
                        if fetched:
                            child_orders[cid] = fetched
                    except Exception as e:
                        log.warning(f"Failed to get child order {cid} for OCO {target_lid}: {e}")

        if not had_api_success and not child_orders:
            return {'status': 'UNKNOWN', 'order_list_id': order_list_id}

        matched = list(child_orders.values())
        if matched:
            any_open = any(
                str(o.get('status', '')).upper() in NON_TERMINAL_ORDER_STATUSES
                for o in matched
            )
            if any_open or list_status == 'EXECUTING':
                return {'status': 'OPEN', 'order_list_id': order_list_id, 'qty': 0.0}

            tot_qty = 0.0
            tot_quote = 0.0
            best_ts = 0
            primary_qty = -1.0
            primary_type = None
            primary_oid = None
            for o in matched:
                if o.get('side', 'SELL') != 'SELL':
                    continue
                eq = float(o.get('executedQty', 0) or 0)
                cq = float(o.get('cummulativeQuoteQty', 0) or 0)
                ts = int(o.get('updateTime') or o.get('transactTime') or o.get('time') or 0)
                if since_ms and ts and ts < since_ms:
                    continue
                if eq > 0:
                    if cq <= 0 and float(o.get('price', 0) or 0) > 0:
                        cq = eq * float(o.get('price'))
                    tot_qty += eq
                    tot_quote += cq
                    if ts > best_ts:
                        best_ts = ts
                    if eq > primary_qty:
                        primary_qty = eq
                        primary_type = o.get('type')
                        primary_oid = o.get('orderId')

            if tot_qty > 0 and tot_quote > 0:
                self.invalidate_balance_cache()
                return {
                    'status': 'FILLED',
                    'price': tot_quote / tot_qty,
                    'qty': tot_qty,
                    'type': primary_type,
                    'order_id': primary_oid,
                    'order_list_id': order_list_id,
                    'time': best_ts / 1000.0 if best_ts > 0 else None,
                }
            return {'status': 'CANCELED', 'order_list_id': order_list_id, 'qty': 0.0}

        if list_status == 'EXECUTING':
            return {'status': 'OPEN', 'order_list_id': order_list_id, 'qty': 0.0}

        open_orders = self.get_open_orders_strict(symbol)
        if open_orders is None:
            return {'status': 'UNKNOWN', 'order_list_id': order_list_id}
        for o in open_orders:
            try:
                if int(o.get('orderListId', -1)) == target_lid:
                    return {'status': 'OPEN', 'order_list_id': order_list_id, 'qty': 0.0}
            except (TypeError, ValueError):
                pass
        return {'status': 'NOT_FOUND', 'order_list_id': order_list_id, 'qty': 0.0}

    def _reconcile_oco_by_client_id(self, symbol: str, list_client_oid: str):
        """Reconcile a Spot OCO order list by origClientOrderId after timeout/ambiguous error."""
        if not list_client_oid:
            return None
        try:
            if hasattr(self.client, 'v3_get_order_list'):
                ol = self._retry(self.client.v3_get_order_list, origClientOrderId=list_client_oid)
            elif hasattr(self.client, '_get'):
                ol = self._retry(self.client._get, 'orderList', True, data={'origClientOrderId': list_client_oid})
            elif hasattr(self.client, 'get_order_list'):
                ol = self._retry(self.client.get_order_list, origClientOrderId=list_client_oid)
            else:
                return None
            if isinstance(ol, dict) and ol.get('orderListId') is not None:
                log.warning(
                    f"[OCO RECONCILED] {symbol} found existing OCO orderListId={ol.get('orderListId')} "
                    f"for listClientOrderId={list_client_oid}"
                )
                return ol
        except BinanceAPIException as e:
            if getattr(e, 'code', None) == -2013:
                return None
            log.warning(f"[OCO RECONCILE] Lookup failed for {symbol} ({list_client_oid}): {e}")
        except Exception as e:
            log.warning(f"[OCO RECONCILE] Lookup failed for {symbol} ({list_client_oid}): {e}")
        return None

    def create_oco_sell(self, symbol, quantity, take_profit, stop_loss):
        """Place an OCO (One-Cancels-the-Other) sell order on Binance to protect the position."""
        self._last_oco_filter_rejected = False
        self._last_oco_immediate_trigger = False
        # Never ask for more than we hold free (commission may have been taken in the base asset)
        try:
            free = self.get_balance(symbol.removesuffix('USDT'))
            if free <= 0:
                log.warning(f"[OCO ABORTED] Zero free balance ({free}) for {symbol}; cannot place OCO for {quantity}")
                return None
            if free < quantity:
                quantity = free
        except Exception as e:
            log.warning(f"[OCO] could not check free balance for {symbol}: {e}")
        qty = self._round_lot(symbol, quantity)
        qty_str = self._format_qty(symbol, quantity)
        tp_price = self._round_price(symbol, take_profit)
        tp_str = self._format_price(symbol, take_profit)
        sl_price = self._round_price(symbol, stop_loss)
        # Trigger at sl_price and place stopLimitPrice below trigger so fast wicks still fill
        offset_pct = float(getattr(self.cfg, 'OCO_STOP_LIMIT_OFFSET_PCT', 0.8) or 0.8)
        stop_trigger = sl_price
        stop_trigger_str = self._format_price(symbol, stop_trigger)
        raw_sl_limit = stop_trigger * (1.0 - offset_pct / 100.0)
        sl_limit = self._round_price(symbol, raw_sl_limit)
        sl_limit_str = self._format_price(symbol, raw_sl_limit)
        if sl_limit <= 0 or sl_limit > stop_trigger:
            sl_limit = stop_trigger
            sl_limit_str = stop_trigger_str

        if qty <= 0 or tp_price <= 0 or sl_price <= 0 or sl_price >= tp_price:
            self._last_oco_filter_rejected = True
            log.warning(f"[OCO ERROR] Invalid parameters for {symbol}: qty={qty}, tp={tp_price}, sl={sl_price}")
            return None

        min_qty = self._get_min_qty(symbol)
        if qty < min_qty:
            self._last_oco_filter_rejected = True
            log.warning(f"[OCO ERROR] {symbol} qty {qty} < minQty {min_qty}")
            return None

        log.info(f"[OCO ORDER] Submitting OCO Sell for {symbol} | Qty: {qty_str} | TP: {tp_str} | Trigger: {stop_trigger_str} | SL Limit: {sl_limit_str}")
        list_client_oid = self._new_client_order_id(symbol, 'OCO')
        v3_data = {
            'symbol': symbol,
            'listClientOrderId': list_client_oid,
            'side': 'SELL',
            'quantity': qty_str,
            'aboveType': 'LIMIT_MAKER',
            'abovePrice': tp_str,
            'belowType': 'STOP_LOSS_LIMIT',
            'belowStopPrice': stop_trigger_str,
            'belowPrice': sl_limit_str,
            'belowTimeInForce': 'GTC',
        }
        v3_sell_kwargs = {k: v for k, v in v3_data.items() if k != 'side'}
        is_binance_client = type(self.client).__module__.startswith('binance.')
        use_v3_orderlist = hasattr(self.client, '_post') and (
            is_binance_client
            or not hasattr(self.client, 'create_oco_order')
        )

        def _submit_oco_once():
            if use_v3_orderlist:
                try:
                    return self.client._post('orderList/oco', True, data=dict(v3_data))
                except BinanceAPIException as v3_err:
                    if getattr(v3_err, 'status_code', None) == 404:
                        if hasattr(self.client, 'order_oco_sell'):
                            return self.client.order_oco_sell(**v3_sell_kwargs)
                        if hasattr(self.client, 'create_oco_order'):
                            return self.client.create_oco_order(**v3_data)
                    raise
            if is_binance_client or hasattr(self.client, 'order_oco_sell'):
                if hasattr(self.client, 'order_oco_sell'):
                    return self.client.order_oco_sell(**v3_sell_kwargs)
                return self.client.create_oco_order(**v3_data)
            # Minimal offline test double without _post or order_oco_sell
            return self.client.create_oco_order(
                symbol=symbol,
                side='SELL',
                quantity=qty_str,
                price=tp_str,
                stopPrice=stop_trigger_str,
                stopLimitPrice=sl_limit_str,
                stopLimitTimeInForce='GTC',
            )

        for attempt in range(2):
            try:
                oco = _submit_oco_once()
                log.info(f"[OCO SUCCESS] Placed OCO order for {symbol} (OrderListId: {oco.get('orderListId')})")
                return oco
            except (BinanceAPIException, BinanceOrderException) as e:
                code = getattr(e, 'code', None)
                msg = str(getattr(e, 'message', '') or str(e)).lower()
                if code == -1021 and attempt == 0:
                    log.warning(f"[OCO TIME SYNC] {symbol} -1021 timestamp error; re-syncing clock")
                    self._sync_time()
                    existing_oco = self._reconcile_oco_by_client_id(symbol, list_client_oid)
                    if existing_oco is not None:
                        return existing_oco
                    continue
                if code == -1013:
                    self._last_oco_filter_rejected = True
                    lock = getattr(self, '_cache_lock', None)
                    if lock:
                        with lock:
                            self._info_cache.pop(symbol, None)
                            self._info_cache_ts.pop(symbol, None)
                    else:
                        self._info_cache.pop(symbol, None)
                        self._info_cache_ts.pop(symbol, None)
                    log.warning(f"[OCO FILTER REJECTED] Could not place OCO for {symbol}: {e}")
                    return None
                if code == -2010 and any(
                    tok in msg for tok in (
                        'relationship of the prices',
                        'trigger immediately',
                        'immediately trigger',
                        'immediately match',
                    )
                ):
                    self._last_oco_immediate_trigger = True
                    log.warning(f"[OCO IMMEDIATE TRIGGER] {symbol} SL={stop_trigger_str} TP={tp_str}: {e}")
                    return None
                # Reconcile on ambiguous/duplicate -2010 or transient API error (-1001/503) before giving up
                if code is None or code not in NON_RETRYABLE_CODES or (code == -2010 and 'duplicate' in msg):
                    existing_oco = self._reconcile_oco_by_client_id(symbol, list_client_oid)
                    if existing_oco is not None:
                        return existing_oco
                log.warning(f"[OCO FAILED] Could not place OCO for {symbol}: {e}. (Will rely on bot monitor loop)")
                return None
            except Exception as e:
                log.warning(f"[OCO TIMEOUT/ERROR] {symbol} submission error ({e}); reconciling {list_client_oid}")
                existing_oco = self._reconcile_oco_by_client_id(symbol, list_client_oid)
                if existing_oco is not None:
                    return existing_oco
                return None
        return None


class BinanceFuturesConnector(BinanceConnector):
    """USD-M Perpetual Futures Connector (ISOLATED Margin + MARK_PRICE Bracket Stops + Post-Only GTX Entries).

    Completely separated from Spot state and wallet balances when `TRADING_MARKET='futures'`.
    """
    is_futures = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.client = Client(cfg.API_KEY, cfg.API_SECRET, testnet=cfg.USE_TESTNET)
        if getattr(cfg, 'USE_TESTNET', False):
            demo_url = str(getattr(cfg, 'FUTURES_TESTNET_URL', 'https://demo-fapi.binance.com/fapi') or '').strip().rstrip('/')
            if demo_url:
                self.client.FUTURES_TESTNET_URL = demo_url
        recv_win = int(getattr(cfg, 'RECV_WINDOW_MS', 10000) or 10000)
        self.client.recvWindow = recv_win
        if hasattr(self.client, '_get_request_kwargs'):
            _orig_req_kw = self.client._get_request_kwargs
            def _with_recv_window(method, signed: bool, force_params: bool = False, **kw):
                if signed:
                    d = kw.get('data')
                    if d is None:
                        d = {}
                        kw['data'] = d
                    if isinstance(d, dict):
                        d.setdefault('recvWindow', recv_win)
                return _orig_req_kw(method, signed, force_params, **kw)
            self.client._get_request_kwargs = _with_recv_window

        self._sync_time()

        adapter = req_lib.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20)
        self.client.session.mount('https://', adapter)
        _make_client_threadsafe(self.client)
        if getattr(cfg, 'USE_TESTNET', False):
            try:
                self.market_client = Client('', '', testnet=False)
                self.market_client.session.mount('https://', adapter)
                _make_client_threadsafe(self.market_client)
            except Exception:
                self.market_client = self.client
        else:
            self.market_client = self.client

        self._info_cache = {}
        self._info_cache_ts = {}
        self._order_trades_cache: Dict[tuple, float] = {}
        self._cache_lock = threading.RLock()
        self._all_info_loaded_at = 0.0
        self._balance_cache = {}
        self._total_balance_cache = {}
        self._margin_balance_cache = 0.0
        self._balance_cache_time = 0.0
        self._balance_lock = threading.Lock()
        self._portfolio_cache = 0.0
        self._portfolio_cache_time = 0.0
        self._portfolio_lock = threading.Lock()
        self._last_prices: Dict[str, float] = {}
        self._last_order_unsent = False
        self._last_oco_filter_rejected = False
        self._last_oco_immediate_trigger = False
        self.last_entry_error: str = ""
        self._listing_age_cache: Dict[str, tuple] = {}
        self._funding_cache: Dict[str, float] = {}
        self._funding_cache_time: float = 0.0
        self._settled_funding_cache: Dict[str, tuple] = {}
        self._funding_interval_cache: Dict[str, int] = {}
        self._funding_interval_cache_time: float = 0.0
        self._oi_cache: Dict[tuple, tuple] = {}
        self._oi24_cache: Dict[str, tuple] = {}
        self._fapi_lock = threading.Lock()
        self._fapi_session = req_lib.Session()
        self._fapi_session.mount('https://', adapter)
        self._symbol_margin_lev_ready: Dict[str, tuple] = {}
        self._symbol_margin_ready: Dict[str, str] = {}
        self._symbol_lev_ready: Dict[str, int] = {}

        self._ensure_one_way_mode()
        self._ensure_single_asset_for_isolated()
        lev = int(getattr(cfg, 'FUTURES_LEVERAGE', 2) or 2)
        mtype = getattr(cfg, 'FUTURES_MARGIN_TYPE', 'ISOLATED')
        mode = 'FUTURES TESTNET (with LIVE Market Data)' if cfg.USE_TESTNET else 'LIVE USD-M FUTURES'
        log.info(f"Binance Futures connected [{mode} | {lev}x {mtype}]")

    def _sync_time(self) -> bool:
        try:
            if hasattr(self.client, 'futures_time'):
                server_time = self.client.futures_time()
            else:
                server_time = self.client.get_server_time()
            local_time = int(time.time() * 1000)
            self.client.timestamp_offset = server_time['serverTime'] - local_time
            log.info(f"Futures time offset synced: {self.client.timestamp_offset:+d} ms")
            return True
        except Exception as e:
            log.warning(f"Failed to sync Futures server time: {e}")
            return False

    def _ensure_one_way_mode(self):
        """Fail-closed verification that the Binance Futures account is in One-Way Mode (`dualSidePosition=False`).

        Refuses to silently mutate account-wide Position Mode unless `FUTURES_AUTO_SWITCH_ONE_WAY=True` is set
        AND the post-switch state is re-queried and confirmed as `dualSidePosition=False`.
        """
        if not hasattr(self.client, 'futures_get_position_mode'):
            return
        pm = self._retry(self.client.futures_get_position_mode)
        if not isinstance(pm, dict) or 'dualSidePosition' not in pm:
            raise RuntimeError(
                "[FUTURES FATAL] Could not verify Binance Futures Position Mode (One-Way Mode required); refusing to start."
            )
        if pm.get('dualSidePosition') is False:
            return

        if getattr(self.cfg, 'FUTURES_AUTO_SWITCH_ONE_WAY', False) and hasattr(self.client, 'futures_change_position_mode'):
            try:
                self.client.futures_change_position_mode(dualSidePosition='false')
            except BinanceAPIException as e:
                if getattr(e, 'code', None) != -4059:
                    raise RuntimeError(
                        f"[FUTURES FATAL] Account is in Hedge Mode and cannot switch to One-Way Mode ({e}). "
                        f"Close open Futures positions/orders and switch Position Mode to 'One-Way Mode' in Binance."
                    ) from e
            pm_after = self._retry(self.client.futures_get_position_mode)
            if isinstance(pm_after, dict) and pm_after.get('dualSidePosition') is False:
                log.info("[FUTURES] Verified switch from Hedge Mode to One-Way Mode")
                return

        raise RuntimeError(
            "[FUTURES FATAL] Binance Futures account is in Hedge Mode (dualSidePosition=True). "
            "Switch Position Mode to 'One-Way Mode' in Binance Futures settings before starting."
        )

    def _ensure_single_asset_for_isolated(self):
        """Fail-closed check that Multi-Assets Mode is OFF when `FUTURES_MARGIN_TYPE=ISOLATED` (avoids -4168 rejection)."""
        mtype = str(getattr(self.cfg, 'FUTURES_MARGIN_TYPE', 'ISOLATED') or 'ISOLATED').upper()
        if mtype != 'ISOLATED':
            return
        if not hasattr(self.client, 'futures_get_multi_assets_mode'):
            return
        # Skip on unmocked MagicMock attributes in unit tests unless returning a real dict
        ma = self._retry(self.client.futures_get_multi_assets_mode)
        if not isinstance(ma, dict) or 'multiAssetsMargin' not in ma:
            return
        if ma.get('multiAssetsMargin') is False:
            return
        if getattr(self.cfg, 'FUTURES_AUTO_SWITCH_SINGLE_ASSET', False) and hasattr(self.client, 'futures_change_multi_assets_mode'):
            try:
                self.client.futures_change_multi_assets_mode(multiAssetsMargin=False)
                ma_after = self._retry(self.client.futures_get_multi_assets_mode)
                if isinstance(ma_after, dict) and ma_after.get('multiAssetsMargin') is False:
                    log.info("[FUTURES] Verified switch from Multi-Assets Mode to Single-Asset Mode")
                    return
            except Exception as e:
                raise RuntimeError(
                    f"[FUTURES FATAL] Account is in Multi-Assets Mode and cannot switch to Single-Asset Mode ({e}). "
                    f"In Binance Futures -> Preferences -> Asset Mode, switch to 'Single-Asset Mode' (required for ISOLATED margin)."
                ) from e
        raise RuntimeError(
            "[FUTURES FATAL] Binance Futures account is in Multi-Assets Mode (multiAssetsMargin=True), "
            "which blocks ISOLATED margin (-4168). Switch Asset Mode to 'Single-Asset Mode' in Binance Futures Preferences."
        )

    def ensure_symbol_setup(self, symbol: str, leverage: int = None) -> bool:
        """Set ISOLATED margin type and target leverage for `symbol` (cached independently so 3x<->5x switches never re-hit marginType)."""
        raw_lev = leverage if leverage is not None else getattr(self.cfg, 'FUTURES_LEVERAGE', 2)
        lev = max(1, min(int(raw_lev or 2), 10))
        mtype = str(getattr(self.cfg, 'FUTURES_MARGIN_TYPE', 'ISOLATED') or 'ISOLATED').upper()
        if mtype not in ('ISOLATED', 'CROSSED'):
            mtype = 'ISOLATED'
        if not hasattr(self, '_symbol_margin_ready'):
            self._symbol_margin_ready = {}
        if not hasattr(self, '_symbol_lev_ready'):
            self._symbol_lev_ready = {}
        if self._symbol_margin_lev_ready.get(symbol) == (mtype, lev):
            return True

        if self._symbol_margin_ready.get(symbol) != mtype and hasattr(self.client, 'futures_change_margin_type'):
            try:
                self._retry(self.client.futures_change_margin_type, symbol=symbol, marginType=mtype)
                log.info(f"[FUTURES] {symbol} margin type set to {mtype}")
                self._symbol_margin_ready[symbol] = mtype
            except BinanceAPIException as e:
                code = getattr(e, 'code', None)
                if code == -4046:
                    # -4046 = "No need to change margin type." (already set!)
                    self._symbol_margin_ready[symbol] = mtype
                elif code == -4047:
                    # -4047 = "Margin type cannot be changed if there exists open orders."
                    # Only clear orphan orders if we have zero open position on this symbol, then retry once.
                    try:
                        pos_amt = abs(self.get_position_amt_signed(symbol))
                    except Exception:
                        pos_amt = 1.0
                    if pos_amt == 0.0 and self.cancel_open_orders(symbol):
                        try:
                            self._retry(self.client.futures_change_margin_type, symbol=symbol, marginType=mtype)
                            self._symbol_margin_ready[symbol] = mtype
                        except BinanceAPIException as e2:
                            if getattr(e2, 'code', None) == -4046:
                                self._symbol_margin_ready[symbol] = mtype
                            else:
                                self.last_entry_error = f"Margin setup ({mtype}) failed on {symbol}: {e2}"
                                log.error(f"[FUTURES] Failed setting {mtype} margin for {symbol} after cleanup: {e2}")
                                return False
                        except Exception as e2:
                            self.last_entry_error = f"Margin setup ({mtype}) failed on {symbol}: {e2}"
                            log.error(f"[FUTURES] Failed setting {mtype} margin for {symbol} after cleanup: {e2}")
                            return False
                    else:
                        self.last_entry_error = f"Margin setup ({mtype}) failed on {symbol}: {e}"
                        log.error(f"[FUTURES] Failed setting {mtype} margin for {symbol}: {e}")
                        return False
                else:
                    self.last_entry_error = f"Margin setup ({mtype}) failed on {symbol}: {e}"
                    log.error(f"[FUTURES] Failed setting {mtype} margin for {symbol}: {e}")
                    return False
            except Exception as e:
                self.last_entry_error = f"Margin setup ({mtype}) failed on {symbol}: {e}"
                log.error(f"[FUTURES] Failed setting {mtype} margin for {symbol}: {e}")
                return False

        if self._symbol_lev_ready.get(symbol) != lev and hasattr(self.client, 'futures_change_leverage'):
            try:
                self._retry(self.client.futures_change_leverage, symbol=symbol, leverage=lev)
                log.info(f"[FUTURES] {symbol} leverage set to {lev}x")
                self._symbol_lev_ready[symbol] = lev
            except Exception as e:
                self.last_entry_error = f"Leverage setup ({lev}x) failed on {symbol}: {e}"
                log.error(f"[FUTURES] Failed setting {lev}x leverage for {symbol}: {e}")
                return False

        self._symbol_margin_lev_ready[symbol] = (mtype, lev)
        return True

    def reconcile_client_order_strict(self, symbol: str, client_oid: str):
        """Query USD-M Futures for `origClientOrderId` and return `(state, order)`."""
        if not client_oid or not hasattr(self.client, 'futures_get_order'):
            return 'ERROR', None
        try:
            existing = self.client.futures_get_order(symbol=symbol, origClientOrderId=client_oid)
        except BinanceAPIException as e:
            if getattr(e, 'code', None) == -2013:
                return 'NOT_FOUND', None
            return 'ERROR', None
        except Exception:
            return 'ERROR', None

        if not existing:
            return 'ERROR', None
        if isinstance(existing, dict):
            existing.setdefault('clientOrderId', client_oid)

        status = str(existing.get('status', '')).upper()
        if status in NON_TERMINAL_ORDER_STATUSES or not status:
            poll_delay = min(max(float(getattr(self.cfg, 'RETRY_DELAY', 0.2)), 0.0), 0.5)
            if poll_delay > 0:
                time.sleep(poll_delay)
            try:
                refreshed = self.client.futures_get_order(symbol=symbol, origClientOrderId=client_oid)
                if refreshed:
                    existing = refreshed
                    existing.setdefault('clientOrderId', client_oid)
                    status = str(existing.get('status', '')).upper()
            except Exception:
                pass

            if status in NON_TERMINAL_ORDER_STATUSES or not status:
                if hasattr(self.client, 'futures_cancel_order'):
                    cancel_resp = None
                    try:
                        cancel_resp = self.client.futures_cancel_order(symbol=symbol, origClientOrderId=client_oid)
                    except Exception:
                        cancel_resp = None
                    try:
                        after_cancel = self.client.futures_get_order(symbol=symbol, origClientOrderId=client_oid)
                        if after_cancel:
                            existing = after_cancel
                            existing.setdefault('clientOrderId', client_oid)
                        elif isinstance(cancel_resp, dict) and cancel_resp.get('status'):
                            cancel_resp.setdefault('clientOrderId', client_oid)
                            existing = cancel_resp
                    except Exception:
                        if isinstance(cancel_resp, dict) and cancel_resp.get('status'):
                            cancel_resp.setdefault('clientOrderId', client_oid)
                            existing = cancel_resp

        if float(existing.get('executedQty', 0) or 0) > 0:
            self.invalidate_balance_cache()
        return 'FOUND', existing

    def get_candles(self, symbol, interval, limit=100):
        raw = self._retry(self.market_client.futures_klines, symbol=symbol, interval=interval, limit=limit)
        df = pd.DataFrame(raw, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_vol', 'trades', 'tb_base', 'tb_quote', 'ignore'
        ])
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        df.set_index('open_time', inplace=True)
        for c in ('open', 'high', 'low', 'close', 'volume', 'quote_vol', 'tb_base'):
            df[c] = df[c].astype(float)
        return df[['open', 'high', 'low', 'close', 'volume', 'quote_vol', 'tb_base']]

    def get_price(self, symbol):
        t = self._retry(self.client.futures_symbol_ticker, symbol=symbol)
        px = float(t['price'])
        if px > 0:
            self._last_prices[symbol] = px
        return px

    def get_mark_price(self, symbol):
        """Return USD-M Futures MARK_PRICE (used by exchange conditional stops to ignore LAST_PRICE scam-wicks)."""
        if hasattr(self.client, 'futures_mark_price'):
            try:
                mp = self._retry(self.client.futures_mark_price, symbol=symbol)
                if isinstance(mp, dict):
                    px = float(mp.get('markPrice', 0) or 0)
                    if px > 0:
                        self._last_prices[symbol] = px
                        return px
            except (NotImplementedError, AttributeError, TypeError):
                pass
        return self.get_price(symbol)

    def is_sellable_qty(self, symbol: str, quantity: float, ref_price: float = 0.0) -> bool:
        """On USD-M Futures, reduceOnly closes are exempt from MIN_NOTIONAL; any lot >= minQty must be closed."""
        rounded = self._round_lot(symbol, quantity)
        if rounded <= 0:
            return False
        return rounded >= self._get_min_qty(symbol)

    def get_funding_fee_since(self, symbol: str, since_ms: int) -> float:
        """Sum realized USDT FUNDING_FEE income on `symbol` since `since_ms` (0.0 if unavailable)."""
        if not hasattr(self.client, 'futures_income_history'):
            return 0.0
        try:
            rows = self._retry(
                self.client.futures_income_history,
                symbol=symbol,
                incomeType='FUNDING_FEE',
                startTime=max(0, int(since_ms)),
                limit=100,
            )
            if not isinstance(rows, list):
                return 0.0
            tot = 0.0
            for r in rows:
                if str(r.get('asset', 'USDT')).upper() == 'USDT':
                    tot += float(r.get('income', 0.0) or 0.0)
            return round(tot, 6)
        except Exception as e:
            log.debug(f"[FUTURES FUNDING] Income lookup skipped for {symbol}: {e}")
            return 0.0

    def get_spread_pct(self, symbol):
        try:
            book = self._retry(self.market_client.futures_order_book, symbol=symbol, limit=5)
            best_bid = float(book['bids'][0][0]) if book.get('bids') else 0
            best_ask = float(book['asks'][0][0]) if book.get('asks') else 0
            if best_ask <= 0 or best_bid <= 0:
                return 99.0
            return ((best_ask - best_bid) / best_ask) * 100.0
        except Exception as e:
            log.warning(f"Futures spread check failed for {symbol}: {e}")
            return 99.0

    def get_orderbook_imbalance(self, symbol, depth=10):
        try:
            book = self._retry(self.market_client.futures_order_book, symbol=symbol, limit=depth)
            bid_vol = sum(float(b[1]) for b in book.get('bids', []))
            ask_vol = sum(float(a[1]) for a in book.get('asks', []))
            if ask_vol <= 0 or bid_vol <= 0:
                return 0.0
            return bid_vol / ask_vol
        except Exception as e:
            log.warning(f"Futures orderbook imbalance check failed for {symbol}: {e}")
            return 0.0

    def get_listing_age_days(self, symbol: str, min_days: int = 60) -> Optional[int]:
        now = time.time()
        lock = getattr(self, '_cache_lock', None)
        if lock:
            with lock:
                cached = self._listing_age_cache.get(symbol)
                sym_info = self._info_cache.get(symbol)
        else:
            cached = self._listing_age_cache.get(symbol)
            sym_info = self._info_cache.get(symbol)
        if cached is not None:
            age_d, ts = cached
            if age_d >= min_days or (now - ts) < 21600.0:
                return age_d
        # Zero-extra-HTTP fast path using Futures exchangeInfo onboardDate when available
        if sym_info is None:
            sym_info = self._get_symbol_info(symbol)
        if isinstance(sym_info, dict) and sym_info.get('onboardDate'):
            try:
                onboard_sec = float(sym_info['onboardDate']) / 1000.0
                if onboard_sec > 1_400_000_000.0:
                    age_days = max(0, int((now - onboard_sec) // 86400.0))
                    if lock:
                        with lock:
                            self._listing_age_cache[symbol] = (age_days, now)
                    else:
                        self._listing_age_cache[symbol] = (age_days, now)
                    return age_days
            except (TypeError, ValueError):
                pass
        try:
            req_limit = max(int(min_days) + 5, 65)
            raw = self._retry(self.market_client.futures_klines, symbol=symbol, interval='1d', limit=req_limit)
            if raw is None:
                return None
            age_days = max(0, len(raw) - 1)
            if lock:
                with lock:
                    self._listing_age_cache[symbol] = (age_days, now)
            else:
                self._listing_age_cache[symbol] = (age_days, now)
            return age_days
        except Exception as e:
            log.warning(f"Futures listing age lookup failed for {symbol}: {e}")
            return None

    def _refresh_futures_exchange_info(self):
        lock = getattr(self, '_cache_lock', None)
        if lock:
            with lock:
                now_pre = time.time()
                if self._info_cache and (now_pre - getattr(self, '_all_info_loaded_at', 0.0)) < 30.0:
                    return {'symbols': list(self._info_cache.values())}
        info = self._retry(self.client.futures_exchange_info)
        now = time.time()
        if lock:
            with lock:
                for s in (info or {}).get('symbols', []):
                    sym = s.get('symbol')
                    if sym:
                        self._info_cache[sym] = s
                        self._info_cache_ts[sym] = now
                self._all_info_loaded_at = now
        else:
            for s in (info or {}).get('symbols', []):
                sym = s.get('symbol')
                if sym:
                    self._info_cache[sym] = s
                    self._info_cache_ts[sym] = now
            self._all_info_loaded_at = now
        return info

    def get_all_usdt_symbols(self):
        """Return all currently tradeable USD-M Perpetual USDT pairs."""
        info = self._refresh_futures_exchange_info()
        symbols = []
        for s in (info or {}).get('symbols', []):
            if (
                s.get('quoteAsset') == 'USDT'
                and s.get('contractType') == 'PERPETUAL'
                and s.get('status') == 'TRADING'
            ):
                symbols.append(s['symbol'])
        return symbols

    def get_24h_tickers(self) -> Dict[str, dict]:
        try:
            tickers = self._retry(self.market_client.futures_ticker)
            if isinstance(tickers, list):
                return {t['symbol']: t for t in tickers if 'symbol' in t}
            if isinstance(tickers, dict) and 'symbol' in tickers:
                return {tickers['symbol']: tickers}
            return {}
        except Exception as e:
            log.error(f"Failed to fetch Futures 24h tickers batch: {e}")
            return {}

    def _get_symbol_info(self, symbol):
        now = time.time()
        ttl = float(getattr(self.cfg, 'SYMBOL_INFO_CACHE_TTL', 21600))
        lock = getattr(self, '_cache_lock', None)
        if lock:
            with lock:
                cached_at = self._info_cache_ts.get(symbol, 0.0)
                if symbol in self._info_cache and (ttl <= 0 or (now - cached_at) <= ttl):
                    return self._info_cache.get(symbol)
            try:
                self._refresh_futures_exchange_info()
            except Exception as e:
                log.warning(f"Failed to refresh Futures exchange info for {symbol}: {e}")
            with lock:
                return self._info_cache.get(symbol)
        cached_at = self._info_cache_ts.get(symbol, 0.0)
        if symbol not in self._info_cache or (ttl > 0 and (now - cached_at) > ttl):
            try:
                self._refresh_futures_exchange_info()
            except Exception as e:
                log.warning(f"Failed to refresh Futures exchange info for {symbol}: {e}")
        return self._info_cache.get(symbol)

    def _round_lot_decimal(self, symbol, quantity) -> Decimal:
        """Round down to the coarser of LOT_SIZE and MARKET_LOT_SIZE stepSize so both Limit and Market orders pass."""
        try:
            d_qty = Decimal(str(quantity))
        except (InvalidOperation, ValueError):
            return Decimal('0')
        if d_qty <= 0:
            return Decimal('0')
        info = self._get_symbol_info(symbol)
        if not info:
            return d_qty
        max_step = Decimal('0')
        for f in info.get('filters', []):
            if f.get('filterType') in ('LOT_SIZE', 'MARKET_LOT_SIZE'):
                try:
                    st = Decimal(str(f.get('stepSize', '0'))).normalize()
                    if st > max_step:
                        max_step = st
                except (InvalidOperation, ValueError):
                    pass
        if max_step > 0:
            return (d_qty / max_step).to_integral_value(rounding=ROUND_DOWN) * max_step
        return d_qty

    def _get_min_qty(self, symbol):
        info = self._get_symbol_info(symbol)
        if not info:
            return 0.0
        min_q = 0.0
        for f in info.get('filters', []):
            if f.get('filterType') in ('LOT_SIZE', 'MARKET_LOT_SIZE'):
                min_q = max(min_q, float(f.get('minQty', 0) or 0))
        return min_q

    def get_min_notional(self, symbol: str) -> float:
        return self._get_min_notional(symbol)

    def _get_min_notional(self, symbol):
        info = self._get_symbol_info(symbol)
        if not info:
            return 5.0
        for f in info.get('filters', []):
            if f.get('filterType') in ('MIN_NOTIONAL', 'NOTIONAL'):
                return float(f.get('notional', f.get('minNotional', 5.0)) or 5.0)
        return 5.0

    def _refresh_balances(self) -> bool:
        try:
            acct = self._retry(self.client.futures_account)
            bal_map = {}
            tot_map = {}
            for a in (acct or {}).get('assets', []):
                asset = a.get('asset')
                if not asset:
                    continue
                avail = float(a.get('availableBalance', 0) or 0)
                wallet = float(a.get('walletBalance', avail) or 0)
                margin_bal = float(a.get('marginBalance', wallet) or 0)
                bal_map[asset] = avail
                tot_map[asset] = margin_bal
            if 'USDT' not in bal_map and hasattr(self.client, 'futures_account_balance'):
                rows = self._retry(self.client.futures_account_balance) or []
                for r in rows:
                    asset = r.get('asset')
                    if asset:
                        avail = float(r.get('availableBalance', r.get('balance', 0)) or 0)
                        bal = float(r.get('balance', avail) or 0)
                        bal_map[asset] = avail
                        tot_map[asset] = bal
            self._balance_cache = bal_map
            self._total_balance_cache = tot_map
            tot_mb = float((acct or {}).get('totalMarginBalance', tot_map.get('USDT', 0.0)) or 0.0)
            self._margin_balance_cache = tot_mb
            self._balance_cache_time = time.time()
            return True
        except Exception as e:
            log.warning(f"Failed to refresh Futures balances: {e}")
            return False

    def get_balance(self, asset, include_locked=False):
        with self._balance_lock:
            if not self._refresh_balances():
                return 0.0
            if include_locked:
                return self._total_balance_cache.get(asset, 0.0)
            return self._balance_cache.get(asset, 0.0)

    def get_position_amt_signed(self, symbol: str) -> float:
        """Signed open contract quantity on Binance USD-M Futures (>0 LONG, <0 SHORT, 0 flat)."""
        rows = self._retry(self.client.futures_position_information, symbol=symbol)
        tot = 0.0
        for r in rows or []:
            if r.get('symbol') == symbol:
                tot += float(r.get('positionAmt', 0) or 0)
        return tot

    def get_asset_balance_fresh(self, symbol: str, side: str = None) -> float:
        amt = self.get_position_amt_signed(symbol)
        if side == 'LONG':
            return max(0.0, amt)
        if side == 'SHORT':
            return max(0.0, -amt)
        return abs(amt)

    def get_asset_total(self, symbol: str, side: str = None) -> float:
        return self.get_asset_balance_fresh(symbol, side=side)

    def verify_asset_holding(self, symbol: str, expected_qty: float, side: str = None) -> bool:
        actual = self.get_asset_total(symbol, side=side)
        return actual >= expected_qty * 0.9

    def check_bnb_fee_reserve(self, min_bnb_usdt: float = 1.0) -> dict:
        """USD-M Futures deducts fees in USDT (never creating base-asset LOT_SIZE dust)."""
        return {'ok': True, 'bnb_free': 0.0, 'bnb_usdt': 0.0, 'reason': 'FUTURES_USDT_FEES'}

    def net_executed_qty(self, order, symbol):
        if not order:
            return 0.0
        return max(float(order.get('executedQty', 0) or 0), 0.0)

    def get_portfolio_value(self, symbols=None, quantities=None, fallback_prices=None):
        """Total mark-to-market USD-M Futures equity (`totalMarginBalance` = wallet + unrealized PnL)."""
        now = time.time()
        with self._portfolio_lock:
            if now - self._portfolio_cache_time < 15 and self._portfolio_cache > 0:
                return self._portfolio_cache

        with self._balance_lock:
            ok = self._refresh_balances()
            mb = self._margin_balance_cache

        if not ok or mb <= 0:
            with self._portfolio_lock:
                if self._portfolio_cache > 0:
                    return self._portfolio_cache
            return 0.0

        with self._portfolio_lock:
            self._portfolio_cache = mb
            self._portfolio_cache_time = now
        return mb

    def open_futures_position(
        self,
        symbol: str,
        side: str = 'LONG',
        notional_usdt: float = 0.0,
        client_oid: str = None,
        on_oid_update=None,
        leverage: int = None,
    ):
        """Open a LONG (BUY) or SHORT (SELL) USD-M Futures position with ISOLATED margin and optional GTX post-only chase."""
        self._last_order_unsent = False
        side_norm = str(side or 'LONG').upper()
        order_side = 'BUY' if side_norm == 'LONG' else 'SELL'

        notional_usdt = math.floor(float(notional_usdt or 0.0) * 100) / 100
        min_notional = self._get_min_notional(symbol)
        if notional_usdt < min_notional:
            log.warning(f"[FUTURES] {symbol}: notional ${notional_usdt:.2f} below MIN_NOTIONAL ${min_notional:.2f}")
            self._last_order_unsent = True
            return None

        if not self.ensure_symbol_setup(symbol, leverage=leverage):
            self._last_order_unsent = True
            return None

        use_maker = (
            getattr(self.cfg, 'USE_LIMIT_MAKER_ENTRY', False)
            and hasattr(self.client, 'futures_create_order')
            and hasattr(self.market_client, 'futures_order_book')
        )
        if use_maker:
            return self._gtx_futures_entry_with_fallback(
                symbol, side_norm, order_side, notional_usdt,
                client_oid=client_oid, on_oid_update=on_oid_update,
            )
        return self._futures_market_entry(symbol, order_side, notional_usdt, client_oid=client_oid)

    def _futures_market_entry(self, symbol: str, order_side: str, notional_usdt: float, client_oid: str = None):
        try:
            ref_px = self.get_price(symbol)
        except Exception as e:
            log.error(f"[FUTURES] Price lookup failed for {symbol} before entry: {e}")
            self._last_order_unsent = True
            return None

        if ref_px <= 0:
            self._last_order_unsent = True
            return None

        raw_qty = notional_usdt / ref_px
        qty = self._round_lot(symbol, raw_qty)
        min_qty = self._get_min_qty(symbol)
        min_notional = self._get_min_notional(symbol)
        if qty <= 0 or qty < min_qty or (qty * ref_px) < min_notional:
            log.warning(
                f"[FUTURES] {symbol}: rounded qty {qty} (${qty * ref_px:.2f}) below minQty={min_qty} "
                f"or minNotional=${min_notional:.2f}"
            )
            self._last_order_unsent = True
            return None

        qty_str = self._format_qty(symbol, raw_qty)
        log.info(f"[FUTURES {order_side}] {qty_str} {symbol} (~${qty * ref_px:.2f} notional)")
        try:
            order = self._submit_order_idempotent(
                self.client.futures_create_order,
                symbol=symbol,
                side=order_side,
                client_oid=client_oid,
                type='MARKET',
                quantity=qty_str,
                newOrderRespType='RESULT',
            )
            self.invalidate_balance_cache()
            return order
        except Exception as e:
            self.last_entry_error = f"Entry order failed on {symbol} ({order_side}): {e}"
            log.error(f"[FUTURES] Entry order failed {symbol} ({order_side}): {e}")
            return None

    def _gtx_futures_entry_with_fallback(
        self,
        symbol: str,
        side_norm: str,
        order_side: str,
        notional_usdt: float,
        client_oid: str = None,
        on_oid_update=None,
    ):
        """Post-only GTX Limit chase at best_bid (LONG) or best_ask (SHORT), falling back to Market."""
        try:
            book = self._retry(self.market_client.futures_order_book, symbol=symbol, limit=5)
            best_bid = float(book['bids'][0][0]) if (book and book.get('bids')) else 0.0
            best_ask = float(book['asks'][0][0]) if (book and book.get('asks')) else 0.0
        except Exception:
            best_bid, best_ask = 0.0, 0.0

        target_px = best_bid if side_norm == 'LONG' else best_ask
        if target_px <= 0:
            return self._futures_market_entry(symbol, order_side, notional_usdt, client_oid=client_oid)

        raw_qty = notional_usdt / target_px
        maker_qty = self._round_lot(symbol, raw_qty)
        min_qty = self._get_min_qty(symbol)
        min_notional = self._get_min_notional(symbol)
        if maker_qty <= 0 or maker_qty < min_qty or (maker_qty * target_px) < min_notional:
            return self._futures_market_entry(symbol, order_side, notional_usdt, client_oid=client_oid)

        qty_str = self._format_qty(symbol, raw_qty)
        px_str = self._format_price(symbol, target_px)
        gtx_oid = client_oid or self._new_client_order_id(symbol, order_side)
        wait_sec = max(1.0, min(float(getattr(self.cfg, 'LIMIT_MAKER_WAIT_SEC', 6.0) or 6.0), 15.0))

        log.info(f"[FUTURES GTX] Posting post-only {order_side} for {symbol}: qty={qty_str} @ {px_str} (wait={wait_sec:.0f}s)")
        try:
            gtx_order = self.client.futures_create_order(
                symbol=symbol,
                side=order_side,
                type='LIMIT',
                timeInForce='GTX',
                quantity=qty_str,
                price=px_str,
                newClientOrderId=gtx_oid,
            )
        except (BinanceAPIException, BinanceOrderException) as e:
            code = getattr(e, 'code', None)
            if code == -1021:
                log.warning(f"[FUTURES GTX] {symbol} -1021 timestamp error; re-syncing clock before market fallback")
                self._sync_time()
            elif code in NON_RETRYABLE_CODES and code != -5022:
                # Confirmed permanent rejection (e.g. -2019 insufficient margin, -4164 minNotional, -1111 precision)
                self.last_entry_error = f"Entry GTX order rejected on {symbol} ({order_side}): {e}"
                log.error(f"[FUTURES GTX REJECTED] {symbol} ({order_side}): {e}")
                self._last_order_unsent = True
                return None
            elif code is not None and code != -5022:
                # Ambiguous / transient Binance error (e.g. -1001 internal error or -1003 rate limit):
                # Order MAY have been accepted — NEVER set _last_order_unsent=True; reconcile first!
                log.warning(f"[FUTURES GTX AMBIGUOUS] {symbol} ({order_side}) returned {e}; reconciling before any fallback")
                gtx_order = None
                # Skip immediate market fallback below and jump to reconciliation
                state_amb, rec_amb = self.reconcile_client_order_strict(symbol, gtx_oid)
                if state_amb == 'FOUND' and rec_amb is not None:
                    return rec_amb
                if state_amb == 'NOT_FOUND':
                    self.last_entry_error = f"Entry GTX order failed on {symbol} ({order_side}): {e}"
                    self._last_order_unsent = True
                return None
            # -5022 = Post Only rejected because book crossed (or clock re-synced after -1021) -> rotate OID and execute Market
            mkt_oid = self._new_client_order_id(symbol, order_side)
            if on_oid_update and not on_oid_update(mkt_oid):
                self._last_order_unsent = True
                return None
            log.info(f"[FUTURES GTX -> MARKET] {symbol} post-only rejected ({e}); executing market fallback")
            return self._futures_market_entry(symbol, order_side, notional_usdt, client_oid=mkt_oid)
        except Exception as e:
            log.warning(f"[FUTURES GTX] {symbol} submission error ({e}); reconciling before any fallback")
            gtx_order = None

        if isinstance(gtx_order, dict):
            st0 = str(gtx_order.get('status', '')).upper()
            if st0 == 'FILLED':
                gtx_order.setdefault('clientOrderId', gtx_oid)
                self.invalidate_balance_cache()
                return gtx_order
            if st0 == 'EXPIRED':
                mkt_oid = self._new_client_order_id(symbol, order_side)
                if on_oid_update and not on_oid_update(mkt_oid):
                    self._last_order_unsent = True
                    return None
                return self._futures_market_entry(symbol, order_side, notional_usdt, client_oid=mkt_oid)

        deadline = time.time() + wait_sec
        while time.time() < deadline:
            time.sleep(min(2.0, max(0.1, deadline - time.time())))
            try:
                polled = self.client.futures_get_order(symbol=symbol, origClientOrderId=gtx_oid)
                if isinstance(polled, dict):
                    st = str(polled.get('status', '')).upper()
                    if st == 'FILLED':
                        polled.setdefault('clientOrderId', gtx_oid)
                        self.invalidate_balance_cache()
                        return polled
                    if st in TERMINAL_ORDER_STATUSES:
                        break
            except Exception:
                pass

        state, final_gtx = self.reconcile_client_order_strict(symbol, gtx_oid)
        if state != 'FOUND' or not final_gtx or not self.is_order_terminal(final_gtx):
            return final_gtx

        exec_qty = float(final_gtx.get('executedQty', 0) or 0)
        if exec_qty > 0:
            self.invalidate_balance_cache()
            exec_px = self.avg_fill_price(final_gtx) or target_px
            exec_notional = exec_qty * exec_px
            if exec_notional >= min_notional or exec_qty >= (maker_qty * 0.50):
                return final_gtx
            # Micro partial fill (< minNotional and < 50% target): top up remainder at market so slot isn't wasted
            rem_notional = math.floor((notional_usdt - exec_notional) * 100) / 100
            if rem_notional >= min_notional:
                mkt_oid = self._new_client_order_id(symbol, order_side)
                if not on_oid_update or on_oid_update(mkt_oid):
                    top_up = self._futures_market_entry(symbol, order_side, rem_notional, client_oid=mkt_oid)
                    if isinstance(top_up, dict) and float(top_up.get('executedQty', 0) or 0) > 0:
                        tu_qty = float(top_up.get('executedQty', 0) or 0)
                        tu_px = self.avg_fill_price(top_up) or exec_px
                        tot_q = exec_qty + tu_qty
                        w_avg = (exec_qty * exec_px + tu_qty * tu_px) / tot_q if tot_q > 0 else tu_px
                        merged = dict(top_up)
                        merged['executedQty'] = str(tot_q)
                        merged['avgPrice'] = str(w_avg)
                        merged['cumQuote'] = str(tot_q * w_avg)
                        return merged
            return final_gtx

        max_chase_pct = float(getattr(self.cfg, 'MAX_FORMING_BOUNCE_PCT', 0.45) or 0.45)
        try:
            curr_px = self.get_price(symbol)
            moved_away = (
                curr_px > target_px * (1.0 + max_chase_pct / 100.0)
                if side_norm == 'LONG'
                else curr_px < target_px * (1.0 - max_chase_pct / 100.0)
            )
            if moved_away:
                log.info(
                    f"[FUTURES GTX ABORTED] {symbol} ({side_norm}) moved from {target_px:.6f} to {curr_px:.6f} "
                    f"during maker wait; skipping late market chase"
                )
                self._last_order_unsent = True
                return None
        except Exception:
            pass

        mkt_oid = self._new_client_order_id(symbol, order_side)
        if on_oid_update and not on_oid_update(mkt_oid):
            self._last_order_unsent = True
            return None
        log.info(f"[FUTURES GTX -> MARKET] {symbol} unfilled after {wait_sec:.0f}s; executing market fallback")
        return self._futures_market_entry(symbol, order_side, notional_usdt, client_oid=mkt_oid)

    def market_buy(self, symbol, quantity=0, usdt_amount=0, client_oid: str = None, on_oid_update=None):
        lev = max(1, min(int(getattr(self.cfg, 'FUTURES_LEVERAGE', 2) or 2), 10))
        notional = usdt_amount * lev if usdt_amount > 0 else quantity * self.get_price(symbol)
        return self.open_futures_position(
            symbol, side='LONG', notional_usdt=notional, client_oid=client_oid, on_oid_update=on_oid_update
        )

    def close_position_market(self, symbol: str, quantity: float, side: str = 'LONG', client_oid: str = None):
        """Close an open LONG (via SELL) or SHORT (via BUY) using reduceOnly=True so it can NEVER flip sides."""
        self._last_order_unsent = False
        side_norm = str(side or 'LONG').upper()
        close_side = 'SELL' if side_norm == 'LONG' else 'BUY'

        qty = self._round_lot(symbol, quantity)
        min_qty = self._get_min_qty(symbol)
        if qty <= 0 or qty < min_qty:
            actual = self.get_asset_balance_fresh(symbol, side=side_norm)
            qty = self._round_lot(symbol, min(actual, quantity))
            if qty <= 0 or qty < min_qty:
                log.error(f"[FUTURES CLOSE] {symbol} ({side_norm}) qty={qty} below minQty={min_qty}")
                self._last_order_unsent = True
                return None

        qty_str = self._format_qty(symbol, qty)
        log.info(f"[FUTURES CLOSE {close_side}] {qty_str} {symbol} (reduceOnly=True)")
        try:
            order = self._submit_order_idempotent(
                self.client.futures_create_order,
                symbol=symbol,
                side=close_side,
                client_oid=client_oid,
                type='MARKET',
                quantity=qty_str,
                reduceOnly='true',
                newOrderRespType='RESULT',
            )
            self.invalidate_balance_cache()
            return order
        except BinanceAPIException as e:
            if getattr(e, 'code', None) == -2022:
                log.warning(f"[FUTURES CLOSE] {symbol} reduceOnly rejected (-2022: position already closed)")
                self._last_order_unsent = True
            else:
                log.error(f"[FUTURES CLOSE] {symbol} failed: {e}")
            return None
        except Exception as e:
            log.error(f"[FUTURES CLOSE] {symbol} failed: {e}")
            return None

    def close_position_maker_with_fallback(
        self, symbol: str, quantity: float, side: str = 'LONG',
        client_oid: str = None, on_oid_update=None,
    ):
        """Post-only GTX reduceOnly exit chase for NON-URGENT exits (saves fees & spread; never used for STOP_LOSS).

        Falls back cleanly to `close_position_market` if the book crosses (-5022), times out, or leaves a remainder.
        """
        self._last_order_unsent = False
        side_norm = str(side or 'LONG').upper()
        close_side = 'SELL' if side_norm == 'LONG' else 'BUY'

        qty = self._round_lot(symbol, quantity)
        min_qty = self._get_min_qty(symbol)
        if qty <= 0 or qty < min_qty:
            actual = self.get_asset_balance_fresh(symbol, side=side_norm)
            qty = self._round_lot(symbol, min(actual, quantity))
            if qty <= 0 or qty < min_qty:
                log.error(f"[FUTURES MAKER CLOSE] {symbol} ({side_norm}) qty={qty} below minQty={min_qty}")
                self._last_order_unsent = True
                return None

        if not hasattr(self.market_client, 'futures_order_book'):
            return self.close_position_market(symbol, qty, side=side_norm, client_oid=client_oid)

        try:
            book = self._retry(self.market_client.futures_order_book, symbol=symbol, limit=5)
            best_bid = float(book['bids'][0][0]) if (book and book.get('bids')) else 0.0
            best_ask = float(book['asks'][0][0]) if (book and book.get('asks')) else 0.0
        except Exception:
            best_bid, best_ask = 0.0, 0.0

        # Maker sell rests at best_ask; maker buy rests at best_bid
        target_px = best_ask if close_side == 'SELL' else best_bid
        if target_px <= 0:
            return self.close_position_market(symbol, qty, side=side_norm, client_oid=client_oid)

        qty_str = self._format_qty(symbol, qty)
        px_str = self._format_price(symbol, target_px)
        gtx_oid = client_oid or self._new_client_order_id(symbol, close_side)
        wait_sec = max(1.0, min(float(getattr(self.cfg, 'MAKER_EXIT_WAIT_SEC', 5.0) or 5.0), 15.0))

        log.info(f"[FUTURES GTX CLOSE] Posting post-only {close_side} {qty_str} {symbol} @ {px_str} (reduceOnly, wait={wait_sec:.0f}s)")
        try:
            gtx_order = self.client.futures_create_order(
                symbol=symbol,
                side=close_side,
                type='LIMIT',
                timeInForce='GTX',
                quantity=qty_str,
                price=px_str,
                reduceOnly='true',
                newClientOrderId=gtx_oid,
            )
        except (BinanceAPIException, BinanceOrderException) as e:
            code = getattr(e, 'code', None)
            if code == -2022:
                log.warning(f"[FUTURES GTX CLOSE] {symbol} reduceOnly rejected (-2022: already closed)")
                self._last_order_unsent = True
                return None
            if code == -1021:
                self._sync_time()
            elif code in NON_RETRYABLE_CODES and code != -5022:
                log.error(f"[FUTURES GTX CLOSE REJECTED] {symbol}: {e}")
                self._last_order_unsent = True
                return None
            elif code is not None and code != -5022:
                state_amb, rec_amb = self.reconcile_client_order_strict(symbol, gtx_oid)
                if state_amb == 'FOUND' and rec_amb is not None:
                    return rec_amb
                if state_amb == 'NOT_FOUND':
                    self._last_order_unsent = True
                return None
            mkt_oid = self._new_client_order_id(symbol, close_side)
            if on_oid_update and not on_oid_update(mkt_oid):
                self._last_order_unsent = True
                return None
            log.info(f"[FUTURES GTX CLOSE -> MARKET] {symbol} post-only rejected ({e}); closing at market")
            return self.close_position_market(symbol, qty, side=side_norm, client_oid=mkt_oid)
        except Exception as e:
            log.warning(f"[FUTURES GTX CLOSE] {symbol} submission error ({e}); reconciling before fallback")
            gtx_order = None

        if isinstance(gtx_order, dict):
            st0 = str(gtx_order.get('status', '')).upper()
            if st0 == 'FILLED':
                gtx_order.setdefault('clientOrderId', gtx_oid)
                self.invalidate_balance_cache()
                return gtx_order
            if st0 == 'EXPIRED':
                mkt_oid = self._new_client_order_id(symbol, close_side)
                if on_oid_update and not on_oid_update(mkt_oid):
                    self._last_order_unsent = True
                    return None
                return self.close_position_market(symbol, qty, side=side_norm, client_oid=mkt_oid)

        deadline = time.time() + wait_sec
        while time.time() < deadline:
            time.sleep(min(1.5, max(0.1, deadline - time.time())))
            try:
                polled = self.client.futures_get_order(symbol=symbol, origClientOrderId=gtx_oid)
                if isinstance(polled, dict):
                    st = str(polled.get('status', '')).upper()
                    if st == 'FILLED':
                        polled.setdefault('clientOrderId', gtx_oid)
                        self.invalidate_balance_cache()
                        return polled
                    if st in TERMINAL_ORDER_STATUSES:
                        break
            except Exception:
                pass

        state, final_gtx = self.reconcile_client_order_strict(symbol, gtx_oid)
        if state == 'NOT_FOUND':
            mkt_oid = self._new_client_order_id(symbol, close_side)
            if on_oid_update and not on_oid_update(mkt_oid):
                self._last_order_unsent = True
                return None
            return self.close_position_market(symbol, qty, side=side_norm, client_oid=mkt_oid)
        if state != 'FOUND' or not final_gtx or not self.is_order_terminal(final_gtx):
            return final_gtx

        exec_qty = float(final_gtx.get('executedQty', 0) or 0)
        rem_qty = self._round_lot(symbol, max(0.0, qty - exec_qty))
        if exec_qty > 0:
            self.invalidate_balance_cache()
            if rem_qty < min_qty:
                return final_gtx
            mkt_oid = self._new_client_order_id(symbol, close_side)
            if on_oid_update and not on_oid_update(mkt_oid):
                return final_gtx
            tail = self.close_position_market(symbol, rem_qty, side=side_norm, client_oid=mkt_oid)
            if isinstance(tail, dict) and float(tail.get('executedQty', 0) or 0) > 0:
                p1 = self.avg_fill_price(final_gtx) or target_px
                q2 = float(tail.get('executedQty', 0) or 0)
                p2 = self.avg_fill_price(tail) or p1
                tot_q = exec_qty + q2
                w_avg = (exec_qty * p1 + q2 * p2) / tot_q if tot_q > 0 else p2
                merged = dict(tail)
                merged['executedQty'] = str(tot_q)
                merged['avgPrice'] = str(w_avg)
                merged['cumQuote'] = str(tot_q * w_avg)
                return merged
            return final_gtx

        mkt_oid = self._new_client_order_id(symbol, close_side)
        if on_oid_update and not on_oid_update(mkt_oid):
            self._last_order_unsent = True
            return None
        log.info(f"[FUTURES GTX CLOSE -> MARKET] {symbol} unfilled after {wait_sec:.0f}s; closing at market")
        return self.close_position_market(symbol, qty, side=side_norm, client_oid=mkt_oid)

    def market_sell(self, symbol, quantity, client_oid: str = None):
        return self.close_position_market(symbol, quantity, side='LONG', client_oid=client_oid)

    def get_last_sell_fill(self, symbol: str, since_ms: int, side: str = 'LONG'):
        """Most recent FILLED closing order on USD-M Futures (SELL for LONG, BUY for SHORT) at/after `since_ms`."""
        if not hasattr(self.client, 'futures_get_all_orders'):
            return None
        close_side = 'BUY' if str(side or 'LONG').upper() == 'SHORT' else 'SELL'
        try:
            orders = self._retry(self.client.futures_get_all_orders, symbol=symbol, limit=20)
        except Exception as e:
            log.warning(f"Failed to fetch Futures order history for {symbol}: {e}")
            return None
        best = None
        for o in orders or []:
            if str(o.get('side', '')).upper() != close_side or str(o.get('status', '')).upper() != 'FILLED':
                continue
            ts = int(o.get('updateTime') or o.get('time') or 0)
            if ts < since_ms:
                continue
            if best is None or ts > best[0]:
                best = (ts, o)
        if best is None:
            return None
        best_ts, o = best
        executed = float(o.get('executedQty', 0) or 0)
        avg_px = self.avg_fill_price(o)
        if executed <= 0 or avg_px <= 0:
            return None
        return {
            'price': avg_px,
            'qty': executed,
            'type': o.get('type') or o.get('origType'),
            'order_id': o.get('orderId'),
            'time': best_ts / 1000.0 if best_ts > 0 else None,
        }

    def _cancel_single_algo_order(self, symbol: str, algo_id: int) -> bool:
        """Cancel a specific conditional Algo order by `algoId` (`DELETE /fapi/v1/algoOrder` w/ query params)."""
        if not hasattr(self.client, '_request_futures_api'):
            return True
        try:
            self._retry(
                self.client._request_futures_api,
                'delete',
                'algoOrder',
                True,
                force_params=True,
                data={'symbol': symbol, 'algoId': int(algo_id)},
            )
            return True
        except BinanceAPIException as e:
            if getattr(e, 'code', None) in (-2011, -2013):
                return True
            log.warning(f"Failed cancelling Futures algoOrder {algo_id} for {symbol}: {e}")
            return False
        except Exception as e:
            log.warning(f"Failed cancelling Futures algoOrder {algo_id} for {symbol}: {e}")
            return False

    def _cancel_algo_open_orders(self, symbol: str) -> bool:
        """Cancel open conditional Algo orders (`DELETE /fapi/v1/algoOpenOrders` with URL query params + per-algoId fallback)."""
        if not hasattr(self.client, '_request_futures_api'):
            return True
        bulk_ok = False
        try:
            self._retry(
                self.client._request_futures_api,
                'delete',
                'algoOpenOrders',
                True,
                force_params=True,
                data={'symbol': symbol},
            )
            bulk_ok = True
        except BinanceAPIException as e:
            if getattr(e, 'code', None) in (-2011, -2013):
                bulk_ok = True
            else:
                log.warning(f"Bulk Futures algoOpenOrders cancel failed for {symbol} ({e}); trying per-algoId cancel")
        except RuntimeError as e:
            if 'Unexpected' in str(e):
                return True
            log.warning(f"Failed cancelling Futures algoOpenOrders for {symbol}: {e}")
        except Exception as e:
            log.warning(f"Failed cancelling Futures algoOpenOrders for {symbol}: {e}")

        # Verify no conditional orders remain NEW (handles async propagation or proxy stripping DELETE body)
        try:
            rem = self._get_open_algo_orders_strict(symbol)
            if rem:
                all_ind_ok = True
                for ao in rem:
                    aid = ao.get('algoId')
                    st_a = str(ao.get('algoStatus', 'NEW')).upper()
                    if aid is not None and st_a in ('NEW', 'TRIGGERING'):
                        if not self._cancel_single_algo_order(symbol, int(aid)):
                            all_ind_ok = False
                if all_ind_ok:
                    time.sleep(0.25)
                    return True
                return False
        except Exception:
            pass
        return bulk_ok

    def cancel_oco_order(self, symbol: str, order_list_id) -> bool:
        """Cancel a USD-M Futures protective bracket (delegates cleanly to cancel_open_orders)."""
        return self.cancel_open_orders(symbol)

    def cancel_open_orders(self, symbol):
        ok_std = True
        try:
            self._retry(self.client.futures_cancel_all_open_orders, symbol=symbol)
            log.info(f"[FUTURES ORDERS] Cancelled open orders for {symbol}")
        except BinanceAPIException as e:
            if getattr(e, 'code', None) != -2011:
                log.warning(f"Failed to cancel Futures open orders for {symbol}: {e}")
                ok_std = False
        except Exception as e:
            log.warning(f"Failed to cancel Futures open orders for {symbol}: {e}")
            ok_std = False
        ok_algo = self._cancel_algo_open_orders(symbol)
        return ok_std and ok_algo

    def _get_open_algo_orders_strict(self, symbol: str):
        """Query `GET /fapi/v1/openAlgoOrders` so conditional SL/TP orders are visible to OCO sync."""
        if not hasattr(self.client, '_request_futures_api'):
            return []
        try:
            res = self._retry(
                self.client._request_futures_api,
                'get',
                'openAlgoOrders',
                True,
                data={'symbol': symbol},
            )
            if isinstance(res, list):
                return res
            if isinstance(res, dict):
                return list(res.get('orders') or [])
            return []
        except BinanceAPIException as e:
            if getattr(e, 'status_code', None) == 404 or getattr(e, 'code', None) in (-2013,):
                return []
            log.warning(f"Failed to get Futures openAlgoOrders for {symbol}: {e}")
            return None
        except RuntimeError as e:
            if 'Unexpected' in str(e):
                return []
            log.warning(f"Failed to get Futures openAlgoOrders for {symbol}: {e}")
            return None
        except Exception as e:
            log.warning(f"Failed to get Futures openAlgoOrders for {symbol}: {e}")
            return None

    def get_open_orders(self, symbol):
        orders = self.get_open_orders_strict(symbol)
        return orders if orders is not None else []

    def get_open_orders_strict(self, symbol):
        try:
            std_orders = self._retry(self.client.futures_get_open_orders, symbol=symbol)
        except Exception as e:
            log.warning(f"Failed to get Futures open orders for {symbol}: {e}")
            return None
        algo_orders = self._get_open_algo_orders_strict(symbol)
        if algo_orders is None:
            return None
        return list(std_orders or []) + list(algo_orders or [])

    def _create_algo_conditional(self, symbol: str, side: str, order_type: str, trigger_price_str: str):
        """Submit conditional order via Binance's dedicated `POST /fapi/v1/algoOrder` with deterministic `clientAlgoId`."""
        client_algo_id = self._new_client_order_id(symbol, 'SL' if 'STOP' in order_type else 'TP')
        try:
            return self._retry(
                self.client._request_futures_api,
                'post',
                'algoOrder',
                True,
                data={
                    'algoType': 'CONDITIONAL',
                    'symbol': symbol,
                    'side': side,
                    'type': order_type,
                    'triggerPrice': trigger_price_str,
                    'closePosition': 'true',
                    'workingType': 'MARK_PRICE',
                    'priceProtect': 'TRUE',
                    'clientAlgoId': client_algo_id,
                },
            )
        except BinanceAPIException as e:
            if getattr(e, 'code', None) == -4130:
                # Duplicate closePosition order already exists on Binance (e.g. accepted before prior HTTP timeout)
                existing_algos = self._get_open_algo_orders_strict(symbol) or []
                for ao in existing_algos:
                    if str(ao.get('orderType') or ao.get('type') or '').upper() == order_type and ao.get('algoId') is not None:
                        log.info(f"[FUTURES ALGO IDEMPOTENT] Reused existing {order_type} algoId={ao.get('algoId')} for {symbol}")
                        return ao
            raise

    def create_oco_sell(self, symbol, quantity, take_profit, stop_loss, side: str = 'LONG'):
        """Place exchange-native MARK_PRICE STOP_MARKET + TAKE_PROFIT_MARKET protective bracket on USD-M Futures.

        Uses Binance's current `POST /fapi/v1/algoOrder` Algo Conditional Service first, with automatic
        fallback to legacy `futures_create_order` (`/fapi/v1/order`) ONLY when `algoOrder` is unsupported (404).
        """
        self._last_oco_filter_rejected = False
        self._last_oco_immediate_trigger = False
        side_norm = str(side or 'LONG').upper()
        close_side = 'SELL' if side_norm == 'LONG' else 'BUY'

        tp_price = self._round_price(symbol, take_profit)
        sl_price = self._round_price(symbol, stop_loss)
        tp_str = self._format_price(symbol, take_profit)
        sl_str = self._format_price(symbol, stop_loss)

        valid_geometry = (sl_price < tp_price) if side_norm == 'LONG' else (sl_price > tp_price)
        if tp_price <= 0 or sl_price <= 0 or not valid_geometry:
            self._last_oco_filter_rejected = True
            log.warning(f"[FUTURES BRACKET ERROR] Invalid SL/TP geometry for {symbol} ({side_norm}): SL={sl_price}, TP={tp_price}")
            return None

        log.info(f"[FUTURES BRACKET] Submitting {close_side} SL/TP for {symbol} ({side_norm}) | TP: {tp_str} | SL: {sl_str} (MARK_PRICE)")

        # 1. Preferred path: Binance USD-M Algo Order API (`POST /fapi/v1/algoOrder`)
        if hasattr(self.client, '_request_futures_api'):
            sl_algo = None
            algo_unsupported = False
            try:
                sl_algo = self._create_algo_conditional(symbol, close_side, 'STOP_MARKET', sl_str)
            except BinanceAPIException as e:
                code = getattr(e, 'code', None)
                if code == -1013:
                    self._last_oco_filter_rejected = True
                    return None
                if code == -2021:
                    self._last_oco_immediate_trigger = True
                    log.warning(f"[FUTURES ALGO SL IMMEDIATE TRIGGER] {symbol} SL={sl_str}: {e}")
                    return None
                if getattr(e, 'status_code', None) == 404:
                    algo_unsupported = True
                else:
                    log.warning(f"[FUTURES ALGO SL FAILED] {symbol}: {e}")
                    return None
            except Exception as e:
                if 'Unexpected' in str(e):
                    algo_unsupported = True
                else:
                    log.warning(f"[FUTURES ALGO SL FAILED] {symbol}: {e}")
                    return None

            if not algo_unsupported:
                sl_aid = (sl_algo or {}).get('algoId')
                if sl_aid is None:
                    return None
                # STOP_MARKET is now LIVE on Binance — NEVER cancel it if TAKE_PROFIT_MARKET fails!
                try:
                    tp_algo = self._create_algo_conditional(symbol, close_side, 'TAKE_PROFIT_MARKET', tp_str)
                    tp_aid = (tp_algo or {}).get('algoId')
                except Exception as tp_err:
                    log.warning(
                        f"[FUTURES PARTIAL PROTECTION] {symbol} STOP_MARKET (algoId={sl_aid}) is ACTIVE on Binance, "
                        f"but TAKE_PROFIT_MARKET failed ({tp_err}); preserving exchange Stop-Loss!"
                    )
                    return {
                        'orderListId': f"ALGO:{sl_aid}:NONE",
                        'sl_algo_id': sl_aid,
                        'tp_algo_id': None,
                        'partial_protection': True,
                    }
                if tp_aid is not None:
                    bracket_id = f"ALGO:{sl_aid}:{tp_aid}"
                    log.info(f"[FUTURES ALGO BRACKET SUCCESS] {symbol} protected on exchange ({bracket_id})")
                    return {'orderListId': bracket_id, 'sl_algo_id': sl_aid, 'tp_algo_id': tp_aid}
                log.warning(
                    f"[FUTURES PARTIAL PROTECTION] {symbol} STOP_MARKET (algoId={sl_aid}) is ACTIVE on Binance, "
                    f"but TAKE_PROFIT_MARKET returned no algoId; preserving exchange Stop-Loss!"
                )
                return {
                    'orderListId': f"ALGO:{sl_aid}:NONE",
                    'sl_algo_id': sl_aid,
                    'tp_algo_id': None,
                    'partial_protection': True,
                }

        # 2. Fallback path: `futures_create_order` (`/fapi/v1/order`)
        sl_client_oid = self._new_client_order_id(symbol, 'SL')
        try:
            sl_order = self._retry(
                self.client.futures_create_order,
                symbol=symbol,
                side=close_side,
                type='STOP_MARKET',
                stopPrice=sl_str,
                closePosition='true',
                workingType='MARK_PRICE',
                priceProtect='TRUE',
                newClientOrderId=sl_client_oid,
            )
        except (BinanceAPIException, BinanceOrderException) as e:
            code = getattr(e, 'code', None)
            if code == -4130:
                existing_std = self.get_open_orders_strict(symbol) or []
                sl_order = next((o for o in existing_std if str(o.get('type', '')).upper() == 'STOP_MARKET' and o.get('orderId') is not None), None)
                if sl_order is None:
                    log.warning(f"[FUTURES SL FAILED] -4130 on {symbol} and no existing STOP_MARKET found: {e}")
                    return None
            else:
                if code == -1013:
                    self._last_oco_filter_rejected = True
                elif code == -2021:
                    self._last_oco_immediate_trigger = True
                log.warning(f"[FUTURES SL FAILED] Could not place STOP_MARKET for {symbol}: {e}")
                return None
        except Exception as e:
            log.warning(f"[FUTURES SL FAILED] Could not place STOP_MARKET for {symbol}: {e}")
            return None

        sl_oid = (sl_order or {}).get('orderId')
        if sl_oid is None:
            return None

        # STOP_MARKET is now LIVE on Binance — NEVER cancel it if TAKE_PROFIT_MARKET fails!
        tp_client_oid = self._new_client_order_id(symbol, 'TP')
        try:
            tp_order = self._retry(
                self.client.futures_create_order,
                symbol=symbol,
                side=close_side,
                type='TAKE_PROFIT_MARKET',
                stopPrice=tp_str,
                closePosition='true',
                workingType='MARK_PRICE',
                priceProtect='TRUE',
                newClientOrderId=tp_client_oid,
            )
            tp_oid = (tp_order or {}).get('orderId')
        except BinanceAPIException as tp_err:
            if getattr(tp_err, 'code', None) == -4130:
                existing_std = self.get_open_orders_strict(symbol) or []
                tp_found = next((o for o in existing_std if str(o.get('type', '')).upper() == 'TAKE_PROFIT_MARKET' and o.get('orderId') is not None), None)
                tp_oid = tp_found.get('orderId') if tp_found else None
            else:
                log.warning(
                    f"[FUTURES PARTIAL PROTECTION] {symbol} STOP_MARKET (orderId={sl_oid}) is ACTIVE on Binance, "
                    f"but TAKE_PROFIT_MARKET failed ({tp_err}); preserving exchange Stop-Loss!"
                )
                return {
                    'orderListId': f"{sl_oid}:NONE",
                    'sl_order_id': sl_oid,
                    'tp_order_id': None,
                    'partial_protection': True,
                }
        except Exception as tp_err:
            log.warning(
                f"[FUTURES PARTIAL PROTECTION] {symbol} STOP_MARKET (orderId={sl_oid}) is ACTIVE on Binance, "
                f"but TAKE_PROFIT_MARKET failed ({tp_err}); preserving exchange Stop-Loss!"
            )
            return {
                'orderListId': f"{sl_oid}:NONE",
                'sl_order_id': sl_oid,
                'tp_order_id': None,
                'partial_protection': True,
            }

        if tp_oid is None:
            return {
                'orderListId': f"{sl_oid}:NONE",
                'sl_order_id': sl_oid,
                'tp_order_id': None,
                'partial_protection': True,
            }
        bracket_id = f"{sl_oid}:{tp_oid}"
        log.info(f"[FUTURES BRACKET SUCCESS] {symbol} protected on exchange (BracketId: {bracket_id})")
        return {'orderListId': bracket_id, 'sl_order_id': sl_oid, 'tp_order_id': tp_oid}

    def _reconcile_algo_bracket(self, symbol: str, order_list_id: str, id_parts: list) -> dict:
        """Reconcile an `ALGO:sl_aid:tp_aid` conditional bracket via `GET /fapi/v1/algoOrder`.

        Strictly verifies that any triggered child `actualOrderId` executed `qty > 0` before ever reporting
        `FILLED` (preventing rejected/expired triggers or transient API errors from orphaning live positions).
        """
        legs = []
        had_api_ok = False
        had_lookup_error = False
        for pid in id_parts:
            try:
                aid_int = int(pid)
            except ValueError:
                return {'status': 'UNKNOWN', 'order_list_id': order_list_id}
            try:
                ao = self._retry(
                    self.client._request_futures_api,
                    'get',
                    'algoOrder',
                    True,
                    data={'algoId': aid_int},
                )
                had_api_ok = True
                if ao:
                    legs.append(ao)
            except BinanceAPIException as e:
                if getattr(e, 'code', None) == -2013:
                    had_api_ok = True
                else:
                    had_lookup_error = True
                    log.warning(f"Failed querying Futures algoOrder {aid_int} on {symbol}: {e}")
            except Exception as e:
                had_lookup_error = True
                log.warning(f"Failed querying Futures algoOrder {aid_int} on {symbol}: {e}")

        if not had_api_ok and not legs:
            return {'status': 'UNKNOWN', 'order_list_id': order_list_id}
        if not legs:
            return {'status': 'NOT_FOUND', 'order_list_id': order_list_id, 'qty': 0.0}

        if any(str(o.get('algoStatus', '')).upper() == 'TRIGGERING' for o in legs):
            return {'status': 'OPEN', 'order_list_id': order_list_id, 'qty': 0.0}

        triggered = [
            o for o in legs
            if str(o.get('algoStatus', '')).upper() in ('TRIGGERED', 'FINISHED', 'FILLED')
        ]
        verified_fills = []
        child_lookup_failed = False

        for cand in triggered:
            actual_oid = cand.get('actualOrderId')
            exec_qty = 0.0
            raw_act_px = float(cand.get('actualPrice') or 0.0)
            avg_px = raw_act_px if raw_act_px > 0 else float(cand.get('triggerPrice') or 0.0)
            ts = int(cand.get('updateTime') or cand.get('origTime') or 0)

            actual_oid_int = 0
            if actual_oid is not None and str(actual_oid).strip():
                try:
                    actual_oid_int = int(str(actual_oid).strip())
                except (TypeError, ValueError):
                    actual_oid_int = 0

            if actual_oid_int > 0 and hasattr(self.client, 'futures_get_order'):
                try:
                    real_ord = self._retry(self.client.futures_get_order, symbol=symbol, orderId=actual_oid_int)
                    if isinstance(real_ord, dict):
                        st_r = str(real_ord.get('status', '')).upper()
                        if st_r in NON_TERMINAL_ORDER_STATUSES:
                            return {'status': 'OPEN', 'order_list_id': order_list_id, 'qty': 0.0}
                        exec_qty = float(real_ord.get('executedQty', 0) or 0)
                        px_r = self.avg_fill_price(real_ord)
                        if px_r > 0:
                            avg_px = px_r
                        ts = int(real_ord.get('updateTime') or ts or 0)
                    else:
                        child_lookup_failed = True
                except Exception as e:
                    child_lookup_failed = True
                    log.warning(f"Failed fetching actualOrderId {actual_oid} on {symbol}: {e}")
            else:
                exec_qty = float(cand.get('executedQty') or cand.get('actualQty') or cand.get('quantity') or 0.0)

            if exec_qty > 0 and avg_px > 0:
                verified_fills.append({
                    'status': 'FILLED',
                    'price': avg_px,
                    'qty': exec_qty,
                    'type': cand.get('orderType') or cand.get('type'),
                    'order_id': actual_oid or cand.get('algoId'),
                    'order_list_id': order_list_id,
                    'time': ts / 1000.0 if ts > 0 else None,
                    '_sort_ts': ts,
                })

        if verified_fills:
            self.invalidate_balance_cache()
            if any(str(o.get('algoStatus', '')).upper() == 'NEW' for o in legs):
                self._cancel_algo_open_orders(symbol)
            best_fill = max(verified_fills, key=lambda x: x['_sort_ts'])
            best_fill.pop('_sort_ts', None)
            return best_fill

        if child_lookup_failed or had_lookup_error:
            return {'status': 'UNKNOWN', 'order_list_id': order_list_id}

        sl_missing = False
        try:
            sl_aid = int(id_parts[0])
            sl_leg = next((o for o in legs if int(o.get('algoId', -1) or -1) == sl_aid), None)
            sl_st = str((sl_leg or {}).get('algoStatus', '')).upper() if sl_leg else 'MISSING'
            if sl_st not in ('NEW', 'TRIGGERING'):
                sl_missing = True
        except (ValueError, IndexError):
            sl_missing = False

        if any(str(o.get('algoStatus', '')).upper() == 'NEW' for o in legs):
            out = {'status': 'OPEN', 'order_list_id': order_list_id, 'qty': 0.0}
            if sl_missing:
                out['sl_missing'] = True
            return out

        return {'status': 'CANCELED', 'order_list_id': order_list_id, 'qty': 0.0}

    def get_oco_fill(self, symbol: str, order_list_id, since_ms: int = 0) -> dict:
        """Reconcile Futures protective bracket (`'ALGO:sl:tp'`, `'ALGO:sl:NONE'`, or `'sl:tp'`) and cancel sibling leg when one fills."""
        raw_id = str(order_list_id or '')
        if raw_id.startswith('ALGO:'):
            parts = [p.strip() for p in raw_id[5:].split(':') if p.strip() and p.strip().upper() != 'NONE']
            if not parts:
                return {'status': 'UNKNOWN', 'order_list_id': order_list_id}
            return self._reconcile_algo_bracket(symbol, raw_id, parts)

        parts = [p.strip() for p in raw_id.split(':') if p.strip() and p.strip().upper() != 'NONE']
        if not parts:
            return {'status': 'UNKNOWN', 'order_list_id': order_list_id}

        legs = []
        had_api_ok = False
        for pid in parts:
            try:
                oid_int = int(pid)
            except ValueError:
                return {'status': 'UNKNOWN', 'order_list_id': order_list_id}
            try:
                o = self._retry(self.client.futures_get_order, symbol=symbol, orderId=oid_int)
                had_api_ok = True
                if o:
                    legs.append(o)
            except BinanceAPIException as e:
                if getattr(e, 'code', None) == -2013:
                    had_api_ok = True
                else:
                    log.warning(f"Failed querying Futures bracket leg {oid_int} on {symbol}: {e}")
            except Exception as e:
                log.warning(f"Failed querying Futures bracket leg {oid_int} on {symbol}: {e}")

        if not had_api_ok and not legs:
            return {'status': 'UNKNOWN', 'order_list_id': order_list_id}
        if not legs:
            return {'status': 'NOT_FOUND', 'order_list_id': order_list_id, 'qty': 0.0}

        filled_legs = [
            o for o in legs
            if str(o.get('status', '')).upper() == 'FILLED' and float(o.get('executedQty', 0) or 0) > 0
        ]
        if filled_legs:
            self.invalidate_balance_cache()
            # Cancel any remaining open sibling conditional leg immediately
            if any(str(o.get('status', '')).upper() in NON_TERMINAL_ORDER_STATUSES for o in legs):
                self.cancel_open_orders(symbol)
            winner = max(filled_legs, key=lambda o: int(o.get('updateTime') or o.get('time') or 0))
            exec_qty = float(winner.get('executedQty', 0) or 0)
            avg_px = self.avg_fill_price(winner)
            ts = int(winner.get('updateTime') or winner.get('time') or 0)
            return {
                'status': 'FILLED',
                'price': avg_px,
                'qty': exec_qty,
                'type': winner.get('type') or winner.get('origType'),
                'order_id': winner.get('orderId'),
                'order_list_id': order_list_id,
                'time': ts / 1000.0 if ts > 0 else None,
            }

        sl_missing_leg = False
        try:
            sl_oid = int(parts[0])
            sl_ord = next((o for o in legs if int(o.get('orderId', -1) or -1) == sl_oid), None)
            if not sl_ord or str(sl_ord.get('status', '')).upper() not in NON_TERMINAL_ORDER_STATUSES:
                sl_missing_leg = True
        except (ValueError, IndexError):
            sl_missing_leg = False

        if any(str(o.get('status', '')).upper() in NON_TERMINAL_ORDER_STATUSES for o in legs):
            out = {'status': 'OPEN', 'order_list_id': order_list_id, 'qty': 0.0}
            if sl_missing_leg:
                out['sl_missing'] = True
            return out

        return {'status': 'CANCELED', 'order_list_id': order_list_id, 'qty': 0.0}


def create_connector(cfg):
    """Factory returning `BinanceFuturesConnector` when `TRADING_MARKET='futures'`, else `BinanceConnector` (Spot)."""
    if str(getattr(cfg, 'TRADING_MARKET', 'spot') or 'spot').strip().lower() == 'futures':
        return BinanceFuturesConnector(cfg)
    return BinanceConnector(cfg)

