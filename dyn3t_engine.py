"""
=============================================================
  CRYPTOBOT — DYN3T (Dynamic 3-Tranche Dual-Momentum Rotation)
=============================================================
  1x Long-Only Spot idle-cash engine that runs alongside 4h CTA+.
  - Priority #1 stays 4h CTA+ (DYN3T never preempts or locks CTA+ coins).
  - Macro bull switch (b1d_r30): BTC closed 1d >= EMA200 AND BTC 30d ret > 0.
    Confirmed bear flips at 4h boundaries exit all DYN3T legs to 100% USDT cash.
  - Biweekly (336h) rotation split across 3 staggered tranches (offsets 0, 112, 224h).
  - Ranks 25 Spot majors (excl. BNBUSDT) by 14-day return (r14 > 0, abs_mom=True),
    holds top K=3 with K+2=5 rank-buffer hysteresis, hard -25% client stop-loss.
  - Budget capped at DYN3T_MAX_EQUITY_FRAC (70% of total equity) using idle USDT only.
  - Strict Spot post-SL NOTIONAL safety floor so accounts < ~$100 silently skip
    until funded (~$150+ clears all 3 tranches cleanly on Binance $5 Spot filters).
=============================================================
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger('CryptoBot')


class Dyn3TEngine:
    """1x Spot staggered 3-tranche Dual-Momentum engine with atomic crash-safe state."""

    def __init__(self, cfg, exchange, risk_mgr, notifier, order_lock: Optional[threading.RLock] = None):
        self.cfg = cfg
        self.exchange = exchange
        self.risk_mgr = risk_mgr
        self.notifier = notifier
        self._lock = threading.RLock()
        self._order_lock = order_lock if order_lock is not None else threading.RLock()

        offsets = tuple(getattr(cfg, 'DYN3T_TRANCHE_OFFSETS', (0, 112, 224)) or (0, 112, 224))
        self.tranche_offsets: Tuple[int, ...] = tuple(int(x) for x in offsets)
        self.m_cnt: int = max(1, len(self.tranche_offsets))

        self._tranches: List[Dict[str, dict]] = [{} for _ in range(self.m_cnt)]
        self._last_rebal_bucket: List[Optional[int]] = [None] * self.m_cnt
        self._pending_buys: Dict[str, dict] = {}   # key = f"{t}:{sym}"
        self._pending_sells: Dict[str, dict] = {}  # key = f"{t}:{sym}"
        self._last_bear_check_h4: Optional[int] = None

        # Short-lived cache for macro bull status (5 minutes)
        self._macro_cache_val: Optional[bool] = None
        self._macro_cache_ts: float = 0.0
        self._macro_cache_hour: int = -1
        self._last_skip_log_ts: float = 0.0

        self._load_state()

    # ------------------------------------------------------------------
    # State Persistence (Atomic JSON)
    # ------------------------------------------------------------------
    def _state_path(self) -> Path:
        return Path(getattr(self.cfg, 'DYN3T_STATE_FILE', 'dyn3t_state.json'))

    def _save_state(self) -> bool:
        with self._lock:
            payload = {
                'version': 1,
                'tranche_offsets': list(self.tranche_offsets),
                'tranches': self._tranches,
                'last_rebal_bucket': self._last_rebal_bucket,
                'pending_buys': self._pending_buys,
                'pending_sells': self._pending_sells,
                'last_bear_check_h4': self._last_bear_check_h4,
                'updated_at': datetime.now(timezone.utc).isoformat(),
            }
            path = self._state_path()
            tmp_path = None
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix='.dyn3t_', suffix='.tmp', dir=str(path.parent))
                tmp_path = Path(tmp_name)
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    json.dump(payload, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(str(tmp_path), str(path))
                return True
            except Exception as e:
                log.error(f"[DYN3T] Failed saving state to {path}: {e}")
                if tmp_path is not None and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                return False

    def _load_state(self):
        path = self._state_path()
        if not path.exists():
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
            raw_tr = data.get('tranches') or []
            loaded_tr: List[Dict[str, dict]] = [{} for _ in range(self.m_cnt)]
            for idx in range(min(self.m_cnt, len(raw_tr))):
                if isinstance(raw_tr[idx], dict):
                    loaded_tr[idx] = {str(k): dict(v) for k, v in raw_tr[idx].items() if isinstance(v, dict)}
            raw_bk = data.get('last_rebal_bucket') or []
            loaded_bk: List[Optional[int]] = [None] * self.m_cnt
            for idx in range(min(self.m_cnt, len(raw_bk))):
                val = raw_bk[idx]
                loaded_bk[idx] = int(val) if val is not None else None
            with self._lock:
                self._tranches = loaded_tr
                self._last_rebal_bucket = loaded_bk
                pb = data.get('pending_buys') or {}
                ps = data.get('pending_sells') or {}
                self._pending_buys = {str(k): dict(v) for k, v in pb.items() if isinstance(v, dict)}
                self._pending_sells = {str(k): dict(v) for k, v in ps.items() if isinstance(v, dict)}
                lbc = data.get('last_bear_check_h4')
                self._last_bear_check_h4 = int(lbc) if lbc is not None else None
            cnt = self.open_leg_count()
            if cnt > 0 or self._pending_buys or self._pending_sells:
                log.info(
                    f"[DYN3T] Loaded state: {cnt} open leg(s) across {self.m_cnt} tranches "
                    f"(pending_buys={len(self._pending_buys)}, pending_sells={len(self._pending_sells)})"
                )
        except Exception as e:
            log.error(f"[DYN3T] Failed loading state from {path}: {e}")

    # ------------------------------------------------------------------
    # Thread-Safe Holdings Introspection (Shared Ledger Isolation!)
    # ------------------------------------------------------------------
    def held_quantities(self) -> Dict[str, float]:
        """Return total DYN3T quantity held per symbol across all tranches."""
        totals: Dict[str, float] = {}
        with self._lock:
            for tr in self._tranches:
                for sym, leg in tr.items():
                    q = float(leg.get('qty', 0.0) or 0.0)
                    if q > 0:
                        totals[sym] = totals.get(sym, 0.0) + q
        return totals

    def held_qty(self, symbol: str) -> float:
        return float(self.held_quantities().get(symbol, 0.0))

    def fallback_prices(self) -> Dict[str, float]:
        """Return latest entry_px fallback per held DYN3T symbol for portfolio valuation."""
        out: Dict[str, float] = {}
        with self._lock:
            for tr in self._tranches:
                for sym, leg in tr.items():
                    ep = float(leg.get('entry_px', 0.0) or 0.0)
                    if ep > 0:
                        out[sym] = ep
        return out

    def open_leg_count(self) -> int:
        with self._lock:
            return sum(len(tr) for tr in self._tranches)

    def pending_buy_count(self) -> int:
        with self._lock:
            return len(self._pending_buys)

    def summary_labels(self) -> List[str]:
        """Concise list of held symbols (e.g. 'SOLUSDT(2T)') for Telegram startup banner."""
        counts: Dict[str, int] = {}
        with self._lock:
            for tr in self._tranches:
                for sym in tr:
                    counts[sym] = counts.get(sym, 0) + 1
        return [f"{s}({c}T)" if c > 1 else s for s, c in sorted(counts.items())]

    # ------------------------------------------------------------------
    # Helpers: Safety Floor, Balance Isolation, Order Parsing
    # ------------------------------------------------------------------
    def _is_enabled(self) -> bool:
        is_fut = str(getattr(self.cfg, 'TRADING_MARKET', 'spot') or 'spot').lower() == 'futures'
        return (not is_fut) and bool(getattr(self.cfg, 'ENABLE_SPOT_DYN3T', False))

    def _safe_min_notional(self, symbol: str) -> float:
        """Compute Spot post-SL safety floor so even a -25% SL remains above Binance Spot NOTIONAL."""
        ex_mn = 5.0
        if hasattr(self.exchange, 'get_min_notional'):
            try:
                ex_mn = float(self.exchange.get_min_notional(symbol) or 5.0)
            except Exception:
                ex_mn = 5.0
        elif hasattr(self.exchange, '_get_min_notional'):
            try:
                ex_mn = float(self.exchange._get_min_notional(symbol) or 5.0)
            except Exception:
                ex_mn = 5.0
        sl_pct = float(getattr(self.cfg, 'DYN3T_STOP_LOSS_PCT', 25.0) or 25.0)
        oco_off = float(getattr(self.cfg, 'OCO_STOP_LIMIT_OFFSET_PCT', 0.8) or 0.8)
        denom = max(0.50, 1.0 - sl_pct / 100.0 - oco_off / 100.0 - 0.01)
        return max(5.50, ex_mn / denom)

    def _dm_sellable_free_balance(self, symbol: str) -> float:
        """Return Spot free balance belonging to DYN3T, never touching any unlocked CTA+ position."""
        free_bal = float(self.exchange.get_asset_balance_fresh(symbol) or 0.0)
        cta_unlocked = 0.0
        if self.risk_mgr is not None and self.risk_mgr.has_position(symbol):
            pos = self.risk_mgr.get_position(symbol)
            if pos and (pos.details or {}).get('oco_order_list_id') is None:
                cta_unlocked = float(pos.quantity or 0.0)
        return max(0.0, free_bal - cta_unlocked)

    def _is_qty_sellable(self, symbol: str, qty: float, ref_px: float) -> bool:
        if qty is None or float(qty) <= 0:
            return False
        if hasattr(self.exchange, 'is_sellable_qty'):
            if hasattr(self.exchange, '_get_symbol_info'):
                try:
                    if self.exchange._get_symbol_info(symbol) is None:
                        return True
                except Exception:
                    return True
            try:
                return bool(self.exchange.is_sellable_qty(symbol, float(qty), ref_px))
            except TypeError:
                return bool(self.exchange.is_sellable_qty(symbol, float(qty)))
        return True

    def _extract_exec_qty(self, order: dict, symbol: str, is_buy: bool = False) -> float:
        if not isinstance(order, dict):
            return 0.0
        if is_buy and hasattr(self.exchange, 'net_executed_qty'):
            try:
                q = float(self.exchange.net_executed_qty(order, symbol) or 0.0)
                if q > 0:
                    return q
            except Exception:
                pass
        return float(order.get('executedQty', 0.0) or 0.0)

    def _universe(self) -> List[str]:
        raw = list(getattr(self.cfg, 'CTA_SPOT_MAJORS', []) or [])
        bl = set(getattr(self.cfg, 'SNIPE_BLACKLIST', ['BNBUSDT']) or ['BNBUSDT'])
        # Never trade BNBUSDT on Spot (protects 0.075% BNB fee reserve)
        bl.add('BNBUSDT')
        return [s for s in raw if s not in bl]

    def _log_closed_leg(self, t_idx: int, sym: str, leg: dict, exit_px: float, sold_qty: float, reason: str, fill_id: str = None):
        entry_px = float(leg.get('entry_px', 0.0) or 0.0)
        opened_at = float(leg.get('opened_at', time.time()) or time.time())
        fees_pct = float(getattr(self.cfg, 'ROUND_TRIP_FEE_PCT', 0.2) or 0.2)
        gross_usdt = (exit_px - entry_px) * sold_qty if entry_px > 0 else 0.0
        est_fee = (entry_px * sold_qty + exit_px * sold_qty) * (fees_pct / 200.0)
        net_usdt = gross_usdt - est_fee
        net_pct = (net_usdt / (entry_px * sold_qty) * 100.0) if (entry_px > 0 and sold_qty > 0) else 0.0
        dur_sec = max(0.0, time.time() - opened_at)

        if self.risk_mgr is not None and hasattr(self.risk_mgr, 'record_external_trade'):
            self.risk_mgr.record_external_trade(
                symbol=sym,
                entry_price=entry_px,
                exit_price=exit_px,
                quantity=sold_qty,
                reason=reason,
                kind='dyn3t',
                timeframe='14d',
                open_time=opened_at,
                entry_reason=f"DYN3T T{t_idx + 1} r14 rotation",
                fill_id=fill_id,
            )

        log.info(
            f"[DYN3T CLOSE] T{t_idx + 1} {sym} ({reason}) | Entry={entry_px:.6f} Exit={exit_px:.6f} "
            f"Qty={sold_qty:.6f} | Net={net_pct:+.2f}% (${net_usdt:+.2f})"
        )
        if self.notifier is not None and hasattr(self.notifier, 'trade_closed'):
            try:
                self.notifier.trade_closed(
                    f"{sym} [DYN3T T{t_idx + 1}]", reason, entry_px, exit_px, net_pct,
                    duration_sec=dur_sec, pnl_usdt=net_usdt, open_time=opened_at, close_time=time.time()
                )
            except Exception as e:
                log.debug(f"[DYN3T] Telegram close alert error: {e}")

    # ------------------------------------------------------------------
    # Macro Bull Regime: b1d_r30 (BTC 1d >= EMA200 AND BTC 30d ret > 0)
    # ------------------------------------------------------------------
    def check_macro_bull(self, now_ts: Optional[float] = None) -> Optional[bool]:
        """Return True (bull), False (confirmed bear), or None (transient API error).

        Uses strictly COMPLETED closed candles (dropping the forming candle):
          1. BTCUSDT 1d close >= EMA(DYN3T_BTC_EMA_DAYS=200)
          2. BTCUSDT 30d return > 0.0 (closed 1h 720-bar return, falling back to closed 1d 30-bar return)
        """
        now = float(now_ts if now_ts is not None else time.time())
        curr_hour = int(now // 3600)
        if (
            self._macro_cache_val is not None
            and (now - self._macro_cache_ts < 300.0)
            and self._macro_cache_hour == curr_hour
        ):
            return self._macro_cache_val

        ema_days = int(getattr(self.cfg, 'DYN3T_BTC_EMA_DAYS', 200) or 200)
        ret_days = int(getattr(self.cfg, 'DYN3T_BTC_RET_DAYS', 30) or 30)

        try:
            df_1d = self.exchange.get_candles('BTCUSDT', interval='1d', limit=max(ema_days + 60, 260))
            if df_1d is None or len(df_1d) < ema_days + 2:
                log.warning(
                    f"[DYN3T MACRO] Insufficient BTC 1d candles "
                    f"({0 if df_1d is None else len(df_1d)} < {ema_days + 2}); treating as unknown"
                )
                return None
            closed_1d = df_1d.iloc[:-1]
            ema_series = closed_1d['close'].ewm(span=ema_days, adjust=False).mean()
            btc_1d_close = float(closed_1d['close'].iloc[-1])
            btc_ema = float(ema_series.iloc[-1])
            above_ema = (btc_1d_close >= btc_ema)

            # Match exact b1d_r30: 30d return on closed 1h bars (pct_change(720)), fallback 1d 30-bar
            ret_30d = None
            ret_bars_1h = ret_days * 24
            try:
                df_1h = self.exchange.get_candles('BTCUSDT', interval='1h', limit=ret_bars_1h + 20)
                if df_1h is not None and len(df_1h) >= ret_bars_1h + 2:
                    c1 = df_1h['close'].iloc[:-1]
                    prev_px = float(c1.iloc[-(ret_bars_1h + 1)])
                    curr_px = float(c1.iloc[-1])
                    if prev_px > 0:
                        ret_30d = (curr_px / prev_px) - 1.0
            except Exception as e_1h:
                log.debug(f"[DYN3T MACRO] 1h 30d return fetch fallback to 1d: {e_1h}")

            if ret_30d is None:
                if len(closed_1d) < ret_days + 1:
                    return None
                prev_d = float(closed_1d['close'].iloc[-(ret_days + 1)])
                if prev_d <= 0:
                    return None
                ret_30d = (btc_1d_close / prev_d) - 1.0

            is_bull = bool(above_ema and (ret_30d > 0.0))
            self._macro_cache_val = is_bull
            self._macro_cache_ts = now
            self._macro_cache_hour = curr_hour
            log.info(
                f"[DYN3T MACRO] BTC 1d={btc_1d_close:.0f} vs EMA{ema_days}={btc_ema:.0f} "
                f"| 30d={ret_30d * 100.0:+.2f}% -> {'BULL' if is_bull else 'BEAR (USDT CASH)'}"
            )
            return is_bull
        except Exception as e:
            log.warning(f"[DYN3T MACRO] BTC macro check failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Crash Recovery for Pending DYN3T Orders
    # ------------------------------------------------------------------
    def reconcile_pending(self):
        """Reconcile any interrupted DYN3T buys/sells persisted before a crash/restart."""
        if not self._is_enabled():
            return
        if not hasattr(self.exchange, 'reconcile_client_order_strict'):
            return
        with self._order_lock:
            with self._lock:
                p_buys = list(self._pending_buys.items())
                p_sells = list(self._pending_sells.items())

            for key, meta in p_buys:
                sym = str(meta.get('symbol') or '')
                oid = str(meta.get('client_oid') or '')
                t_idx = int(meta.get('tranche', 0))
                if not sym or not oid or not (0 <= t_idx < self.m_cnt):
                    with self._lock:
                        self._pending_buys.pop(key, None)
                    self._save_state()
                    continue
                state, order = self.exchange.reconcile_client_order_strict(sym, oid)
                if state == 'NOT_FOUND':
                    with self._lock:
                        self._pending_buys.pop(key, None)
                    self._save_state()
                elif state == 'FOUND' and isinstance(order, dict):
                    status = str(order.get('status') or '').upper()
                    if status in ('NEW', 'PARTIALLY_FILLED', 'PENDING_NEW'):
                        continue
                    exec_qty = self._extract_exec_qty(order, sym, is_buy=True)
                    if exec_qty > 0:
                        fill_px = float(self.exchange.avg_fill_price(order) or meta.get('ref_px', 0.0) or 0.0)
                        sl_pct = float(getattr(self.cfg, 'DYN3T_STOP_LOSS_PCT', 25.0) or 25.0)
                        with self._lock:
                            self._tranches[t_idx][sym] = {
                                'qty': exec_qty,
                                'entry_px': fill_px,
                                'spent_usdt': round(exec_qty * fill_px, 4),
                                'sl_px': round(fill_px * (1.0 - sl_pct / 100.0), 8),
                                'opened_at': float(meta.get('created_at', time.time()) or time.time()),
                                'buy_oid': oid,
                            }
                            self._pending_buys.pop(key, None)
                        self._save_state()
                        log.info(f"[DYN3T RECONCILED BUY] T{t_idx + 1} {sym} qty={exec_qty:.6f} @ {fill_px:.6f}")
                    else:
                        with self._lock:
                            self._pending_buys.pop(key, None)
                        self._save_state()

            for key, meta in p_sells:
                sym = str(meta.get('symbol') or '')
                oid = str(meta.get('client_oid') or '')
                t_idx = int(meta.get('tranche', 0))
                reason = str(meta.get('reason') or 'DYN3T_EXIT')
                if not sym or not oid or not (0 <= t_idx < self.m_cnt):
                    with self._lock:
                        self._pending_sells.pop(key, None)
                    self._save_state()
                    continue
                state, order = self.exchange.reconcile_client_order_strict(sym, oid)
                if state == 'NOT_FOUND':
                    with self._lock:
                        self._pending_sells.pop(key, None)
                    self._save_state()
                elif state == 'FOUND' and isinstance(order, dict):
                    status = str(order.get('status') or '').upper()
                    if status in ('NEW', 'PARTIALLY_FILLED', 'PENDING_NEW'):
                        continue
                    exec_qty = self._extract_exec_qty(order, sym, is_buy=False)
                    with self._lock:
                        leg = self._tranches[t_idx].get(sym)
                        self._pending_sells.pop(key, None)
                        if leg and exec_qty > 0:
                            rem = float(leg.get('qty', 0.0) or 0.0) - exec_qty
                            fill_px = float(self.exchange.avg_fill_price(order) or meta.get('ref_px', 0.0) or leg.get('entry_px', 0.0))
                            if rem <= 1e-8 or not self._is_qty_sellable(sym, rem, fill_px):
                                self._tranches[t_idx].pop(sym, None)
                            else:
                                leg['qty'] = round(rem, 8)
                    self._save_state()
                    if leg and exec_qty > 0:
                        self._log_closed_leg(t_idx, sym, leg, fill_px, exec_qty, reason, fill_id=oid)

    # ------------------------------------------------------------------
    # Execution: Sell & Buy Single DYN3T Leg
    # ------------------------------------------------------------------
    def _sell_leg(self, t_idx: int, sym: str, curr_price: float, reason: str, urgent: bool = False) -> bool:
        key = f"{t_idx}:{sym}"
        with self._order_lock:
            with self._lock:
                if key in self._pending_sells:
                    return False
                leg = dict(self._tranches[t_idx].get(sym) or {})
            if not leg:
                return False

            leg_qty = float(leg.get('qty', 0.0) or 0.0)
            avail_free = self._dm_sellable_free_balance(sym)
            sell_qty = min(avail_free, leg_qty)

            if not self._is_qty_sellable(sym, sell_qty, curr_price):
                # Ghost/dust protection (clear cleanly after 2 checks, never deadlock)
                with self._lock:
                    live_leg = self._tranches[t_idx].get(sym)
                    if not live_leg:
                        return False
                    z_cnt = int(live_leg.get('_zero_bal_checks', 0) or 0) + 1
                    live_leg['_zero_bal_checks'] = z_cnt
                    if z_cnt >= 2:
                        self._tranches[t_idx].pop(sym, None)
                self._save_state()
                if z_cnt >= 2:
                    log.warning(
                        f"[DYN3T GHOST CLEARED] T{t_idx + 1} {sym} unsellable/zero free balance "
                        f"(free={avail_free:.8f}, leg={leg_qty:.8f}); cleared leg."
                    )
                    return True
                log.warning(
                    f"[DYN3T SELL DEFERRED] T{t_idx + 1} {sym} unsellable free balance "
                    f"(free={avail_free:.8f}, leg={leg_qty:.8f}, check {z_cnt}/2)"
                )
                return False

            sell_oid = (
                self.exchange.new_client_order_id(sym, 'DMSELL')
                if hasattr(self.exchange, 'new_client_order_id') else f"DMSELL_{int(time.time() * 1000)}"
            )
            with self._lock:
                self._pending_sells[key] = {
                    'tranche': t_idx, 'symbol': sym, 'client_oid': sell_oid,
                    'reason': reason, 'qty': sell_qty, 'ref_px': curr_price,
                    'created_at': time.time(),
                }
            if not self._save_state():
                with self._lock:
                    self._pending_sells.pop(key, None)
                return False

            def _rotate_oid(new_oid: str) -> bool:
                nonlocal sell_oid
                with self._lock:
                    if key in self._pending_sells:
                        self._pending_sells[key]['client_oid'] = new_oid
                if self._save_state():
                    sell_oid = new_oid
                    return True
                return False

            order = None
            try:
                use_maker = (
                    (not urgent)
                    and bool(getattr(self.cfg, 'USE_MAKER_NONURGENT_EXITS', True))
                    and hasattr(self.exchange, 'close_position_maker_with_fallback')
                )
                if use_maker:
                    try:
                        order = self.exchange.close_position_maker_with_fallback(
                            sym, sell_qty, side='LONG', client_oid=sell_oid, on_oid_update=_rotate_oid
                        )
                    except TypeError:
                        order = self.exchange.close_position_maker_with_fallback(
                            sym, sell_qty, client_oid=sell_oid, on_oid_update=_rotate_oid
                        )
                else:
                    try:
                        order = self.exchange.market_sell(sym, sell_qty, client_oid=sell_oid)
                    except TypeError:
                        order = self.exchange.market_sell(sym, sell_qty)
            except Exception as e:
                log.error(f"[DYN3T SELL ERROR] T{t_idx + 1} {sym}: {e}")
                order = None

            if not order:
                if getattr(self.exchange, 'last_order_confirmed_unsent', False):
                    with self._lock:
                        self._pending_sells.pop(key, None)
                    self._save_state()
                return False

            exec_qty = self._extract_exec_qty(order, sym, is_buy=False)
            exit_px = float(self.exchange.avg_fill_price(order) or curr_price)
            if exec_qty <= 0:
                with self._lock:
                    self._pending_sells.pop(key, None)
                self._save_state()
                return False

            with self._lock:
                self._pending_sells.pop(key, None)
                live_leg = self._tranches[t_idx].get(sym)
                if live_leg:
                    rem = float(live_leg.get('qty', 0.0) or 0.0) - exec_qty
                    actual_after = self._dm_sellable_free_balance(sym)
                    eff_rem = min(max(0.0, rem), max(0.0, actual_after))
                    if eff_rem <= 1e-8 or not self._is_qty_sellable(sym, eff_rem, exit_px):
                        self._tranches[t_idx].pop(sym, None)
                    else:
                        live_leg['qty'] = round(eff_rem, 8)
            self._save_state()
            self._log_closed_leg(t_idx, sym, leg, exit_px, exec_qty, reason, fill_id=sell_oid)
            return True

    def _buy_leg(self, t_idx: int, sym: str, usdt_alloc: float, ref_px: float, r14_pct: float) -> float:
        """Buy a new DYN3T leg; returns actual USDT spent (0.0 if skipped/failed)."""
        key = f"{t_idx}:{sym}"
        with self._order_lock:
            with self._lock:
                if key in self._pending_buys or sym in self._tranches[t_idx]:
                    return 0.0
            safe_mn = self._safe_min_notional(sym)
            if usdt_alloc < safe_mn:
                return 0.0

            buy_oid = (
                self.exchange.new_client_order_id(sym, 'DMBUY')
                if hasattr(self.exchange, 'new_client_order_id') else f"DMBUY_{int(time.time() * 1000)}"
            )
            with self._lock:
                self._pending_buys[key] = {
                    'tranche': t_idx, 'symbol': sym, 'client_oid': buy_oid,
                    'alloc_usdt': round(usdt_alloc, 4), 'ref_px': ref_px,
                    'created_at': time.time(),
                }
            if not self._save_state():
                with self._lock:
                    self._pending_buys.pop(key, None)
                return 0.0

            def _rotate_oid(new_oid: str) -> bool:
                nonlocal buy_oid
                with self._lock:
                    if key in self._pending_buys:
                        self._pending_buys[key]['client_oid'] = new_oid
                if self._save_state():
                    buy_oid = new_oid
                    return True
                return False

            order = None
            try:
                try:
                    order = self.exchange.market_buy(
                        sym, usdt_amount=usdt_alloc, client_oid=buy_oid, on_oid_update=_rotate_oid
                    )
                except TypeError:
                    order = self.exchange.market_buy(sym, usdt_amount=usdt_alloc)
            except Exception as e:
                log.error(f"[DYN3T BUY ERROR] T{t_idx + 1} {sym}: {e}")
                order = None

            if not order:
                if getattr(self.exchange, 'last_order_confirmed_unsent', False):
                    with self._lock:
                        self._pending_buys.pop(key, None)
                    self._save_state()
                return 0.0

            exec_qty = self._extract_exec_qty(order, sym, is_buy=True)
            fill_px = float(self.exchange.avg_fill_price(order) or ref_px)
            if exec_qty <= 0 or fill_px <= 0:
                with self._lock:
                    self._pending_buys.pop(key, None)
                self._save_state()
                return 0.0

            sl_pct = float(getattr(self.cfg, 'DYN3T_STOP_LOSS_PCT', 25.0) or 25.0)
            sl_px = fill_px * (1.0 - sl_pct / 100.0)
            spent = exec_qty * fill_px

            with self._lock:
                self._pending_buys.pop(key, None)
                self._tranches[t_idx][sym] = {
                    'qty': round(exec_qty, 8),
                    'entry_px': fill_px,
                    'spent_usdt': round(spent, 4),
                    'sl_px': round(sl_px, 8),
                    'opened_at': time.time(),
                    'buy_oid': buy_oid,
                }
            self._save_state()

            log.info(
                f"[DYN3T BUY] T{t_idx + 1} {sym} | Qty={exec_qty:.6f} @ {fill_px:.6f} "
                f"(${spent:.2f} USDT) | SL={sl_px:.6f} (-{sl_pct:.0f}%) | 14d={r14_pct:+.1f}%"
            )
            if self.notifier is not None and hasattr(self.notifier, 'trade_opened'):
                try:
                    self.notifier.trade_opened(
                        sym, fill_px, exec_qty, spent, sl_px, 0.0,
                        timeframe=f"DYN3T T{t_idx + 1}",
                        side='LONG',
                        leverage=1,
                        setup_label=f"DYN3T T{t_idx + 1} Momentum (14d {r14_pct:+.1f}%)",
                    )
                except Exception as e:
                    log.debug(f"[DYN3T] Telegram entry alert error: {e}")
            return spent

    # ------------------------------------------------------------------
    # 30s Monitor Tick: Hard -25% Stop-Loss Enforcement
    # ------------------------------------------------------------------
    def monitor_tick(self):
        """Check every open DYN3T leg against its hard -25% stop-loss (runs every 30s)."""
        if not self._is_enabled():
            return
        self.reconcile_pending()
        with self._lock:
            snapshot = [
                (t_idx, sym, dict(leg))
                for t_idx, tr in enumerate(self._tranches)
                for sym, leg in tr.items()
            ]
        if not snapshot:
            return

        price_cache: Dict[str, float] = {}
        for t_idx, sym, leg in snapshot:
            sl_px = float(leg.get('sl_px', 0.0) or 0.0)
            if sl_px <= 0:
                continue
            if sym not in price_cache:
                try:
                    price_cache[sym] = float(self.exchange.get_price(sym) or 0.0)
                except Exception as e:
                    log.warning(f"[DYN3T MONITOR] Price fetch failed for {sym}: {e}")
                    continue
            curr_px = price_cache[sym]
            if curr_px > 0 and curr_px <= sl_px:
                log.warning(
                    f"[DYN3T SL HIT] T{t_idx + 1} {sym} price {curr_px:.6f} <= SL {sl_px:.6f} -> urgent market sell"
                )
                self._sell_leg(t_idx, sym, curr_px, reason="DYN3T_STOP_LOSS", urgent=True)

    # ------------------------------------------------------------------
    # Scan Tick: Bear-Cash Exit + Staggered 3-Tranche Rebalance
    # ------------------------------------------------------------------
    def _rank_r14_candidates(self) -> Optional[List[Tuple[float, str, float]]]:
        """Compute closed 14-day return for all 25 Spot majors; return [(r14_pct, sym, curr_px), ...]."""
        univ = self._universe()
        if not univ:
            return []
        lookback_days = int(getattr(self.cfg, 'DYN3T_MOM_LOOKBACK_DAYS', 14) or 14)
        bars_4h = lookback_days * 6  # 14d * 6 = 84 closed 4h bars
        min_age_days = int(getattr(self.cfg, 'MIN_LISTING_AGE_DAYS', 60) or 60)
        use_age = bool(getattr(self.cfg, 'ENABLE_LISTING_AGE_FILTER', True))

        ranked: List[Tuple[float, str, float]] = []
        valid_fetched = 0
        for sym in univ:
            if use_age and hasattr(self.exchange, 'get_listing_age_days'):
                try:
                    age = self.exchange.get_listing_age_days(sym)
                    if age is not None and age < min_age_days:
                        continue
                except Exception:
                    pass
            try:
                df4 = self.exchange.get_candles(sym, interval='4h', limit=bars_4h + 15)
                if df4 is None or len(df4) < bars_4h + 2:
                    continue
                valid_fetched += 1
                c4 = df4['close'].iloc[:-1]  # strictly closed 4h bars
                prev_px = float(c4.iloc[-(bars_4h + 1)])
                last_px = float(c4.iloc[-1])
                if prev_px <= 0 or last_px <= 0:
                    continue
                ret_pct = ((last_px / prev_px) - 1.0) * 100.0
                if ret_pct > 0.0:  # abs_mom=True: strictly positive momentum only!
                    ranked.append((ret_pct, sym, last_px))
            except Exception as e:
                log.debug(f"[DYN3T RANK] {sym} 4h fetch failed: {e}")

        if valid_fetched < max(5, len(univ) // 3):
            log.warning(
                f"[DYN3T RANK] Too few Spot majors fetched ({valid_fetched}/{len(univ)}); deferring rebalance"
            )
            return None
        ranked.sort(key=lambda x: x[0], reverse=True)
        return ranked

    def _compute_tranche_due(self, now_ts: float) -> List[Tuple[int, int]]:
        """Determine which (tranche_idx, bucket_id) pairs are due for rebalance.

        On fresh start (all buckets None), schedules ONLY the single most-recently-opened
        tranche now and records current buckets for the other 2 so entries naturally stagger
        across the 14-day cycle instead of buying 100% on Day 1.
        """
        rebal_h = max(24, int(getattr(self.cfg, 'DYN3T_REBAL_HOURS', 336) or 336))
        epoch_h = int(now_ts // 3600)

        with self._lock:
            if all(b is None for b in self._last_rebal_bucket) and self.open_leg_count() == 0:
                # Pick tranche whose cycle started most recently (smallest age inside current bucket)
                ages = [((epoch_h - off) % rebal_h, idx) for idx, off in enumerate(self.tranche_offsets)]
                ages.sort()
                first_idx = ages[0][1]
                for idx, off in enumerate(self.tranche_offsets):
                    if idx != first_idx:
                        self._last_rebal_bucket[idx] = (epoch_h - off) // rebal_h
                self._save_state()

            due: List[Tuple[int, int]] = []
            for idx, off in enumerate(self.tranche_offsets):
                bucket = (epoch_h - off) // rebal_h
                if self._last_rebal_bucket[idx] != bucket:
                    due.append((idx, bucket))
            return due

    def scan_tick(
        self,
        total_equity: float,
        free_usdt: float,
        circuit_halted: bool = False,
        now_ts: Optional[float] = None,
    ):
        """Run bear-cash exit check (4h boundary) and staggered 3-tranche rebalances using idle USDT."""
        if not self._is_enabled():
            return
        self.reconcile_pending()
        now = float(now_ts if now_ts is not None else time.time())
        h4_slot = int(now // (4 * 3600))

        macro_bull = self.check_macro_bull(now_ts=now)

        # 1. Bear exit ALWAYS runs (even when circuit_halted=True!) on confirmed bear at 4h boundaries
        if macro_bull is False and self.open_leg_count() > 0:
            if self._last_bear_check_h4 != h4_slot:
                log.warning("[DYN3T BEAR_CASH] BTC macro regime BEAR (1d < EMA200 or 30d <= 0%) -> exiting all DYN3T legs to USDT!")
                all_closed = True
                for t_idx in range(self.m_cnt):
                    with self._lock:
                        syms = list(self._tranches[t_idx].keys())
                    for sym in syms:
                        try:
                            px = float(self.exchange.get_price(sym) or 0.0)
                        except Exception:
                            px = float((self._tranches[t_idx].get(sym) or {}).get('entry_px', 0.0) or 0.0)
                        ok = self._sell_leg(t_idx, sym, px, reason="DYN3T_BEAR_CASH", urgent=False)
                        if not ok:
                            all_closed = False
                if all_closed:
                    with self._lock:
                        self._last_bear_check_h4 = h4_slot
                    self._save_state()
            return

        # 2. New entries require confirmed bull + active (non-halted) circuit breaker
        if circuit_halted or macro_bull is not True:
            return
        if total_equity <= 0:
            return

        due = self._compute_tranche_due(now)
        if not due:
            return

        ranked = self._rank_r14_candidates()
        if ranked is None:
            return  # transient API failure -> retry next tick without consuming bucket

        k_leg = max(1, int(getattr(self.cfg, 'DYN3T_TOP_K', 3) or 3))
        rank_buf = max(0, int(getattr(self.cfg, 'DYN3T_RANK_BUFFER', 2) or 2))
        max_eq_frac = float(getattr(self.cfg, 'DYN3T_MAX_EQUITY_FRAC', 0.70) or 0.70)

        px_map = {sym: px for _, sym, px in ranked}
        r14_map = {sym: ret for ret, sym, _ in ranked}
        top_syms = [sym for _, sym, _ in ranked]
        buf_set = set(top_syms[:k_leg + rank_buf])

        avail_usdt = float(free_usdt)

        for t_idx, bucket in due:
            with self._lock:
                cur_tr = dict(self._tranches[t_idx])
            keep = [s for s in top_syms[:k_leg + rank_buf] if s in cur_tr and s in buf_set]
            tgt_syms = list(dict.fromkeys(keep + top_syms))[:k_leg]

            log.info(
                f"[DYN3T REBAL] Tranche T{t_idx + 1} (bucket {bucket}) | "
                f"Held={list(cur_tr.keys())} -> Target={tgt_syms} | Eq=${total_equity:.2f}, Free=${avail_usdt:.2f}"
            )

            # 2a. Exit coins dropped from target set
            sells_ok = True
            for sym in list(cur_tr.keys()):
                if sym not in tgt_syms:
                    px = px_map.get(sym, 0.0)
                    if px <= 0:
                        try:
                            px = float(self.exchange.get_price(sym) or 0.0)
                        except Exception:
                            px = float(cur_tr[sym].get('entry_px', 0.0) or 0.0)
                    if self._sell_leg(t_idx, sym, px, reason="DYN3T_REBALANCE", urgent=False):
                        try:
                            avail_usdt = float(self.exchange.get_usdt_balance() or avail_usdt)
                        except Exception:
                            pass
                    else:
                        sells_ok = False

            # 2b. Buy newly added target coins with idle USDT capped at (max_eq_frac / m_cnt)
            bought_any = False
            skipped_low_alloc = False
            tr_held_cnt = 0
            if tgt_syms:
                tr_budget = total_equity * (max_eq_frac / float(self.m_cnt)) * (len(tgt_syms) / float(k_leg))
                with self._lock:
                    cur_tr_after = dict(self._tranches[t_idx])
                tr_held_cnt = len(cur_tr_after)
                tr_cur_val = 0.0
                for s, lg in cur_tr_after.items():
                    p_s = px_map.get(s) or float(lg.get('entry_px', 0.0) or 0.0)
                    tr_cur_val += float(lg.get('qty', 0.0) or 0.0) * p_s
                per_leg = tr_budget / float(len(tgt_syms))
                room = max(0.0, tr_budget - tr_cur_val)
                new_syms = [s for s in tgt_syms if s not in cur_tr_after]

                if new_syms and room > 0:
                    for rem_i, sym in enumerate(new_syms):
                        rem_cnt = len(new_syms) - rem_i
                        alloc = min(per_leg, room / float(rem_cnt), avail_usdt * 0.99)
                        safe_mn = self._safe_min_notional(sym)
                        if alloc < safe_mn:
                            skipped_low_alloc = True
                            if now - self._last_skip_log_ts >= 3600.0:
                                self._last_skip_log_ts = now
                                log.info(
                                    f"[DYN3T WAITING] T{t_idx + 1} {sym} alloc=${alloc:.2f} < safe Spot floor "
                                    f"${safe_mn:.2f} (will auto-activate once equity/free USDT >= ~$100-$150)"
                                )
                            continue
                        spent = self._buy_leg(t_idx, sym, alloc, px_map.get(sym, 0.0), r14_map.get(sym, 0.0))
                        if spent > 0:
                            bought_any = True
                            avail_usdt = max(0.0, avail_usdt - spent)
                            room = max(0.0, room - spent)

            # Only consume the 14d bucket if sells finished AND we didn't skip 100% of an empty tranche due to low balance
            # (so depositing $100 later to reach $150 activates Tranche 1 immediately instead of waiting 4.7-14 days!)
            all_empty_skipped = (tr_held_cnt == 0 and not bought_any and skipped_low_alloc)
            if sells_ok and not all_empty_skipped:
                with self._lock:
                    self._last_rebal_bucket[t_idx] = bucket
                self._save_state()
