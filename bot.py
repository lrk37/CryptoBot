"""
bot.py — Main Entry Point for CryptoBot
=========================================
Features:
  - Scanner Engine with Candle-Based 2-Scan Confirmation & High-Score Override
  - Automatic Symbol Cooldowns (1h per symbol after close)
  - Risk Manager integration with daily circuit breaker & consecutive loss protection
  - Automated dark-themed chart snapshots on trade entry/exit
  - Fully Auditable Score Logging (raw_score, pump_penalty, final_score)
"""
import os
import sys
import time
import json
import signal
import logging
from logging.handlers import RotatingFileHandler
import threading
from datetime import datetime, timezone
from pathlib import Path

import config as cfg
from exchange import BinanceConnector, create_connector
from risk_manager import RiskManager
from scanner import MarketScanner, ScanResult
from notifier import TelegramNotifier
from chart_logger import save_trade_chart
from scan_logger import log_scan_candidates, update_forward_returns
from dyn3t_engine import Dyn3TEngine

# Configure Logging
log_format = '%(asctime)s  %(levelname)-8s  [%(threadName)-12s]  %(message)s'
logging.basicConfig(
    level=getattr(logging, getattr(cfg, 'LOG_LEVEL', 'INFO'), logging.INFO),
    format=log_format,
    handlers=[
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler(
            getattr(cfg, 'LOG_FILE', 'bot.log'),
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding='utf-8',
        ),
    ]
)
log = logging.getLogger('MainThread')

_INTERVAL_SECONDS = {
    '1m': 60, '3m': 180, '5m': 300, '15m': 900, '30m': 1800,
    '1h': 3600, '2h': 7200, '4h': 14400, '1d': 86400,
}

class ScannerEngine:
    def __init__(self, exchange: BinanceConnector, risk_mgr: RiskManager, notifier: TelegramNotifier):
        self.exchange = exchange
        self.risk_mgr = risk_mgr
        self.notifier = notifier
        self.scanner = MarketScanner(exchange, cfg)
        self._running = False

        # F-10/F-11: Reentrant locks for shared mutable state & pending order lifecycle
        self._state_lock = threading.RLock()
        self._order_reconcile_lock = threading.RLock()
        self._active_symbols = set()
        self._symbol_cooldowns: dict[str, float] = {}
        self._last_alerts: dict[str, float] = {}
        self._breaker_alerted_date: str | None = None
        self._heartbeat_sent_date: str | None = str(datetime.now(timezone.utc).date())

        self._prev_high_scores: dict[str, dict] = {}
        self._curr_high_scores: dict[str, dict] = {}
        self._pending_buys: dict[str, dict] = {}
        self._in_flight_buys: set[str] = set()
        self._loaded_existing_state: bool = False

        self._load_scanner_state()
        self.sync_active_symbols()
        self.dyn3t = (
            Dyn3TEngine(cfg, exchange, risk_mgr, notifier, order_lock=self._order_reconcile_lock)
            if ((not self._is_futures()) and getattr(cfg, 'ENABLE_SPOT_DYN3T', False))
            else None
        )

    def _dyn3t_held_qty(self, symbol: str) -> float:
        if self._is_futures() or self.dyn3t is None:
            return 0.0
        return float(self.dyn3t.held_qty(symbol) or 0.0)

    def _combined_spot_holdings(self) -> tuple[list[str], dict[str, float], dict[str, float]]:
        """Merge CTA+ positions and Spot DYN3T holdings so portfolio valuation & breaker see true equity."""
        pos_symbols = list(self.risk_mgr.all_position_symbols())
        pos_qty: dict[str, float] = {}
        pos_fallback: dict[str, float] = {}
        for s in pos_symbols:
            p_ = self.risk_mgr.get_position(s)
            if p_:
                pos_qty[s] = float(p_.quantity or 0.0)
                if p_.entry_price > 0:
                    pos_fallback[s] = float(p_.entry_price)
        if (not self._is_futures()) and self.dyn3t is not None:
            dm_qtys = self.dyn3t.held_quantities()
            dm_fb = self.dyn3t.fallback_prices()
            for sym, q in dm_qtys.items():
                if q <= 0:
                    continue
                if sym not in pos_qty:
                    pos_symbols.append(sym)
                    pos_qty[sym] = q
                else:
                    pos_qty[sym] += q
                if sym not in pos_fallback and sym in dm_fb:
                    pos_fallback[sym] = dm_fb[sym]
        return pos_symbols, pos_qty, pos_fallback

    def _run_dyn3t_scan(self, portfolio_val: float, circuit_halted: bool = False):
        if self._is_futures() or self.dyn3t is None:
            return
        try:
            free_u = float(self.exchange.get_usdt_balance() or 0.0)
            eq_val = float(portfolio_val) if (portfolio_val and portfolio_val > 0) else free_u
            self.dyn3t.scan_tick(total_equity=eq_val, free_usdt=free_u, circuit_halted=circuit_halted)
        except Exception as e:
            log.error(f"[DYN3T SCAN ERROR] {e}", exc_info=True)

    def sync_active_symbols(self):
        """Synchronize _active_symbols with RiskManager's currently open positions."""
        with self._state_lock:
            self._active_symbols = set(self.risk_mgr.all_position_symbols())

    def _update_pos_details(
        self, symbol: str, pos, updates: dict = None, pops: list = None, persist: bool = False
    ) -> bool:
        """Atomically mutate pos.details under risk_mgr._lock to prevent concurrent asdict() races."""
        if hasattr(self.risk_mgr, 'update_position_details') and self.risk_mgr.has_position(symbol):
            ok = self.risk_mgr.update_position_details(symbol, updates=updates, pops=pops, persist=persist)
            # If caller holds a distinct reference (e.g. unit test), keep it aligned
            live_pos = self.risk_mgr.get_position(symbol)
            if live_pos is not None and live_pos is not pos:
                if pos.details is None:
                    pos.details = {}
                for k in (pops or ()):
                    pos.details.pop(k, None)
                if updates:
                    pos.details.update(updates)
            return ok
        lock = getattr(self.risk_mgr, '_lock', None)
        def _apply():
            if pos.details is None:
                pos.details = {}
            for k in (pops or ()):
                pos.details.pop(k, None)
            if updates:
                pos.details.update(updates)
            return self.risk_mgr.persist_positions() if persist else True
        if lock is not None:
            with lock:
                return _apply()
        return _apply()

    def _is_qty_sellable(self, symbol: str, qty: float, ref_price: float = 0.0) -> bool:
        """Return True if qty > 0 and passes exchange LOT_SIZE/NOTIONAL sellability checks (if available).

        Fails safe (returns True for qty > 0) if the exchange connector failed to load symbol filters
        so a transient exchangeInfo outage never falsely declares a real holding to be unsellable dust.
        """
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
                return bool(self.exchange.is_sellable_qty(symbol, float(qty), ref_price))
            except TypeError:
                return bool(self.exchange.is_sellable_qty(symbol, float(qty)))
        return True

    def _cancel_tracked_oco(self, symbol: str, oco_id) -> bool:
        """Cancel a specific tracked Spot OCO orderListId when supported, falling back to cancel_open_orders."""
        if (
            (not self._is_futures())
            and oco_id is not None
            and hasattr(self.exchange, 'cancel_oco_order')
        ):
            try:
                int_id = int(oco_id)
            except (TypeError, ValueError):
                int_id = None
            if int_id is not None:
                return self.exchange.cancel_oco_order(symbol, int_id)
        return self.exchange.cancel_open_orders(symbol)

    def _finalize_external_sell_fill(self, symbol: str, pos, ext_fill: dict) -> bool:
        """Reconcile and log an external/untracked sell fill discovered when exchange balance is flat or dust."""
        if not ext_fill:
            return False
        exit_px = float(ext_fill.get('price') or 0.0)
        if exit_px <= 0:
            return False
        raw_qty = ext_fill.get('qty')
        eff_qty = min(float(raw_qty), pos.quantity) if (raw_qty is not None and float(raw_qty) > 0) else pos.quantity
        if eff_qty <= 0:
            return False
        ord_id = ext_fill.get('order_id')
        applied_ids = set((pos.details or {}).get('applied_sell_ids') or [])
        if ord_id is not None and (f"ORD:{ord_id}" in applied_ids or f"EXT:{ord_id}" in applied_ids):
            return False
        ext_fill_id = f"EXT:{ord_id if ord_id is not None else (ext_fill.get('time') or int(time.time()))}"
        if ext_fill_id in applied_ids:
            return False

        fill_ts = float(ext_fill.get('time') or time.time())
        is_short_pos = bool(getattr(pos, 'is_short', False))
        dt_prev = pos.details or {}
        prev_part_net = dt_prev.get('partial_realized_net_pnl_usdt')
        prev_part_pnl = float(
            prev_part_net if prev_part_net is not None
            else (dt_prev.get('partial_realized_pnl_usdt', 0.0) or 0.0)
        )
        prev_part_qty = float(dt_prev.get('partial_sold_qty', 0.0) or 0.0)
        fees_pct = float(getattr(cfg, 'ROUND_TRIP_FEE_PCT', 0.2) or 0.0)
        if prev_part_net is None and prev_part_qty > 0:
            prev_part_pnl -= (2.0 * pos.entry_price * prev_part_qty) * (fees_pct / 200.0)
        gross_pnl_usdt = ((pos.entry_price - exit_px) if is_short_pos else (exit_px - pos.entry_price)) * eff_qty
        est_fee_usdt = (pos.entry_price * eff_qty + exit_px * eff_qty) * (fees_pct / 200.0)
        pnl_usdt = prev_part_pnl + (gross_pnl_usdt - est_fee_usdt)
        tot_qty = prev_part_qty + eff_qty
        if pos.entry_price > 0 and tot_qty > 0:
            pnl_pct = (pnl_usdt / (pos.entry_price * tot_qty)) * 100.0
        else:
            pnl_pct = pos.pnl_pct(exit_px) - fees_pct
        dur_sec = max(0.0, fill_ts - pos.open_time)

        if not self.risk_mgr.close_position(
            symbol, exit_px, "EXTERNAL_SELL", fill_id=ext_fill_id, executed_qty=eff_qty
        ):
            return False
        log.info(
            f"[EXTERNAL SELL RECONCILED] {symbol} closed externally @ {exit_px:.6f} "
            f"(qty={eff_qty}, net={pnl_pct:+.2f}% / {pnl_usdt:+.2f} USDT)"
        )
        with self._state_lock:
            self._active_symbols.discard(symbol)
        self._record_cooldown(symbol, "EXTERNAL_SELL", net_pnl_pct=pnl_pct)
        self.notifier.trade_closed(
            symbol, "EXTERNAL_SELL", pos.entry_price, exit_px, pnl_pct,
            duration_sec=dur_sec, pnl_usdt=pnl_usdt, open_time=pos.open_time, close_time=fill_ts
        )
        return True

    def _handle_unsellable_or_flat_balance(
        self, symbol: str, pos, actual_qty: float, curr_price: float, context: str = "CLOSE", had_oco: bool = False
    ) -> str:
        """Handle zero or unsellable-dust balances in both _close_position and _sync_oco_stop.

        Returns:
          - 'CLOSED': reconciled an external sell fill via get_last_sell_fill and closed position cleanly
          - 'CLEARED': confirmed unsellable/zero balance twice and force-cleared ghost slot + Telegram alert
          - 'DEFERRED': coins are locked/sellable, lookup failed, or first check (1/2) — keep position for retry
        """
        pos_side = getattr(pos, 'side', 'LONG')
        if hasattr(self.exchange, 'get_asset_total'):
            try:
                total_qty = float(self._get_position_total_balance(symbol, side=pos_side) or 0.0)
            except Exception as exc:
                log.warning(f"[{context} DEFERRED] {symbol} total-balance lookup failed ({exc}); keeping position")
                return 'DEFERRED'
        else:
            total_qty = float(actual_qty or 0.0)

        # If total balance is still sellable (e.g. locked in an open order / OCO unlock lag), NEVER clear!
        if self._is_qty_sellable(symbol, total_qty, curr_price):
            upd = {}
            if (had_oco or context == "OCO SYNC") and getattr(cfg, 'USE_EXCHANGE_OCO', True):
                upd['oco_needs_sync'] = True
            self._update_pos_details(symbol, pos, updates=upd or None, pops=['_zero_bal_checks'], persist=True)
            log.warning(
                f"[{context} DEFERRED] {symbol} free balance unsellable ({actual_qty}) while total={total_qty} "
                f"is still held/locked; waiting for unlock."
            )
            if context == "CLOSE":
                self._alert_throttled(
                    f"close_zero_bal:{symbol}",
                    f"⚠️ {symbol} exit deferred: free balance={actual_qty}, total={total_qty} (locked).",
                )
            return 'DEFERRED'

        # Total balance is 0 or unsellable dust (e.g. 0-BNB residual dust):
        # First check whether Binance already recorded an external/untracked sell fill so we log exact PnL!
        no_open_locks = (
            (pos.details or {}).get('oco_order_list_id') is None
            and not (pos.details or {}).get('pending_sell_client_oid')
        )
        if no_open_locks and hasattr(self.exchange, 'get_last_sell_fill'):
            try:
                since_ms = int(pos.open_time * 1000) - 60_000
                try:
                    ext_fill = self.exchange.get_last_sell_fill(symbol, since_ms, side=pos_side)
                except TypeError:
                    ext_fill = self.exchange.get_last_sell_fill(symbol, since_ms)
                if ext_fill and self._finalize_external_sell_fill(symbol, pos, ext_fill):
                    return 'CLOSED'
            except Exception as exc:
                log.debug(f"[{context}] External fill lookup skipped for {symbol}: {exc}")

        if no_open_locks:
            z_cnt = int((pos.details or {}).get('_zero_bal_checks', 0) or 0) + 1
            upd = {'_zero_bal_checks': z_cnt}
            if (had_oco or context == "OCO SYNC") and getattr(cfg, 'USE_EXCHANGE_OCO', True):
                upd['oco_needs_sync'] = True
            self._update_pos_details(symbol, pos, updates=upd, persist=True)
            if z_cnt >= 2:
                reason_txt = (
                    f"unsellable dust (free={actual_qty}, total={total_qty})"
                    if total_qty > 0
                    else "zero balance on Binance (closed externally or liquidated)"
                )
                cleared = False
                if hasattr(self.risk_mgr, 'remove_ghost_position'):
                    cleared = self.risk_mgr.remove_ghost_position(symbol, reason=reason_txt)
                else:
                    self.risk_mgr.validate_positions(self.exchange)
                    cleared = not self.risk_mgr.has_position(symbol)
                if cleared:
                    self.sync_active_symbols()
                    self._alert_throttled(
                        f"ghost_pos_cleared:{symbol}",
                        f"⚠️ {symbol} ({pos_side}) {reason_txt}; force-cleared ghost position and freed trade slot.",
                    )
                    return 'CLEARED'
                return 'DEFERRED'

            log.warning(
                f"[{context} DEFERRED] {symbol} has unsellable/zero balance "
                f"(free={actual_qty}, total={total_qty}, check {z_cnt}/2); will force-clear on next confirmation."
            )
            if context == "CLOSE":
                self._alert_throttled(
                    f"close_zero_bal:{symbol}",
                    f"⚠️ {symbol} exit deferred (check {z_cnt}/2): free balance={actual_qty}, total={total_qty}.",
                )
            return 'DEFERRED'

        if (had_oco or context == "OCO SYNC") and getattr(cfg, 'USE_EXCHANGE_OCO', True):
            self._update_pos_details(symbol, pos, updates={'oco_needs_sync': True}, persist=True)
        log.warning(
            f"[{context} DEFERRED] {symbol} unsellable/zero free balance ({actual_qty}, total={total_qty}) "
            f"while OCO/pending sell lock is active."
        )
        return 'DEFERRED'

    def _check_bnb_reserve(self):
        """Warn in logs and Telegram (throttled to once/12h) if Live Spot BNB fee reserve is depleted or low."""
        if getattr(cfg, 'USE_TESTNET', False) or not getattr(cfg, 'WARN_ZERO_BNB', True):
            return
        if not hasattr(self.exchange, 'check_bnb_fee_reserve'):
            return
        try:
            min_bnb = float(getattr(cfg, 'MIN_BNB_FEE_RESERVE_USDT', 1.0) or 1.0)
            status = self.exchange.check_bnb_fee_reserve(min_bnb_usdt=min_bnb)
            if not status.get('ok', True):
                rsn = status.get('reason', 'LOW_BNB')
                bnb_free = float(status.get('bnb_free', 0.0) or 0.0)
                bnb_usdt = float(status.get('bnb_usdt', 0.0) or 0.0)
                if rsn == 'ZERO_BNB':
                    msg = (
                        "BNB fee reserve is 0.00 BNB! Binance will deduct 0.10% fees from bought "
                        "altcoins (creating unsellable LOT_SIZE dust). Top up ~$2-$5 BNB in Spot."
                    )
                else:
                    msg = (
                        f"BNB fee reserve is low ({bnb_free:.5f} BNB ~ ${bnb_usdt:.2f} USDT < ${min_bnb:.2f}). "
                        f"Top up BNB soon to keep the 25% fee discount and avoid altcoin dust."
                    )
                log.warning(f"[BNB FEE WARNING] {msg}")
                self._alert_throttled("bnb_fee_reserve", msg, min_interval=43200.0)
        except Exception as e:
            log.debug(f"[BNB CHECK] Skipped: {e}")

    def _alert_throttled(self, key: str, message: str, min_interval: float = 900.0):
        """Send a Telegram operational alert at most once per `min_interval` seconds per key."""
        if not hasattr(self.notifier, 'alert'):
            return
        now = time.time()
        with self._state_lock:
            last = self._last_alerts.get(key, 0.0)
            if now - last < min_interval:
                return
            self._last_alerts[key] = now
        try:
            self.notifier.alert(message)
        except Exception as e:
            log.warning(f"[ALERT ERROR] {key}: {e}")

    def _record_cooldown(self, symbol: str, reason: str, net_pnl_pct: float = None) -> int:
        """Apply and persist per-symbol post-exit cooldown (12h after losing SL/invalidation, 1h after wins/BE)."""
        cooldown_sec = getattr(cfg, 'SYMBOL_COOLDOWN_SEC', 3600)
        if getattr(cfg, 'STRATEGY_MODE', 'capitulation') == 'capitulation':
            rsn_str = str(reason or '')
            if net_pnl_pct is None:
                is_lockout = "STOP_LOSS" in rsn_str
            else:
                is_lockout = (net_pnl_pct < 0) and (
                    "STOP_LOSS" in rsn_str or rsn_str in ("TREND_INVALIDATED", "MAX_HOLD_TIMEOUT")
                )
            if is_lockout:
                cooldown_sec = max(cooldown_sec, getattr(cfg, 'COOLDOWN_AFTER_SL_SEC', 43200))
        with self._state_lock:
            self._symbol_cooldowns[symbol] = time.time() + cooldown_sec
        self._save_scanner_state()
        return cooldown_sec

    def _is_signal_stale(self, res) -> bool:
        """Return True if a real-epoch signal's closed candle ended longer ago than MAX_SIGNAL_AGE_SEC."""
        lct = getattr(res, 'last_closed_time', 0) or 0
        if lct < 1_000_000_000:
            return False
        tf = getattr(res, 'timeframe', getattr(cfg, 'SCANNER_INTERVAL', '15m'))
        bar_sec = _INTERVAL_SECONDS.get(tf, 900)
        base_max_age = float(getattr(cfg, 'MAX_SIGNAL_AGE_SEC', 480))
        if base_max_age <= 0:
            return False
        max_age = max(base_max_age, int(bar_sec * 0.5)) if bar_sec > 900 else base_max_age
        age = time.time() - (float(lct) + bar_sec)
        if age > max_age:
            log.warning(
                f"[STALE SIGNAL] {res.symbol} ({tf}) closed {age:.0f}s ago "
                f"(> max {max_age:.0f}s) - skipping entry"
            )
            return True
        return False

    def start(self):
        self._running = True
        threading.Thread(target=self._scan_loop, name='scanner-scan', daemon=True).start()
        threading.Thread(target=self._monitor_loop, name='scanner-monitor', daemon=True).start()
        log.info("[SCANNER ENGINE] Started - scan + monitor threads running")

    def stop(self):
        self._running = False

    def _scan_loop(self):
        rescan_sec = int(getattr(cfg, 'SCANNER_RESCAN_INTERVAL', 300) or 300)
        while self._running:
            try:
                self._scan_tick()
            except Exception as e:
                log.error(f"[SCANNER ENGINE ERROR] {e}", exc_info=True)

            if getattr(cfg, 'ALIGN_SCANS_TO_CANDLE', True) and rescan_sec > 0:
                offset_sec = int(getattr(cfg, 'SCAN_ALIGN_OFFSET_SEC', 3))
                now_s = int(time.time())
                next_slot = ((now_s // rescan_sec) + 1) * rescan_sec + offset_sec
                wait_sec = max(1, next_slot - now_s)
            else:
                wait_sec = max(1, rescan_sec)

            for _ in range(wait_sec):
                if not self._running:
                    break
                time.sleep(1)

    def _scan_tick(self):
        # C-4: Always reconcile persisted pending_buys BEFORE Spot equity valuation & circuit breaker
        # so a filled buy after restart is tracked in pos_symbols and never looks like a 99% balance wipe!
        self._reconcile_pending_buys()

        dm_pending_buys = self.dyn3t.pending_buy_count() if ((not self._is_futures()) and self.dyn3t is not None) else 0
        portfolio_val = 0.0
        if (not self._is_futures()) and (self._pending_buy_count() + dm_pending_buys) > 0:
            if getattr(self.risk_mgr, '_halted', False) or getattr(self.risk_mgr, 'peak_halted', False):
                self._run_dyn3t_scan(0.0, circuit_halted=True)
                return
            log.info(
                f"[CIRCUIT BREAKER DEFERRED] {self._pending_buy_count() + dm_pending_buys} unresolved Spot pending buy(s); "
                f"deferring Spot equity/breaker check until reconciled."
            )
            if self.risk_mgr.is_loss_halted():
                return
            if self.risk_mgr.open_count() + self._pending_buy_count() >= getattr(cfg, 'MAX_OPEN_TRADES', 1):
                log.info("[SCANNER ENGINE] Max open trades (or unresolved entry) reached - skipping scan")
                return
        else:
            # F-07: Always evaluate portfolio value, daily heartbeat, and circuit breaker BEFORE loss-halt return
            # so daily heartbeats & drawdown checks never get skipped during a consecutive-loss cooldown.
            pos_symbols, pos_qty, pos_fallback_prices = self._combined_spot_holdings()
            try:
                portfolio_val = self.exchange.get_portfolio_value(
                    symbols=pos_symbols, quantities=pos_qty, fallback_prices=pos_fallback_prices
                )
            except TypeError:
                portfolio_val = self.exchange.get_portfolio_value(symbols=pos_symbols, quantities=pos_qty)
            if portfolio_val > 0:
                self._maybe_send_daily_heartbeat(portfolio_val)
            self._check_bnb_reserve()

            if self.risk_mgr.check_circuit_breaker(portfolio_val):
                today_str = str(datetime.now(timezone.utc).date())
                if self._breaker_alerted_date != today_str:
                    self._breaker_alerted_date = today_str
                    if hasattr(self.notifier, 'alert'):
                        halt_rsn = getattr(self.risk_mgr, 'last_halt_reason', '') or 'Daily loss limit reached'
                        hint = (
                            " (Review logs & run: python bot.py --reset-breaker to resume)"
                            if ("peak equity drawdown" in halt_rsn.lower() or getattr(self.risk_mgr, 'peak_halted', False))
                            else ""
                        )
                        self.notifier.alert(f"🛑 Circuit breaker tripped! {halt_rsn}. Trading halted.{hint}")
                # Even while halted, allow DYN3T bear-cash exits (risk-reducing only; blocks new buys)
                self._run_dyn3t_scan(portfolio_val, circuit_halted=True)
                return

            if self.risk_mgr.is_loss_halted():
                halt_until = getattr(self.risk_mgr, '_loss_halt_until', 0)
                res_str = ""
                if halt_until and halt_until > time.time():
                    if hasattr(self.notifier, '_format_ts'):
                        res_str = f" Resumes at {self.notifier._format_ts(halt_until)}."
                    else:
                        rem_m = max(1, int((halt_until - time.time() + 59) // 60))
                        res_str = f" Resumes in ~{rem_m}m."
                # Alert once per halt window (instead of repeating every hour) with exact resume timestamp.
                self._alert_throttled(
                    f"loss_halt:{int(halt_until)}",
                    f"⏸️ Consecutive loss halt active ({getattr(self.risk_mgr, 'consecutive_losses', 0)} consecutive losses); scanning paused.{res_str}",
                    min_interval=86400.0,
                )
                self._run_dyn3t_scan(portfolio_val, circuit_halted=True)
                return

            if self.risk_mgr.open_count() + self._pending_buy_count() >= getattr(cfg, 'MAX_OPEN_TRADES', 1):
                log.info("[SCANNER ENGINE] Max open trades (or unresolved entry) reached - skipping scan")
                self._run_dyn3t_scan(portfolio_val, circuit_halted=False)
                return

        btc_status = self.scanner.check_btc_regime()

        # F-11: Copy active_symbols + pending_buys under lock so unresolved entries are never rescanned
        with self._state_lock:
            active_copy = list(self._active_symbols | set(self._pending_buys.keys()))
        try:
            results = self.scanner.scan_market(active_symbols=active_copy, btc_regime=btc_status)
        except TypeError:
            results = self.scanner.scan_market(active_symbols=active_copy)

        if not results:
            log.info("[SCANNER ENGINE] No candidates passed scoring threshold")
            try:
                update_forward_returns(self.exchange, price_map=getattr(self.scanner, '_last_tickers_24h', None))
            except TypeError:
                update_forward_returns(self.exchange)
            except Exception as e:
                log.warning(f"[SCAN LOGGER] Forward tracking exception: {e}")
            self._rotate_scores()
            self._run_dyn3t_scan(portfolio_val, circuit_halted=False)
            return

        now = time.time()
        high_thresh = getattr(cfg, 'HIGH_SCORE_THRESHOLD', 80)
        require_confirm = getattr(cfg, 'REQUIRE_CONFIRMATION', True)
        expired_removed = False

        try:
            for res in results:
                symbol = res.symbol
                score = res.score
                closed_time = res.last_closed_time

                # F-10: Check symbol cooldown under lock
                with self._state_lock:
                    if symbol in self._symbol_cooldowns:
                        if now < self._symbol_cooldowns[symbol]:
                            remaining = int(self._symbol_cooldowns[symbol] - now)
                            log.info(f"[SCANNER ENGINE] {symbol} is in cooldown ({remaining}s remaining) - skipping")
                            continue
                        else:
                            del self._symbol_cooldowns[symbol]
                            expired_removed = True

                cand_type = str(getattr(res, 'candidate_type', 'standard') or 'standard')
                cand_side = str(getattr(res, 'side', 'LONG') or 'LONG').upper()

                # 1a. CTA 4h Trend Regime Gate: LONG requires BULLISH BTC; SHORT requires BEARISH BTC
                if cand_type == 'cta_trend':
                    if cand_side == 'LONG' and btc_status != 'BULLISH':
                        log.info(f"[SCANNER ENGINE] BTC regime {btc_status} - skipping CTA LONG trend for {symbol}")
                        continue
                    if cand_side == 'SHORT' and btc_status != 'BEARISH':
                        log.info(f"[SCANNER ENGINE] BTC regime {btc_status} - skipping CTA SHORT trend for {symbol}")
                        continue
                elif cand_type == 'funding_squeeze':
                    # Hybrid v5C: Short-Squeeze LONGs (extreme negative funding) allowed in any regime; Long-Squeeze SHORTs require BEARISH BTC
                    if cand_side == 'SHORT' and btc_status != 'BEARISH':
                        log.info(f"[SCANNER ENGINE] BTC regime {btc_status} - skipping Funding-Squeeze SHORT for {symbol}")
                        continue
                else:
                    # 1b. Block counter-trend Extreme Climax SHORTs during confirmed BTC Bull uptrends
                    if cand_side == 'SHORT' and btc_status == 'BULLISH' and getattr(cfg, 'FUTURES_BLOCK_SHORTS_IN_BULL_BTC', True):
                        log.info(f"[SCANNER ENGINE] BTC regime BULLISH - skipping counter-trend SHORT for {symbol} (score {score:.0f})")
                        continue
                    # 1b2. On Futures, block counter-trend LONG knife-catches during confirmed BTC Bear downtrends (let SHORT engine work!)
                    if self._is_futures() and cand_side == 'LONG' and btc_status == 'BEARISH' and getattr(cfg, 'FUTURES_BLOCK_LONGS_IN_BEAR_BTC', True):
                        log.info(f"[SCANNER ENGINE] BTC regime BEARISH on Futures - skipping counter-trend LONG for {symbol} (score {score:.0f})")
                        continue
                    # 1c. In BEARISH BTC regime, only allow Extreme Capitulation (>= high_thresh)
                    if btc_status == "BEARISH" and not (
                        getattr(cfg, 'STRATEGY_MODE', 'capitulation') == 'capitulation' and score >= high_thresh
                    ):
                        log.info(f"[SCANNER ENGINE] BTC regime BEARISH - skipping entry for {symbol} (score {score:.0f})")
                        continue

                if self._is_signal_stale(res):
                    continue

                # 2. High Score Override (>=80) fast-tracks entry
                if score >= high_thresh and getattr(cfg, 'ENABLE_HIGH_SCORE_OVERRIDE', True):
                    log.info(f"[CONFIRMATION BYPASS] {symbol} score {score:.0f} >= {high_thresh:.0f} - fast-tracking entry!")
                    if self._execute_entry(res):
                        break
                    continue

                # 2-Scan Candle-Based Confirmation System
                if require_confirm:
                    self._curr_high_scores[symbol] = {
                        'score': score,
                        'last_closed_time': closed_time,
                        'recorded_at': now,
                    }

                    if symbol in self._prev_high_scores:
                        prev_info = self._prev_high_scores[symbol]
                        prev_score = prev_info.get('score', 0)
                        prev_time = prev_info.get('last_closed_time', 0)

                        if closed_time > prev_time:
                            log.info(f"[CONFIRMATION CONFIRMED] {symbol} scored high on distinct candles ({prev_score:.0f} -> {score:.0f}) - executing!")
                            if self._execute_entry(res):
                                self._curr_high_scores.pop(symbol, None)
                                self._prev_high_scores.pop(symbol, None)
                                break
                        else:
                            log.info(f"[CONFIRMATION WAIT] {symbol} same candle as previous scan ({closed_time}) - waiting for next closed candle")
                    else:
                        log.info(f"[CONFIRMATION WAIT] {symbol} score {score:.0f} >= 60 - waiting for 2nd scan confirmation")
                else:
                    if self._execute_entry(res):
                        break
        finally:
            if expired_removed:
                self._save_scanner_state()
            # Log candidates & update historical forward returns AFTER entry execution (avoids retry lag on buys)
            try:
                log_scan_candidates(results, self.exchange)
                try:
                    update_forward_returns(self.exchange, price_map=getattr(self.scanner, '_last_tickers_24h', None))
                except TypeError:
                    update_forward_returns(self.exchange)
            except Exception as e:
                log.warning(f"[SCAN LOGGER] Forward tracking exception: {e}")

        self._rotate_scores()
        # Run Spot DYN3T AFTER CTA+ priority entries so CTA+ always gets first claim on idle USDT
        self._run_dyn3t_scan(portfolio_val, circuit_halted=False)

    def _pending_buy_count(self) -> int:
        with self._state_lock:
            return len(self._pending_buys)

    @staticmethod
    def _extract_order_exec_qty(order) -> float:
        if not order:
            return 0.0
        if 'executedQty' in order:
            return float(order.get('executedQty') or 0)
        if order.get('fills'):
            return sum(float(f.get('qty', 0) or 0) for f in order['fills'])
        return 0.0

    def _order_is_terminal(self, order) -> bool:
        if hasattr(self.exchange, 'is_order_terminal'):
            return bool(self.exchange.is_order_terminal(order))
        return BinanceConnector.is_order_terminal(order)

    def _call_market_buy(self, symbol: str, usdt_amount: float = 0.0, client_oid: str = None, on_oid_update=None):
        if client_oid is not None:
            if on_oid_update is not None:
                try:
                    return self.exchange.market_buy(
                        symbol, usdt_amount=usdt_amount, client_oid=client_oid, on_oid_update=on_oid_update
                    )
                except TypeError:
                    pass
            try:
                return self.exchange.market_buy(symbol, usdt_amount=usdt_amount, client_oid=client_oid)
            except TypeError:
                pass
        return self.exchange.market_buy(symbol, usdt_amount=usdt_amount)

    def _is_futures(self) -> bool:
        return bool(
            getattr(self.exchange, 'is_futures', False)
            or str(getattr(cfg, 'TRADING_MARKET', 'spot') or 'spot').lower() == 'futures'
        )

    def _call_entry_order(
        self, symbol: str, side: str, usdt_amount: float = 0.0,
        client_oid: str = None, on_oid_update=None, leverage: int = None,
    ):
        side_norm = str(side or 'LONG').upper()
        if self._is_futures() and hasattr(self.exchange, 'open_futures_position'):
            raw_lev = leverage if leverage is not None else getattr(cfg, 'FUTURES_LEVERAGE', 2)
            lev = max(1, min(int(raw_lev or 2), 10))
            notional = usdt_amount * lev
            try:
                return self.exchange.open_futures_position(
                    symbol, side=side_norm, notional_usdt=notional,
                    client_oid=client_oid, on_oid_update=on_oid_update, leverage=lev,
                )
            except TypeError:
                return self.exchange.open_futures_position(
                    symbol, side=side_norm, notional_usdt=notional,
                    client_oid=client_oid, on_oid_update=on_oid_update,
                )
        if on_oid_update is not None:
            try:
                return self._call_market_buy(symbol, usdt_amount=usdt_amount, client_oid=client_oid, on_oid_update=on_oid_update)
            except TypeError:
                pass
        return self._call_market_buy(symbol, usdt_amount=usdt_amount, client_oid=client_oid)

    def _call_market_sell(self, symbol: str, sell_qty: float, client_oid: str = None):
        if client_oid is not None:
            try:
                return self.exchange.market_sell(symbol, sell_qty, client_oid=client_oid)
            except TypeError:
                pass
        return self.exchange.market_sell(symbol, sell_qty)

    def _call_exit_order(
        self, symbol: str, sell_qty: float, side: str = 'LONG',
        client_oid: str = None, urgent: bool = True, on_oid_update=None,
    ):
        side_norm = str(side or 'LONG').upper()
        if (
            (not urgent)
            and getattr(cfg, 'USE_MAKER_NONURGENT_EXITS', False)
            and hasattr(self.exchange, 'close_position_maker_with_fallback')
        ):
            try:
                return self.exchange.close_position_maker_with_fallback(
                    symbol, sell_qty, side=side_norm, client_oid=client_oid, on_oid_update=on_oid_update
                )
            except TypeError:
                return self.exchange.close_position_maker_with_fallback(
                    symbol, sell_qty, client_oid=client_oid, on_oid_update=on_oid_update
                )
        if self._is_futures() and hasattr(self.exchange, 'close_position_market'):
            return self.exchange.close_position_market(symbol, sell_qty, side=side_norm, client_oid=client_oid)
        return self._call_market_sell(symbol, sell_qty, client_oid=client_oid)

    def _create_protective_order(self, symbol: str, qty: float, tp: float, sl: float, side: str = 'LONG'):
        side_norm = str(side or 'LONG').upper()
        if side_norm == 'SHORT' or self._is_futures():
            try:
                return self.exchange.create_oco_sell(symbol, qty, tp, sl, side=side_norm)
            except TypeError:
                pass
        return self.exchange.create_oco_sell(symbol, qty, tp, sl)

    def _get_position_free_balance(self, symbol: str, side: str = 'LONG') -> float:
        if side == 'SHORT' or self._is_futures():
            try:
                return self.exchange.get_asset_balance_fresh(symbol, side=side)
            except TypeError:
                pass
            return self.exchange.get_asset_balance_fresh(symbol)
        raw_free = float(self.exchange.get_asset_balance_fresh(symbol) or 0.0)
        dm_qty = self._dyn3t_held_qty(symbol)
        return max(0.0, raw_free - dm_qty) if dm_qty > 0 else raw_free

    def _get_position_total_balance(self, symbol: str, side: str = 'LONG') -> float:
        if not hasattr(self.exchange, 'get_asset_total'):
            return 0.0
        if side == 'SHORT' or self._is_futures():
            try:
                return self.exchange.get_asset_total(symbol, side=side)
            except TypeError:
                pass
            return self.exchange.get_asset_total(symbol)
        raw_total = float(self.exchange.get_asset_total(symbol) or 0.0)
        dm_qty = self._dyn3t_held_qty(symbol)
        return max(0.0, raw_total - dm_qty) if dm_qty > 0 else raw_total

    def _clear_pending_buy(self, symbol: str) -> bool:
        with self._state_lock:
            self._pending_buys.pop(symbol, None)
        return self._save_scanner_state()

    def _reconcile_pending_buys(self):
        """Reconcile any persisted unresolved entry clientOrderIds before scanning or allowing new entries."""
        if (not self._is_futures()) and self.dyn3t is not None:
            try:
                self.dyn3t.reconcile_pending()
            except Exception as e:
                log.warning(f"[DYN3T RECONCILE ERROR] {e}")
        if not hasattr(self.exchange, 'reconcile_client_order_strict'):
            return
        with self._order_reconcile_lock:
            with self._state_lock:
                pending_items = list(self._pending_buys.items())
            for symbol, meta in pending_items:
                with self._state_lock:
                    if symbol in self._in_flight_buys:
                        log.info(f"[PENDING BUY] {symbol} initial submission in progress; skipping reconciliation")
                        continue
                client_oid = (meta or {}).get('client_oid')
                if not client_oid:
                    self._clear_pending_buy(symbol)
                    continue
                if self.risk_mgr.has_position(symbol):
                    existing_pos = self.risk_mgr.get_position(symbol)
                    if existing_pos and existing_pos.details.get('oco_order_list_id') is None and getattr(cfg, 'USE_EXCHANGE_OCO', True):
                        self._update_pos_details(symbol, existing_pos, updates={'oco_needs_sync': True}, persist=True)
                    with self._state_lock:
                        self._active_symbols.add(symbol)
                    self._clear_pending_buy(symbol)
                    continue

                state, order = self.exchange.reconcile_client_order_strict(symbol, client_oid)
                if state == 'NOT_FOUND':
                    if (meta or {}).get('state') == 'SUBMITTING':
                        now_ts = time.time()
                        created_at = float((meta or {}).get('created_at') or 0.0)
                        if created_at <= 0.0:
                            created_at = now_ts
                            with self._state_lock:
                                if symbol in self._pending_buys:
                                    self._pending_buys[symbol]['created_at'] = created_at
                        age = max(0.0, now_ts - created_at)
                        grace_sec = float(getattr(cfg, 'SUBMITTING_RECOVERY_GRACE_SEC', 15.0))
                        min_checks = max(1, int(getattr(cfg, 'SUBMITTING_NOT_FOUND_CONFIRMATIONS', 2)))
                        checks = int((meta or {}).get('not_found_checks') or 0) + 1
                        if checks < min_checks or age < grace_sec:
                            with self._state_lock:
                                if symbol in self._pending_buys:
                                    self._pending_buys[symbol]['not_found_checks'] = checks
                            self._save_scanner_state()
                            log.warning(
                                f"[PENDING BUY] {symbol} {client_oid} was SUBMITTING before restart and "
                                f"returned -2013 (check {checks}/{min_checks}, age {age:.1f}s/{grace_sec:.1f}s); keeping lock"
                            )
                            continue
                    log.info(f"[PENDING BUY] {symbol} {client_oid} confirmed not found (-2013); clearing pending entry")
                    self._clear_pending_buy(symbol)
                elif state == 'FOUND' and order is not None:
                    if not self._order_is_terminal(order):
                        with self._state_lock:
                            if symbol in self._pending_buys:
                                self._pending_buys[symbol]['state'] = 'PENDING'
                        self._save_scanner_state()
                        log.warning(
                            f"[PENDING BUY] {symbol} {client_oid} still non-terminal "
                            f"(status={order.get('status')}); keeping pending lock"
                        )
                        continue
                    # Finalize and persist RiskManager position FIRST before clearing pending_buys
                    self._finalize_buy_order(symbol, order, meta, clear_pending=True)
                else:
                    log.warning(f"[PENDING BUY] {symbol} {client_oid} could not be verified ({state}); keeping lock")

    def _finalize_buy_order(self, symbol: str, order: dict, meta: dict, clear_pending: bool = False) -> bool:
        """Persist position in RiskManager first, clear pending_buy only once durable, then notify/OCO/chart."""
        fill_price = self.exchange.avg_fill_price(order)
        if fill_price <= 0:
            fill_price = float(meta.get('price') or 0.0)

        exec_qty = self.exchange.net_executed_qty(order, symbol)  # net of commission paid in the coin
        if exec_qty <= 0:
            log.error(
                f"[ENTRY ABORTED] Market buy for {symbol} returned 0 executed qty "
                f"(status={order.get('status', 'UNKNOWN')}); refusing to open phantom position."
            )
            if clear_pending:
                self._clear_pending_buy(symbol)
            return True

        if self.risk_mgr.has_position(symbol):
            log.warning(f"[ENTRY SKIPPED] Position already tracked for {symbol}")
            if clear_pending:
                self._clear_pending_buy(symbol)
            return True

        tx_ms = order.get('transactTime') or order.get('updateTime') or order.get('time')
        entry_ts = (float(tx_ms) / 1000.0) if tx_ms else None

        details = dict(meta.get('scan_details') or {})
        cand_type = str(meta.get('candidate_type') or details.get('candidate_type') or 'standard')
        pos_kind = 'cta_trend' if cand_type == 'cta_trend' else 'scanner'
        if meta.get('atr'):
            details.setdefault('atr', float(meta.get('atr') or 0.0))
        if cand_type != 'standard':
            details['candidate_type'] = cand_type
        side = str(meta.get('side') or details.get('side') or 'LONG').upper()
        if side not in ('LONG', 'SHORT'):
            side = 'LONG'
        if side == 'SHORT':
            details['side'] = 'SHORT'
        if getattr(cfg, 'USE_EXCHANGE_OCO', True):
            details.setdefault('oco_needs_sync', True)
        if meta.get('client_oid'):
            details['entry_client_oid'] = meta['client_oid']

        try:
            pos = self.risk_mgr.open_position(
                symbol=symbol,
                entry_price=fill_price,
                quantity=exec_qty,
                kind=pos_kind,
                atr_value=float(meta.get('atr') or 0.0),
                entry_reason=str(meta.get('reason') or "SCANNER"),
                entry_score=float(meta.get('score') or 0.0),
                details=details,
                open_time=entry_ts if (entry_ts and entry_ts > 0) else None,
                side=side,
            )
        except TypeError:
            pos = self.risk_mgr.open_position(
                symbol=symbol,
                entry_price=fill_price,
                quantity=exec_qty,
                kind=pos_kind,
                atr_value=float(meta.get('atr') or 0.0),
                entry_reason=str(meta.get('reason') or "SCANNER"),
                entry_score=float(meta.get('score') or 0.0),
                details=details,
                open_time=entry_ts if (entry_ts and entry_ts > 0) else None,
            )

        if not pos and not self.risk_mgr.has_position(symbol):
            log.error(f"[ENTRY PERSIST ERROR] RiskManager refused/failed opening position for {symbol}; retaining pending buy record")
            return False

        if pos and entry_ts and entry_ts > 0 and abs(pos.open_time - entry_ts) > 1e-6:
            pos.open_time = entry_ts
            if not self.risk_mgr.persist_positions():
                log.error(f"[ENTRY PERSIST ERROR] Failed updating open_time for {symbol}; retaining pending buy record")
                return False

        # Position is now durably persisted in positions.json — safe to clear pending buy lock
        if clear_pending:
            self._clear_pending_buy(symbol)

        with self._state_lock:
            self._active_symbols.add(symbol)
        tf = meta.get('timeframe', getattr(cfg, 'SCANNER_INTERVAL', '15m'))
        max_hold_h = 0 if pos_kind == 'cta_trend' else getattr(cfg, 'MAX_SCANNER_HOLD_HOURS', 8)
        target_pos = pos or self.risk_mgr.get_position(symbol)
        if target_pos:
            used_lev = int(meta.get('leverage') or getattr(cfg, 'FUTURES_LEVERAGE', 2) or 2)
            side_label = f"{side} {used_lev}x" if self._is_futures() else "BUY"
            eng_lbl = (
                ("4h CTA Trend" if self._is_futures() else "4h CTA+ Trend") if cand_type == 'cta_trend'
                else ("1h Funding-Squeeze" if cand_type == 'funding_squeeze' else "Sniper")
            )
            if meta.get('is_aplus'):
                eng_lbl += " [A+]"
            atr_val_m = float(meta.get('atr') or 0.0)
            atr_pct_m = (atr_val_m / fill_price * 100.0) if (atr_val_m > 0 and fill_price > 0) else None
            try:
                self.notifier.trade_opened(
                    symbol, side_label, fill_price, exec_qty, target_pos.stop_loss, target_pos.take_profit,
                    timeframe=tf, max_hold_hours=max_hold_h, open_time=target_pos.open_time,
                    engine=eng_lbl, score=float(meta.get('score') or 0.0), atr_pct=atr_pct_m,
                )
            except TypeError:
                self.notifier.trade_opened(
                    symbol, side_label, fill_price, exec_qty, target_pos.stop_loss, target_pos.take_profit,
                    timeframe=tf, max_hold_hours=max_hold_h, open_time=target_pos.open_time,
                )

            # Submit native exchange-side OCO / Futures protective bracket
            if getattr(cfg, 'USE_EXCHANGE_OCO', True):
                try:
                    oco = self._create_protective_order(symbol, exec_qty, target_pos.take_profit, target_pos.stop_loss, side=side)
                    if oco is None and getattr(self.exchange, 'last_oco_filter_rejected', False):
                        self._update_pos_details(
                            symbol, target_pos,
                            updates={'oco_needs_sync': False, 'oco_filter_blocked_qty': round(exec_qty, 8)},
                            pops=['oco_order_list_id', 'oco_stop_loss'],
                            persist=True,
                        )
                        log.warning(
                            f"[OCO ENTRY SKIPPED] {symbol} qty={exec_qty} rejected by exchange filters (-1013/minQty); "
                            f"relying on client-side monitor exits."
                        )
                    else:
                        self._record_or_rollback_oco(symbol, target_pos, oco, target_pos.stop_loss, tag="OCO ENTRY")
                        if oco is None:
                            mkt_lbl = "Futures" if self._is_futures() else "Spot"
                            stop_lbl = "STOP_MARKET" if self._is_futures() else "OCO stop-loss"
                            self._alert_throttled(
                                f"no_stop:{symbol}",
                                f"🚨 CRITICAL: {symbol} open {mkt_lbl} position has NO confirmed exchange-side {stop_lbl}! "
                                f"Client-side 30s monitor + automatic stop re-sync active.",
                            )
                        elif isinstance(oco, dict) and oco.get('partial_protection'):
                            self._alert_throttled(
                                f"fut_partial_stop:{symbol}",
                                f"⚠️ {symbol}: Exchange STOP_MARKET is active, but TAKE_PROFIT leg was rejected; "
                                f"local monitor managing Take-Profit.",
                            )
                except Exception as e:
                    self._update_pos_details(symbol, target_pos, updates={'oco_needs_sync': True}, persist=True)
                    log.warning(f"[OCO EXCEPTION] Could not place OCO: {e}")
                    mkt_lbl = "Futures" if self._is_futures() else "Spot"
                    stop_lbl = "STOP_MARKET" if self._is_futures() else "OCO stop-loss"
                    self._alert_throttled(
                        f"no_stop_exc:{symbol}",
                        f"🚨 CRITICAL: {symbol} open {mkt_lbl} position failed placing exchange {stop_lbl} ({e}); "
                        f"client-side monitor + re-sync active.",
                    )

            # Save chart snapshot on entry (fetch 100 bars so 50-bar chart has warmed-up indicators)
            try:
                df = self.exchange.get_candles(symbol, interval=tf, limit=100)
                chart_path = save_trade_chart(
                    symbol, df, fill_price, fill_price, 0.0, 0.0,
                    "ENTRY", target_pos.stop_loss, target_pos.take_profit
                )
                if chart_path and hasattr(self.notifier, 'send_photo'):
                    self.notifier.send_photo(chart_path, caption=f"📈 {symbol} [{tf}] — ENTRY @ {fill_price:.6g}")
            except Exception as e:
                log.warning(f"[CHART LOGGER] Entry chart failed: {e}")
        return True

    def send_startup_notification(self):
        """Send a Telegram status card on bot start/restart with market mode, balances, open slots, and record."""
        if not getattr(cfg, 'ENABLE_STARTUP_NOTIFICATION', True):
            return
        if not hasattr(self.notifier, 'startup_heartbeat'):
            return
        try:
            free_usdt = float(self.exchange.get_usdt_balance() or 0.0)
            pos_symbols, pos_qty, pos_fallback = self._combined_spot_holdings()
            open_labels = []
            is_fut = self._is_futures()
            for s in self.risk_mgr.all_position_symbols():
                p_ = self.risk_mgr.get_position(s)
                if p_:
                    side_lbl = f" {getattr(p_, 'side', 'LONG')}" if is_fut else ""
                    open_labels.append(f"{s}{side_lbl}")
            if (not is_fut) and self.dyn3t is not None:
                for dm_lbl in self.dyn3t.summary_labels():
                    open_labels.append(f"DM:{dm_lbl}")
            portfolio_val = free_usdt
            if hasattr(self.exchange, 'get_portfolio_value'):
                try:
                    pv = float(self.exchange.get_portfolio_value(
                        symbols=pos_symbols, quantities=pos_qty, fallback_prices=pos_fallback
                    ) or 0.0)
                except TypeError:
                    pv = float(self.exchange.get_portfolio_value(symbols=pos_symbols, quantities=pos_qty) or 0.0)
                if pv > 0:
                    portfolio_val = pv
            peak_val = float(getattr(self.risk_mgr, 'peak_balance', None) or portfolio_val)
            stats = self.risk_mgr.get_expectancy_stats() if hasattr(self.risk_mgr, 'get_expectancy_stats') else {}
            loss_fn = getattr(cfg, 'LOSS_STATE_FILE', 'loss_state.json')
            is_restart = bool(self._loaded_existing_state or Path(loss_fn).exists() or len(open_labels) > 0)
            self.notifier.startup_heartbeat(
                portfolio_val=portfolio_val,
                free_usdt=free_usdt,
                peak_val=peak_val,
                open_positions=open_labels,
                stats=stats,
                is_restart=is_restart,
            )
            log.info(
                f"[STARTUP HEARTBEAT] Sent ({'RESTART' if is_restart else 'START'}) | "
                f"Equity=${portfolio_val:.2f} (Free=${free_usdt:.2f}) | Open={len(open_labels)}"
            )
        except Exception as e:
            log.warning(f"[STARTUP HEARTBEAT ERROR] {e}")

    def _maybe_send_daily_heartbeat(self, portfolio_val: float):
        if not getattr(cfg, 'ENABLE_DAILY_HEARTBEAT', False):
            return
        today_str = str(datetime.now(timezone.utc).date())
        if self._heartbeat_sent_date == today_str:
            return
        try:
            stats = self.risk_mgr.get_expectancy_stats() if hasattr(self.risk_mgr, 'get_expectancy_stats') else {}
            peak_val = getattr(self.risk_mgr, 'peak_balance', None) or portfolio_val
            open_cnt = self.risk_mgr.open_count()
            log.info(
                f"[HEARTBEAT] Equity=${portfolio_val:.2f} (Peak=${peak_val:.2f}) | Open={open_cnt} | "
                f"Trades={stats.get('total_trades', 0)} ({stats.get('win_rate_pct', 0.0):.1f}% WR, "
                f"Exp=${stats.get('expectancy_usdt', 0.0):+.2f})"
            )
            sent_ok = True
            if hasattr(self.notifier, 'daily_heartbeat'):
                res = self.notifier.daily_heartbeat(portfolio_val, peak_val, open_cnt, stats)
                if getattr(self.notifier, 'enabled', False) and res is False:
                    sent_ok = False
            if sent_ok:
                self._heartbeat_sent_date = today_str
                self._save_scanner_state()
        except Exception as e:
            log.warning(f"[HEARTBEAT ERROR] {e}")

    def _execute_entry(self, res: ScanResult) -> bool:
        symbol = res.symbol
        price = res.close_price
        side = str(getattr(res, 'side', 'LONG') or 'LONG').upper()
        if side not in ('LONG', 'SHORT'):
            side = 'LONG'
        is_fut = self._is_futures()
        is_aplus = bool(getattr(res, 'is_aplus', False)) and bool(getattr(cfg, 'ENABLE_CONVICTION_SIZING', True))
        base_lev = max(1, min(int(getattr(cfg, 'FUTURES_LEVERAGE', 2) or 2), 10))
        aplus_lev = max(base_lev, min(int(getattr(cfg, 'FUTURES_APLUS_LEVERAGE', 5) or 5), 10))
        lev = (aplus_lev if is_aplus else base_lev) if is_fut else 1

        bal = self.exchange.get_usdt_balance()
        max_usdt = float(getattr(cfg, 'MAX_TRADE_USDT', 20.0) or 0.0)
        max_open = max(1, int(getattr(cfg, 'MAX_OPEN_TRADES', 1) or 1))
        # F-18: Use SCANNER_TRADE_PCT config instead of hardcoded 0.99; MAX_TRADE_USDT<=0 auto-scales across slots
        raw_trade_pct = float(getattr(cfg, 'SCANNER_TRADE_PCT', 99)) / 100.0
        # Reserve >=8% free margin headroom on Futures to avoid -2019 rejection on mark-to-book + taker fee reserve
        avail_cap_pct = min(raw_trade_pct, 0.92) if is_fut else raw_trade_pct
        total_equity = bal
        if hasattr(self.exchange, 'get_portfolio_value') and (self.risk_mgr.open_count() > 0 or is_fut):
            try:
                pos_syms = self.risk_mgr.all_position_symbols()
                pos_qty = {}
                pos_fb = {}
                for s in pos_syms:
                    p_obj = self.risk_mgr.get_position(s)
                    if p_obj:
                        pos_qty[s] = p_obj.quantity
                        if p_obj.entry_price > 0:
                            pos_fb[s] = p_obj.entry_price
                try:
                    pv = float(self.exchange.get_portfolio_value(symbols=pos_syms, quantities=pos_qty, fallback_prices=pos_fb) or 0.0)
                except TypeError:
                    pv = float(self.exchange.get_portfolio_value(symbols=pos_syms, quantities=pos_qty) or 0.0)
                if pv > 0:
                    total_equity = pv
            except Exception:
                total_equity = bal

        if max_usdt <= 0:
            if max_open > 1 and (is_fut or not getattr(cfg, 'USE_RISK_BASED_SIZING', False)):
                slot_budget = (total_equity * avail_cap_pct) / max_open
                usdt_amount = min(bal * avail_cap_pct, slot_budget)
            else:
                usdt_amount = bal * avail_cap_pct
        else:
            usable_bal = bal * avail_cap_pct
            usdt_amount = min(usable_bal, max_usdt)
        setup_kind = str(getattr(res, 'candidate_type', 'scanner') or 'scanner')
        rk_kind = 'cta_trend' if setup_kind == 'cta_trend' else 'scanner'
        min_not_fn = getattr(self.exchange, 'get_min_notional', None) or getattr(self.exchange, '_get_min_notional', None)
        if is_fut:
            ex_min_not = 5.0
            if callable(min_not_fn):
                try:
                    ex_min_not = float(min_not_fn(symbol) or 5.0)
                except Exception:
                    ex_min_not = 5.0
            min_notional = max(5.25, ex_min_not * 1.05)
        else:
            # C-3(d): Spot has NO Futures reduceOnly NOTIONAL exemption — enforce dynamic post-SL safe floor
            # so a stopped-out loser (including OCO stop-limit offset + 1% cushion) NEVER drops below Binance NOTIONAL!
            cfg_min_not = float(getattr(cfg, 'MIN_NOTIONAL_USDT', 11.0) or 11.0)
            if callable(min_not_fn):
                try:
                    ex_min_not = float(min_not_fn(symbol) or 5.0)
                except Exception:
                    ex_min_not = 5.0
                max_sl_pct = (
                    float(getattr(cfg, 'CTA_MAX_STOP_LOSS_PCT', 12.0) or 12.0)
                    if rk_kind == 'cta_trend'
                    else float(getattr(cfg, 'SCANNER_MAX_STOP_LOSS_PCT', 4.8) or 4.8)
                )
                oco_offset_pct = float(getattr(cfg, 'OCO_STOP_LIMIT_OFFSET_PCT', 0.8) or 0.8)
                safe_denom = max(0.50, 1.0 - (max_sl_pct / 100.0) - (oco_offset_pct / 100.0) - 0.01)
                safe_min_notional = max(5.50, ex_min_not / safe_denom)
                min_notional = max(safe_min_notional, cfg_min_not if cfg_min_not > 11.0 else 0.0)
            else:
                min_notional = cfg_min_not
        min_margin = (min_notional / lev) if is_fut else min_notional

        max_tot_risk_pct = float(getattr(cfg, 'MAX_TOTAL_OPEN_RISK_PCT', 5.0) or 0.0)
        if getattr(cfg, 'USE_RISK_BASED_SIZING', False) and price > 0 and usdt_amount >= min_margin:
            from risk_manager import compute_stops
            sl_px, _, _, _ = compute_stops(cfg, rk_kind, price, float(getattr(res, 'atr', 0.0) or 0.0), side=side)
            cost_buf_pct = float(getattr(cfg, 'RISK_SIZING_COST_BUFFER_PCT', 0.40 if is_fut else 0.30) or 0.0)
            sl_dist_pct = (((abs(price - sl_px) / price) * 100.0) + cost_buf_pct) * lev if price > 0 else 0.0
            if rk_kind == 'cta_trend':
                if is_aplus:
                    risk_pct = float(getattr(cfg, 'CTA_APLUS_RISK_PCT', 3.5) or 3.5)
                else:
                    risk_pct = float(getattr(cfg, 'CTA_RISK_PER_TRADE_PCT', 2.5) or 2.5)
            else:
                if is_aplus:
                    risk_pct = float(getattr(cfg, 'SCANNER_APLUS_RISK_PCT', 2.5) or 2.5)
                else:
                    risk_pct = float(getattr(cfg, 'MAX_RISK_PER_TRADE_PCT', 2.0) or 2.0)
            if sl_dist_pct > 0 and risk_pct > 0:
                # C-6: Always size risk off total_equity; MAX_TRADE_USDT acts solely as an upper notional cap!
                equity_ref = total_equity
                risk_budget_usdt = equity_ref * (risk_pct / 100.0)
                open_risk_usdt = self._compute_open_stop_risk_usdt()
                active_slot_cnt = self.risk_mgr.open_count() + self._pending_buy_count()
                if max_tot_risk_pct > 0 and total_equity > 0:
                    max_tot_risk_usdt = total_equity * (max_tot_risk_pct / 100.0)
                    rem_risk_usdt = max_tot_risk_usdt - open_risk_usdt
                    if rem_risk_usdt <= 0.05:
                        log.info(
                            f"[RISK CAP] Skipping {symbol}: open stop-risk ${open_risk_usdt:.2f} "
                            f"already reached {max_tot_risk_pct:.1f}% portfolio cap (${max_tot_risk_usdt:.2f})"
                        )
                        return False
                    risk_budget_usdt = min(risk_budget_usdt, rem_risk_usdt)
                risk_sized_usdt = risk_budget_usdt / (sl_dist_pct / 100.0)
                if risk_sized_usdt < min_margin:
                    # Never silently inflate a high-minNotional pair (e.g. $100 BTCUSDT on $59 equity -> 17% risk!)
                    # Allow small minNotional rounding only when actual risk stays within 1.25x target & <= portfolio cap.
                    min_m_risk_usdt = min_margin * (sl_dist_pct / 100.0)
                    max_allowed_bump = risk_budget_usdt * 1.25
                    if max_tot_risk_pct > 0 and total_equity > 0:
                        rem_cap = max(0.0, (total_equity * (max_tot_risk_pct / 100.0)) - open_risk_usdt)
                        max_allowed_bump = min(max_allowed_bump, rem_cap)
                    if active_slot_cnt > 0 or min_m_risk_usdt > max_allowed_bump:
                        log.info(
                            f"[RISK CAP] Skipping {symbol}: min-notional margin ${min_margin:.2f} carries "
                            f"${min_m_risk_usdt:.2f} stop-risk (> budget ${risk_budget_usdt:.2f} / cap ${max_allowed_bump:.2f})"
                        )
                        return False
                usdt_amount = max(min_margin, min(usdt_amount, risk_sized_usdt))
        elif max_tot_risk_pct > 0 and price > 0 and total_equity > 0 and usdt_amount >= min_margin:
            # C-7: Enforce MAX_TOTAL_OPEN_RISK_PCT even when USE_RISK_BASED_SIZING=False!
            from risk_manager import compute_stops
            sl_px, _, _, _ = compute_stops(cfg, rk_kind, price, float(getattr(res, 'atr', 0.0) or 0.0), side=side)
            cost_buf_pct = float(getattr(cfg, 'RISK_SIZING_COST_BUFFER_PCT', 0.40 if is_fut else 0.30) or 0.0)
            sl_dist_pct = (((abs(price - sl_px) / price) * 100.0) + cost_buf_pct) * lev
            if sl_dist_pct > 0:
                open_risk_usdt = self._compute_open_stop_risk_usdt()
                max_tot_risk_usdt = total_equity * (max_tot_risk_pct / 100.0)
                rem_risk_usdt = max_tot_risk_usdt - open_risk_usdt
                if rem_risk_usdt <= 0.05:
                    log.info(
                        f"[RISK CAP] Skipping {symbol}: open stop-risk ${open_risk_usdt:.2f} "
                        f"already reached {max_tot_risk_pct:.1f}% portfolio cap (${max_tot_risk_usdt:.2f})"
                    )
                    return False
                proposed_risk_usdt = usdt_amount * (sl_dist_pct / 100.0)
                if proposed_risk_usdt > rem_risk_usdt:
                    capped_usdt = rem_risk_usdt / (sl_dist_pct / 100.0)
                    if capped_usdt < min_margin:
                        log.info(
                            f"[RISK CAP] Skipping {symbol}: fixed size ${usdt_amount:.2f} carries "
                            f"${proposed_risk_usdt:.2f} stop-risk and capped size ${capped_usdt:.2f} "
                            f"< min margin ${min_margin:.2f} (remaining risk cap ${rem_risk_usdt:.2f})"
                        )
                        return False
                    log.info(
                        f"[RISK CAP] Capping {symbol} size ${usdt_amount:.2f} -> ${capped_usdt:.2f} "
                        f"to stay within {max_tot_risk_pct:.1f}% total open risk cap (${rem_risk_usdt:.2f} remaining)"
                    )
                    usdt_amount = capped_usdt

        if hasattr(self.exchange, 'is_affordable_entry_notional'):
            if not self.exchange.is_affordable_entry_notional(symbol, usdt_amount * lev, ref_price=price):
                log.warning(
                    f"[ENTRY SKIPPED] {symbol}: notional ${usdt_amount * lev:.2f} below exchange minQty/minNotional at {price:.6g}"
                )
                return False

        if (usdt_amount * lev) < min_notional or usdt_amount < 1.0:
            log.warning(f"[ENTRY FAILED] Insufficient balance for {symbol}: ${usdt_amount:.2f} (notional ${usdt_amount * lev:.2f})")
            return False

        tf = getattr(res, 'timeframe', getattr(cfg, 'SCANNER_INTERVAL', '15m'))
        cand_type = str(getattr(res, 'candidate_type', 'standard') or 'standard')
        scan_details = {
            'raw_score': res.raw_score,
            'pump_penalty': res.pump_penalty,
            'ema_score': res.ema_score,
            'rsi_score': res.rsi_score,
            'vol_score': res.vol_score,
            'breakout_score': res.breakout_score,
            'ob_score': res.ob_score,
            'rsi': res.rsi,
            'volume_ratio': res.volume_ratio,
            'breakout_atr_ratio': res.breakout_atr_ratio,
            'bid_ask_ratio': res.bid_ask_ratio,
            'timeframe': tf,
            'side': side,
            'candidate_type': cand_type,
            'atr': res.atr,
            'is_aplus': is_aplus,
            'leverage': lev,
        }
        meta = {
            'symbol': symbol,
            'side': side,
            'candidate_type': cand_type,
            'price': price,
            'atr': res.atr,
            'score': res.score,
            'reason': res.reason,
            'timeframe': tf,
            'leverage': lev,
            'is_aplus': is_aplus,
            'notional_usdt': round(usdt_amount * lev, 4),
            'scan_details': scan_details,
            'created_at': time.time(),
        }

        buy_oid = None
        with self._order_reconcile_lock:
            with self._state_lock:
                if symbol in self._pending_buys or symbol in self._in_flight_buys:
                    log.warning(f"[ENTRY DEFERRED] Unresolved buy order already tracked for {symbol}")
                    return False
                if self.risk_mgr.has_position(symbol):
                    log.warning(f"[ENTRY DEFERRED] Position already tracked for {symbol}")
                    return False
                if hasattr(self.exchange, 'new_client_order_id'):
                    oid_side = 'SELL' if side == 'SHORT' else 'BUY'
                    buy_oid = self.exchange.new_client_order_id(symbol, oid_side)
                    meta['client_oid'] = buy_oid
                    meta['state'] = 'SUBMITTING'
                    self._pending_buys[symbol] = meta
                    self._in_flight_buys.add(symbol)
                    if not self._save_scanner_state():
                        self._pending_buys.pop(symbol, None)
                        self._in_flight_buys.discard(symbol)
                        log.error(
                            f"[ENTRY ABORTED] Failed to persist scanner state for {symbol}; "
                            f"refusing unrecorded market buy."
                        )
                        return False

        def _rotate_buy_oid(new_oid: str) -> bool:
            nonlocal buy_oid
            with self._state_lock:
                if symbol in self._pending_buys:
                    self._pending_buys[symbol]['client_oid'] = new_oid
                    self._pending_buys[symbol]['state'] = 'SUBMITTING'
            if self._save_scanner_state():
                buy_oid = new_oid
                meta['client_oid'] = new_oid
                return True
            return False

        try:
            try:
                order = self._call_entry_order(
                    symbol, side=side, usdt_amount=usdt_amount, client_oid=buy_oid,
                    on_oid_update=_rotate_buy_oid if buy_oid else None, leverage=lev,
                )
            except TypeError:
                try:
                    order = self._call_entry_order(
                        symbol, side=side, usdt_amount=usdt_amount, client_oid=buy_oid,
                        on_oid_update=_rotate_buy_oid if buy_oid else None,
                    )
                except TypeError:
                    order = self._call_entry_order(symbol, side=side, usdt_amount=usdt_amount, client_oid=buy_oid)

            with self._order_reconcile_lock:
                if not order:
                    if (
                        buy_oid
                        and not getattr(self.exchange, 'last_order_confirmed_unsent', False)
                        and hasattr(self.exchange, 'reconcile_client_order_strict')
                    ):
                        state, rec = self.exchange.reconcile_client_order_strict(symbol, buy_oid)
                        if state == 'NOT_FOUND':
                            self._clear_pending_buy(symbol)
                            log.error(f"[ENTRY FAILED] Market buy failed for {symbol}")
                            return False
                        if state == 'FOUND' and rec is not None:
                            order = rec
                        else:
                            with self._state_lock:
                                if symbol in self._pending_buys:
                                    self._pending_buys[symbol]['state'] = 'PENDING'
                                    self._save_scanner_state()
                            log.warning(
                                f"[ENTRY UNCERTAIN] Market buy {buy_oid} for {symbol} could not be confirmed; "
                                f"keeping persisted pending_buy for next reconciliation tick."
                            )
                            return True
                    else:
                        if buy_oid:
                            self._clear_pending_buy(symbol)
                        err_detail = getattr(self.exchange, 'last_entry_error', '') or ''
                        log.error(f"[ENTRY FAILED] Order failed for {symbol}" + (f" — {err_detail}" if err_detail else ""))
                        if err_detail:
                            self._alert_throttled(
                                f"entry_err:{symbol}",
                                f"🚨 Order rejected for {symbol}: {err_detail}",
                                min_interval=1800.0,
                            )
                        return False

                if not self._order_is_terminal(order):
                    if buy_oid:
                        with self._state_lock:
                            if symbol in self._pending_buys:
                                self._pending_buys[symbol]['state'] = 'PENDING'
                                self._save_scanner_state()
                        log.warning(
                            f"[ENTRY UNRESOLVED] Market buy {buy_oid} for {symbol} still non-terminal "
                            f"(status={order.get('status')}, executedQty={order.get('executedQty', 0)}); "
                            f"deferring position open until reconciled terminal."
                        )
                    else:
                        log.error(
                            f"[ENTRY ABORTED] Market buy for {symbol} returned non-terminal status="
                            f"{order.get('status', 'UNKNOWN')} without reconciliation support."
                        )
                    return True

                return self._finalize_buy_order(symbol, order, meta, clear_pending=bool(buy_oid))
        finally:
            if buy_oid:
                with self._order_reconcile_lock:
                    with self._state_lock:
                        self._in_flight_buys.discard(symbol)
                        if symbol in self._pending_buys and self._pending_buys[symbol].get('state') == 'SUBMITTING':
                            self._pending_buys[symbol]['state'] = 'PENDING'
                            self._save_scanner_state()

    def _rotate_scores(self):
        now = time.time()
        max_keep_sec = 7200.0
        merged = {
            sym: info for sym, info in self._prev_high_scores.items()
            if isinstance(info, dict) and (now - float(info.get('recorded_at', now) or now)) <= max_keep_sec
        }
        merged.update(self._curr_high_scores)
        self._prev_high_scores = merged
        self._curr_high_scores.clear()
        self._save_scanner_state()

    def _monitor_loop(self):
        poll_sec = getattr(cfg, 'POLL_INTERVAL', 30)
        while self._running:
            try:
                self._monitor_tick()
            except Exception as e:
                log.error(f"[SCANNER MONITOR ERROR] {e}", exc_info=True)

            for _ in range(poll_sec):
                if not self._running:
                    break
                time.sleep(1)

    def _process_oco_fill(self, symbol: str, pos, oco_id, fill: dict, release_exit_lock: bool = True) -> str:
        """Finalize a full or partial OCO fill dict detected from Binance.

        Returns one of: 'FULL_CLOSED', 'FULL_DEFERRED', 'PARTIAL_CLOSED', 'PARTIAL_DEFERRED', 'NO_FILL'.
        """
        if not fill:
            return 'NO_FILL'
        if 'qty' in fill:
            if fill['qty'] is None:
                return 'NO_FILL'
            fill_qty = float(fill['qty'] or 0.0)
        else:
            fill_qty = pos.quantity
        if fill_qty <= 0:
            return 'NO_FILL'

        exit_px = float(fill['price'])
        fill_ts = fill.get('time') or time.time()
        f_type = str(fill.get('type') or '').upper()
        reason = "TAKE_PROFIT" if ('TAKE_PROFIT' in f_type or f_type in ('LIMIT_MAKER', 'LIMIT')) else "STOP_LOSS"
        oco_fill_id = f"OCO:{oco_id}:{fill.get('order_id') or fill.get('time') or ''}"
        remaining = pos.quantity - fill_qty
        is_short_pos = bool(getattr(pos, 'is_short', False))
        if fill_qty < pos.quantity * 0.99 and remaining > 1e-8:
            if is_short_pos:
                ref_px = max(exit_px, pos.stop_loss) if pos.stop_loss > 0 else exit_px
            else:
                ref_px = min(exit_px, pos.stop_loss) if pos.stop_loss > 0 else exit_px
            eff_remaining = remaining
            if hasattr(self.exchange, 'get_asset_total'):
                try:
                    actual_rem = self._get_position_total_balance(symbol, side=getattr(pos, 'side', 'LONG'))
                    if actual_rem is not None and actual_rem >= 0.0:
                        eff_remaining = min(remaining, float(actual_rem))
                except Exception as exc:
                    log.debug(f"[OCO FILL] Could not query actual remaining balance for {symbol}: {exc}")
            sellable_rem = (
                False if eff_remaining <= 1e-8
                else self._is_qty_sellable(symbol, eff_remaining, ref_px)
            )
            if sellable_rem:
                log.info(
                    f"[EXCHANGE PARTIAL FILL] {symbol} OCO leg partially filled "
                    f"{fill_qty} / {pos.quantity} ({reason}) at {exit_px:.6f}; "
                    f"retaining remaining {remaining:.8f}"
                )
                try:
                    p_ok = self.risk_mgr.partial_close_position(
                        symbol, fill_qty, exit_px, f"OCO_{reason}",
                        clear_oco=True, fill_id=oco_fill_id, release_exit_lock=release_exit_lock,
                    )
                except TypeError:
                    p_ok = self.risk_mgr.partial_close_position(
                        symbol, fill_qty, exit_px, f"OCO_{reason}",
                        clear_oco=True, fill_id=oco_fill_id,
                    )
                if not p_ok:
                    self._alert_throttled(
                        f"oco_partial_fail:{symbol}",
                        f"⚠️ Failed persisting OCO partial fill for {symbol}; retaining state for retry.",
                    )
                    return 'PARTIAL_DEFERRED'
                return 'PARTIAL_CLOSED'
            log.info(
                f"[DUST REMAINDER] {symbol} OCO filled {fill_qty} / {pos.quantity}; "
                f"effective remainder {eff_remaining:.8f} below exchange minQty/minNotional — finalizing close."
            )

        log.info(f"[EXCHANGE FILL] {symbol} OCO leg filled ({reason}) qty={fill_qty} at {exit_px:.6f}")
        if hasattr(self.exchange, 'invalidate_balance_cache'):
            self.exchange.invalidate_balance_cache()
        dt_prev_oco = pos.details or {}
        prev_part_net_oco = dt_prev_oco.get('partial_realized_net_pnl_usdt')
        prev_part_pnl_oco = float(
            prev_part_net_oco if prev_part_net_oco is not None
            else (dt_prev_oco.get('partial_realized_pnl_usdt', 0.0) or 0.0)
        )
        prev_part_qty_oco = float(dt_prev_oco.get('partial_sold_qty', 0.0) or 0.0)
        funding_usdt = 0.0
        if self._is_futures() and hasattr(self.exchange, 'get_funding_fee_since'):
            funding_usdt = float(self.exchange.get_funding_fee_since(symbol, int(pos.open_time * 1000)) or 0.0)
            self._update_pos_details(symbol, pos, updates={'funding_usdt': funding_usdt})
        fees_pct = float(getattr(cfg, 'ROUND_TRIP_FEE_PCT', 0.2) or 0.0)
        if prev_part_net_oco is None and prev_part_qty_oco > 0:
            prev_part_pnl_oco -= (2.0 * pos.entry_price * prev_part_qty_oco) * (fees_pct / 200.0)
        gross_pnl_usdt = ((pos.entry_price - exit_px) if is_short_pos else (exit_px - pos.entry_price)) * fill_qty
        est_fee_usdt = (pos.entry_price * fill_qty + exit_px * fill_qty) * (fees_pct / 200.0)
        slice_net_usdt = gross_pnl_usdt - est_fee_usdt
        pnl_usdt = prev_part_pnl_oco + slice_net_usdt + funding_usdt
        tot_qty_oco = prev_part_qty_oco + fill_qty
        if pos.entry_price > 0 and tot_qty_oco > 0:
            pnl_pct = (pnl_usdt / (pos.entry_price * tot_qty_oco)) * 100.0
        else:
            pnl_pct = pos.pnl_pct(exit_px) - fees_pct
        dur_sec = max(0.0, fill_ts - pos.open_time)
        if not self.risk_mgr.close_position(
            symbol, exit_px, f"OCO_{reason}",
            fill_id=oco_fill_id, executed_qty=fill_qty,
        ):
            log.error(
                f"[CLOSE DEFERRED] Failed persisting OCO fill close for {symbol}; "
                f"retaining position and OCO id for retry."
            )
            self._alert_throttled(
                f"close_defer_oco:{symbol}",
                f"⚠️ Failed persisting OCO close for {symbol}; will retry on next monitor tick.",
            )
            return 'FULL_DEFERRED'

        with self._state_lock:
            self._active_symbols.discard(symbol)
        self._record_cooldown(symbol, reason, net_pnl_pct=pnl_pct)
        self.notifier.trade_closed(
            symbol, f"OCO_{reason}", pos.entry_price, exit_px, pnl_pct,
            duration_sec=dur_sec, pnl_usdt=pnl_usdt, open_time=pos.open_time, close_time=fill_ts
        )
        try:
            tf = (pos.details or {}).get('timeframe', getattr(cfg, 'SCANNER_INTERVAL', '15m'))
            df = self.exchange.get_candles(symbol, interval=tf, limit=100)
            chart_path = save_trade_chart(
                symbol, df, pos.entry_price, exit_px, pnl_pct, pnl_usdt,
                f"OCO_{reason}", pos.stop_loss, pos.take_profit
            )
            if chart_path and hasattr(self.notifier, 'send_photo'):
                self.notifier.send_photo(
                    chart_path,
                    caption=f"📊 {symbol} — OCO_{reason} ({pnl_pct:+.2f}% | {pnl_usdt:+.2f} USDT)"
                )
        except Exception as e:
            log.warning(f"[CHART LOGGER] Exit chart failed: {e}")
        return 'FULL_CLOSED'

    def _check_position_oco_status(self, symbol: str, pos) -> bool:
        """Inspect active exchange OCO for `pos` and handle fills/vanished OCOs.

        Returns True if the caller should stop processing further exit/sync actions for `pos`
        this tick (e.g. closed, partially closed, or persistence deferred).
        """
        oco_id = (pos.details or {}).get('oco_order_list_id')
        if oco_id is None:
            return False

        try:
            fill = None
            oco_gone = False
            if hasattr(self.exchange, 'get_oco_fill'):
                oco_res = self.exchange.get_oco_fill(
                    symbol, oco_id, since_ms=int(pos.open_time * 1000) - 60_000
                )
                oco_status = (oco_res or {}).get('status', 'UNKNOWN')
                if oco_status == 'FILLED':
                    fill = oco_res
                    oco_gone = True
                elif oco_status in ('CANCELED', 'NOT_FOUND'):
                    oco_gone = True
                elif oco_status == 'OPEN' and (oco_res or {}).get('sl_missing') and getattr(cfg, 'USE_EXCHANGE_OCO', True):
                    log.warning(
                        f"[OCO SL MISSING] {symbol}: STOP_MARKET leg in {oco_id} is no longer active; "
                        f"marking oco_needs_sync to restore stop protection immediately!"
                    )
                    self._update_pos_details(symbol, pos, updates={'oco_needs_sync': True}, persist=True)
            else:
                open_orders = self.exchange.get_open_orders_strict(symbol)
                if open_orders is not None and len(open_orders) == 0:
                    oco_gone = True
                    try:
                        fill = self.exchange.get_last_sell_fill(
                            symbol, int(pos.open_time * 1000) - 60_000, side=getattr(pos, 'side', 'LONG')
                        )
                    except TypeError:
                        fill = self.exchange.get_last_sell_fill(symbol, int(pos.open_time * 1000) - 60_000)

            if oco_gone:
                has_valid_fill = bool(
                    fill and (fill['qty'] is not None and float(fill['qty'] or 0.0) > 0 if 'qty' in fill else pos.quantity > 0)
                )
                if has_valid_fill:
                    outcome = self._process_oco_fill(symbol, pos, oco_id, fill)
                    if outcome != 'NO_FILL':
                        return True
                log.warning(
                    f"[OCO] {symbol}: OCO is no longer open but no filled SELL was found - "
                    f"clearing stale OCO link and marking oco_needs_sync; client-side exits stay active"
                )
                upd = {'oco_needs_sync': True} if getattr(cfg, 'USE_EXCHANGE_OCO', True) else None
                self._update_pos_details(
                    symbol, pos, updates=upd, pops=['oco_order_list_id', 'oco_stop_loss'], persist=True
                )
        except Exception as e:
            log.warning(f"[MONITOR OCO CHECK] {symbol}: {e}")
        return False

    def _check_oco_before_replacing_or_selling(
        self, symbol: str, pos, oco_id, tag: str, release_exit_lock: bool = True
    ) -> str:
        """Right after cancelling an OCO (which treats -2011 as True), check
        whether the OCO actually executed just before cancellation.

        Returns one of: 'CLEAR', 'DEFER', 'FULL_CLOSED', 'FULL_DEFERRED', 'PARTIAL_CLOSED', 'PARTIAL_DEFERRED'.
        """
        since_ms = int(pos.open_time * 1000) - 60_000
        if hasattr(self.exchange, 'get_oco_fill'):
            oco_res = self.exchange.get_oco_fill(symbol, oco_id, since_ms=since_ms)
            st = (oco_res or {}).get('status', 'UNKNOWN')
            if st == 'OPEN' and str(oco_id or '').startswith('ALGO:') and hasattr(self.exchange, '_cancel_single_algo_order'):
                # Binance bulk algoOpenOrders cancel is asynchronous (~200-400ms); cancel explicit leg IDs and re-verify once
                for tok in str(oco_id)[5:].split(':'):
                    tok = tok.strip()
                    if tok and tok.upper() != 'NONE' and tok.isdigit():
                        self.exchange._cancel_single_algo_order(symbol, int(tok))
                time.sleep(0.35)
                oco_res = self.exchange.get_oco_fill(symbol, oco_id, since_ms=since_ms)
                st = (oco_res or {}).get('status', 'UNKNOWN')
            if st in ('OPEN', 'UNKNOWN'):
                self.risk_mgr.persist_positions()
                log.warning(
                    f"[{tag}] {symbol} OCO {oco_id} status={st} after cancel; "
                    f"preserving oco_order_list_id and deferring action."
                )
                self._alert_throttled(
                    f"oco_post_cancel:{tag}:{symbol}",
                    f"⚠️ {symbol} OCO {oco_id} status={st} after cancel; preserving OCO and deferring.",
                )
                return 'DEFER'
            if st == 'FILLED' and oco_res and float(oco_res.get('qty') or 0) > 0:
                return self._process_oco_fill(symbol, pos, oco_id, oco_res, release_exit_lock=release_exit_lock)
            return 'CLEAR'

        try:
            fill = self.exchange.get_last_sell_fill(symbol, since_ms, side=getattr(pos, 'side', 'LONG'))
        except TypeError:
            fill = self.exchange.get_last_sell_fill(symbol, since_ms)
        if fill and float(fill.get('qty', pos.quantity) if fill.get('qty') is not None else pos.quantity) > 0:
            return self._process_oco_fill(symbol, pos, oco_id, fill, release_exit_lock=release_exit_lock)
        return 'CLEAR'

    def _reconcile_startup_exits(self):
        """Reconcile any pending sells or exchange OCO fills before startup stale-position cleanup."""
        for symbol in self.risk_mgr.all_position_symbols():
            pos = self.risk_mgr.get_position(symbol)
            if not pos:
                continue
            if (pos.details or {}).get('pending_sell_client_oid'):
                try:
                    fallback_px = self.exchange.get_price(symbol)
                except Exception:
                    fallback_px = pos.entry_price
                self._reconcile_pending_sell(symbol, pos, fallback_px)
            pos = self.risk_mgr.get_position(symbol)
            if pos and (pos.details or {}).get('oco_order_list_id') is not None:
                self._check_position_oco_status(symbol, pos)

    def _compute_open_stop_risk_usdt(self) -> float:
        """Sum active stop-loss dollar risk (+ fee/slippage cushion) across open positions & pending buys."""
        tot_risk = 0.0
        cost_buf_dec = float(getattr(cfg, 'RISK_SIZING_COST_BUFFER_PCT', 0.40 if self._is_futures() else 0.30) or 0.0) / 100.0
        for s in self.risk_mgr.all_position_symbols():
            p = self.risk_mgr.get_position(s)
            if not p or p.entry_price <= 0 or p.quantity <= 0:
                continue
            if getattr(p, 'is_short', False):
                if p.stop_loss <= p.entry_price:
                    continue
                tot_risk += (p.stop_loss - p.entry_price) * p.quantity + (p.entry_price * p.quantity * cost_buf_dec)
            else:
                if p.stop_loss >= p.entry_price:
                    continue
                tot_risk += (p.entry_price - p.stop_loss) * p.quantity + (p.entry_price * p.quantity * cost_buf_dec)
        # Also include conservative stop-risk estimate for any unresolved in-flight pending buys
        with self._state_lock:
            pending_items = list(self._pending_buys.items())
        for sym_p, meta_p in pending_items:
            if self.risk_mgr.has_position(sym_p) or not isinstance(meta_p, dict):
                continue
            p_not = float(meta_p.get('notional_usdt', 0.0) or 0.0)
            p_px = float(meta_p.get('price', 0.0) or 0.0)
            if p_not > 0 and p_px > 0:
                from risk_manager import compute_stops
                rk_k = 'cta_trend' if str(meta_p.get('candidate_type') or '') == 'cta_trend' else 'scanner'
                p_side = str(meta_p.get('side') or 'LONG').upper()
                p_sl, _, _, _ = compute_stops(cfg, rk_k, p_px, float(meta_p.get('atr', 0.0) or 0.0), side=p_side)
                tot_risk += p_not * ((abs(p_px - p_sl) / p_px) + cost_buf_dec)
        return max(0.0, tot_risk)

    def _should_defer_exit_to_active_oco(self, symbol: str, pos, curr_price: float, action: str, prev_sl: float) -> bool:
        """Return True on the FIRST monitor tick when `action` is an SL/TP hit already covered by
        a synced active exchange OCO within its execution band, avoiding cancel/market-sell races
        mid-trigger. If price breaches past the OCO stopLimitPrice floor (or if the OCO still has
        not filled on the next monitor tick), returns False so the client-side market sell executes."""
        if not getattr(cfg, 'USE_EXCHANGE_OCO', True):
            return False
        if pos.details is None:
            pos.details = {}
        details = pos.details
        oco_id = details.get('oco_order_list_id')
        if oco_id is None or details.get('oco_needs_sync'):
            return False
        if action == "TAKE_PROFIT" and str(oco_id).upper().endswith(':NONE'):
            return False

        is_short_pos = bool(getattr(pos, 'is_short', False))
        oco_sl = float(details.get('oco_stop_loss', 0.0) or 0.0)
        stop_moved = (pos.stop_loss < prev_sl) if is_short_pos else (pos.stop_loss > prev_sl)
        if stop_moved or (oco_sl > 0 and abs(pos.stop_loss - oco_sl) > 1e-9):
            return False
        if action == "STOP_LOSS" and oco_sl <= 0 and float(getattr(pos, 'min_be_price', 0.0) or 0.0) > 0:
            return False

        offset_pct = float(getattr(cfg, 'OCO_STOP_LIMIT_OFFSET_PCT', 0.8) or 0.8)
        in_band = False
        if is_short_pos:
            if action == "STOP_LOSS":
                sl_ceil = pos.stop_loss * (1.0 + offset_pct / 100.0)
                if curr_price <= sl_ceil:
                    in_band = True
            elif action == "TAKE_PROFIT" and pos.take_profit > 0 and curr_price <= pos.take_profit:
                tp_floor = pos.take_profit * (1.0 - offset_pct / 100.0)
                if curr_price >= tp_floor:
                    in_band = True
        else:
            if action == "STOP_LOSS":
                sl_floor = pos.stop_loss * (1.0 - offset_pct / 100.0)
                if curr_price >= sl_floor:
                    in_band = True
            elif action == "TAKE_PROFIT" and pos.take_profit > 0 and curr_price >= pos.take_profit:
                tp_ceil = pos.take_profit * (1.0 + offset_pct / 100.0)
                if curr_price <= tp_ceil:
                    in_band = True

        if not in_band:
            self._update_pos_details(symbol, pos, pops=['oco_band_defer_action'])
            return False

        # Defer at most once per consecutive band entry so a stuck/untriggered OCO never stalls exit
        if details.get('oco_band_defer_action') == action:
            self._update_pos_details(symbol, pos, pops=['oco_band_defer_action'])
            log.warning(
                f"[MONITOR OCO FALLBACK] {symbol} OCO {oco_id} still open on second tick at {action} "
                f"({curr_price:.6f}); proceeding with client-side close"
            )
            return False

        self._update_pos_details(symbol, pos, updates={'oco_band_defer_action': action})
        log.info(
            f"[MONITOR OCO ACTIVE] {symbol} price {curr_price:.6f} within active OCO {oco_id} "
            f"{action} band; deferring 1 tick to let exchange OCO fill"
        )
        return True

    def _monitor_tick(self):
        self._reconcile_pending_buys()

        symbols = self.risk_mgr.all_position_symbols()
        for symbol in symbols:
            try:
                pos = self.risk_mgr.get_position(symbol)
                if not pos or pos.kind not in ("scanner", "cta_trend"):
                    continue

                if pos.details.get('pending_sell_client_oid'):
                    try:
                        fallback_px = self.exchange.get_price(symbol)
                    except Exception:
                        fallback_px = pos.entry_price
                    rec_state = self._reconcile_pending_sell(symbol, pos, fallback_px)
                    if rec_state in ('FINALIZED', 'BLOCKED'):
                        continue

                try:
                    if self._is_futures() and hasattr(self.exchange, 'get_mark_price'):
                        curr_price = self.exchange.get_mark_price(symbol)
                    else:
                        curr_price = self.exchange.get_price(symbol)
                except Exception as e:
                    # F-27: Log warning and skip — hold timeout is based on open_time,
                    # not consecutive poll failures, so brief outages are safe.
                    log.warning(f"[MONITOR] Failed to get price for {symbol}: {e}")
                    continue

                # Did the exchange-side OCO already close or partially fill this position?
                if self._check_position_oco_status(symbol, pos):
                    continue

                prev_sl = pos.stop_loss
                action = self.risk_mgr.evaluate(pos, curr_price)
                if action != "HOLD":
                    if self._should_defer_exit_to_active_oco(symbol, pos, curr_price, action, prev_sl):
                        continue
                    log.info(f"[MONITOR EXIT TRIGGERED] {symbol} -> {action} at {curr_price:.6f}")
                    self._close_position(symbol, pos, curr_price, action)
                else:
                    if pos.details:
                        self._update_pos_details(symbol, pos, pops=['oco_band_defer_action'])
                    if getattr(cfg, 'USE_EXCHANGE_OCO', True):
                        oco_id = pos.details.get('oco_order_list_id')
                        oco_sl = float(pos.details.get('oco_stop_loss', 0.0) or 0.0)
                        is_short_pos = bool(getattr(pos, 'is_short', False))
                        stop_moved = (pos.stop_loss < prev_sl) if is_short_pos else (pos.stop_loss > prev_sl)
                        stop_changed = stop_moved or (
                            oco_id is not None and oco_sl > 0 and abs(pos.stop_loss - oco_sl) > 1e-9
                        )
                        if (
                            (stop_changed and (oco_id is not None or pos.details.get('oco_needs_sync')))
                            or (stop_moved and pos.details.get('oco_filter_blocked_qty'))
                        ):
                            self._update_pos_details(symbol, pos, updates={'oco_needs_sync': True})
                        if pos.details.get('oco_needs_sync'):
                            self._sync_oco_stop(symbol, pos, curr_price)
            except Exception as e:
                log.error(f"[MONITOR SYMBOL ERROR] {symbol}: {e}", exc_info=True)

        if (not self._is_futures()) and self.dyn3t is not None:
            try:
                self.dyn3t.monitor_tick()
            except Exception as e:
                log.error(f"[DYN3T MONITOR ERROR] {e}", exc_info=True)

    def _record_or_rollback_oco(self, symbol: str, pos, oco, stop_loss_px: float, tag: str = "OCO") -> bool:
        """Persist a newly created OCO orderListId; if persistence fails, cancel the exchange OCO
        so an untracked protective order is never left silently orphaned."""
        lid = oco.get('orderListId') if oco else None
        if lid is None:
            self._update_pos_details(
                symbol, pos,
                updates={'oco_needs_sync': True},
                pops=['oco_order_list_id', 'oco_stop_loss'],
                persist=True,
            )
            return False

        if self._update_pos_details(
            symbol, pos,
            updates={'oco_order_list_id': lid, 'oco_stop_loss': stop_loss_px, 'oco_needs_sync': False},
            pops=['oco_filter_blocked_qty'],
            persist=True,
        ):
            return True

        log.error(
            f"[{tag} PERSIST ERROR] Failed saving OCO orderListId={lid} for {symbol}; "
            f"cancelling exchange OCO to avoid untracked protective order."
        )
        try:
            cancelled = self._cancel_tracked_oco(symbol, lid)
        except Exception as exc:
            log.warning(f"[{tag} ROLLBACK CANCEL ERROR] {symbol}: {exc}")
            cancelled = False

        if cancelled is not False:
            self._update_pos_details(
                symbol, pos,
                updates={'oco_needs_sync': True},
                pops=['oco_order_list_id', 'oco_stop_loss'],
                persist=True,
            )
            log.warning(f"[{tag} ROLLBACK] Cancelled unpersisted OCO {lid} for {symbol}; will re-sync on next tick.")
        else:
            self._update_pos_details(
                symbol, pos,
                updates={'oco_order_list_id': lid, 'oco_stop_loss': stop_loss_px, 'oco_needs_sync': True},
                persist=False,
            )
            log.error(
                f"[{tag} ROLLBACK FAILED] Could not cancel unpersisted OCO {lid} for {symbol}; "
                f"retaining in-memory oco_order_list_id and oco_needs_sync."
            )
            self._alert_throttled(
                f"oco_rollback_fail:{symbol}",
                f"🚨 Critical: {symbol} failed both persisting OCO {lid} and cancelling it; manual verification advised.",
            )
        return False

    def _sync_oco_stop(self, symbol, pos, curr_price):
        """Re-submit exchange-side OCO / Futures bracket when local stop_loss moves (e.g. Break-Even), retrying across ticks until confirmed."""
        is_short_pos = bool(getattr(pos, 'is_short', False))
        too_close = (
            (curr_price >= pos.stop_loss * 0.998 or curr_price <= pos.take_profit * 1.002)
            if is_short_pos
            else (curr_price <= pos.stop_loss * 1.002 or curr_price >= pos.take_profit * 0.998)
        )
        if too_close:
            self._update_pos_details(symbol, pos, updates={'oco_needs_sync': True}, persist=True)
            log.info(f"[OCO SYNC DEFERRED] {symbol} price {curr_price:.6f} too close to SL/TP; will retry on next monitor tick")
            return
        try:
            old_oco_id = pos.details.get('oco_order_list_id')
            if old_oco_id is not None:
                cancelled = self._cancel_tracked_oco(symbol, old_oco_id)
                if cancelled is False:
                    self._update_pos_details(symbol, pos, updates={'oco_needs_sync': True}, persist=True)
                    log.warning(f"[OCO SYNC] {symbol} cancellation failed; keeping existing OCO id and retrying next tick")
                    return
                oco_check = self._check_oco_before_replacing_or_selling(symbol, pos, old_oco_id, tag="OCO SYNC")
                if oco_check in ('DEFER', 'FULL_CLOSED', 'FULL_DEFERRED', 'PARTIAL_DEFERRED'):
                    return
                if oco_check == 'CLEAR':
                    if not self._update_pos_details(
                        symbol, pos,
                        updates={'oco_needs_sync': True},
                        pops=['oco_order_list_id', 'oco_stop_loss'],
                        persist=True,
                    ):
                        log.warning(f"[OCO SYNC] {symbol} failed persisting cleared OCO state after cancel; deferring replacement")
                        return
            elif hasattr(self.exchange, 'get_open_orders_strict'):
                existing_open = self.exchange.get_open_orders_strict(symbol)
                if existing_open is None:
                    self._update_pos_details(symbol, pos, updates={'oco_needs_sync': True}, persist=True)
                    log.warning(f"[OCO SYNC DEFERRED] Could not verify open orders for {symbol}; deferring OCO placement")
                    return
                if existing_open:
                    cancelled = self.exchange.cancel_open_orders(symbol)
                    if cancelled is False:
                        upd = {'oco_needs_sync': True}
                        for ord_obj in existing_open:
                            ol_id = (ord_obj or {}).get('orderListId')
                            if ol_id not in (None, -1):
                                upd['oco_order_list_id'] = ol_id
                                break
                        self._update_pos_details(symbol, pos, updates=upd, persist=True)
                        log.warning(f"[OCO SYNC] Untracked open orders exist for {symbol} and cancel failed; avoiding duplicate OCO")
                        return

            pos_side = getattr(pos, 'side', 'LONG')
            actual_qty = self._get_position_free_balance(symbol, side=pos_side)
            if not self._is_qty_sellable(symbol, actual_qty, curr_price):
                self._handle_unsellable_or_flat_balance(
                    symbol, pos, actual_qty, curr_price, context="OCO SYNC", had_oco=(old_oco_id is not None)
                )
                return
            self._update_pos_details(symbol, pos, pops=['_zero_bal_checks'])
            oco_qty = min(actual_qty, pos.quantity)
            oco = self._create_protective_order(symbol, oco_qty, pos.take_profit, pos.stop_loss, side=pos_side)
            if oco is None and getattr(self.exchange, 'last_oco_immediate_trigger', False):
                # -2021 (Futures) / -2010 (Spot): price crossed SL or TP right after cancelling the old bracket!
                try:
                    fresh_px = (
                        self.exchange.get_mark_price(symbol)
                        if (self._is_futures() and hasattr(self.exchange, 'get_mark_price'))
                        else self.exchange.get_price(symbol)
                    )
                except Exception:
                    fresh_px = curr_price
                breached_sl = (
                    (fresh_px >= pos.stop_loss) if is_short_pos else (fresh_px <= pos.stop_loss)
                ) if fresh_px > 0 else False
                breached_tp = (
                    (pos.take_profit > 0 and fresh_px <= pos.take_profit)
                    if is_short_pos
                    else (pos.take_profit > 0 and fresh_px >= pos.take_profit)
                ) if fresh_px > 0 else False
                if breached_sl:
                    log.warning(
                        f"[OCO SYNC TRIGGER EXIT] {symbol} ({pos_side}) price {fresh_px:.6f} already breached "
                        f"SL {pos.stop_loss:.6f} after cancel -> closing immediately to avoid unprotected position!"
                    )
                    self._close_position(symbol, pos, fresh_px, "STOP_LOSS")
                    return
                if breached_tp:
                    log.info(
                        f"[OCO SYNC TRIGGER TP] {symbol} ({pos_side}) price {fresh_px:.6f} already reached "
                        f"TP {pos.take_profit:.6f} after cancel -> closing TAKE_PROFIT immediately!"
                    )
                    self._close_position(symbol, pos, fresh_px, "TAKE_PROFIT")
                    return
                # Brief wick flickered back inside: nudge stop 0.25% outside price ONLY if it does NOT widen SL past
                # the existing stop / locked Break-Even floor; otherwise close immediately to preserve profit/risk limit!
                if fresh_px > 0:
                    nudged_sl = (fresh_px * 1.0025) if is_short_pos else (fresh_px * 0.9975)
                    would_widen = (nudged_sl > pos.stop_loss) if is_short_pos else (nudged_sl < pos.stop_loss)
                    if would_widen:
                        log.warning(
                            f"[OCO SYNC TRIGGER GUARD] {symbol} ({pos_side}) nudged SL {nudged_sl:.6f} would widen "
                            f"past protected SL {pos.stop_loss:.6f} (price={fresh_px:.6f}) -> closing to protect stop floor!"
                        )
                        self._close_position(symbol, pos, fresh_px, "STOP_LOSS")
                        return
                    oco = self._create_protective_order(symbol, oco_qty, pos.take_profit, nudged_sl, side=pos_side)
                    if oco and oco.get('orderListId') is not None:
                        pos.stop_loss = nudged_sl
                        self._record_or_rollback_oco(symbol, pos, oco, nudged_sl, tag="OCO SYNC TRIGGER NUDGE")
                        log.info(f"[OCO SYNC] {symbol} recovered immediate-trigger reject with tighter exchange SL {nudged_sl:.6f}")
                        return
            if oco is None and getattr(self.exchange, 'last_oco_filter_rejected', False):
                self._update_pos_details(
                    symbol, pos,
                    updates={'oco_needs_sync': False, 'oco_filter_blocked_qty': round(oco_qty, 8)},
                    pops=['oco_order_list_id', 'oco_stop_loss'],
                    persist=True,
                )
                log.warning(
                    f"[OCO SYNC SKIPPED] {symbol} qty={oco_qty} rejected by exchange filters (-1013/minQty); "
                    f"disabling OCO re-sync loop and relying on client-side monitor."
                )
            elif self._record_or_rollback_oco(symbol, pos, oco, pos.stop_loss, tag="OCO SYNC"):
                log.info(f"[OCO SYNC] {symbol} exchange OCO stop updated to {pos.stop_loss:.6f}")
            elif not oco or oco.get('orderListId') is None:
                log.warning(f"[OCO SYNC] {symbol} OCO replacement returned None; will retry on next monitor tick")
                stop_lbl = "STOP_MARKET" if self._is_futures() else "OCO stop-loss"
                self._alert_throttled(
                    f"sync_no_stop:{symbol}",
                    f"🚨 CRITICAL: {symbol} replacement {stop_lbl} failed during OCO sync! "
                    f"Client-side 30s monitor active & retrying every tick.",
                )
        except Exception as e:
            self._update_pos_details(symbol, pos, updates={'oco_needs_sync': True}, persist=True)
            log.warning(f"[OCO SYNC ERROR] {symbol}: {e}")

    def _reconcile_pending_sell(self, symbol: str, pos, curr_price: float, default_reason: str = "PENDING_SELL") -> str:
        """Reconcile a persisted unresolved sell clientOrderId before ever placing a second market_sell.

        Returns:
          - 'FINALIZED': filled (partially or fully) and accounted for; caller must stop processing this exit
          - 'BLOCKED': still non-terminal or unverified on Binance; caller must NOT place another sell
          - 'CLEARED': confirmed dead (0 fill terminal or -2013 NOT_FOUND); safe to submit a fresh exit
        """
        oid = pos.details.get('pending_sell_client_oid')
        if not oid:
            return 'CLEARED'
        if not hasattr(self.exchange, 'reconcile_client_order_strict'):
            return 'CLEARED'

        sell_reason = pos.details.get('pending_sell_reason') or default_reason
        state, order = self.exchange.reconcile_client_order_strict(symbol, oid)

        if state == 'NOT_FOUND':
            self._update_pos_details(
                symbol, pos,
                pops=['pending_sell_client_oid', 'pending_sell_reason', 'pending_sell_qty'],
                persist=True,
            )
            return 'CLEARED'

        if state != 'FOUND' or not order:
            log.warning(
                f"[PENDING SELL UNVERIFIED] {symbol} {oid} could not be confirmed ({state}); "
                f"retaining pending lock and refusing duplicate sell."
            )
            return 'BLOCKED'

        if not self._order_is_terminal(order):
            log.warning(
                f"[PENDING SELL OPEN] {symbol} {oid} still non-terminal "
                f"(status={order.get('status')}, executedQty={order.get('executedQty', 0)}); "
                f"refusing duplicate sell."
            )
            return 'BLOCKED'

        exec_qty = self._extract_order_exec_qty(order)
        if exec_qty <= 0:
            upd = (
                {'oco_needs_sync': True}
                if (pos.details.get('oco_order_list_id') is None and getattr(cfg, 'USE_EXCHANGE_OCO', True))
                else None
            )
            self._update_pos_details(
                symbol, pos,
                updates=upd,
                pops=['pending_sell_client_oid', 'pending_sell_reason', 'pending_sell_qty'],
                persist=True,
            )
            log.info(f"[PENDING SELL] {symbol} {oid} terminated with 0 executed qty; cleared lock")
            return 'CLEARED'

        had_oco_cleared = pos.details.get('oco_order_list_id') is None
        self._finalize_sell_order(symbol, pos, order, exec_qty, curr_price, sell_reason, had_oco=had_oco_cleared)
        return 'FINALIZED'

    def _finalize_sell_order(self, symbol: str, pos, order: dict, exec_qty: float, curr_price: float, reason: str, had_oco: bool = False):
        exit_price = self.exchange.avg_fill_price(order) or curr_price
        sell_oid = order.get('clientOrderId') or pos.details.get('pending_sell_client_oid')
        order_id = order.get('orderId')
        fill_id = str(sell_oid or (f"ORD:{order_id}" if order_id is not None else "")) or None

        # C-3(c): Reconcile partial fills against ACTUAL remaining exchange balance to avoid phantom partial deadlocks
        remaining = pos.quantity - exec_qty
        is_short_pos = bool(getattr(pos, 'is_short', False))
        if exec_qty < pos.quantity * 0.99 and remaining > 1e-8:
            if is_short_pos:
                ref_px = max(exit_price, pos.stop_loss) if pos.stop_loss > 0 else exit_price
            else:
                ref_px = min(exit_price, pos.stop_loss) if pos.stop_loss > 0 else exit_price
            eff_remaining = remaining
            if hasattr(self.exchange, 'get_asset_total'):
                try:
                    actual_rem = self._get_position_total_balance(symbol, side=getattr(pos, 'side', 'LONG'))
                    if actual_rem is not None and actual_rem >= 0.0:
                        eff_remaining = min(remaining, float(actual_rem))
                except Exception as exc:
                    log.debug(f"[FINALIZE SELL] Could not query actual remaining balance for {symbol}: {exc}")
            sellable_rem = (
                False if eff_remaining <= 1e-8
                else self._is_qty_sellable(symbol, eff_remaining, ref_px)
            )
            if sellable_rem:
                if not self.risk_mgr.partial_close_position(
                    symbol, exec_qty, exit_price, reason, clear_oco=had_oco, fill_id=fill_id
                ):
                    log.error(
                        f"[PARTIAL CLOSE DEFERRED] Failed to persist partial fill for {symbol} "
                        f"(fill_id={fill_id}); retaining recoverable order record."
                    )
                    self._alert_throttled(
                        f"partial_close_defer:{symbol}",
                        f"⚠️ Failed persisting partial sell close for {symbol}; retaining state for retry.",
                    )
                return
            log.info(
                f"[DUST REMAINDER] {symbol}: sold {exec_qty} / {pos.quantity}; "
                f"effective remainder {eff_remaining:.8f} below exchange minQty/minNotional — finalizing close."
            )

        # Full fill (or dust/flat remainder): compute net realized P&L (after estimated round-trip fees & Futures funding)
        dt_prev_sell = pos.details or {}
        prev_part_net_sell = dt_prev_sell.get('partial_realized_net_pnl_usdt')
        prev_part_pnl_sell = float(
            prev_part_net_sell if prev_part_net_sell is not None
            else (dt_prev_sell.get('partial_realized_pnl_usdt', 0.0) or 0.0)
        )
        prev_part_qty_sell = float(dt_prev_sell.get('partial_sold_qty', 0.0) or 0.0)
        funding_usdt = 0.0
        if self._is_futures() and hasattr(self.exchange, 'get_funding_fee_since'):
            funding_usdt = float(self.exchange.get_funding_fee_since(symbol, int(pos.open_time * 1000)) or 0.0)
            self._update_pos_details(symbol, pos, updates={'funding_usdt': funding_usdt})
        fees_pct = float(getattr(cfg, 'ROUND_TRIP_FEE_PCT', 0.2) or 0.0)
        if prev_part_net_sell is None and prev_part_qty_sell > 0:
            prev_part_pnl_sell -= (2.0 * pos.entry_price * prev_part_qty_sell) * (fees_pct / 200.0)
        gross_pnl_usdt = ((pos.entry_price - exit_price) if is_short_pos else (exit_price - pos.entry_price)) * exec_qty
        est_fee_usdt = (pos.entry_price * exec_qty + exit_price * exec_qty) * (fees_pct / 200.0)
        slice_net_sell = gross_pnl_usdt - est_fee_usdt
        pnl_usdt = prev_part_pnl_sell + slice_net_sell + funding_usdt
        tot_qty_sell = prev_part_qty_sell + exec_qty
        if pos.entry_price > 0 and tot_qty_sell > 0:
            pnl_pct = (pnl_usdt / (pos.entry_price * tot_qty_sell)) * 100.0
        else:
            pnl_pct = pos.pnl_pct(exit_price) - fees_pct

        tx_ms = order.get('transactTime') or order.get('updateTime') or order.get('time')
        close_ts = (float(tx_ms) / 1000.0) if tx_ms else time.time()
        dur_sec = max(0.0, close_ts - pos.open_time)
        if not self.risk_mgr.close_position(
            symbol, exit_price, reason, fill_id=fill_id, executed_qty=exec_qty
        ):
            log.error(
                f"[CLOSE DEFERRED] Failed to persist sell close for {symbol} "
                f"(fill_id={fill_id}); retaining recoverable position lock."
            )
            self._alert_throttled(
                f"close_defer_persist:{symbol}",
                f"⚠️ Failed persisting close for {symbol}; retaining state for retry.",
            )
            return

        with self._state_lock:
            self._active_symbols.discard(symbol)

        cooldown_sec = self._record_cooldown(symbol, reason, net_pnl_pct=pnl_pct)
        log.info(f"[COOLDOWN SET] {symbol} placed on {cooldown_sec // 60}m cooldown after trade close ({reason})")

        self.notifier.trade_closed(
            symbol, reason, pos.entry_price, exit_price, pnl_pct,
            duration_sec=dur_sec, pnl_usdt=pnl_usdt, open_time=pos.open_time, close_time=close_ts
        )

        # Save chart snapshot on exit (fetch 100 bars so 50-bar chart has warmed-up indicators)
        try:
            tf = (pos.details or {}).get('timeframe', getattr(cfg, 'SCANNER_INTERVAL', '15m'))
            df = self.exchange.get_candles(symbol, interval=tf, limit=100)
            chart_path = save_trade_chart(symbol, df, pos.entry_price, exit_price, pnl_pct, pnl_usdt, reason, pos.stop_loss, pos.take_profit)
            if chart_path and hasattr(self.notifier, 'send_photo'):
                self.notifier.send_photo(
                    chart_path,
                    caption=f"📊 {symbol} — {reason} ({pnl_pct:+.2f}% | {pnl_usdt:+.2f} USDT)"
                )
        except Exception as e:
            log.warning(f"[CHART LOGGER] Exit chart failed: {e}")

    def _close_position(self, symbol, pos, curr_price, reason):
        if not self.risk_mgr.start_exit(symbol):
            return

        try:
            if pos.details.get('pending_sell_client_oid'):
                rec_state = self._reconcile_pending_sell(symbol, pos, curr_price, default_reason=reason)
                if rec_state in ('FINALIZED', 'BLOCKED'):
                    self.risk_mgr.complete_exit(symbol)
                    return

            # Cancel open orders (OCO) on Binance so balance is unlocked for selling.
            # NEVER proceed with market_sell if OCO cancellation failed or if the OCO already filled (-2011 race).
            old_oco_id = pos.details.get('oco_order_list_id')
            had_oco = old_oco_id is not None
            if had_oco:
                cancelled = self._cancel_tracked_oco(symbol, old_oco_id)
                if cancelled is False:
                    self.risk_mgr.persist_positions()
                    log.warning(
                        f"[CLOSE DEFERRED] Failed to cancel open OCO for {symbol}; "
                        f"preserving oco_order_list_id and deferring market sell until next tick."
                    )
                    self._alert_throttled(
                        f"close_defer_oco_cancel:{symbol}",
                        f"⚠️ Failed cancelling open OCO for {symbol}; close deferred until next tick.",
                    )
                    self.risk_mgr.complete_exit(symbol)
                    return
                oco_check = self._check_oco_before_replacing_or_selling(
                    symbol, pos, old_oco_id, tag="CLOSE OCO CHECK", release_exit_lock=False
                )
                if oco_check in ('DEFER', 'FULL_CLOSED', 'FULL_DEFERRED', 'PARTIAL_DEFERRED'):
                    self.risk_mgr.complete_exit(symbol)
                    return
                if oco_check == 'CLEAR':
                    self._update_pos_details(symbol, pos, pops=['oco_order_list_id', 'oco_stop_loss'])

            pos_side = getattr(pos, 'side', 'LONG')
            actual_qty = self._get_position_free_balance(symbol, side=pos_side)
            if not self._is_qty_sellable(symbol, actual_qty, curr_price):
                self._handle_unsellable_or_flat_balance(
                    symbol, pos, actual_qty, curr_price, context="CLOSE", had_oco=had_oco
                )
                self.risk_mgr.complete_exit(symbol)
                return

            self._update_pos_details(symbol, pos, pops=['_zero_bal_checks'])
            # Close the POSITION, never more: free balance on Spot may include unrelated holdings of the same coin
            sell_qty = min(actual_qty, pos.quantity)
            exit_oid_side = 'BUY' if getattr(pos, 'is_short', False) else 'SELL'

            sell_oid = (
                self.exchange.new_client_order_id(symbol, exit_oid_side)
                if hasattr(self.exchange, 'new_client_order_id')
                else None
            )
            if sell_oid:
                persisted = self._update_pos_details(
                    symbol, pos,
                    updates={
                        'pending_sell_client_oid': sell_oid,
                        'pending_sell_reason': reason,
                        'pending_sell_qty': sell_qty,
                    },
                    persist=True,
                )
            else:
                persisted = self.risk_mgr.persist_positions()
            if not persisted:
                upd = {'oco_needs_sync': True} if had_oco else None
                pops = ['pending_sell_client_oid', 'pending_sell_reason', 'pending_sell_qty'] if sell_oid else None
                self._update_pos_details(symbol, pos, updates=upd, pops=pops, persist=False)
                log.error(
                    f"[CLOSE ABORTED] Failed to persist positions state before market sell for {symbol}; "
                    f"refusing unrecorded sell."
                )
                self._alert_throttled(
                    f"close_abort_persist:{symbol}",
                    f"⚠️ Failed persisting positions.json before exit for {symbol}; market sell aborted.",
                )
                self.risk_mgr.complete_exit(symbol)
                return

            is_urgent_exit = ('STOP_LOSS' in str(reason or '').upper()) or ('LIQUID' in str(reason or '').upper())

            def _rotate_sell_oid(new_oid: str) -> bool:
                nonlocal sell_oid
                if self._update_pos_details(
                    symbol, pos,
                    updates={
                        'pending_sell_client_oid': new_oid,
                        'pending_sell_reason': reason,
                        'pending_sell_qty': sell_qty,
                    },
                    persist=True,
                ):
                    sell_oid = new_oid
                    return True
                return False

            order = self._call_exit_order(
                symbol, sell_qty, side=pos_side, client_oid=sell_oid,
                urgent=is_urgent_exit, on_oid_update=_rotate_sell_oid if sell_oid else None,
            )

            if not order:
                if (
                    sell_oid
                    and not getattr(self.exchange, 'last_order_confirmed_unsent', False)
                    and hasattr(self.exchange, 'reconcile_client_order_strict')
                ):
                    state, rec = self.exchange.reconcile_client_order_strict(symbol, sell_oid)
                    if state == 'NOT_FOUND':
                        self._update_pos_details(
                            symbol, pos,
                            pops=['pending_sell_client_oid', 'pending_sell_reason', 'pending_sell_qty'],
                        )
                    elif state == 'FOUND' and rec is not None:
                        order = rec
                    else:
                        upd = {'oco_needs_sync': True} if had_oco else None
                        self._update_pos_details(symbol, pos, updates=upd, persist=True)
                        log.warning(
                            f"[CLOSE UNCERTAIN] Market sell {sell_oid} status unverified for {symbol}; "
                            f"retaining pending_sell_client_oid to reconcile before any retry."
                        )
                        self._alert_throttled(
                            f"close_uncertain:{symbol}",
                            f"⚠️ Market sell {sell_oid} for {symbol} is unverified; holding pending sell lock.",
                        )
                        self.risk_mgr.complete_exit(symbol)
                        return
                else:
                    if sell_oid:
                        self._update_pos_details(
                            symbol, pos,
                            pops=['pending_sell_client_oid', 'pending_sell_reason', 'pending_sell_qty'],
                        )

            if order and not self._order_is_terminal(order):
                upd = {'oco_needs_sync': True} if had_oco else None
                self._update_pos_details(symbol, pos, updates=upd, persist=True)
                log.warning(
                    f"[CLOSE UNRESOLVED] Sell order {sell_oid} for {symbol} is non-terminal "
                    f"(status={order.get('status')}, executedQty={order.get('executedQty', 0)}); "
                    f"keeping pending_sell_client_oid and waiting for terminal reconciliation."
                )
                self.risk_mgr.complete_exit(symbol)
                return

            exec_qty = self._extract_order_exec_qty(order)
            if not order or exec_qty <= 0:
                upd = {'oco_needs_sync': True} if had_oco else None
                pops = ['pending_sell_client_oid', 'pending_sell_reason', 'pending_sell_qty'] if sell_oid else None
                self._update_pos_details(symbol, pos, updates=upd, pops=pops, persist=True)
                log.error(
                    f"[CLOSE ABORTED] Market sell failed or executed 0 qty for {symbol}; "
                    f"keeping position open for retry on next monitor tick."
                )
                self.risk_mgr.complete_exit(symbol)
                return

            self._finalize_sell_order(symbol, pos, order, exec_qty, curr_price, reason, had_oco=had_oco)

        except Exception as e:
            log.error(f"[CLOSE ERROR] Failed to close {symbol}: {e}")
            self.risk_mgr.complete_exit(symbol)

    def _save_scanner_state(self) -> bool:
        try:
            now = time.time()
            with self._state_lock:
                active_cooldowns = {
                    k: float(v) for k, v in self._symbol_cooldowns.items()
                    if float(v) > now
                }
                self._symbol_cooldowns = dict(active_cooldowns)
                data = {
                    'prev_high_scores': dict(self._prev_high_scores),
                    'curr_high_scores': dict(self._curr_high_scores),
                    'pending_buys': dict(self._pending_buys),
                    'symbol_cooldowns': active_cooldowns,
                    'heartbeat_sent_date': self._heartbeat_sent_date,
                    'timestamp': now,
                }
            state_fn = getattr(cfg, 'SCANNER_STATE_FILE', 'scanner_state.json')
            tmp_path = f"{state_fn}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                with open(tmp_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f)
                os.replace(tmp_path, state_fn)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
            return True
        except Exception as e:
            log.error(f"Failed to save scanner state: {e}")
            return False

    def _load_scanner_state(self):
        try:
            state_fn = getattr(cfg, 'SCANNER_STATE_FILE', 'scanner_state.json')
            if Path(state_fn).exists():
                self._loaded_existing_state = True
                now = time.time()
                with open(state_fn, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    with self._state_lock:
                        self._prev_high_scores = data.get('prev_high_scores', {})
                        self._curr_high_scores = data.get('curr_high_scores', {})
                        self._pending_buys = data.get('pending_buys', {})
                        saved_hb = data.get('heartbeat_sent_date')
                        if saved_hb:
                            self._heartbeat_sent_date = str(saved_hb)
                        raw_cd = data.get('symbol_cooldowns', {}) or {}
                        self._symbol_cooldowns = {
                            k: float(v) for k, v in raw_cd.items()
                            if float(v) > now
                        }
        except Exception as e:
            log.error(f"Failed to load scanner state: {e}")


def print_banner():
    is_fut = str(getattr(cfg, 'TRADING_MARKET', 'spot') or 'spot').lower() == 'futures'
    lev = int(getattr(cfg, 'FUTURES_LEVERAGE', 3) or 3)
    mtype = getattr(cfg, 'FUTURES_MARGIN_TYPE', 'ISOLATED')
    fdir = getattr(cfg, 'FUTURES_DIRECTION', 'both')
    max_t = float(getattr(cfg, 'MAX_TRADE_USDT', 20.0 if is_fut else 0.0) or 0.0)
    size_str = f"${max_t:.2f} USDT" if max_t > 0 else f"AUTO ({getattr(cfg, 'SCANNER_TRADE_PCT', 99)}% of USDT)"
    if is_fut and max_t > 0:
        size_str += f" margin (${max_t * lev:.2f} notional @ {lev}x)"
    cta_on = bool(getattr(cfg, 'ENABLE_CTA_TREND_ENGINE', True))
    dm_on = bool((not is_fut) and getattr(cfg, 'ENABLE_SPOT_DYN3T', False))
    fs_on = bool(is_fut and getattr(cfg, 'ENABLE_FUNDING_SQUEEZE_ENGINE', True))
    cap_on = (
        bool(getattr(cfg, 'FUTURES_ENABLE_CAPITULATION_LONG', False))
        if is_fut else bool(getattr(cfg, 'SPOT_ENABLE_CAPITULATION_LONG', False))
    )
    sh_on = bool(is_fut and getattr(cfg, 'FUTURES_ENABLE_CLIMAX_SHORT', False))
    eng_parts = []
    if cta_on:
        eng_parts.append("4h CTA Trend" if is_fut else "4h CTA+ Trend")
    if dm_on:
        eng_parts.append(f"DYN3T (3T cap{int(round(float(getattr(cfg, 'DYN3T_MAX_EQUITY_FRAC', 0.70)) * 100))}%)")
    if fs_on:
        eng_parts.append("1h FS-Long")
    if cap_on or sh_on:
        eng_parts.append("15m/1h Sniper")
    engines_str = " + ".join(eng_parts) if eng_parts else "15m/1h Capitulation Sniper"
    cta_r = float(getattr(cfg, 'CTA_RISK_PER_TRADE_PCT', 1.8 if is_fut else 2.5))
    cta_ap = float(getattr(cfg, 'CTA_APLUS_RISK_PCT', 2.5 if is_fut else 3.5))
    open_cap = float(getattr(cfg, 'MAX_TOTAL_OPEN_RISK_PCT', 5.5 if is_fut else 7.5))
    max_dd = float(getattr(cfg, 'MAX_TOTAL_DRAWDOWN_PCT', 32.0 if is_fut else (50.0 if dm_on else 35.0)))
    if getattr(cfg, 'USE_RISK_BASED_SIZING', True):
        rbs_str = f"ON (CTA {cta_r:.1f}%/{cta_ap:.1f}% A+ | Open Cap {open_cap:.1f}%)"
    else:
        rbs_str = f"OFF (Open Cap {open_cap:.1f}%)"
    maker_lbl = "GTX Post-Only" if is_fut else "LIMIT_MAKER"
    lm_str = f"{maker_lbl} ({getattr(cfg, 'LIMIT_MAKER_WAIT_SEC', 6.0):.0f}s -> Market)" if getattr(cfg, 'USE_LIMIT_MAKER_ENTRY', False) else "MARKET"
    exit_str = "Maker Chase -> Market" if getattr(cfg, 'USE_MAKER_NONURGENT_EXITS', True) else "Market"
    btc_tf = getattr(cfg, 'FUTURES_BTC_REGIME_INTERVAL', '4h') if is_fut else getattr(cfg, 'BTC_REGIME_INTERVAL', '4h')
    btc_ema = int(getattr(cfg, 'FUTURES_BTC_REGIME_EMA_PERIOD', 180) if is_fut else getattr(cfg, 'BTC_REGIME_EMA_PERIOD', 180))
    title_mode = f"USD-M Futures ({lev}x {mtype} | {fdir})" if is_fut else "Spot (1x Long-Only)"
    log.info("==============================================================")
    log.info(f"  CRYPTOBOT - Automated {title_mode} Engine")
    log.info(f"  Market       : {getattr(cfg, 'TRADING_MARKET', 'spot').upper()} | Testnet: {getattr(cfg, 'USE_TESTNET', False)}")
    log.info(f"  Engines      : {engines_str}")
    log.info(f"  Max Trade    : {size_str} | Risk-Sizing: {rbs_str}")
    log.info(f"  Entry / Exit : {lm_str} / {exit_str} | Max Open: {getattr(cfg, 'MAX_OPEN_TRADES', 3)}")
    log.info(f"  Min 24h Vol  : ${float(getattr(cfg, 'MIN_SCAN_VOLUME_USDT', 20000000)):,.0f} | Min Age: {getattr(cfg, 'MIN_LISTING_AGE_DAYS', 60)}d")
    log.info(f"  Futures Gate : {'ON (Public OI + Funding)' if getattr(cfg, 'ENABLE_FUTURES_CONFIRMATION', True) else 'OFF'}")
    log.info(f"  BTC Filter   : {'ON (' + str(btc_tf) + ' EMA' + str(btc_ema) + ')' if getattr(cfg, 'ENABLE_BTC_REGIME_FILTER', True) else 'OFF'} | BNB Warn: {'ON' if getattr(cfg, 'WARN_ZERO_BNB', True) else 'OFF'}")
    log.info(f"  Daily / DD   : {getattr(cfg, 'MAX_DAILY_LOSS', 6.0)}% daily | {max_dd:.1f}% peak DD | {open_cap:.1f}% open risk")
    if cta_on and not (cap_on or sh_on or fs_on):
        log.info(
            f"  CTA Stops    : Init SL {getattr(cfg, 'CTA_INITIAL_SL_ATR_MULT', 3.5)}x / "
            f"Trail {getattr(cfg, 'CTA_CHANDELIER_ATR_MULT', 2.8)}x ATR | "
            f"TP {getattr(cfg, 'CTA_MAX_TP_PCT', 60.0)}% | "
            f"BE +{getattr(cfg, 'CTA_MIN_BREAK_EVEN_PCT', 2.0)}%..{getattr(cfg, 'CTA_BREAK_EVEN_TRIGGER_PCT', 3.2)}%"
        )
    else:
        log.info(f"  Stops / BE   : Max SL {getattr(cfg, 'SCANNER_MAX_STOP_LOSS_PCT', 4.8)}% | Min TP {getattr(cfg, 'MIN_TP_PCT', 2.0)}% | BE +{getattr(cfg, 'BREAK_EVEN_TRIGGER_PCT', 1.8)}%")
    log.info(f"  Cooldown     : {getattr(cfg, 'SYMBOL_COOLDOWN_SEC', 3600)}s normal / {getattr(cfg, 'COOLDOWN_AFTER_SL_SEC', 43200)}s after losing SL")
    log.info("==============================================================")

def _register_shutdown_signals(engine, stop_event: threading.Event):
    """Register graceful SIGINT and SIGTERM handlers so systemd stop/restart never kills mid-order."""
    def _handle_shutdown(signum, _frame):
        try:
            sig_name = signal.Signals(signum).name
        except Exception:
            sig_name = str(signum)
        log.info(f"[SHUTDOWN] Received {sig_name} — stopping bot gracefully...")
        engine.stop()
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_shutdown)
    if hasattr(signal, 'SIGTERM'):
        signal.signal(signal.SIGTERM, _handle_shutdown)
    return _handle_shutdown


def main():
    print_banner()

    connector = create_connector(cfg)
    risk_mgr = RiskManager(cfg)
    risk_mgr.set_exchange(connector)

    if '--reset-breaker' in sys.argv:
        pos_syms = list(risk_mgr.all_position_symbols())
        pos_qty = {s: risk_mgr.get_position(s).quantity for s in pos_syms if risk_mgr.get_position(s)}
        is_fut = str(getattr(cfg, 'TRADING_MARKET', 'spot') or 'spot').lower() == 'futures'
        if (not is_fut) and getattr(cfg, 'ENABLE_SPOT_DYN3T', False):
            dm_tmp = Dyn3TEngine(cfg, connector, risk_mgr, None)
            for sym, q in dm_tmp.held_quantities().items():
                if q > 0:
                    if sym not in pos_qty:
                        pos_syms.append(sym)
                        pos_qty[sym] = q
                    else:
                        pos_qty[sym] += q
        cur_eq = connector.get_portfolio_value(symbols=pos_syms, quantities=pos_qty)
        risk_mgr.reset_circuit_breaker(cur_eq if cur_eq > 0 else None)
        log.info(f"[CIRCUIT BREAKER RESET] Baselines reset to current equity (${cur_eq:.2f} USDT); consecutive losses and active halt cleared. Exiting.")
        return

    notifier = TelegramNotifier(cfg)

    engine = ScannerEngine(connector, risk_mgr, notifier)
    # Reconcile pending buys, pending sells, and offline OCO fills before cleaning stale ghost positions
    try:
        engine._reconcile_pending_buys()
        engine._reconcile_startup_exits()
    except Exception as e:
        log.warning(f"[STARTUP RECONCILE] Failed startup reconciliation pass: {e}")

    risk_mgr.validate_positions(connector)
    engine.sync_active_symbols()
    engine._check_bnb_reserve()

    engine.send_startup_notification()
    engine.start()

    stop_event = threading.Event()
    _register_shutdown_signals(engine, stop_event)

    log.info("Bot running - Scanner Engine active. Press Ctrl+C (or send SIGTERM) to exit.")

    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=1.0)
    except KeyboardInterrupt:
        log.info("Shutting down bot...")
        engine.stop()
    finally:
        engine.stop()
        log.info("Bot stopped.")

if __name__ == '__main__':
    main()
