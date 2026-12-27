"""
risk_manager.py — Shared Risk Manager
==========================================
CryptoBot Overview:
  - Concurrent exit safety locks (race condition protection)
  - Safe startup verification that preserves positions on API failure
  - Trade logging with MFE, MAE, auditable score math (raw_score, pump_penalty, final_score), and fee/slippage tracking
  - Daily circuit breaker & consecutive loss protection
  - ATR stop losses, fee-aware trailing stops, dynamic break-even
  - Smart momentum-aware 8h hold timeout
"""
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, Optional, List, Set

log = logging.getLogger(__name__)


def exit_triggers(cfg) -> dict:
    """Effective profit levels (in %) at which break-even and trailing ARM.

    Shared by the live RiskManager and backtest.py so both behave identically.
    Both levels include the round-trip fee: with MIN_TRAILING_PROFIT_PCT=4.0 and
    ROUND_TRIP_FEE_PCT=0.2 they arm at +4.2%, even if BREAK_EVEN_TRIGGER_PCT is lower.
    """
    fees_pct = float(getattr(cfg, 'ROUND_TRIP_FEE_PCT', 0.2))
    min_profit_pct = float(getattr(cfg, 'MIN_TRAILING_PROFIT_PCT', 0.5))
    trail_trigger = fees_pct + min_profit_pct
    be_trigger = max(float(getattr(cfg, 'BREAK_EVEN_TRIGGER_PCT', 1.5)), trail_trigger)
    return {'fees_pct': fees_pct, 'trail_trigger_pct': trail_trigger, 'be_trigger_pct': be_trigger}


def cta_ewma_speeds(cfg):
    """Return ((fast, slow, weight), ...) for the 3-speed 4h CTA EWMA forecast."""
    speeds = getattr(cfg, 'CTA_EWMA_SPEEDS', None)
    if speeds:
        return tuple(tuple(x) for x in speeds)
    fast = max(2, int(getattr(cfg, 'CTA_EWMA_FAST_SPAN', 12) or 12))
    return (
        (fast, fast * 4, 0.35),
        (fast * 2, fast * 8, 0.35),
        (fast * 4, fast * 16, 0.30),
    )


def compute_stops(cfg, kind: str, entry_price: float, atr_value: float = 0.0, side: str = 'LONG'):
    """Return (stop_loss, take_profit, trailing_enabled, trailing_offset_pct).

    Shared by the live RiskManager and backtest.py for both LONG and SHORT positions.
    """
    is_short = str(side or 'LONG').upper() == 'SHORT'
    if kind == 'cta_trend':
        # Initial SL width stays separate from rolling Chandelier trail (Option A: 3.5x init SL / 2.8x rolling trail on Futures).
        sl_mult = float(getattr(cfg, 'CTA_INITIAL_SL_ATR_MULT', getattr(cfg, 'CTA_CHANDELIER_ATR_MULT', 3.5)) or 3.5)
        max_sl_pct = float(getattr(cfg, 'CTA_MAX_STOP_LOSS_PCT', 12.0) or 12.0)
        min_sl_pct = max(2.0, float(getattr(cfg, 'MIN_SL_PCT', 1.5) or 1.5))
        max_tp_pct = float(getattr(cfg, 'CTA_MAX_TP_PCT', 35.0) or 35.0)
        if is_short:
            raw_sl = (entry_price + atr_value * sl_mult) if atr_value > 0 else entry_price * (1 + max_sl_pct / 100.0)
            sl = max(raw_sl, entry_price * (1 + min_sl_pct / 100.0))
            sl = min(sl, entry_price * (1 + max_sl_pct / 100.0))
            tp = entry_price * max(0.20, 1.0 - max_tp_pct / 100.0)
        else:
            raw_sl = (entry_price - atr_value * sl_mult) if atr_value > 0 else entry_price * (1 - max_sl_pct / 100.0)
            sl = min(raw_sl, entry_price * (1 - min_sl_pct / 100.0))
            sl = max(sl, entry_price * (1 - max_sl_pct / 100.0))
            tp = entry_price * (1.0 + max_tp_pct / 100.0)
        return sl, tp, False, 0.0

    if is_short:
        use_atr = getattr(cfg, 'SCANNER_USE_ATR_STOPS', True)
        trail = getattr(cfg, 'SCANNER_TRAILING_STOP', True)
        trail_off = getattr(cfg, 'SCANNER_TRAILING_OFFSET', 0.7)
        atr_sl_mult = float(getattr(cfg, 'FUTURES_SHORT_ATR_SL_MULTIPLIER', 3.5))
        atr_tp_mult = float(getattr(cfg, 'FUTURES_SHORT_ATR_TP_MULTIPLIER', 2.4))
        max_sl_pct = float(getattr(cfg, 'FUTURES_SHORT_MAX_STOP_LOSS_PCT', 3.5))
        min_sl_pct = float(getattr(cfg, 'MIN_SL_PCT', 1.5))
        min_tp_pct = float(getattr(cfg, 'FUTURES_SHORT_MIN_TP_PCT', 2.2))
        if use_atr and atr_value > 0:
            sl = entry_price + atr_value * atr_sl_mult
            tp = entry_price - atr_value * atr_tp_mult
            sl = max(sl, entry_price * (1 + min_sl_pct / 100.0))
            sl = min(sl, entry_price * (1 + max_sl_pct / 100.0))
            if min_tp_pct > 0:
                tp = min(tp, entry_price * (1 - min_tp_pct / 100.0))
        else:
            sl = entry_price * (1 + max_sl_pct / 100.0)
            tp = entry_price * (1 - min_tp_pct / 100.0)
        return sl, tp, trail, trail_off

    if kind == 'scanner':
        use_atr = getattr(cfg, 'SCANNER_USE_ATR_STOPS', True)
        sl_pct = getattr(cfg, 'SCANNER_STOP_LOSS_PCT', 2.5)
        tp_pct = getattr(cfg, 'SCANNER_TAKE_PROFIT_PCT', 5.0)
        trail = getattr(cfg, 'SCANNER_TRAILING_STOP', True)
        trail_off = getattr(cfg, 'SCANNER_TRAILING_OFFSET', 1.5)
        atr_sl_mult = getattr(cfg, 'SCANNER_ATR_SL_MULTIPLIER', 3.0)
        atr_tp_mult = getattr(cfg, 'SCANNER_ATR_TP_MULTIPLIER', 4.0)
        max_sl_pct = getattr(cfg, 'SCANNER_MAX_STOP_LOSS_PCT', 3.5)
    else:
        use_atr = getattr(cfg, 'USE_ATR_STOPS', True)
        sl_pct = getattr(cfg, 'STOP_LOSS_PCT', 2.5)
        tp_pct = getattr(cfg, 'TAKE_PROFIT_PCT', 5.0)
        trail = getattr(cfg, 'TRAILING_STOP', True)
        trail_off = getattr(cfg, 'TRAILING_OFFSET', 1.0)
        atr_sl_mult = getattr(cfg, 'ATR_SL_MULTIPLIER', 3.0)
        atr_tp_mult = getattr(cfg, 'ATR_TP_MULTIPLIER', 6.0)
        max_sl_pct = getattr(cfg, 'STOP_LOSS_PCT', 2.5)

    if use_atr and atr_value > 0:
        sl = entry_price - atr_value * atr_sl_mult
        tp = entry_price + atr_value * atr_tp_mult
        # FLOOR: SL must be AT LEAST MIN_SL_PCT away -> take the LOWER price.
        # (Previously max() was used here, which turned the floor into a 1.5% CEILING.)
        min_sl_pct = getattr(cfg, 'MIN_SL_PCT', 1.5)
        sl = min(sl, entry_price * (1 - min_sl_pct / 100.0))
        # CAP: SL must be AT MOST max_sl_pct away -> take the HIGHER price (applied last, so it wins).
        sl = max(sl, entry_price * (1 - max_sl_pct / 100.0))
        # TP floor (MIN_TP_PCT existed in config.py but was never applied)
        min_tp_pct = getattr(cfg, 'MIN_TP_PCT', 0.0)
        if min_tp_pct and min_tp_pct > 0:
            tp = max(tp, entry_price * (1 + min_tp_pct / 100.0))
    else:
        sl = entry_price * (1 - sl_pct / 100.0)
        tp = entry_price * (1 + tp_pct / 100.0)

    return sl, tp, trail, trail_off

@dataclass
class Position:
    symbol: str
    entry_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    trailing: bool = False
    trailing_offset: float = 1.0
    highest_price: float = 0.0
    lowest_price: float = 0.0
    kind: str = "scanner"
    open_time: float = field(default_factory=time.time)
    entry_reason: str = ""
    entry_score: float = 0.0
    min_be_price: float = 0.0
    details: dict = field(default_factory=dict)
    side: str = "LONG"

    def __post_init__(self):
        if self.details and 'side' in self.details and self.side == "LONG":
            d_side = str(self.details.get('side') or 'LONG').upper()
            if d_side in ('LONG', 'SHORT'):
                self.side = d_side
        self.side = str(self.side or 'LONG').upper()
        if self.highest_price == 0.0:
            self.highest_price = self.entry_price
        if self.lowest_price == 0.0:
            self.lowest_price = self.entry_price

    @property
    def is_short(self) -> bool:
        return self.side == "SHORT"

    def pnl_pct(self, current_price: float) -> float:
        if self.entry_price <= 0:
            return 0.0
        if self.is_short:
            return ((self.entry_price - current_price) / self.entry_price) * 100.0
        return ((current_price - self.entry_price) / self.entry_price) * 100.0

    def pnl_usdt(self, current_price: float) -> float:
        if self.is_short:
            return (self.entry_price - current_price) * self.quantity
        return (current_price - self.entry_price) * self.quantity

    def mfe_pct(self) -> float:
        """Max Favorable Excursion percentage."""
        if self.entry_price <= 0:
            return 0.0
        if self.is_short:
            return ((self.entry_price - self.lowest_price) / self.entry_price) * 100.0
        return ((self.highest_price - self.entry_price) / self.entry_price) * 100.0

    def mae_pct(self) -> float:
        """Max Adverse Excursion percentage."""
        if self.entry_price <= 0:
            return 0.0
        if self.is_short:
            return ((self.entry_price - self.highest_price) / self.entry_price) * 100.0
        return ((self.lowest_price - self.entry_price) / self.entry_price) * 100.0


class RiskManager:
    """Thread-safe risk manager shared across all trading threads."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._lock = threading.RLock()
        self._positions: Dict[str, Position] = {}
        self._daily_start_bal = None
        self._peak_balance = None
        self._last_checked_balance: Optional[float] = None
        self._today = datetime.now(timezone.utc).date()
        self._halted = False
        self._peak_halted = False
        self._last_halt_reason = ""
        self._exiting_symbols: Set[str] = set()
        self.exchange = None
        self._consecutive_losses = 0
        self._loss_halt_until = 0
        self._applied_loss_fill_ids: List[str] = []
        self._trade_log: List[dict] = []
        self._cta_atr_cache: Dict[str, tuple] = {}

        self._load_trade_log()
        self._load_loss_state()
        self._load_positions()

    def set_exchange(self, exchange):
        """Set exchange instance reference for fetching candle data."""
        self.exchange = exchange

    def validate_positions(self, exchange):
        """Validate persisted positions against actual Binance holdings without deleting active exits/partial fills."""
        cleaned = 0
        with self._lock:
            stale = []
            for symbol, pos in list(self._positions.items()):
                dt = pos.details or {}
                if dt.get('pending_sell_client_oid'):
                    log.info(
                        f"[CLEANUP] Deferring validation for {symbol}: "
                        f"pending sell {dt.get('pending_sell_client_oid')} active"
                    )
                    continue
                if dt.get('oco_order_list_id') is not None:
                    log.info(
                        f"[CLEANUP] Deferring validation for {symbol}: "
                        f"exchange OCO {dt.get('oco_order_list_id')} linked"
                    )
                    continue
                try:
                    try:
                        held_ok = exchange.verify_asset_holding(symbol, pos.quantity, side=pos.side)
                    except TypeError:
                        held_ok = exchange.verify_asset_holding(symbol, pos.quantity)
                    if not held_ok:
                        if hasattr(exchange, 'get_asset_total'):
                            try:
                                total_held = exchange.get_asset_total(symbol, side=pos.side)
                            except TypeError:
                                total_held = exchange.get_asset_total(symbol)
                        else:
                            total_held = 0.0
                        if total_held > 0:
                            try:
                                px = exchange.get_price(symbol)
                            except Exception:
                                px = pos.entry_price
                            sellable = (
                                exchange.is_sellable_qty(symbol, total_held, px)
                                if hasattr(exchange, 'is_sellable_qty')
                                else True
                            )
                            if sellable:
                                log.warning(
                                    f"[CLEANUP] {symbol} holds reduced sellable balance ({total_held} vs expected {pos.quantity}); "
                                    f"preserving position so monitor can protect/reconcile it."
                                )
                                continue
                        log.warning(f"[CLEANUP] Stale position found: {symbol} (expected {pos.quantity}, not held) - removing")
                        stale.append(symbol)
                except Exception as e:
                    log.error(f"[CLEANUP ERROR] Failed to verify holdings for {symbol}: {e}. Keeping position.")
                    continue
            for sym in stale:
                del self._positions[sym]
                cleaned += 1
            if cleaned > 0:
                self._save_positions()
                log.info(f"[CLEANUP] Removed {cleaned} stale position(s)")

    def start_exit(self, symbol: str) -> bool:
        """Mark a symbol as in-progress for exit."""
        with self._lock:
            if symbol in self._exiting_symbols or symbol not in self._positions:
                return False
            self._exiting_symbols.add(symbol)
            return True

    def complete_exit(self, symbol: str):
        """Release exit lock on a symbol."""
        with self._lock:
            self._exiting_symbols.discard(symbol)

    def update_position_details(
        self,
        symbol: str,
        updates: Optional[dict] = None,
        pops: Optional[List[str]] = None,
        persist: bool = False,
    ) -> bool:
        """Atomically mutate Position.details under RiskManager._lock (and optionally persist positions.json)."""
        with self._lock:
            pos = self._positions.get(symbol)
            if not pos:
                return False
            if pos.details is None:
                pos.details = {}
            if pops:
                for key in pops:
                    pos.details.pop(key, None)
            if updates:
                pos.details.update(updates)
            if persist:
                return self._save_positions()
            return True

    def remove_ghost_position(self, symbol: str, reason: str = "UNSELLABLE_OR_ZERO_BALANCE") -> bool:
        """Force-clear a ghost or unsellable dust position from positions.json and release its trade slot."""
        with self._lock:
            pos = self._positions.get(symbol)
            if not pos:
                self._exiting_symbols.discard(symbol)
                return False
            self._positions.pop(symbol, None)
            if not self._save_positions():
                self._positions[symbol] = pos
                self._exiting_symbols.discard(symbol)
                log.error(
                    f"[GHOST CLEAR FAILED] Could not persist removal of {symbol} ({reason}); keeping position for retry."
                )
                return False
            self._exiting_symbols.discard(symbol)
            log.warning(f"[GHOST CLEARED] Removed {symbol} ({pos.side}, qty={pos.quantity}) — {reason}")
            return True

    def _risk_params(self, kind: str, entry_price: float, atr_value: float = 0.0, side: str = "LONG"):
        return compute_stops(self.cfg, kind, entry_price, atr_value, side=side)

    def open_position(self, symbol: str, entry_price: float, quantity: float,
                      kind: str = "standard", atr_value: float = 0.0,
                      entry_reason: str = "", entry_score: float = 0.0,
                      details: dict = None, open_time: float = None,
                      side: str = "LONG") -> Optional[Position]:
        with self._lock:
            if symbol in self._positions:
                log.warning(f"Position already open for {symbol}, skipping.")
                return None
            if len(self._positions) >= getattr(self.cfg, 'MAX_OPEN_TRADES', 1):
                log.warning(f"Max open trades ({getattr(self.cfg, 'MAX_OPEN_TRADES', 1)}) reached.")
                return None

            side_norm = str(side or (details or {}).get('side') or 'LONG').upper()
            if side_norm not in ('LONG', 'SHORT'):
                side_norm = 'LONG'
            sl, tp, trail, trail_off = self._risk_params(kind, entry_price, atr_value, side=side_norm)
            ts = float(open_time) if (open_time is not None and open_time > 0) else time.time()
            pos_details = dict(details or {})
            if side_norm == 'SHORT':
                pos_details['side'] = 'SHORT'
            if atr_value and float(atr_value) > 0 and not pos_details.get('atr'):
                pos_details['atr'] = float(atr_value)
            pos = Position(
                symbol=symbol, entry_price=entry_price, quantity=quantity,
                stop_loss=sl, take_profit=tp, trailing=trail, trailing_offset=trail_off,
                kind=kind, open_time=ts, entry_reason=entry_reason, entry_score=entry_score,
                details=pos_details, side=side_norm
            )
            self._positions[symbol] = pos
            if not self._save_positions():
                self._positions.pop(symbol, None)
                log.error(f"[OPEN FAILED] {symbol} could not be persisted to positions file; rolling back")
                return None
            log.info(f"[OPENED] {symbol} ({kind} {side_norm}) | entry={entry_price:.6f} qty={quantity} | SL={sl:.6f} TP={tp:.6f} Score={entry_score:.0f} Reason: {entry_reason}")
            return pos

    def close_position(self, symbol: str, exit_price: float, exit_reason: str,
                       fill_id: str = None, executed_qty: float = None) -> bool:
        with self._lock:
            pos = self._positions.get(symbol)
            if not pos:
                self._exiting_symbols.discard(symbol)
                return False

            prev_losses = self._consecutive_losses
            prev_halt = self._loss_halt_until
            prev_applied_ids = list(self._applied_loss_fill_ids)
            eff_qty = float(executed_qty) if (executed_qty is not None and executed_qty > 0) else pos.quantity
            closed_slice = Position(
                symbol=pos.symbol, entry_price=pos.entry_price, quantity=eff_qty,
                stop_loss=pos.stop_loss, take_profit=pos.take_profit,
                trailing=pos.trailing, trailing_offset=pos.trailing_offset,
                highest_price=pos.highest_price, lowest_price=pos.lowest_price,
                kind=pos.kind, open_time=pos.open_time, min_be_price=pos.min_be_price,
                entry_reason=pos.entry_reason, entry_score=pos.entry_score,
                details=dict(pos.details or {}), side=pos.side,
            )

            already_logged = bool(
                fill_id and any(
                    t.get('fill_id') == fill_id and t.get('symbol') == symbol
                    for t in self._trade_log
                )
            )
            already_in_applied = bool(
                fill_id and fill_id in (pos.details or {}).get('applied_sell_ids', [])
            )
            already_in_loss_state = bool(
                fill_id and fill_id in self._applied_loss_fill_ids
            )

            if exit_price > 0 and not already_logged and not already_in_applied:
                if not already_in_loss_state:
                    dt_prev = pos.details or {}
                    prev_part_net = dt_prev.get('partial_realized_net_pnl_usdt')
                    prev_part_pnl = float(prev_part_net if prev_part_net is not None else (dt_prev.get('partial_realized_pnl_usdt', 0.0) or 0.0))
                    prev_part_qty = float(dt_prev.get('partial_sold_qty', 0.0) or 0.0)
                    funding_usdt = float(dt_prev.get('funding_usdt', 0.0) or 0.0)
                    fees_pct = float(getattr(self.cfg, 'ROUND_TRIP_FEE_PCT', 0.2) or 0.0)
                    slice_fee_usdt = (pos.entry_price * eff_qty + exit_price * eff_qty) * (fees_pct / 200.0)
                    slice_net_usdt = closed_slice.pnl_usdt(exit_price) - slice_fee_usdt
                    if prev_part_net is None and prev_part_qty > 0:
                        # Legacy partial record without pre-deducted fee: deduct estimated fee on prior partial slices
                        prev_part_pnl -= (2.0 * pos.entry_price * prev_part_qty) * (fees_pct / 200.0)
                    tot_net_pnl_usdt = prev_part_pnl + slice_net_usdt + funding_usdt
                    # Unified win/loss boundary across RiskManager, get_expectancy_stats, audit.py, and notifier.py
                    is_loss = tot_net_pnl_usdt <= 0.0
                    if is_loss:
                        self._consecutive_losses += 1
                        max_consec = getattr(self.cfg, 'MAX_CONSECUTIVE_LOSSES', 2)
                        if self._consecutive_losses >= max_consec:
                            cooldown = getattr(self.cfg, 'CONSECUTIVE_LOSS_COOLDOWN_SEC', 1800)
                            self._loss_halt_until = time.time() + cooldown
                            log.error(f"[CONSECUTIVE LOSSES] {self._consecutive_losses} losses in a row - pausing {cooldown}s")
                    else:
                        self._consecutive_losses = 0

                    if fill_id:
                        self._applied_loss_fill_ids = (self._applied_loss_fill_ids + [fill_id])[-200:]

                    if not self._save_loss_state():
                        self._consecutive_losses = prev_losses
                        self._loss_halt_until = prev_halt
                        self._applied_loss_fill_ids = prev_applied_ids
                        self._exiting_symbols.discard(symbol)
                        log.error(
                            f"[CLOSE PERSIST ERROR] Failed saving loss_state.json for {symbol}; "
                            f"preserving position record until retry."
                        )
                        return False

                if not self._log_trade(closed_slice, exit_price, exit_reason, fill_id=fill_id):
                    if not already_in_loss_state:
                        self._consecutive_losses = prev_losses
                        self._loss_halt_until = prev_halt
                        self._applied_loss_fill_ids = prev_applied_ids
                        self._save_loss_state()
                    self._exiting_symbols.discard(symbol)
                    log.error(
                        f"[CLOSE PERSIST ERROR] Failed saving trade_log.json for {symbol}; "
                        f"preserving position record until retry."
                    )
                    return False

            self._positions.pop(symbol, None)
            if not self._save_positions():
                self._positions[symbol] = pos
                self._exiting_symbols.discard(symbol)
                log.error(
                    f"[CLOSE PERSIST ERROR] Failed saving positions.json for closed {symbol}; "
                    f"retaining recoverable position record (fill_id={fill_id}) until disk recovers."
                )
                return False

            self._exiting_symbols.discard(symbol)
            return True

    def partial_close_position(
        self,
        symbol: str,
        sold_qty: float,
        exit_price: float,
        exit_reason: str,
        clear_oco: bool = False,
        fill_id: str = None,
        release_exit_lock: bool = True,
    ) -> bool:
        """Record realized P&L on a partially filled sell order and retain the remaining position."""
        with self._lock:
            pos = self._positions.get(symbol)
            if release_exit_lock:
                self._exiting_symbols.discard(symbol)
            if not pos or sold_qty <= 0:
                return False

            prev_qty = pos.quantity
            prev_details = dict(pos.details or {})
            if 'applied_sell_ids' in prev_details:
                prev_details['applied_sell_ids'] = list(prev_details['applied_sell_ids'])

            if fill_id and fill_id in (prev_details.get('applied_sell_ids') or []):
                return True

            already_logged = bool(
                fill_id and any(
                    t.get('fill_id') == fill_id and t.get('symbol') == symbol
                    for t in self._trade_log
                )
            )

            sold_qty = min(sold_qty, pos.quantity)
            sold_slice = Position(
                symbol=pos.symbol,
                entry_price=pos.entry_price,
                quantity=sold_qty,
                stop_loss=pos.stop_loss,
                take_profit=pos.take_profit,
                trailing=pos.trailing,
                trailing_offset=pos.trailing_offset,
                highest_price=pos.highest_price,
                lowest_price=pos.lowest_price,
                kind=pos.kind,
                open_time=pos.open_time,
                min_be_price=pos.min_be_price,
                entry_reason=pos.entry_reason,
                entry_score=pos.entry_score,
                details=dict(prev_details),
                side=pos.side,
            )
            if exit_price > 0 and not already_logged:
                if not self._log_trade(sold_slice, exit_price, f"PARTIAL_{exit_reason}", fill_id=fill_id):
                    log.error(
                        f"[PARTIAL CLOSE PERSIST ERROR] Failed saving trade_log.json for {symbol}; "
                        f"preserving full quantity and pending order lock."
                    )
                    return False

            pos.quantity = max(round(pos.quantity - sold_qty, 8), 0.0)
            if pos.details is None:
                pos.details = {}
            slice_gross = sold_slice.pnl_usdt(exit_price)
            fees_pct_p = float(getattr(self.cfg, 'ROUND_TRIP_FEE_PCT', 0.2) or 0.0)
            slice_fee = (pos.entry_price * sold_qty + exit_price * sold_qty) * (fees_pct_p / 200.0)
            pos.details['partial_realized_pnl_usdt'] = float(
                pos.details.get('partial_realized_pnl_usdt', 0.0) or 0.0
            ) + slice_gross
            pos.details['partial_realized_net_pnl_usdt'] = float(
                pos.details.get('partial_realized_net_pnl_usdt', 0.0) or 0.0
            ) + (slice_gross - slice_fee)
            pos.details['partial_sold_qty'] = float(
                pos.details.get('partial_sold_qty', 0.0) or 0.0
            ) + sold_qty
            if fill_id:
                applied = list(pos.details.get('applied_sell_ids') or [])
                if fill_id not in applied:
                    applied.append(fill_id)
                pos.details['applied_sell_ids'] = applied
            pos.details.pop('pending_sell_client_oid', None)
            pos.details.pop('pending_sell_reason', None)
            pos.details.pop('pending_sell_qty', None)
            if clear_oco:
                pos.details.pop('oco_order_list_id', None)
                pos.details.pop('oco_stop_loss', None)
                pos.details['oco_needs_sync'] = True

            if not self._save_positions():
                pos.quantity = prev_qty
                pos.details = prev_details
                log.error(
                    f"[PARTIAL CLOSE PERSIST ERROR] Failed saving positions.json for {symbol}; "
                    f"rolled back in-memory reduction (fill_id={fill_id}) to keep recoverable lock intact."
                )
                return False

            log.warning(
                f"[PARTIAL CLOSE] {symbol}: sold {sold_qty} @ {exit_price:.6f}, "
                f"remaining qty={pos.quantity} retained in RiskManager"
            )
            return True

    def get_position(self, symbol: str) -> Optional[Position]:
        with self._lock:
            return self._positions.get(symbol)

    def has_position(self, symbol: str) -> bool:
        with self._lock:
            return symbol in self._positions

    def open_count(self) -> int:
        with self._lock:
            return len(self._positions)

    def all_position_symbols(self) -> List[str]:
        with self._lock:
            return list(self._positions.keys())

    def is_loss_halted(self) -> bool:
        with self._lock:
            if time.time() < self._loss_halt_until:
                remaining = int(self._loss_halt_until - time.time())
                log.info(f"[LOSS HALT] Paused due to {self._consecutive_losses} consecutive losses - {remaining}s remaining")
                return True
            return False

    @property
    def consecutive_losses(self) -> int:
        return self._consecutive_losses

    def evaluate(self, position: Position, current_price: float) -> str:
        """Evaluate position against SL, TP, Trailing Stop, and Smart Momentum-Aware Max Hold."""
        if not position or current_price <= 0:
            return "HOLD"

        # F-09: Acquire lock before mutating shared Position state
        with self._lock:
            state_dirty = False
            if current_price > position.highest_price:
                position.highest_price = current_price
                state_dirty = True
            if current_price < position.lowest_price or position.lowest_price == 0.0:
                position.lowest_price = current_price
                state_dirty = True

            trig = exit_triggers(self.cfg)
            fees_pct = trig['fees_pct']
            fee_adjusted_trigger = trig['trail_trigger_pct']

            if position.kind == "cta_trend":
                pos_atr = float((position.details or {}).get('atr', 0.0) or 0.0)
                pos_tf_cta = (position.details or {}).get('timeframe', getattr(self.cfg, 'CTA_TREND_INTERVAL', '4h'))
                rolling_atr = self._latest_cta_4h_atr(position.symbol, interval=pos_tf_cta)
                chand_atr = rolling_atr if (rolling_atr and rolling_atr > 0) else pos_atr
                cta_be_max = float(getattr(self.cfg, 'CTA_BREAK_EVEN_TRIGGER_PCT', 3.2) or 0.0)
                cta_be_mult = float(getattr(self.cfg, 'CTA_ADAPTIVE_BE_ATR_MULT', 1.8) or 0.0)
                if cta_be_max > 0 and pos_atr > 0 and position.entry_price > 0 and cta_be_mult > 0:
                    cta_be_min = float(getattr(self.cfg, 'CTA_MIN_BREAK_EVEN_PCT', 2.0) or 2.0)
                    atr_pct_pos = (pos_atr / position.entry_price) * 100.0
                    cta_be_trig = min(cta_be_max, max(cta_be_min, cta_be_mult * atr_pct_pos))
                else:
                    cta_be_trig = cta_be_max
                peak_or_curr = max(position.pnl_pct(current_price), position.mfe_pct())
                if cta_be_trig > 0 and getattr(self.cfg, 'ENABLE_BREAK_EVEN_STOP', True) and position.min_be_price == 0.0:
                    if peak_or_curr >= cta_be_trig:
                        slip_buf_pct = max(float(getattr(self.cfg, 'BREAK_EVEN_SLIPPAGE_BUFFER_PCT', 0.10)), 0.15)
                        if position.is_short:
                            max_be = position.entry_price * (1 - ((fees_pct + slip_buf_pct) / 100.0))
                            if max_be < position.stop_loss:
                                position.min_be_price = max_be
                                position.stop_loss = max_be
                                state_dirty = True
                                log.info(f"[CTA BREAK-EVEN] {position.symbol} (SHORT) locked profit floor at {max_be:.6f} (trig={cta_be_trig:.2f}%)")
                        else:
                            min_be = position.entry_price * (1 + ((fees_pct + slip_buf_pct) / 100.0))
                            if min_be > position.stop_loss:
                                position.min_be_price = min_be
                                position.stop_loss = min_be
                                state_dirty = True
                                log.info(f"[CTA BREAK-EVEN] {position.symbol} (LONG) locked profit floor at {min_be:.6f} (trig={cta_be_trig:.2f}%)")
                chand_mult = float(getattr(self.cfg, 'CTA_CHANDELIER_ATR_MULT', 3.5) or 3.5)
                if chand_atr > 0 and peak_or_curr >= 2.0:
                    if position.is_short:
                        cand_sl = position.lowest_price + chand_mult * chand_atr
                        if cand_sl < position.stop_loss * 0.9965:
                            position.stop_loss = cand_sl
                            state_dirty = True
                            log.info(f"[CTA CHANDELIER] {position.symbol} (SHORT) tightened SL to {cand_sl:.6f}")
                    else:
                        cand_sl = position.highest_price - chand_mult * chand_atr
                        if cand_sl > position.stop_loss * 1.0035:
                            position.stop_loss = cand_sl
                            state_dirty = True
                            log.info(f"[CTA CHANDELIER] {position.symbol} (LONG) raised SL to {cand_sl:.6f}")
            elif getattr(self.cfg, 'ENABLE_BREAK_EVEN_STOP', True) and position.min_be_price == 0.0:
                if max(position.pnl_pct(current_price), position.mfe_pct()) >= trig['be_trigger_pct']:
                    slip_buf_pct = float(getattr(self.cfg, 'BREAK_EVEN_SLIPPAGE_BUFFER_PCT', 0.10))
                    if position.is_short:
                        max_be = position.entry_price * (1 - ((fees_pct + slip_buf_pct) / 100.0))
                        if max_be < position.stop_loss:
                            position.min_be_price = max_be
                            position.stop_loss = max_be
                            state_dirty = True
                            log.info(f"[BREAK-EVEN] {position.symbol} (SHORT) lowered SL to fee+slippage break-even {max_be:.6f}")
                    else:
                        min_be = position.entry_price * (1 + ((fees_pct + slip_buf_pct) / 100.0))
                        if min_be > position.stop_loss:
                            position.min_be_price = min_be
                            position.stop_loss = min_be
                            state_dirty = True
                            log.info(f"[BREAK-EVEN] {position.symbol} raised SL to fee+slippage break-even {min_be:.6f}")

            if state_dirty:
                self._save_positions()

            # Read position fields under lock for evaluation
            sl = position.stop_loss
            tp = position.take_profit
            highest = position.highest_price
            lowest = position.lowest_price
            is_short = position.is_short
            trailing = position.trailing
            trailing_offset = position.trailing_offset
            entry_price = position.entry_price
            kind = position.kind
            open_time = position.open_time
            symbol = position.symbol
            pos_tf = (position.details or {}).get('timeframe', getattr(self.cfg, 'SCANNER_INTERVAL', '15m'))
            pos_atr_live = float((position.details or {}).get('atr', 0.0) or 0.0)
            is_fut_mode = str(getattr(self.cfg, 'TRADING_MARKET', 'spot') or 'spot').lower() == 'futures'
            # On Futures, adapt trailing offset upward for higher-ATR coins (0.75x ATR capped at 1.8%) so routine hourly
            # noise doesn't chop winners before TP, while preserving exact configured offset on Spot or unit tests w/o ATR.
            if is_fut_mode and pos_atr_live > 0 and entry_price > 0:
                atr_pct_trail = (pos_atr_live / entry_price) * 100.0
                eff_trailing_offset = max(trailing_offset, min(1.8, 0.75 * atr_pct_trail))
            else:
                eff_trailing_offset = trailing_offset

        if is_short:
            # SHORT 1. Take Profit (price dropped to or below TP)
            if current_price <= tp:
                return "TAKE_PROFIT"

            # SHORT 2. Stop Loss (price rose to or above SL)
            if current_price >= sl:
                return "STOP_LOSS"

            # SHORT 3. Trailing Stop
            if trailing and lowest > 0:
                rise_pct = ((current_price - lowest) / lowest) * 100.0
                peak_profit_pct = ((entry_price - lowest) / entry_price) * 100.0 if entry_price > 0 else 0.0
                if peak_profit_pct >= fee_adjusted_trigger and rise_pct >= eff_trailing_offset:
                    return "TRAILING_STOP"

            # SHORT 3b. Mean-reversion profit-take when price drops back to/below EMA21
            if kind == "scanner" and getattr(self.cfg, 'STRATEGY_MODE', 'capitulation') == 'capitulation':
                hold_sec = time.time() - open_time
                decay_sec = 7200 if pos_tf == '1h' else 2700
                min_ema_profit_pct = 0.55 if hold_sec >= decay_sec else 1.2
                if entry_price > 0 and ((entry_price - current_price) / entry_price) * 100.0 >= min_ema_profit_pct:
                    if self._closed_at_or_below_ema21(symbol, interval=pos_tf):
                        log.info(f"[EMA21 REVERSION TP] {symbol} (SHORT) reclaimed EMA21 downward in profit (>= {min_ema_profit_pct:.2f}%) -> closing")
                        return "TAKE_PROFIT"

            # SHORT 4. Trend invalidation / max-hold exit
            if kind == "scanner":
                max_hold = getattr(self.cfg, 'MAX_SCANNER_HOLD_HOURS', 8) * 3600
                hold_time = time.time() - open_time
                if hold_time > max_hold * 2:
                    log.info(f"[HOLD TIMEOUT] {symbol} (SHORT) exceeded hard hold limit ({hold_time / 3600:.1f}h > {max_hold * 2 / 3600:.0f}h) -> closing")
                    return "MAX_HOLD_TIMEOUT"
                if hold_time > max_hold and self._closed_above_ema21(symbol, interval=pos_tf):
                    log.info(f"[TREND INVALIDATED] {symbol} (SHORT) held >{max_hold / 3600:.0f}h and last closed {pos_tf} candle is above EMA21 -> closing")
                    return "TREND_INVALIDATED"

            # SHORT 4b. Multi-day CTA Trend stagnation cut (20h dud) & forecast flip check (after 24h hold)
            if kind == "cta_trend":
                hold_sec_cta = time.time() - open_time
                stag_h = float(getattr(self.cfg, 'CTA_STAGNATION_HOURS', 20.0) or 0.0)
                if stag_h > 0 and hold_sec_cta >= stag_h * 3600.0:
                    max_mfe = float(getattr(self.cfg, 'CTA_STAGNATION_MAX_MFE_PCT', 1.8) or 1.8)
                    stag_loss = float(getattr(self.cfg, 'CTA_STAGNATION_LOSS_PCT', 1.5) or 1.5)
                    mfe_now = ((entry_price - lowest) / entry_price * 100.0) if entry_price > 0 else 0.0
                    cur_pnl = ((entry_price - current_price) / entry_price * 100.0) if entry_price > 0 else 0.0
                    if mfe_now < max_mfe and cur_pnl <= -stag_loss:
                        log.info(f"[CTA STAGNATION CUT] {symbol} (SHORT) held {hold_sec_cta / 3600:.1f}h with MFE={mfe_now:.2f}% and PnL={cur_pnl:+.2f}% -> cutting early")
                        return "TREND_INVALIDATED"
                if hold_sec_cta >= 86400 and self._cta_trend_flipped(symbol, is_short=True, interval=pos_tf):
                    log.info(f"[CTA TREND FLIP] {symbol} (SHORT) 4h multi-speed forecast turned positive -> closing")
                    return "TREND_INVALIDATED"

            return "HOLD"

        # 1. Take Profit
        if current_price >= tp:
            return "TAKE_PROFIT"

        # 2. Stop Loss
        if current_price <= sl:
            return "STOP_LOSS"

        # 3. Trailing Stop
        if trailing:
            drop_pct = ((highest - current_price) / highest) * 100.0
            peak_profit_pct = ((highest - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0

            if peak_profit_pct >= fee_adjusted_trigger and drop_pct >= eff_trailing_offset:
                return "TRAILING_STOP"

        # 3b. Mean-reversion profit-take when price reclaims EMA21 (time-decaying threshold: +1.2% early -> +0.55% after 45m/2h)
        if kind == "scanner" and getattr(self.cfg, 'STRATEGY_MODE', 'capitulation') == 'capitulation':
            hold_sec = time.time() - open_time
            decay_sec = 7200 if pos_tf == '1h' else 2700
            min_ema_profit_pct = 0.55 if hold_sec >= decay_sec else 1.2
            if entry_price > 0 and ((current_price - entry_price) / entry_price) * 100.0 >= min_ema_profit_pct:
                if self._closed_above_ema21(symbol, interval=pos_tf):
                    log.info(f"[EMA21 REVERSION TP] {symbol} reclaimed EMA21 in profit (>= {min_ema_profit_pct:.2f}%) -> closing")
                    return "TAKE_PROFIT"

        # 4. Trend invalidation / max-hold exit (scanner positions only)
        if kind == "scanner":
            max_hold = getattr(self.cfg, 'MAX_SCANNER_HOLD_HOURS', 8) * 3600
            hold_time = time.time() - open_time

            # Hard cap: close at 2x max_hold (16h) no matter what
            if hold_time > max_hold * 2:
                log.info(f"[HOLD TIMEOUT] {symbol} exceeded hard hold limit ({hold_time / 3600:.1f}h > {max_hold * 2 / 3600:.0f}h) -> closing")
                return "MAX_HOLD_TIMEOUT"

            # After max_hold: close only if the last CLOSED candle finished below its EMA21
            if hold_time > max_hold and self._closed_below_ema21(symbol, interval=pos_tf):
                log.info(f"[TREND INVALIDATED] {symbol} held >{max_hold / 3600:.0f}h and last closed {pos_tf} candle is below EMA21 -> closing")
                return "TREND_INVALIDATED"

        # 4b. Multi-day CTA Trend stagnation cut (20h dud) & forecast flip check (after 24h hold)
        if kind == "cta_trend":
            hold_sec_cta = time.time() - open_time
            stag_h = float(getattr(self.cfg, 'CTA_STAGNATION_HOURS', 20.0) or 0.0)
            if stag_h > 0 and hold_sec_cta >= stag_h * 3600.0:
                max_mfe = float(getattr(self.cfg, 'CTA_STAGNATION_MAX_MFE_PCT', 1.8) or 1.8)
                stag_loss = float(getattr(self.cfg, 'CTA_STAGNATION_LOSS_PCT', 1.5) or 1.5)
                mfe_now = ((highest - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0
                cur_pnl = ((current_price - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0
                if mfe_now < max_mfe and cur_pnl <= -stag_loss:
                    log.info(f"[CTA STAGNATION CUT] {symbol} (LONG) held {hold_sec_cta / 3600:.1f}h with MFE={mfe_now:.2f}% and PnL={cur_pnl:+.2f}% -> cutting early")
                    return "TREND_INVALIDATED"
            if hold_sec_cta >= 86400 and self._cta_trend_flipped(symbol, is_short=False, interval=pos_tf):
                log.info(f"[CTA TREND FLIP] {symbol} (LONG) 4h multi-speed forecast turned negative -> closing")
                return "TREND_INVALIDATED"

        return "HOLD"

    def _latest_cta_4h_atr(self, symbol: str, interval: str = '4h') -> float:
        """Return rolling closed 4h Wilder ATR(14) cached per 4h bar window (0.0 if unavailable)."""
        if not self.exchange:
            return 0.0
        now_slot = int(time.time() // 14400)
        cached = self._cta_atr_cache.get(symbol)
        if cached and cached[0] == now_slot:
            return cached[1]
        try:
            tf = interval or getattr(self.cfg, 'CTA_TREND_INTERVAL', '4h')
            df = self.exchange.get_candles(symbol, interval=tf, limit=60)
            if df is None or len(df) < 20:
                return 0.0
            closed = df.iloc[:-1]
            c, h, l = closed['close'], closed['high'], closed['low']
            tr = (h - l).combine((h - c.shift()).abs(), max).combine((l - c.shift()).abs(), max)
            atr_val = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
            if atr_val > 0 and not math.isnan(atr_val):
                self._cta_atr_cache[symbol] = (now_slot, atr_val)
                return atr_val
        except Exception:
            pass
        return 0.0

    def _cta_trend_flipped(self, symbol: str, is_short: bool = False, interval: str = '4h') -> bool:
        """Return True if the closed 4h multi-speed EWMA forecast reversed against the CTA trend trade."""
        if not self.exchange:
            return False
        try:
            tf = interval or getattr(self.cfg, 'CTA_TREND_INTERVAL', '4h')
            df = self.exchange.get_candles(symbol, interval=tf, limit=500)
            if df is None or len(df) < 200:
                return False
            closed = df.iloc[:-1]
            c, h, l = closed['close'], closed['high'], closed['low']
            tr = (h - l).combine((h - c.shift()).abs(), max).combine((l - c.shift()).abs(), max)
            atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
            atr_last = float(atr.iloc[-1])
            if atr_last <= 0 or math.isnan(atr_last):
                return False
            fc = sum(
                w * float((c.ewm(span=fast, adjust=False).mean() - c.ewm(span=slow, adjust=False).mean()).iloc[-1]) / atr_last
                for fast, slow, w in cta_ewma_speeds(self.cfg)
            )
            return (fc > 0.15) if is_short else (fc < -0.15)
        except Exception:
            return False

    def _closed_above_ema21(self, symbol: str, interval: str = None) -> bool:
        """True if the last CLOSED candle closed at or above its EMA21."""
        if not self.exchange:
            return False
        try:
            span = int(getattr(self.cfg, 'EMA_SLOW', 21))
            tf = interval or getattr(self.cfg, 'SCANNER_INTERVAL', '15m')
            df = self.exchange.get_candles(symbol, interval=tf, limit=max(60, span * 3))
            closed = df.iloc[:-1]
            if len(closed) < span + 2:
                return False
            ema = closed['close'].ewm(span=span, adjust=False).mean().iloc[-1]
            return float(closed['close'].iloc[-1]) >= float(ema)
        except Exception:
            return False

    def _closed_at_or_below_ema21(self, symbol: str, interval: str = None) -> bool:
        """True if the last CLOSED candle closed at or below its EMA21 (single candle fetch for SHORT TP)."""
        if not self.exchange:
            return False
        try:
            span = int(getattr(self.cfg, 'EMA_SLOW', 21))
            tf = interval or getattr(self.cfg, 'SCANNER_INTERVAL', '15m')
            df = self.exchange.get_candles(symbol, interval=tf, limit=max(60, span * 3))
            closed = df.iloc[:-1]
            if len(closed) < span + 2:
                return False
            ema = closed['close'].ewm(span=span, adjust=False).mean().iloc[-1]
            return float(closed['close'].iloc[-1]) <= float(ema)
        except Exception:
            return False

    def _closed_below_ema21(self, symbol: str, interval: str = None) -> bool:
        """True if the last CLOSED candle closed below its EMA21. Any data problem -> False (hold)."""
        if not self.exchange:
            return False
        try:
            span = int(getattr(self.cfg, 'EMA_SLOW', 21))
            tf = interval or '15m'
            df = self.exchange.get_candles(symbol, interval=tf, limit=max(60, span * 3))
            closed = df.iloc[:-1]  # drop the still-forming candle
            if len(closed) < span + 2:
                return False
            ema = closed['close'].ewm(span=span, adjust=False).mean().iloc[-1]
            return float(closed['close'].iloc[-1]) < float(ema)
        except Exception as e:
            log.warning(f"[TREND CHECK] could not evaluate EMA{getattr(self.cfg, 'EMA_SLOW', 21)} for {symbol}: {e}")
            return False

    def persist_positions(self) -> bool:
        """Public wrapper: write positions.json (call after mutating Position.details)."""
        with self._lock:
            return self._save_positions()

    def reset_circuit_breaker(self, new_baseline: Optional[float] = None) -> bool:
        """Reset peak & daily equity baselines, clear active halt & peak-DD latch, and clear consecutive-loss pause."""
        with self._lock:
            self._halted = False
            self._peak_halted = False
            self._last_halt_reason = ""
            self._consecutive_losses = 0
            self._loss_halt_until = 0.0
            self._daily_start_bal = float(new_baseline) if (new_baseline and new_baseline > 0) else None
            self._peak_balance = float(new_baseline) if (new_baseline and new_baseline > 0) else None
            self._last_checked_balance = self._daily_start_bal
            self._today = datetime.now(timezone.utc).date()
            return self._save_loss_state()

    def check_circuit_breaker(self, current_balance: float) -> bool:
        """Check daily loss and multi-day peak-equity drawdown circuit breakers.
        Pass total portfolio value, not just USDT cash. Daily loss latches for the rest of the UTC day;
        Peak equity drawdown persists across UTC rollovers & restarts until explicit reset_circuit_breaker().
        """
        with self._lock:
            if current_balance <= 0:
                log.warning(f"[CIRCUIT BREAKER] Ignoring non-positive portfolio balance ({current_balance})")
                return bool(self._halted or self._peak_halted)

            state_dirty = False
            today = datetime.now(timezone.utc).date()
            if today != self._today:
                self._today = today
                self._daily_start_bal = current_balance
                if not self._peak_halted:
                    self._halted = False
                    self._last_halt_reason = ""
                else:
                    self._halted = True
                state_dirty = True

            if self._daily_start_bal is None or self._daily_start_bal <= 0:
                self._daily_start_bal = current_balance
                state_dirty = True
            elif len(self._positions) == 0:
                # Adapt intraday baseline upward ONLY on genuine external capital deposits (>25% step-jump
                # beyond prior checked equity AND beyond daily_start_bal + today's realized profits).
                # Never double-count intraday trading gains onto _peak_balance!
                today_prefix = str(today)
                today_realized = sum(
                    float(t.get('net_pnl_usdt', t.get('pnl_usdt', 0.0)) or 0.0)
                    for t in self._trade_log
                    if str(t.get('timestamp', ''))[:10] == today_prefix
                )
                ref_bal = max(
                    self._daily_start_bal,
                    self._last_checked_balance or 0.0,
                    self._daily_start_bal + max(0.0, today_realized),
                )
                if current_balance > ref_bal * 1.25:
                    deposit_delta = current_balance - ref_bal
                    self._daily_start_bal += deposit_delta
                    if self._peak_balance and self._peak_balance > 0:
                        self._peak_balance = max(current_balance, self._peak_balance + deposit_delta)
                    state_dirty = True
                    log.info(
                        f"[CIRCUIT BREAKER] Detected capital deposit (+${deposit_delta:.2f}); "
                        f"updated daily baseline to ${self._daily_start_bal:.2f}"
                    )

            self._last_checked_balance = current_balance

            # Ratchet peak high-water mark ONLY when flat (realized equity) or initializing so transient
            # intra-trade floating MTM green spikes never permanently shrink our drawdown buffer.
            if self._peak_balance is None or self._peak_balance <= 0 or (len(self._positions) == 0 and current_balance > self._peak_balance):
                self._peak_balance = current_balance
                state_dirty = True

            # Once tripped on a given UTC day (or permanently on Peak DD), stay latched even on price rebounds
            if self._halted or self._peak_halted:
                self._halted = True
                if state_dirty:
                    self._save_loss_state()
                return True

            loss_pct = ((self._daily_start_bal - current_balance) / self._daily_start_bal) * 100.0
            max_loss = getattr(self.cfg, 'MAX_DAILY_LOSS', 6.0)
            if loss_pct >= max_loss:
                self._last_halt_reason = f"Daily loss {loss_pct:.2f}% >= {max_loss}%"
                log.error(f"[CIRCUIT BREAKER] {self._last_halt_reason}. HALTING.")
                self._halted = True
                self._save_loss_state()
                return True

            max_total_dd = float(getattr(self.cfg, 'MAX_TOTAL_DRAWDOWN_PCT', 0.0) or 0.0)
            if max_total_dd > 0 and self._peak_balance and self._peak_balance > 0:
                total_dd_pct = ((self._peak_balance - current_balance) / self._peak_balance) * 100.0
                if total_dd_pct >= max_total_dd:
                    self._last_halt_reason = (
                        f"Peak equity drawdown {total_dd_pct:.2f}% >= {max_total_dd}% "
                        f"(Peak=${self._peak_balance:.2f}, Current=${current_balance:.2f})"
                    )
                    log.error(f"[CIRCUIT BREAKER] {self._last_halt_reason}. HALTING.")
                    self._halted = True
                    self._peak_halted = True
                    self._save_loss_state()
                    return True

            if state_dirty:
                self._save_loss_state()  # F-19: Persist daily & peak balance across restarts

            return False

    @property
    def peak_balance(self) -> Optional[float]:
        return self._peak_balance

    @property
    def peak_halted(self) -> bool:
        return bool(self._peak_halted)

    @property
    def last_halt_reason(self) -> str:
        return self._last_halt_reason

    def get_expectancy_stats(self) -> dict:
        """Compute win rate, average win/loss, profit factor, and net expectancy per logical trade."""
        with self._lock:
            trades = list(self._trade_log)
        if not trades:
            return {
                'total_trades': 0, 'wins': 0, 'losses': 0, 'win_rate_pct': 0.0,
                'net_pnl_usdt': 0.0, 'avg_win_usdt': 0.0, 'avg_loss_usdt': 0.0,
                'expectancy_usdt': 0.0, 'profit_factor': 0.0,
            }
        # Group partial fills sharing the same trade_id so multi-slice exits count as 1 logical trade
        grouped_pnls: List[float] = []
        by_tid: Dict[str, int] = {}
        for t in trades:
            p = float(t.get('net_pnl_usdt', t.get('pnl_usdt', 0.0)) or 0.0)
            tid = t.get('trade_id')
            if tid:
                if tid in by_tid:
                    grouped_pnls[by_tid[tid]] += p
                else:
                    by_tid[tid] = len(grouped_pnls)
                    grouped_pnls.append(p)
            else:
                grouped_pnls.append(p)

        pnls = grouped_pnls
        total = len(pnls)
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        net_total = sum(pnls)
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        return {
            'total_trades': total,
            'wins': len(wins),
            'losses': len(losses),
            'win_rate_pct': round((len(wins) / total) * 100.0, 1),
            'net_pnl_usdt': round(net_total, 4),
            'avg_win_usdt': round(gross_win / len(wins), 4) if wins else 0.0,
            'avg_loss_usdt': round(-gross_loss / len(losses), 4) if losses else 0.0,
            'expectancy_usdt': round(net_total / total, 4),
            'profit_factor': round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0),
        }

    @staticmethod
    def _atomic_write_json(target_fn: str, payload, indent: Optional[int] = None) -> bool:
        tmp_fn = f"{target_fn}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp_fn, 'w', encoding='utf-8') as f:
                json.dump(payload, f, indent=indent)
            os.replace(tmp_fn, target_fn)
            return True
        finally:
            if os.path.exists(tmp_fn):
                try:
                    os.remove(tmp_fn)
                except OSError:
                    pass

    def _save_positions(self) -> bool:
        # F-30: Thread-safe atomic write under lock with safe details snapshot to prevent asdict race
        try:
            with self._lock:
                fn = getattr(self.cfg, 'POSITIONS_FILE', 'positions.json')
                data = {}
                for k, v in list(self._positions.items()):
                    # Snapshot pos.details safely before serialization (guards against external mutation races)
                    for attempt in range(3):
                        try:
                            snap = Position(
                                symbol=v.symbol,
                                entry_price=v.entry_price,
                                quantity=v.quantity,
                                stop_loss=v.stop_loss,
                                take_profit=v.take_profit,
                                trailing=v.trailing,
                                trailing_offset=v.trailing_offset,
                                highest_price=v.highest_price,
                                lowest_price=v.lowest_price,
                                kind=v.kind,
                                open_time=v.open_time,
                                entry_reason=v.entry_reason,
                                entry_score=v.entry_score,
                                min_be_price=v.min_be_price,
                                details=dict(v.details or {}),
                                side=v.side,
                            )
                            data[k] = asdict(snap)
                            break
                        except RuntimeError:
                            if attempt == 2:
                                raise
                return self._atomic_write_json(fn, data, indent=2)
        except Exception as e:
            log.error(f"Failed to save positions: {e}")
            return False

    def _load_positions(self):
        try:
            fn = getattr(self.cfg, 'POSITIONS_FILE', 'positions.json')
            if Path(fn).exists():
                with open(fn, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for k, v in data.items():
                        self._positions[k] = Position(**v)
        except Exception as e:
            log.error(f"Failed to load positions: {e}")

    def _save_loss_state(self) -> bool:
        # F-19: Persist daily start balance, peak equity, halt latch, peak_halted latch, and date. F-30: Atomic write.
        try:
            loss_fn = getattr(self.cfg, 'LOSS_STATE_FILE', 'loss_state.json')
            data = {
                'losses': self._consecutive_losses,
                'halt_until': self._loss_halt_until,
                'daily_start_bal': self._daily_start_bal,
                'peak_bal': self._peak_balance,
                'today': str(self._today),
                'halted': bool(self._halted or self._peak_halted),
                'peak_halted': bool(self._peak_halted),
                'halt_reason': str(self._last_halt_reason or ''),
                'applied_fill_ids': list(self._applied_loss_fill_ids[-200:]),
            }
            return self._atomic_write_json(loss_fn, data)
        except Exception as e:
            log.error(f"Failed to save loss state: {e}")
            return False

    def _load_loss_state(self):
        try:
            loss_fn = getattr(self.cfg, 'LOSS_STATE_FILE', 'loss_state.json')
            if Path(loss_fn).exists():
                with open(loss_fn, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self._consecutive_losses = data.get('losses', 0)
                    self._loss_halt_until = data.get('halt_until', 0)
                    applied = data.get('applied_fill_ids') or []
                    self._applied_loss_fill_ids = [str(x) for x in applied if x][-200:]
                    peak_bal = data.get('peak_bal')
                    if peak_bal is not None and float(peak_bal) > 0:
                        self._peak_balance = float(peak_bal)
                    saved_halted = bool(data.get('halted', False))
                    saved_reason = str(data.get('halt_reason', '') or '')
                    saved_peak_halted = bool(
                        data.get('peak_halted', False)
                        or (saved_halted and 'peak equity drawdown' in saved_reason.lower())
                    )
                    # F-19: Restore daily start balance and same-day halt latch if still same UTC day;
                    # ALWAYS restore peak_halted latch across UTC rollovers & restarts until --reset-breaker!
                    saved_today = data.get('today', '')
                    utc_today = datetime.now(timezone.utc).date()
                    if saved_today == str(utc_today):
                        self._daily_start_bal = data.get('daily_start_bal')
                        self._today = utc_today
                        self._halted = saved_halted or saved_peak_halted
                        self._peak_halted = saved_peak_halted
                        self._last_halt_reason = saved_reason
                    elif saved_peak_halted:
                        self._halted = True
                        self._peak_halted = True
                        self._last_halt_reason = saved_reason or 'Peak equity drawdown limit reached'
        except Exception as e:
            log.error(f"Failed to load loss state: {e}")

    def _save_trade_log(self) -> bool:
        # F-30: Thread-safe atomic write
        try:
            fn = getattr(self.cfg, 'TRADE_LOG_FILE', 'trade_log.json')
            return self._atomic_write_json(fn, self._trade_log, indent=2)
        except Exception as e:
            log.error(f"Failed to save trade log: {e}")
            return False

    def _load_trade_log(self):
        try:
            fn = getattr(self.cfg, 'TRADE_LOG_FILE', 'trade_log.json')
            if Path(fn).exists():
                with open(fn, 'r') as f:
                    self._trade_log = json.load(f)
        except Exception as e:
            log.error(f"Failed to load trade log: {e}")

    def _log_trade(self, pos: Position, exit_price: float, reason: str, fill_id: str = None) -> bool:
        pnl_pct = pos.pnl_pct(exit_price)
        pnl_usdt = pos.pnl_usdt(exit_price)
        hold_duration = int(time.time() - pos.open_time)

        # Ensure fast exchange OCO fills between 30s polls still record exit excursion in MFE/MAE
        if exit_price > 0:
            if exit_price > pos.highest_price:
                pos.highest_price = exit_price
            if pos.lowest_price <= 0 or exit_price < pos.lowest_price:
                pos.lowest_price = exit_price

        # F-22: Use Position methods instead of inline calc
        mfe = round(pos.mfe_pct(), 2)
        mae = round(pos.mae_pct(), 2)

        # F-23: Fee estimate uses both entry and exit values (+ realized Futures funding when present)
        dt = pos.details or {}
        funding_usdt = round(float(dt.get('funding_usdt', 0.0) or 0.0), 4)
        fees_pct = getattr(self.cfg, 'ROUND_TRIP_FEE_PCT', 0.2)
        entry_val = pos.entry_price * pos.quantity
        exit_val = exit_price * pos.quantity
        est_fee_usdt = round((entry_val + exit_val) * (fees_pct / 200.0), 4)
        prev_part_qty = float(dt.get('partial_sold_qty', 0.0) or 0.0)
        tot_orig_val = pos.entry_price * (pos.quantity + prev_part_qty)
        fund_pct_adj = (funding_usdt / tot_orig_val * 100.0) if tot_orig_val > 0 else 0.0
        net_pnl_pct = pnl_pct - fees_pct + fund_pct_adj
        net_pnl_usdt = pnl_usdt - est_fee_usdt + funding_usdt

        raw_score = dt.get('raw_score', pos.entry_score)
        pump_penalty = dt.get('pump_penalty', 0.0)

        pos_lev = max(1, int(dt.get('leverage', 1) or 1))
        pos_atr = float(dt.get('atr', 0.0) or 0.0)
        entry = {
            # F-32: Use timezone-aware UTC datetime
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'trade_id': f"{pos.symbol}:{int(round(pos.open_time * 1000))}",
            'symbol': pos.symbol,
            'side': pos.side,
            'kind': pos.kind,
            'timeframe': dt.get('timeframe', getattr(self.cfg, 'SCANNER_INTERVAL', '15m')),
            'leverage': pos_lev,
            'is_aplus': bool(dt.get('is_aplus', False)),
            'be_armed': bool(pos.min_be_price > 0),
            'entry_price': pos.entry_price,
            'exit_price': exit_price,
            'quantity': pos.quantity,
            'margin_usdt': round(entry_val / pos_lev, 4) if entry_val > 0 else 0.0,
            'pnl_pct': round(pnl_pct, 4),          # GROSS (price move only)
            'pnl_usdt': round(pnl_usdt, 4),        # GROSS
            'net_pnl_pct': round(net_pnl_pct, 4),  # after estimated round-trip fees + funding (1x price basis)
            'roe_pct': round(net_pnl_pct * pos_lev, 4),  # leveraged Return on Margin %
            'net_pnl_usdt': round(net_pnl_usdt, 4),
            'funding_usdt': funding_usdt,
            'mfe_pct': mfe,
            'mae_pct': mae,
            'atr_pct': round((pos_atr / pos.entry_price) * 100.0, 3) if pos.entry_price > 0 else 0.0,
            'raw_score': raw_score,
            'pump_penalty': pump_penalty,
            'final_score': pos.entry_score,
            'ema_score': dt.get('ema_score', 0),
            'rsi_score': dt.get('rsi_score', 0),
            'vol_score': dt.get('vol_score', 0),
            'breakout_score': dt.get('breakout_score', 0),
            'ob_score': dt.get('ob_score', 0),
            'rsi': dt.get('rsi', 0),
            'volume_ratio': dt.get('volume_ratio', 0),
            'breakout_atr_ratio': dt.get('breakout_atr_ratio', 0),
            'bid_ask_ratio': dt.get('bid_ask_ratio', 0),
            'est_fees_usdt': est_fee_usdt,
            'reason': reason,
            'hold_duration_sec': hold_duration,
            'entry_reason': pos.entry_reason
        }
        if fill_id:
            entry['fill_id'] = fill_id
        self._trade_log.append(entry)
        if not self._save_trade_log():
            self._trade_log.pop()
            return False

        log.info(f"[TRADE LOGGED] {pos.symbol} | Exit: {exit_price:.6f} | PnL: {pnl_pct:+.2f}% gross / {net_pnl_pct:+.2f}% net (${net_pnl_usdt:+.4f}) | Final Score: {pos.entry_score:.0f} (Raw: {raw_score:.0f}, Pen: {pump_penalty:.0f}) | MFE: {mfe:+.2f}% | MAE: {mae:+.2f}% | Reason: {reason}")
        return True

    def record_external_trade(
        self,
        symbol: str,
        entry_price: float,
        exit_price: float,
        quantity: float,
        reason: str,
        kind: str = 'dyn3t',
        timeframe: str = '14d',
        open_time: float = None,
        entry_reason: str = '',
        fill_id: str = None,
    ) -> bool:
        """Record a closed Spot sub-engine trade (e.g. DYN3T) into trade_log.json without altering CTA+ consecutive-loss streaks."""
        if entry_price <= 0 or exit_price <= 0 or quantity <= 0:
            return False
        with self._lock:
            if fill_id and any(
                t.get('fill_id') == fill_id and t.get('symbol') == symbol
                for t in self._trade_log
            ):
                return True
            pos = Position(
                symbol=symbol,
                entry_price=float(entry_price),
                quantity=float(quantity),
                stop_loss=0.0,
                take_profit=0.0,
                trailing=False,
                trailing_offset=0.0,
                highest_price=max(float(entry_price), float(exit_price)),
                lowest_price=min(float(entry_price), float(exit_price)),
                kind=kind,
                open_time=float(open_time if open_time is not None else time.time()),
                entry_reason=entry_reason or f"{kind} rotation",
                entry_score=0.0,
                details={'timeframe': timeframe, 'leverage': 1},
                side='LONG',
            )
            return self._log_trade(pos, float(exit_price), reason, fill_id=fill_id)
