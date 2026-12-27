"""Unit tests for Spot critical safety, deadlock, sizing, circuit-breaker, OCO, and parity fixes."""
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Ensure optional stubs exist if run standalone
sys.modules.setdefault("chart_logger", types.SimpleNamespace(save_trade_chart=lambda *a, **k: None))

import numpy as np
import pandas as pd
import bot as bot_mod
import config as real_cfg
from risk_manager import RiskManager, Position
from scanner import MarketScanner, ScanResult


def make_cfg(**over):
    ns = types.SimpleNamespace(**{k: v for k, v in vars(real_cfg).items() if not k.startswith("_")})
    # Default to clean Spot mode for these tests unless overridden
    ns.TRADING_MARKET = "spot"
    ns.IS_FUTURES = False
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def make_scan_result(
    symbol="SOLUSDT",
    score=88.0,
    close_price=100.0,
    atr=2.0,
    candidate_type="standard",
    timeframe="15m",
    side="LONG",
    is_aplus=False,
    rs_30d=0.0,
):
    return ScanResult(
        symbol=symbol,
        score=score,
        raw_score=score,
        pump_penalty=0.0,
        reason=f"Test {candidate_type}",
        close_price=close_price,
        rsi=22.0 if candidate_type == "standard" else 62.0,
        volume_ratio=2.5,
        pct_change_24h=-4.0 if candidate_type == "standard" else 5.0,
        atr=atr,
        breakout_atr_ratio=2.0,
        bid_ask_ratio=1.5,
        last_closed_time=int(time.time()) - 30,
        rs_30d=rs_30d,
        candidate_type=candidate_type,
        timeframe=timeframe,
        side=side,
        is_aplus=is_aplus,
    )


class FakeNotifier:
    def __init__(self):
        self.opened = []
        self.closed = []
        self.alerts = []

    def trade_opened(self, *a, **k):
        self.opened.append((a, k))

    def trade_closed(self, *a, **k):
        self.closed.append((a, k))

    def alert(self, msg):
        self.alerts.append(msg)
        return True


class BaseTempTest(unittest.TestCase):
    def setUp(self):
        self._old_cwd = os.getcwd()
        self.tmp = tempfile.mkdtemp()
        os.chdir(self.tmp)

    def tearDown(self):
        os.chdir(self._old_cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _cfg(self, **over):
        base = {
            "POSITIONS_FILE": os.path.join(self.tmp, "positions.json"),
            "TRADE_LOG_FILE": os.path.join(self.tmp, "trade_log.json"),
            "LOSS_STATE_FILE": os.path.join(self.tmp, "loss_state.json"),
            "SCANNER_STATE_FILE": os.path.join(self.tmp, "scanner_state.json"),
            "SCAN_LOG_FILE": os.path.join(self.tmp, "scan_history.jsonl"),
        }
        base.update(over)
        return make_cfg(**base)


class TestC3SpotDeadlocks(BaseTempTest):
    """[C-3] Verify all 4 Spot trade-slot deadlock paths are cleanly eliminated."""

    def test_c3a_close_position_zero_and_dust_balance_clears_after_2_checks_and_reconciles_external_sell(self):
        cfg = self._cfg(USE_EXCHANGE_OCO=True)
        rm = RiskManager(cfg)
        nt = FakeNotifier()

        # Case 1: 0 balance with NO external sell fill -> check 1/2 defers & alerts, check 2/2 force-clears + alerts
        state = {"free": 0.0, "total": 0.0, "last_fill": None}
        ex = types.SimpleNamespace(
            is_futures=False,
            get_asset_balance_fresh=lambda s: state["free"],
            get_asset_total=lambda s: state["total"],
            is_sellable_qty=lambda s, q, px=0.0: q >= 0.01 and (px <= 0 or q * px >= 5.0),
            get_last_sell_fill=lambda s, since_ms: state["last_fill"],
            market_sell=lambda s, q, **k: self.fail("must never market_sell on zero/dust balance"),
            get_candles=lambda *a, **k: None,
        )
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, nt)
            pos = rm.open_position("SOLUSDT", 100.0, 1.0, kind="scanner", atr_value=2.0)
            eng.sync_active_symbols()

            # Check 1/2: defers, persists _zero_bal_checks=1, keeps position
            eng._close_position("SOLUSDT", pos, 95.0, "STOP_LOSS")
            self.assertTrue(rm.has_position("SOLUSDT"))
            self.assertEqual(rm.get_position("SOLUSDT").details.get("_zero_bal_checks"), 1)
            self.assertGreaterEqual(len(nt.alerts), 1)

            # Check 2/2: force-clears ghost slot & sends Telegram alert
            eng._close_position("SOLUSDT", rm.get_position("SOLUSDT"), 95.0, "STOP_LOSS")
            self.assertFalse(rm.has_position("SOLUSDT"))
            self.assertNotIn("SOLUSDT", eng._active_symbols)
            self.assertTrue(any("force-cleared ghost position" in a for a in nt.alerts))

        # Case 2: 0-BNB residual dust (0.0004 SOL > 0, unsellable) with NO fill -> clears after 2 checks (no infinite loop!)
        nt2 = FakeNotifier()
        state.update({"free": 0.0004, "total": 0.0004, "last_fill": None})
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng2 = bot_mod.ScannerEngine(ex, rm, nt2)
            pos2 = rm.open_position("ETHUSDT", 2000.0, 0.1, kind="scanner", atr_value=20.0)
            eng2.sync_active_symbols()

            eng2._close_position("ETHUSDT", pos2, 1950.0, "STOP_LOSS")
            self.assertTrue(rm.has_position("ETHUSDT"))
            eng2._close_position("ETHUSDT", rm.get_position("ETHUSDT"), 1950.0, "STOP_LOSS")
            self.assertFalse(rm.has_position("ETHUSDT"))
            self.assertTrue(any("unsellable dust" in a for a in nt2.alerts))

        # Case 3: Unsellable dust after an external manual sell -> get_last_sell_fill reconciles exact PnL immediately!
        nt3 = FakeNotifier()
        state.update({
            "free": 0.0003,
            "total": 0.0003,
            "last_fill": {"price": 106.0, "qty": 1.0, "type": "MARKET", "order_id": 501, "time": time.time()},
        })
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng3 = bot_mod.ScannerEngine(ex, rm, nt3)
            pos3 = rm.open_position("AVAXUSDT", 100.0, 1.0, kind="scanner", atr_value=2.0)
            eng3.sync_active_symbols()
            eng3._close_position("AVAXUSDT", pos3, 105.0, "TRAILING_STOP")
            self.assertFalse(rm.has_position("AVAXUSDT"))
            self.assertEqual(len(nt3.closed), 1)
            with open(cfg.TRADE_LOG_FILE, "r", encoding="utf-8") as f:
                trades = json.load(f)
            self.assertEqual(trades[-1]["reason"], "EXTERNAL_SELL")
            self.assertAlmostEqual(trades[-1]["exit_price"], 106.0, places=4)

        # Case 4: Free balance is 0, but total balance IS sellable (coins locked in an open order) -> NEVER clears!
        nt4 = FakeNotifier()
        state.update({"free": 0.0, "total": 1.0, "last_fill": None})
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng4 = bot_mod.ScannerEngine(ex, rm, nt4)
            pos4 = rm.open_position("LINKUSDT", 100.0, 1.0, kind="scanner", atr_value=2.0)
            eng4._close_position("LINKUSDT", pos4, 95.0, "STOP_LOSS")
            eng4._close_position("LINKUSDT", pos4, 95.0, "STOP_LOSS")
            eng4._close_position("LINKUSDT", pos4, 95.0, "STOP_LOSS")
            self.assertTrue(rm.has_position("LINKUSDT"))

    def test_c3b_sync_oco_stop_clears_unsellable_spot_dust_instead_of_looping(self):
        cfg = self._cfg(USE_EXCHANGE_OCO=True)
        rm = RiskManager(cfg)
        nt = FakeNotifier()
        oco_calls = []
        ex = types.SimpleNamespace(
            is_futures=False,
            get_asset_balance_fresh=lambda s: 0.0005,  # > 0 residual 0-BNB Spot dust!
            get_asset_total=lambda s: 0.0005,
            is_sellable_qty=lambda s, q, px=0.0: q >= 0.01 and (px <= 0 or q * px >= 5.0),
            get_open_orders_strict=lambda s: [],
            get_last_sell_fill=lambda s, since_ms: None,
            create_oco_sell=lambda *a, **k: oco_calls.append(a) or {"orderListId": 1},
        )
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, nt)
            pos = rm.open_position("ADAUSDT", 1.0, 50.0, kind="scanner", atr_value=0.02)
            pos.details["oco_needs_sync"] = True
            rm.persist_positions()

            eng._sync_oco_stop("ADAUSDT", pos, 1.01)
            self.assertTrue(rm.has_position("ADAUSDT"))
            self.assertEqual(len(oco_calls), 0)

            eng._sync_oco_stop("ADAUSDT", rm.get_position("ADAUSDT"), 1.01)
            self.assertFalse(rm.has_position("ADAUSDT"))
            self.assertEqual(len(oco_calls), 0)
            self.assertTrue(any("unsellable dust" in a for a in nt.alerts))

    def test_c3c_finalize_sell_order_clamps_remainder_against_actual_remaining_balance(self):
        cfg = self._cfg(USE_EXCHANGE_OCO=True)
        rm = RiskManager(cfg)
        nt = FakeNotifier()

        # Position thinks qty=1.0, but only 0.6 was actually held (0.4 externally sold / fee drift).
        # Selling 0.6 leaves 0.0001 dust on Binance -> must FINALIZE close, NOT partial_close_position(0.4)!
        actual_bal = {"total": 0.0001}
        ex = types.SimpleNamespace(
            is_futures=False,
            get_asset_total=lambda s: actual_bal["total"],
            is_sellable_qty=lambda s, q, px=0.0: q >= 0.01 and (px <= 0 or q * px >= 5.0),
            avg_fill_price=lambda o: 102.0,
            get_candles=lambda *a, **k: None,
        )
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, nt)
            pos = rm.open_position("SOLUSDT", 100.0, 1.0, kind="scanner", atr_value=2.0)
            order = {"orderId": 42, "clientOrderId": "sell-1", "status": "FILLED", "executedQty": "0.6"}
            eng._finalize_sell_order("SOLUSDT", pos, order, 0.6, 102.0, "TAKE_PROFIT")
            self.assertFalse(rm.has_position("SOLUSDT"))
            self.assertEqual(len(nt.closed), 1)
            with open(cfg.TRADE_LOG_FILE, "r", encoding="utf-8") as f:
                trades = json.load(f)
            self.assertEqual(trades[-1]["reason"], "TAKE_PROFIT")
            self.assertAlmostEqual(trades[-1]["quantity"], 0.6, places=6)

        # Genuine partial fill where actual remaining balance (0.4) IS still sellable -> retains 0.4 cleanly!
        actual_bal["total"] = 0.4
        nt2 = FakeNotifier()
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng2 = bot_mod.ScannerEngine(ex, rm, nt2)
            pos2 = rm.open_position("ETHUSDT", 100.0, 1.0, kind="scanner", atr_value=2.0)
            order2 = {"orderId": 43, "clientOrderId": "sell-2", "status": "EXPIRED", "executedQty": "0.6"}
            eng2._finalize_sell_order("ETHUSDT", pos2, order2, 0.6, 102.0, "STOP_LOSS")
            self.assertTrue(rm.has_position("ETHUSDT"))
            self.assertAlmostEqual(rm.get_position("ETHUSDT").quantity, 0.4, places=6)

    def test_c3d_spot_dynamic_post_sl_notional_floor(self):
        # 1. On $10 minNotional Spot pair with 12% CTA SL + 0.8% OCO offset:
        # safe_min_notional = 10 / (1 - 0.12 - 0.008 - 0.01) = $11.60 -> $11.00 cap MUST be rejected!
        cfg_10 = self._cfg(
            MAX_TRADE_USDT=11.0,
            USE_RISK_BASED_SIZING=False,
            MAX_TOTAL_OPEN_RISK_PCT=0.0,
            CTA_MAX_STOP_LOSS_PCT=12.0,
            OCO_STOP_LIMIT_OFFSET_PCT=0.8,
            MIN_NOTIONAL_USDT=11.0,
        )
        rm_10 = RiskManager(cfg_10)
        buys = []
        ex_10 = types.SimpleNamespace(
            is_futures=False,
            get_usdt_balance=lambda: 100.0,
            get_min_notional=lambda s: 10.0,
            market_buy=lambda s, usdt_amount=0.0, **k: buys.append(usdt_amount) or {
                "status": "FILLED", "executedQty": "1.0", "cummulativeQuoteQty": str(usdt_amount),
            },
            avg_fill_price=lambda o: 10.0,
            net_executed_qty=lambda o, s: 1.0,
            create_oco_sell=lambda *a, **k: {"orderListId": 1},
            get_candles=lambda *a, **k: None,
        )
        with mock.patch.object(bot_mod, "cfg", cfg_10):
            eng_10 = bot_mod.ScannerEngine(ex_10, rm_10, FakeNotifier())
            sig_cta = make_scan_result("SOLUSDT", close_price=10.0, atr=0.35, candidate_type="cta_trend", timeframe="4h")
            self.assertFalse(eng_10._execute_entry(sig_cta))
            self.assertEqual(buys, [])

            # With $12.00 cap (>= $11.60 safe floor), entry succeeds and post-SL ($12 * 0.872 = $10.46 > $10) is safe!
            cfg_10.MAX_TRADE_USDT = 12.0
            self.assertTrue(eng_10._execute_entry(sig_cta))
            self.assertAlmostEqual(buys[-1], 12.0, places=2)

        # 2. On $5 minNotional Spot pair (fallback _get_min_notional) with $60 account, 3 slots, 1.8% risk:
        # risk_sized = ($60 * 1.8%) / 12.3% = $8.78 >= $5.80 safe floor -> PASSES (previously blocked by hardcoded $11)!
        cfg_5 = self._cfg(
            MAX_TRADE_USDT=0.0,
            MAX_OPEN_TRADES=3,
            USE_RISK_BASED_SIZING=True,
            CTA_RISK_PER_TRADE_PCT=1.8,
            MAX_TOTAL_OPEN_RISK_PCT=5.5,
            CTA_MAX_STOP_LOSS_PCT=12.0,
            OCO_STOP_LIMIT_OFFSET_PCT=0.8,
            MIN_NOTIONAL_USDT=11.0,
        )
        rm_5 = RiskManager(cfg_5)
        buys_5 = []
        ex_5 = types.SimpleNamespace(
            is_futures=False,
            get_usdt_balance=lambda: 60.0,
            _get_min_notional=lambda s: 5.0,
            market_buy=lambda s, usdt_amount=0.0, **k: buys_5.append(usdt_amount) or {
                "status": "FILLED", "executedQty": "0.878", "cummulativeQuoteQty": str(usdt_amount),
            },
            avg_fill_price=lambda o: 10.0,
            net_executed_qty=lambda o, s: 0.878,
            create_oco_sell=lambda *a, **k: {"orderListId": 2},
            get_candles=lambda *a, **k: None,
        )
        with mock.patch.object(bot_mod, "cfg", cfg_5):
            eng_5 = bot_mod.ScannerEngine(ex_5, rm_5, FakeNotifier())
            sig_cta2 = make_scan_result("AVAXUSDT", close_price=10.0, atr=0.40, candidate_type="cta_trend", timeframe="4h")
            self.assertTrue(eng_5._execute_entry(sig_cta2))
            self.assertEqual(len(buys_5), 1)
            self.assertGreater(buys_5[0], 5.80)
            self.assertLess(buys_5[0], 11.0)


class TestC4PendingBuysBeforeCircuitBreaker(BaseTempTest):
    """[C-4] Reconcile pending_buys BEFORE Spot equity valuation & circuit breaker."""

    def test_c4_filled_pending_buy_reconciled_before_breaker_prevents_false_wipe_halt(self):
        cfg = self._cfg(MAX_DAILY_LOSS=6.0, MAX_TOTAL_DRAWDOWN_PCT=12.0, USE_EXCHANGE_OCO=False)
        rm = RiskManager(cfg)
        # Baseline equity before crash/restart was $100
        self.assertFalse(rm.check_circuit_breaker(100.0))

        # Persist a pending buy that actually filled for $99 right before crash; free USDT is now $1!
        with open(cfg.SCANNER_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "pending_buys": {
                    "SOLUSDT": {
                        "symbol": "SOLUSDT", "side": "LONG", "price": 99.0, "atr": 2.0,
                        "score": 88.0, "reason": "Test", "timeframe": "4h",
                        "candidate_type": "cta_trend", "client_oid": "cb-buy-1",
                        "state": "PENDING", "created_at": time.time() - 30,
                    }
                }
            }, f)

        pv_calls = []
        def _pv(symbols=None, quantities=None, fallback_prices=None):
            pv_calls.append(list(symbols or []))
            # Free USDT ($1) + tracked position value ($99 if SOLUSDT reconciled!)
            return 1.0 + (99.0 if "SOLUSDT" in (symbols or []) else 0.0)

        ex = types.SimpleNamespace(
            is_futures=False,
            get_portfolio_value=_pv,
            reconcile_client_order_strict=lambda s, oid: (
                "FOUND",
                {"symbol": s, "clientOrderId": oid, "status": "FILLED", "executedQty": "1.0", "cummulativeQuoteQty": "99.0"},
            ),
            avg_fill_price=lambda o: 99.0,
            net_executed_qty=lambda o, s: 1.0,
            get_candles=lambda *a, **k: None,
        )
        nt = FakeNotifier()
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, nt)
            eng._scan_tick()

        # SOLUSDT must have been reconciled BEFORE get_portfolio_value, so equity=$100 and breaker stays CLEAR!
        self.assertTrue(rm.has_position("SOLUSDT"))
        self.assertEqual(pv_calls, [["SOLUSDT"]])
        self.assertFalse(rm._halted)
        self.assertFalse(rm.peak_halted)

    def test_c4_unresolved_spot_pending_buy_defers_circuit_breaker_on_network_error(self):
        cfg = self._cfg(MAX_DAILY_LOSS=6.0, MAX_TOTAL_DRAWDOWN_PCT=12.0)
        rm = RiskManager(cfg)
        self.assertFalse(rm.check_circuit_breaker(100.0))

        with open(cfg.SCANNER_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "pending_buys": {
                    "SOLUSDT": {"symbol": "SOLUSDT", "client_oid": "cb-buy-err", "state": "PENDING"}
                }
            }, f)

        pv_called = []
        ex = types.SimpleNamespace(
            is_futures=False,
            get_portfolio_value=lambda **k: pv_called.append(True) or 1.0,
            reconcile_client_order_strict=lambda s, oid: ("ERROR", None),
        )
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, FakeNotifier())
            eng._scan_tick()

        self.assertEqual(pv_called, [])
        self.assertFalse(rm._halted)


class TestC6AndC7SizingConfigAndRiskCap(BaseTempTest):
    """[C-6] Risk-sizing equity_ref=total_equity & [C-7] MAX_TOTAL_OPEN_RISK_PCT + .env.example + Spot Cap toggle."""

    def test_c6_risk_sizing_uses_total_equity_and_caps_at_max_trade_usdt(self):
        # On $1,000 Spot equity with MAX_TRADE_USDT=20 and 8% CTA SL @ 2.5% risk:
        # OLD BUG: equity_ref=$20 -> risk_budget=$0.50 -> risk_sized=$6.02 < $11 -> REJECTED!
        # FIXED: equity_ref=$1,000 -> risk_budget=$25 -> risk_sized=$301.20 -> capped cleanly at $20!
        cfg = self._cfg(
            MAX_TRADE_USDT=20.0,
            USE_RISK_BASED_SIZING=True,
            CTA_RISK_PER_TRADE_PCT=2.5,
            CTA_MAX_STOP_LOSS_PCT=12.0,
            CTA_INITIAL_SL_ATR_MULT=3.5,
            RISK_SIZING_COST_BUFFER_PCT=0.30,
            MAX_TOTAL_OPEN_RISK_PCT=6.0,
            USE_EXCHANGE_OCO=False,
        )
        rm = RiskManager(cfg)
        buys = []
        ex = types.SimpleNamespace(
            is_futures=False,
            get_usdt_balance=lambda: 1000.0,
            get_portfolio_value=lambda **k: 1000.0,
            get_min_notional=lambda s: 5.0,
            market_buy=lambda s, usdt_amount=0.0, **k: buys.append(usdt_amount) or {
                "status": "FILLED", "executedQty": "0.2", "cummulativeQuoteQty": str(usdt_amount),
            },
            avg_fill_price=lambda o: 100.0,
            net_executed_qty=lambda o, s: 0.2,
            get_candles=lambda *a, **k: None,
        )
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, FakeNotifier())
            sig = make_scan_result("SOLUSDT", close_price=100.0, atr=2.2857, candidate_type="cta_trend", timeframe="4h")
            self.assertTrue(eng._execute_entry(sig))
        self.assertEqual(len(buys), 1)
        self.assertAlmostEqual(buys[0], 20.0, places=2)

    def test_c7_max_total_open_risk_enforced_when_risk_sizing_off(self):
        # 1. Fixed/99%-wallet sizing (USE_RISK_BASED_SIZING=False, MAX_TRADE_USDT=0) on $1,000 equity with 12% CTA SL
        # MUST be capped by MAX_TOTAL_OPEN_RISK_PCT=6.0% ($60 / 0.123 = $487.80 instead of $990 -> 12.1% loss!)
        cfg = self._cfg(
            MAX_TRADE_USDT=0.0,
            SCANNER_TRADE_PCT=99.0,
            MAX_OPEN_TRADES=2,
            USE_RISK_BASED_SIZING=False,
            MAX_TOTAL_OPEN_RISK_PCT=6.0,
            CTA_MAX_STOP_LOSS_PCT=12.0,
            CTA_INITIAL_SL_ATR_MULT=3.5,
            RISK_SIZING_COST_BUFFER_PCT=0.30,
            USE_EXCHANGE_OCO=False,
        )
        rm = RiskManager(cfg)
        buys = []
        ex = types.SimpleNamespace(
            is_futures=False,
            get_usdt_balance=lambda: 1000.0,
            get_portfolio_value=lambda **k: 1000.0,
            get_min_notional=lambda s: 5.0,
            market_buy=lambda s, usdt_amount=0.0, **k: buys.append(usdt_amount) or {
                "status": "FILLED", "executedQty": str(usdt_amount / 100.0), "cummulativeQuoteQty": str(usdt_amount),
            },
            avg_fill_price=lambda o: 100.0,
            net_executed_qty=lambda o, s: float(o["executedQty"]),
            get_candles=lambda *a, **k: None,
        )
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, FakeNotifier())
            sig1 = make_scan_result("SOLUSDT", close_price=100.0, atr=4.0, candidate_type="cta_trend", timeframe="4h")
            self.assertTrue(eng._execute_entry(sig1))
            self.assertAlmostEqual(buys[0], 60.0 / 0.123, places=1)

            # 2. Slot 1 now holds the full 6.0% open risk -> Slot 2 MUST be skipped even with USE_RISK_BASED_SIZING=False!
            sig2 = make_scan_result("ETHUSDT", close_price=100.0, atr=4.0, candidate_type="cta_trend", timeframe="4h")
            self.assertFalse(eng._execute_entry(sig2))
            self.assertEqual(len(buys), 1)

    def test_c7_env_example_has_zero_inline_comments_and_clean_spot_separation(self):
        env_path = os.path.join(ROOT, ".env.example")
        with open(env_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        active_kv = {}
        for idx, raw in enumerate(lines, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                # Even commented-out template KEY=VAL lines should not contain inline '#' comments
                body = line.lstrip("#").strip()
                if re.match(r"^[A-Z][A-Z0-9_]*=", body):
                    self.assertNotIn("#", body, f".env.example:{idx} commented template assignment has inline #: {line}")
                continue
            # Active KEY=VALUE line must NEVER contain inline '#'
            self.assertNotIn("#", line, f".env.example:{idx} active assignment has inline #: {line}")
            k, _, v = line.partition("=")
            active_kv[k.strip()] = v.strip()

        self.assertEqual(active_kv.get("TRADING_MARKET"), "spot")
        # Must NOT ship contradictory Futures overrides in the active Spot section
        self.assertNotIn("LOG_FILE", active_kv)
        self.assertNotIn("ENABLE_FUNDING_SQUEEZE_ENGINE", active_kv)
        self.assertNotIn("FUTURES_ENABLE_CAPITULATION_LONG", active_kv)
        self.assertNotIn("FUTURES_ENABLE_CLIMAX_SHORT", active_kv)
        # Option S-A (T3) active Spot defaults in .env.example
        self.assertEqual(active_kv.get("MAX_TRADE_USDT"), "0")
        self.assertEqual(active_kv.get("MAX_OPEN_TRADES"), "3")
        self.assertEqual(active_kv.get("USE_RISK_BASED_SIZING"), "True")
        self.assertEqual(active_kv.get("CTA_RISK_PER_TRADE_PCT"), "2.5")
        self.assertEqual(active_kv.get("CTA_APLUS_RISK_PCT"), "3.5")
        self.assertEqual(active_kv.get("MAX_TOTAL_OPEN_RISK_PCT"), "7.5")
        self.assertNotEqual(active_kv.get("MAX_TOTAL_DRAWDOWN_PCT"), "32.0")
        self.assertEqual(active_kv.get("MAX_TOTAL_DRAWDOWN_PCT"), "50.0")
        self.assertEqual(active_kv.get("ENABLE_SPOT_DYN3T"), "True")
        self.assertEqual(active_kv.get("SPOT_ENABLE_CAPITULATION_LONG"), "False")
        self.assertEqual(active_kv.get("BTC_REGIME_INTERVAL"), "4h")
        self.assertEqual(active_kv.get("BTC_REGIME_EMA_PERIOD"), "180")
        self.assertEqual(active_kv.get("CTA_REQUIRE_TAKER_BUY_CONFIRM"), "True")
        self.assertEqual(active_kv.get("ENABLE_RS30_RANKING"), "True")
        self.assertEqual(active_kv.get("USE_MAKER_NONURGENT_EXITS"), "True")
        self.assertEqual(active_kv.get("CONSECUTIVE_LOSS_COOLDOWN_SEC"), "14400")

        # Also verify python-dotenv parses .env.example cleanly with zero '#' artifacts in values
        try:
            from dotenv import dotenv_values
            parsed = dotenv_values(env_path)
            for k, v in parsed.items():
                if v is not None:
                    self.assertNotIn("#", v, f"dotenv_values({k}) contained '#': {v!r}")
        except ImportError:
            pass

    def test_c7_spot_enable_capitulation_long_toggle(self):
        self.assertTrue(hasattr(real_cfg, "SPOT_ENABLE_CAPITULATION_LONG"))
        self.assertFalse(real_cfg.SPOT_ENABLE_CAPITULATION_LONG)

        called_cap = []
        called_cta = []
        ex = types.SimpleNamespace()

        cfg_off = self._cfg(
            TRADING_MARKET="spot",
            SPOT_ENABLE_CAPITULATION_LONG=False,
            ENABLE_CTA_TREND_ENGINE=True,
            MAX_SIGNAL_AGE_SEC=0,
        )
        sc_off = MarketScanner(ex, cfg_off)
        sc_off._analyze_symbol_tf = lambda s, tf: called_cap.append((s, tf)) or None
        sc_off._analyze_cta_trend_4h = lambda s, **k: called_cta.append(s) or None
        sc_off._analyze_symbol("SOLUSDT")
        self.assertEqual(called_cap, [])
        self.assertEqual(called_cta, ["SOLUSDT"])

        cfg_on = self._cfg(
            TRADING_MARKET="spot",
            SPOT_ENABLE_CAPITULATION_LONG=True,
            ENABLE_CTA_TREND_ENGINE=False,
            MAX_SIGNAL_AGE_SEC=0,
        )
        sc_on = MarketScanner(ex, cfg_on)
        sc_on._analyze_symbol_tf = lambda s, tf: called_cap.append((s, tf)) or None
        sc_on._analyze_symbol("SOLUSDT")
        self.assertGreaterEqual(len(called_cap), 1)


class TestH1PeakDDLatch(BaseTempTest):
    """[H-1] Peak-DD kill-switch persists across UTC midnight & next-day restart until --reset-breaker."""

    def test_h1_peak_halted_survives_utc_midnight_and_next_day_restart_and_clears_on_reset(self):
        cfg = self._cfg(MAX_DAILY_LOSS=6.0, MAX_TOTAL_DRAWDOWN_PCT=12.0)
        rm = RiskManager(cfg)

        # Day 1: establish $100 peak
        self.assertFalse(rm.check_circuit_breaker(100.0))
        # Simulate multi-day drift: daily_start=$90, equity drops to $87.50 (-2.78% daily < 6%, -12.5% peak >= 12%!)
        rm._daily_start_bal = 90.0
        self.assertTrue(rm.check_circuit_breaker(87.50))
        self.assertTrue(rm.peak_halted)
        self.assertIn("Peak equity drawdown", rm.last_halt_reason)

        with open(cfg.LOSS_STATE_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        self.assertTrue(saved.get("peak_halted"))
        self.assertTrue(saved.get("halted"))

        # 1. In-process UTC midnight rollover + equity rebound to $88.50 (-11.5% < 12%) MUST STAY HALTED!
        rm._today = datetime.now(timezone.utc).date() - timedelta(days=1)
        self.assertTrue(rm.check_circuit_breaker(88.50))
        self.assertTrue(rm.peak_halted)
        self.assertIn("Peak equity drawdown", rm.last_halt_reason)

        # 2. Next-day restart (loss_state.json has yesterday's date) + rebound to $88.50 MUST STAY HALTED!
        saved["today"] = str(datetime.now(timezone.utc).date() - timedelta(days=1))
        with open(cfg.LOSS_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(saved, f)
        rm_restarted = RiskManager(cfg)
        self.assertTrue(rm_restarted.peak_halted)
        self.assertTrue(rm_restarted.check_circuit_breaker(88.50))

        # 3. Legacy JSON without explicit peak_halted key still stays halted when halt_reason is Peak DD
        legacy = {
            "today": str(datetime.now(timezone.utc).date() - timedelta(days=2)),
            "halted": True,
            "halt_reason": "Peak equity drawdown 13.00% >= 12.0% (Peak=$100.00, Current=$87.00)",
            "peak_bal": 100.0,
            "daily_start_bal": 90.0,
        }
        with open(cfg.LOSS_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(legacy, f)
        rm_legacy = RiskManager(cfg)
        self.assertTrue(rm_legacy.peak_halted)
        self.assertTrue(rm_legacy.check_circuit_breaker(89.0))

        # 4. Explicit reset_circuit_breaker (--reset-breaker) clears peak_halted and allows trading!
        rm_restarted.reset_circuit_breaker(88.50)
        self.assertFalse(rm_restarted.peak_halted)
        self.assertFalse(rm_restarted.check_circuit_breaker(88.50))

    def test_h1_regular_daily_loss_halt_still_resets_at_utc_midnight(self):
        cfg = self._cfg(MAX_DAILY_LOSS=6.0, MAX_TOTAL_DRAWDOWN_PCT=25.0)
        rm = RiskManager(cfg)
        self.assertFalse(rm.check_circuit_breaker(100.0))
        self.assertTrue(rm.check_circuit_breaker(93.0))  # -7% daily loss, NOT peak DD
        self.assertFalse(rm.peak_halted)

        # Next UTC day resets daily-only halt cleanly
        rm._today = datetime.now(timezone.utc).date() - timedelta(days=1)
        self.assertFalse(rm.check_circuit_breaker(93.0))


class TestH2H3AndSpotParity(BaseTempTest):
    """[H-2 / H-3 / H-exec] Spot CTA priority, majors pinning, TBR/RS30/A+, maker exits, OCO & SIGTERM."""

    def test_h2_spot_cta_always_outranks_capitulation(self):
        cap_res = make_scan_result("DOGEUSDT", score=94.0, candidate_type="standard", timeframe="15m")
        cta_res = make_scan_result("SOLUSDT", score=91.5, candidate_type="cta_trend", timeframe="4h")

        # 1. scan_market sorting on Spot (ENABLE_RS30_RANKING=False)
        syms = ["DOGEUSDT", "SOLUSDT"]
        ticks = {s: {"quoteVolume": "80000000"} for s in syms}
        ex = types.SimpleNamespace(get_all_usdt_symbols=lambda: syms, get_24h_tickers=lambda: ticks)
        cfg = self._cfg(
            TRADING_MARKET="spot",
            ENABLE_RS30_RANKING=False,
            MIN_SCAN_VOLUME_USDT=20_000_000,
            SCANNER_MAX_WORKERS=1,
            SCANNER_TOP_N=2,
            MIN_SCORE_TO_TRADE=75,
        )
        sc = MarketScanner(ex, cfg)
        sc._analyze_symbol = lambda s, **k: cap_res if s == "DOGEUSDT" else cta_res
        ranked = sc.scan_market()
        self.assertEqual([r.symbol for r in ranked], ["SOLUSDT", "DOGEUSDT"])

        # 2. _analyze_symbol sorting on Spot when same symbol produces both Capitulation (94.0) & 4h CTA (91.5)
        cfg2 = self._cfg(
            TRADING_MARKET="spot",
            ENABLE_CTA_TREND_ENGINE=True,
            SPOT_ENABLE_CAPITULATION_LONG=True,
            MAX_SIGNAL_AGE_SEC=0,
        )
        sc2 = MarketScanner(ex, cfg2)
        sc2._analyze_symbol_tf = lambda s, tf: make_scan_result(s, score=94.0, candidate_type="standard", timeframe=tf)
        sc2._analyze_cta_trend_4h = lambda s, **k: make_scan_result(s, score=91.5, candidate_type="cta_trend", timeframe="4h")
        chosen = sc2._analyze_symbol("SOLUSDT")
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.candidate_type, "cta_trend")

    def test_h3_spot_cta_majors_pinned_while_bnb_stays_blacklisted(self):
        ticks = {
            "MEME01USDT": {"quoteVolume": "500000000"},
            "LINKUSDT": {"quoteVolume": "8000000"},   # Below $20M & outside Top-1 -> MUST be pinned!
            "BNBUSDT": {"quoteVolume": "300000000"},  # Blacklisted on Spot -> MUST NEVER be pinned!
        }
        ex = types.SimpleNamespace(
            get_all_usdt_symbols=lambda: list(ticks.keys()),
            get_24h_tickers=lambda: ticks,
        )
        cfg = self._cfg(
            TRADING_MARKET="spot",
            ENABLE_CTA_TREND_ENGINE=True,
            CTA_SPOT_MAJORS_ONLY=True,
            CTA_SPOT_MAJORS=["LINKUSDT", "BNBUSDT"],
            SNIPE_BLACKLIST=list(real_cfg.SNIPE_BLACKLIST),
            MAX_SCAN_CANDIDATES=1,
            MIN_SCAN_VOLUME_USDT=20_000_000,
            SCANNER_MAX_WORKERS=1,
        )
        sc = MarketScanner(ex, cfg)
        seen = []
        sc._analyze_symbol = lambda s, **k: seen.append(s) or None
        sc.scan_market()
        self.assertEqual(sorted(seen), ["LINKUSDT", "MEME01USDT"])
        self.assertNotIn("BNBUSDT", seen)

    def test_h4_spot_respects_tbr_confirm_and_rs30_ranking_when_enabled(self):
        n = 260
        idx = pd.date_range("2026-06-01", periods=n, freq="4h", tz="UTC")
        closes = np.concatenate([np.full(180, 100.0), np.linspace(100.5, 130.0, 78), [135.0, 135.4]])
        df_weak_tbr = pd.DataFrame({
            "open": closes - 0.5, "high": closes + 2.0, "low": closes - 2.0,
            "close": closes, "volume": np.full(n, 1000.0), "quote_vol": closes * 1000.0,
            "tb_base": np.full(n, 400.0),  # tbr = 0.40 < 0.50!
        }, index=idx)
        df_strong_tbr = df_weak_tbr.copy()
        df_strong_tbr["tb_base"] = 650.0  # tbr = 0.65 >= 0.50!

        idx_1d = pd.date_range("2026-05-01", periods=40, freq="1D", tz="UTC")
        df_btc_1d = pd.DataFrame({"close": np.linspace(100.0, 110.0, 40)}, index=idx_1d)

        cur_df = {"df": df_weak_tbr}
        ex = types.SimpleNamespace(
            get_candles=lambda sym, interval="4h", limit=500: df_btc_1d if (sym == "BTCUSDT" and interval == "1d") else cur_df["df"],
            get_listing_age_days=lambda *a, **k: 200,
            get_spread_pct=lambda s: 0.03,
        )
        cfg = self._cfg(
            TRADING_MARKET="spot",
            ENABLE_CTA_TREND_ENGINE=True,
            CTA_SPOT_MAJORS_ONLY=True,
            CTA_SPOT_MAJORS=["SOLUSDT"],
            CTA_REQUIRE_TAKER_BUY_CONFIRM=True,
            ENABLE_RS30_RANKING=True,
        )
        sc = MarketScanner(ex, cfg)
        # Weak taker-buy ratio must be rejected on Spot too!
        self.assertIsNone(sc._analyze_cta_trend_4h("SOLUSDT", is_futures=False, direction="long_only"))

        # Strong taker-buy ratio passes and computes non-zero RS30 on Spot!
        cur_df["df"] = df_strong_tbr
        res = sc._analyze_cta_trend_4h("SOLUSDT", is_futures=False, direction="long_only")
        self.assertIsNotNone(res)
        self.assertGreater(res.rs_30d, 0.10)
        self.assertIn("RS30=", res.reason)
        self.assertIn("TBR=0.65", res.reason)

    def test_spot_maker_nonurgent_exits_and_aplus_risk_sizing_and_targeted_cancel_oco(self):
        # 1. USE_MAKER_NONURGENT_EXITS routes non-urgent Spot exits to close_position_maker_with_fallback, urgent to market_sell
        cfg = self._cfg(
            USE_MAKER_NONURGENT_EXITS=True,
            USE_RISK_BASED_SIZING=True,
            ENABLE_CONVICTION_SIZING=True,
            CTA_RISK_PER_TRADE_PCT=2.0,
            CTA_APLUS_RISK_PCT=3.5,
            MAX_TOTAL_OPEN_RISK_PCT=6.0,
            MAX_TRADE_USDT=0.0,
            USE_EXCHANGE_OCO=True,
        )
        rm = RiskManager(cfg)
        calls = []
        buys = []
        oco_cancels = []
        ex = types.SimpleNamespace(
            is_futures=False,
            get_usdt_balance=lambda: 1000.0,
            get_portfolio_value=lambda **k: 1000.0,
            get_min_notional=lambda s: 5.0,
            close_position_maker_with_fallback=lambda s, q, side="LONG", client_oid=None, on_oid_update=None: (
                calls.append(("MAKER", s, q)) or {"status": "FILLED", "executedQty": str(q)}
            ),
            market_sell=lambda s, q, client_oid=None: (
                calls.append(("MARKET", s, q)) or {"status": "FILLED", "executedQty": str(q)}
            ),
            market_buy=lambda s, usdt_amount=0.0, **k: buys.append(usdt_amount) or {
                "status": "FILLED", "executedQty": "1.0", "cummulativeQuoteQty": str(usdt_amount),
            },
            avg_fill_price=lambda o: 100.0,
            net_executed_qty=lambda o, s: 1.0,
            create_oco_sell=lambda *a, **k: {"orderListId": 77},
            cancel_oco_order=lambda s, lid: oco_cancels.append((s, lid)) or True,
            cancel_open_orders=lambda s: oco_cancels.append(("ALL", s)) or True,
            get_candles=lambda *a, **k: None,
        )
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, FakeNotifier())
            eng._call_exit_order("SOLUSDT", 1.0, side="LONG", urgent=True)
            eng._call_exit_order("SOLUSDT", 1.0, side="LONG", urgent=False)
            self.assertEqual(calls, [("MARKET", "SOLUSDT", 1.0), ("MAKER", "SOLUSDT", 1.0)])

            # 2. Targeted cancel_oco_order called with int(oco_id) on Spot
            self.assertTrue(eng._cancel_tracked_oco("SOLUSDT", 77))
            self.assertEqual(oco_cancels, [("SOLUSDT", 77)])

            # 3. Spot CTA [A+] conviction risk sizing uses CTA_APLUS_RISK_PCT (3.5% vs 2.0%) at 1x cash!
            sig_ap = make_scan_result("SOLUSDT", close_price=100.0, atr=3.0, candidate_type="cta_trend", timeframe="4h", is_aplus=True)
            self.assertTrue(eng._execute_entry(sig_ap))
            # SL = 3.5 * 3.0 = 10.5% + 0.30% buf = 10.8% -> 3.5% of $1000 / 0.108 = $324.07 (vs 2.0% = $185.19!)
            self.assertAlmostEqual(buys[-1], 35.0 / 0.108, places=1)

    def test_spot_oco_2010_immediate_trigger_recovery_and_no_stop_telegram_alert(self):
        cfg = self._cfg(USE_EXCHANGE_OCO=True)
        rm = RiskManager(cfg)
        nt = FakeNotifier()
        closed_reasons = []

        # 1. Spot OCO -2010 immediate trigger when price breached SL -> immediate STOP_LOSS close!
        state = {"price": 94.0, "imm_trig": True}
        ex = types.SimpleNamespace(
            is_futures=False,
            last_oco_immediate_trigger=True,
            last_oco_filter_rejected=False,
            get_open_orders_strict=lambda s: [],
            get_asset_balance_fresh=lambda s: 1.0,
            get_asset_total=lambda s: 1.0,
            is_sellable_qty=lambda s, q, px=0.0: True,
            get_price=lambda s: state["price"],
            create_oco_sell=lambda *a, **k: None,
        )
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, nt)
            eng._close_position = lambda s, p, px, r: closed_reasons.append((s, px, r))
            pos = rm.open_position("SOLUSDT", 100.0, 1.0, kind="scanner", atr_value=2.0)
            pos.stop_loss = 95.0
            pos.take_profit = 110.0
            pos.details["oco_needs_sync"] = True
            eng._sync_oco_stop("SOLUSDT", pos, 98.0)
        self.assertEqual(closed_reasons, [("SOLUSDT", 94.0, "STOP_LOSS")])

        # 2. Spot OCO -2010 immediate trigger when price rallied above TP -> immediate TAKE_PROFIT close!
        closed_tp = []
        state["price"] = 111.5
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng_tp = bot_mod.ScannerEngine(ex, rm, nt)
            eng_tp._close_position = lambda s, p, px, r: closed_tp.append((s, px, r))
            eng_tp._sync_oco_stop("SOLUSDT", pos, 108.0)
        self.assertEqual(closed_tp, [("SOLUSDT", 111.5, "TAKE_PROFIT")])

        # 3. Spot OCO sync failure (non-trigger, non-filter) MUST fire critical Telegram alert on Spot too!
        ex.last_oco_immediate_trigger = False
        nt2 = FakeNotifier()
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng2 = bot_mod.ScannerEngine(ex, rm, nt2)
            eng2._sync_oco_stop("SOLUSDT", pos, 98.0)
        self.assertTrue(any("CRITICAL" in a and "OCO stop-loss" in a for a in nt2.alerts))

        # 4. After a -1013 filter rejection (oco_filter_blocked_qty set), raising SL via Break-Even re-enables oco_needs_sync!
        pos.stop_loss = 95.0
        pos.take_profit = 110.0
        pos.min_be_price = 0.0
        pos.details.pop("oco_order_list_id", None)
        pos.details["oco_needs_sync"] = False
        pos.details["oco_filter_blocked_qty"] = 1.0
        rm.persist_positions()
        oco_retried = []
        ex_retry = types.SimpleNamespace(
            is_futures=False,
            get_price=lambda s: 103.0,  # Crosses Break-Even trigger (+2.0%+) -> raises SL above entry!
            get_open_orders_strict=lambda s: [],
            get_asset_balance_fresh=lambda s: 1.0,
            get_asset_total=lambda s: 1.0,
            is_sellable_qty=lambda s, q, px=0.0: True,
            create_oco_sell=lambda s, q, tp, sl: oco_retried.append((s, q, tp, sl)) or {"orderListId": 88},
        )
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng3 = bot_mod.ScannerEngine(ex_retry, rm, FakeNotifier())
            eng3._monitor_tick()
        self.assertEqual(len(oco_retried), 1)
        self.assertEqual(rm.get_position("SOLUSDT").details.get("oco_order_list_id"), 88)
        self.assertNotIn("oco_filter_blocked_qty", rm.get_position("SOLUSDT").details)

    def test_sigterm_handler_registration_and_concurrent_pos_details_lock_safety(self):
        # 1. SIGTERM + SIGINT signal registration stops engine and sets stop_event
        stopped = []
        fake_engine = types.SimpleNamespace(stop=lambda: stopped.append(True))
        stop_ev = threading.Event()
        registered = {}

        def _fake_sig(signum, handler):
            registered[signum] = handler

        with mock.patch.object(bot_mod.signal, "signal", side_effect=_fake_sig):
            handler = bot_mod._register_shutdown_signals(fake_engine, stop_ev)
        self.assertIn(signal.SIGINT, registered)
        if hasattr(signal, "SIGTERM"):
            self.assertIn(signal.SIGTERM, registered)
        handler(getattr(signal, "SIGTERM", signal.SIGINT), None)
        self.assertTrue(stop_ev.is_set())
        self.assertEqual(len(stopped), 1)

        # 2. Stress test concurrent pos.details mutations + _save_positions() -> ZERO RuntimeError!
        cfg = self._cfg(MAX_OPEN_TRADES=3)
        rm = RiskManager(cfg)
        rm.open_position("SOLUSDT", 100.0, 1.0, kind="scanner", atr_value=2.0)
        rm.open_position("ETHUSDT", 2000.0, 0.1, kind="scanner", atr_value=20.0)
        errors = []
        stop_flag = threading.Event()

        def _mutator():
            i = 0
            try:
                while not stop_flag.is_set() and i < 200:
                    rm.update_position_details("SOLUSDT", updates={f"k{i % 15}": i}, pops=[f"k{(i + 7) % 15}"])
                    i += 1
            except Exception as exc:
                errors.append(exc)

        def _saver():
            try:
                for _ in range(100):
                    rm.persist_positions()
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_mutator)
        t2 = threading.Thread(target=_saver)
        t1.start()
        t2.start()
        t2.join()
        stop_flag.set()
        t1.join()
        self.assertEqual(errors, [])


class TestOptionSASpotUpgrade(BaseTempTest):
    """Dedicated verification suite for Option S-A (T3 4h CTA+ 1x Long-Only Spot Upgrade) & Futures isolation."""

    @staticmethod
    def _load_fresh_config(market_mode: str):
        import runpy
        cfg_path = os.path.join(ROOT, "config.py")
        clear_keys = (
            "TRADING_MARKET", "USE_TESTNET",
            "FUTURES_LEVERAGE", "FUTURES_APLUS_LEVERAGE", "FUTURES_MARGIN_TYPE", "FUTURES_DIRECTION",
            "FUTURES_BTC_REGIME_INTERVAL", "FUTURES_BTC_REGIME_EMA_PERIOD",
            "FUTURES_ENABLE_CAPITULATION_LONG", "FUTURES_ENABLE_CLIMAX_SHORT",
            "SPOT_ENABLE_CAPITULATION_LONG",
            "ENABLE_CTA_TREND_ENGINE", "CTA_TREND_INTERVAL", "CTA_DONCHIAN_BARS",
            "CTA_INITIAL_SL_ATR_MULT", "CTA_CHANDELIER_ATR_MULT", "CTA_EWMA_FAST_SPAN",
            "CTA_MIN_FORECAST", "CTA_MIN_ATR_PCT", "CTA_MAX_STOP_LOSS_PCT", "CTA_MAX_TP_PCT",
            "CTA_RISK_PER_TRADE_PCT", "CTA_APLUS_RISK_PCT", "SCANNER_APLUS_RISK_PCT",
            "CTA_REQUIRE_TAKER_BUY_CONFIRM", "ENABLE_RS30_RANKING",
            "CTA_SPOT_MAJORS_ONLY", "CTA_FUTURES_MAJORS_ONLY",
            "ENABLE_FUNDING_SQUEEZE_ENGINE", "FUNDING_SQUEEZE_MAJORS_ONLY", "FUNDING_SQUEEZE_ENABLE_SHORT",
            "BTC_REGIME_INTERVAL", "BTC_REGIME_EMA_PERIOD",
            "MAX_TRADE_USDT", "USE_RISK_BASED_SIZING", "MAX_RISK_PER_TRADE_PCT",
            "RISK_SIZING_COST_BUFFER_PCT", "USE_MAKER_NONURGENT_EXITS", "ROUND_TRIP_FEE_PCT",
            "MAX_DAILY_LOSS", "MAX_TOTAL_DRAWDOWN_PCT", "MAX_TOTAL_OPEN_RISK_PCT",
            "MAX_OPEN_TRADES", "CONSECUTIVE_LOSS_COOLDOWN_SEC",
            "POSITIONS_FILE", "TRADE_LOG_FILE", "LOSS_STATE_FILE", "SCANNER_STATE_FILE",
            "SCAN_LOG_FILE", "LOG_FILE",
        )
        with mock.patch.dict(os.environ, {"TRADING_MARKET": market_mode}, clear=False):
            for k in clear_keys:
                if k != "TRADING_MARKET":
                    os.environ.pop(k, None)
            with mock.patch("dotenv.load_dotenv", lambda *a, **k: False):
                ns = runpy.run_path(cfg_path)
        return types.SimpleNamespace(**{k: v for k, v in ns.items() if k.isupper()})

    def test_option_sa_spot_defaults_exact_t3_parity(self):
        from risk_manager import cta_ewma_speeds

        c = self._load_fresh_config("spot")
        self.assertEqual(c.TRADING_MARKET, "spot")
        self.assertFalse(c.IS_FUTURES)

        # 25 verified Spot majors (= CTA_FUTURES_MAJORS excl. BNBUSDT); BNBUSDT stays blacklisted on Spot
        self.assertTrue(c.CTA_SPOT_MAJORS_ONLY)
        self.assertEqual(len(c.CTA_SPOT_MAJORS), 25)
        self.assertNotIn("BNBUSDT", c.CTA_SPOT_MAJORS)
        self.assertIn("BNBUSDT", c.SNIPE_BLACKLIST)
        self.assertEqual(set(c.CTA_SPOT_MAJORS), set(c.CTA_FUTURES_MAJORS) - {"BNBUSDT"})

        # 4h CTA+ Option S-A core params
        self.assertTrue(c.ENABLE_CTA_TREND_ENGINE)
        self.assertEqual(c.CTA_TREND_INTERVAL, "4h")
        self.assertEqual(c.CTA_DONCHIAN_BARS, 120)
        self.assertAlmostEqual(c.CTA_INITIAL_SL_ATR_MULT, 3.5)
        self.assertAlmostEqual(c.CTA_CHANDELIER_ATR_MULT, 2.8)
        self.assertEqual(c.CTA_EWMA_FAST_SPAN, 8)
        self.assertEqual(cta_ewma_speeds(c), ((8, 32, 0.35), (16, 64, 0.35), (32, 128, 0.30)))
        self.assertAlmostEqual(c.CTA_MAX_TP_PCT, 60.0)
        self.assertTrue(c.CTA_REQUIRE_TAKER_BUY_CONFIRM)
        self.assertTrue(c.ENABLE_RS30_RANKING)

        # 4h BTC EMA180 regime & Capitulation disabled
        self.assertEqual(c.BTC_REGIME_INTERVAL, "4h")
        self.assertEqual(c.BTC_REGIME_EMA_PERIOD, 180)
        self.assertFalse(c.SPOT_ENABLE_CAPITULATION_LONG)

        # T3 sizing, slots, caps, maker exits & 4h consecutive-loss cooldown
        self.assertTrue(c.USE_RISK_BASED_SIZING)
        self.assertAlmostEqual(c.MAX_TRADE_USDT, 0.0)
        self.assertTrue(c.USE_MAKER_NONURGENT_EXITS)
        self.assertEqual(c.MAX_OPEN_TRADES, 3)
        self.assertAlmostEqual(c.CTA_RISK_PER_TRADE_PCT, 2.5)
        self.assertAlmostEqual(c.CTA_APLUS_RISK_PCT, 3.5)
        self.assertAlmostEqual(c.MAX_TOTAL_OPEN_RISK_PCT, 7.5)
        self.assertTrue(c.ENABLE_SPOT_DYN3T)
        self.assertAlmostEqual(c.MAX_DAILY_LOSS, 12.0)
        self.assertAlmostEqual(c.MAX_TOTAL_DRAWDOWN_PCT, 50.0)
        self.assertEqual(c.CONSECUTIVE_LOSS_COOLDOWN_SEC, 14400)

        # Pure Option S-A (ENABLE_SPOT_DYN3T=False) retains exact T3 6%/35% breaker defaults
        with mock.patch.dict(os.environ, {"ENABLE_SPOT_DYN3T": "False"}):
            c_no_dm = self._load_fresh_config("spot")
        self.assertFalse(c_no_dm.ENABLE_SPOT_DYN3T)
        self.assertAlmostEqual(c_no_dm.MAX_DAILY_LOSS, 6.0)
        self.assertAlmostEqual(c_no_dm.MAX_TOTAL_DRAWDOWN_PCT, 35.0)

    def test_futures_defaults_100pct_unchanged(self):
        from risk_manager import cta_ewma_speeds

        f = self._load_fresh_config("futures")
        self.assertEqual(f.TRADING_MARKET, "futures")
        self.assertTrue(f.IS_FUTURES)
        self.assertEqual(f.FUTURES_LEVERAGE, 3)
        self.assertEqual(f.FUTURES_APLUS_LEVERAGE, 5)
        self.assertEqual(f.FUTURES_MARGIN_TYPE, "ISOLATED")
        self.assertEqual(f.FUTURES_DIRECTION, "both")
        self.assertEqual(f.FUTURES_BTC_REGIME_INTERVAL, "4h")
        self.assertEqual(f.FUTURES_BTC_REGIME_EMA_PERIOD, 180)

        # 26 Futures majors incl. BNBUSDT
        self.assertTrue(f.CTA_FUTURES_MAJORS_ONLY)
        self.assertEqual(len(f.CTA_FUTURES_MAJORS), 26)
        self.assertIn("BNBUSDT", f.CTA_FUTURES_MAJORS)

        # Option A + Upgrade C Futures risk/sizing defaults untouched
        self.assertAlmostEqual(f.CTA_INITIAL_SL_ATR_MULT, 3.5)
        self.assertAlmostEqual(f.CTA_CHANDELIER_ATR_MULT, 2.8)
        self.assertEqual(f.CTA_EWMA_FAST_SPAN, 8)
        self.assertEqual(cta_ewma_speeds(f), ((8, 32, 0.35), (16, 64, 0.35), (32, 128, 0.30)))
        self.assertAlmostEqual(f.CTA_MAX_TP_PCT, 60.0)
        self.assertAlmostEqual(f.CTA_RISK_PER_TRADE_PCT, 1.8)
        self.assertAlmostEqual(f.CTA_APLUS_RISK_PCT, 2.5)
        self.assertAlmostEqual(f.SCANNER_APLUS_RISK_PCT, 2.0)
        self.assertAlmostEqual(f.MAX_RISK_PER_TRADE_PCT, 1.5)
        self.assertAlmostEqual(f.RISK_SIZING_COST_BUFFER_PCT, 0.40)
        self.assertAlmostEqual(f.ROUND_TRIP_FEE_PCT, 0.10)
        self.assertAlmostEqual(f.MAX_TRADE_USDT, 20.0)
        self.assertEqual(f.MAX_OPEN_TRADES, 3)
        self.assertAlmostEqual(f.MAX_TOTAL_OPEN_RISK_PCT, 5.5)
        self.assertAlmostEqual(f.MAX_TOTAL_DRAWDOWN_PCT, 32.0)
        self.assertEqual(f.CONSECUTIVE_LOSS_COOLDOWN_SEC, 14400)
        self.assertTrue(f.USE_RISK_BASED_SIZING)
        self.assertTrue(f.USE_MAKER_NONURGENT_EXITS)
        self.assertTrue(f.CTA_REQUIRE_TAKER_BUY_CONFIRM)
        self.assertTrue(f.ENABLE_RS30_RANKING)

        # Futures engine toggles & isolated state files untouched
        self.assertTrue(f.ENABLE_FUNDING_SQUEEZE_ENGINE)
        self.assertTrue(f.FUNDING_SQUEEZE_MAJORS_ONLY)
        self.assertFalse(f.FUNDING_SQUEEZE_ENABLE_SHORT)
        self.assertFalse(f.FUTURES_ENABLE_CAPITULATION_LONG)
        self.assertFalse(f.FUTURES_ENABLE_CLIMAX_SHORT)
        self.assertEqual(f.POSITIONS_FILE, "positions_futures.json")
        self.assertEqual(f.TRADE_LOG_FILE, "trade_log_futures.json")
        self.assertEqual(f.LOSS_STATE_FILE, "loss_state_futures.json")
        self.assertEqual(f.SCANNER_STATE_FILE, "scanner_state_futures.json")
        self.assertEqual(f.SCAN_LOG_FILE, "scan_history_futures.jsonl")
        self.assertEqual(f.LOG_FILE, "bot_futures.log")

    def test_option_sa_spot_end_to_end_cta_entry_t3_sizing_maker_exit_and_cap_suppression(self):
        cfg = self._cfg()  # Pure Spot Option S-A defaults directly from config.py!

        # 1. Spot check_btc_regime() queries 4h BTC EMA180
        btc_queries = []
        idx_4h = pd.date_range("2026-06-01", periods=260, freq="4h", tz="UTC")
        btc_bull_c = np.linspace(50000.0, 90000.0, 260)
        df_btc_4h = pd.DataFrame({
            "open": btc_bull_c, "high": btc_bull_c + 200.0, "low": btc_bull_c - 200.0,
            "close": btc_bull_c, "volume": np.full(260, 1000.0), "quote_vol": btc_bull_c * 1000.0,
        }, index=idx_4h)

        # 2. Expanded 25 Spot majors (e.g. INJUSDT) emit 4h CTA+ signals with fc8 + TBR + RS30 while 1h Cap is suppressed!
        closes_4h = np.concatenate([np.full(180, 100.0), np.linspace(100.5, 130.0, 78), [136.0, 136.4]])
        df_inj_4h = pd.DataFrame({
            "open": closes_4h - 0.5, "high": closes_4h + 2.0, "low": closes_4h - 2.0,
            "close": closes_4h, "volume": np.full(260, 1000.0), "quote_vol": closes_4h * 1000.0,
            "tb_base": np.full(260, 620.0),  # TBR = 0.62 >= 0.50
        }, index=idx_4h)
        idx_1d = pd.date_range("2026-05-01", periods=40, freq="1D", tz="UTC")
        df_btc_1d = pd.DataFrame({"close": np.linspace(100.0, 108.0, 40)}, index=idx_1d)

        cap_calls = []
        buys = []
        exit_routes = []
        free_usdt = {"v": 1000.0}

        def _get_candles(sym, interval="4h", limit=500):
            if sym == "BTCUSDT" and interval == "4h":
                btc_queries.append((sym, interval, limit))
                return df_btc_4h
            if sym == "BTCUSDT" and interval == "1d":
                return df_btc_1d
            return df_inj_4h

        ex = types.SimpleNamespace(
            is_futures=False,
            get_candles=_get_candles,
            get_listing_age_days=lambda *a, **k: 300,
            get_spread_pct=lambda s: 0.03,
            get_usdt_balance=lambda: free_usdt["v"],
            get_portfolio_value=lambda **k: 1000.0,
            get_min_notional=lambda s: 5.0,
            get_asset_balance_fresh=lambda s: 2.5,
            get_asset_total=lambda s: 2.5,
            is_sellable_qty=lambda s, q, px=0.0: q > 0.001,
            market_buy=lambda s, usdt_amount=0.0, **k: (
                buys.append((s, usdt_amount)) or {
                    "symbol": s, "orderId": len(buys), "status": "FILLED",
                    "executedQty": str(usdt_amount / 100.0), "cummulativeQuoteQty": str(usdt_amount),
                }
            ),
            close_position_maker_with_fallback=lambda s, q, side="LONG", client_oid=None, on_oid_update=None: (
                exit_routes.append(("MAKER", s, q)) or {
                    "symbol": s, "orderId": 901, "status": "FILLED",
                    "executedQty": str(q), "cummulativeQuoteQty": str(q * 112.0),
                }
            ),
            market_sell=lambda s, q, client_oid=None: (
                exit_routes.append(("MARKET", s, q)) or {
                    "symbol": s, "orderId": 902, "status": "FILLED",
                    "executedQty": str(q), "cummulativeQuoteQty": str(q * 92.0),
                }
            ),
            avg_fill_price=lambda o: float(o["cummulativeQuoteQty"]) / float(o["executedQty"]),
            net_executed_qty=lambda o, s: float(o["executedQty"]),
            create_oco_sell=lambda *a, **k: {"orderListId": 55},
            cancel_oco_order=lambda *a, **k: True,
            get_oco_fill=lambda *a, **k: {"status": "CANCELED"},
        )

        sc = MarketScanner(ex, cfg)
        self.assertEqual(sc.check_btc_regime(), "BULLISH")
        self.assertEqual(btc_queries[-1][:2], ("BTCUSDT", "4h"))

        sc._analyze_symbol_tf = lambda s, tf: cap_calls.append((s, tf)) or None
        sc._is_4h_window_fresh = lambda: True
        res_inj = sc._analyze_symbol("INJUSDT", btc_regime="BULLISH")
        self.assertEqual(cap_calls, [], "SPOT_ENABLE_CAPITULATION_LONG=False must suppress 15m/1h Capitulation")
        self.assertIsNotNone(res_inj)
        self.assertEqual(res_inj.candidate_type, "cta_trend")
        self.assertIn("TBR=0.62", res_inj.reason)
        self.assertIn("RS30=", res_inj.reason)
        # BNBUSDT must remain rejected by Spot CTA majors filter
        self.assertIsNone(sc._analyze_cta_trend_4h("BNBUSDT", is_futures=False, direction="long_only"))

        # 3. End-to-end T3 sizing (2.5% base / 3.5% A+, 7.5% open cap, 3 slots, MAX_TRADE_USDT=0) + 2.8x trail + Maker exit!
        rm = RiskManager(cfg)
        rm.set_exchange(ex)
        nt = FakeNotifier()
        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, nt)

            # Base CTA signal: ATR=2.0 on $100 -> init SL=7.0% + 0.3% buf = 7.3% -> 2.5% of $1000 / 0.073 = $342.47!
            sig_base = make_scan_result("INJUSDT", score=92.0, close_price=100.0, atr=2.0, candidate_type="cta_trend", timeframe="4h", is_aplus=False)
            self.assertTrue(eng._execute_entry(sig_base))
            self.assertAlmostEqual(buys[-1][1], 25.0 / 0.073, places=1)
            free_usdt["v"] -= buys[-1][1]

            pos_inj = rm.get_position("INJUSDT")
            self.assertAlmostEqual(pos_inj.stop_loss, 93.0, places=4)     # 3.5x init SL
            self.assertAlmostEqual(pos_inj.take_profit, 160.0, places=4)  # 60% right-tail TP

            # A+ CTA signal on Slot 2: 3.5% of $1000 / 0.073 = $479.45 (NOT clipped to $330; total open risk = 6.0% <= 7.5%!)
            sig_ap = make_scan_result("DOGEUSDT", score=94.0, close_price=100.0, atr=2.0, candidate_type="cta_trend", timeframe="4h", is_aplus=True)
            self.assertTrue(eng._execute_entry(sig_ap))
            self.assertAlmostEqual(buys[-1][1], 35.0 / 0.073, places=1)
            free_usdt["v"] -= buys[-1][1]

            # Slot 3: only 1.5% risk remains under 7.5% cap ($15 / 0.073 = $205.48, bounded by remaining cash ~$178.08)
            sig_s3 = make_scan_result("FETUSDT", score=91.0, close_price=100.0, atr=2.0, candidate_type="cta_trend", timeframe="4h", is_aplus=False)
            self.assertTrue(eng._execute_entry(sig_s3))
            self.assertLessEqual(buys[-1][1], free_usdt["v"] * 0.99 + 0.01)

            # Rolling Chandelier tightens at 2.8x ATR on Spot (112 - 2.8 * 2.0 = 106.4)
            rm.set_exchange(None)  # Use entry ATR=2.0 deterministically
            self.assertEqual(rm.evaluate(pos_inj, 112.0), "HOLD")
            self.assertAlmostEqual(pos_inj.stop_loss, 106.4, places=4)

            # Non-urgent exit (TREND_INVALIDATED) routes to Maker chase; urgent STOP_LOSS routes to instant market_sell!
            eng._close_position("INJUSDT", pos_inj, 112.0, "TREND_INVALIDATED")
            pos_doge = rm.get_position("DOGEUSDT")
            eng._close_position("DOGEUSDT", pos_doge, 92.0, "STOP_LOSS")

        self.assertEqual(exit_routes[0][0], "MAKER")
        self.assertEqual(exit_routes[0][1], "INJUSDT")
        self.assertEqual(exit_routes[1][0], "MARKET")
        self.assertEqual(exit_routes[1][1], "DOGEUSDT")

    def test_option_sa_spot_banner_heartbeat_and_audit_messages(self):
        import audit as audit_mod
        from notifier import TelegramNotifier

        cfg = self._cfg(API_KEY="spot_key_1234", ENABLE_TELEGRAM=True, TELEGRAM_TOKEN="T", TELEGRAM_CHAT_ID="C")

        # 1. Telegram startup heartbeat displays accurate Option S-A Spot summary
        tn = TelegramNotifier(cfg)
        sent = []
        tn.send = lambda msg, parse_mode=None: sent.append(msg) or True
        tn.startup_heartbeat(portfolio_val=1000.0, free_usdt=1000.0, peak_val=1000.0, open_positions=[], stats={})
        self.assertEqual(len(sent), 1)
        self.assertIn("4h CTA+ Trend", sent[0])
        self.assertIn("DYN3T (3T)", sent[0])
        self.assertNotIn("15m/1h Sniper", sent[0])
        self.assertIn("7.5% Open Risk | 50.0% Max DD", sent[0])
        self.assertIn("0 / 3", sent[0])

        # 2. bot.print_banner() logs accurate Option S-A + DYN3T Spot settings
        logged = []
        with mock.patch.object(bot_mod, "cfg", cfg), \
             mock.patch.object(bot_mod.log, "info", side_effect=lambda m: logged.append(str(m))):
            bot_mod.print_banner()
        banner_txt = "\n".join(logged)
        self.assertIn("4h CTA+ Trend", banner_txt)
        self.assertIn("DYN3T", banner_txt)
        self.assertNotIn("15m/1h Sniper", banner_txt)
        self.assertIn("Max Open: 3", banner_txt)
        self.assertIn("4h EMA180", banner_txt)
        self.assertIn("50.0% peak DD", banner_txt)
        self.assertIn("7.5% open risk", banner_txt)
        self.assertIn("Init SL 3.5x / Trail 2.8x ATR | TP 60.0%", banner_txt)

        # 3. audit.run_audit() passes cleanly on Spot Option S-A + DYN3T with 0 open-risk warnings!
        with mock.patch.object(audit_mod, "cfg", cfg):
            aud = audit_mod.run_audit(base_dir=self.tmp, check_live=False)
        self.assertTrue(aud["ok"])
        self.assertFalse(any("MAX_TOTAL_OPEN_RISK_PCT" in w for w in aud["warnings"]), f"Unexpected warnings: {aud['warnings']}")
        self.assertTrue(any("7.5% total open risk" in p and "50.0% peak DD (3 max slots)" in p for p in aud["passes"]))
        self.assertTrue(any("4h CTA+ Trend + DYN3T (3T) (25 majors excl. BNBUSDT | BTC 4h EMA180)" in p for p in aud["passes"]))


if __name__ == "__main__":
    unittest.main()
