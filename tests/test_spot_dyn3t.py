"""Unit tests for Spot-only DYN3T (Dynamic 3-Tranche Dual-Momentum Rotation) engine & live safety integration."""
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bot as bot_mod
from dyn3t_engine import Dyn3TEngine
from risk_manager import RiskManager


def _make_btc_dfs(bull_ema: bool = True, bull_30d: bool = True):
    idx_1d = pd.date_range("2025-01-01", periods=260, freq="1D", tz="UTC")
    if bull_ema:
        c1d = np.linspace(50000.0, 95000.0, 260)
    else:
        c1d = np.linspace(95000.0, 50000.0, 260)
    # Last bar is forming (must be dropped by iloc[:-1]); set opposite sign to prove forming bar is ignored!
    c1d[-1] = 10000.0 if bull_ema else 200000.0
    df_1d = pd.DataFrame({"close": c1d}, index=idx_1d)

    idx_1h = pd.date_range("2026-01-01", periods=750, freq="1h", tz="UTC")
    if bull_30d:
        c1h = np.linspace(80000.0, 95000.0, 750)
    else:
        c1h = np.linspace(95000.0, 80000.0, 750)
    c1h[-1] = 10000.0 if bull_30d else 200000.0
    df_1h = pd.DataFrame({"close": c1h}, index=idx_1h)
    return df_1d, df_1h


def _make_4h_df(ret_14d_pct: float, end_px: float = 100.0):
    # 95 bars -> closed = 94 bars -> closed[-85] to closed[-1] is exact 84 4h bars = 14 days
    idx = pd.date_range("2026-05-01", periods=95, freq="4h", tz="UTC")
    start_px = end_px / (1.0 + ret_14d_pct / 100.0)
    closes = np.linspace(start_px, end_px, 94)
    # Add forming candle with extreme value to confirm iloc[:-1] drops it
    closes = np.append(closes, end_px * 0.25)
    return pd.DataFrame({"close": closes}, index=idx)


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


class TestSpotDyn3TEngine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dyn3t_test_")
        self.majors = [
            "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
            "ADAUSDT", "AVAXUSDT", "LINKUSDT", "AAVEUSDT", "SUIUSDT",
        ]

    def _cfg(self, **overrides):
        base = dict(
            TRADING_MARKET="spot",
            IS_FUTURES=False,
            USE_TESTNET=True,
            ENABLE_CTA_TREND_ENGINE=True,
            ENABLE_SPOT_DYN3T=True,
            SPOT_ENABLE_CAPITULATION_LONG=False,
            CTA_SPOT_MAJORS=list(self.majors),
            SNIPE_BLACKLIST=["BNBUSDT", "USDCUSDT"],
            DYN3T_TOP_K=3,
            DYN3T_RANK_BUFFER=2,
            DYN3T_REBAL_HOURS=336,
            DYN3T_TRANCHE_OFFSETS=(0, 112, 224),
            DYN3T_MOM_LOOKBACK_DAYS=14,
            DYN3T_BTC_EMA_DAYS=200,
            DYN3T_BTC_RET_DAYS=30,
            DYN3T_STOP_LOSS_PCT=25.0,
            DYN3T_MAX_EQUITY_FRAC=0.70,
            DYN3T_STATE_FILE=str(Path(self.tmp) / "dyn3t_state.json"),
            POSITIONS_FILE=str(Path(self.tmp) / "positions.json"),
            TRADE_LOG_FILE=str(Path(self.tmp) / "trade_log.json"),
            LOSS_STATE_FILE=str(Path(self.tmp) / "loss_state.json"),
            SCANNER_STATE_FILE=str(Path(self.tmp) / "scanner_state.json"),
            OCO_STOP_LIMIT_OFFSET_PCT=0.8,
            ROUND_TRIP_FEE_PCT=0.2,
            USE_MAKER_NONURGENT_EXITS=True,
            ENABLE_LISTING_AGE_FILTER=True,
            MIN_LISTING_AGE_DAYS=60,
            MAX_OPEN_TRADES=3,
            MAX_DAILY_LOSS=12.0,
            MAX_TOTAL_DRAWDOWN_PCT=50.0,
            MAX_TOTAL_OPEN_RISK_PCT=7.5,
            USE_EXCHANGE_OCO=True,
            USE_RISK_BASED_SIZING=True,
            MAX_TRADE_USDT=0.0,
            CTA_RISK_PER_TRADE_PCT=2.5,
            CTA_APLUS_RISK_PCT=3.5,
            CTA_INITIAL_SL_ATR_MULT=3.5,
            CTA_CHANDELIER_ATR_MULT=2.8,
            CTA_MAX_TP_PCT=60.0,
            CTA_EWMA_FAST_SPAN=8,
            RISK_SIZING_COST_BUFFER_PCT=0.30,
            MIN_NOTIONAL_USDT=11.0,
            ENABLE_TELEGRAM=False,
            ENABLE_STARTUP_NOTIFICATION=True,
            ENABLE_DAILY_HEARTBEAT=False,
            WARN_ZERO_BNB=False,
            API_KEY="test_key",
        )
        base.update(overrides)
        return types.SimpleNamespace(**base)

    def _make_exchange(self, ret_map, btc_bull_ema=True, btc_bull_30d=True, prices=None, free_usdt=150.0):
        df_1d, df_1h = _make_btc_dfs(btc_bull_ema, btc_bull_30d)
        px_map = dict(prices or {s: 100.0 for s in self.majors})
        balances = {"USDT": float(free_usdt)}
        buys = []
        sells = []
        oid_seq = [0]

        def _new_oid(sym, side):
            oid_seq[0] += 1
            return f"CB_{side}_{sym}_{oid_seq[0]}"

        def _get_candles(sym, interval="4h", limit=100):
            if sym == "BTCUSDT" and interval == "1d":
                return df_1d
            if sym == "BTCUSDT" and interval == "1h":
                return df_1h
            r = ret_map.get(sym, -5.0)
            return _make_4h_df(r, end_px=px_map.get(sym, 100.0))

        def _market_buy(sym, usdt_amount=0.0, client_oid=None, on_oid_update=None):
            px = px_map.get(sym, 100.0)
            qty = usdt_amount / px
            balances["USDT"] = max(0.0, balances["USDT"] - usdt_amount)
            base = sym.removesuffix("USDT")
            balances[base] = balances.get(base, 0.0) + qty
            buys.append((sym, usdt_amount, qty, client_oid))
            return {
                "symbol": sym, "orderId": len(buys), "clientOrderId": client_oid,
                "status": "FILLED", "executedQty": str(qty), "cummulativeQuoteQty": str(usdt_amount),
            }

        def _sell(route, sym, qty, client_oid=None):
            px = px_map.get(sym, 100.0)
            base = sym.removesuffix("USDT")
            actual = min(qty, balances.get(base, 0.0))
            balances[base] = max(0.0, balances.get(base, 0.0) - actual)
            balances["USDT"] += actual * px
            sells.append((route, sym, actual, px, client_oid))
            return {
                "symbol": sym, "orderId": 1000 + len(sells), "clientOrderId": client_oid,
                "status": "FILLED", "executedQty": str(actual), "cummulativeQuoteQty": str(actual * px),
            }

        ex = types.SimpleNamespace(
            is_futures=False,
            balances=balances,
            px_map=px_map,
            buys=buys,
            sells=sells,
            last_order_confirmed_unsent=False,
            new_client_order_id=_new_oid,
            get_candles=_get_candles,
            get_listing_age_days=lambda s: 200,
            get_min_notional=lambda s: 5.0,
            get_price=lambda s: px_map.get(s, 100.0),
            get_usdt_balance=lambda: balances["USDT"],
            get_asset_balance_fresh=lambda s: balances.get(s.removesuffix("USDT"), 0.0),
            get_asset_total=lambda s: balances.get(s.removesuffix("USDT"), 0.0),
            is_sellable_qty=lambda s, q, px=0.0: q > 0 and (q * (px or px_map.get(s, 100.0))) >= 5.0,
            market_buy=_market_buy,
            market_sell=lambda s, q, client_oid=None: _sell("MARKET", s, q, client_oid),
            close_position_maker_with_fallback=lambda s, q, side="LONG", client_oid=None, on_oid_update=None: _sell("MAKER", s, q, client_oid),
            avg_fill_price=lambda o: float(o["cummulativeQuoteQty"]) / float(o["executedQty"]),
            net_executed_qty=lambda o, s: float(o["executedQty"]),
            reconcile_client_order_strict=lambda s, oid: ("NOT_FOUND", None),
            get_portfolio_value=lambda symbols=None, quantities=None, fallback_prices=None: (
                balances["USDT"] + sum(
                    float((quantities or {}).get(s, 0.0)) * px_map.get(s, float((fallback_prices or {}).get(s, 0.0)))
                    for s in (symbols or [])
                )
            ),
        )
        return ex

    def test_config_futures_never_enables_spot_dyn3t(self):
        env_patch = {"TRADING_MARKET": "futures", "ENABLE_SPOT_DYN3T": "True"}
        with mock.patch.dict(os.environ, env_patch, clear=False):
            import config as c_mod
            importlib.reload(c_mod)
            try:
                self.assertTrue(c_mod.IS_FUTURES)
                self.assertFalse(c_mod.ENABLE_SPOT_DYN3T)
                self.assertAlmostEqual(c_mod.MAX_DAILY_LOSS, 6.0)
                self.assertAlmostEqual(c_mod.MAX_TOTAL_DRAWDOWN_PCT, 32.0)
            finally:
                os.environ.pop("TRADING_MARKET", None)
                os.environ.pop("ENABLE_SPOT_DYN3T", None)
                importlib.reload(c_mod)

    def test_macro_bull_filter_requires_both_ema200_and_30d_and_ignores_forming_candle(self):
        cfg = self._cfg()
        ret_map = {s: 10.0 for s in self.majors}

        ex_both = self._make_exchange(ret_map, btc_bull_ema=True, btc_bull_30d=True)
        self.assertTrue(Dyn3TEngine(cfg, ex_both, None, FakeNotifier()).check_macro_bull(now_ts=1_700_000_000))

        ex_no_ema = self._make_exchange(ret_map, btc_bull_ema=False, btc_bull_30d=True)
        self.assertFalse(Dyn3TEngine(cfg, ex_no_ema, None, FakeNotifier()).check_macro_bull(now_ts=1_700_000_000))

        ex_no_30d = self._make_exchange(ret_map, btc_bull_ema=True, btc_bull_30d=False)
        self.assertFalse(Dyn3TEngine(cfg, ex_no_30d, None, FakeNotifier()).check_macro_bull(now_ts=1_700_000_000))

        # Transient API error returns None (must NOT trigger panic bear exit!)
        ex_err = self._make_exchange(ret_map, btc_bull_ema=True, btc_bull_30d=True)
        ex_err.get_candles = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("network blip"))
        self.assertIsNone(Dyn3TEngine(cfg, ex_err, None, FakeNotifier()).check_macro_bull(now_ts=1_700_000_000))

    def test_50usd_skips_gracefully_while_150usd_staggers_one_tranche_and_excludes_bnb(self):
        cfg = self._cfg(CTA_SPOT_MAJORS=self.majors + ["BNBUSDT"])
        ret_map = {
            "BNBUSDT": 99.0,  # Must be strictly excluded on Spot!
            "SOLUSDT": 45.0,
            "SUIUSDT": 32.0,
            "XRPUSDT": 21.0,
            "AVAXUSDT": 15.0,
            "DOGEUSDT": -4.0,
        }
        now_t0 = 1_770_000_000.0  # arbitrary deterministic epoch

        # 1. $50 account -> per-leg ~$3.89 < $6.83 post-SL safe floor -> gracefully 0 buys AND does NOT consume bucket!
        ex50 = self._make_exchange(ret_map, free_usdt=50.0)
        dm50 = Dyn3TEngine(cfg, ex50, RiskManager(cfg), FakeNotifier())
        dm50.scan_tick(total_equity=50.0, free_usdt=50.0, circuit_halted=False, now_ts=now_t0)
        self.assertEqual(len(ex50.buys), 0)
        self.assertEqual(dm50.open_leg_count(), 0)
        # Immediately after depositing +$100 ($150 total) on the very next scan, Tranche 1 wakes up automatically!
        ex50.balances["USDT"] = 150.0
        dm50.scan_tick(total_equity=150.0, free_usdt=150.0, circuit_halted=False, now_ts=now_t0 + 300)
        self.assertEqual([b[0] for b in ex50.buys], ["SOLUSDT", "SUIUSDT", "XRPUSDT"])
        self.assertEqual(dm50.open_leg_count(), 3)

        # 2. $150 account -> fresh bootstrap enters ONLY 1 of 3 tranches (3 legs @ ~$11.67 each), never BNBUSDT!
        cfg150 = self._cfg(
            CTA_SPOT_MAJORS=self.majors + ["BNBUSDT"],
            DYN3T_STATE_FILE=str(Path(self.tmp) / "dyn3t_150.json"),
        )
        ex150 = self._make_exchange(ret_map, free_usdt=150.0)
        nt = FakeNotifier()
        dm150 = Dyn3TEngine(cfg150, ex150, RiskManager(cfg150), nt)
        dm150.scan_tick(total_equity=150.0, free_usdt=150.0, circuit_halted=False, now_ts=now_t0)

        bought_syms = [b[0] for b in ex150.buys]
        self.assertEqual(bought_syms, ["SOLUSDT", "SUIUSDT", "XRPUSDT"])
        self.assertNotIn("BNBUSDT", bought_syms)
        self.assertEqual(dm150.open_leg_count(), 3)
        # Each leg ~$11.67 ($150 * 0.70 / 3 / 3)
        for _, alloc, _, _ in ex150.buys:
            self.assertAlmostEqual(alloc, 150.0 * 0.70 / 9.0, places=2)
        # Restart at same hour must NOT double-buy!
        dm150_reloaded = Dyn3TEngine(cfg150, ex150, RiskManager(cfg150), nt)
        dm150_reloaded.scan_tick(total_equity=150.0, free_usdt=ex150.balances["USDT"], circuit_halted=False, now_ts=now_t0 + 600)
        self.assertEqual(len(ex150.buys), 3)

        # 112h later -> 2nd staggered tranche opens!
        dm150_reloaded.scan_tick(total_equity=150.0, free_usdt=ex150.balances["USDT"], circuit_halted=False, now_ts=now_t0 + 112 * 3600)
        self.assertEqual(len(ex150.buys), 6)
        self.assertEqual(dm150_reloaded.open_leg_count(), 6)

    def test_hysteresis_rebalance_maker_exit_bear_cash_under_halt_and_25pct_sl(self):
        cfg = self._cfg()
        ret_map = {
            "SOLUSDT": 40.0, "SUIUSDT": 35.0, "XRPUSDT": 30.0,
            "AVAXUSDT": 20.0, "LINKUSDT": 15.0, "ADAUSDT": 10.0,
        }
        ex = self._make_exchange(ret_map, free_usdt=300.0)
        rm = RiskManager(cfg)
        nt = FakeNotifier()
        dm = Dyn3TEngine(cfg, ex, rm, nt)
        t0 = 1_770_000_000.0

        # Initial entry: Tranche buys SOL, SUI, XRP
        dm.scan_tick(total_equity=300.0, free_usdt=300.0, circuit_halted=False, now_ts=t0)
        self.assertEqual(set(dm.held_quantities().keys()), {"SOLUSDT", "SUIUSDT", "XRPUSDT"})

        # 14 days later: XRP drops to #5 (inside K+2=5 buffer -> KEPT!), SUI drops to #6 (outside buffer -> SOLD via MAKER!)
        ret_map.update({
            "SOLUSDT": 50.0, "AVAXUSDT": 45.0, "LINKUSDT": 42.0,
            "ADAUSDT": 38.0, "XRPUSDT": 35.0, "SUIUSDT": 5.0,
        })
        dm.scan_tick(total_equity=300.0, free_usdt=ex.balances["USDT"], circuit_halted=False, now_ts=t0 + 336 * 3600)
        self.assertTrue(any(s[0] == "MAKER" and s[1] == "SUIUSDT" for s in ex.sells))
        self.assertNotIn("SUIUSDT", dm.held_quantities())
        self.assertIn("XRPUSDT", dm.held_quantities())
        self.assertIn("AVAXUSDT", dm.held_quantities())
        # Trade logged to RiskManager trade_log WITHOUT incrementing CTA+ consecutive losses!
        self.assertEqual(rm.consecutive_losses, 0)
        self.assertGreaterEqual(len(rm._trade_log), 1)
        self.assertEqual(rm._trade_log[-1]["kind"], "dyn3t")

        # Hard -25% SL hit on AVAXUSDT in 30s monitor_tick -> URGENT MARKET sell!
        ex.px_map["AVAXUSDT"] = 74.0  # <= 75.0 SL
        dm.monitor_tick()
        self.assertTrue(any(s[0] == "MARKET" and s[1] == "AVAXUSDT" for s in ex.sells))
        self.assertNotIn("AVAXUSDT", dm.held_quantities())

        # Confirmed BEAR flip at next 4h boundary -> exits ALL remaining legs via MAKER EVEN WHEN circuit_halted=True!
        df_1d_bear, df_1h_bear = _make_btc_dfs(bull_ema=False, bull_30d=False)
        orig_gc = ex.get_candles
        ex.get_candles = lambda sym, interval="4h", limit=100: (
            df_1d_bear if (sym == "BTCUSDT" and interval == "1d")
            else (df_1h_bear if (sym == "BTCUSDT" and interval == "1h") else orig_gc(sym, interval, limit))
        )
        dm._macro_cache_val = None
        dm.scan_tick(total_equity=300.0, free_usdt=ex.balances["USDT"], circuit_halted=True, now_ts=t0 + 340 * 3600)
        self.assertEqual(dm.open_leg_count(), 0)
        self.assertTrue(any(s[0] == "MAKER" and s[1] == "SOLUSDT" for s in ex.sells))

    def test_shared_symbol_isolation_between_cta_and_dyn3t_and_portfolio_valuation(self):
        """BOTH CTA+ (1.0 SOL in OCO) and DYN3T (0.5 SOL free) hold SOLUSDT: zero cross-sell & exact equity!"""
        cfg = self._cfg()
        ex = self._make_exchange({"SOLUSDT": 30.0}, free_usdt=50.0, prices={"SOLUSDT": 100.0})
        # Total Spot SOL = 1.5 (1.0 CTA+ + 0.5 DYN3T)
        ex.balances["SOL"] = 1.5
        ex.create_oco_sell = lambda *a, **k: {"orderListId": 77}
        ex.cancel_oco_order = lambda *a, **k: True
        ex.get_oco_fill = lambda *a, **k: {"status": "CANCELED"}

        rm = RiskManager(cfg)
        rm.set_exchange(ex)
        rm.open_position("SOLUSDT", 100.0, 1.0, kind="cta_trend", details={"oco_order_list_id": 77})
        nt = FakeNotifier()

        with mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex, rm, nt)
            self.assertIsNotNone(eng.dyn3t)
            # Inject 0.5 SOL held by DYN3T Tranche 0
            eng.dyn3t._tranches[0]["SOLUSDT"] = {
                "qty": 0.5, "entry_px": 100.0, "spent_usdt": 50.0, "sl_px": 75.0, "opened_at": 1.0
            }
            eng.dyn3t._save_state()

            # 1. Combined Spot portfolio valuation sees ALL 1.5 SOL + $50 USDT = $200 (never trips breaker!)
            syms, qtys, _ = eng._combined_spot_holdings()
            self.assertAlmostEqual(qtys["SOLUSDT"], 1.5, places=6)
            self.assertAlmostEqual(ex.get_portfolio_value(symbols=syms, quantities=qtys), 200.0, places=2)

            # 2. CTA+ sees ONLY its 1.0 SOL (1.5 - 0.5 DYN3T)
            self.assertAlmostEqual(eng._get_position_free_balance("SOLUSDT"), 1.0, places=6)
            self.assertAlmostEqual(eng._get_position_total_balance("SOLUSDT"), 1.0, places=6)

            # 3. Closing CTA+ sells ONLY 1.0 SOL and leaves DYN3T's 0.5 SOL completely untouched!
            pos_cta = rm.get_position("SOLUSDT")
            eng._close_position("SOLUSDT", pos_cta, 110.0, "TREND_INVALIDATED")
            self.assertFalse(rm.has_position("SOLUSDT"))
            self.assertAlmostEqual(ex.balances["SOL"], 0.5, places=6)
            self.assertAlmostEqual(eng.dyn3t.held_qty("SOLUSDT"), 0.5, places=6)

            # 4. Conversely, if CTA+ holds an UNLOCKED 1.0 SOL (no OCO), DYN3T sells ONLY its 0.5 SOL!
            ex.balances["SOL"] = 1.5
            rm.open_position("SOLUSDT", 100.0, 1.0, kind="cta_trend", details={})  # no OCO!
            self.assertAlmostEqual(eng.dyn3t._dm_sellable_free_balance("SOLUSDT"), 0.5, places=6)
            self.assertTrue(eng.dyn3t._sell_leg(0, "SOLUSDT", 105.0, reason="DYN3T_REBALANCE", urgent=False))
            self.assertAlmostEqual(ex.balances["SOL"], 1.0, places=6)
            self.assertEqual(eng.dyn3t.open_leg_count(), 0)

    def test_crash_recovery_reconciles_pending_dyn3t_buy_and_audit_recognizes_dyn3t_holdings(self):
        import audit as audit_mod

        cfg = self._cfg()
        ex = self._make_exchange({"SOLUSDT": 30.0}, free_usdt=100.0, prices={"SOLUSDT": 100.0})
        ex.balances["SOL"] = 0.25
        # Simulate crash right after buy filled on Binance
        state_path = Path(cfg.DYN3T_STATE_FILE)
        state_path.write_text(json.dumps({
            "version": 1,
            "tranches": [{}, {}, {}],
            "last_rebal_bucket": [100, 100, 100],
            "pending_buys": {
                "0:SOLUSDT": {
                    "tranche": 0, "symbol": "SOLUSDT", "client_oid": "CB_DMBUY_SOL_1",
                    "alloc_usdt": 25.0, "ref_px": 100.0, "created_at": 1000.0,
                }
            },
            "pending_sells": {},
        }), encoding="utf-8")
        ex.reconcile_client_order_strict = lambda sym, oid: (
            ("FOUND", {
                "symbol": sym, "clientOrderId": oid, "status": "FILLED",
                "executedQty": "0.25", "cummulativeQuoteQty": "25.0",
            }) if oid == "CB_DMBUY_SOL_1" else ("NOT_FOUND", None)
        )

        dm = Dyn3TEngine(cfg, ex, RiskManager(cfg), FakeNotifier())
        dm.reconcile_pending()
        self.assertEqual(dm.pending_buy_count(), 0)
        self.assertAlmostEqual(dm.held_qty("SOLUSDT"), 0.25, places=6)

        # audit.run_audit(--live) must recognize 0.25 SOL from dyn3t_state.json with ZERO untracked warnings!
        fake_client = types.SimpleNamespace(
            get_account=lambda: {
                "canTrade": True,
                "balances": [
                    {"asset": "USDT", "free": "100.0", "locked": "0.0"},
                    {"asset": "SOL", "free": "0.25", "locked": "0.0"},
                ],
            },
            get_open_oco_orders=lambda: [],
        )
        ex.client = fake_client
        ex._retry = lambda fn, *a, **k: fn(*a, **k)
        ex.check_bnb_fee_reserve = lambda **k: {"ok": True, "bnb_free": 0.01, "bnb_usdt": 6.0}

        with mock.patch.object(audit_mod, "cfg", cfg), \
             mock.patch("exchange.create_connector", return_value=ex):
            res = audit_mod.run_audit(base_dir=self.tmp, check_live=True)
        self.assertTrue(res["ok"], f"Audit failed: {res['issues']}")
        self.assertEqual(res["dyn3t_leg_count"], 1)
        self.assertEqual(res["live"]["untracked_spot_assets"], [])
        self.assertAlmostEqual(res["live"]["equity_usdt"], 125.0, places=2)


if __name__ == "__main__":
    unittest.main()
