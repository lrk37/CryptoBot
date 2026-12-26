"""Offline tests for the fixes in this patch set. Run from the repo root:

    python -m unittest discover -s tests -v

No network / API keys needed: Binance is replaced by small fakes."""
import os
import sys
import json
import time
import types
import shutil
import tempfile
import logging
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# --- stubs for third-party modules that may not be installed ------------------------------------
try:
    import dotenv  # noqa
except ImportError:
    m = types.ModuleType("dotenv"); m.load_dotenv = lambda *a, **k: None; sys.modules["dotenv"] = m
try:
    import binance  # noqa
except ImportError:
    b = types.ModuleType("binance"); bc = types.ModuleType("binance.client"); be = types.ModuleType("binance.exceptions")
    class BinanceAPIException(Exception):
        def __init__(self, *a, **k):
            super().__init__(*a); self.code = k.get("code", 0)
    class BinanceOrderException(Exception):
        pass
    class Client:  # replaced in tests that need it
        def __init__(self, *a, **k): pass
    bc.Client = Client; be.BinanceAPIException = BinanceAPIException; be.BinanceOrderException = BinanceOrderException
    sys.modules.update({"binance": b, "binance.client": bc, "binance.exceptions": be})

logging.disable(logging.CRITICAL)

import numpy as np
import pandas as pd
import config as real_cfg
from synthetic import make_series


def read_json(path):
    with open(path) as f:
        return json.load(f)


def make_cfg(**over):
    ns = types.SimpleNamespace(**{k: v for k, v in vars(real_cfg).items() if not k.startswith("_")})
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


class InTempDir(unittest.TestCase):
    def setUp(self):
        self._old = os.getcwd()
        self.tmp = tempfile.mkdtemp()
        os.chdir(self.tmp)

    def tearDown(self):
        os.chdir(self._old)
        shutil.rmtree(self.tmp, ignore_errors=True)


# =============================================================== stops / triggers
class TestStops(unittest.TestCase):
    def setUp(self):
        from risk_manager import compute_stops
        self.cs = compute_stops
        self.cfg = make_cfg(SCANNER_ATR_SL_MULTIPLIER=2.5, SCANNER_MAX_STOP_LOSS_PCT=3.0, MIN_SL_PCT=1.5,
                            MIN_TP_PCT=3, SCANNER_ATR_TP_MULTIPLIER=5.0, SCANNER_USE_ATR_STOPS=True)

    def dist(self, atr, **over):
        cfg = make_cfg(**{**vars(self.cfg), **over}) if over else self.cfg
        sl, tp, *_ = self.cs(cfg, "scanner", 100.0, atr)
        return round(100 - sl, 4), round(tp - 100, 4)

    def test_floor_cap_and_tp_floor(self):
        self.assertEqual(self.dist(0.3), (1.5, 3.0))    # SL floored at 1.5 (was 0.75), TP floored at 3.0
        self.assertEqual(self.dist(0.6), (1.5, 3.0))
        self.assertEqual(self.dist(1.0), (2.5, 5.0))    # ATR math now honoured (was capped at 1.5)
        self.assertEqual(self.dist(1.5), (3.0, 7.5))    # cap at 3.0

    def test_wider_settings_take_effect(self):
        self.assertEqual(self.dist(1.0, SCANNER_ATR_SL_MULTIPLIER=3.2, SCANNER_MAX_STOP_LOSS_PCT=4.0)[0], 3.2)
        self.assertEqual(self.dist(1.5, SCANNER_ATR_SL_MULTIPLIER=3.2, SCANNER_MAX_STOP_LOSS_PCT=4.0)[0], 4.0)

    def test_fixed_mode_without_atr(self):
        sl, tp, *_ = self.cs(self.cfg, "scanner", 100.0, 0.0)
        self.assertAlmostEqual(100 - sl, self.cfg.SCANNER_STOP_LOSS_PCT)
        self.assertAlmostEqual(tp - 100, self.cfg.SCANNER_TAKE_PROFIT_PCT)

    def test_exit_triggers_include_fees(self):
        from risk_manager import exit_triggers
        t = exit_triggers(make_cfg(ROUND_TRIP_FEE_PCT=0.2, MIN_TRAILING_PROFIT_PCT=4.0, BREAK_EVEN_TRIGGER_PCT=3.5))
        self.assertAlmostEqual(t["trail_trigger_pct"], 4.2)
        self.assertAlmostEqual(t["be_trigger_pct"], 4.2)    # 3.5 is dead config while min-profit is 4.0
        t = exit_triggers(make_cfg(ROUND_TRIP_FEE_PCT=0.2, MIN_TRAILING_PROFIT_PCT=3.0, BREAK_EVEN_TRIGGER_PCT=3.5))
        self.assertAlmostEqual(t["be_trigger_pct"], 3.5)


# =============================================================== risk manager
class FakeCandlesExchange:
    def __init__(self, df=None, boom=False):
        self.df, self.boom = df, boom
    def get_candles(self, symbol, interval="15m", limit=100):
        if self.boom:
            raise RuntimeError("api down")
        return self.df


def candles(trend):
    """80 closed 15m candles + 1 forming candle. trend='down' -> last closed close is below EMA21."""
    n = 80
    base = np.linspace(100, 90, n) if trend == "down" else np.linspace(90, 100, n)
    df = pd.DataFrame({"open": base, "high": base * 1.001, "low": base * 0.999, "close": base,
                       "volume": 1.0, "quote_vol": 1.0})
    forming = df.iloc[[-1]].copy()
    forming["close"] = 1e9          # must be ignored (forming candle)
    return pd.concat([df, forming], ignore_index=True)


class TestRiskManager(InTempDir):
    def make_rm(self, **over):
        from risk_manager import RiskManager
        cfg = make_cfg(POSITIONS_FILE=os.path.join(self.tmp, "positions.json"),
                       TRADE_LOG_FILE=os.path.join(self.tmp, "trade_log.json"), **over)
        return RiskManager(cfg), cfg

    def pos(self, age_h):
        from risk_manager import Position
        return Position(symbol="AAAUSDT", entry_price=100.0, quantity=1.0, stop_loss=90.0, take_profit=120.0,
                        trailing=True, trailing_offset=1.8, open_time=time.time() - age_h * 3600)

    def test_trend_invalidation(self):
        rm, _ = self.make_rm()
        rm.exchange = FakeCandlesExchange(candles("down"))
        self.assertEqual(rm.evaluate(self.pos(7), 100.0), "HOLD")                 # before 8h: never
        self.assertEqual(rm.evaluate(self.pos(9), 100.0), "TREND_INVALIDATED")    # after 8h + below EMA21
        self.assertEqual(rm.evaluate(self.pos(17), 100.0), "MAX_HOLD_TIMEOUT")    # hard cap at 16h
        rm.exchange = FakeCandlesExchange(candles("up"))
        self.assertEqual(rm.evaluate(self.pos(9), 100.0), "HOLD")                 # above EMA21: keep holding
        rm.exchange = FakeCandlesExchange(boom=True)
        self.assertEqual(rm.evaluate(self.pos(9), 100.0), "HOLD")                 # data problem: hold, don't panic-sell

    def test_break_even_arms_at_effective_trigger(self):
        from risk_manager import exit_triggers
        rm, cfg = self.make_rm()
        trig = exit_triggers(cfg)["be_trigger_pct"]
        p = self.pos(0.1)
        rm.evaluate(p, 100.0 + trig - 0.2)
        self.assertEqual(p.min_be_price, 0.0)
        rm.evaluate(p, 100.0 + trig + 0.2)
        expected_be = 100.0 * (1 + (cfg.ROUND_TRIP_FEE_PCT + getattr(cfg, "BREAK_EVEN_SLIPPAGE_BUFFER_PCT", 0.10)) / 100.0)
        self.assertAlmostEqual(p.min_be_price, expected_be, places=4)
        self.assertAlmostEqual(p.stop_loss, expected_be, places=4)

    def test_trade_log_has_net_fields(self):
        rm, cfg = self.make_rm()
        rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80)
        rm.close_position("AAAUSDT", 102.0, "TEST")
        row = read_json(cfg.TRADE_LOG_FILE)[-1]
        self.assertAlmostEqual(row["pnl_pct"], 2.0, places=3)
        self.assertAlmostEqual(row["net_pnl_pct"], 2.0 - cfg.ROUND_TRIP_FEE_PCT, places=3)
        self.assertLess(row["net_pnl_usdt"], row["pnl_usdt"])

    def test_persist_positions_roundtrip(self):
        rm, cfg = self.make_rm()
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0)
        pos.details["oco_order_list_id"] = 123
        rm.persist_positions()
        self.assertEqual(read_json(cfg.POSITIONS_FILE)["AAAUSDT"]["details"]["oco_order_list_id"], 123)


# =============================================================== exchange helpers
class FakeClient:
    def __init__(self):
        self.session = types.SimpleNamespace(mount=lambda *a, **k: None)
        self.balances = [{"asset": "USDT", "free": "1000", "locked": "0"},
                         {"asset": "AAA", "free": "0.1", "locked": "0.9"}]
        self.orders = []
        self.open_orders = []
        self.fail_open_orders = False
        self.oco_calls = []
        self.price = 10.0
    def get_server_time(self): return {"serverTime": int(time.time() * 1000)}
    def get_account(self): return {"balances": self.balances}
    def get_symbol_ticker(self, symbol): return {"price": str(self.price)}
    def get_symbol_info(self, symbol):
        return {"filters": [{"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                            {"filterType": "PRICE_FILTER", "tickSize": "0.01"}]}
    def get_open_orders(self, symbol):
        if self.fail_open_orders:
            raise RuntimeError("boom")
        return self.open_orders
    def get_all_orders(self, symbol, limit=20): return self.orders
    def create_oco_order(self, **kw):
        self.oco_calls.append(kw); return {"orderListId": 7}


class TestExchange(unittest.TestCase):
    def setUp(self):
        import exchange
        self.fake = FakeClient()
        exchange.Client = lambda *a, **k: self.fake
        cfg = make_cfg(MAX_RETRIES=1, RETRY_DELAY=0)
        self.ex = exchange.BinanceConnector(cfg)

    def test_free_vs_total_balance(self):
        self.assertAlmostEqual(self.ex.get_asset_balance_fresh("AAAUSDT"), 0.1)
        self.assertAlmostEqual(self.ex.get_asset_total("AAAUSDT"), 1.0)
        self.assertTrue(self.ex.verify_asset_holding("AAAUSDT", 1.0))      # locked coins still count

    def test_net_executed_qty(self):
        order = {"executedQty": "1.0", "fills": [{"commission": "0.001", "commissionAsset": "AAA"}]}
        self.assertAlmostEqual(self.ex.net_executed_qty(order, "AAAUSDT"), 0.999)
        order = {"executedQty": "1.0", "fills": [{"commission": "0.0005", "commissionAsset": "BNB"}]}
        self.assertAlmostEqual(self.ex.net_executed_qty(order, "AAAUSDT"), 1.0)

    def test_open_orders_strict(self):
        self.fake.open_orders = [{"orderId": 1}]
        self.assertEqual(len(self.ex.get_open_orders_strict("AAAUSDT")), 1)
        self.fake.fail_open_orders = True
        self.assertIsNone(self.ex.get_open_orders_strict("AAAUSDT"))      # outage != "no orders"

    def test_last_sell_fill(self):
        t0 = 1_000_000
        self.fake.orders = [
            {"side": "BUY", "status": "FILLED", "updateTime": t0 + 5, "executedQty": "1", "cummulativeQuoteQty": "100", "type": "MARKET"},
            {"side": "SELL", "status": "FILLED", "updateTime": t0 - 1, "executedQty": "1", "cummulativeQuoteQty": "50", "type": "LIMIT_MAKER"},
            {"side": "SELL", "status": "CANCELED", "updateTime": t0 + 9, "executedQty": "0", "cummulativeQuoteQty": "0", "type": "STOP_LOSS_LIMIT"},
            {"side": "SELL", "status": "FILLED", "updateTime": t0 + 10, "executedQty": "2", "cummulativeQuoteQty": "210", "type": "LIMIT_MAKER", "orderId": 9},
        ]
        fill = self.ex.get_last_sell_fill("AAAUSDT", t0)
        self.assertAlmostEqual(fill["price"], 105.0)
        self.assertEqual(fill["type"], "LIMIT_MAKER")
        self.assertIsNone(self.ex.get_last_sell_fill("AAAUSDT", t0 + 11))

    def test_oco_quantity_clamped_to_free_balance(self):
        self.fake.balances = [{"asset": "AAA", "free": "0.9995", "locked": "0"}]
        self.ex.create_oco_sell("AAAUSDT", 1.0, 11.0, 9.5)
        self.assertEqual(len(self.fake.oco_calls), 1)
        self.assertAlmostEqual(float(self.fake.oco_calls[0]["quantity"]), 0.999)

    def test_portfolio_value_uses_tracked_quantity(self):
        self.fake.balances = [{"asset": "USDT", "free": "980", "locked": "0"},
                              {"asset": "AAA", "free": "5000", "locked": "0"}]   # unrelated pre-existing holdings
        val = self.ex.get_portfolio_value(symbols=["AAAUSDT"], quantities={"AAAUSDT": 2.0})
        self.assertAlmostEqual(val, 980 + 2.0 * 10.0)

    def test_idempotent_order_reconciles_on_timeout(self):
        """If order_market_buy times out after Binance accepted the order, _submit_order_idempotent
        must reconcile via get_order(origClientOrderId=...) instead of sending a duplicate buy."""
        buy_calls = []
        def fake_market_buy(**kw):
            buy_calls.append(kw)
            raise RuntimeError("Read timed out")
        def fake_get_order(symbol, origClientOrderId):
            return {
                "symbol": symbol,
                "clientOrderId": origClientOrderId,
                "status": "FILLED",
                "executedQty": "2.0",
                "cummulativeQuoteQty": "20.0"
            }
        self.fake.order_market_buy = fake_market_buy
        self.fake.get_order = fake_get_order
        self.ex.max_retries = 2
        order = self.ex.market_buy("AAAUSDT", 20.0)
        self.assertIsNotNone(order)
        self.assertEqual(len(buy_calls), 1)
        self.assertEqual(order["status"], "FILLED")
        self.assertEqual(order["clientOrderId"], buy_calls[0]["newClientOrderId"])

    def test_idempotent_order_reconciles_expired_with_partial_fill(self):
        """If an order times out and Binance reports status=EXPIRED with executedQty > 0,
        _submit_order_idempotent must return that partial fill and NOT submit a second order."""
        buy_calls = []
        def fake_market_buy(**kw):
            buy_calls.append(kw)
            raise RuntimeError("Read timed out")
        def fake_get_order(symbol, origClientOrderId):
            return {
                "symbol": symbol,
                "clientOrderId": origClientOrderId,
                "status": "EXPIRED",
                "executedQty": "0.6",
                "cummulativeQuoteQty": "12.0"
            }
        self.fake.order_market_buy = fake_market_buy
        self.fake.get_order = fake_get_order
        self.ex.max_retries = 3
        order = self.ex.market_buy("AAAUSDT", 20.0)
        self.assertIsNotNone(order)
        self.assertEqual(len(buy_calls), 1)
        self.assertEqual(order["status"], "EXPIRED")
        self.assertAlmostEqual(float(order["executedQty"]), 0.6)

    def test_reconcile_cancels_partially_filled_remainder_before_returning(self):
        """PARTIALLY_FILLED market order must poll/cancel remaining quantity and confirm terminal state."""
        buy_calls = []
        cancel_calls = []
        state = {"status": "PARTIALLY_FILLED", "executedQty": "0.4", "cummulativeQuoteQty": "8.0"}

        def fake_market_buy(**kw):
            buy_calls.append(kw)
            return dict(state, symbol=kw["symbol"], clientOrderId=kw["newClientOrderId"])

        def fake_get_order(symbol, origClientOrderId):
            return dict(state, symbol=symbol, clientOrderId=origClientOrderId)

        def fake_cancel_order(symbol, origClientOrderId):
            cancel_calls.append((symbol, origClientOrderId))
            state["status"] = "CANCELED"
            return dict(state, symbol=symbol, clientOrderId=origClientOrderId)

        self.fake.order_market_buy = fake_market_buy
        self.fake.get_order = fake_get_order
        self.fake.cancel_order = fake_cancel_order

        order = self.ex.market_buy("AAAUSDT", 20.0)
        self.assertEqual(len(buy_calls), 1)
        self.assertEqual(len(cancel_calls), 1)
        self.assertEqual(order["status"], "CANCELED")
        self.assertAlmostEqual(float(order["executedQty"]), 0.4)

    def test_last_sell_fill_uses_selected_best_order_timestamp(self):
        """get_last_sell_fill must return best[0]'s timestamp even when trailing orders have later timestamps."""
        t0 = 1_000_000
        self.fake.orders = [
            {"side": "SELL", "status": "FILLED", "updateTime": t0 + 10_000,
             "executedQty": "1", "cummulativeQuoteQty": "105", "type": "LIMIT_MAKER", "orderId": 9},
            {"side": "SELL", "status": "CANCELED", "updateTime": t0 + 50_000,
             "executedQty": "0", "cummulativeQuoteQty": "0", "type": "STOP_LOSS_LIMIT", "orderId": 10},
        ]
        fill = self.ex.get_last_sell_fill("AAAUSDT", t0)
        self.assertIsNotNone(fill)
        self.assertAlmostEqual(fill["time"], (t0 + 10_000) / 1000.0)

    def test_get_oco_fill_scopes_to_order_list_id(self):
        """get_oco_fill must ignore unrelated SELL fills and respect EXECUTING vs ALL_DONE orderListId."""
        t0 = 2_000_000
        self.fake.orders = [
            # Unrelated manual SELL on same symbol
            {"side": "SELL", "status": "FILLED", "orderListId": 999, "orderId": 100,
             "updateTime": t0 + 5000, "executedQty": "5", "cummulativeQuoteQty": "999", "type": "MARKET"},
            # Target OCO order list 7: partial/full TP leg + expired SL leg
            {"side": "SELL", "status": "FILLED", "orderListId": 7, "orderId": 11,
             "updateTime": t0 + 2000, "executedQty": "0.6", "cummulativeQuoteQty": "63.0", "type": "LIMIT_MAKER"},
            {"side": "SELL", "status": "EXPIRED", "orderListId": 7, "orderId": 12,
             "updateTime": t0 + 2000, "executedQty": "0", "cummulativeQuoteQty": "0", "type": "STOP_LOSS_LIMIT"},
        ]
        ol_status = {"listOrderStatus": "ALL_DONE"}
        self.fake.get_order_list = lambda orderListId: {
            "orderListId": orderListId,
            "listOrderStatus": ol_status["listOrderStatus"],
            "orders": [{"orderId": 11}, {"orderId": 12}],
        }
        res = self.ex.get_oco_fill("AAAUSDT", 7, since_ms=t0)
        self.assertEqual(res["status"], "FILLED")
        self.assertAlmostEqual(res["price"], 105.0)
        self.assertAlmostEqual(res["qty"], 0.6)
        self.assertEqual(res["type"], "LIMIT_MAKER")
        self.assertAlmostEqual(res["time"], (t0 + 2000) / 1000.0)

        ol_status["listOrderStatus"] = "EXECUTING"
        res_open = self.ex.get_oco_fill("AAAUSDT", 7, since_ms=t0)
        self.assertEqual(res_open["status"], "OPEN")


# =============================================================== scanner
class TestScanner(unittest.TestCase):
    def test_cap_keeps_most_liquid_pairs(self):
        from scanner import MarketScanner
        syms = [f"C{i:02d}USDT" for i in range(30)]
        tick = {s: {"quoteVolume": str(20_000_000 + i * 1_000_000)} for i, s in enumerate(syms)}   # later = more liquid
        ex = types.SimpleNamespace(get_all_usdt_symbols=lambda: syms, get_24h_tickers=lambda: tick)
        cfg = make_cfg(MAX_SCAN_CANDIDATES=5, MIN_SCAN_VOLUME_USDT=10_000_000, SNIPE_BLACKLIST=[])
        sc = MarketScanner(ex, cfg)
        seen = []
        sc._analyze_symbol = lambda s: seen.append(s)
        sc.scan_market()
        self.assertEqual(sorted(seen), sorted(syms[-5:]))

    def test_bnb_unlocked_only_on_futures(self):
        from scanner import MarketScanner

        # Config safety invariants: BNBUSDT stays in SNIPE_BLACKLIST for Spot and in CTA_FUTURES_MAJORS for Futures
        self.assertIn("BNBUSDT", real_cfg.SNIPE_BLACKLIST)
        self.assertIn("BNBUSDT", real_cfg.CTA_FUTURES_MAJORS)
        for blocked in ("USDCUSDT", "FDUSDUSDT", "WBTCUSDT", "WBETHUSDT", "EURUSDT", "USDSUSDT"):
            self.assertIn(blocked, real_cfg.SNIPE_BLACKLIST)

        syms = ["SOLUSDT", "BNBUSDT", "USDCUSDT", "FDUSDUSDT", "WBTCUSDT", "WBETHUSDT", "EURUSDT", "USDSUSDT", "USDEUSDT"]
        ticks = {s: {"quoteVolume": "50000000"} for s in syms}
        ex = types.SimpleNamespace(get_all_usdt_symbols=lambda: syms, get_24h_tickers=lambda: ticks)

        # Spot: BNBUSDT, stablecoins, and wrapped tokens are ALL excluded
        cfg_spot = make_cfg(
            TRADING_MARKET="spot",
            ENABLE_CTA_TREND_ENGINE=True,
            MAX_SCAN_CANDIDATES=50,
            MIN_SCAN_VOLUME_USDT=20_000_000,
            SCANNER_MAX_WORKERS=1,
            SNIPE_BLACKLIST=list(real_cfg.SNIPE_BLACKLIST),
        )
        sc_spot = MarketScanner(ex, cfg_spot)
        seen_spot = []
        sc_spot._analyze_symbol = lambda s: seen_spot.append(s)
        sc_spot.scan_market()
        self.assertEqual(seen_spot, ["SOLUSDT"])

        # Futures: ONLY BNBUSDT is unlocked; stablecoins & wrapped tokens stay excluded and config list is unmutated
        cfg_fut = make_cfg(
            TRADING_MARKET="futures",
            ENABLE_CTA_TREND_ENGINE=True,
            CTA_FUTURES_MAJORS_ONLY=True,
            CTA_FUTURES_MAJORS=list(real_cfg.CTA_FUTURES_MAJORS),
            MAX_SCAN_CANDIDATES=50,
            MIN_SCAN_VOLUME_USDT=20_000_000,
            SCANNER_MAX_WORKERS=1,
            SNIPE_BLACKLIST=list(real_cfg.SNIPE_BLACKLIST),
        )
        sc_fut = MarketScanner(ex, cfg_fut)
        seen_fut = []
        sc_fut._analyze_symbol = lambda s: seen_fut.append(s)
        sc_fut.scan_market()
        self.assertEqual(sorted(seen_fut), ["BNBUSDT", "SOLUSDT"])
        self.assertIn("BNBUSDT", cfg_fut.SNIPE_BLACKLIST)

        # Futures active position dedup still skips BNBUSDT
        seen_active = []
        sc_fut._analyze_symbol = lambda s: seen_active.append(s)
        sc_fut.scan_market(active_symbols=["BNBUSDT"])
        self.assertEqual(seen_active, ["SOLUSDT"])

        # Futures CTA major pinning includes BNBUSDT even when outside MAX_SCAN_CANDIDATES volume window
        ticks_pin = {"MEME00USDT": {"quoteVolume": "500000000"}, "BNBUSDT": {"quoteVolume": "25000000"}, "USDCUSDT": {"quoteVolume": "400000000"}}
        ex_pin = types.SimpleNamespace(get_all_usdt_symbols=lambda: list(ticks_pin.keys()), get_24h_tickers=lambda: ticks_pin)
        cfg_pin = make_cfg(
            TRADING_MARKET="futures",
            ENABLE_CTA_TREND_ENGINE=True,
            CTA_FUTURES_MAJORS_ONLY=True,
            CTA_FUTURES_MAJORS=["BNBUSDT"],
            MAX_SCAN_CANDIDATES=1,
            MIN_SCAN_VOLUME_USDT=20_000_000,
            SCANNER_MAX_WORKERS=1,
            SNIPE_BLACKLIST=list(real_cfg.SNIPE_BLACKLIST),
        )
        sc_pin = MarketScanner(ex_pin, cfg_pin)
        seen_pin = []
        sc_pin._analyze_symbol = lambda s: seen_pin.append(s)
        sc_pin.scan_market()
        self.assertEqual(sorted(seen_pin), ["BNBUSDT", "MEME00USDT"])

    def test_btc_regime_uses_closed_candle_and_fails_closed(self):
        from scanner import MarketScanner
        # 210 downward candles (close=90 < EMA200) + 1 forming candle spiking to 200
        n = 210
        base = np.linspace(110.0, 90.0, n)
        df = pd.DataFrame({
            "open": base, "high": base + 1.0, "low": base - 1.0, "close": base,
            "volume": 100.0, "quote_vol": 10000.0
        })
        forming = df.iloc[[-1]].copy()
        forming["close"] = 200.0  # unclosed forming spike must be ignored
        df_with_forming = pd.concat([df, forming], ignore_index=True)

        ex = types.SimpleNamespace(get_candles=lambda *a, **k: df_with_forming)
        cfg = make_cfg(ENABLE_BTC_REGIME_FILTER=True)
        sc = MarketScanner(ex, cfg)
        self.assertEqual(sc.check_btc_regime(), "BEARISH")

        # API failure must also fail closed ("BEARISH")
        ex_fail = types.SimpleNamespace(get_candles=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("api down")))
        sc_fail = MarketScanner(ex_fail, cfg)
        self.assertEqual(sc_fail.check_btc_regime(), "BEARISH")

    def test_scanner_rejects_wide_spread(self):
        from scanner import MarketScanner
        n = 210
        base = np.full(n, 100.0)
        # Construct an extreme capitulation bar at iloc[-2]
        df = pd.DataFrame({
            "open": base, "high": base + 0.5, "low": base - 0.5, "close": base,
            "volume": 100.0, "quote_vol": 10000.0
        })
        df.iloc[-2, df.columns.get_loc("close")] = 90.0
        df.iloc[-2, df.columns.get_loc("low")] = 89.5
        df.iloc[-2, df.columns.get_loc("volume")] = 500.0
        df.iloc[-1, df.columns.get_loc("close")] = 90.2

        ex = types.SimpleNamespace(
            get_candles=lambda *a, **k: df,
            get_spread_pct=lambda s: 0.45,  # > 0.25% max spread
            get_orderbook_imbalance=lambda s, limit=20: 1.5,
        )
        cfg = make_cfg(MAX_SPREAD_PCT=0.25, STRATEGY_MODE="capitulation")
        sc = MarketScanner(ex, cfg)
        self.assertIsNone(sc._analyze_symbol_tf("AAAUSDT", "15m"))

    def test_futures_cta_restricted_to_validated_majors(self):
        """Live FFUSDT regression: 4h CTA trend must only evaluate the 13 backtest-validated majors on Futures."""
        from scanner import MarketScanner
        calls = []

        def _candles(sym, *a, **k):
            calls.append(sym)
            return None

        ex = types.SimpleNamespace(get_candles=_candles)
        cfg = make_cfg(
            ENABLE_CTA_TREND_ENGINE=True, CTA_FUTURES_MAJORS_ONLY=True,
            CTA_FUTURES_MAJORS=["BTCUSDT", "SOLUSDT"], TRADING_MARKET="futures",
        )
        sc = MarketScanner(ex, cfg)
        self.assertIsNone(sc._analyze_cta_trend_4h("FFUSDT", is_futures=True, direction="both"))
        self.assertEqual(calls, [])  # small-cap never even fetched
        sc._analyze_cta_trend_4h("SOLUSDT", is_futures=True, direction="both")
        self.assertEqual(calls, ["SOLUSDT"])
        # Opt-out restores the full universe
        cfg_off = make_cfg(ENABLE_CTA_TREND_ENGINE=True, CTA_FUTURES_MAJORS_ONLY=False, TRADING_MARKET="futures")
        MarketScanner(ex, cfg_off)._analyze_cta_trend_4h("FFUSDT", is_futures=True, direction="both")
        self.assertEqual(calls, ["SOLUSDT", "FFUSDT"])


# =============================================================== bot monitor / OCO handling
class FakeNotifier:
    def __init__(self): self.closed = []
    def trade_opened(self, *a, **k): pass
    def trade_closed(self, *a, **k): self.closed.append(a)


class FakeBotExchange:
    def __init__(self):
        self.open_orders = []          # list, or None to simulate an API failure
        self.fill = None
        self.free = 5.0                # free balance includes unrelated holdings
        self.sold = []
        self.strict_calls = 0
        self.price = 100.0
        self.sell_return = "default"
        self.buy_return = "default"
        self.cancel_return = True
        self.oco_return = "default"
        self.oco_created = []
    def get_usdt_balance(self): return 100.0
    def get_price(self, s): return self.price
    def get_open_orders_strict(self, s):
        self.strict_calls += 1
        return self.open_orders
    def get_last_sell_fill(self, s, since_ms): return self.fill
    def cancel_open_orders(self, s): return self.cancel_return
    def get_asset_balance_fresh(self, s): return self.free
    def create_oco_sell(self, s, q, tp, sl):
        self.oco_created.append((s, q, tp, sl))
        if self.oco_return != "default":
            return self.oco_return
        return {"orderListId": 99}
    def market_buy(self, s, quantity=0, usdt_amount=0):
        if self.buy_return != "default":
            return self.buy_return
        return {"status": "FILLED", "executedQty": "1.0", "cummulativeQuoteQty": "20.0", "fills": []}
    def net_executed_qty(self, order, symbol):
        return float(order.get("executedQty", 0) or 0) if order else 0.0
    def market_sell(self, s, q):
        self.sold.append(q)
        if self.sell_return != "default":
            return self.sell_return
        return {"fills": [{"price": "100", "qty": str(q)}], "executedQty": str(q)}
    def avg_fill_price(self, o): return 100.0
    def get_candles(self, *a, **k): raise RuntimeError("no charts in tests")


class TestBotMonitor(InTempDir):
    def setUp(self):
        super().setUp()
        sys.modules.setdefault("chart_logger", types.SimpleNamespace(save_trade_chart=lambda *a, **k: None))
        import bot
        from risk_manager import RiskManager
        self.bot = bot
        bot.cfg = make_cfg(POSITIONS_FILE=os.path.join(self.tmp, "positions.json"),
                           TRADE_LOG_FILE=os.path.join(self.tmp, "trade_log.json"))
        self.ex = FakeBotExchange()
        self.rm = RiskManager(bot.cfg)
        self.rm.set_exchange(self.ex)
        self.nt = FakeNotifier()
        self.eng = bot.ScannerEngine(self.ex, self.rm, self.nt)
        self.pos = self.rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80)

    def tick(self):
        self.eng._monitor_tick()

    def test_oco_still_open_position_stays(self):
        self.pos.details["oco_order_list_id"] = 5
        self.ex.open_orders = [{"orderId": 1}, {"orderId": 2}]
        self.tick()
        self.assertTrue(self.rm.has_position("AAAUSDT"))

    def test_oco_take_profit_uses_real_fill(self):
        self.pos.details["oco_order_list_id"] = 5
        self.ex.open_orders = []
        self.ex.fill = {"price": 105.0, "qty": 1.0, "type": "LIMIT_MAKER"}
        self.tick()
        self.assertFalse(self.rm.has_position("AAAUSDT"))
        row = read_json(self.bot.cfg.TRADE_LOG_FILE)[-1]
        self.assertEqual(row["reason"], "OCO_TAKE_PROFIT")
        self.assertAlmostEqual(row["exit_price"], 105.0)
        self.assertIn("AAAUSDT", self.eng._symbol_cooldowns)

    def test_oco_stop_loss_reason(self):
        self.pos.details["oco_order_list_id"] = 5
        self.ex.open_orders = []
        self.ex.fill = {"price": 98.5, "qty": 1.0, "type": "STOP_LOSS_LIMIT"}
        self.tick()
        self.assertEqual(read_json(self.bot.cfg.TRADE_LOG_FILE)[-1]["reason"], "OCO_STOP_LOSS")

    def test_api_failure_is_not_a_fill(self):
        self.pos.details["oco_order_list_id"] = 5
        self.ex.open_orders = None
        self.tick()
        self.assertTrue(self.rm.has_position("AAAUSDT"))

    def test_no_oco_means_no_inference(self):
        self.ex.open_orders = []
        self.tick()
        self.assertTrue(self.rm.has_position("AAAUSDT"))
        self.assertEqual(self.ex.strict_calls, 0)

    def test_oco_gone_without_fill_drops_link_keeps_position(self):
        self.pos.details["oco_order_list_id"] = 5
        self.ex.open_orders = []
        self.ex.fill = None
        # Even if replacement OCO fails on tick 1, stale OCO 5 is cleared and oco_needs_sync=True is persisted
        self.ex.oco_return = None
        self.tick()
        self.assertTrue(self.rm.has_position("AAAUSDT"))
        self.assertNotIn("oco_order_list_id", self.rm.get_position("AAAUSDT").details)
        self.assertTrue(self.rm.get_position("AAAUSDT").details.get("oco_needs_sync"))
        self.assertTrue(read_json(self.bot.cfg.POSITIONS_FILE)["AAAUSDT"]["details"].get("oco_needs_sync"))

        # Once OCO placement succeeds on next tick, exchange protection is automatically restored
        self.ex.oco_return = {"orderListId": 99}
        self.tick()
        self.assertEqual(self.rm.get_position("AAAUSDT").details.get("oco_order_list_id"), 99)
        self.assertFalse(self.rm.get_position("AAAUSDT").details.get("oco_needs_sync"))

    def test_close_sells_only_the_position(self):
        self.eng._close_position("AAAUSDT", self.pos, 100.0, "TEST")
        self.assertEqual(self.ex.sold, [1.0])      # not the 5.0 free balance

    def test_failed_sell_keeps_position_open(self):
        """If market_sell returns None (failed order), position must stay open in RiskManager."""
        self.ex.sell_return = None
        self.eng._close_position("AAAUSDT", self.pos, 100.0, "STOP_LOSS")
        self.assertTrue(self.rm.has_position("AAAUSDT"))
        self.assertEqual(len(self.nt.closed), 0)
        self.assertNotIn("AAAUSDT", self.eng._symbol_cooldowns)

    def test_oco_resynced_when_break_even_arms(self):
        """When price crosses Break-Even trigger while holding an OCO, _monitor_tick updates the OCO on Binance."""
        self.pos.details["oco_order_list_id"] = 5
        self.pos.take_profit = 110.0
        self.ex.open_orders = [{"orderId": 1}, {"orderId": 2}]
        self.ex.price = 103.0  # +3.0% gain triggers break-even (+2.2% threshold), still below TP (110.0)
        self.tick()
        self.assertEqual(len(self.ex.oco_created), 1)
        sym, qty, tp, sl = self.ex.oco_created[0]
        self.assertEqual(sym, "AAAUSDT")
        self.assertAlmostEqual(sl, 100.3, places=3)
        self.assertEqual(self.pos.details["oco_order_list_id"], 99)

    def test_partial_sell_retains_remaining_position_and_logs_realized_slice(self):
        """If market_sell partially executes (0.6 of 1.0), keep 0.4 open and log PARTIAL_ realized PnL."""
        self.ex.sell_return = {"fills": [{"price": "100", "qty": "0.6"}], "executedQty": "0.6"}
        self.eng._close_position("AAAUSDT", self.pos, 100.0, "STOP_LOSS")
        self.assertTrue(self.rm.has_position("AAAUSDT"))
        self.assertAlmostEqual(self.rm.get_position("AAAUSDT").quantity, 0.4, places=6)
        self.assertEqual(len(self.nt.closed), 0)
        row = read_json(self.bot.cfg.TRADE_LOG_FILE)[-1]
        self.assertEqual(row["reason"], "PARTIAL_STOP_LOSS")
        self.assertAlmostEqual(row["quantity"], 0.6, places=6)

    def test_partial_sell_dust_remainder_finalizes_cleanly(self):
        """If LOT_SIZE rounding leaves unsellable dust (e.g. 0.00986 out of 0.13986 with stepSize=0.01),
        is_sellable_qty returns False so the position closes cleanly without an infinite dust loop."""
        self.pos.quantity = 0.13986
        self.ex.is_sellable_qty = lambda s, q, px: q >= 0.01
        self.ex.sell_return = {"fills": [{"price": "100", "qty": "0.13"}], "executedQty": "0.13"}
        self.eng._close_position("AAAUSDT", self.pos, 100.0, "TAKE_PROFIT")
        self.assertFalse(self.rm.has_position("AAAUSDT"))
        row = read_json(self.bot.cfg.TRADE_LOG_FILE)[-1]
        self.assertEqual(row["reason"], "TAKE_PROFIT")
        self.assertAlmostEqual(row["quantity"], 0.13, places=6)

    def test_entry_aborts_on_unfilled_new_order(self):
        """Market buy returning status=NEW with executedQty=0 must never create a phantom position."""
        from scanner import ScanResult
        self.ex.buy_return = {"status": "NEW", "executedQty": "0.0", "cummulativeQuoteQty": "0.0", "fills": []}
        res = ScanResult(
            symbol="BBBUSDT", score=85.0, raw_score=80.0, pump_penalty=0.0,
            ema_score=25.0, rsi_score=25.0, vol_score=25.0, breakout_score=5.0, ob_score=5.0,
            close_price=50.0, rsi=18.0, volume_ratio=2.5, breakout_atr_ratio=0.0,
            bid_ask_ratio=1.4, atr=1.0, pct_change_24h=-5.0,
            reason="CAPITULATION", last_closed_time=1000, timeframe="15m"
        )
        self.eng._execute_entry(res)
        self.assertFalse(self.rm.has_position("BBBUSDT"))

    def test_oco_replacement_and_cancellation_failure_retries_next_tick(self):
        """If OCO cancellation or replacement fails, oco_needs_sync stays True and retries on the next tick."""
        self.pos.details["oco_order_list_id"] = 5
        self.pos.take_profit = 110.0
        self.ex.open_orders = [{"orderId": 1}, {"orderId": 2}]
        self.ex.price = 103.0  # triggers Break-Even

        # Tick 1: cancel_open_orders fails -> keeps old OCO id 5 and marks oco_needs_sync=True
        self.ex.cancel_return = False
        self.tick()
        self.assertEqual(self.pos.details.get("oco_order_list_id"), 5)
        self.assertTrue(self.pos.details.get("oco_needs_sync"))
        self.assertEqual(len(self.ex.oco_created), 0)

        # Tick 2: cancel succeeds, but create_oco_sell returns None -> oco_needs_sync stays True
        self.ex.cancel_return = True
        self.ex.oco_return = None
        self.tick()
        self.assertIsNone(self.pos.details.get("oco_order_list_id"))
        self.assertTrue(self.pos.details.get("oco_needs_sync"))
        self.assertEqual(len(self.ex.oco_created), 1)

        # Tick 3: create_oco_sell succeeds -> oco_order_list_id=99 and oco_needs_sync=False
        self.ex.oco_return = {"orderListId": 99}
        self.tick()
        self.assertEqual(self.pos.details.get("oco_order_list_id"), 99)
        self.assertFalse(self.pos.details.get("oco_needs_sync"))
        self.assertEqual(len(self.ex.oco_created), 2)

    def test_oco_sync_deferred_near_stop_or_tp_retries_next_tick(self):
        """If price is too close to SL/TP when Break-Even arms, OCO sync is deferred and retried on the next tick."""
        self.pos.details["oco_order_list_id"] = 5
        self.pos.take_profit = 103.1
        self.ex.open_orders = [{"orderId": 1}, {"orderId": 2}]

        # Tick 1: price is 103.0 (within 0.2% of TP 103.1, below TP so action=="HOLD") -> Break-Even arms, OCO sync deferred
        self.ex.price = 103.0
        self.tick()
        self.assertEqual(len(self.ex.oco_created), 0)
        self.assertTrue(self.pos.details.get("oco_needs_sync"))
        self.assertEqual(self.pos.details.get("oco_order_list_id"), 5)

        # Tick 2: price settles to 102.6 (safe distance from TP 103.1 and above trailing stop 102.28; stop_loss doesn't change on tick 2)
        self.ex.price = 102.6
        self.tick()
        self.assertEqual(len(self.ex.oco_created), 1)
        self.assertEqual(self.pos.details.get("oco_order_list_id"), 99)
        self.assertFalse(self.pos.details.get("oco_needs_sync"))

    def test_telegram_timestamps_and_execution_times(self):
        """Verify TelegramNotifier formats timestamps in Europe/Belgrade (CET UTC+1 / CEST UTC+2)
        and uses actual Binance execution timestamps."""
        from notifier import TelegramNotifier
        cfg = make_cfg(ENABLE_TELEGRAM=True, TELEGRAM_TOKEN="t", TELEGRAM_CHAT_ID="c",
                       DISPLAY_TIMEZONE="", DISPLAY_TZ_OFFSET_HOURS=1)
        nt = TelegramNotifier(cfg)
        sent = []
        nt.send = lambda msg, parse_mode=None: sent.append(msg) or True
        nt.trade_opened("AAAUSDT", "BUY", 100.0, 1.0, 95.0, 105.0, timeframe="15m", open_time=0.0)
        self.assertIn("1970-01-01 01:00:00 (UTC+1)", sent[-1])
        nt.trade_closed("AAAUSDT", "TAKE_PROFIT", 100.0, 102.0, 2.0, duration_sec=3600, pnl_usdt=2.0,
                        open_time=0.0, close_time=3600.0)
        self.assertIn("1970-01-01 01:00:00 (UTC+1)", sent[-1])
        self.assertIn("1970-01-01 02:00:00 (UTC+1)", sent[-1])

        # Verify DST-aware Europe/Belgrade (2026-07-01 12:00:00 UTC -> 14:00:00 CEST / UTC+2;
        # 2026-11-12 12:00:00 UTC -> 13:00:00 CET / UTC+1)
        nt_dst = TelegramNotifier(make_cfg(ENABLE_TELEGRAM=True, TELEGRAM_TOKEN="t", TELEGRAM_CHAT_ID="c",
                                           DISPLAY_TIMEZONE="Europe/Belgrade", DISPLAY_TZ_OFFSET_HOURS=1))
        summer_ts = pd.Timestamp("2026-07-01 12:00:00", tz="UTC").timestamp()
        winter_ts = pd.Timestamp("2026-11-12 12:00:00", tz="UTC").timestamp()
        self.assertIn("2026-07-01 14:00:00 (UTC+2)", nt_dst._format_ts(summer_ts))
        self.assertIn("2026-11-12 13:00:00 (UTC+1)", nt_dst._format_ts(winter_ts))

    def _make_live_stack(self, client_overrides=None):
        """Wire real ScannerEngine + real BinanceConnector + real RiskManager against an offline FakeClient."""
        import exchange
        from risk_manager import RiskManager

        sub_dir = tempfile.mkdtemp(dir=self.tmp)
        os.chdir(sub_dir)

        fc = FakeClient()
        fc.balances = [
            {"asset": "USDT", "free": "100", "locked": "0"},
            {"asset": "AAA", "free": "1.0", "locked": "0"},
            {"asset": "BBB", "free": "0.5", "locked": "0"},
        ]
        fc.get_symbol_info = lambda s: {
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                {"filterType": "MIN_NOTIONAL", "minNotional": "10.0"},
            ]
        }
        def _fake_cancel_open(symbol):
            fc.open_orders = []
            return []
        def _fake_create_oco(**kw):
            fc.oco_calls.append(kw)
            fc.open_orders.append({"orderListId": 7, "orderId": 701, "status": "NEW"})
            return {"orderListId": 7}
        fc.cancel_open_orders = _fake_cancel_open
        fc.create_oco_order = _fake_create_oco
        if client_overrides:
            for k, v in client_overrides.items():
                setattr(fc, k, v)

        cfg = make_cfg(
            POSITIONS_FILE=os.path.join(sub_dir, "positions.json"),
            TRADE_LOG_FILE=os.path.join(sub_dir, "trade_log.json"),
            MAX_RETRIES=1, RETRY_DELAY=0, USE_QUOTE_ORDER_QTY=True, USE_EXCHANGE_OCO=True,
        )
        orig_client = exchange.Client
        exchange.Client = lambda *a, **k: fc
        try:
            conn = exchange.BinanceConnector(cfg)
        finally:
            exchange.Client = orig_client
        self.bot.cfg = cfg
        rm = RiskManager(cfg)
        rm.set_exchange(conn)
        nt = FakeNotifier()
        eng = self.bot.ScannerEngine(conn, rm, nt)
        return fc, conn, rm, nt, eng, cfg

    def test_close_defers_when_oco_cancel_fails_and_preserves_oco_id(self):
        """If cancel_open_orders returns False, _close_position must preserve oco_order_list_id and NOT call market_sell."""
        self.pos.details["oco_order_list_id"] = 5
        self.ex.cancel_return = False
        self.eng._close_position("AAAUSDT", self.pos, 95.0, "STOP_LOSS")
        self.assertEqual(self.ex.sold, [])
        self.assertTrue(self.rm.has_position("AAAUSDT"))
        self.assertEqual(self.rm.get_position("AAAUSDT").details.get("oco_order_list_id"), 5)

        # Next attempt when OCO cancellation succeeds should sell cleanly
        self.ex.cancel_return = True
        self.eng._close_position("AAAUSDT", self.pos, 95.0, "STOP_LOSS")
        self.assertEqual(self.ex.sold, [1.0])
        self.assertFalse(self.rm.has_position("AAAUSDT"))

    def test_unresolved_sell_persisted_and_reconciled_without_duplicate_sell(self):
        """A NEW sell whose cancel fails must persist pending_sell_client_oid and never issue a 2nd market_sell across ticks/restarts."""
        sell_calls = []
        order_state = {"status": "NEW", "executedQty": "0.0", "cummulativeQuoteQty": "0.0"}

        def fake_market_sell(**kw):
            sell_calls.append(kw)
            return dict(order_state, symbol=kw["symbol"], clientOrderId=kw["newClientOrderId"])

        def fake_get_order(symbol, origClientOrderId):
            return dict(order_state, symbol=symbol, clientOrderId=origClientOrderId)

        def failing_cancel(symbol, origClientOrderId):
            raise RuntimeError("cancel failed")

        fc, conn, rm, nt, eng, cfg = self._make_live_stack({
            "order_market_sell": fake_market_sell,
            "get_order": fake_get_order,
            "cancel_order": failing_cancel,
        })
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80)
        fc.price = 95.0

        # Tick 1 / Exit attempt 1: submits 1 market_sell which stays NEW; persists pending_sell_client_oid
        eng._close_position("AAAUSDT", pos, 95.0, "STOP_LOSS")
        self.assertEqual(len(sell_calls), 1)
        self.assertTrue(rm.has_position("AAAUSDT"))
        persisted = read_json(cfg.POSITIONS_FILE)["AAAUSDT"]["details"].get("pending_sell_client_oid")
        self.assertEqual(persisted, sell_calls[0]["newClientOrderId"])

        # Simulate process restart loading positions.json while order is still NEW
        from risk_manager import RiskManager
        rm2 = RiskManager(cfg)
        rm2.set_exchange(conn)
        eng2 = self.bot.ScannerEngine(conn, rm2, nt)
        eng2._monitor_tick()
        self.assertEqual(len(sell_calls), 1)  # MUST NOT submit a second sell!
        self.assertTrue(rm2.has_position("AAAUSDT"))

        # Now order settles FILLED on Binance -> monitor tick reconciles without another sell
        order_state.update({
            "status": "FILLED", "executedQty": "1.0",
            "cummulativeQuoteQty": "95.0", "updateTime": 1_700_000_000_000,
        })
        eng2._monitor_tick()
        self.assertEqual(len(sell_calls), 1)
        self.assertFalse(rm2.has_position("AAAUSDT"))
        self.assertEqual(len(nt.closed), 1)
        self.assertAlmostEqual(read_json(cfg.TRADE_LOG_FILE)[-1]["exit_price"], 95.0)

    def test_unresolved_buy_persisted_and_reconciled_before_duplicate_entry(self):
        """A PARTIALLY_FILLED/NEW buy whose cancel fails must persist in scanner_state.json,
        refuse duplicate entry on subsequent scans, and finalize once reconciled terminal."""
        from scanner import ScanResult
        buy_calls = []
        order_state = {"status": "PARTIALLY_FILLED", "executedQty": "0.4", "cummulativeQuoteQty": "8.0"}

        def fake_market_buy(**kw):
            buy_calls.append(kw)
            return dict(order_state, symbol=kw["symbol"], clientOrderId=kw["newClientOrderId"])

        def fake_get_order(symbol, origClientOrderId):
            return dict(order_state, symbol=symbol, clientOrderId=origClientOrderId)

        def failing_cancel(symbol, origClientOrderId):
            raise RuntimeError("cancel timeout")

        fc, conn, rm, nt, eng, cfg = self._make_live_stack({
            "price": 20.0,
            "order_market_buy": fake_market_buy,
            "get_order": fake_get_order,
            "cancel_order": failing_cancel,
        })
        cfg.MAX_OPEN_TRADES = 1  # Explicitly test single-slot pending-buy scan guard
        res = ScanResult(
            symbol="BBBUSDT", score=85.0, raw_score=80.0, pump_penalty=0.0,
            ema_score=25.0, rsi_score=25.0, vol_score=25.0, breakout_score=5.0, ob_score=5.0,
            close_price=20.0, rsi=18.0, volume_ratio=2.5, breakout_atr_ratio=0.0,
            bid_ask_ratio=1.4, atr=0.5, pct_change_24h=-5.0,
            reason="CAPITULATION", last_closed_time=1000, timeframe="15m"
        )

        # Entry attempt leaves unresolved PARTIALLY_FILLED buy persisted in scanner_state.json
        eng._execute_entry(res)
        self.assertEqual(len(buy_calls), 1)
        self.assertFalse(rm.has_position("BBBUSDT"))
        self.assertEqual(eng._pending_buy_count(), 1)
        self.assertIn("BBBUSDT", read_json("scanner_state.json")["pending_buys"])

        # Subsequent direct entry, scan tick, or restart must NOT issue a duplicate buy while unresolved
        eng2 = self.bot.ScannerEngine(conn, rm, nt)
        self.assertEqual(eng2._pending_buy_count(), 1)
        eng2._execute_entry(res)
        eng2.scanner.check_btc_regime = lambda: (_ for _ in ()).throw(AssertionError("must not scan while buy is pending"))
        eng2._scan_tick()
        self.assertEqual(len(buy_calls), 1)

        # Binance later confirms CANCELED remainder with 0.4 filled -> monitor tick reconciles and opens position
        order_state.update({"status": "CANCELED", "executedQty": "0.4", "cummulativeQuoteQty": "8.0"})
        eng2._monitor_tick()
        self.assertEqual(len(buy_calls), 1)
        self.assertEqual(eng2._pending_buy_count(), 0)
        self.assertTrue(rm.has_position("BBBUSDT"))
        self.assertAlmostEqual(rm.get_position("BBBUSDT").quantity, 0.4, places=6)
        self.assertEqual(rm.get_position("BBBUSDT").details.get("oco_order_list_id"), 7)

    def test_oco_partial_fill_uses_fill_qty_and_retains_remainder(self):
        """Partial OCO fill (via orderListId) must call partial_close_position with fill['qty'] and retain remainder."""
        t0 = 1_700_000_000_000
        fc, conn, rm, nt, eng, cfg = self._make_live_stack()
        fc.price = 104.0
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80)
        pos.open_time = (t0 - 60_000) / 1000.0
        pos.take_profit = 105.0
        pos.details["oco_order_list_id"] = 77
        rm.persist_positions()

        fc.orders = [
            # Unrelated manual fill must be ignored
            {"side": "SELL", "status": "FILLED", "orderListId": 999, "orderId": 500,
             "updateTime": t0 + 10_000, "executedQty": "1.0", "cummulativeQuoteQty": "110.0", "type": "MARKET"},
            # Partial fill on our OCO orderListId=77
            {"side": "SELL", "status": "FILLED", "orderListId": 77, "orderId": 771,
             "updateTime": t0 + 5000, "executedQty": "0.6", "cummulativeQuoteQty": "63.0", "type": "LIMIT_MAKER"},
            {"side": "SELL", "status": "EXPIRED", "orderListId": 77, "orderId": 772,
             "updateTime": t0 + 5000, "executedQty": "0", "cummulativeQuoteQty": "0", "type": "STOP_LOSS_LIMIT"},
        ]
        fc.get_order_list = lambda orderListId: {
            "orderListId": orderListId, "listOrderStatus": "ALL_DONE",
            "orders": [{"orderId": 771}, {"orderId": 772}],
        }

        eng._monitor_tick()
        self.assertTrue(rm.has_position("AAAUSDT"))
        rem_pos = rm.get_position("AAAUSDT")
        self.assertAlmostEqual(rem_pos.quantity, 0.4, places=6)
        self.assertTrue(rem_pos.details.get("oco_needs_sync"))
        self.assertIsNone(rem_pos.details.get("oco_order_list_id"))
        row = read_json(cfg.TRADE_LOG_FILE)[-1]
        self.assertEqual(row["reason"], "PARTIAL_OCO_TAKE_PROFIT")
        self.assertAlmostEqual(row["quantity"], 0.6, places=6)
        self.assertAlmostEqual(row["exit_price"], 105.0, places=4)

    def test_monitor_does_not_clear_in_flight_submitting_buy_race(self):
        """Concurrent _reconcile_pending_buys() during in-flight buy submission must never wipe
        pending_buys even if Binance does not yet know the order (-2013)."""
        import threading
        from binance.exceptions import BinanceAPIException
        from scanner import ScanResult

        buy_calls = []
        get_order_calls = []
        state_during_buy = {}

        def make_not_found():
            err = BinanceAPIException.__new__(BinanceAPIException)
            Exception.__init__(err, "Order does not exist")
            err.code = -2013
            return err

        fc, conn, rm, nt, eng, cfg = self._make_live_stack()
        fc.price = 20.0

        def fake_get_order(symbol, origClientOrderId):
            get_order_calls.append(origClientOrderId)
            # Before Binance registers the timed-out order on the very first timeout reconciliation check,
            # simulate -2013 if in-flight; after submission completes, simulate Binance having accepted it!
            if state_during_buy.get("submitted"):
                return {
                    "symbol": symbol, "clientOrderId": origClientOrderId,
                    "status": "FILLED", "executedQty": "1.0",
                    "cummulativeQuoteQty": "20.0", "updateTime": 1_700_000_000_000,
                }
            raise make_not_found()

        def fake_market_buy(**kw):
            buy_calls.append(kw)
            # Persist shows state == 'SUBMITTING' BEFORE HTTP call completes
            state_during_buy["disk_state"] = read_json("scanner_state.json")["pending_buys"]["BBBUSDT"]["state"]
            # Trigger concurrent monitor reconciliation from another thread while buy is STILL in flight
            t = threading.Thread(target=eng._reconcile_pending_buys)
            t.start()
            t.join(timeout=2)
            state_during_buy["after_race_pending"] = eng._pending_buy_count()
            # Simulate order actually reaching Binance and timing out on HTTP response
            state_during_buy["submitted"] = True
            raise RuntimeError("Read timed out after Binance accepted order")

        fc.order_market_buy = fake_market_buy
        fc.get_order = fake_get_order

        res = ScanResult(
            symbol="BBBUSDT", score=85.0, raw_score=80.0, pump_penalty=0.0,
            ema_score=25.0, rsi_score=25.0, vol_score=25.0, breakout_score=5.0, ob_score=5.0,
            close_price=20.0, rsi=18.0, volume_ratio=2.5, breakout_atr_ratio=0.0,
            bid_ask_ratio=1.4, atr=0.5, pct_change_24h=-5.0,
            reason="CAPITULATION", last_closed_time=1000, timeframe="15m"
        )
        eng._execute_entry(res)

        self.assertEqual(state_during_buy["disk_state"], "SUBMITTING")
        self.assertEqual(state_during_buy["after_race_pending"], 1)  # monitor MUST NOT have wiped it mid-flight
        self.assertEqual(len(buy_calls), 1)
        # Reconciled cleanly once fake_market_buy timed out and get_order found the FILLED order
        self.assertEqual(eng._pending_buy_count(), 0)
        self.assertTrue(rm.has_position("BBBUSDT"))

    def test_crash_after_open_position_before_clearing_pending_buy_preserves_oco_sync(self):
        """Position must be persisted in positions.json BEFORE clearing pending_buys; on restart with both
        present and no OCO yet, _reconcile_pending_buys clears pending_buys and preserves oco_needs_sync."""
        from scanner import ScanResult

        fc, conn, rm, nt, eng, cfg = self._make_live_stack()
        fc.price = 20.0
        saw_pending_during_open = []
        orig_open = rm.open_position

        def spy_open_position(*a, **kw):
            # When open_position() executes, scanner_state.json MUST still retain pending_buys["BBBUSDT"]
            saw_pending_during_open.append("BBBUSDT" in read_json("scanner_state.json")["pending_buys"])
            return orig_open(*a, **kw)

        rm.open_position = spy_open_position
        fc.order_market_buy = lambda **kw: {
            "symbol": kw["symbol"], "clientOrderId": kw["newClientOrderId"],
            "status": "FILLED", "executedQty": "1.0", "cummulativeQuoteQty": "20.0",
        }
        # Simulate crash right AFTER open_position saved positions.json, BEFORE _clear_pending_buy cleared disk
        orig_clear = eng._clear_pending_buy
        eng._clear_pending_buy = lambda s: (_ for _ in ()).throw(RuntimeError("simulated power loss"))

        res = ScanResult(
            symbol="BBBUSDT", score=85.0, raw_score=80.0, pump_penalty=0.0,
            ema_score=25.0, rsi_score=25.0, vol_score=25.0, breakout_score=5.0, ob_score=5.0,
            close_price=20.0, rsi=18.0, volume_ratio=2.5, breakout_atr_ratio=0.0,
            bid_ask_ratio=1.4, atr=0.5, pct_change_24h=-5.0,
            reason="CAPITULATION", last_closed_time=1000, timeframe="15m"
        )
        with self.assertRaises(RuntimeError):
            eng._execute_entry(res)

        self.assertEqual(saw_pending_during_open, [True])
        # Both positions.json and scanner_state.json exist on disk after the simulated crash
        self.assertIn("BBBUSDT", read_json(cfg.POSITIONS_FILE))
        self.assertIn("BBBUSDT", read_json("scanner_state.json")["pending_buys"])

        # Restart process cleanly: loads both files, reconciles, clears pending_buys, places protective OCO
        from risk_manager import RiskManager
        rm2 = RiskManager(cfg)
        rm2.set_exchange(conn)
        eng2 = self.bot.ScannerEngine(conn, rm2, nt)
        eng2._monitor_tick()

        self.assertEqual(eng2._pending_buy_count(), 0)
        self.assertTrue(rm2.has_position("BBBUSDT"))
        self.assertEqual(rm2.get_position("BBBUSDT").details.get("oco_order_list_id"), 7)

    def test_entry_aborts_if_scanner_state_persistence_fails(self):
        """If saving scanner_state.json fails, _execute_entry must roll back in-memory locks
        and abort BEFORE calling order_market_buy."""
        from unittest.mock import patch
        from scanner import ScanResult

        fc, conn, rm, nt, eng, cfg = self._make_live_stack()
        buy_calls = []
        fc.order_market_buy = lambda **kw: buy_calls.append(kw) or {}

        orig_replace = os.replace

        def fail_scanner_state(src, dst):
            if os.path.basename(str(dst)) == "scanner_state.json":
                raise OSError("disk full")
            return orig_replace(src, dst)

        res = ScanResult(
            symbol="BBBUSDT", score=85.0, raw_score=80.0, pump_penalty=0.0,
            ema_score=25.0, rsi_score=25.0, vol_score=25.0, breakout_score=5.0, ob_score=5.0,
            close_price=20.0, rsi=18.0, volume_ratio=2.5, breakout_atr_ratio=0.0,
            bid_ask_ratio=1.4, atr=0.5, pct_change_24h=-5.0,
            reason="CAPITULATION", last_closed_time=1000, timeframe="15m"
        )
        with patch("bot.os.replace", side_effect=fail_scanner_state):
            eng._execute_entry(res)

        self.assertEqual(buy_calls, [])
        self.assertEqual(eng._pending_buy_count(), 0)
        self.assertEqual(len(eng._in_flight_buys), 0)
        self.assertEqual(rm.open_count(), 0)

    def test_position_open_rolls_back_and_retains_pending_buy_if_positions_save_fails(self):
        """If writing positions.json fails after a filled buy, RiskManager.open_position must roll back
        and pending_buys must remain locked so reconciliation recovers the trade once disk recovers."""
        from unittest.mock import patch
        from scanner import ScanResult

        fc, conn, rm, nt, eng, cfg = self._make_live_stack()
        fc.price = 20.0
        filled_order = {
            "symbol": "BBBUSDT", "clientOrderId": None, "status": "FILLED",
            "executedQty": "1.0", "cummulativeQuoteQty": "20.0", "transactTime": 1_700_000_000_000,
        }

        def fake_buy(**kw):
            o = dict(filled_order)
            o["clientOrderId"] = kw["newClientOrderId"]
            return o

        fc.order_market_buy = fake_buy
        fc.get_order = lambda symbol, origClientOrderId: {**filled_order, "clientOrderId": origClientOrderId}

        orig_replace = os.replace

        def fail_positions_save(src, dst):
            if os.path.basename(str(dst)) == os.path.basename(cfg.POSITIONS_FILE):
                raise OSError("disk full")
            return orig_replace(src, dst)

        res = ScanResult(
            symbol="BBBUSDT", score=85.0, raw_score=80.0, pump_penalty=0.0,
            ema_score=25.0, rsi_score=25.0, vol_score=25.0, breakout_score=5.0, ob_score=5.0,
            close_price=20.0, rsi=18.0, volume_ratio=2.5, breakout_atr_ratio=0.0,
            bid_ask_ratio=1.4, atr=0.5, pct_change_24h=-5.0,
            reason="CAPITULATION", last_closed_time=1000, timeframe="15m"
        )
        with patch("risk_manager.os.replace", side_effect=fail_positions_save):
            eng._execute_entry(res)

        self.assertFalse(rm.has_position("BBBUSDT"))
        self.assertFalse(os.path.exists(cfg.POSITIONS_FILE))
        self.assertEqual(eng._pending_buy_count(), 1)
        self.assertIn("BBBUSDT", read_json("scanner_state.json")["pending_buys"])

        # Once disk recovers, reconciliation recovers the fill cleanly and clears pending_buys
        eng._reconcile_pending_buys()
        self.assertTrue(rm.has_position("BBBUSDT"))
        self.assertEqual(eng._pending_buy_count(), 0)
        self.assertIn("BBBUSDT", read_json(cfg.POSITIONS_FILE))

    def test_close_position_aborts_before_market_sell_if_persist_fails(self):
        """If persisting pending_sell_client_oid to positions.json fails, _close_position must refuse
        to submit market_sell so exits cannot execute unrecorded."""
        from unittest.mock import patch

        fc, conn, rm, nt, eng, cfg = self._make_live_stack()
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0)
        self.assertIsNotNone(pos)

        sell_calls = []
        fc.order_market_sell = lambda **kw: sell_calls.append(kw) or {}
        orig_replace = os.replace

        def fail_positions_save(src, dst):
            if os.path.basename(str(dst)) == os.path.basename(cfg.POSITIONS_FILE):
                raise OSError("read-only filesystem")
            return orig_replace(src, dst)

        with patch("risk_manager.os.replace", side_effect=fail_positions_save):
            eng._close_position("AAAUSDT", pos, 94.0, "STOP_LOSS")

        self.assertEqual(sell_calls, [])
        self.assertTrue(rm.has_position("AAAUSDT"))
        self.assertIsNone(pos.details.get("pending_sell_client_oid"))

    def test_restart_submitting_buy_survives_single_not_found_and_recovers_or_clears_after_grace(self):
        """Restarted state with SUBMITTING must not clear on the first -2013 NOT_FOUND; it recovers late
        fills and only clears after both SUBMITTING_NOT_FOUND_CONFIRMATIONS and grace window elapse."""
        from binance.exceptions import BinanceAPIException

        def make_not_found():
            err = BinanceAPIException.__new__(BinanceAPIException)
            Exception.__init__(err, "Order does not exist")
            err.code = -2013
            return err

        fc, conn, rm, nt, _, cfg = self._make_live_stack()
        fc.price = 20.0
        with open("scanner_state.json", "w") as f:
            json.dump({
                "prev_high_scores": {},
                "curr_high_scores": {},
                "pending_buys": {
                    "BBBUSDT": {
                        "symbol": "BBBUSDT", "client_oid": "CB_BUY_CRASH_1", "state": "SUBMITTING",
                        "created_at": time.time() - 25.0, "atr": 0.5, "reason": "CAPITULATION", "score": 85.0,
                    }
                },
            }, f)

        get_calls = {"n": 0}

        def delayed_order_lookup(symbol, origClientOrderId):
            get_calls["n"] += 1
            if get_calls["n"] == 1:
                raise make_not_found()
            return {
                "symbol": symbol, "clientOrderId": origClientOrderId, "status": "FILLED",
                "executedQty": "1.0", "cummulativeQuoteQty": "20.0", "updateTime": 1_700_000_000_000,
            }

        fc.get_order = delayed_order_lookup
        eng2 = self.bot.ScannerEngine(conn, rm, nt)

        # First -2013 after restart must retain the SUBMITTING lock
        eng2._reconcile_pending_buys()
        self.assertEqual(eng2._pending_buy_count(), 1)
        self.assertFalse(rm.has_position("BBBUSDT"))
        saved = read_json("scanner_state.json")["pending_buys"]["BBBUSDT"]
        self.assertEqual(saved["state"], "SUBMITTING")
        self.assertEqual(saved["not_found_checks"], 1)

        # Second check sees delayed Binance FILLED order and opens position safely
        eng2._reconcile_pending_buys()
        self.assertTrue(rm.has_position("BBBUSDT"))
        self.assertEqual(eng2._pending_buy_count(), 0)

        # Now test permanent NOT_FOUND: requires BOTH >= confirmations AND >= grace window
        with open("scanner_state.json", "w") as f:
            json.dump({
                "prev_high_scores": {},
                "curr_high_scores": {},
                "pending_buys": {
                    "CCCUSDT": {
                        "symbol": "CCCUSDT", "client_oid": "CB_BUY_LOST_2", "state": "SUBMITTING",
                        "created_at": time.time(), "atr": 0.5, "reason": "CAPITULATION", "score": 85.0,
                    }
                },
            }, f)
        fc.get_order = lambda symbol, origClientOrderId: (_ for _ in ()).throw(make_not_found())
        eng3 = self.bot.ScannerEngine(conn, rm, nt)

        eng3._reconcile_pending_buys()  # check 1, age < grace
        eng3._reconcile_pending_buys()  # check 2 >= 2, STILL age < grace
        self.assertEqual(eng3._pending_buy_count(), 1)
        self.assertEqual(read_json("scanner_state.json")["pending_buys"]["CCCUSDT"]["not_found_checks"], 2)

        # Advance past grace window and confirm once more -> clears lock
        eng3._pending_buys["CCCUSDT"]["created_at"] = time.time() - (cfg.SUBMITTING_RECOVERY_GRACE_SEC + 5.0)
        eng3._reconcile_pending_buys()
        self.assertEqual(eng3._pending_buy_count(), 0)

    def test_oco_persist_failure_cancels_exchange_oco_and_prevents_untracked_oco(self):
        """If saving oco_order_list_id fails after create_oco_sell succeeds, the bot must cancel
        the exchange OCO (not leave an untracked OCO live), and _sync_oco_stop must check open
        orders before placing any replacement OCO."""
        from unittest.mock import patch
        from scanner import ScanResult

        fc, conn, rm, nt, eng, cfg = self._make_live_stack()
        fc.price = 20.0
        fc.order_market_buy = lambda **kw: {
            "symbol": kw["symbol"], "clientOrderId": kw["newClientOrderId"],
            "status": "FILLED", "executedQty": "1.0", "cummulativeQuoteQty": "20.0",
            "transactTime": int(time.time() * 1000),
        }

        cancel_calls = []
        orig_cancel = fc.cancel_open_orders

        def spy_cancel(symbol):
            cancel_calls.append(symbol)
            return orig_cancel(symbol)

        fc.cancel_open_orders = spy_cancel

        save_calls = {"n": 0}
        orig_replace = os.replace

        def fail_second_positions_write(src, dst):
            if os.path.basename(str(dst)) == os.path.basename(cfg.POSITIONS_FILE):
                save_calls["n"] += 1
                # Allow initial open_position save (#1), fail OCO metadata save (#2)
                if save_calls["n"] == 2:
                    raise OSError("disk full during OCO persist")
            return orig_replace(src, dst)

        res = ScanResult(
            symbol="BBBUSDT", score=85.0, raw_score=80.0, pump_penalty=0.0,
            ema_score=25.0, rsi_score=25.0, vol_score=25.0, breakout_score=5.0, ob_score=5.0,
            close_price=20.0, rsi=18.0, volume_ratio=2.5, breakout_atr_ratio=0.0,
            bid_ask_ratio=1.4, atr=0.5, pct_change_24h=-5.0,
            reason="CAPITULATION", last_closed_time=1000, timeframe="15m"
        )
        with patch("risk_manager.os.replace", side_effect=fail_second_positions_write):
            eng._execute_entry(res)

        pos = rm.get_position("BBBUSDT")
        self.assertIsNotNone(pos)
        # Unpersisted exchange OCO must have been cancelled and cleared cleanly
        self.assertEqual(cancel_calls, ["BBBUSDT"])
        self.assertEqual(fc.open_orders, [])
        self.assertIsNone(pos.details.get("oco_order_list_id"))
        self.assertTrue(pos.details.get("oco_needs_sync"))

        # Disk recovers: next _monitor_tick places and persists OCO cleanly
        eng._monitor_tick()
        self.assertEqual(pos.details.get("oco_order_list_id"), 7)
        self.assertFalse(pos.details.get("oco_needs_sync"))
        self.assertEqual(read_json(cfg.POSITIONS_FILE)["BBBUSDT"]["details"]["oco_order_list_id"], 7)

        # Also test _sync_oco_stop when oco_order_list_id is None but an untracked OCO sits on Binance
        # and cancellation fails: it must adopt the existing orderListId instead of placing a duplicate.
        pos.details.pop("oco_order_list_id", None)
        pos.details["oco_needs_sync"] = True
        fc.open_orders = [{"orderListId": 55, "orderId": 550, "status": "NEW"}]
        oco_count_before = len(fc.oco_calls)
        with patch.object(conn, "cancel_open_orders", return_value=False):
            eng._sync_oco_stop("BBBUSDT", pos, 20.0)
        self.assertEqual(len(fc.oco_calls), oco_count_before)
        self.assertEqual(pos.details.get("oco_order_list_id"), 55)
        self.assertTrue(pos.details.get("oco_needs_sync"))

    def test_full_sell_persist_failure_preserves_lock_and_prevents_duplicate_trade_log_on_restart(self):
        """If saving positions.json fails after a full sell executes on Binance, the position and
        pending_sell_client_oid stay recoverable and restart reconciliation commits ONCE without
        duplicating trade_log.json or double-counting consecutive_losses."""
        from unittest.mock import patch
        from risk_manager import RiskManager

        fc, conn, rm, nt, eng, cfg = self._make_live_stack()
        fc.price = 94.0
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80)
        self.assertIsNotNone(pos)

        sold_oid = []

        def fake_market_sell(**kw):
            oid = kw["newClientOrderId"]
            sold_oid.append(oid)
            return {
                "symbol": "AAAUSDT", "clientOrderId": oid, "orderId": 888,
                "status": "FILLED", "executedQty": "1.0",
                "cummulativeQuoteQty": "94.0", "transactTime": 1_700_000_100_000,
            }

        fc.order_market_sell = fake_market_sell
        fc.get_order = lambda symbol, origClientOrderId: {
            "symbol": symbol, "clientOrderId": origClientOrderId, "orderId": 888,
            "status": "FILLED", "executedQty": "1.0",
            "cummulativeQuoteQty": "94.0", "updateTime": 1_700_000_100_000,
        }

        orig_replace = os.replace

        def fail_second_positions_write(src, dst):
            # Allow the pre-sell save (#1 with pending_sell_client_oid), fail the final close removal save (#2)
            if os.path.basename(str(dst)) == os.path.basename(cfg.POSITIONS_FILE):
                if getattr(fail_second_positions_write, "calls", 0) >= 1:
                    raise OSError("disk full on final close")
                fail_second_positions_write.calls = getattr(fail_second_positions_write, "calls", 0) + 1
            return orig_replace(src, dst)

        with patch("risk_manager.os.replace", side_effect=fail_second_positions_write):
            eng._close_position("AAAUSDT", pos, 94.0, "STOP_LOSS")

        # Position stayed recoverable in memory & on disk, and premature close alert was NOT sent
        self.assertEqual(len(sold_oid), 1)
        self.assertTrue(rm.has_position("AAAUSDT"))
        self.assertEqual(len(nt.closed), 0)
        self.assertEqual(read_json(cfg.POSITIONS_FILE)["AAAUSDT"]["details"]["pending_sell_client_oid"], sold_oid[0])

        # Restart after disk recovers: must reconcile the filled order, remove positions.json entry,
        # and keep EXACTLY 1 trade log entry & consecutive_losses == 1 (no double-counting!).
        rm2 = RiskManager(cfg)
        rm2.set_exchange(conn)
        nt2 = FakeNotifier()
        eng2 = self.bot.ScannerEngine(conn, rm2, nt2)
        eng2._monitor_tick()

        self.assertFalse(rm2.has_position("AAAUSDT"))
        self.assertEqual(len(sold_oid), 1)  # no duplicate sell order submitted
        self.assertEqual(len(nt2.closed), 1)
        self.assertEqual(rm2.consecutive_losses, 1)
        trades = read_json(cfg.TRADE_LOG_FILE)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["fill_id"], sold_oid[0])

    def test_partial_sell_persist_failure_rolls_back_and_retries_without_double_subtraction(self):
        """If saving positions.json fails during partial_close_position, quantity must roll back so a
        restart does NOT subtract the partial fill twice or log duplicate PARTIAL_ trade entries."""
        from unittest.mock import patch
        from risk_manager import RiskManager

        fc, conn, rm, nt, eng, cfg = self._make_live_stack()
        fc.price = 94.0
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80)
        self.assertIsNotNone(pos)

        sold_oid = []

        def fake_partial_sell(**kw):
            oid = kw["newClientOrderId"]
            sold_oid.append(oid)
            return {
                "symbol": "AAAUSDT", "clientOrderId": oid, "orderId": 889,
                "status": "EXPIRED", "executedQty": "0.6",
                "cummulativeQuoteQty": "56.4", "transactTime": 1_700_000_200_000,
            }

        fc.order_market_sell = fake_partial_sell
        fc.get_order = lambda symbol, origClientOrderId: {
            "symbol": symbol, "clientOrderId": origClientOrderId, "orderId": 889,
            "status": "EXPIRED", "executedQty": "0.6",
            "cummulativeQuoteQty": "56.4", "updateTime": 1_700_000_200_000,
        }

        orig_replace = os.replace

        def fail_second_positions_write(src, dst):
            if os.path.basename(str(dst)) == os.path.basename(cfg.POSITIONS_FILE):
                if getattr(fail_second_positions_write, "calls", 0) >= 1:
                    raise OSError("disk full on partial save")
                fail_second_positions_write.calls = getattr(fail_second_positions_write, "calls", 0) + 1
            return orig_replace(src, dst)

        with patch("risk_manager.os.replace", side_effect=fail_second_positions_write):
            eng._close_position("AAAUSDT", pos, 94.0, "STOP_LOSS")

        # Memory quantity rolled back to 1.0 and pending_sell_client_oid preserved
        self.assertTrue(rm.has_position("AAAUSDT"))
        self.assertAlmostEqual(rm.get_position("AAAUSDT").quantity, 1.0, places=6)
        self.assertEqual(rm.get_position("AAAUSDT").details.get("pending_sell_client_oid"), sold_oid[0])

        # Restart with working disk: reconciles once -> 0.4 remaining and only 1 PARTIAL trade logged
        rm2 = RiskManager(cfg)
        rm2.set_exchange(conn)
        nt2 = FakeNotifier()
        eng2 = self.bot.ScannerEngine(conn, rm2, nt2)
        eng2._monitor_tick()

        self.assertTrue(rm2.has_position("AAAUSDT"))
        self.assertAlmostEqual(rm2.get_position("AAAUSDT").quantity, 0.4, places=6)
        trades = read_json(cfg.TRADE_LOG_FILE)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["reason"], "PARTIAL_STOP_LOSS")
        self.assertAlmostEqual(trades[0]["quantity"], 0.6, places=6)


# =============================================================== backtester
class TestBacktest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import backtest
        cls.bt = backtest
        cls.df = make_series(3)

    def test_threshold_comes_from_config(self):
        self.assertEqual(self.bt.StrategyBacktester().min_score, float(real_cfg.MIN_SCORE_TO_TRADE))
        self.assertEqual(self.bt.StrategyBacktester(min_score=60).min_score, 60.0)

    def test_uses_live_stop_rules(self):
        t = self.bt.StrategyBacktester(initial_capital=1000, trade_size_usdt=1000)
        t.run("SYN", self.df)
        self.assertGreater(len(t.trades), 5)
        lo, hi = real_cfg.MIN_SL_PCT, real_cfg.SCANNER_MAX_STOP_LOSS_PCT
        for tr in t.trades:
            self.assertGreaterEqual(tr["sl_pct"], lo - 1e-9)
            self.assertLessEqual(tr["sl_pct"], hi + 1e-9)
            self.assertGreaterEqual(tr["tp_pct"], real_cfg.MIN_TP_PCT - 1e-9)
            self.assertGreaterEqual(tr["bars_held"], 0)
            self.assertIn(tr["reason"], {"STOP_LOSS", "TAKE_PROFIT", "TRAILING_STOP", "TREND_INVALIDATED", "HOLD_TIMEOUT"})

    def test_entry_bar_range_is_checked(self):
        n = 120
        idx = pd.date_range("2026-07-01", periods=n, freq="15min", tz="UTC")
        base = np.full(n, 100.0)
        df = pd.DataFrame({"open": base, "high": base + 0.1, "low": base - 0.1, "close": base, "volume": 1.0, "quote_vol": 100.0}, index=idx)
        df.iloc[55, df.columns.get_loc("low")] = 98.0          # the entry bar itself dives through a ~1.5% stop
        t = self.bt.StrategyBacktester(initial_capital=1000, trade_size_usdt=1000)
        t.run("FLAT", df, entry_mode="random", random_prob=1.0, seed=1)
        self.assertEqual(t.trades[0]["bars_held"], 0)
        self.assertEqual(t.trades[0]["reason"], "STOP_LOSS")
        t2 = self.bt.StrategyBacktester(initial_capital=1000, trade_size_usdt=1000)
        t2.run("FLAT", df, entry_mode="random", random_prob=1.0, seed=1, _check_entry_bar=False)
        self.assertGreater(t2.trades[0]["bars_held"], 0)       # old behaviour: the dive was silently ignored

    def test_random_baseline_runs(self):
        t = self.bt.StrategyBacktester(initial_capital=1000, trade_size_usdt=1000, min_score=60)
        t.run("SYN", self.df)
        base = self.bt.random_baseline("SYN", self.df, t.trades, n_runs=3, capital=1000, trade_size=1000, min_score=60, seed=1)
        self.assertEqual(base["runs"], 3)
        self.assertGreater(np.mean(base["counts"]), 0.3 * len(t.trades))

    def test_green_candle_rallies_to_tp_without_false_be_stopout(self):
        """A green candle opening at entry ($100) and rallying straight to TP ($107)
        must hit TAKE_PROFIT, not falsely trigger a same-bar break-even STOP_LOSS at $100."""
        n = 120
        idx = pd.date_range("2026-07-01", periods=n, freq="15min", tz="UTC")
        base = np.full(n, 100.0)
        df = pd.DataFrame({
            "open": base, "high": base + 0.5, "low": base - 0.5, "close": base,
            "volume": 100.0, "quote_vol": 10000.0
        }, index=idx)
        # Bar 55: enters at open=100.0, low=100.0 (never drops below entry), rallies to 107.0 (above TP)
        df.iloc[55, df.columns.get_loc("open")] = 100.0
        df.iloc[55, df.columns.get_loc("low")] = 100.0
        df.iloc[55, df.columns.get_loc("high")] = 107.0
        df.iloc[55, df.columns.get_loc("close")] = 106.5

        t = self.bt.StrategyBacktester(initial_capital=1000, trade_size_usdt=100)
        t.run("RALLY", df, entry_mode="random", random_prob=1.0, seed=1)
        self.assertGreater(len(t.trades), 0)
        self.assertEqual(t.trades[0]["reason"], "TAKE_PROFIT")
        self.assertGreater(t.trades[0]["pnl_usdt"], 0.0)


# =============================================================== accounting & portfolio tests
class TestAccountingAndPortfolio(unittest.TestCase):
    def test_end_of_data_exit_accounting(self):
        """Verify that positions open at the final bar are closed cleanly at close,
        and capital reflects only net PnL (not phantom trade size proceeds)."""
        import backtest
        n = 80
        idx = pd.date_range("2026-07-01", periods=n, freq="1h", tz="UTC")
        base = np.full(n, 100.0)
        # Flat series where no SL or TP is hit
        df = pd.DataFrame({
            "open": base, "high": base + 0.1, "low": base - 0.1, "close": base,
            "volume": 100.0, "quote_vol": 10000.0
        }, index=idx)
        # Enter on bar 70 and hold through bar 79 (end of data)
        t = backtest.StrategyBacktester(initial_capital=1000.0, trade_size_usdt=100.0)
        m = t.run("FLAT", df, entry_mode="random", random_prob=1.0, seed=42)

        self.assertGreater(len(t.trades), 0)
        last_trade = t.trades[-1]
        self.assertEqual(last_trade["exit_reason"], "END_OF_DATA")

        # Capital must strictly equal initial_capital + total net PnL
        net_pnl = sum(tr["pnl_usdt"] for tr in t.trades)
        self.assertAlmostEqual(t.capital, 1000.0 + net_pnl, places=2)
        self.assertAlmostEqual(m["final_capital"], 1000.0 + net_pnl, places=2)

        # Confirm the old bug (phantom +$100 proceeds) is absent:
        # PnL on a flat asset after round-trip fees/slippage is negative, so capital < 1000.
        self.assertLess(t.capital, 1000.0)
        self.assertLess(m["net_return_pct"], 0.0)

    def test_accounting_invariant_assertion_fails_on_mismatch(self):
        """Verify that an accounting discrepancy immediately raises an AssertionError."""
        import backtest
        t = backtest.StrategyBacktester(initial_capital=1000.0, trade_size_usdt=100.0)
        t.trades = [{
            "symbol": "BTCUSDT", "pnl_usdt": 10.0, "pnl_pct": 10.0,
            "bars_held": 5, "capital_after": 1010.0
        }]
        # Actual capital is intentionally set incorrectly to 1050.0
        t.capital = 1050.0

        with self.assertRaises(AssertionError) as ctx:
            t.compute_metrics()
        self.assertIn("Accounting mismatch in StrategyBacktester", str(ctx.exception))

    def test_simulate_portfolio_chronological_and_drawdown(self):
        """Verify simulate_portfolio runs without NameError, respects max_positions,
        and computes drawdown properly."""
        from validate import simulate_portfolio
        t0 = pd.Timestamp("2026-08-01 10:00:00", tz="UTC")
        trades = [
            # Trade 1: 10:00 to 12:00, +$5
            {"entry_time": t0, "exit_time": t0 + pd.Timedelta(hours=2), "pnl_usdt": 5.0},
            # Trade 2: 10:30 to 13:00, -$3
            {"entry_time": t0 + pd.Timedelta(minutes=30), "exit_time": t0 + pd.Timedelta(hours=3), "pnl_usdt": -3.0},
            # Trade 3: 11:00 to 11:30, +$2 (skipped under max_positions=2 because Trades 1 & 2 are open)
            {"entry_time": t0 + pd.Timedelta(hours=1), "exit_time": t0 + pd.Timedelta(minutes=90), "pnl_usdt": 2.0},
            # Trade 4: 12:15 - taken under max_positions=2 because Trade 1 exited at 12:00
            {"entry_time": t0 + pd.Timedelta(minutes=135), "exit_time": t0 + pd.Timedelta(hours=4), "pnl_usdt": 4.0},
        ]

        # Test with max_positions=2:
        # At 10:00: Trade 1 entered (open=1)
        # At 10:30: Trade 2 entered (open=2)
        # At 11:00: Trade 3 attempted -> skipped (open=2 >= max_positions=2)
        # At 12:00: Trade 1 exits -> open drops to 1
        # At 12:15: Trade 4 entered (open=2)
        # Total taken: 3 (Trades 1, 2, 4), skipped: 1 (Trade 3)
        res2 = simulate_portfolio(trades, initial_capital=1000.0, trade_size_usdt=100.0, max_positions=2)
        self.assertEqual(res2["trades_taken"], 3)
        self.assertEqual(res2["trades_skipped"], 1)
        self.assertIn("max_drawdown_pct", res2)
        self.assertIsInstance(res2["max_drawdown_pct"], float)

        # Test with max_positions=4: all trades taken
        res4 = simulate_portfolio(trades, initial_capital=1000.0, trade_size_usdt=100.0, max_positions=4)
        self.assertEqual(res4["trades_taken"], 4)
        self.assertEqual(res4["trades_skipped"], 0)
        self.assertAlmostEqual(res4["net_profit_usdt"], 8.0, places=2)
        self.assertAlmostEqual(res4["final_capital"], 1008.0, places=2)

        # Verify bar-by-bar mark-to-market captures intra-trade unrealized drawdown
        # even when a trade ultimately recovers to flat (pnl_usdt = 0.0).
        idx = pd.date_range("2026-08-01 10:00:00", periods=4, freq="1h", tz="UTC")
        df_mtm = pd.DataFrame({
            "open":  [100.0, 100.0, 100.0, 100.0],
            "high":  [100.0, 100.0, 100.0, 100.0],
            "low":   [100.0,  80.0,  95.0, 100.0],  # -20% intratrade drop on bar 1
            "close": [100.0,  85.0,  98.0, 100.0],
            "volume": [10.0, 10.0, 10.0, 10.0],
            "quote_vol": [1000.0, 1000.0, 1000.0, 1000.0],
        }, index=idx)
        mtm_trade = [{
            "symbol": "TESTUSDT",
            "entry_time": idx[0],
            "exit_time": idx[3],
            "entry_price": 100.0,
            "pnl_usdt": 0.0,
            "mae_pct": -20.0,
        }]
        res_mtm = simulate_portfolio(mtm_trade, initial_capital=1000.0, trade_size_usdt=100.0,
                                     max_positions=1, symbol_dfs={"TESTUSDT": df_mtm})
        self.assertAlmostEqual(res_mtm["max_drawdown_pct"], 2.0, places=2)  # 20% of $100 = $20 / $1000 = 2.0%

    def test_simulate_portfolio_captures_exit_candle_adverse_excursion(self):
        """Worst intra-trade excursion occurring on the trade's final exit candle must still count in MTM drawdown."""
        from validate import simulate_portfolio
        idx = pd.date_range("2026-08-02 10:00:00", periods=4, freq="1h", tz="UTC")
        df_exit_dip = pd.DataFrame({
            "open":  [100.0, 100.0, 100.0, 100.0],
            "high":  [100.5, 100.5, 100.5, 104.5],
            "low":   [100.0, 100.0, 100.0,  82.0],  # -18% dip ONLY on exit bar idx[3]
            "close": [100.0, 100.0, 100.0, 104.0],
            "volume": [10.0, 10.0, 10.0, 10.0],
            "quote_vol": [1000.0, 1000.0, 1000.0, 1000.0],
        }, index=idx)

        trade_with_mae = [{
            "symbol": "TESTUSDT",
            "entry_time": idx[0],
            "exit_time": idx[3],
            "entry_price": 100.0,
            "pnl_usdt": 4.0,
            "mae_pct": -18.0,
        }]
        res = simulate_portfolio(trade_with_mae, initial_capital=1000.0, trade_size_usdt=100.0,
                                 max_positions=1, symbol_dfs={"TESTUSDT": df_exit_dip})
        self.assertAlmostEqual(res["max_drawdown_pct"], 1.8, places=2)  # 18% of $100 = $18 / $1000 = 1.8%

        # Even if mae_pct is absent, exit candle bar_low alone must still register the drawdown
        trade_no_mae = [{
            "symbol": "TESTUSDT",
            "entry_time": idx[0],
            "exit_time": idx[3],
            "entry_price": 100.0,
            "pnl_usdt": 4.0,
        }]
        res_bar_only = simulate_portfolio(trade_no_mae, initial_capital=1000.0, trade_size_usdt=100.0,
                                          max_positions=1, symbol_dfs={"TESTUSDT": df_exit_dip})
        self.assertAlmostEqual(res_bar_only["max_drawdown_pct"], 1.8, places=2)

    def test_sanitize_json_removes_infinity_and_nan(self):
        """Ensure validate._save writes strict RFC 8259 JSON without bare Infinity/NaN."""
        from validate import _sanitize_json
        raw = {"pf": float("inf"), "neg": float("-inf"), "bad": float("nan"), "ok": [1.5, float("inf")]}
        clean = _sanitize_json(raw)
        dumped = json.dumps(clean, allow_nan=False)
        parsed = json.loads(dumped)
        self.assertIsNone(parsed["pf"])
        self.assertIsNone(parsed["neg"])
        self.assertIsNone(parsed["bad"])
        self.assertEqual(parsed["ok"], [1.5, None])

    def test_experiment_signals_and_gate0(self):
        """Verify experiment.py signals and Gate 0 audit pass without error."""
        import experiment
        self.assertTrue(experiment.run_gate_0())

        # Test signals on synthetic data
        n = 100
        idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
        base = np.linspace(100, 150, n)
        df_trend = pd.DataFrame({
            "open": base, "high": base + 1.0, "low": base - 0.5, "close": base + 0.5,
            "volume": 1000.0, "quote_vol": 100000.0
        }, index=idx)

        sig_b = experiment.evaluate_signals(df_trend, "breakout")
        sig_t = experiment.evaluate_signals(df_trend, "trend")
        sig_m = experiment.evaluate_signals(df_trend, "mean_reversion")

        self.assertEqual(len(sig_b), n)
        self.assertEqual(len(sig_t), n)
        self.assertEqual(len(sig_m), n)

    def test_dual_timeframe_routes_mega_caps_to_1h_entries(self):
        """StrategyBacktester with interval='15m' must route ONE_HOUR_ONLY_SYMBOLS (BTCUSDT)
        strictly through closed 1h bars while agile altcoins (AVAXUSDT) evaluate 15m bars."""
        from backtest import StrategyBacktester

        # 260 hours = 1040 x 15m bars; flat warmup followed by an intrahour 15m crash at bar :30
        # that recovers by hour-end, plus a full closed 1h capitulation across hour 240.
        n_bars = 1040
        idx = pd.date_range("2026-06-01", periods=n_bars, freq="15min", tz="UTC")
        closes = np.full(n_bars, 100.0)
        vols = np.full(n_bars, 10.0)
        # Intrahour 15m dip inside hour 220 (rebounds before hour close so 1h close remains 100.0)
        closes[220 * 4 + 1] = 94.0
        vols[220 * 4 + 1] = 80.0
        # Full closed 1h capitulation at hour 240 (all 4 x 15m bars deep below EMA21 on high vol)
        for k in range(240 * 4, 241 * 4):
            closes[k] = 90.0
            vols[k] = 80.0
        for k in range(241 * 4, n_bars):
            closes[k] = 97.0
        df = pd.DataFrame({
            "open": closes,
            "high": closes + 0.5,
            "low": closes - 0.5,
            "close": closes,
            "volume": vols,
            "quote_vol": closes * vols,
        }, index=idx)

        bt_alt = StrategyBacktester(initial_capital=1000, trade_size_usdt=100, min_score=60)
        bt_alt.run("AVAXUSDT", df, interval="15m")
        self.assertGreater(len(bt_alt.trades), 0)
        # Altcoin can catch the intrahour 15m crash (at :30 -> enters at bar :45 or :30 open)
        self.assertTrue(any(pd.Timestamp(t["entry_time"]).minute != 0 for t in bt_alt.trades))

        bt_btc = StrategyBacktester(initial_capital=1000, trade_size_usdt=100, min_score=60)
        m_btc = bt_btc.run("BTCUSDT", df, interval="15m")
        self.assertNotIn("error", m_btc)
        self.assertGreater(len(bt_btc.trades), 0)
        # BTCUSDT (ONE_HOUR_ONLY_SYMBOLS) MUST ignore 15m signals and only enter on closed 1h (:00)
        for tr in bt_btc.trades:
            self.assertEqual(pd.Timestamp(tr["entry_time"]).minute, 0)

    def test_dual_timeframe_altcoin_1h_fallback_requires_24h_dip_gate(self):
        """Altcoins running on 15m only fall back to 1h signals when 24h change <= -1.5%
        (matching scanner.py), whereas negative 24h change > -1.5% blocks the 1h fallback."""
        from backtest import StrategyBacktester

        # Construct 260 hours (1040 x 15m bars) where hour 240 produces a clean 1h signal
        # while the 15m bars ramp down gently across the hour (so 15m EMA21 tracks price and stays < min_score).
        n_bars = 1040
        idx = pd.date_range("2026-06-01", periods=n_bars, freq="15min", tz="UTC")

        def make_alt_df(early_price: float) -> pd.DataFrame:
            closes = np.full(n_bars, 100.0)
            vols = np.full(n_bars, 10.0)
            # First 217 hours sit at early_price so pct_24h at hour 241 reflects vs 96 bars prior (~hour 217)
            closes[:218 * 4] = early_price
            # Step gradually from early_price toward 100.0 so 1h EMA21 sits near ~99.5 by hour 240
            for k in range(218 * 4, 240 * 4):
                closes[k] = 100.0
            # Across hour 240: keep intrahour bars high-volume BEFORE the dip, then close the 1h bar
            # at 95.3 on low 15m bar volume (so 15m score < 75, while aggregated 1h bar scores >= 75).
            closes[240 * 4 + 0] = 99.6
            closes[240 * 4 + 1] = 99.4
            closes[240 * 4 + 2] = 99.2
            closes[240 * 4 + 3] = 95.3
            vols[240 * 4 + 0] = 10.0
            vols[240 * 4 + 1] = 50.0
            vols[240 * 4 + 2] = 50.0
            vols[240 * 4 + 3] = 10.0
            for k in range(241 * 4, n_bars):
                closes[k] = 98.5
            return pd.DataFrame({
                "open": closes,
                "high": closes + 0.3,
                "low": closes - 0.3,
                "close": closes,
                "volume": vols,
                "quote_vol": closes * vols,
            }, index=idx)

        # Case A: 24h ago price was 95.8 -> at close 95.3, pct_24h ~ -0.52% (> -1.5%) -> 1h fallback blocked
        bt_shallow = StrategyBacktester(initial_capital=1000, trade_size_usdt=100, min_score=75)
        bt_shallow.run("AVAXUSDT", make_alt_df(early_price=95.8), interval="15m")
        self.assertEqual(len(bt_shallow.trades), 0)

        # Case B: 24h ago price was 98.0 -> at close 95.3, pct_24h ~ -2.76% (<= -1.5%) -> 1h fallback enters
        bt_dip = StrategyBacktester(initial_capital=1000, trade_size_usdt=100, min_score=75)
        bt_dip.run("AVAXUSDT", make_alt_df(early_price=98.0), interval="15m")
        self.assertGreater(len(bt_dip.trades), 0)
        self.assertEqual(pd.Timestamp(bt_dip.trades[0]["entry_time"]).minute, 0)

    def test_backtest_btc_regime_filter_blocks_tier2_allows_tier1(self):
        """S2: With btc_df passed to StrategyBacktester.run(), bearish BTC 1h < EMA200 blocks
        Tier-2 dips (score 78) while still allowing Tier-1 extreme capitulation (score 85)."""
        from backtest import StrategyBacktester

        n_1h = 240
        n_bars = n_1h * 4
        idx = pd.date_range("2026-06-01", periods=n_bars, freq="15min", tz="UTC")

        def make_alt(drop_pct_from_top: float, vol_spike: float) -> pd.DataFrame:
            # Uptrend from 80 -> 106 so EMA200 stays near ~96 while EMA21 reaches ~105.5;
            # a pullback to 101.5 stays above 0.992*EMA200 (~95) while dipping >2% below EMA21 (Tier 2).
            closes = np.linspace(80.0, 106.0, n_bars)
            vols = np.full(n_bars, 10.0)
            sig_bar = 230 * 4
            closes[sig_bar - 40:sig_bar] = 106.0
            closes[sig_bar] = 106.0 * (1.0 - drop_pct_from_top / 100.0)
            vols[sig_bar] = vol_spike
            closes[sig_bar + 1:] = 104.0
            return pd.DataFrame({
                "open": closes, "high": closes + 0.2, "low": closes - 0.2,
                "close": closes, "volume": vols, "quote_vol": closes * vols,
            }, index=idx)

        def make_btc(trend: str) -> pd.DataFrame:
            h_idx = pd.date_range("2026-06-01", periods=n_1h, freq="1h", tz="UTC")
            b = np.linspace(100.0, 140.0, n_1h) if trend == "bull" else np.linspace(140.0, 100.0, n_1h)
            return pd.DataFrame({
                "open": b, "high": b + 0.5, "low": b - 0.5, "close": b,
                "volume": np.full(n_1h, 100.0), "quote_vol": b * 100.0,
            }, index=h_idx)

        # Tier-2 altcoin dip: ~2.6% drop below 106 (above EMA200~96 -> is_bull=True, >2% below EMA21) -> score=78
        alt_tier2 = make_alt(drop_pct_from_top=2.6, vol_spike=30.0)
        btc_bull = make_btc("bull")
        btc_bear = make_btc("bear")

        import unittest.mock
        with unittest.mock.patch.object(real_cfg, "BTC_REGIME_INTERVAL", "1h"), \
             unittest.mock.patch.object(real_cfg, "BTC_REGIME_EMA_PERIOD", 200):
            bt_bull = StrategyBacktester(initial_capital=1000, trade_size_usdt=100, min_score=75)
            bt_bull.run("AVAXUSDT", alt_tier2, interval="15m", btc_df=btc_bull)
            self.assertGreater(len(bt_bull.trades), 0)

            bt_bear_t2 = StrategyBacktester(initial_capital=1000, trade_size_usdt=100, min_score=75)
            bt_bear_t2.run("AVAXUSDT", alt_tier2, interval="15m", btc_df=btc_bear)
            self.assertEqual(len(bt_bear_t2.trades), 0)

            # Tier-1 extreme capitulation: ~5.0% drop (>3.2% below EMA21, RSI <= 20, vol >= 2.0x) -> score=85
            alt_tier1 = make_alt(drop_pct_from_top=5.0, vol_spike=50.0)
            bt_bear_t1 = StrategyBacktester(initial_capital=1000, trade_size_usdt=100, min_score=75)
            bt_bear_t1.run("AVAXUSDT", alt_tier1, interval="15m", btc_df=btc_bear)
            self.assertGreater(len(bt_bear_t1.trades), 0)


class TestHardeningRegressionSuite(InTempDir):
    """Regression suite covering N1-N10, ChatGPT Issue A/B, S1/S2/S7 fixes."""

    def _live_stack(self, client_overrides=None, **cfg_over):
        import exchange
        import bot
        from risk_manager import RiskManager

        fc = FakeClient()
        fc.balances = [
            {"asset": "USDT", "free": "100", "locked": "0"},
            {"asset": "AAA", "free": "1.0", "locked": "0"},
            {"asset": "BBB", "free": "0.5", "locked": "0"},
        ]
        fc.get_symbol_info = lambda symbol: {
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                {"filterType": "MIN_NOTIONAL", "minNotional": "10.0"},
            ]
        }
        fc.cancel_open_orders = lambda symbol: fc.open_orders.clear() or []
        def _fake_oco(**kw):
            fc.oco_calls.append(kw)
            fc.open_orders.append({"orderListId": 77, "orderId": 771, "status": "NEW"})
            return {"orderListId": 77}
        fc.create_oco_order = _fake_oco
        if client_overrides:
            for k, v in client_overrides.items():
                setattr(fc, k, v)

        cfg = make_cfg(
            POSITIONS_FILE=os.path.join(self.tmp, "positions.json"),
            TRADE_LOG_FILE=os.path.join(self.tmp, "trade_log.json"),
            MAX_RETRIES=2, RETRY_DELAY=0, USE_QUOTE_ORDER_QTY=True, USE_EXCHANGE_OCO=True,
            **cfg_over,
        )
        orig_client = exchange.Client
        exchange.Client = lambda *a, **k: fc
        try:
            conn = exchange.BinanceConnector(cfg)
        finally:
            exchange.Client = orig_client
        bot.cfg = cfg
        rm = RiskManager(cfg)
        rm.set_exchange(conn)
        alerts = []
        closed = []
        nt = types.SimpleNamespace(
            closed=closed,
            alerts=alerts,
            trade_opened=lambda *a, **k: None,
            trade_closed=lambda *a, **k: closed.append(a),
            alert=lambda msg: alerts.append(msg),
        )
        eng = bot.ScannerEngine(conn, rm, nt)
        return bot, fc, conn, rm, nt, eng, cfg

    def test_n1_validate_positions_preserves_active_exits_and_partial_balances(self):
        from risk_manager import RiskManager
        cfg = make_cfg(POSITIONS_FILE=os.path.join(self.tmp, "positions.json"),
                       TRADE_LOG_FILE=os.path.join(self.tmp, "trade_log.json"), MAX_OPEN_TRADES=5)
        rm = RiskManager(cfg)
        rm.open_position("PENDUSDT", 100.0, 1.0, kind="scanner", details={"pending_sell_client_oid": "S_1"})
        rm.open_position("OCOUSDT", 100.0, 1.0, kind="scanner", details={"oco_order_list_id": 12})
        rm.open_position("PARTUSDT", 100.0, 1.0, kind="scanner")
        rm.open_position("GHOSTUSDT", 100.0, 1.0, kind="scanner")

        held = {"PENDUSDT": 0.0, "OCOUSDT": 0.0, "PARTUSDT": 0.4, "GHOSTUSDT": 0.0}
        ex = types.SimpleNamespace(
            verify_asset_holding=lambda s, q: held[s] >= q * 0.9,
            get_asset_total=lambda s: held[s],
            get_price=lambda s: 100.0,
            is_sellable_qty=lambda s, q, px: q >= 0.1,
        )
        rm.validate_positions(ex)
        self.assertTrue(rm.has_position("PENDUSDT"))
        self.assertTrue(rm.has_position("OCOUSDT"))
        self.assertTrue(rm.has_position("PARTUSDT"))
        self.assertFalse(rm.has_position("GHOSTUSDT"))

    def test_n1_startup_exit_reconciliation_handles_offline_oco_partial_before_validate(self):
        fc, conn, rm, nt, eng, cfg = self._live_stack()[1:]
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80,
                               details={"oco_order_list_id": 7})
        self.assertIsNotNone(pos)
        # Simulate offline partial fill (0.6 sold on TP leg, 0.4 left on exchange)
        fc.balances = [{"asset": "USDT", "free": "163", "locked": "0"},
                       {"asset": "AAA", "free": "0.4", "locked": "0"}]
        fc.orders = [
            {"side": "SELL", "status": "FILLED", "orderListId": 7, "orderId": 11,
             "updateTime": int(time.time() * 1000) + 1000, "executedQty": "0.6",
             "cummulativeQuoteQty": "63.0", "type": "LIMIT_MAKER"},
            {"side": "SELL", "status": "EXPIRED", "orderListId": 7, "orderId": 12,
             "updateTime": int(time.time() * 1000) + 1000, "executedQty": "0",
             "cummulativeQuoteQty": "0", "type": "STOP_LOSS_LIMIT"},
        ]
        fc.get_order_list = lambda orderListId: {
            "orderListId": orderListId, "listOrderStatus": "ALL_DONE",
            "orders": [{"orderId": 11}, {"orderId": 12}],
        }

        eng._reconcile_startup_exits()
        rm.validate_positions(conn)

        self.assertTrue(rm.has_position("AAAUSDT"))
        self.assertAlmostEqual(rm.get_position("AAAUSDT").quantity, 0.4, places=6)
        trades = read_json(cfg.TRADE_LOG_FILE)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["reason"], "PARTIAL_OCO_TAKE_PROFIT")

    def test_issue_b_loss_state_crash_prevents_double_loss_count_on_restart(self):
        from risk_manager import RiskManager
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80)
        sell_oid = "S_LOSS_1"
        pos.details["pending_sell_client_oid"] = sell_oid
        pos.details["pending_sell_reason"] = "STOP_LOSS"
        rm.persist_positions()

        # Simulate crash AFTER loss_state.json committed losses=1 + applied_fill_ids=[sell_oid]
        # BEFORE trade_log.json was written and before positions.json was cleared.
        with open("loss_state.json", "w") as f:
            json.dump({
                "losses": 1, "halt_until": 0, "daily_start_bal": 200.0,
                "today": str(rm._today), "applied_fill_ids": [sell_oid],
            }, f)

        fc.orders = []
        fc.get_order = lambda symbol, origClientOrderId: {
            "symbol": symbol, "clientOrderId": origClientOrderId, "orderId": 501,
            "status": "FILLED", "executedQty": "1.0", "cummulativeQuoteQty": "94.0",
            "updateTime": int(time.time() * 1000),
        }

        rm2 = RiskManager(cfg)
        rm2.set_exchange(conn)
        eng2 = bot.ScannerEngine(conn, rm2, nt)
        eng2._monitor_tick()

        self.assertFalse(rm2.has_position("AAAUSDT"))
        self.assertEqual(rm2.consecutive_losses, 1)  # MUST stay 1, not double to 2!
        trades = read_json(cfg.TRADE_LOG_FILE)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["fill_id"], sell_oid)

    def test_n2_close_position_reconciles_oco_fill_on_2011_race_instead_of_selling(self):
        from binance.exceptions import BinanceAPIException
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80,
                               details={"oco_order_list_id": 7})
        sell_calls = []
        fc.order_market_sell = lambda **kw: sell_calls.append(kw)
        fc.balances = [{"asset": "USDT", "free": "205", "locked": "0"},
                       {"asset": "AAA", "free": "0.0", "locked": "0"}]

        def raise_2011(symbol):
            raise BinanceAPIException("Unknown order sent", code=-2011) if "code" in BinanceAPIException.__init__.__code__.co_varnames else Exception()

        # Construct real/stub -2011 BinanceAPIException compatibly whether real python-binance or stub is loaded
        err_2011 = BinanceAPIException.__new__(BinanceAPIException)
        err_2011.code = -2011
        err_2011.message = "Unknown order sent"
        Exception.__init__(err_2011, "APIError(code=-2011): Unknown order sent")
        fc.cancel_open_orders = lambda symbol: (_ for _ in ()).throw(err_2011)

        fc.orders = [
            {"side": "SELL", "status": "FILLED", "orderListId": 7, "orderId": 21,
             "updateTime": int(time.time() * 1000) + 1000, "executedQty": "1.0",
             "cummulativeQuoteQty": "105.0", "type": "LIMIT_MAKER"},
        ]
        fc.get_order_list = lambda orderListId: {
            "orderListId": orderListId, "listOrderStatus": "ALL_DONE", "orders": [{"orderId": 21}],
        }

        eng._close_position("AAAUSDT", pos, 95.0, "STOP_LOSS")
        self.assertEqual(len(sell_calls), 0)
        self.assertFalse(rm.has_position("AAAUSDT"))
        self.assertEqual(len(nt.closed), 1)
        self.assertAlmostEqual(read_json(cfg.TRADE_LOG_FILE)[-1]["exit_price"], 105.0)

    def test_n2_sync_oco_reconciles_partial_fill_and_replaces_only_remainder(self):
        from binance.exceptions import BinanceAPIException
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80,
                               details={"oco_order_list_id": 7, "oco_needs_sync": True})
        pos.stop_loss = 100.3
        pos.take_profit = 110.0
        fc.price = 103.0
        fc.balances = [{"asset": "USDT", "free": "163", "locked": "0"},
                       {"asset": "AAA", "free": "5.0", "locked": "0"}]

        err_2011 = BinanceAPIException.__new__(BinanceAPIException)
        err_2011.code = -2011
        err_2011.message = "Unknown order sent"
        Exception.__init__(err_2011, "APIError(code=-2011): Unknown order sent")
        fc.cancel_open_orders = lambda symbol: (_ for _ in ()).throw(err_2011)

        fc.orders = [
            {"side": "SELL", "status": "FILLED", "orderListId": 7, "orderId": 22,
             "updateTime": int(time.time() * 1000) + 1000, "executedQty": "0.6",
             "cummulativeQuoteQty": "63.0", "type": "LIMIT_MAKER"},
        ]
        fc.get_order_list = lambda orderListId: {
            "orderListId": orderListId, "listOrderStatus": "ALL_DONE", "orders": [{"orderId": 22}],
        }

        eng._sync_oco_stop("AAAUSDT", pos, 103.0)
        self.assertTrue(rm.has_position("AAAUSDT"))
        self.assertAlmostEqual(rm.get_position("AAAUSDT").quantity, 0.4, places=6)
        self.assertEqual(len(fc.oco_calls), 1)
        self.assertAlmostEqual(float(fc.oco_calls[0]["quantity"]), 0.4, places=6)

    def test_n2_close_refuses_phantom_sell_when_free_balance_is_zero(self):
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()
        pos = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0, entry_score=80)
        fc.balances = [{"asset": "USDT", "free": "100", "locked": "0"},
                       {"asset": "AAA", "free": "0.0", "locked": "0"}]
        sell_calls = []
        fc.order_market_sell = lambda **kw: sell_calls.append(kw)

        eng._close_position("AAAUSDT", pos, 95.0, "STOP_LOSS")
        self.assertEqual(len(sell_calls), 0)
        self.assertTrue(rm.has_position("AAAUSDT"))
        self.assertGreater(len(nt.alerts), 0)

    def test_n3_n5_n9_n10_exchange_hardening(self):
        from binance.exceptions import BinanceAPIException
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()

        # N3: stopPrice triggers at SL (9.50) and stopLimitPrice sits below it (9.42 at 0.8% offset)
        conn.create_oco_sell("AAAUSDT", 1.0, 11.0, 9.50)
        self.assertEqual(len(fc.oco_calls), 1)
        self.assertAlmostEqual(float(fc.oco_calls[0]["stopPrice"]), 9.50, places=2)
        self.assertAlmostEqual(float(fc.oco_calls[0]["stopLimitPrice"]), 9.42, places=2)

        # N9: market_sell below minQty must never escalate to selling unrelated free balance
        sell_calls = []
        fc.balances = [{"asset": "USDT", "free": "100", "locked": "0"},
                       {"asset": "ZZZ", "free": "5.0", "locked": "0"}]
        conn._info_cache["ZZZUSDT"] = {
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.0001", "minQty": "0.001"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
            ]
        }
        fc.order_market_sell = lambda **kw: sell_calls.append(kw)
        self.assertIsNone(conn.market_sell("ZZZUSDT", 0.0005))
        self.assertTrue(conn.last_order_confirmed_unsent)
        self.assertEqual(len(sell_calls), 0)

        # N5: get_portfolio_value uses fallback price instead of dropping position value to 0
        fc.get_symbol_ticker = lambda symbol: (_ for _ in ()).throw(RuntimeError("ticker timeout"))
        val = conn.get_portfolio_value(symbols=["AAAUSDT"], quantities={"AAAUSDT": 2.0}, fallback_prices={"AAAUSDT": 50.0})
        self.assertAlmostEqual(val, 200.0, places=2)

        # N10: -1021 in _retry re-syncs server time before retrying
        err_1021 = BinanceAPIException.__new__(BinanceAPIException)
        err_1021.code = -1021
        err_1021.message = "Timestamp outside recvWindow"
        Exception.__init__(err_1021, "APIError(code=-1021): Timestamp outside recvWindow")
        attempts = {"n": 0}
        def flaky_time_fn():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise err_1021
            return "ok"
        fc.get_server_time = lambda: {"serverTime": int(time.time() * 1000) + 2500}
        res = conn._retry(flaky_time_fn)
        self.assertEqual(res, "ok")
        self.assertGreater(abs(fc.timestamp_offset), 1500)

    def test_n6_n7_n8_s1_operational_hardening(self):
        from scanner import ScanResult
        from scan_logger import update_forward_returns, MAX_SCAN_LOG_LINES
        import scan_logger

        bot, fc, conn, rm, nt, eng, cfg = self._live_stack(MAX_DAILY_LOSS=5.0, MAX_SIGNAL_AGE_SEC=480)

        # N7: COOLDOWN_AFTER_SL_SEC (43200s) persisted across ScannerEngine restarts
        eng._record_cooldown("AAAUSDT", "STOP_LOSS")
        saved_cd = read_json("scanner_state.json").get("symbol_cooldowns", {})
        self.assertIn("AAAUSDT", saved_cd)
        self.assertGreater(saved_cd["AAAUSDT"] - time.time(), 40000)
        eng2 = bot.ScannerEngine(conn, rm, nt)
        self.assertIn("AAAUSDT", eng2._symbol_cooldowns)

        # N6: Circuit breaker notifies once per UTC day instead of every scan tick
        rm._daily_start_bal = 1000.0
        fc.balances = [{"asset": "USDT", "free": "900", "locked": "0"}]  # 10% loss >= 5%
        eng._scan_tick()
        eng._scan_tick()
        self.assertEqual(len(nt.alerts), 1)

        # S1: Stale 15m signal (closed > 480s ago) is rejected before ordering
        stale_open = int(time.time()) - (900 + 600)  # closed 600s ago
        stale_res = ScanResult(
            symbol="BBBUSDT", score=88.0, raw_score=85.0, pump_penalty=0.0,
            ema_score=25.0, rsi_score=25.0, vol_score=25.0, breakout_score=8.0, ob_score=5.0,
            close_price=20.0, rsi=18.0, volume_ratio=2.5, breakout_atr_ratio=0.0,
            bid_ask_ratio=1.4, atr=0.5, pct_change_24h=-5.0,
            reason="CAPITULATION", last_closed_time=stale_open, timeframe="15m",
        )
        fresh_open = int(time.time()) - (900 + 10)   # closed 10s ago
        fresh_res = ScanResult(
            symbol="BBBUSDT", score=88.0, raw_score=85.0, pump_penalty=0.0,
            ema_score=25.0, rsi_score=25.0, vol_score=25.0, breakout_score=8.0, ob_score=5.0,
            close_price=20.0, rsi=18.0, volume_ratio=2.5, breakout_atr_ratio=0.0,
            bid_ask_ratio=1.4, atr=0.5, pct_change_24h=-5.0,
            reason="CAPITULATION", last_closed_time=fresh_open, timeframe="15m",
        )
        self.assertTrue(eng._is_signal_stale(stale_res))
        self.assertFalse(eng._is_signal_stale(fresh_res))

        # N8: scan_logger trims scan_history.jsonl to MAX_SCAN_LOG_LINES
        orig_log_path = scan_logger.SCAN_LOG_FILE
        try:
            tmp_log = orig_log_path.__class__(os.path.join(self.tmp, "scan_history.jsonl"))
            scan_logger.SCAN_LOG_FILE = tmp_log
            with open(tmp_log, "w", encoding="utf-8") as f:
                for idx in range(MAX_SCAN_LOG_LINES + 50):
                    f.write(json.dumps({"ts": time.time(), "symbol": "AAAUSDT", "price_at_scan": 100.0, "seq": idx}) + "\n")
            update_forward_returns(conn)
            with open(tmp_log, "r", encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip()]
            self.assertEqual(len(lines), MAX_SCAN_LOG_LINES)
            self.assertEqual(json.loads(lines[0])["seq"], 50)
        finally:
            scan_logger.SCAN_LOG_FILE = orig_log_path

    def test_oco_fill_saves_exit_chart_and_subcent_price_formatting(self):
        import importlib.util
        from notifier import TelegramNotifier

        spec = importlib.util.spec_from_file_location("real_chart_logger", os.path.join(ROOT, "chart_logger.py"))
        real_cl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(real_cl)
        _fmt_price = real_cl._fmt_price

        # Dynamic price formatting for sub-cent coins (e.g. PEPEUSDT)
        self.assertEqual(_fmt_price(0.00000456), "0.00000456")
        self.assertEqual(_fmt_price(0.1202), "0.120200")
        self.assertEqual(_fmt_price(67.47), "67.4700")

        # TelegramNotifier.alert deduplicates leading warning emoji
        sent_msgs = []
        tn = TelegramNotifier(make_cfg(ENABLE_TELEGRAM=True, TELEGRAM_TOKEN="T", TELEGRAM_CHAT_ID="C"))
        tn.send = lambda msg, parse_mode=None: (sent_msgs.append(msg), True)[1]
        tn.alert("⚠️ Failed cancelling open OCO for ENAUSDT; close deferred until next tick.")
        self.assertEqual(sent_msgs[-1], "⚠️ Failed cancelling open OCO for ENAUSDT; close deferred until next tick.")

        # _process_oco_fill saves an exit chart snapshot when exchange OCO closes the position
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()
        conn.get_candles = lambda symbol, interval="15m", limit=100: make_series(1)
        pos = rm.open_position("INJUSDT", 7.449, 2.68, kind="scanner", atr_value=0.08, entry_score=82,
                               details={"oco_order_list_id": 55, "timeframe": "15m"})
        chart_calls = []
        orig_save = bot.save_trade_chart
        bot.save_trade_chart = lambda *a, **k: chart_calls.append((a, k))
        try:
            outcome = eng._process_oco_fill(
                "INJUSDT", pos, 55,
                {"price": 7.602, "qty": 2.68, "type": "LIMIT_MAKER", "order_id": 901, "time": time.time()}
            )
            self.assertEqual(outcome, "FULL_CLOSED")
            self.assertEqual(len(chart_calls), 1)
            args, _ = chart_calls[0]
            self.assertEqual(args[0], "INJUSDT")
            self.assertAlmostEqual(args[2], 7.449, places=4)
            self.assertAlmostEqual(args[3], 7.602, places=4)
            self.assertEqual(args[6], "OCO_TAKE_PROFIT")
        finally:
            bot.save_trade_chart = orig_save

    def test_monitor_defers_to_active_oco_inside_band_and_acts_on_breach(self):
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack(OCO_STOP_LIMIT_OFFSET_PCT=0.8)
        pos = rm.open_position(
            "ENAUSDT", 0.1202, 166.38, kind="scanner", atr_value=0.0015, entry_score=80,
            details={"oco_order_list_id": 88, "oco_needs_sync": False},
        )
        pos.stop_loss = 0.113206
        pos.take_profit = 0.123114
        pos.details["oco_stop_loss"] = 0.113206
        rm.persist_positions()

        # OCO is still OPEN on Binance
        fc.get_order_list = lambda orderListId: {
            "orderListId": orderListId, "listOrderStatus": "EXECUTING",
            "orders": [{"orderId": 1}, {"orderId": 2}],
            "orderReports": [
                {"orderId": 1, "side": "SELL", "status": "NEW", "executedQty": "0", "type": "STOP_LOSS_LIMIT"},
                {"orderId": 2, "side": "SELL", "status": "NEW", "executedQty": "0", "type": "LIMIT_MAKER"},
            ],
        }
        close_calls = []
        eng._close_position = lambda *a, **k: close_calls.append(a)

        # 1. Price at 0.113200 is inside [sl_floor=0.112300, sl=0.113206] -> defer on Tick 1 (no cancel race)
        fc.price = 0.113200
        eng._monitor_tick()
        self.assertEqual(len(close_calls), 0)

        # 2. If OCO is still stuck open on Tick 2 at 0.113200 -> falls back to client-side close
        eng._monitor_tick()
        self.assertEqual(len(close_calls), 1)
        self.assertEqual(close_calls[0][0], "ENAUSDT")
        self.assertEqual(close_calls[0][3], "STOP_LOSS")

        # 3. Price breaches below OCO stopLimitPrice floor (0.111000 < 0.112300) on Tick 1 -> immediate emergency close
        close_calls.clear()
        pos.details.pop("oco_band_defer_action", None)
        fc.price = 0.111000
        eng._monitor_tick()
        self.assertEqual(len(close_calls), 1)
        self.assertEqual(close_calls[0][0], "ENAUSDT")
        self.assertEqual(close_calls[0][3], "STOP_LOSS")

    def test_python_binance_client_cancel_open_orders_and_get_order_list(self):
        """Real python-binance 1.0.19 Client has _delete('openOrders') and _get('orderList')
        instead of cancel_open_orders() or get_order_list(). Verify BinanceConnector supports both.
        """
        delete_calls = []
        get_calls = []

        class RealStyleBinanceClient:
            def get_server_time(self):
                return {"serverTime": int(time.time() * 1000)}

            def _delete(self, path, signed=False, **kwargs):
                delete_calls.append((path, signed, kwargs))
                return [{"symbol": "SOLUSDT", "orderId": 101, "status": "CANCELED"}]

            def _get(self, path, signed=False, **kwargs):
                get_calls.append((path, signed, kwargs))
                if path == "orderList":
                    return {
                        "orderListId": 555,
                        "listOrderStatus": "ALL_DONE",
                        "orders": [{"symbol": "SOLUSDT", "orderId": 101}, {"symbol": "SOLUSDT", "orderId": 102}],
                        "orderReports": [
                            {
                                "symbol": "SOLUSDT",
                                "orderId": 101,
                                "orderListId": 555,
                                "type": "LIMIT_MAKER",
                                "status": "FILLED",
                                "price": "72.090000",
                                "origQty": "0.286",
                                "executedQty": "0.286",
                                "cummulativeQuoteQty": str(72.09 * 0.286),
                            },
                            {
                                "symbol": "SOLUSDT",
                                "orderId": 102,
                                "orderListId": 555,
                                "type": "STOP_LOSS_LIMIT",
                                "status": "EXPIRED",
                                "price": "64.4413",
                                "stopPrice": "64.8303",
                                "origQty": "0.286",
                                "executedQty": "0.0",
                                "cummulativeQuoteQty": "0.0",
                            },
                        ],
                    }
                return {}

            def get_open_orders(self, symbol=None):
                return []

            def get_all_orders(self, symbol=None, limit=20):
                return []

        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()
        conn.client = RealStyleBinanceClient()

        self.assertFalse(hasattr(conn.client, "cancel_open_orders"))
        self.assertFalse(hasattr(conn.client, "get_order_list"))

        ok = conn.cancel_open_orders("SOLUSDT")
        self.assertTrue(ok)
        self.assertEqual(len(delete_calls), 1)
        self.assertEqual(delete_calls[0][0], "openOrders")
        self.assertTrue(delete_calls[0][1])
        self.assertEqual(delete_calls[0][2].get("data"), {"symbol": "SOLUSDT"})

        fill = conn.get_oco_fill("SOLUSDT", order_list_id=555)
        self.assertIsNotNone(fill)
        self.assertEqual(fill["status"], "FILLED")
        self.assertEqual(fill["type"], "LIMIT_MAKER")
        self.assertAlmostEqual(fill["price"], 72.09, places=4)
        self.assertEqual(len(get_calls), 1)
        self.assertEqual(get_calls[0][0], "orderList")
        self.assertTrue(get_calls[0][1])
        self.assertEqual(get_calls[0][2].get("data"), {"orderListId": 555})

    def test_peak_equity_drawdown_breaker_expectancy_heartbeat_and_risk_sizing(self):
        from risk_manager import RiskManager
        from scanner import ScanResult
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()
        cfg.MAX_DAILY_LOSS = 6.0
        cfg.MAX_TOTAL_DRAWDOWN_PCT = 12.0

        # 1. Peak balance tracks upward and persists across day rollover / restart
        self.assertFalse(rm.check_circuit_breaker(63.0))
        self.assertFalse(rm.check_circuit_breaker(67.05))
        self.assertAlmostEqual(rm.peak_balance, 67.05, places=2)

        # Simulate new day where daily start balance resets to 60.0 (only -2.5% today at 58.5, so daily 6% is NOT tripped),
        # but total drawdown from 67.05 peak is (67.05 - 58.50)/67.05 = 12.75% >= 12.0% -> halts!
        rm2 = RiskManager(cfg)
        self.assertAlmostEqual(rm2.peak_balance, 67.05, places=2)
        rm2._daily_start_bal = 60.0
        self.assertTrue(rm2.check_circuit_breaker(58.50))
        self.assertIn("Peak equity drawdown", rm2.last_halt_reason)

        # 2. Expectancy stats & daily heartbeat
        pos1 = rm.open_position("INTCBUSDT", 53.36, 1.1244, kind="scanner", atr_value=0.8)
        rm.close_position("INTCBUSDT", 55.02, "OCO_TAKE_PROFIT", fill_id="F1")
        stats = rm.get_expectancy_stats()
        self.assertEqual(stats["total_trades"], 1)
        self.assertEqual(stats["wins"], 1)
        self.assertEqual(stats["win_rate_pct"], 100.0)
        self.assertGreater(stats["expectancy_usdt"], 1.5)

        hb_calls = []
        nt.daily_heartbeat = lambda pv, pk, oc, st: hb_calls.append((pv, pk, oc, st))
        cfg.ENABLE_DAILY_HEARTBEAT = True
        eng._heartbeat_sent_date = "2026-01-01"
        eng._maybe_send_daily_heartbeat(67.05)
        self.assertEqual(len(hb_calls), 1)
        self.assertAlmostEqual(hb_calls[0][0], 67.05, places=2)
        # Calling again on the same UTC date does not send a second heartbeat
        eng._maybe_send_daily_heartbeat(67.05)
        self.assertEqual(len(hb_calls), 1)

        # 3. Risk-based position sizing scales wide-SL trades down while keeping tight-SL trades at full size
        cfg.MAX_TRADE_USDT = 60.0
        cfg.USE_RISK_BASED_SIZING = True
        cfg.MAX_RISK_PER_TRADE_PCT = 2.5
        cfg.SCANNER_MAX_STOP_LOSS_PCT = 5.0
        cfg.SCANNER_ATR_SL_MULTIPLIER = 4.8

        bought_amounts = []
        eng._call_market_buy = lambda sym, usdt_amount=0.0, client_oid=None: (
            bought_amounts.append((sym, usdt_amount)) or {
                "symbol": sym, "orderId": len(bought_amounts), "status": "FILLED",
                "executedQty": "1.0", "cummulativeQuoteQty": str(usdt_amount),
                "fills": [{"price": "100.0", "qty": "1.0", "commission": "0.0", "commissionAsset": "BNB"}],
            }
        )
        # Wide stop (ATR=2.0 on $100 -> 4.8*ATR = 9.6%, capped at 5.0% SL + 0.30% cost buffer = 5.30%;
        # C-6: risk is sized off total_equity ($100 * 2.5% = $2.50 -> $2.50 / 0.053 = $47.17), capped by MAX_TRADE_USDT ($60))
        res_wide = ScanResult(
            symbol="WIDEUSDT", score=85.0, raw_score=85.0, pump_penalty=0.0, reason="Test",
            close_price=100.0, rsi=18.0, volume_ratio=2.5, pct_change_24h=-5.0, atr=2.0,
            breakout_atr_ratio=2.0, bid_ask_ratio=1.5, last_closed_time=int(time.time()) - 60,
        )
        eng._execute_entry(res_wide)
        self.assertEqual(len(bought_amounts), 1)
        self.assertAlmostEqual(bought_amounts[0][1], 2.5 / 0.053, places=2)

    def test_telegram_card_design_and_dashboard_state(self):
        from notifier import TelegramNotifier
        import dashboard
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()

        # 1. Verify redesigned Telegram card formatting
        tn = TelegramNotifier(make_cfg(
            ENABLE_TELEGRAM=True, TELEGRAM_TOKEN="T", TELEGRAM_CHAT_ID="C",
            DISPLAY_TIMEZONE="Europe/Belgrade", DISPLAY_TZ_OFFSET_HOURS=1,
        ))
        sent_msgs = []
        tn.send = lambda msg, parse_mode=None: sent_msgs.append((msg, parse_mode)) or True
        tn.trade_opened("UNIUSDT", "BUY", 4.9230, 12.18, 4.7176, 5.0116, timeframe="15m", open_time=1795097705.0)
        self.assertIn("SIGNAL EXECUTED", sent_msgs[-1][0])
        self.assertIn("UNIUSDT", sent_msgs[-1][0])
        self.assertIn("$59.96 USDT", sent_msgs[-1][0])

        tn.trade_closed("INTCBUSDT", "OCO_TAKE_PROFIT", 53.36, 55.02, 3.11, duration_sec=9900, pnl_usdt=1.87)
        self.assertIn("TRADE CLOSED", sent_msgs[-1][0])
        self.assertIn("WIN", sent_msgs[-1][0])
        self.assertIn("INTCBUSDT", sent_msgs[-1][0])

        # 2. Verify read-only dashboard state collector
        pos = rm.open_position("UNIUSDT", 4.9230, 12.18, kind="scanner", atr_value=0.04, entry_score=85)
        rm.close_position("UNIUSDT", 5.0120, "OCO_TAKE_PROFIT", fill_id="F_UNI")
        os.makedirs("charts", exist_ok=True)
        with open(os.path.join("charts", "UNIUSDT_test.png"), "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")

        dashboard._PRICE_CACHE["SOLUSDT"] = (72.0, time.time())
        rm.open_position("SOLUSDT", 70.0, 0.85, kind="scanner", atr_value=1.0, entry_score=85)

        st = dashboard.collect_dashboard_state(".")
        self.assertEqual(st["stats"]["total_trades"], 1)
        self.assertEqual(st["stats"]["wins"], 1)
        self.assertEqual(st["stats"]["win_rate_pct"], 100.0)
        self.assertEqual(len(st["open_positions"]), 1)
        self.assertEqual(st["open_positions"][0]["symbol"], "SOLUSDT")
        self.assertEqual(len(st["charts"]), 1)

    def test_decimal_step_tick_rate_limit_cache_ttl_and_monitor_isolation(self):
        from binance.exceptions import BinanceAPIException
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()

        # 1. Exact Decimal rounding for non-power-of-10 stepSize (0.05) and tickSize (0.25)
        fc.get_symbol_info = lambda symbol=None: {
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.05000000", "minQty": "0.05"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.25000000"},
            ]
        }
        conn._info_cache.clear()
        self.assertAlmostEqual(conn._round_lot("ODDUSDT", 1.29), 1.25, places=6)
        self.assertAlmostEqual(conn._round_price("ODDUSDT", 10.38), 10.50, places=6)
        self.assertAlmostEqual(conn._round_price("ODDUSDT", 10.12), 10.00, places=6)

        # 2. Inverted sl >= tp is rejected safely in create_oco_sell
        self.assertIsNone(conn.create_oco_sell("ODDUSDT", 1.0, take_profit=10.0, stop_loss=10.5))

        # 3. _retry handles -1003 Retry-After and fails fast on HTTP 418
        slept = []
        orig_sleep = time.sleep
        time.sleep = lambda s: slept.append(s)
        try:
            err_429 = BinanceAPIException.__new__(BinanceAPIException)
            err_429.code = -1003
            err_429.status_code = 429
            err_429.message = "Too many requests"
            err_429.response = types.SimpleNamespace(headers={"Retry-After": "12"})
            Exception.__init__(err_429, "APIError(code=-1003): Too many requests")
            calls = [0]
            def flaky():
                calls[0] += 1
                if calls[0] == 1:
                    raise err_429
                return "OK"
            self.assertEqual(conn._retry(flaky), "OK")
            self.assertEqual(calls[0], 2)
            self.assertTrue(any(s >= 12.0 for s in slept))

            err_418 = BinanceAPIException.__new__(BinanceAPIException)
            err_418.code = -1003
            err_418.status_code = 418
            err_418.message = "IP banned"
            Exception.__init__(err_418, "APIError(code=-1003): IP banned")
            ban_calls = [0]
            def banned():
                ban_calls[0] += 1
                raise err_418
            with self.assertRaises(BinanceAPIException):
                conn._retry(banned)
            self.assertEqual(ban_calls[0], 1)  # Fail fast on 418, no retries
        finally:
            time.sleep = orig_sleep

        # 4. Monitor loop isolates per-symbol exceptions so symbol #2 still gets monitored
        cfg.MAX_OPEN_TRADES = 2
        rm.open_position("BADUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0)
        rm.open_position("GOODUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0)
        evaluated = []
        orig_eval = rm.evaluate
        def eval_spy(pos, px):
            if pos.symbol == "BADUSDT":
                raise RuntimeError("boom on BADUSDT")
            evaluated.append(pos.symbol)
            return "HOLD"
        rm.evaluate = eval_spy
        try:
            eng._monitor_tick()
            self.assertIn("GOODUSDT", evaluated)
        finally:
            rm.evaluate = orig_eval

    def test_strict_portfolio_balance_refresh_md2_emdash_heartbeat_on_halt_and_1h_freshness(self):
        from notifier import TelegramNotifier
        from scanner import MarketScanner
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()
        cfg.MAX_DAILY_LOSS = 6.0
        cfg.MAX_TOTAL_DRAWDOWN_PCT = 12.0

        # 1. Pre-buy balance $63.80 -> buy $59.94 -> invalidate_balance_cache clears both balance & portfolio caches.
        # If get_account() transiently fails on next scan, get_portfolio_value MUST NOT return $0 cash + $59.94 pos
        # (false 6% daily halt) NOR stale $63.80 cash + $59.94 pos ($123.74 poisoned peak_bal).
        fc.balances = [{"asset": "USDT", "free": "63.80", "locked": "0"}]
        v0 = conn.get_portfolio_value()
        self.assertAlmostEqual(v0, 63.80, places=2)
        self.assertFalse(rm.check_circuit_breaker(v0))

        conn.invalidate_balance_cache()
        self.assertEqual(conn._balance_cache, {})
        self.assertEqual(conn._portfolio_cache_time, 0)

        orig_get_acct = fc.get_account
        fc.get_account = lambda: (_ for _ in ()).throw(RuntimeError("transient timeout"))
        try:
            v_during_outage = conn.get_portfolio_value(
                symbols=["ANTBUSDT"], quantities={"ANTBUSDT": 0.769}, fallback_prices={"ANTBUSDT": 77.95}
            )
            # Returns last known good portfolio value (63.80) instead of 59.94 (-6.05% false halt) or 123.74 (2x peak)
            self.assertAlmostEqual(v_during_outage, 63.80, places=2)
            self.assertFalse(rm.check_circuit_breaker(v_during_outage))
            self.assertAlmostEqual(rm.peak_balance, 63.80, places=2)
        finally:
            fc.get_account = orig_get_acct

        # 2. TelegramNotifier.trade_closed must NOT escape em-dash with backslash (valid MarkdownV2)
        tn = TelegramNotifier(make_cfg(ENABLE_TELEGRAM=True, TELEGRAM_TOKEN="T", TELEGRAM_CHAT_ID="C"))
        sent_md = []
        tn.send = lambda msg, parse_mode=None: sent_md.append((msg, parse_mode)) or True
        tn.trade_closed("ANTBUSDT", "OCO_TAKE_PROFIT", 77.95, 81.32, 4.32, duration_sec=3600, pnl_usdt=2.59)
        self.assertNotIn("\\—", sent_md[-1][0])
        self.assertIn("TRADE CLOSED — WIN", sent_md[-1][0])

        # 3. Daily heartbeat still fires on _scan_tick even when circuit breaker trips
        hb_events = []
        nt.daily_heartbeat = lambda pv, pk, oc, st: hb_events.append(pv)
        cfg.ENABLE_DAILY_HEARTBEAT = True
        eng._heartbeat_sent_date = "2026-01-01"
        fc.balances = [{"asset": "USDT", "free": "55.00", "locked": "0"}]
        conn.invalidate_balance_cache()
        eng._scan_tick()  # 55.00 vs 63.80 = -13.8% -> trips circuit breaker, AFTER sending heartbeat
        self.assertEqual(len(hb_events), 1)
        self.assertAlmostEqual(hb_events[0], 55.00, places=2)

        # 4. Scanner skips redundant 1h candle fetches when >30m into the hour or when 24h hint > -1.5%
        tf_calls = []
        sc = MarketScanner(conn, make_cfg(
            SCANNER_INTERVAL="15m", ENABLE_DUAL_TIMEFRAME=True, MAX_SIGNAL_AGE_SEC=480,
            ONE_HOUR_ONLY_SYMBOLS=["BTCUSDT"], MIN_SCORE_TO_TRADE=75,
            SPOT_ENABLE_CAPITULATION_LONG=True,
        ))
        sc._analyze_symbol_tf = lambda sym, tf: tf_calls.append((sym, tf)) or None
        sc._last_tickers_24h = {"ZECUSDT": {"priceChangePercent": "3.2"}}  # green +3.2% coin
        sc._is_1h_window_fresh = lambda: True
        sc._analyze_symbol("ZECUSDT")
        self.assertEqual(tf_calls, [("ZECUSDT", "15m")])  # skipped pointless 1h call on green coin

        tf_calls.clear()
        sc._is_1h_window_fresh = lambda: False  # e.g. :45 past the hour -> 1h signal would be stale
        sc._analyze_symbol("BTCUSDT")
        self.assertEqual(tf_calls, [])  # skipped stale 1h call

    def test_bnb_fee_reserve_zero_and_low_warnings(self):
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack(USE_TESTNET=False, WARN_ZERO_BNB=True, MIN_BNB_FEE_RESERVE_USDT=1.0)
        fc.get_symbol_ticker = lambda symbol: {"price": "600.0"} if symbol == "BNBUSDT" else {"price": "10.0"}

        # 1. Zero BNB -> ZERO_BNB warning + throttled Telegram alert on Live Spot
        fc.balances = [{"asset": "USDT", "free": "60.0", "locked": "0"}]
        conn.invalidate_balance_cache()
        st_zero = conn.check_bnb_fee_reserve(min_bnb_usdt=1.0)
        self.assertFalse(st_zero["ok"])
        self.assertEqual(st_zero["reason"], "ZERO_BNB")
        eng._check_bnb_reserve()
        self.assertEqual(len(nt.alerts), 1)
        self.assertIn("0.00 BNB", nt.alerts[-1])

        # 2. Low BNB (0.001 BNB * $600 = $0.60 < $1.00) -> LOW_BNB
        fc.balances = [{"asset": "USDT", "free": "60.0", "locked": "0"}, {"asset": "BNB", "free": "0.001", "locked": "0"}]
        conn.invalidate_balance_cache()
        st_low = conn.check_bnb_fee_reserve(min_bnb_usdt=1.0)
        self.assertFalse(st_low["ok"])
        self.assertEqual(st_low["reason"], "LOW_BNB")
        self.assertAlmostEqual(st_low["bnb_usdt"], 0.60, places=2)

        # 3. Healthy BNB ($3.00 >= $1.00) -> OK
        fc.balances = [{"asset": "USDT", "free": "60.0", "locked": "0"}, {"asset": "BNB", "free": "0.005", "locked": "0"}]
        conn.invalidate_balance_cache()
        st_ok = conn.check_bnb_fee_reserve(min_bnb_usdt=1.0)
        self.assertTrue(st_ok["ok"])
        self.assertAlmostEqual(st_ok["bnb_usdt"], 3.00, places=2)

    def test_circuit_breaker_latches_intraday_persists_halt_and_adapts_to_deposits(self):
        from risk_manager import RiskManager
        import dashboard
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack(MAX_DAILY_LOSS=6.0, MAX_TOTAL_DRAWDOWN_PCT=12.0)

        # Start at $100 -> drop to $93.50 (-6.5% >= 6%) -> trips and latches
        self.assertFalse(rm.check_circuit_breaker(100.0))
        self.assertTrue(rm.check_circuit_breaker(93.50))
        # Slight rebound 5m later to $94.50 (-5.5% < 6%) MUST remain halted for the rest of the UTC day!
        self.assertTrue(rm.check_circuit_breaker(94.50))

        # Dashboard state reflects halted=True
        dash_st = dashboard.collect_dashboard_state(".")
        self.assertTrue(dash_st["account"]["halted"])

        # Restart on same UTC day restores halted latch
        rm_reloaded = RiskManager(cfg)
        self.assertTrue(rm_reloaded.check_circuit_breaker(95.0))

        # Resetting baselines (e.g. after withdrawal) clears halt cleanly
        rm_reloaded.reset_circuit_breaker(60.0)
        self.assertFalse(rm_reloaded.check_circuit_breaker(60.0))

        # Intraday capital deposit ($60 -> $200 while flat) raises daily_start_bal to protect new funds
        self.assertFalse(rm_reloaded.check_circuit_breaker(200.0))
        self.assertAlmostEqual(rm_reloaded._daily_start_bal, 200.0, places=2)
        self.assertTrue(rm_reloaded.check_circuit_breaker(187.0))  # -6.5% off $200 trips immediately!

    def test_decimal_plain_strings_orderlist_oco_executing_fastpath_and_filter_guard(self):
        from binance.exceptions import BinanceAPIException
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()

        # 1. No scientific notation ('5e-05') on tiny BTC lots and 10-decimal meme prices preserved
        fc.get_symbol_info = lambda symbol=None: {
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.00001000", "minQty": "0.00001"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.0000000001"},
            ]
        }
        conn._info_cache.clear()
        self.assertEqual(conn._format_qty("BTCUSDT", 0.00005), "0.00005")
        self.assertNotIn("e", conn._format_qty("BTCUSDT", 0.00005).lower())
        self.assertEqual(conn._format_price("MEMEUSDT", 0.0000004567), "0.0000004567")

        # 2. Modern POST orderList/oco payload + fast EXECUTING short-circuit in get_oco_fill (0 history calls)
        post_calls = []
        history_calls = []

        class V3BinanceClient:
            def _post(self, path, signed=False, **kw):
                post_calls.append((path, signed, kw))
                return {"orderListId": 321, "listOrderStatus": "EXECUTING"}

            def _get(self, path, signed=False, **kw):
                return {"orderListId": 321, "listOrderStatus": "EXECUTING", "orders": [{"orderId": 1}, {"orderId": 2}]}

            def get_all_orders(self, **kw):
                history_calls.append(kw)
                return []

            def get_account(self):
                return {"balances": [{"asset": "BTC", "free": "0.00005", "locked": "0"}]}

            def get_symbol_info(self, symbol=None):
                return {
                    "filters": [
                        {"filterType": "LOT_SIZE", "stepSize": "0.00001", "minQty": "0.00001"},
                        {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                    ]
                }

        conn.client = V3BinanceClient()
        conn._info_cache.clear()
        oco = conn.create_oco_sell("BTCUSDT", 0.00005, take_profit=95000.0, stop_loss=88000.0)
        self.assertEqual(oco["orderListId"], 321)
        self.assertEqual(post_calls[0][0], "orderList/oco")
        payload = post_calls[0][2]["data"]
        self.assertEqual(payload["quantity"], "0.00005")
        self.assertEqual(payload["aboveType"], "LIMIT_MAKER")
        self.assertEqual(payload["belowType"], "STOP_LOSS_LIMIT")

        st = conn.get_oco_fill("BTCUSDT", 321)
        self.assertEqual(st["status"], "OPEN")
        self.assertEqual(len(history_calls), 0)  # Must NOT waste weight=20 get_all_orders while EXECUTING

        # 3. Permanent -1013 NOTIONAL rejection disables infinite _sync_oco_stop retry loop
        bot2, fc2, conn2, rm2, nt2, eng2, cfg2 = self._live_stack()
        pos = rm2.open_position("AAAUSDT", 100.0, 0.05, kind="scanner", atr_value=1.0, details={"oco_needs_sync": True})
        err_1013 = BinanceAPIException.__new__(BinanceAPIException)
        err_1013.code = -1013
        err_1013.status_code = 400
        err_1013.message = "Filter failure: NOTIONAL"
        Exception.__init__(err_1013, "APIError(code=-1013): Filter failure: NOTIONAL")
        fc2.create_oco_order = lambda **kw: (_ for _ in ()).throw(err_1013)
        eng2._sync_oco_stop("AAAUSDT", pos, 100.0)
        self.assertTrue(conn2.last_oco_filter_rejected)
        self.assertFalse(pos.details.get("oco_needs_sync"))

    def test_scanner_24h_rolling_high_crash_guard_and_forming_dump_guard(self):
        from scanner import MarketScanner
        n = 210
        closes = np.full(n, 0.285)
        highs = closes + 0.002
        lows = closes - 0.002
        vols = np.full(n, 100.0)
        # Pump to 0.326 3 hours ago, then crash -21% to 0.2575 on signal bar (while 24h change vs 0.285 is only -9.6%)
        closes[-15:-3] = 0.324
        highs[-15:-3] = 0.326
        closes[-2] = 0.2575
        lows[-2] = 0.2560
        vols[-2] = 600.0
        closes[-1] = 0.2575
        highs[-1] = 0.2580
        lows[-1] = 0.2570
        df_rug = pd.DataFrame({
            "open": closes, "high": highs, "low": lows, "close": closes,
            "volume": vols, "quote_vol": closes * vols,
        }, index=pd.date_range("2026-11-25", periods=n, freq="15min", tz="UTC"))

        ex = types.SimpleNamespace(
            get_candles=lambda *a, **k: df_rug,
            get_spread_pct=lambda s: 0.05,
            get_orderbook_imbalance=lambda s, depth=10: 1.5,
        )
        sc = MarketScanner(ex, make_cfg(STRATEGY_MODE="capitulation", MAX_24H_DUMP_PCT=-18.0, MAX_24H_HIGH_DUMP_PCT=-18.0))
        self.assertIsNone(sc._analyze_symbol_tf("MMTUSDT", "15m"))

        # Forming-candle active breakdown (>1.2% below closed signal candle) is also rejected
        closes2 = np.full(n, 100.0)
        vols2 = np.full(n, 100.0)
        closes2[-2] = 94.0
        vols2[-2] = 500.0
        closes2[-1] = 92.5  # -1.6% below 94.0 signal close -> active waterfall!
        df_waterfall = pd.DataFrame({
            "open": closes2, "high": closes2 + 0.2, "low": closes2 - 0.2, "close": closes2,
            "volume": vols2, "quote_vol": closes2 * vols2,
        }, index=pd.date_range("2026-11-25", periods=n, freq="15min", tz="UTC"))
        ex2 = types.SimpleNamespace(
            get_candles=lambda *a, **k: df_waterfall,
            get_spread_pct=lambda s: 0.05,
            get_orderbook_imbalance=lambda s, depth=10: 1.5,
        )
        sc2 = MarketScanner(ex2, make_cfg(STRATEGY_MODE="capitulation", MAX_FORMING_DUMP_PCT=-1.2))
        self.assertIsNone(sc2._analyze_symbol_tf("FALLUSDT", "15m"))

    def test_partial_fill_cumulative_loss_net_pnl_alerts_and_be_cooldown(self):
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack(ROUND_TRIP_FEE_PCT=0.2)

        # 1. 90% partial SL at $95 (-5%) + 10% final bounce at $101 (+1%) => overall net loss, increments streak & counts as 1 logical trade!
        pos = rm.open_position("PARTLOSSUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0)
        self.assertTrue(rm.partial_close_position("PARTLOSSUSDT", 0.9, 95.0, "STOP_LOSS", fill_id="P1"))
        self.assertTrue(rm.close_position("PARTLOSSUSDT", 101.0, "TAKE_PROFIT", fill_id="P2", executed_qty=0.1))
        self.assertEqual(rm.consecutive_losses, 1)
        stats = rm.get_expectancy_stats()
        self.assertEqual(stats["total_trades"], 1)
        self.assertEqual(stats["losses"], 1)
        self.assertLess(stats["net_pnl_usdt"], 0.0)

        # 2. +0.10% gross exit (-0.10% net after 0.20% fees) reports negative net PnL to notifier (never fake WIN)
        pos2 = rm.open_position("AAAUSDT", 100.0, 1.0, kind="scanner", atr_value=1.0)
        eng._finalize_sell_order(
            "AAAUSDT", pos2,
            {"fills": [{"price": "100.10", "qty": "1.0"}], "executedQty": "1.0", "cummulativeQuoteQty": "100.10"},
            1.0, 100.10, "TRAILING_STOP"
        )
        self.assertAlmostEqual(nt.closed[-1][4], -0.10, places=2)  # net pnl_pct < 0 -> LOSS card!

        # 3. Profitable Break-Even STOP_LOSS (+0.15% net) gets 1h cooldown, whereas losing TREND_INVALIDATED (-2.5% net) gets 12h lockout
        cd_be = eng._record_cooldown("BEUSDT", "OCO_STOP_LOSS", net_pnl_pct=0.15)
        cd_ti = eng._record_cooldown("TIUSDT", "TREND_INVALIDATED", net_pnl_pct=-2.50)
        self.assertEqual(cd_be, cfg.SYMBOL_COOLDOWN_SEC)
        self.assertEqual(cd_ti, cfg.COOLDOWN_AFTER_SL_SEC)

    def test_listing_age_filter_and_futures_oi_funding_confirmation(self):
        from scanner import MarketScanner
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack()

        # 1. Listing age caching: >= 60 days is cached permanently without repeating klines API calls
        kline_calls = []
        fc.get_klines = lambda symbol, interval, limit=65: (kline_calls.append(symbol) or [[0] * 12 for _ in range(65)])
        conn.market_client = fc
        self.assertEqual(conn.get_listing_age_days("SOLUSDT", min_days=60), 64)
        self.assertEqual(conn.get_listing_age_days("SOLUSDT", min_days=60), 64)
        self.assertEqual(len(kline_calls), 1)  # Cached permanently once >= 60d

        # Build a clean Tier-2 bull-pullback setup (base score = 78.0)
        n = 220
        closes = np.linspace(80.0, 106.0, n)
        vols = np.full(n, 10.0)
        closes[-42:-2] = 106.0
        closes[-2] = 103.2  # ~2.6% below EMA21, above EMA200 -> Tier-2 (base 78.0)
        vols[-2] = 35.0
        closes[-1] = 103.3
        df_t2 = pd.DataFrame({
            "open": closes, "high": closes + 0.2, "low": closes - 0.2, "close": closes,
            "volume": vols, "quote_vol": closes * vols,
        }, index=pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC"))

        state = {"age": 12, "oi": 0.0, "fund": 0.0}
        ex_mock = types.SimpleNamespace(
            get_candles=lambda *a, **k: df_t2,
            get_listing_age_days=lambda s, min_days=60: state["age"],
            get_spread_pct=lambda s: 0.04,
            get_orderbook_imbalance=lambda s, depth=10: 1.6,  # +8 raw OB
            get_futures_sentiment=lambda s, period="15m": {
                "available": True, "oi_change_pct": state["oi"], "funding_pct": state["fund"],
            },
        )
        sc = MarketScanner(ex_mock, make_cfg(
            STRATEGY_MODE="capitulation", ENABLE_LISTING_AGE_FILTER=True, MIN_LISTING_AGE_DAYS=60,
            ENABLE_FUTURES_CONFIRMATION=True, FUTURES_MAX_OI_SPIKE_PCT=5.0, FUTURES_MAX_FUNDING_PCT=0.05,
        ))

        # A. Brand-new listing (12d < 60d) -> blocked
        self.assertIsNone(sc._analyze_symbol_tf("NEWCOINUSDT", "15m"))

        # B. Seasoned coin (90d), but Futures OI spiking +7.5% into the crash (short pile-on) -> blocked
        state.update({"age": 90, "oi": 7.5, "fund": 0.0})
        self.assertIsNone(sc._analyze_symbol_tf("SHORTPILEUSDT", "15m"))

        # C. Seasoned coin, but Futures funding overcrowded long (+0.08% > +0.05%) -> blocked
        state.update({"age": 90, "oi": -1.0, "fund": 0.08})
        self.assertIsNone(sc._analyze_symbol_tf("CROWDLONGUSDT", "15m"))

        # D. Genuine liquidation flush (OI -3.5%, funding -0.02%) -> boosted, yet Tier-2 stays <= 84 (< 85 Bear gate!)
        state.update({"age": 90, "oi": -3.5, "fund": -0.02})
        res = sc._analyze_symbol_tf("SOLUSDT", "15m")
        self.assertIsNotNone(res)
        self.assertEqual(res.score, 84.0)
        self.assertLess(res.score, 85.0)
        self.assertIn("Futures OI flush", res.reason)

    def test_limit_maker_entry_fill_fallback_and_bounce_abort(self):
        from scanner import ScanResult
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack(
            USE_LIMIT_MAKER_ENTRY=True, LIMIT_MAKER_WAIT_SEC=1.0, MAX_TRADE_USDT=60.0,
        )
        conn.market_client = fc
        fc.get_order_book = lambda symbol, limit=5: {"bids": [["50.00", "100"]], "asks": [["50.05", "100"]]}
        fc.price = 50.02

        orig_sleep = time.sleep
        time.sleep = lambda s: None
        try:
            # Case 1: LIMIT_MAKER fills immediately as maker -> 0 market buy calls!
            lm_calls = []
            mkt_calls = []
            fc.create_order = lambda **kw: (lm_calls.append(kw) or {
                "symbol": kw["symbol"], "clientOrderId": kw["newClientOrderId"],
                "status": "FILLED", "executedQty": "1.200", "cummulativeQuoteQty": "60.00",
                "fills": [{"price": "50.00", "qty": "1.200", "commission": "0.0", "commissionAsset": "BNB"}],
            })
            fc.order_market_buy = lambda **kw: (mkt_calls.append(kw) or {})
            sig1 = ScanResult(
                symbol="SOLUSDT", score=88.0, raw_score=85.0, pump_penalty=0.0, reason="Test",
                close_price=50.02, rsi=18.0, volume_ratio=2.5, pct_change_24h=-4.0, atr=0.8,
                breakout_atr_ratio=2.0, bid_ask_ratio=1.5, last_closed_time=int(time.time()) - 30,
            )
            self.assertTrue(eng._execute_entry(sig1))
            self.assertEqual(len(lm_calls), 1)
            self.assertEqual(lm_calls[0]["type"], "LIMIT_MAKER")
            self.assertEqual(lm_calls[0]["price"], "50")
            self.assertEqual(len(mkt_calls), 0)
            self.assertTrue(rm.has_position("SOLUSDT"))
            rm.close_position("SOLUSDT", 51.0, "TAKE_PROFIT", fill_id="CLOSE_SOL")

            # Case 2: LIMIT_MAKER stays NEW, cancels with 0 fill, price calm -> rotates OID & executes Market fallback
            lm_calls.clear()
            mkt_calls.clear()
            lm_state = {"status": "NEW"}
            fc.create_order = lambda **kw: (lm_calls.append(kw) or {
                "symbol": kw["symbol"], "clientOrderId": kw["newClientOrderId"],
                "status": "NEW", "executedQty": "0.0", "cummulativeQuoteQty": "0.0",
            })
            fc.get_order = lambda symbol, origClientOrderId: {
                "symbol": symbol, "clientOrderId": origClientOrderId,
                "status": lm_state["status"], "executedQty": "0.0", "cummulativeQuoteQty": "0.0",
            }
            fc.cancel_order = lambda symbol, origClientOrderId: (
                lm_state.update({"status": "CANCELED"}) or {"status": "CANCELED", "clientOrderId": origClientOrderId}
            )
            fc.order_market_buy = lambda **kw: (mkt_calls.append(kw) or {
                "symbol": kw["symbol"], "clientOrderId": kw["newClientOrderId"],
                "status": "FILLED", "executedQty": "1.198", "cummulativeQuoteQty": "60.00",
                "fills": [{"price": "50.08", "qty": "1.198", "commission": "0.0", "commissionAsset": "BNB"}],
            })
            sig2 = ScanResult(
                symbol="AVAXUSDT", score=88.0, raw_score=85.0, pump_penalty=0.0, reason="Test",
                close_price=50.02, rsi=18.0, volume_ratio=2.5, pct_change_24h=-4.0, atr=0.8,
                breakout_atr_ratio=2.0, bid_ask_ratio=1.5, last_closed_time=int(time.time()) - 30,
            )
            self.assertTrue(eng._execute_entry(sig2))
            self.assertEqual(len(lm_calls), 1)
            self.assertEqual(len(mkt_calls), 1)
            self.assertNotEqual(lm_calls[0]["newClientOrderId"], mkt_calls[0]["newClientOrderId"])
            self.assertTrue(rm.has_position("AVAXUSDT"))
            rm.close_position("AVAXUSDT", 51.0, "TAKE_PROFIT", fill_id="CLOSE_AVAX")

            # Case 3: LIMIT_MAKER unfilled AND price already bounced +1.0% away -> aborts without late market chase!
            lm_calls.clear()
            mkt_calls.clear()
            lm_state["status"] = "NEW"
            fc.price = 50.60  # +1.2% above 50.00 bid (> +0.45% max bounce)
            sig3 = ScanResult(
                symbol="LINKUSDT", score=88.0, raw_score=85.0, pump_penalty=0.0, reason="Test",
                close_price=50.02, rsi=18.0, volume_ratio=2.5, pct_change_24h=-4.0, atr=0.8,
                breakout_atr_ratio=2.0, bid_ask_ratio=1.5, last_closed_time=int(time.time()) - 30,
            )
            self.assertFalse(eng._execute_entry(sig3))
            self.assertEqual(len(lm_calls), 1)
            self.assertEqual(len(mkt_calls), 0)  # Refused late market chase!
            self.assertFalse(rm.has_position("LINKUSDT"))
        finally:
            time.sleep = orig_sleep

    def test_futures_short_risk_math_break_even_trailing_and_stops(self):
        from risk_manager import RiskManager, compute_stops
        cfg = make_cfg(
            TRADING_MARKET="futures",
            ROUND_TRIP_FEE_PCT=0.10,
            MIN_TRAILING_PROFIT_PCT=1.6,
            BREAK_EVEN_TRIGGER_PCT=1.8,
            BREAK_EVEN_SLIPPAGE_BUFFER_PCT=0.10,
            SCANNER_TRAILING_STOP=True,
            SCANNER_TRAILING_OFFSET=0.7,
            FUTURES_SHORT_MAX_STOP_LOSS_PCT=3.5,
            FUTURES_SHORT_MIN_TP_PCT=2.2,
            POSITIONS_FILE=os.path.join(self.tmp, "pos_fut.json"),
            TRADE_LOG_FILE=os.path.join(self.tmp, "tl_fut.json"),
            LOSS_STATE_FILE=os.path.join(self.tmp, "ls_fut.json"),
        )
        sl, tp, trail, off = compute_stops(cfg, "scanner", 100.0, atr_value=0.8, side="SHORT")
        self.assertGreater(sl, 100.0)
        self.assertLessEqual(sl, 103.5001)
        self.assertLess(tp, 100.0)
        self.assertLessEqual(tp, 97.8001)
        self.assertTrue(trail)

        rm = RiskManager(cfg)
        pos = rm.open_position("SOLUSDT", 100.0, 2.0, kind="scanner", atr_value=0.8, side="SHORT")
        self.assertIsNotNone(pos)
        self.assertTrue(pos.is_short)
        self.assertEqual(pos.side, "SHORT")

        # Price drops to $98.00 (+2.0% profit on SHORT) -> Break-Even lowers SL below $100 entry!
        act1 = rm.evaluate(pos, 98.0)
        self.assertEqual(act1, "HOLD")
        self.assertLess(pos.stop_loss, 100.0)
        self.assertAlmostEqual(pos.stop_loss, 99.80, places=2)  # 100 * (1 - 0.20%)

        # Price bounces +0.8% off $98.00 low to $98.79 (>= 0.7% trailing offset) -> TRAILING_STOP
        act2 = rm.evaluate(pos, 98.79)
        self.assertEqual(act2, "TRAILING_STOP")
        self.assertAlmostEqual(pos.mfe_pct(), 2.0, places=2)

        # Partial + final close on SHORT logs positive net USDT profit and side="SHORT"
        self.assertTrue(rm.partial_close_position("SOLUSDT", 1.0, 98.50, "TRAILING_STOP", fill_id="SH_P1"))
        self.assertTrue(rm.close_position("SOLUSDT", 98.50, "TRAILING_STOP", fill_id="SH_P2", executed_qty=1.0))
        stats = rm.get_expectancy_stats()
        self.assertEqual(stats["total_trades"], 1)
        self.assertEqual(stats["wins"], 1)
        self.assertGreater(stats["net_pnl_usdt"], 2.5)  # +$3.00 gross - ~$0.20 fees = ~+$2.80
        self.assertEqual(rm._trade_log[-1]["side"], "SHORT")

    def test_scanner_extreme_climax_short_and_spot_isolation(self):
        from scanner import MarketScanner
        n = 140
        closes = np.full(n, 100.0)
        vols = np.full(n, 100.0)
        # Gentle ramp then sudden +5.5% climax candle on closed bar [-2] (< +14% 24h anti-squeeze limit)
        closes[-15:-2] = np.linspace(100.0, 102.0, 13)
        closes[-2] = 108.5  # > Upper BB, RSI > 85, stretch above EMA21 > +5%
        vols[-2] = 400.0    # > 2.2x volume climax
        closes[-1] = 108.4  # live bar calm inside entry zone
        df_climax = pd.DataFrame({
            "open": closes - 0.3, "high": closes + 0.4, "low": closes - 0.4, "close": closes,
            "volume": vols, "quote_vol": closes * vols,
        }, index=pd.date_range("2026-11-25", periods=n, freq="15min", tz="UTC"))

        f_state = {"fund": 0.04}
        ex_mock = types.SimpleNamespace(
            get_candles=lambda *a, **k: df_climax,
            get_listing_age_days=lambda s, min_days=60: 120,
            get_spread_pct=lambda s: 0.03,
            get_orderbook_imbalance=lambda s, depth=10: 0.75,
            get_futures_sentiment=lambda s, period="15m": {
                "available": True, "oi_change_pct": 2.0, "funding_pct": f_state["fund"],
            },
        )

        # 1. Spot mode NEVER emits SHORT signals
        sc_spot = MarketScanner(ex_mock, make_cfg(TRADING_MARKET="spot", STRATEGY_MODE="capitulation", MIN_SCORE_TO_TRADE=75))
        res_spot = sc_spot._analyze_symbol("ADAUSDT")
        self.assertTrue(res_spot is None or res_spot.score < 75.0)
        if res_spot is not None:
            self.assertEqual(res_spot.side, "LONG")

        # 2. Futures mode ('both'): Climax SHORT is safely OFF by default, and emits SHORT when explicitly enabled on $80M-volume major coin
        sc_fut_def = MarketScanner(ex_mock, make_cfg(
            TRADING_MARKET="futures", FUTURES_DIRECTION="both",
            STRATEGY_MODE="capitulation", MIN_SCORE_TO_TRADE=75,
            FUTURES_SHORT_MIN_VOLUME_USDT=50_000_000,
        ))
        sc_fut_def._last_tickers_24h = {"ADAUSDT": {"quoteVolume": "80000000", "priceChangePercent": "8.5"}}
        self.assertIsNone(sc_fut_def._analyze_symbol("ADAUSDT"))

        sc_fut = MarketScanner(ex_mock, make_cfg(
            TRADING_MARKET="futures", FUTURES_DIRECTION="both",
            FUTURES_ENABLE_CLIMAX_SHORT=True,
            STRATEGY_MODE="capitulation", MIN_SCORE_TO_TRADE=75,
            FUTURES_SHORT_MIN_VOLUME_USDT=50_000_000,
        ))
        sc_fut._last_tickers_24h = {"ADAUSDT": {"quoteVolume": "80000000", "priceChangePercent": "8.5"}}
        res_sh = sc_fut._analyze_symbol("ADAUSDT")
        self.assertIsNotNone(res_sh)
        self.assertEqual(res_sh.side, "SHORT")
        self.assertGreaterEqual(res_sh.score, 86.0)

        # 3. Low-volume altcoin ($22M < $50M short floor) is blocked from shorting
        sc_fut._last_tickers_24h = {"SMALLUSDT": {"quoteVolume": "22000000", "priceChangePercent": "8.5"}}
        res_small = sc_fut._analyze_symbol("SMALLUSDT")
        self.assertTrue(res_small is None or res_small.score < 75.0)

        # 4. Deeply negative funding (-0.06% short-squeeze fuel) blocks SHORT entry
        sc_fut._last_tickers_24h = {"ADAUSDT": {"quoteVolume": "80000000", "priceChangePercent": "8.5"}}
        f_state["fund"] = -0.06
        res_sqz = sc_fut._analyze_symbol("ADAUSDT")
        self.assertTrue(res_sqz is None or res_sqz.score < 75.0)

    def test_futures_connector_isolated_leverage_gtx_bracket_and_short_lifecycle(self):
        import exchange as ex_mod
        from scanner import ScanResult
        from binance.exceptions import BinanceAPIException

        bot, fc, _, _, nt, _, cfg = self._live_stack(
            TRADING_MARKET="futures",
            FUTURES_LEVERAGE=2,
            FUTURES_MARGIN_TYPE="ISOLATED",
            FUTURES_DIRECTION="both",
            USE_LIMIT_MAKER_ENTRY=True,
            LIMIT_MAKER_WAIT_SEC=1.0,
            MAX_TRADE_USDT=30.0,
            USE_RISK_BASED_SIZING=False,
            ROUND_TRIP_FEE_PCT=0.10,
            LOSS_STATE_FILE=os.path.join(self.tmp, "loss_state_futures.json"),
            SCANNER_STATE_FILE=os.path.join(self.tmp, "scanner_state_futures.json"),
        )

        # Attach USD-M Futures endpoints to FakeClient
        fut_state = {
            "pos_amt": 0.0,
            "price": 100.0,
            "orders": {},
            "next_id": 500,
            "margin_calls": [],
            "lev_calls": [],
            "cancel_all": 0,
        }
        fc.futures_time = lambda: {"serverTime": int(time.time() * 1000)}
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        fc.futures_exchange_info = lambda: {
            "symbols": [{
                "symbol": "SOLUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.01", "stepSize": "0.01"},
                    {"filterType": "MARKET_LOT_SIZE", "minQty": "0.01", "stepSize": "0.01"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                    {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                ],
            }]
        }
        fc.futures_account = lambda: {
            "canTrade": True,
            "totalWalletBalance": "60.0",
            "totalMarginBalance": "60.0",
            "availableBalance": "60.0",
            "assets": [{"asset": "USDT", "walletBalance": "60.0", "marginBalance": "60.0", "availableBalance": "60.0"}],
        }
        fc.futures_symbol_ticker = lambda symbol: {"price": str(fut_state["price"])}
        fc.futures_order_book = lambda symbol, limit=5: {"bids": [["99.98", "50"]], "asks": [["100.00", "50"]]}
        fc.futures_position_information = lambda symbol: [{"symbol": symbol, "positionAmt": str(fut_state["pos_amt"])}]

        def _change_margin(symbol, marginType):
            fut_state["margin_calls"].append((symbol, marginType))
            # Simulate Binance -4046 ("No need to change margin type") -> should be treated as success!
            err = BinanceAPIException.__new__(BinanceAPIException)
            err.code = -4046
            err.message = "No need to change margin type."
            err.status_code = 400
            raise err

        fc.futures_change_margin_type = _change_margin
        fc.futures_change_leverage = lambda symbol, leverage: fut_state["lev_calls"].append((symbol, leverage)) or {"leverage": leverage}

        def _create_fut_order(**kw):
            fut_state["next_id"] += 1
            oid = fut_state["next_id"]
            otype = kw.get("type")
            if otype == "LIMIT" and kw.get("timeInForce") == "GTX":
                qty_f = float(kw["quantity"])
                fut_state["pos_amt"] = -qty_f if kw["side"] == "SELL" else qty_f
                o = {
                    "orderId": oid, "symbol": kw["symbol"], "side": kw["side"], "type": "LIMIT",
                    "clientOrderId": kw.get("newClientOrderId", f"oid-{oid}"),
                    "status": "FILLED", "executedQty": kw["quantity"], "avgPrice": kw["price"],
                    "cumQuote": str(qty_f * float(kw["price"])), "updateTime": int(time.time() * 1000),
                }
            else:
                o = {
                    "orderId": oid, "symbol": kw["symbol"], "side": kw["side"], "type": otype,
                    "stopPrice": kw.get("stopPrice", "0"), "status": "NEW", "executedQty": "0",
                    "avgPrice": "0", "updateTime": int(time.time() * 1000),
                }
            fut_state["orders"][oid] = o
            return o

        fc.futures_create_order = _create_fut_order
        fc.futures_get_order = lambda symbol, orderId=None, origClientOrderId=None: (
            fut_state["orders"].get(int(orderId)) if orderId is not None else next(
                (v for v in fut_state["orders"].values() if v.get("clientOrderId") == origClientOrderId), None
            )
        )
        fc.futures_get_open_orders = lambda symbol: [
            v for v in fut_state["orders"].values() if v.get("status") == "NEW"
        ]
        def _cancel_all(symbol):
            fut_state["cancel_all"] += 1
            for v in fut_state["orders"].values():
                if v.get("status") == "NEW":
                    v["status"] = "CANCELED"
            return {"code": 200}
        fc.futures_cancel_all_open_orders = _cancel_all

        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fut_conn = ex_mod.create_connector(cfg)
        self.assertTrue(fut_conn.is_futures)
        fut_conn.market_client = fc

        from risk_manager import RiskManager
        rm_fut = RiskManager(cfg)
        rm_fut.set_exchange(fut_conn)
        eng_fut = bot.ScannerEngine(fut_conn, rm_fut, nt)

        # 1. Execute 2x SHORT entry ($30 margin -> $60 notional = 0.60 SOL @ $100.00 via GTX post-only)
        sig_short = ScanResult(
            symbol="SOLUSDT", score=88.0, raw_score=88.0, pump_penalty=0.0,
            reason="Extreme climax SHORT", close_price=100.0, rsi=85.0, volume_ratio=3.0,
            pct_change_24h=9.0, atr=0.8, breakout_atr_ratio=2.5, bid_ask_ratio=0.75,
            last_closed_time=int(time.time()) - 20, side="SHORT",
        )
        self.assertTrue(eng_fut._execute_entry(sig_short))
        self.assertEqual(fut_state["margin_calls"], [("SOLUSDT", "ISOLATED")])
        self.assertEqual(fut_state["lev_calls"], [("SOLUSDT", 2)])

        pos = rm_fut.get_position("SOLUSDT")
        self.assertIsNotNone(pos)
        self.assertTrue(pos.is_short)
        self.assertAlmostEqual(pos.quantity, 0.60, places=2)  # $30 * 2x = $60 / $100 = 0.60 SOL
        self.assertIn(":", str(pos.details.get("oco_order_list_id")))  # 'sl_oid:tp_oid'

        # 2. Price drops -1.9% to $98.10 -> Break-Even arms below $100 AND syncs new BUY STOP_MARKET on exchange!
        fut_state["price"] = 98.10
        old_bracket = pos.details["oco_order_list_id"]
        eng_fut._monitor_tick()
        pos = rm_fut.get_position("SOLUSDT")
        self.assertLess(pos.stop_loss, 100.0)
        self.assertNotEqual(pos.details["oco_order_list_id"], old_bracket)

        # 3. TAKE_PROFIT_MARKET leg fills on Binance @ $97.50 -> sibling STOP_MARKET canceled & winning trade logged!
        sl_oid_s, tp_oid_s = pos.details["oco_order_list_id"].split(":")
        tp_ord = fut_state["orders"][int(tp_oid_s)]
        tp_ord.update({"status": "FILLED", "executedQty": "0.60", "avgPrice": "97.50", "cumQuote": "58.50"})
        fut_state["pos_amt"] = 0.0
        fut_state["price"] = 97.50
        eng_fut._monitor_tick()

        self.assertFalse(rm_fut.has_position("SOLUSDT"))
        self.assertEqual(fut_state["orders"][int(sl_oid_s)]["status"], "CANCELED")
        stats = rm_fut.get_expectancy_stats()
        self.assertEqual(stats["total_trades"], 1)
        self.assertEqual(stats["wins"], 1)
        self.assertGreater(stats["net_pnl_usdt"], 1.35)  # ($100 - $97.50) * 0.60 - fees = ~+$1.44 USDT

    def test_futures_algo_order_bracket_and_demo_fapi_url(self):
        import exchange as ex_mod
        bot, fc, _, _, nt, _, cfg = self._live_stack(
            TRADING_MARKET="futures",
            USE_TESTNET=True,
            FUTURES_LEVERAGE=2,
        )
        fc.futures_time = lambda: {"serverTime": int(time.time() * 1000)}
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        fc.futures_exchange_info = lambda: {
            "symbols": [{
                "symbol": "ETHUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.001", "stepSize": "0.001"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                    {"filterType": "MIN_NOTIONAL", "notional": "20.0"},
                ],
            }]
        }
        algo_store = {"next_aid": 9000, "algos": {}, "cancel_open_calls": 0}
        fc.futures_get_order = lambda symbol, orderId=None, origClientOrderId=None: {
            "orderId": orderId, "symbol": symbol, "status": "FILLED",
            "executedQty": "0.100", "avgPrice": "2560.00", "cumQuote": "256.00",
            "updateTime": int(time.time() * 1000),
        }

        def _req_fapi(method, path, signed=False, **kw):
            data = kw.get("data") or {}
            if method == "post" and path == "algoOrder":
                algo_store["next_aid"] += 1
                aid = algo_store["next_aid"]
                rec = {
                    "algoId": aid, "algoType": data.get("algoType"), "orderType": data.get("type"),
                    "symbol": data.get("symbol"), "side": data.get("side"),
                    "triggerPrice": data.get("triggerPrice"), "algoStatus": "NEW",
                    "actualOrderId": "", "updateTime": int(time.time() * 1000),
                }
                algo_store["algos"][aid] = rec
                return rec
            if method == "get" and path == "algoOrder":
                return algo_store["algos"].get(int(data["algoId"]))
            if method == "delete" and path == "algoOpenOrders":
                algo_store["cancel_open_calls"] += 1
                for v in algo_store["algos"].values():
                    if v["algoStatus"] == "NEW":
                        v["algoStatus"] = "CANCELED"
                return {"code": 200}
            raise RuntimeError(f"Unexpected {method} {path}")

        fc._request_futures_api = _req_fapi

        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fut_conn = ex_mod.create_connector(cfg)
        self.assertEqual(fc.FUTURES_TESTNET_URL, "https://demo-fapi.binance.com/fapi")

        bracket = fut_conn.create_oco_sell("ETHUSDT", 0.100, 2560.0, 2440.0, side="LONG")
        self.assertIsNotNone(bracket)
        self.assertTrue(str(bracket["orderListId"]).startswith("ALGO:"))

        # Initially OPEN
        st_open = fut_conn.get_oco_fill("ETHUSDT", bracket["orderListId"])
        self.assertEqual(st_open["status"], "OPEN")

        # Trigger TP algo leg -> fetches actualOrderId fill & cancels sibling SL algo leg!
        tp_aid = bracket["tp_algo_id"]
        sl_aid = bracket["sl_algo_id"]
        algo_store["algos"][tp_aid].update({"algoStatus": "TRIGGERED", "actualOrderId": "777123"})
        st_fill = fut_conn.get_oco_fill("ETHUSDT", bracket["orderListId"])
        self.assertEqual(st_fill["status"], "FILLED")
        self.assertAlmostEqual(st_fill["price"], 2560.0, places=2)
        self.assertEqual(st_fill["type"], "TAKE_PROFIT_MARKET")
        self.assertEqual(algo_store["algos"][sl_aid]["algoStatus"], "CANCELED")

    def test_futures_algo_audit_fixes_cta_trend_60usd_slots_and_backtester(self):
        from pathlib import Path
        import exchange as ex_mod
        import dashboard
        import scan_logger
        from scanner import MarketScanner, ScanResult
        from risk_manager import RiskManager, compute_stops
        from backtest import StrategyBacktester

        # 1. Bug 1 & Bug 2: Rejected/Expired algo child (0 qty) or lookup outage NEVER fakes FILLED; openAlgoOrders & cancel failure honored
        bot, fc, _, _, nt, _, cfg = self._live_stack(
            TRADING_MARKET="futures", USE_TESTNET=True, FUTURES_LEVERAGE=2,
            MAX_OPEN_TRADES=2, MAX_TRADE_USDT=0.0, SCANNER_TRADE_PCT=96.0,
        )
        fc.futures_time = lambda: {"serverTime": int(time.time() * 1000)}
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        fc.futures_exchange_info = lambda: {
            "symbols": [{
                "symbol": "SOLUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.01", "stepSize": "0.01"},
                    {"filterType": "MARKET_LOT_SIZE", "minQty": "0.01", "stepSize": "0.01"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                    {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                ],
            }, {
                "symbol": "BTCUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.001", "stepSize": "0.001"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.10"},
                    {"filterType": "MIN_NOTIONAL", "notional": "50.0"},
                ],
            }]
        }
        st_sim = {
            "algos": {
                101: {"algoId": 101, "orderType": "STOP_MARKET", "algoStatus": "FINISHED", "actualOrderId": "888", "triggerPrice": "96.0", "updateTime": 100},
                102: {"algoId": 102, "orderType": "TAKE_PROFIT_MARKET", "algoStatus": "NEW", "actualOrderId": "", "triggerPrice": "104.0", "updateTime": 90},
            },
            "child_err": True,
            "child_qty": "0.0",
            "child_status": "EXPIRED",
            "cancel_boom": False,
            "mark_px": 99.50,
            "last_px": 94.00,  # Scam-wick below SL $96 while mark_px is safely $99.50!
        }
        def _fapi(method, path, signed=False, **kw):
            data = kw.get("data") or {}
            if method == "get" and path == "algoOrder":
                return st_sim["algos"].get(int(data["algoId"]))
            if method == "get" and path == "openAlgoOrders":
                return [v for v in st_sim["algos"].values() if v["algoStatus"] == "NEW"]
            if method == "delete" and path == "algoOpenOrders":
                if st_sim["cancel_boom"]:
                    raise ConnectionError("network timeout")
                for v in st_sim["algos"].values():
                    if v["algoStatus"] == "NEW":
                        v["algoStatus"] = "CANCELED"
                return {"code": 200}
            raise RuntimeError(f"Unexpected {method} {path}")

        def _get_ord(symbol, orderId=None, origClientOrderId=None):
            if st_sim["child_err"]:
                raise ConnectionError("lookup timeout")
            return {"orderId": orderId, "symbol": symbol, "status": st_sim["child_status"], "executedQty": st_sim["child_qty"], "avgPrice": "0"}

        fc._request_futures_api = _fapi
        fc.futures_get_order = _get_ord
        fc.futures_get_open_orders = lambda symbol: []
        fc.futures_cancel_all_open_orders = lambda symbol: {"code": 200}
        fc.futures_symbol_ticker = lambda symbol: {"price": str(st_sim["last_px"])}
        fc.futures_mark_price = lambda symbol: {"markPrice": str(st_sim["mark_px"])}
        fc.futures_account = lambda: {
            "canTrade": True, "totalWalletBalance": "60.0", "totalMarginBalance": "60.0", "availableBalance": "60.0",
            "assets": [{"asset": "USDT", "walletBalance": "60.0", "marginBalance": "60.0", "availableBalance": "60.0"}],
        }

        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn = ex_mod.create_connector(cfg)

        # Transient error fetching actualOrderId -> UNKNOWN (never fake FILLED!)
        r_unk = fconn.get_oco_fill("SOLUSDT", "ALGO:101:102")
        self.assertEqual(r_unk["status"], "UNKNOWN")
        self.assertEqual(st_sim["algos"][102]["algoStatus"], "NEW")  # Sibling TP NOT prematurely canceled!

        # Child EXPIRED with 0 qty while sibling TP is still NEW -> stays OPEN (never fake FILLED!)
        st_sim["child_err"] = False
        r_exp = fconn.get_oco_fill("SOLUSDT", "ALGO:101:102")
        self.assertEqual(r_exp["status"], "OPEN")

        # Network timeout during algoOpenOrders cancel returns False
        st_sim["cancel_boom"] = True
        self.assertFalse(fconn.cancel_open_orders("SOLUSDT"))
        st_sim["cancel_boom"] = False
        self.assertEqual(len(fconn.get_open_orders_strict("SOLUSDT")), 1)  # Sees openAlgoOrders!

        # 2. Bug 3 & Bug 4: MARK_PRICE ignores LAST_PRICE scam-wick; sub-$5 Futures remainder is still sellable
        self.assertAlmostEqual(fconn.get_mark_price("SOLUSDT"), 99.50, places=2)
        self.assertTrue(fconn.is_sellable_qty("SOLUSDT", 0.03, ref_price=100.0))  # $3.00 < $5 minNotional, >= 0.01 minQty!

        # 3. $60 2-Slot Auto-Compounding & BTC 0.001 minLot Affordability Check
        self.assertTrue(fconn.is_affordable_entry_notional("SOLUSDT", 55.20, ref_price=100.0))
        self.assertFalse(fconn.is_affordable_entry_notional("BTCUSDT", 55.20, ref_price=60000.0))  # 0.001 BTC = $60 > $55.20!

        # 4. CTA 4h Multi-Speed Trend Rider + Chandelier Ratchet + Dashboard & ScanLogger Short Fixes
        idx_4h = pd.date_range("2026-09-01", periods=250, freq="4h", tz="UTC")
        trend_c = np.concatenate([np.full(180, 100.0), np.linspace(100.5, 132.0, 68), [135.0, 135.2]])
        df_4h = pd.DataFrame({
            "open": trend_c - 0.3, "high": trend_c + 0.8, "low": trend_c - 0.8,
            "close": trend_c, "volume": np.full(250, 500.0), "quote_vol": trend_c * 500.0,
        }, index=idx_4h)
        ex_cta = types.SimpleNamespace(
            get_candles=lambda sym, interval, limit=300: df_4h if interval == "4h" else None,
            get_listing_age_days=lambda s, min_days=60: 200,
            get_spread_pct=lambda s: 0.03,
        )
        sc_cta = MarketScanner(ex_cta, make_cfg(ENABLE_CTA_TREND_ENGINE=True, TRADING_MARKET="spot"))
        res_cta = sc_cta._analyze_cta_trend_4h("SOLUSDT", is_futures=False, direction="long_only")
        self.assertIsNotNone(res_cta)
        self.assertEqual(res_cta.candidate_type, "cta_trend")
        self.assertEqual(res_cta.side, "LONG")
        self.assertGreaterEqual(res_cta.score, 86.0)

        # Chandelier ratchet + CTA Break-Even lock raises CTA stop_loss cleanly as trend advances
        rm_cta = RiskManager(make_cfg(
            POSITIONS_FILE=os.path.join(self.tmp, "p_cta.json"),
            TRADE_LOG_FILE=os.path.join(self.tmp, "t_cta.json"),
            LOSS_STATE_FILE=os.path.join(self.tmp, "l_cta.json"),
            CTA_CHANDELIER_ATR_MULT=3.5,
        ))
        p_cta = rm_cta.open_position("SOLUSDT", 100.0, 1.0, kind="cta_trend", atr_value=2.0, details={"atr": 2.0})
        init_sl = p_cta.stop_loss
        self.assertAlmostEqual(init_sl, 93.0, places=2)  # 100 - 3.5 * 2.0
        # At +3.5% gain (103.5), Chandelier (103.5 - 7 = 96.5) is still underwater, so CTA Break-Even locks profit above 100!
        self.assertEqual(rm_cta.evaluate(p_cta, 103.5), "HOLD")
        self.assertGreater(p_cta.stop_loss, 100.20)
        self.assertEqual(rm_cta.evaluate(p_cta, 112.0), "HOLD")  # +12% trend -> Chandelier raises SL to 112 - 7 = 105!
        self.assertAlmostEqual(p_cta.stop_loss, 105.0, places=2)

        # ScanLogger Short forward PnL sign & Dashboard Futures mode badge
        old_sl_file = scan_logger.SCAN_LOG_FILE
        scan_logger.SCAN_LOG_FILE = Path(self.tmp) / "scan_sh.jsonl"
        try:
            sh_cand = ScanResult(
                symbol="SOLUSDT", score=88.0, raw_score=88.0, pump_penalty=0.0, reason="Short",
                close_price=100.0, rsi=85.0, volume_ratio=3.0, pct_change_24h=8.0, atr=1.0,
                breakout_atr_ratio=2.0, bid_ask_ratio=0.7, last_closed_time=int(time.time()), side="SHORT",
            )
            scan_logger.log_scan_candidates([sh_cand])
            rec = json.loads(scan_logger.SCAN_LOG_FILE.read_text(encoding="utf-8").strip())
            rec["ts"] = time.time() - 4000
            scan_logger.SCAN_LOG_FILE.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            scan_logger.update_forward_returns(types.SimpleNamespace(get_price=lambda s: 95.0))
            rec_after = json.loads(scan_logger.SCAN_LOG_FILE.read_text(encoding="utf-8").strip())
            self.assertAlmostEqual(rec_after["pnl_1h_pct"], 5.0, places=2)  # Short 100 -> 95 = +5.0%!
        finally:
            scan_logger.SCAN_LOG_FILE = old_sl_file

        with unittest.mock.patch.object(dashboard.cfg, "TRADING_MARKET", "futures"), \
             unittest.mock.patch.object(dashboard.cfg, "USE_TESTNET", False), \
             unittest.mock.patch.object(dashboard.cfg, "FUTURES_LEVERAGE", 2):
            d_st = dashboard.collect_dashboard_state(self.tmp)
            self.assertEqual(d_st["mode"], "LIVE FUTURES (2x)")

        # 5. StrategyBacktester Futures + CTA Trend + 8h Funding exact Gate 0 accounting parity
        bt_fut = StrategyBacktester(
            initial_capital=60.0, trade_size_usdt=28.0, market="futures", leverage=2.0, enable_cta_trend=True
        )
        fund_idx = pd.date_range("2026-09-01", periods=125, freq="8h", tz="UTC") + pd.Timedelta(milliseconds=2)
        fund_s = pd.Series(0.0001, index=fund_idx)
        m_bt = bt_fut.run("SOLUSDT", df_4h, interval="4h", btc_df=df_4h, funding_series=fund_s)
        self.assertGreaterEqual(m_bt.get("total_trades", 0), 1)
        self.assertAlmostEqual(bt_fut.capital, 60.0 + sum(t["pnl_usdt"] for t in bt_fut.trades), places=2)

    def test_futures_3x_sweetspot_bear_long_block_4h_btc_regime_and_cta_risk_sizing(self):
        from scanner import MarketScanner, ScanResult
        bot, fc, conn, rm, nt, eng, cfg = self._live_stack(
            TRADING_MARKET="futures",
            FUTURES_LEVERAGE=3,
            FUTURES_BLOCK_LONGS_IN_BEAR_BTC=True,
            USE_RISK_BASED_SIZING=True,
            MAX_RISK_PER_TRADE_PCT=3.0,
            CTA_RISK_PER_TRADE_PCT=3.5,
            MAX_TRADE_USDT=0.0,
            MAX_OPEN_TRADES=2,
        )

        # 1. Futures check_btc_regime queries 4h EMA180 macro thermometer (while Spot queries 1h EMA200)
        queried = []
        idx_4h = pd.date_range("2026-06-01", periods=250, freq="4h", tz="UTC")
        df_bear = pd.DataFrame({
            "open": np.linspace(100.0, 70.0, 250),
            "high": np.linspace(101.0, 71.0, 250),
            "low": np.linspace(99.0, 69.0, 250),
            "close": np.linspace(100.0, 70.0, 250),
            "volume": np.full(250, 100.0),
            "quote_vol": np.full(250, 10000.0),
        }, index=idx_4h)
        ex_reg = types.SimpleNamespace(get_candles=lambda sym, interval, limit=500: (queried.append((sym, interval)) or df_bear))
        sc_f = MarketScanner(ex_reg, cfg)
        self.assertEqual(sc_f.check_btc_regime(), "BEARISH")
        self.assertEqual(queried[-1], ("BTCUSDT", "4h"))

        # 2. In BEARISH BTC on Futures, counter-trend LONG knife-catch (even score=88 >= 85) is blocked, while SHORT executes!
        executed = []
        eng.scanner.check_btc_regime = lambda: "BEARISH"
        eng.scanner.scan_market = lambda active_symbols=None: [
            ScanResult(
                symbol="SUIUSDT", score=88.0, raw_score=88.0, pump_penalty=0.0, reason="Bear knife LONG",
                close_price=2.0, rsi=18.0, volume_ratio=2.5, pct_change_24h=-8.0, atr=0.05,
                breakout_atr_ratio=2.2, bid_ask_ratio=1.5, last_closed_time=int(time.time()) - 15, side="LONG",
            ),
            ScanResult(
                symbol="XRPUSDT", score=87.0, raw_score=87.0, pump_penalty=0.0, reason="CTA 4h Trend SHORT",
                close_price=1.0, rsi=32.0, volume_ratio=2.0, pct_change_24h=-6.0, atr=0.025,
                breakout_atr_ratio=1.8, bid_ask_ratio=0.8, last_closed_time=int(time.time()) - 15,
                side="SHORT", candidate_type="cta_trend", timeframe="4h",
            ),
        ]
        eng._execute_entry = lambda r: (executed.append((r.symbol, r.side)) or True)
        eng._scan_tick()
        self.assertEqual(executed, [("XRPUSDT", "SHORT")])

        # 3. 20-Hour Stagnation Cut closes dead CTA trades at -1.6% (when MFE < 1.8%), sparing genuine winners!
        from risk_manager import RiskManager
        rm_stag = RiskManager(make_cfg(
            POSITIONS_FILE=os.path.join(self.tmp, "p_stag.json"),
            TRADE_LOG_FILE=os.path.join(self.tmp, "t_stag.json"),
            LOSS_STATE_FILE=os.path.join(self.tmp, "l_stag.json"),
            CTA_STAGNATION_HOURS=20.0,
            CTA_STAGNATION_MAX_MFE_PCT=1.8,
            CTA_STAGNATION_LOSS_PCT=1.5,
        ))
        p_dud = rm_stag.open_position(
            "AVAXUSDT", 100.0, 1.0, kind="cta_trend", atr_value=2.5,
            open_time=time.time() - 21.0 * 3600.0, details={"atr": 2.5},
        )
        p_dud.highest_price = 100.8  # MFE +0.8% < 1.8%
        self.assertEqual(rm_stag.evaluate(p_dud, 98.3), "TREND_INVALIDATED")  # -1.7% <= -1.5% -> cut early!

        # 4. Dynamic A+ Conviction Boost switches Futures symbol from 3x -> 5x Isolated automatically
        import exchange as ex_mod
        fc.futures_time = lambda: {"serverTime": int(time.time() * 1000)}
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        lev_set = []
        fc.futures_change_margin_type = lambda symbol, marginType: {"code": 200}
        fc.futures_change_leverage = lambda symbol, leverage: lev_set.append((symbol, leverage)) or {"leverage": leverage}
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn_ap = ex_mod.create_connector(cfg)
        self.assertTrue(fconn_ap.ensure_symbol_setup("SOLUSDT", leverage=3))
        self.assertTrue(fconn_ap.ensure_symbol_setup("SOLUSDT", leverage=5))
        self.assertEqual(lev_set, [("SOLUSDT", 3), ("SOLUSDT", 5)])

    def test_review_hardening_oneway_failclosed_sl_preservation_risk_cap_mtm_and_liquidation(self):
        import exchange as ex_mod
        from binance.exceptions import BinanceAPIException
        from scanner import ScanResult
        from backtest import StrategyBacktester
        from validate import simulate_portfolio

        # 1A. Hedge Mode (`dualSidePosition=True`) MUST fail closed on startup!
        bot, fc, _, _, nt, _, cfg = self._live_stack(
            TRADING_MARKET="futures",
            FUTURES_LEVERAGE=3,
            MAX_OPEN_TRADES=2,
            MAX_TRADE_USDT=0.0,
            USE_RISK_BASED_SIZING=True,
            CTA_APLUS_RISK_PCT=4.8,
            MAX_TOTAL_OPEN_RISK_PCT=6.0,
        )
        fc.futures_time = lambda: {"serverTime": int(time.time() * 1000)}
        fc.futures_get_position_mode = lambda: {"dualSidePosition": True}
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            with self.assertRaises(RuntimeError):
                ex_mod.create_connector(cfg)

        # 1B. STOP_MARKET is preserved (`ALGO:sl:NONE`) when TAKE_PROFIT_MARKET is rejected!
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        algo_db = {"next": 700, "rows": {}, "cancels": 0}
        def _fapi_partial(method, path, signed=False, **kw):
            data = kw.get("data") or {}
            if method == "post" and path == "algoOrder":
                if data.get("type") == "TAKE_PROFIT_MARKET":
                    err = BinanceAPIException.__new__(BinanceAPIException)
                    err.code = -2021
                    err.status_code = 400
                    err.message = "Order would immediately trigger."
                    raise err
                algo_db["next"] += 1
                aid = algo_db["next"]
                rec = {"algoId": aid, "orderType": "STOP_MARKET", "algoStatus": "NEW", "triggerPrice": data.get("triggerPrice")}
                algo_db["rows"][aid] = rec
                return rec
            if method == "get" and path == "algoOrder":
                return algo_db["rows"].get(int(data["algoId"]))
            if method == "delete" and path == "algoOpenOrders":
                algo_db["cancels"] += 1
                return {"code": 200}
            raise RuntimeError(f"Unexpected {method} {path}")

        fc._request_futures_api = _fapi_partial
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn = ex_mod.create_connector(cfg)
        partial_br = fconn.create_oco_sell("SOLUSDT", 1.0, 105.0, 95.0, side="LONG")
        self.assertIsNotNone(partial_br)
        self.assertEqual(partial_br["orderListId"], "ALGO:701:NONE")
        self.assertTrue(partial_br.get("partial_protection"))
        self.assertEqual(algo_db["cancels"], 0)  # Working STOP_MARKET was NOT canceled!
        self.assertEqual(fconn.get_oco_fill("SOLUSDT", "ALGO:701:NONE")["status"], "OPEN")

        # 1C. `validate.simulate_portfolio` leveraged Mark-to-Market drawdown ($100 margin @ 3x, -5% bar_low = $85 -> 1.5% DD on $1000!)
        idx_m = pd.date_range("2026-11-01", periods=4, freq="1h", tz="UTC")
        df_m = pd.DataFrame({
            "open": [100.0, 100.0, 100.0, 102.0],
            "high": [101.0, 101.0, 103.0, 103.0],
            "low":  [100.0,  95.0, 100.0, 101.0],
            "close":[100.0,  98.0, 102.0, 102.0],
        }, index=idx_m)
        tr_m = [{
            "symbol": "SOLUSDT", "side": "LONG", "leverage": 3.0,
            "entry_time": idx_m[0], "exit_time": idx_m[2],
            "entry_price": 100.0, "exit_price": 102.0,
            "pnl_usdt": 6.0, "mae_pct": -5.0, "score": 88.0,
        }]
        port_3x = simulate_portfolio(tr_m, initial_capital=1000.0, trade_size_usdt=100.0, max_positions=2, symbol_dfs={"SOLUSDT": df_m}, leverage=3.0)
        self.assertAlmostEqual(port_3x["max_drawdown_pct"], 1.50, places=2)  # $15 unrealized loss on $1000 = 1.50% (NOT 0.50%!)

        # 2. `StrategyBacktester` Isolated Margin Liquidation + 1h/4h/8h dynamic funding schedules
        idx_lq = pd.date_range("2026-10-01", periods=120, freq="1h", tz="UTC")
        closes_lq = np.full(120, 100.0)
        vols_lq = np.full(120, 100.0)
        # Bar 80 closed: extreme capitulation dip to $92 -> enters LONG at bar 81 open ($92.0) at 10x leverage!
        closes_lq[80] = 92.0
        vols_lq[80] = 500.0
        lows_lq = closes_lq - 0.5
        # Bar 82 crashes -15% down to $75.0 -> breaches 10x Isolated liquidation (~$84.3) BEFORE wide SL if SL was wider, or test 1h funding!
        lows_lq[82] = 75.0
        df_lq = pd.DataFrame({
            "open": closes_lq, "high": closes_lq + 0.5, "low": lows_lq,
            "close": closes_lq, "volume": vols_lq,
        }, index=idx_lq)
        fund_1h = pd.Series(0.0002, index=pd.date_range("2026-10-01", periods=120, freq="1h", tz="UTC"))
        with unittest.mock.patch("backtest.compute_stops", return_value=(70.0, 120.0, False, 0.0)), \
             unittest.mock.patch.object(real_cfg, "FUTURES_ENABLE_CAPITULATION_LONG", True):
            bt_lq = StrategyBacktester(initial_capital=100.0, trade_size_usdt=50.0, market="futures", leverage=10.0, enable_cta_trend=False, use_risk_sizing=False)
            m_lq = bt_lq.run("SOLUSDT", df_lq, interval="1h", funding_series=fund_1h)
        self.assertGreaterEqual(m_lq.get("liquidations", 0), 1)
        self.assertIn("strategy_breakdown", m_lq)
        self.assertAlmostEqual(bt_lq.capital, 100.0 + sum(t["pnl_usdt"] for t in bt_lq.trades), places=2)

        # 3. `MAX_TOTAL_OPEN_RISK_PCT = 6.0%` caps Slot 2 risk when Slot 1 already holds 4.8% A+ open risk!
        from risk_manager import RiskManager
        rm_cap = RiskManager(cfg)
        fc.futures_account = lambda: {
            "canTrade": True, "totalWalletBalance": "60.0", "totalMarginBalance": "60.0", "availableBalance": "35.0",
            "assets": [{"asset": "USDT", "walletBalance": "60.0", "marginBalance": "60.0", "availableBalance": "35.0"}],
        }
        fc.futures_exchange_info = lambda: {
            "symbols": [{
                "symbol": "ADAUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "1", "stepSize": "1"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.0001"},
                    {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                ],
            }]
        }
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn_cap = ex_mod.create_connector(cfg)
        rm_cap.set_exchange(fconn_cap)
        eng_cap = bot.ScannerEngine(fconn_cap, rm_cap, nt)
        # Slot 1 open at $100 with SL=$91 (qty=0.32 -> $2.88 open risk = 4.8% of $60!)
        rm_cap.open_position("SOLUSDT", 100.0, 0.32, kind="cta_trend", atr_value=2.5, details={"atr": 2.5})
        rm_cap.get_position("SOLUSDT").stop_loss = 91.0
        sent_notional = []
        fconn_cap.open_futures_position = lambda sym, side="LONG", notional_usdt=0.0, **kw: (
            sent_notional.append(notional_usdt) or {
                "symbol": sym, "orderId": 99, "status": "FILLED", "executedQty": "20", "avgPrice": "1.0",
                "cumQuote": str(notional_usdt), "updateTime": int(time.time() * 1000),
            }
        )
        fconn_cap.create_oco_sell = lambda *a, **k: {"orderListId": "ALGO:1:2"}
        sig_ap2 = ScanResult(
            symbol="ADAUSDT", score=91.0, raw_score=91.0, pump_penalty=0.0, reason="CTA 4h [A+]",
            close_price=1.0, rsi=62.0, volume_ratio=2.0, pct_change_24h=4.0, atr=0.025,
            breakout_atr_ratio=2.0, bid_ask_ratio=1.2, last_closed_time=int(time.time()) - 10,
            candidate_type="cta_trend", timeframe="4h", side="LONG", is_aplus=True,
        )
        self.assertTrue(eng_cap._execute_entry(sig_ap2))
        # Remaining risk budget = $3.60 (6% of $60) - $2.88 = $0.72! With SL=0.9125 (8.75% stop), notional = $0.72 / 0.0875 = ~$8.23 (NOT uncapped $32.91!)
        self.assertLessEqual(sent_notional[-1], 9.0)

        # 4. Startup / Restart Telegram notification displays Market Mode, Equity, Free USDT, and Open Trades!
        from notifier import TelegramNotifier
        tn_start = TelegramNotifier(cfg)
        startup_cards = []
        tn_start.send = lambda msg, parse_mode=None: startup_cards.append(msg) or True
        eng_cap.notifier = tn_start
        eng_cap.send_startup_notification()
        self.assertEqual(len(startup_cards), 1)
        self.assertIn("RESTARTED & ONLINE", startup_cards[0])
        self.assertIn("USDⓈ-M Futures (3x/5x A+ ISOLATED | BOTH)", startup_cards[0])
        self.assertIn("Free: $35.00", startup_cards[0])
        self.assertIn("SOLUSDT LONG", startup_cards[0])
        self.assertIn("ADAUSDT LONG", startup_cards[0])

    def test_prelive_audit_fixes_volatility_adaptive_be_and_auditor(self):
        import unittest.mock
        import exchange as ex_mod
        import audit as audit_mod
        from risk_manager import RiskManager
        from scanner import MarketScanner, ScanResult
        from notifier import TelegramNotifier

        bot, fc, conn, _, _, _, cfg = self._live_stack(
            TRADING_MARKET="futures",
            FUTURES_LEVERAGE=3,
            MAX_OPEN_TRADES=2,
            MAX_DAILY_LOSS=6.0,
            MAX_TOTAL_DRAWDOWN_PCT=12.0,
            CTA_MIN_ATR_PCT=1.15,
            CTA_ADAPTIVE_BE_ATR_MULT=1.8,
            CTA_MIN_BREAK_EVEN_PCT=2.0,
            CTA_BREAK_EVEN_TRIGGER_PCT=3.2,
        )

        # 1. CRITICAL FIX: >25% winning day ($60 -> $76) must NEVER double-count _peak_balance and self-halt!
        rm_w = RiskManager(cfg)
        self.assertFalse(rm_w.check_circuit_breaker(60.0))
        rm_w.open_position("SOLUSDT", 100.0, 2.0, kind="cta_trend", atr_value=2.0, details={"atr": 2.0, "leverage": 3})
        self.assertFalse(rm_w.check_circuit_breaker(75.5))  # Open trade up +25.8%
        rm_w.close_position("SOLUSDT", 108.0, "OCO_TAKE_PROFIT", fill_id="WIN_BIG")
        self.assertFalse(rm_w.check_circuit_breaker(76.0))  # Flat after +26.7% win -> NO false halt!
        self.assertAlmostEqual(rm_w.peak_balance, 76.0, places=2)
        # Fast OCO fill clamped MFE > 0 even without prior evaluate() call!
        self.assertGreater(rm_w._trade_log[-1]["mfe_pct"], 7.5)
        self.assertEqual(rm_w._trade_log[-1]["leverage"], 3)
        # Genuine +$100 external deposit while flat ($76 -> $176) adapts baseline cleanly by +$100
        self.assertFalse(rm_w.check_circuit_breaker(176.0))
        self.assertAlmostEqual(rm_w.peak_balance, 176.0, places=2)

        # 2. CRITICAL FIX: _retry strips mutated 'signature'/'timestamp' from shared data={...} dict on retries
        seen_sigs = []
        calls = {"n": 0}
        def _mutating_endpoint(method, path, signed=False, **kw):
            d = kw.get("data")
            seen_sigs.append("signature" in d)
            d["signature"] = "stale_sig_attempt_1"
            d["timestamp"] = 123456
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("transient timeout")
            return {"ok": True}
        res_r = conn._retry(_mutating_endpoint, "post", "algoOrder", True, data={"symbol": "SOLUSDT", "type": "STOP_MARKET"})
        self.assertTrue(res_r["ok"])
        self.assertEqual(seen_sigs, [False, False])  # Attempt 2 received clean data dict without stale signature!

        # 3. HIGH FIX: Cancelled STOP_MARKET leg while TP stays NEW sets sl_missing=True -> triggers oco_needs_sync!
        fc.futures_time = lambda: {"serverTime": int(time.time() * 1000)}
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        fc._request_futures_api = lambda m, p, s=False, **kw: (
            {"algoId": 501, "orderType": "STOP_MARKET", "algoStatus": "CANCELED", "triggerPrice": "95.0"}
            if int((kw.get("data") or {}).get("algoId", 0)) == 501
            else {"algoId": 502, "orderType": "TAKE_PROFIT_MARKET", "algoStatus": "NEW", "triggerPrice": "110.0"}
        )
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn_sl = ex_mod.create_connector(cfg)
        oco_st = fconn_sl.get_oco_fill("SOLUSDT", "ALGO:501:502")
        self.assertEqual(oco_st["status"], "OPEN")
        self.assertTrue(oco_st.get("sl_missing"))
        p_sl = rm_w.open_position("AVAXUSDT", 100.0, 0.5, kind="cta_trend", atr_value=2.0, details={"oco_order_list_id": "ALGO:501:502", "oco_needs_sync": False})
        eng_sl = bot.ScannerEngine(fconn_sl, rm_w, TelegramNotifier(cfg))
        eng_sl._check_position_oco_status("AVAXUSDT", p_sl)
        self.assertTrue(p_sl.details.get("oco_needs_sync"))

        # 4. HIGH FIX: Pre-regime filtering prevents Bearish LONGs from starving valid SHORTs in SCANNER_TOP_N
        sc_reg = MarketScanner(fconn_sl, cfg)
        long_cand = ScanResult("SUIUSDT", 92.0, 92.0, 0.0, "Dip LONG", 2.0, 18.0, 2.5, -8.0, 0.05, 2.0, 1.2, int(time.time()), side="LONG")
        short_cand = ScanResult("XRPUSDT", 87.5, 87.5, 0.0, "CTA SHORT", 1.0, 32.0, 2.0, -6.0, 0.03, 1.8, 0.8, int(time.time()), side="SHORT", candidate_type="cta_trend", timeframe="4h")
        self.assertFalse(sc_reg._is_regime_allowed(long_cand, "BEARISH", is_futures=True))
        self.assertTrue(sc_reg._is_regime_allowed(short_cand, "BEARISH", is_futures=True))

        # 5. ATR-Adaptive CTA Break-Even (1.2% 4h ATR -> 1.8 * 1.2% = 2.16% trigger, locks at +2.25%!) + Sleepy 4h ATR (<1.15%) skip + SHORT Telegram signs + Auditor
        p_slow = rm_w.open_position("ETHUSDT", 100.0, 0.2, kind="cta_trend", atr_value=1.2, details={"atr": 1.2})
        self.assertEqual(rm_w.evaluate(p_slow, 102.25), "HOLD")
        self.assertGreater(p_slow.stop_loss, 100.20)  # Locked Break-Even at +2.25% instead of waiting for +3.2%!

        idx_sleepy = pd.date_range("2026-09-01", periods=250, freq="4h", tz="UTC")
        slp_c = np.concatenate([np.full(180, 100.0), np.linspace(100.1, 108.0, 68), [109.0, 109.1]])
        df_sleepy = pd.DataFrame({
            "open": slp_c - 0.1, "high": slp_c + 0.2, "low": slp_c - 0.2,
            "close": slp_c, "volume": np.full(250, 500.0), "quote_vol": slp_c * 500.0,
        }, index=idx_sleepy)
        sc_slp = MarketScanner(types.SimpleNamespace(get_candles=lambda *a, **k: df_sleepy, get_listing_age_days=lambda *a, **k: 200, get_spread_pct=lambda s: 0.02), cfg)
        self.assertIsNone(sc_slp._analyze_cta_trend_4h("BTCUSDT", is_futures=True, direction="both"))  # 4h ATR ~0.37% < 1.15% skipped!

        tn_sh = TelegramNotifier(make_cfg(ENABLE_TELEGRAM=True, TELEGRAM_TOKEN="T", TELEGRAM_CHAT_ID="C"))
        sh_msgs = []
        tn_sh.send = lambda m, parse_mode=None: sh_msgs.append(m) or True
        tn_sh.trade_opened("SOLUSDT", "SHORT 3x", 100.0, 0.5, 103.5, 97.6, timeframe="15m", max_hold_hours=0)
        self.assertIn("+2.40%", sh_msgs[0])   # SHORT TP at 97.6 shows +2.40% profit!
        self.assertIn("-3.50%", sh_msgs[0])   # SHORT SL at 103.5 shows -3.50% risk!
        self.assertIn("Chandelier Trail", sh_msgs[0])

        aud = audit_mod.run_audit(base_dir=self.tmp, check_live=False)
        self.assertIn("trade_stats", aud)
        fc.futures_account = lambda: {
            "canTrade": True, "totalWalletBalance": "66.17", "totalMarginBalance": "66.17", "availableBalance": "66.23",
            "assets": [{"asset": "USDT", "walletBalance": "66.17", "marginBalance": "66.17", "availableBalance": "66.23"}],
            "positions": [{"symbol": "SOLUSDT", "positionAmt": "0.0"}],
        }
        fc.futures_change_margin_type = lambda symbol, marginType: {"code": 200}
        fc.futures_change_leverage = lambda symbol, leverage: {"leverage": leverage}
        setup_calls = []
        orig_ensure = fconn_sl.ensure_symbol_setup
        fconn_sl.ensure_symbol_setup = lambda sym, leverage=None: (setup_calls.append((sym, leverage)) or orig_ensure(sym, leverage=leverage))
        with unittest.mock.patch.object(audit_mod, "cfg", cfg), \
             unittest.mock.patch("exchange.create_connector", return_value=fconn_sl):
            aud_ro = audit_mod.run_audit(base_dir=self.tmp, check_live=True)
            self.assertEqual(setup_calls, [])  # Strictly read-only by default!
            aud_live = audit_mod.run_audit(base_dir=self.tmp, check_live=True, test_write=True)
        self.assertEqual(aud_ro["live"]["equity_usdt"], 66.17)
        self.assertEqual(len(setup_calls), 1)
        self.assertEqual(aud_live["live"]["equity_usdt"], 66.17)
        self.assertTrue(any("Live write & margin setup verified" in p for p in aud_live["passes"]))

        # 6. Multi-Assets Mode (`multiAssetsMargin=True`) MUST fail closed when `FUTURES_MARGIN_TYPE=ISOLATED` (-4168 guard)
        fc.futures_get_multi_assets_mode = lambda: {"multiAssetsMargin": True}
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            with self.assertRaises(RuntimeError):
                ex_mod.create_connector(cfg)

        # 7. Live DOGEUSDT ALGO cancel: force_params=True + per-algoId DELETE algoOrder fallback when bulk algoOpenOrders lags!
        fc.futures_get_multi_assets_mode = lambda: {"multiAssetsMargin": False}
        doge_algos = {
            2000001817929769: {"algoId": 2000001817929769, "orderType": "STOP_MARKET", "algoStatus": "NEW", "triggerPrice": "0.05"},
            2000001817929800: {"algoId": 2000001817929800, "orderType": "TAKE_PROFIT_MARKET", "algoStatus": "NEW", "triggerPrice": "0.04"},
        }
        seen_force_params = []
        def _fapi_doge(method, path, signed=False, **kw):
            data = kw.get("data") or {}
            if method == "delete" and path == "algoOpenOrders":
                seen_force_params.append(bool(kw.get("force_params")))
                return {"code": 200}  # Simulate async bulk cancel lag where orders still read NEW right after!
            if method == "get" and path == "openAlgoOrders":
                return [v for v in doge_algos.values() if v["algoStatus"] == "NEW"]
            if method == "delete" and path == "algoOrder":
                seen_force_params.append(bool(kw.get("force_params")))
                aid = int(data["algoId"])
                if aid in doge_algos:
                    doge_algos[aid]["algoStatus"] = "CANCELED"
                return {"code": 200}
            if method == "get" and path == "algoOrder":
                return doge_algos.get(int(data["algoId"]))
            raise RuntimeError(f"Unexpected {method} {path}")
        fc._request_futures_api = _fapi_doge
        fc.futures_cancel_all_open_orders = lambda symbol: {"code": 200}
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn_dg = ex_mod.create_connector(cfg)
        self.assertTrue(fconn_dg.cancel_open_orders("DOGEUSDT"))
        self.assertTrue(all(seen_force_params))
        self.assertEqual(fconn_dg.get_oco_fill("DOGEUSDT", "ALGO:2000001817929769:2000001817929800")["status"], "CANCELED")

        # 8. CRITICAL FIX (-1117 Invalid side): _futures_market_entry and close_position_market MUST forward `side` ('BUY'/'SELL') to futures_create_order!
        sent_fut_orders = []
        def _strict_fut_create(**kw):
            if kw.get("side") not in ("BUY", "SELL"):
                raise RuntimeError(f"APIError(code=-1117): Invalid side ({kw})")
            sent_fut_orders.append(kw)
            return {"orderId": 777, "symbol": kw["symbol"], "status": "FILLED", "executedQty": kw["quantity"], "avgPrice": "10.0"}
        fc.futures_create_order = _strict_fut_create
        fc.futures_symbol_ticker = lambda symbol: {"price": "10.0"}
        fc.futures_exchange_info = lambda: {
            "symbols": [{
                "symbol": "RIVERUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "1", "stepSize": "1"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.001"},
                    {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                ],
            }]
        }
        cfg_mkt = make_cfg(TRADING_MARKET="futures", FUTURES_LEVERAGE=3, USE_LIMIT_MAKER_ENTRY=False)
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn_rv = ex_mod.create_connector(cfg_mkt)
        ord_sh = fconn_rv.open_futures_position("RIVERUSDT", side="SHORT", notional_usdt=20.0)
        self.assertIsNotNone(ord_sh)
        self.assertEqual(sent_fut_orders[-1]["side"], "SELL")
        ord_cl = fconn_rv.close_position_market("RIVERUSDT", quantity=2.0, side="SHORT")
        self.assertIsNotNone(ord_cl)
        self.assertEqual(sent_fut_orders[-1]["side"], "BUY")
        self.assertEqual(sent_fut_orders[-1]["reduceOnly"], "true")
        self.assertEqual(sent_fut_orders[-1].get("newOrderRespType"), "RESULT")

    def test_v5c_futures_execution_fixes_and_funding_squeeze_suite(self):
        """Regression suite for the 6 live Futures execution bug fixes, CTA major pinning, 4h funding normalization, and Hybrid v5C."""
        import unittest.mock
        import exchange as ex_mod
        import bot as bot_mod
        from binance.exceptions import BinanceAPIException
        from risk_manager import RiskManager
        from scanner import MarketScanner, ScanResult

        class _MockResp:
            def __init__(self, status_code, payload):
                self.status_code = status_code
                self._payload = payload
                self.text = json.dumps(payload)
            def json(self):
                return self._payload

        def _api_err(code, msg="err"):
            return BinanceAPIException(_MockResp(400, {"code": code, "msg": msg}), 400, json.dumps({"code": code, "msg": msg}))

        cfg = make_cfg(
            TRADING_MARKET="futures",
            FUTURES_LEVERAGE=3,
            FUTURES_APLUS_LEVERAGE=5,
            FUTURES_MARGIN_TYPE="ISOLATED",
            USE_LIMIT_MAKER_ENTRY=True,
            USE_RISK_BASED_SIZING=True,
            USE_EXCHANGE_OCO=True,
            MAX_OPEN_TRADES=2,
            MAX_TRADE_USDT=0.0,
            ENABLE_CTA_TREND_ENGINE=True,
            CTA_FUTURES_MAJORS_ONLY=True,
            CTA_FUTURES_MAJORS=["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT"],
            ENABLE_FUNDING_SQUEEZE_ENGINE=True,
            STRATEGY_MODE="capitulation",
        )

        # 1. Separate margin/leverage cache (3x -> 5x does NOT re-call marginType) + -4047 orphan order recovery
        margin_calls = []
        lev_calls = []
        cancel_calls = []
        fc = types.SimpleNamespace(
            session=types.SimpleNamespace(mount=lambda *a, **k: None),
            futures_time=lambda: {"serverTime": int(time.time() * 1000)},
            futures_get_position_mode=lambda: {"dualSidePosition": False},
            futures_get_multi_assets_mode=lambda: {"multiAssetsMargin": False},
            futures_position_information=lambda symbol: [{"symbol": symbol, "positionAmt": "0"}],
            futures_cancel_all_open_orders=lambda symbol: cancel_calls.append(symbol) or {"code": 200},
            futures_change_leverage=lambda symbol, leverage: lev_calls.append((symbol, leverage)) or {"leverage": leverage},
            futures_exchange_info=lambda: {
                "symbols": [{
                    "symbol": "ETHUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
                    "filters": [
                        {"filterType": "LOT_SIZE", "minQty": "0.001", "stepSize": "0.001"},
                        {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                        {"filterType": "MIN_NOTIONAL", "notional": "20.0"},
                    ],
                }]
            },
            futures_symbol_ticker=lambda symbol: {"price": "2000.0"},
            futures_order_book=lambda symbol, limit=5: {"bids": [["1999.5", "10"]], "asks": [["2000.5", "10"]]},
            futures_get_all_orders=lambda symbol, limit=20: [
                {"orderId": 101, "symbol": symbol, "side": "SELL", "status": "FILLED", "executedQty": "0.02", "avgPrice": "2050.0", "updateTime": 2_000_000_000_000, "type": "MARKET"},
                {"orderId": 102, "symbol": symbol, "side": "BUY", "status": "FILLED", "executedQty": "0.02", "avgPrice": "1950.0", "updateTime": 2_000_000_000_500, "type": "TAKE_PROFIT_MARKET"},
            ],
        )
        first_4047 = {"raised": False}
        def _chg_margin(symbol, marginType):
            margin_calls.append((symbol, marginType))
            if symbol == "ETHUSDT" and not first_4047["raised"]:
                first_4047["raised"] = True
                raise _api_err(-4047, "Margin type cannot be changed if there exists open orders.")
            return {"code": 200}
        fc.futures_change_margin_type = _chg_margin

        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn = ex_mod.create_connector(cfg)

        # -4047 with 0 position cancels orphan open orders and succeeds; subsequent 3x->5x skips marginType!
        self.assertTrue(fconn.ensure_symbol_setup("ETHUSDT", leverage=3))
        self.assertEqual(cancel_calls, ["ETHUSDT"])
        self.assertEqual(len(margin_calls), 2)
        self.assertTrue(fconn.ensure_symbol_setup("ETHUSDT", leverage=5))
        self.assertEqual(len(margin_calls), 2)  # NOT re-called on 3x->5x switch!
        self.assertEqual(lev_calls, [("ETHUSDT", 3), ("ETHUSDT", 5)])

        # 2. BinanceFuturesConnector.get_last_sell_fill uses futures_get_all_orders & BUY side for SHORTs
        sh_fill = fconn.get_last_sell_fill("ETHUSDT", since_ms=1_900_000_000_000, side="SHORT")
        self.assertIsNotNone(sh_fill)
        self.assertEqual(sh_fill["price"], 1950.0)
        self.assertEqual(sh_fill["order_id"], 102)
        lg_fill = fconn.get_last_sell_fill("ETHUSDT", since_ms=1_900_000_000_000, side="LONG")
        self.assertIsNotNone(lg_fill)
        self.assertEqual(lg_fill["price"], 2050.0)

        # 3. Non--5022 GTX rejection (e.g. -2019 insufficient margin) MUST NOT fire a second doomed Market order!
        gtx_calls = []
        def _gtx_2019(**kw):
            gtx_calls.append(kw.get("type"))
            raise _api_err(-2019, "Margin is insufficient.")
        fc.futures_create_order = _gtx_2019
        res_2019 = fconn.open_futures_position("ETHUSDT", side="LONG", notional_usdt=25.0, leverage=3)
        self.assertIsNone(res_2019)
        self.assertEqual(gtx_calls, ["LIMIT"])  # Aborted cleanly, zero redundant MARKET call!
        self.assertTrue(fconn.last_order_confirmed_unsent)

        # 4. Funding interval normalization: 4h FFUSDT -0.0229% -> -0.0458% 8h-equivalent!
        def _mock_fapi_get(url, params=None, timeout=3.0):
            if "fundingInfo" in url:
                return _MockResp(200, [{"symbol": "FFUSDT", "fundingIntervalHours": 4}])
            if "premiumIndex" in url:
                return _MockResp(200, [
                    {"symbol": "FFUSDT", "lastFundingRate": "-0.000229"},
                    {"symbol": "SOLUSDT", "lastFundingRate": "-0.000400"},
                ])
            return _MockResp(200, [])
        fconn._fapi_session.get = _mock_fapi_get
        ff_8h = fconn.get_funding_8h_equiv_cached("FFUSDT")
        sol_8h = fconn.get_funding_8h_equiv_cached("SOLUSDT")
        self.assertAlmostEqual(ff_8h, -0.0458, places=4)
        self.assertAlmostEqual(sol_8h, -0.0400, places=4)

        # 5. scan_market() pins CTA_FUTURES_MAJORS even when higher-volume meme coins fill MAX_SCAN_CANDIDATES!
        syms = [f"MEME{i:02d}USDT" for i in range(10)] + ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT"]
        ticks = {f"MEME{i:02d}USDT": {"quoteVolume": str(500_000_000 + i * 1_000_000)} for i in range(10)}
        for m_sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT"):
            ticks[m_sym] = {"quoteVolume": "25000000"}  # Lower than memes so top-5 would drop them without pinning!
        ex_pin = types.SimpleNamespace(get_all_usdt_symbols=lambda: syms, get_24h_tickers=lambda: ticks)
        cfg_pin = make_cfg(
            TRADING_MARKET="futures", MAX_SCAN_CANDIDATES=5, MIN_SCAN_VOLUME_USDT=20_000_000,
            ENABLE_CTA_TREND_ENGINE=True, CTA_FUTURES_MAJORS_ONLY=True,
            CTA_FUTURES_MAJORS=["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT"],
            SNIPE_BLACKLIST=[],
        )
        sc_pin = MarketScanner(ex_pin, cfg_pin)
        seen_pin = []
        sc_pin._analyze_symbol = lambda s, btc_regime=None: seen_pin.append(s) or None
        sc_pin.scan_market(btc_regime="BEARISH")
        for m_sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT"):
            self.assertIn(m_sym, seen_pin)

        # 6. Hybrid v5C Funding-Squeeze Contrarian: Short-Squeeze LONG allowed in Bear BTC, blocks -25% crash, SHORT Bear-gated
        idx_1h = pd.date_range("2026-12-01", periods=60, freq="1h", tz="UTC")
        base_px = np.linspace(100.0, 96.0, 60)
        df_sqz = pd.DataFrame({
            "open": base_px, "high": base_px + 0.8, "low": base_px - 0.8,
            "close": base_px, "volume": 1000.0, "quote_vol": 100000.0,
        }, index=idx_1h)
        # Drop closed bar iloc[-2] below Lower BB with RSI <= 32, within -22% crash guard (-12%)
        df_sqz.iloc[-2, df_sqz.columns.get_loc("close")] = 88.0
        df_sqz.iloc[-2, df_sqz.columns.get_loc("low")] = 87.5
        df_sqz.iloc[-1, df_sqz.columns.get_loc("close")] = 88.1
        df_sqz.iloc[-1, df_sqz.columns.get_loc("high")] = 88.2
        df_sqz.iloc[-1, df_sqz.columns.get_loc("low")] = 87.8

        ex_fs = types.SimpleNamespace(
            get_funding_8h_equiv_cached=lambda s: -0.045,
            get_candles=lambda s, interval="1h", limit=500: df_sqz,
            get_listing_age_days=lambda s, min_days=60: 200,
            get_spread_pct=lambda s: 0.05,
            get_orderbook_imbalance=lambda s, depth=10: 1.2,
        )
        sc_fs = MarketScanner(ex_fs, cfg)
        fs_long = sc_fs._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BEARISH")
        self.assertIsNotNone(fs_long)
        self.assertEqual(fs_long.side, "LONG")
        self.assertEqual(fs_long.candidate_type, "funding_squeeze")
        self.assertTrue(sc_fs._is_regime_allowed(fs_long, "BEARISH", is_futures=True))

        # Crash guard: -28% 24h dump MUST be hard-blocked!
        df_crash = df_sqz.copy()
        df_crash.iloc[-2, df_crash.columns.get_loc("close")] = 70.0
        df_crash.iloc[-2, df_crash.columns.get_loc("low")] = 69.5
        df_crash.iloc[-1, df_crash.columns.get_loc("close")] = 70.1
        ex_fs.get_candles = lambda s, interval="1h", limit=500: df_crash
        self.assertIsNone(sc_fs._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BEARISH"))

        # Long-Squeeze SHORT: safely disabled by default; when enabled, blocked in BULLISH BTC and allowed in BEARISH BTC!
        df_sh = df_sqz.copy()
        up_px = np.linspace(100.0, 105.0, 60)
        df_sh["open"] = up_px; df_sh["high"] = up_px + 0.8; df_sh["low"] = up_px - 0.8; df_sh["close"] = up_px
        df_sh.iloc[-2, df_sh.columns.get_loc("close")] = 114.0
        df_sh.iloc[-2, df_sh.columns.get_loc("high")] = 114.5
        df_sh.iloc[-1, df_sh.columns.get_loc("close")] = 113.9
        df_sh.iloc[-1, df_sh.columns.get_loc("low")] = 113.7
        df_sh.iloc[-1, df_sh.columns.get_loc("high")] = 114.1
        ex_fs.get_funding_8h_equiv_cached = lambda s: 0.045
        ex_fs.get_candles = lambda s, interval="1h", limit=500: df_sh
        self.assertIsNone(sc_fs._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BEARISH"))
        cfg.FUNDING_SQUEEZE_ENABLE_SHORT = True
        self.assertIsNone(sc_fs._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BULLISH"))
        fs_short = sc_fs._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BEARISH")
        self.assertIsNotNone(fs_short)
        self.assertEqual(fs_short.side, "SHORT")
        self.assertTrue(sc_fs._is_regime_allowed(fs_short, "BEARISH", is_futures=True))
        self.assertFalse(sc_fs._is_regime_allowed(fs_short, "BULLISH", is_futures=True))
        cfg.FUNDING_SQUEEZE_ENABLE_SHORT = False

        # 7. -2021 Immediate-Trigger during _sync_oco_stop closes immediately when mark already breached SL!
        rm = RiskManager(cfg)
        closed_calls = []
        ex_2021 = types.SimpleNamespace(
            is_futures=True,
            last_oco_immediate_trigger=True,
            last_oco_filter_rejected=False,
            cancel_open_orders=lambda s: True,
            get_open_orders_strict=lambda s: [],
            get_asset_balance_fresh=lambda s, side="LONG": 1.0,
            get_asset_total=lambda s, side="LONG": 1.0,
            create_oco_sell=lambda *a, **k: None,
            get_mark_price=lambda s: 94.0,  # Already below SL 95.0!
            get_price=lambda s: 94.0,
        )
        pos_2021 = rm.open_position("SOLUSDT", entry_price=100.0, quantity=1.0, kind="scanner", side="LONG")
        pos_2021.stop_loss = 95.0
        pos_2021.take_profit = 105.0
        pos_2021.details["oco_needs_sync"] = True
        with unittest.mock.patch.object(bot_mod, "cfg", cfg):
            eng = bot_mod.ScannerEngine(ex_2021, rm, FakeNotifier())
            eng._close_position = lambda sym, p, px, rsn: closed_calls.append((sym, px, rsn))
            eng._sync_oco_stop("SOLUSDT", pos_2021, curr_price=96.0)
        self.assertEqual(closed_calls, [("SOLUSDT", 94.0, "STOP_LOSS")])

        # 8. Dynamic _get_min_notional ($20 on ETHUSDT) is respected during Futures risk sizing!
        rm.close_position("SOLUSDT", exit_price=94.0, exit_reason="STOP_LOSS")
        opened_notionals = []
        ex_dyn = types.SimpleNamespace(
            is_futures=True,
            get_usdt_balance=lambda: 67.57,
            get_portfolio_value=lambda **k: 67.57,
            _get_min_notional=lambda s: 20.0 if s == "ETHUSDT" else 5.0,
            is_affordable_entry_notional=lambda s, n, ref_price=0.0: n >= (20.0 if s == "ETHUSDT" else 5.0),
            new_client_order_id=lambda s, side: "cb-test-eth",
            open_futures_position=lambda s, side="LONG", notional_usdt=0.0, **k: opened_notionals.append(notional_usdt) or {
                "orderId": 1, "status": "FILLED", "executedQty": str(round(notional_usdt / 2000.0, 4)), "avgPrice": "2000.0"
            },
            avg_fill_price=lambda o: 2000.0,
            net_executed_qty=lambda o, s: float(o["executedQty"]),
            is_order_terminal=lambda o: True,
            create_oco_sell=lambda *a, **k: {"orderListId": "ALGO:1:2"},
            get_candles=lambda *a, **k: None,
        )
        rm_dyn = RiskManager(cfg)
        cfg.CTA_RISK_PER_TRADE_PCT = 3.5
        with unittest.mock.patch.object(bot_mod, "cfg", cfg):
            eng_dyn = bot_mod.ScannerEngine(ex_dyn, rm_dyn, FakeNotifier())
            # Tight 12% CTA SL would size 3.5% risk -> $19.10 notional (< $20 ETH MIN_NOTIONAL); dynamic floor bumps to $21.00 within 1.25x risk tolerance!
            res_eth = ScanResult(
                symbol="ETHUSDT", score=90.0, raw_score=90.0, pump_penalty=0.0, reason="CTA test",
                close_price=2000.0, rsi=55.0, volume_ratio=1.8, pct_change_24h=3.0, atr=70.0,
                breakout_atr_ratio=1.2, bid_ask_ratio=1.1, last_closed_time=int(time.time()),
                candidate_type="cta_trend", timeframe="4h", side="LONG", is_aplus=False,
            )
            self.assertTrue(eng_dyn._execute_entry(res_eth))
        self.assertEqual(len(opened_notionals), 1)
        self.assertGreaterEqual(opened_notionals[0], 21.0)

    def test_dec17_forensic_audit_all_fixes(self):
        """End-to-end regression suite covering Priority 1, 2 & 3 forensic fixes (BUG-01..BUG-28)."""
        import unittest.mock
        import exchange as ex_mod
        import bot as bot_mod
        import audit as audit_mod
        import dashboard as dash_mod
        import experiment as exp_mod
        from scanner import MarketScanner, ScanResult
        from risk_manager import RiskManager
        import scan_logger as sl_mod
        from notifier import TelegramNotifier
        from binance.exceptions import BinanceAPIException

        class FakeResp:
            def __init__(self, code, msg="err"):
                self.status_code = 400
                self.text = json.dumps({"code": code, "msg": msg})

        cfg = make_cfg(
            TRADING_MARKET="futures",
            FUTURES_LEVERAGE=3,
            FUTURES_APLUS_LEVERAGE=5,
            FUTURES_DIRECTION="both",
            USE_RISK_BASED_SIZING=True,
            CTA_RISK_PER_TRADE_PCT=2.5,
            CTA_APLUS_RISK_PCT=3.5,
            MAX_RISK_PER_TRADE_PCT=2.0,
            MAX_TOTAL_OPEN_RISK_PCT=5.0,
            RISK_SIZING_COST_BUFFER_PCT=0.40,
            ENABLE_CTA_TREND_ENGINE=True,
            ENABLE_FUNDING_SQUEEZE_ENGINE=True,
            FUNDING_SQUEEZE_MAJORS_ONLY=True,
            FUNDING_SQUEEZE_ENABLE_SHORT=False,
            FUNDING_SQUEEZE_APLUS_ENABLED=False,
            FUNDING_SQUEEZE_MAX_ATR_PCT=2.5,
            MIN_SL_ATR_RATIO=1.8,
            FUTURES_ENABLE_CAPITULATION_LONG=False,
            FUTURES_ENABLE_CLIMAX_SHORT=False,
            MAX_TOTAL_DRAWDOWN_PCT=22.0,
            CONSECUTIVE_LOSS_LIMIT=2,
            CONSECUTIVE_LOSS_COOLDOWN_SEC=14400,
        )

        # BUG-01 & BUG-03: Non-major FIGHTUSDT & high-ATR (>2.5% / SL<1.8x ATR) blocked; 4h CTA outranks 1h FS; FS A+ disabled
        idx_1h = pd.date_range("2026-12-01", periods=60, freq="1h", tz="UTC")
        base_px = np.linspace(100.0, 96.0, 60)
        df_calm = pd.DataFrame({
            "open": base_px, "high": base_px + 0.8, "low": base_px - 0.8,
            "close": base_px, "volume": np.full(60, 500.0), "quote_vol": base_px * 500.0,
        }, index=idx_1h)
        df_calm.iloc[-2, df_calm.columns.get_loc("close")] = 89.0
        df_calm.iloc[-2, df_calm.columns.get_loc("low")] = 88.5
        df_calm.iloc[-1, df_calm.columns.get_loc("close")] = 89.1
        df_calm.iloc[-1, df_calm.columns.get_loc("high")] = 89.3
        df_calm.iloc[-1, df_calm.columns.get_loc("low")] = 88.9

        kline_calls = []
        ex_sc = types.SimpleNamespace(
            get_funding_8h_equiv_cached=lambda s: -0.070,
            get_candles=lambda s, interval="1h", limit=500: (kline_calls.append((s, interval, limit)) or df_calm),
            get_listing_age_days=lambda s, min_days=60: 200,
            get_spread_pct=lambda s: 0.04,
            get_orderbook_imbalance=lambda s, depth=10: 1.3,
        )
        sc = MarketScanner(ex_sc, cfg)
        # Non-major FIGHTUSDT blocked by FUNDING_SQUEEZE_MAJORS_ONLY
        self.assertIsNone(sc._analyze_funding_squeeze_1h("FIGHTUSDT", direction="both", btc_regime="BEARISH"))
        # Tier-1 major SOLUSDT passes with score 82..87 and is_aplus=False (even at -0.070% funding!)
        fs_sol = sc._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BEARISH")
        self.assertIsNotNone(fs_sol)
        self.assertEqual(fs_sol.side, "LONG")
        self.assertFalse(fs_sol.is_aplus)
        self.assertGreaterEqual(fs_sol.score, 82.0)
        self.assertLessEqual(fs_sol.score, 87.0)

        # High-ATR coin (4.9% 1h ATR like FIGHTUSDT) hard-blocked by max ATR / SL>=1.8x ATR guard!
        df_wild = df_calm.copy()
        df_wild["high"] = df_wild["close"] + 3.0
        df_wild["low"] = df_wild["close"] - 3.0
        ex_sc.get_candles = lambda s, interval="1h", limit=500: df_wild
        self.assertIsNone(sc._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BEARISH"))

        # BUG-19: Fail-closed listing age (age_days=None blocks entry!)
        ex_sc.get_candles = lambda s, interval="1h", limit=500: df_calm
        ex_sc.get_listing_age_days = lambda s, min_days=60: None
        self.assertIsNone(sc._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BEARISH"))

        # BUG-20: Per-symbol 1h kline cache deduplicates fetches within a single _analyze_symbol call
        kline_calls.clear()
        ex_sc.get_candles = lambda s, interval="1h", limit=500: (kline_calls.append((s, interval, limit)) or df_calm)
        ex_sc.get_listing_age_days = lambda s, min_days=60: 200
        cfg_dedup = make_cfg(**{**vars(cfg), "FUTURES_ENABLE_CAPITULATION_LONG": True, "SCANNER_INTERVAL": "1h"})
        sc_dd = MarketScanner(ex_sc, cfg_dedup)
        sc_dd._is_1h_window_fresh = lambda: True
        sc_dd._is_4h_window_fresh = lambda: False
        sc_dd._analyze_symbol("SOLUSDT", btc_regime="BEARISH")
        self.assertEqual(sum(1 for s, tf, _ in kline_calls if s == "SOLUSDT" and tf == "1h"), 1)

        # BUG-02 & BUG-08: Slot-1 min_margin risk-inflation guard rejects $100 BTCUSDT on $58.85 equity (~21% risk!)
        opened_btc = []
        ex_btc = types.SimpleNamespace(
            is_futures=True,
            get_usdt_balance=lambda: 58.85,
            get_portfolio_value=lambda **k: 58.85,
            _get_min_notional=lambda s: 100.0 if s == "BTCUSDT" else 5.0,
            is_affordable_entry_notional=lambda s, n, ref_price=0.0: n >= (100.0 if s == "BTCUSDT" else 5.0),
            new_client_order_id=lambda s, side: "cb-btc-block",
            open_futures_position=lambda s, **k: opened_btc.append((s, k)) or {"orderId": 1, "status": "FILLED"},
            get_candles=lambda *a, **k: None,
        )
        rm_btc = RiskManager(cfg)
        with unittest.mock.patch.object(bot_mod, "cfg", cfg):
            eng_btc = bot_mod.ScannerEngine(ex_btc, rm_btc, FakeNotifier())
            res_btc = ScanResult(
                symbol="BTCUSDT", score=92.0, raw_score=92.0, pump_penalty=0.0, reason="CTA 4h LONG",
                close_price=90000.0, rsi=60.0, volume_ratio=2.0, pct_change_24h=3.0, atr=2200.0,
                breakout_atr_ratio=1.5, bid_ask_ratio=1.2, last_closed_time=int(time.time()),
                candidate_type="cta_trend", timeframe="4h", side="LONG", is_aplus=False,
            )
            self.assertFalse(eng_btc._execute_entry(res_btc))
        self.assertEqual(opened_btc, [])

        # BUG-05: Realized-only _peak_balance does NOT ratchet on floating MTM spikes while a position is open
        rm_pk = RiskManager(cfg)
        rm_pk.check_circuit_breaker(66.24)
        self.assertAlmostEqual(rm_pk._peak_balance, 66.24, places=2)
        rm_pk.open_position("SOLUSDT", entry_price=100.0, quantity=0.5, kind="scanner", side="LONG")
        rm_pk.check_circuit_breaker(75.00)  # Unrealized MTM spike while open -> peak must stay 66.24!
        self.assertAlmostEqual(rm_pk._peak_balance, 66.24, places=2)
        rm_pk.close_position("SOLUSDT", exit_price=104.0, exit_reason="TAKE_PROFIT")
        rm_pk.check_circuit_breaker(68.20)  # Now flat -> peak updates to realized 68.20!
        self.assertAlmostEqual(rm_pk._peak_balance, 68.20, places=2)

        # BUG-21, BUG-22, BUG-23: Net partial PnL, MFE-based scanner BE, unified <=0 loss boundary & ATR-adaptive trail floor
        rm_ex = RiskManager(cfg)
        p_be = rm_ex.open_position("SOLUSDT", entry_price=100.0, quantity=1.0, kind="scanner", side="LONG", atr_value=2.0)
        p_be.stop_loss = 95.5
        p_be.take_profit = 108.0
        # Price spikes to 102.3 (+2.3% MFE >= 2.0% BE trigger), then pulls back to 101.6 before BE check
        p_be.highest_price = 102.3
        self.assertEqual(rm_ex.evaluate(p_be, 101.6), "HOLD")
        self.assertGreater(p_be.stop_loss, 100.0)  # BE armed from MFE even after pullback!
        # ATR-adaptive trail floor: 2.0% ATR -> max(1.0%, 0.75*2.0%=1.5%) = 1.5% trail so +1.2% pullback from 103.0 does NOT prematurely chop
        p_be.highest_price = 103.0
        self.assertEqual(rm_ex.evaluate(p_be, 101.8), "HOLD")
        # Net PnL <= 0 (exact $0.00 net after fees) counts as a LOSS consistently in RiskManager and TelegramNotifier
        self.assertTrue(rm_ex.close_position("SOLUSDT", exit_price=100.0, exit_reason="TRAILING_STOP"))
        rec_zero = rm_ex._trade_log[-1]
        self.assertLessEqual(rec_zero["net_pnl_usdt"], 0.0)
        self.assertEqual(rm_ex._consecutive_losses, 1)
        tn = TelegramNotifier(make_cfg(ENABLE_TELEGRAM=True, TELEGRAM_TOKEN="T", TELEGRAM_CHAT_ID="C"))
        closed_msgs = []
        tn.send = lambda m, parse_mode=None: closed_msgs.append(m) or True
        tn.trade_closed("SOLUSDT", "TRAILING_STOP", 100.0, 100.0, 0.0, pnl_usdt=0.0)
        self.assertIn("LOSS", closed_msgs[-1])
        tn.trade_opened("SOLUSDT", "LONG 3x", 100.0, 0.5, 95.5, 106.0, timeframe="4h", max_hold_hours=0, engine="4h CTA Trend", score=93.0, atr_pct=2.1)
        self.assertIn("4h CTA Trend", closed_msgs[-1])
        self.assertIn("ATR", closed_msgs[-1])

        # BUG-04, BUG-06, BUG-11, BUG-18, BUG-19(onboardDate): FuturesConnector hardening
        fc = FakeClient()
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        fc.futures_get_multi_assets_mode = lambda: {"multiAssetsMargin": False}
        fc.futures_exchange_info = lambda: {
            "symbols": [{
                "symbol": "SOLUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
                "onboardDate": int((time.time() - 365 * 86400) * 1000),
                "filters": [
                    {"filterType": "LOT_SIZE", "stepSize": "0.1", "minQty": "0.1"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                    {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                ],
            }]
        }
        fc.futures_change_margin_type = lambda **k: {"code": 200}
        fc.futures_change_leverage = lambda **k: {"leverage": k.get("leverage", 3)}
        fc.futures_order_book = lambda **k: {"bids": [["100.00", "10"]], "asks": [["100.02", "10"]]}
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn = ex_mod.create_connector(cfg)
        # Zero-HTTP onboardDate listing age
        self.assertGreaterEqual(fconn.get_listing_age_days("SOLUSDT"), 360)
        # BUG-04: GTX -1001 ambiguous error reconciles first (returns FOUND order without duplicate market, or keeps unsent=False on UNKNOWN!)
        cfg.USE_LIMIT_MAKER_ENTRY = True
        fc.futures_create_order = lambda **k: (_ for _ in ()).throw(BinanceAPIException(FakeResp(-1001, "Internal error"), 400, FakeResp(-1001).text))
        fc.futures_get_order = lambda **k: (_ for _ in ()).throw(ConnectionError("network timeout"))
        res_amb = fconn.open_futures_position("SOLUSDT", side="LONG", notional_usdt=20.0, client_oid="cb-amb-1")
        self.assertIsNone(res_amb)
        self.assertFalse(fconn.last_order_confirmed_unsent)
        fc.futures_get_order = lambda **k: {"orderId": 777, "status": "FILLED", "executedQty": "0.2", "avgPrice": "100.0"}
        res_rec = fconn.open_futures_position("SOLUSDT", side="LONG", notional_usdt=20.0, client_oid="cb-amb-2")
        self.assertIsNotNone(res_rec)
        self.assertEqual(res_rec["orderId"], 777)

        # BUG-06 & BUG-18: Algo idempotency (-4130 reuse) + actualOrderId="0" safety
        seen_client_algo_ids = []
        def _fapi_idem(method, path, signed=False, **kw):
            data = kw.get("data") or {}
            if method == "post" and path == "algoOrder":
                seen_client_algo_ids.append(data.get("clientAlgoId"))
                raise BinanceAPIException(FakeResp(-4130, "An open stop or take profit order with closePosition already exists"), 400, FakeResp(-4130).text)
            if method == "get" and path == "openAlgoOrders":
                return [{"algoId": 999111, "orderType": "STOP_MARKET", "algoStatus": "NEW", "triggerPrice": "95.0"}]
            if method == "get" and path == "algoOrder":
                return {"algoId": 999111, "algoStatus": "TRIGGERED", "actualOrderId": "0"}
            return {}
        fc._request_futures_api = _fapi_idem
        reused = fconn._create_algo_conditional("SOLUSDT", "SELL", "STOP_MARKET", "95.00")
        self.assertEqual(reused.get("algoId"), 999111)
        self.assertEqual(len(seen_client_algo_ids), 1)
        self.assertTrue(str(seen_client_algo_ids[0]).startswith("cb-"))
        # actualOrderId="0" must NEVER call futures_get_order(orderId=0) or trap in UNKNOWN -> returns CANCELED so monitor re-arms!
        bad_order_lookups = []
        fc.futures_get_order = lambda **k: bad_order_lookups.append(k) or {}
        st_zero = fconn.get_oco_fill("SOLUSDT", "ALGO:999111:NONE")
        self.assertEqual(bad_order_lookups, [])
        self.assertEqual(st_zero["status"], "CANCELED")

        # BUG-09 & BUG-10: _sync_oco_stop NEVER widens SL past protected BE on -2021, and sends critical alert if stop replacement fails
        nt_crit = FakeNotifier()
        nt_crit.alerts = []
        nt_crit.alert = lambda msg: nt_crit.alerts.append(msg)
        closed_nudge = []
        ex_sl_fail = types.SimpleNamespace(
            is_futures=True,
            last_oco_immediate_trigger=True,
            last_oco_filter_rejected=False,
            cancel_open_orders=lambda s: True,
            get_open_orders_strict=lambda s: [],
            get_asset_balance_fresh=lambda s, side="LONG": 1.0,
            get_asset_total=lambda s, side="LONG": 1.0,
            create_oco_sell=lambda *a, **k: None,
            get_mark_price=lambda s: 100.28,  # Just above BE SL 100.20; 0.25% nudge (100.03) would widen below 100.20!
            get_price=lambda s: 100.28,
        )
        rm_sl = RiskManager(cfg)
        p_sl = rm_sl.open_position("SOLUSDT", entry_price=100.0, quantity=1.0, kind="scanner", side="LONG")
        p_sl.stop_loss = 100.20  # Already Break-Even protected!
        p_sl.take_profit = 106.0
        p_sl.details["oco_needs_sync"] = True
        with unittest.mock.patch.object(bot_mod, "cfg", cfg):
            eng_sl = bot_mod.ScannerEngine(ex_sl_fail, rm_sl, nt_crit)
            eng_sl._close_position = lambda sym, p, px, rsn: closed_nudge.append((sym, px, rsn))
            eng_sl._sync_oco_stop("SOLUSDT", p_sl, curr_price=100.60)
        self.assertEqual(closed_nudge, [("SOLUSDT", 100.28, "STOP_LOSS")])
        # Non-2021 OCO failure -> critical Telegram alert sent!
        ex_sl_fail.last_oco_immediate_trigger = False
        ex_sl_fail.get_mark_price = lambda s: 102.0
        p_sl.details["oco_needs_sync"] = True
        with unittest.mock.patch.object(bot_mod, "cfg", cfg):
            eng_sl = bot_mod.ScannerEngine(ex_sl_fail, rm_sl, nt_crit)
            eng_sl._sync_oco_stop("SOLUSDT", p_sl, curr_price=102.0)
        self.assertTrue(any("replacement STOP_MARKET failed" in a for a in nt_crit.alerts))

        # BUG-15: scan_logger marks missed >5400s 1h bucket as 'EXPIRED' instead of contaminating forward returns
        from pathlib import Path
        sl_path = Path(self.tmp) / "scan_history.jsonl"
        old_ts = time.time() - 72 * 3600  # 72h old candidate -> 1h, 4h, 24h windows all expired!
        cand_old = ScanResult(
            symbol="SOLUSDT", score=88.0, raw_score=88.0, pump_penalty=0.0, reason="Test",
            close_price=100.0, rsi=25.0, volume_ratio=2.0, pct_change_24h=-5.0, atr=1.5,
            breakout_atr_ratio=1.0, bid_ask_ratio=1.2, last_closed_time=int(old_ts),
        )
        with unittest.mock.patch.object(sl_mod, "SCAN_LOG_FILE", sl_path):
            sl_mod.log_scan_candidates([cand_old])
            rec = json.loads(sl_path.read_text(encoding="utf-8").strip())
            rec["ts"] = old_ts
            sl_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            sl_mod.update_forward_returns(types.SimpleNamespace(get_price=lambda s: 125.0), price_map={"SOLUSDT": 125.0})
            rec_after = json.loads(sl_path.read_text(encoding="utf-8").strip())
        self.assertEqual(rec_after["price_1h"], "EXPIRED")
        self.assertEqual(rec_after["price_4h"], "EXPIRED")
        self.assertEqual(rec_after["price_24h"], "EXPIRED")
        self.assertIsNone(rec_after["pnl_1h_pct"])
        self.assertIsNone(rec_after["pnl_4h_pct"])
        self.assertIsNone(rec_after["pnl_24h_pct"])

        # BUG-24 & BUG-25: Heartbeat runs during consecutive-loss halt; _pending_buys passed to active_symbols
        rm_h = RiskManager(cfg)
        rm_h._consecutive_losses = 2
        rm_h._loss_halt_until = time.time() + 3600
        hb_called = []
        ex_h = types.SimpleNamespace(
            is_futures=True,
            get_usdt_balance=lambda: 58.85,
            get_portfolio_value=lambda **k: 58.85,
        )
        with unittest.mock.patch.object(bot_mod, "cfg", cfg):
            eng_h = bot_mod.ScannerEngine(ex_h, rm_h, FakeNotifier())
            eng_h._maybe_send_daily_heartbeat = lambda pv: hb_called.append(pv)
            eng_h._scan_tick()
        self.assertEqual(len(hb_called), 1)
        self.assertAlmostEqual(hb_called[0], 58.85, places=2)

        # BUG-28: Dashboard preserves Peak DD halt across UTC midnight + audit trade_id grouping + Gate 0 verified
        loss_fn = getattr(cfg, "LOSS_STATE_FILE", "loss_state.json")
        trade_fn = getattr(cfg, "TRADE_LOG_FILE", "trade_log.json")
        with open(os.path.join(self.tmp, loss_fn), "w") as f:
            json.dump({"today": "2020-01-01", "halted": True, "halt_reason": "Peak equity drawdown 23.0% >= 22.0%", "peak_bal": 100.0, "daily_start_bal": 80.0}, f)
        with unittest.mock.patch.object(dash_mod, "cfg", cfg):
            st_dash = dash_mod.collect_dashboard_state(self.tmp)
        self.assertTrue(st_dash["account"]["halted"])
        # BUG-23: audit.py groups partial fills by trade_id (1 trade with +$0.80 partial + -$0.20 runner = 1 WIN of +$0.60, not 1W-1L!)
        with open(os.path.join(self.tmp, trade_fn), "w") as f:
            json.dump([
                {"trade_id": "t-1", "symbol": "SOLUSDT", "net_pnl_usdt": 0.80, "est_fees_usdt": 0.02},
                {"trade_id": "t-1", "symbol": "SOLUSDT", "net_pnl_usdt": -0.20, "est_fees_usdt": 0.02},
            ], f)
        with unittest.mock.patch.object(audit_mod, "cfg", cfg):
            aud_grp = audit_mod.run_audit(base_dir=self.tmp, check_live=False)
        self.assertEqual(aud_grp["trade_stats"]["total"], 1)
        self.assertEqual(aud_grp["trade_stats"]["wins"], 1)
        self.assertEqual(aud_grp["trade_stats"]["losses"], 0)
        self.assertAlmostEqual(aud_grp["trade_stats"]["net_pnl_usdt"], 0.60, places=2)
        self.assertTrue(exp_mod.run_gate_0())

    def test_dec22_settled_funding_parity_and_halt_alert_fixes(self):
        """Regression tests for ATOMUSDT Dec 21 findings: settled fundingRate parity, once-per-halt alert, and reset clearing."""
        import unittest.mock
        import exchange as ex_mod
        import bot as bot_mod
        from scanner import MarketScanner
        from risk_manager import RiskManager

        cfg = make_cfg(
            TRADING_MARKET="futures",
            FUTURES_LEVERAGE=3,
            ENABLE_FUNDING_SQUEEZE_ENGINE=True,
            FUNDING_SQUEEZE_MAJORS_ONLY=True,
            FUNDING_SQUEEZE_ENABLE_SHORT=False,
            FUNDING_SQUEEZE_LONG_MAX_PCT=-0.030,
            FUNDING_SQUEEZE_LONG_MAX_RSI=32.0,
            FUNDING_SQUEEZE_MAX_ATR_PCT=2.5,
            MIN_SL_ATR_RATIO=1.8,
            MAX_TOTAL_DRAWDOWN_PCT=22.0,
            MAX_CONSECUTIVE_LOSSES=2,
            CONSECUTIVE_LOSS_COOLDOWN_SEC=14400,
        )

        # 1. exchange.get_settled_funding_8h_equiv_cached uses /fapi/v1/fundingRate, normalizes 4h vs 8h, caches, and fails closed
        fc = FakeClient()
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        fc.futures_get_multi_assets_mode = lambda: {"multiAssetsMargin": False}
        fc.futures_exchange_info = lambda: {"symbols": []}
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn = ex_mod.create_connector(cfg)

        calls = []
        fail_mode = {"on": False}
        now_ms = int(time.time() * 1000)

        def _fake_get(url, params=None, timeout=4.0):
            calls.append((url, params))
            if fail_mode["on"]:
                return types.SimpleNamespace(status_code=500, json=lambda: {})
            if url.endswith("/fundingInfo"):
                return types.SimpleNamespace(status_code=200, json=lambda: [
                    {"symbol": "ATOMUSDT", "fundingIntervalHours": 8},
                    {"symbol": "FFUSDT", "fundingIntervalHours": 4},
                ])
            if url.endswith("/fundingRate"):
                sym = (params or {}).get("symbol")
                if sym == "ATOMUSDT":
                    return types.SimpleNamespace(status_code=200, json=lambda: [
                        {"symbol": "ATOMUSDT", "fundingTime": now_ms - 3600_000, "fundingRate": "-0.00018400"}
                    ])
                if sym == "FFUSDT":
                    return types.SimpleNamespace(status_code=200, json=lambda: [
                        {"symbol": "FFUSDT", "fundingTime": now_ms - 1800_000, "fundingRate": "-0.00020000"}
                    ])
            raise AssertionError(f"Unexpected endpoint called (must NOT fall back to premiumIndex): {url}")

        fconn._fapi_session.get = _fake_get
        self.assertAlmostEqual(fconn.get_settled_funding_8h_equiv_cached("ATOMUSDT"), -0.0184, places=4)
        self.assertAlmostEqual(fconn.get_settled_funding_8h_equiv_cached("FFUSDT"), -0.0400, places=4)  # 4h -> 8h equiv (2x)
        # Cached hit does not trigger extra HTTP calls within the settlement window
        n_before = len(calls)
        self.assertAlmostEqual(fconn.get_settled_funding_8h_equiv_cached("ATOMUSDT"), -0.0184, places=4)
        self.assertEqual(len(calls), n_before)
        # Fail-closed on API failure (returns None, never falls back to premiumIndex)
        fail_mode["on"] = True
        self.assertIsNone(fconn.get_settled_funding_8h_equiv_cached("SOLUSDT"))

        # 2. Scanner prefers settled funding (-0.0184%) over noisy predicted funding (-0.033%) -> blocks false ATOMUSDT entry
        idx_1h = pd.date_range("2026-12-19", periods=60, freq="1h", tz="UTC")
        base_px = np.linspace(100.0, 96.0, 60)
        df_dip = pd.DataFrame({
            "open": base_px, "high": base_px + 0.8, "low": base_px - 0.8,
            "close": base_px, "volume": np.full(60, 500.0), "quote_vol": base_px * 500.0,
        }, index=idx_1h)
        df_dip.iloc[-2, df_dip.columns.get_loc("close")] = 89.0
        df_dip.iloc[-2, df_dip.columns.get_loc("low")] = 88.5
        df_dip.iloc[-1, df_dip.columns.get_loc("close")] = 89.1
        df_dip.iloc[-1, df_dip.columns.get_loc("high")] = 89.3
        df_dip.iloc[-1, df_dip.columns.get_loc("low")] = 88.9
        ex_parity = types.SimpleNamespace(
            get_settled_funding_8h_equiv_cached=lambda s: -0.0184,   # finalized settled (NOT crowded)
            get_funding_8h_equiv_cached=lambda s: -0.0330,           # noisy live predicted spike!
            get_candles=lambda *a, **k: df_dip,
            get_listing_age_days=lambda s, min_days=60: 200,
            get_spread_pct=lambda s: 0.04,
            get_orderbook_imbalance=lambda s, depth=10: 1.3,
        )
        sc_p = MarketScanner(ex_parity, cfg)
        self.assertIsNone(sc_p._analyze_funding_squeeze_1h("ATOMUSDT", direction="both", btc_regime="BEARISH"))
        # Genuine settled extreme (-0.036%) STILL fires
        ex_parity.get_settled_funding_8h_equiv_cached = lambda s: -0.0360
        fs_ok = sc_p._analyze_funding_squeeze_1h("ATOMUSDT", direction="both", btc_regime="BEARISH")
        self.assertIsNotNone(fs_ok)
        self.assertEqual(fs_ok.side, "LONG")

        # 3. Once-per-halt Telegram alert with resume timestamp (no hourly spam across a 4h cooldown)
        rm_h = RiskManager(cfg)
        rm_h._consecutive_losses = 4
        rm_h._loss_halt_until = time.time() + 14400
        nt_h = FakeNotifier()
        nt_h.alerts = []
        nt_h.alert = lambda msg: nt_h.alerts.append(msg)
        nt_h._format_ts = lambda ts: "2026-12-21 18:01:36 (UTC+1)"
        ex_h = types.SimpleNamespace(is_futures=True, get_usdt_balance=lambda: 58.5, get_portfolio_value=lambda **k: 58.5)
        with unittest.mock.patch.object(bot_mod, "cfg", cfg):
            eng_h = bot_mod.ScannerEngine(ex_h, rm_h, nt_h)
            eng_h._scan_tick()
            # Simulate 65m later inside the exact same halt window
            eng_h._last_alerts[f"loss_halt:{int(rm_h._loss_halt_until)}"] -= 3900.0
            eng_h._scan_tick()
        self.assertEqual(len(nt_h.alerts), 1)
        self.assertIn("Resumes at 2026-12-21 18:01:36 (UTC+1)", nt_h.alerts[0])

        # 4. Manual reset_circuit_breaker clears consecutive_losses & loss_halt_until while preserving fill dedup IDs
        rm_h._applied_loss_fill_ids = ["OCO:1:2"]
        rm_h.reset_circuit_breaker(58.5)
        self.assertEqual(rm_h.consecutive_losses, 0)
        self.assertFalse(rm_h.is_loss_halted())
        self.assertEqual(rm_h._applied_loss_fill_ids, ["OCO:1:2"])

    def test_dec22_upgrade_c_full_suite(self):
        """End-to-end regression suite for Upgrade C (26 majors, RS30 ranking, 4h TBR flow, 24h OI guard, GTX maker exits)."""
        import unittest.mock
        import exchange as ex_mod
        import bot as bot_mod
        from scanner import MarketScanner, ScanResult
        from risk_manager import RiskManager
        from binance.exceptions import BinanceAPIException

        class FakeResp:
            def __init__(self, code, msg="err"):
                self.status_code = 400
                self.text = json.dumps({"code": code, "msg": msg})

        # 1. Verify 26 liquid majors in config
        self.assertEqual(len(real_cfg.CTA_FUTURES_MAJORS), 26)
        for added in ("BCHUSDT", "UNIUSDT", "TRXUSDT", "ETCUSDT", "FILUSDT", "OPUSDT", "INJUSDT", "FETUSDT", "HBARUSDT"):
            self.assertIn(added, real_cfg.CTA_FUTURES_MAJORS)

        cfg = make_cfg(
            TRADING_MARKET="futures",
            FUTURES_LEVERAGE=3,
            FUTURES_DIRECTION="both",
            ENABLE_CTA_TREND_ENGINE=True,
            CTA_FUTURES_MAJORS_ONLY=True,
            CTA_REQUIRE_TAKER_BUY_CONFIRM=True,
            ENABLE_RS30_RANKING=True,
            ENABLE_FUNDING_SQUEEZE_ENGINE=True,
            FUNDING_SQUEEZE_MAJORS_ONLY=True,
            FUNDING_SQUEEZE_MAX_OI_24H_PCT=5.0,
            FUNDING_SQUEEZE_MAX_ATR_PCT=2.5,
            MIN_SL_ATR_RATIO=1.8,
            USE_MAKER_NONURGENT_EXITS=True,
            MAKER_EXIT_WAIT_SEC=1.0,
        )

        # 2. 4h CTA taker-buy ratio confirmation (tb_base / volume >= 0.50 LONG) + RS30 calculation
        n = 260
        idx_4h = pd.date_range("2026-09-01", periods=n, freq="4h", tz="UTC")
        closes_4h = np.concatenate([np.full(180, 100.0), np.linspace(100.5, 130.0, 78), [138.0, 138.5]])
        vols_4h = np.full(n, 1000.0)
        tb_weak = np.full(n, 420.0)    # 0.42 < 0.50 -> weak buying on breakout!
        tb_strong = np.full(n, 620.0)  # 0.62 >= 0.50 -> real buyer aggression!
        df_weak = pd.DataFrame({
            "open": closes_4h - 1.0, "high": closes_4h + 2.0, "low": closes_4h - 2.0,
            "close": closes_4h, "volume": vols_4h, "quote_vol": closes_4h * vols_4h, "tb_base": tb_weak,
        }, index=idx_4h)
        df_strong = df_weak.copy()
        df_strong["tb_base"] = tb_strong
        idx_1d = pd.date_range("2026-10-01", periods=40, freq="1D", tz="UTC")
        df_btc_1d = pd.DataFrame({
            "open": np.linspace(100.0, 110.0, 40), "high": np.linspace(101.0, 111.0, 40),
            "low": np.linspace(99.0, 109.0, 40), "close": np.linspace(100.0, 110.0, 40),
            "volume": np.full(40, 1000.0),
        }, index=idx_1d)
        ex_cta = types.SimpleNamespace(
            get_candles=lambda sym, interval="4h", limit=500: (df_btc_1d if interval == "1d" else (df_weak if sym == "FILUSDT" else df_strong)),
            get_listing_age_days=lambda *a, **k: 200,
            get_spread_pct=lambda s: 0.03,
        )
        sc_cta = MarketScanner(ex_cta, cfg)
        self.assertIsNone(sc_cta._analyze_cta_trend_4h("FILUSDT", is_futures=True, direction="both"))
        res_sol = sc_cta._analyze_cta_trend_4h("SOLUSDT", is_futures=True, direction="both")
        self.assertIsNotNone(res_sol)
        self.assertGreater(res_sol.rs_30d, 0.20)  # +38% coin vs ~+8% BTC -> strong positive RS30!
        self.assertIn("RS30=", res_sol.reason)
        self.assertIn("TBR=0.62", res_sol.reason)

        # 3. scan_market RS30 ranking puts stronger RS30 CTA ahead of higher raw-score CTA & always ahead of FS
        sc_rk = MarketScanner(types.SimpleNamespace(
            get_all_usdt_symbols=lambda: ["SOLUSDT", "DOTUSDT", "ATOMUSDT"],
            get_24h_tickers=lambda: {
                "SOLUSDT": {"quoteVolume": "100000000"},
                "DOTUSDT": {"quoteVolume": "100000000"},
                "ATOMUSDT": {"quoteVolume": "100000000"},
            },
        ), cfg)
        def _fake_analyze(sym, btc_regime=None):
            if sym == "DOTUSDT":
                return ScanResult(symbol="DOTUSDT", score=95.0, raw_score=95.0, pump_penalty=0.0, reason="CTA", close_price=5.0, rsi=60.0, volume_ratio=2.0, pct_change_24h=3.0, atr=0.1, breakout_atr_ratio=3.0, bid_ask_ratio=1.0, last_closed_time=int(time.time()), candidate_type="cta_trend", timeframe="4h", side="LONG", rs_30d=0.05)
            if sym == "SOLUSDT":
                return ScanResult(symbol="SOLUSDT", score=91.0, raw_score=91.0, pump_penalty=0.0, reason="CTA", close_price=150.0, rsi=60.0, volume_ratio=2.0, pct_change_24h=5.0, atr=3.0, breakout_atr_ratio=1.5, bid_ask_ratio=1.0, last_closed_time=int(time.time()), candidate_type="cta_trend", timeframe="4h", side="LONG", rs_30d=0.28)
            return ScanResult(symbol="ATOMUSDT", score=86.0, raw_score=86.0, pump_penalty=0.0, reason="FS", close_price=2.0, rsi=25.0, volume_ratio=2.0, pct_change_24h=-5.0, atr=0.03, breakout_atr_ratio=2.0, bid_ask_ratio=1.2, last_closed_time=int(time.time()), candidate_type="funding_squeeze", timeframe="1h", side="LONG", rs_30d=0.90)
        sc_rk._analyze_symbol = _fake_analyze
        ranked = sc_rk.scan_market(btc_regime="BULLISH")
        self.assertEqual([r.symbol for r in ranked], ["SOLUSDT", "DOTUSDT", "ATOMUSDT"])

        # 4. 24h OI guard: get_oi_change_24h_pct caches + blocks > +5% buildup on 1h FS LONG
        fc = FakeClient()
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        fc.futures_get_multi_assets_mode = lambda: {"multiAssetsMargin": False}
        fc.futures_exchange_info = lambda: {"symbols": [{
            "symbol": "SOLUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.1", "minQty": "0.1"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
            ],
        }]}
        with unittest.mock.patch.object(ex_mod, "Client", return_value=fc):
            fconn = ex_mod.create_connector(cfg)
        oi_rows = [{"sumOpenInterest": "100.0"} for _ in range(25)] + [{"sumOpenInterest": "108.5"}]
        fconn._fapi_session.get = lambda url, params=None, timeout=4.0: types.SimpleNamespace(status_code=200, json=lambda: oi_rows)
        self.assertAlmostEqual(fconn.get_oi_change_24h_pct("SOLUSDT"), 8.5, places=2)

        idx_1h = pd.date_range("2026-12-01", periods=60, freq="1h", tz="UTC")
        base_px = np.linspace(100.0, 96.0, 60)
        df_fs = pd.DataFrame({
            "open": base_px, "high": base_px + 0.8, "low": base_px - 0.8,
            "close": base_px, "volume": np.full(60, 500.0), "quote_vol": base_px * 500.0,
        }, index=idx_1h)
        df_fs.iloc[-2, df_fs.columns.get_loc("close")] = 89.0
        df_fs.iloc[-2, df_fs.columns.get_loc("low")] = 88.5
        df_fs.iloc[-1, df_fs.columns.get_loc("close")] = 89.1
        df_fs.iloc[-1, df_fs.columns.get_loc("high")] = 89.3
        df_fs.iloc[-1, df_fs.columns.get_loc("low")] = 88.9
        oi_val = {"v": 8.5}
        sc_fs = MarketScanner(types.SimpleNamespace(
            get_settled_funding_8h_equiv_cached=lambda s: -0.045,
            get_oi_change_24h_pct=lambda s: oi_val["v"],
            get_candles=lambda *a, **k: df_fs,
            get_listing_age_days=lambda s, min_days=60: 200,
            get_spread_pct=lambda s: 0.04,
            get_orderbook_imbalance=lambda s, depth=10: 1.3,
        ), cfg)
        self.assertIsNone(sc_fs._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BEARISH"))
        oi_val["v"] = 2.1
        self.assertIsNotNone(sc_fs._analyze_funding_squeeze_1h("SOLUSDT", direction="both", btc_regime="BEARISH"))

        # 5. Maker GTX non-urgent exit chase: fills at best_ask, falls back to MARKET on -5022, merges partial fill; STOP_LOSS stays instant MARKET
        fc.futures_order_book = lambda **k: {"bids": [["99.90", "10"]], "asks": [["100.10", "10"]]}
        sent_orders = []
        mode = {"m": "maker_fill"}
        def _fake_create(**kw):
            sent_orders.append(kw)
            if kw.get("timeInForce") == "GTX":
                if mode["m"] == "maker_fill":
                    return {"orderId": 10, "status": "FILLED", "executedQty": kw["quantity"], "avgPrice": kw["price"]}
                if mode["m"] == "reject_5022":
                    raise BinanceAPIException(FakeResp(-5022, "Post only rejected"), 400, FakeResp(-5022).text)
                return {"orderId": 11, "status": "NEW", "executedQty": "0.0"}
            return {"orderId": 12, "status": "FILLED", "executedQty": kw["quantity"], "avgPrice": "99.95"}
        fc.futures_create_order = _fake_create
        rotated = []
        r1 = fconn.close_position_maker_with_fallback("SOLUSDT", 1.0, side="LONG", client_oid="cb-ex-1", on_oid_update=lambda o: rotated.append(o) or True)
        self.assertAlmostEqual(float(r1["avgPrice"]), 100.10, places=4)
        self.assertEqual(sent_orders[-1]["reduceOnly"], "true")

        mode["m"] = "reject_5022"
        r2 = fconn.close_position_maker_with_fallback("SOLUSDT", 1.0, side="LONG", client_oid="cb-ex-2", on_oid_update=lambda o: rotated.append(o) or True)
        self.assertEqual(r2["orderId"], 12)
        self.assertEqual(len(rotated), 1)

        # Partial GTX fill (0.4 of 1.0) closes only remaining 0.6 at market and merges weighted avg price!
        mode["m"] = "partial"
        fc.futures_get_order = lambda **k: {"orderId": 11, "status": "CANCELED", "executedQty": "0.4", "avgPrice": "100.10"}
        fc.futures_cancel_order = lambda **k: {"orderId": 11, "status": "CANCELED"}
        r3 = fconn.close_position_maker_with_fallback("SOLUSDT", 1.0, side="LONG", client_oid="cb-ex-3", on_oid_update=lambda o: rotated.append(o) or True)
        self.assertAlmostEqual(float(r3["executedQty"]), 1.0, places=4)
        self.assertAlmostEqual(float(r3["avgPrice"]), 0.4 * 100.10 + 0.6 * 99.95, places=3)

        # Bot routing: STOP_LOSS -> instant market; TREND_INVALIDATED -> maker GTX chase
        exit_calls = []
        ex_rt = types.SimpleNamespace(
            is_futures=True,
            close_position_market=lambda s, q, side="LONG", client_oid=None: exit_calls.append("MARKET") or {"status": "FILLED", "executedQty": str(q), "avgPrice": "100.0"},
            close_position_maker_with_fallback=lambda s, q, side="LONG", client_oid=None, on_oid_update=None: exit_calls.append("MAKER") or {"status": "FILLED", "executedQty": str(q), "avgPrice": "100.1"},
        )
        with unittest.mock.patch.object(bot_mod, "cfg", cfg):
            eng_rt = bot_mod.ScannerEngine(ex_rt, RiskManager(cfg), FakeNotifier())
            eng_rt._call_exit_order("SOLUSDT", 1.0, side="LONG", urgent=True)
            eng_rt._call_exit_order("SOLUSDT", 1.0, side="LONG", urgent=False)
        self.assertEqual(exit_calls, ["MARKET", "MAKER"])

    def test_option_a_cta_plus_parity_and_spot_isolation(self):
        """Verify Option A (F1_CTA+_T2.8_TP60_fc8) Futures defaults, Spot isolation, fc8 math, and init-SL vs trail parity."""
        import runpy
        import unittest.mock
        from risk_manager import RiskManager, compute_stops, cta_ewma_speeds
        from scanner import MarketScanner
        import backtest as bt_mod

        cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
        cleared_keys = (
            "CTA_INITIAL_SL_ATR_MULT",
            "CTA_CHANDELIER_ATR_MULT",
            "CTA_MAX_TP_PCT",
            "CTA_EWMA_FAST_SPAN",
        )

        def _load_cfg_mode(mode: str):
            env_patch = {"TRADING_MARKET": mode}
            with unittest.mock.patch.dict(os.environ, env_patch, clear=False):
                for k in cleared_keys:
                    os.environ.pop(k, None)
                ns = runpy.run_path(cfg_path)
            return types.SimpleNamespace(**{k: v for k, v in ns.items() if k.isupper()})

        cfg_fut = _load_cfg_mode("futures")
        cfg_spot = _load_cfg_mode("spot")

        # 1. Both Futures Option A and Spot Option S-A default to 3.5x init SL / 2.8x trail / 60% TP / fc8
        self.assertAlmostEqual(cfg_fut.CTA_INITIAL_SL_ATR_MULT, 3.5)
        self.assertAlmostEqual(cfg_fut.CTA_CHANDELIER_ATR_MULT, 2.8)
        self.assertAlmostEqual(cfg_fut.CTA_MAX_TP_PCT, 60.0)
        self.assertEqual(cfg_fut.CTA_EWMA_FAST_SPAN, 8)
        self.assertEqual(cta_ewma_speeds(cfg_fut), ((8, 32, 0.35), (16, 64, 0.35), (32, 128, 0.30)))

        self.assertAlmostEqual(cfg_spot.CTA_INITIAL_SL_ATR_MULT, 3.5)
        self.assertAlmostEqual(cfg_spot.CTA_CHANDELIER_ATR_MULT, 2.8)
        self.assertAlmostEqual(cfg_spot.CTA_MAX_TP_PCT, 60.0)
        self.assertEqual(cfg_spot.CTA_EWMA_FAST_SPAN, 8)
        self.assertEqual(cta_ewma_speeds(cfg_spot), ((8, 32, 0.35), (16, 64, 0.35), (32, 128, 0.30)))

        # Legacy fc12 / 3.5x / 35% override still honored explicitly when configured
        cfg_legacy = types.SimpleNamespace(**vars(cfg_spot))
        cfg_legacy.CTA_CHANDELIER_ATR_MULT = 3.5
        cfg_legacy.CTA_MAX_TP_PCT = 35.0
        cfg_legacy.CTA_EWMA_FAST_SPAN = 12
        self.assertEqual(cta_ewma_speeds(cfg_legacy), ((12, 48, 0.35), (24, 96, 0.35), (48, 192, 0.30)))

        # Unchanged CTA parameters verified against alpha_lab_families12.py
        self.assertEqual(cfg_fut.CTA_DONCHIAN_BARS, 120)
        self.assertAlmostEqual(cfg_fut.CTA_MIN_FORECAST, 0.85)
        self.assertAlmostEqual(cfg_fut.CTA_MIN_ATR_PCT, 1.15)
        self.assertAlmostEqual(cfg_fut.CTA_MAX_STOP_LOSS_PCT, 12.0)
        self.assertAlmostEqual(cfg_fut.CTA_BREAK_EVEN_TRIGGER_PCT, 3.2)
        self.assertAlmostEqual(cfg_fut.CTA_MIN_BREAK_EVEN_PCT, 2.0)
        self.assertAlmostEqual(cfg_fut.CTA_ADAPTIVE_BE_ATR_MULT, 1.8)
        self.assertAlmostEqual(cfg_fut.CTA_STAGNATION_HOURS, 20.0)
        self.assertAlmostEqual(cfg_fut.CTA_STAGNATION_MAX_MFE_PCT, 1.8)
        self.assertAlmostEqual(cfg_fut.CTA_STAGNATION_LOSS_PCT, 1.5)

        # Fallback when only CTA_EWMA_FAST_SPAN is overridden in a namespace
        self.assertEqual(cta_ewma_speeds(make_cfg(CTA_EWMA_FAST_SPAN=8)), ((8, 32, 0.35), (16, 64, 0.35), (32, 128, 0.30)))

        # 2. Initial SL (3.5x ATR) vs hard TP (60% Option A/S-A; 35% explicit legacy) parity on LONG and SHORT
        sl_fl, tp_fl, tr_fl, _ = compute_stops(cfg_fut, "cta_trend", 100.0, atr_value=2.0, side="LONG")
        self.assertAlmostEqual(sl_fl, 93.0, places=4)    # 100 - 3.5 * 2.0
        self.assertAlmostEqual(tp_fl, 160.0, places=4)   # 100 * (1 + 0.60)
        self.assertFalse(tr_fl)

        sl_fs, tp_fs, tr_fs, _ = compute_stops(cfg_fut, "cta_trend", 100.0, atr_value=2.0, side="SHORT")
        self.assertAlmostEqual(sl_fs, 107.0, places=4)   # 100 + 3.5 * 2.0
        self.assertAlmostEqual(tp_fs, 40.0, places=4)    # 100 * (1 - 0.60)
        self.assertFalse(tr_fs)

        sl_sp, tp_sp, _, _ = compute_stops(cfg_spot, "cta_trend", 100.0, atr_value=2.0, side="LONG")
        self.assertAlmostEqual(sl_sp, 93.0, places=4)
        self.assertAlmostEqual(tp_sp, 160.0, places=4)   # Spot Option S-A uses 60% right-tail TP

        sl_lg, tp_lg, _, _ = compute_stops(cfg_legacy, "cta_trend", 100.0, atr_value=2.0, side="LONG")
        self.assertAlmostEqual(sl_lg, 93.0, places=4)
        self.assertAlmostEqual(tp_lg, 135.0, places=4)

        # 3. Rolling Chandelier trail uses 2.8x ATR on both Futures Option A & Spot Option S-A (3.5x on explicit legacy override)
        def _mk_rm(c_obj, tag):
            for k, v in {
                "POSITIONS_FILE": os.path.join(self.tmp, f"p_{tag}.json"),
                "TRADE_LOG_FILE": os.path.join(self.tmp, f"t_{tag}.json"),
                "LOSS_STATE_FILE": os.path.join(self.tmp, f"l_{tag}.json"),
            }.items():
                setattr(c_obj, k, v)
            return RiskManager(c_obj)

        rm_fl = _mk_rm(cfg_fut, "oa_fl")
        p_fl = rm_fl.open_position("SOLUSDT", 100.0, 1.0, kind="cta_trend", atr_value=2.0, side="LONG", details={"atr": 2.0})
        self.assertAlmostEqual(p_fl.stop_loss, 93.0, places=4)
        self.assertAlmostEqual(p_fl.take_profit, 160.0, places=4)
        self.assertEqual(rm_fl.evaluate(p_fl, 110.0), "HOLD")
        self.assertAlmostEqual(p_fl.stop_loss, 104.4, places=4)  # 110 - 2.8 * 2.0

        rm_fs = _mk_rm(cfg_fut, "oa_fs")
        p_fs = rm_fs.open_position("SOLUSDT", 100.0, 1.0, kind="cta_trend", atr_value=2.0, side="SHORT", details={"atr": 2.0})
        self.assertAlmostEqual(p_fs.stop_loss, 107.0, places=4)
        self.assertAlmostEqual(p_fs.take_profit, 40.0, places=4)
        self.assertEqual(rm_fs.evaluate(p_fs, 90.0), "HOLD")
        self.assertAlmostEqual(p_fs.stop_loss, 95.6, places=4)   # 90 + 2.8 * 2.0

        rm_sp = _mk_rm(cfg_spot, "oa_sp")
        p_sp = rm_sp.open_position("SOLUSDT", 100.0, 1.0, kind="cta_trend", atr_value=2.0, side="LONG", details={"atr": 2.0})
        self.assertEqual(rm_sp.evaluate(p_sp, 110.0), "HOLD")
        self.assertAlmostEqual(p_sp.stop_loss, 104.4, places=4)  # 110 - 2.8 * 2.0

        rm_lg = _mk_rm(cfg_legacy, "oa_lg")
        p_lg = rm_lg.open_position("SOLUSDT", 100.0, 1.0, kind="cta_trend", atr_value=2.0, side="LONG", details={"atr": 2.0})
        self.assertEqual(rm_lg.evaluate(p_lg, 110.0), "HOLD")
        self.assertAlmostEqual(p_lg.stop_loss, 103.0, places=4)  # 110 - 3.5 * 2.0

        # 4. Exact fc8 vs fc12 forecast parity across scanner._analyze_cta_trend_4h, risk_manager._cta_trend_flipped, and backtest
        n = 260
        idx_4h = pd.date_range("2026-06-01", periods=n, freq="4h", tz="UTC")
        closes_4h = np.concatenate([np.full(180, 100.0), np.linspace(100.5, 126.0, 78), [132.0, 132.5]])
        df_4h = pd.DataFrame({
            "open": closes_4h - 0.5, "high": closes_4h + 2.0, "low": closes_4h - 2.0,
            "close": closes_4h, "volume": np.full(n, 1000.0), "quote_vol": closes_4h * 1000.0,
            "tb_base": np.full(n, 650.0),
        }, index=idx_4h)
        closed = df_4h.iloc[:-1]
        c4, h4, l4 = closed["close"], closed["high"], closed["low"]
        tr4 = pd.concat([h4 - l4, (h4 - c4.shift()).abs(), (l4 - c4.shift()).abs()], axis=1).max(axis=1)
        atr4 = tr4.ewm(alpha=1 / 14, adjust=False).mean()
        def _fc(base_span):
            g1 = (c4.ewm(span=base_span, adjust=False).mean() - c4.ewm(span=base_span * 4, adjust=False).mean()) / atr4
            g2 = (c4.ewm(span=base_span * 2, adjust=False).mean() - c4.ewm(span=base_span * 8, adjust=False).mean()) / atr4
            g3 = (c4.ewm(span=base_span * 4, adjust=False).mean() - c4.ewm(span=base_span * 16, adjust=False).mean()) / atr4
            return float((0.35 * g1 + 0.35 * g2 + 0.30 * g3).iloc[-1])
        expected_fc8 = _fc(8)
        expected_fc12 = _fc(12)
        self.assertNotAlmostEqual(expected_fc8, expected_fc12, places=3)

        ex_fc = types.SimpleNamespace(
            get_candles=lambda sym, interval="4h", limit=500: df_4h,
            get_listing_age_days=lambda *a, **k: 200,
            get_spread_pct=lambda s: 0.03,
        )
        cfg_fut.CTA_FUTURES_MAJORS_ONLY = True
        cfg_fut.CTA_REQUIRE_TAKER_BUY_CONFIRM = True
        cfg_fut.ENABLE_RS30_RANKING = False
        cfg_fut.ENABLE_CTA_TREND_ENGINE = True
        res_fut = MarketScanner(ex_fc, cfg_fut)._analyze_cta_trend_4h("SOLUSDT", is_futures=True, direction="both")
        self.assertIsNotNone(res_fut)
        self.assertAlmostEqual(res_fut.breakout_atr_ratio, abs(expected_fc8), places=3)

        cfg_spot.ENABLE_CTA_TREND_ENGINE = True
        cfg_spot.CTA_SPOT_MAJORS_ONLY = True
        cfg_spot.ENABLE_RS30_RANKING = False
        res_spot = MarketScanner(ex_fc, cfg_spot)._analyze_cta_trend_4h("SOLUSDT", is_futures=False, direction="long_only")
        self.assertIsNotNone(res_spot)
        self.assertAlmostEqual(res_spot.breakout_atr_ratio, abs(expected_fc8), places=3)

        cfg_legacy.ENABLE_CTA_TREND_ENGINE = True
        cfg_legacy.CTA_SPOT_MAJORS_ONLY = True
        cfg_legacy.ENABLE_RS30_RANKING = False
        res_leg = MarketScanner(ex_fc, cfg_legacy)._analyze_cta_trend_4h("SOLUSDT", is_futures=False, direction="long_only")
        self.assertIsNotNone(res_leg)
        self.assertAlmostEqual(res_leg.breakout_atr_ratio, abs(expected_fc12), places=3)

        # risk_manager._cta_trend_flipped distinguishes fc8 vs fc12 on a freshly turned series
        rev_c = np.concatenate([np.full(140, 100.0), np.linspace(100.0, 140.0, 70), np.linspace(140.0, 112.0, 40), [111.5]])
        df_rev = pd.DataFrame({
            "open": rev_c + 0.3, "high": rev_c + 2.0, "low": rev_c - 2.0,
            "close": rev_c, "volume": np.full(len(rev_c), 1000.0),
        }, index=pd.date_range("2026-06-01", periods=len(rev_c), freq="4h", tz="UTC"))
        rm_fl.set_exchange(types.SimpleNamespace(get_candles=lambda *a, **k: df_rev))
        rm_sp.set_exchange(types.SimpleNamespace(get_candles=lambda *a, **k: df_rev))
        rm_lg.set_exchange(types.SimpleNamespace(get_candles=lambda *a, **k: df_rev))
        cr = df_rev.iloc[:-1]["close"]
        hr, lr = df_rev.iloc[:-1]["high"], df_rev.iloc[:-1]["low"]
        trr = pd.concat([hr - lr, (hr - cr.shift()).abs(), (lr - cr.shift()).abs()], axis=1).max(axis=1)
        atrr = trr.ewm(alpha=1 / 14, adjust=False).mean()
        rev_fc8 = float(sum(w * (cr.ewm(span=f, adjust=False).mean() - cr.ewm(span=s, adjust=False).mean()) / atrr for f, s, w in ((8, 32, 0.35), (16, 64, 0.35), (32, 128, 0.30))).iloc[-1])
        rev_fc12 = float(sum(w * (cr.ewm(span=f, adjust=False).mean() - cr.ewm(span=s, adjust=False).mean()) / atrr for f, s, w in ((12, 48, 0.35), (24, 96, 0.35), (48, 192, 0.30))).iloc[-1])
        self.assertEqual(rm_fl._cta_trend_flipped("SOLUSDT", is_short=False, interval="4h"), rev_fc8 < -0.15)
        self.assertEqual(rm_sp._cta_trend_flipped("SOLUSDT", is_short=False, interval="4h"), rev_fc8 < -0.15)
        self.assertEqual(rm_lg._cta_trend_flipped("SOLUSDT", is_short=False, interval="4h"), rev_fc12 < -0.15)

        # Backtester runs end-to-end under Futures Option A config with Gate 0 exact accounting parity
        with unittest.mock.patch.object(bt_mod, "cfg", cfg_fut):
            bt_oa = bt_mod.StrategyBacktester(
                initial_capital=100.0, trade_size_usdt=30.0, market="futures", leverage=3.0, enable_cta_trend=True
            )
            m_oa = bt_oa.run("SOLUSDT", df_4h, interval="4h", btc_df=df_4h)
        self.assertGreaterEqual(m_oa.get("total_trades", 0), 1)
        self.assertEqual(round(bt_oa.trades[0]["tp_pct"], 2), 60.0)
        self.assertAlmostEqual(bt_oa.capital, 100.0 + sum(t["pnl_usdt"] for t in bt_oa.trades), places=2)


if __name__ == "__main__":
    unittest.main()
