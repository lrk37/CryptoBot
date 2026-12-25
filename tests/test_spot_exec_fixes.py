"""Offline unit tests for Spot execution, OCO, dust, systemd, and audit fixes.

Run from the repo root:
    python -m unittest discover -s tests -v
"""
import io
import os
import sys
import json
import time
import types
import inspect
import shutil
import tempfile
import logging
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

logging.disable(logging.CRITICAL)

from binance.exceptions import BinanceAPIException, BinanceOrderException
import config as real_cfg
import exchange as ex_mod
import audit as audit_mod
import check_perms as perms_mod


def make_cfg(**over):
    ns = types.SimpleNamespace(**{k: v for k, v in vars(real_cfg).items() if not k.startswith("_")})
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def make_api_error(code: int, message: str = "API error", status_code: int = 400):
    err = BinanceAPIException.__new__(BinanceAPIException)
    err.code = code
    err.message = message
    err.status_code = status_code
    err.response = types.SimpleNamespace(headers={}, text=json.dumps({"code": code, "msg": message}))
    Exception.__init__(err, f"APIError(code={code}): {message}")
    return err


class SpotMockClient:
    """Offline mock Binance Spot client for Spot execution tests."""

    def __init__(self):
        self.session = types.SimpleNamespace(mount=lambda *a, **k: None)
        self.timestamp_offset = 0
        self.balances = [
            {"asset": "USDT", "free": "500.0", "locked": "0.0"},
            {"asset": "SOL", "free": "1.0", "locked": "0.0"},
            {"asset": "BNB", "free": "0.01", "locked": "0.0"},
        ]
        self.filters = {
            "SOLUSDT": [
                {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.00000000", "minQty": "0.00000000"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                {"filterType": "NOTIONAL", "minNotional": "5.0"},
            ]
        }
        self.price_map = {"SOLUSDT": 100.0, "BNBUSDT": 600.0}
        self.order_book = {"bids": [["100.00", "50"]], "asks": [["100.10", "50"]]}
        self.server_time_offset = 0

    def get_server_time(self):
        return {"serverTime": int(time.time() * 1000) + self.server_time_offset}

    def get_account(self):
        return {"canTrade": True, "canWithdraw": False, "canDeposit": True, "balances": list(self.balances)}

    def get_symbol_ticker(self, symbol):
        return {"price": str(self.price_map.get(symbol, 100.0))}

    def get_symbol_info(self, symbol):
        return {"symbol": symbol, "filters": self.filters.get(symbol, self.filters["SOLUSDT"])}

    def get_order_book(self, symbol, limit=5):
        return self.order_book

    def get_open_orders(self, symbol=None):
        return []

    def get_all_orders(self, symbol=None, limit=20):
        return []


def make_spot_connector(client=None, **cfg_over):
    fc = client or SpotMockClient()
    defaults = dict(
        TRADING_MARKET="spot",
        USE_TESTNET=False,
        MAX_RETRIES=3,
        RETRY_DELAY=0,
        USE_QUOTE_ORDER_QTY=True,
        USE_LIMIT_MAKER_ENTRY=True,
        LIMIT_MAKER_WAIT_SEC=1.0,
        MAKER_EXIT_WAIT_SEC=1.0,
        OCO_STOP_LIMIT_OFFSET_PCT=0.8,
        MAX_FORMING_BOUNCE_PCT=0.45,
    )
    defaults.update(cfg_over)
    cfg = make_cfg(**defaults)
    with patch.object(ex_mod, "Client", return_value=fc):
        conn = ex_mod.BinanceConnector(cfg)
    conn.market_client = fc
    return conn, fc, cfg


# =============================================================================
# 1. [C-1] _submit_order_idempotent: NEVER re-submit on state=='ERROR'
# =============================================================================
class TestC1IdempotentOrderNoDoubleExec(unittest.TestCase):
    def test_timeout_with_reconcile_error_never_resubmits(self):
        """Spot double-buy/double-sell fix: timeout + persistent get_order ERROR must retry
        reconciliation ONLY and NEVER call fn() a second time."""
        conn, fc, _ = make_spot_connector(MAX_RETRIES=3, RETRY_DELAY=0)
        buy_calls = []
        get_order_calls = []

        def _buy(**kw):
            buy_calls.append(kw)
            raise RuntimeError("Read timed out")

        def _get_order(symbol, origClientOrderId):
            get_order_calls.append(origClientOrderId)
            raise ConnectionError("network still down")

        fc.order_market_buy = _buy
        fc.get_order = _get_order

        with self.assertRaises(RuntimeError):
            conn._submit_order_idempotent(fc.order_market_buy, "SOLUSDT", "BUY", quoteOrderQty=50.0)

        self.assertEqual(len(buy_calls), 1, "fn() must NEVER be re-called when reconcile state == 'ERROR'")
        self.assertEqual(len(get_order_calls), 3, "reconciliation must retry with backoff instead")
        self.assertFalse(conn.last_order_confirmed_unsent, "state is unknown; pending lock must be preserved")

    def test_timeout_error_then_found_returns_reconciled_without_resubmit(self):
        """Transient reconcile ERROR followed by FOUND (FILLED) returns the reconciled order with 1 fn() call."""
        conn, fc, _ = make_spot_connector(MAX_RETRIES=3, RETRY_DELAY=0)
        sell_calls = []
        rec_attempts = {"n": 0}

        def _sell(**kw):
            sell_calls.append(kw)
            raise TimeoutError("Read timed out")

        def _get_order(symbol, origClientOrderId):
            rec_attempts["n"] += 1
            if rec_attempts["n"] == 1:
                raise ConnectionError("blip")
            return {
                "symbol": symbol,
                "clientOrderId": origClientOrderId,
                "status": "FILLED",
                "executedQty": "1.0",
                "cummulativeQuoteQty": "100.0",
            }

        fc.order_market_sell = _sell
        fc.get_order = _get_order

        order = conn._submit_order_idempotent(fc.order_market_sell, "SOLUSDT", "SELL", quantity="1")
        self.assertEqual(len(sell_calls), 1)
        self.assertEqual(rec_attempts["n"], 2)
        self.assertEqual(order["status"], "FILLED")
        self.assertEqual(order["executedQty"], "1.0")

    def test_resubmits_strictly_on_confirmed_not_found_2013(self):
        """Re-submission is allowed strictly when Binance explicitly confirms -2013 NOT_FOUND."""
        conn, fc, _ = make_spot_connector(MAX_RETRIES=3, RETRY_DELAY=0)
        buy_calls = []
        rec_calls = {"n": 0}

        def _buy(**kw):
            buy_calls.append(kw)
            if len(buy_calls) == 1:
                raise make_api_error(-1001, "Internal error", status_code=503)
            return {
                "symbol": kw["symbol"],
                "clientOrderId": kw["newClientOrderId"],
                "status": "FILLED",
                "executedQty": "0.5",
                "cummulativeQuoteQty": "50.0",
            }

        def _get_order(symbol, origClientOrderId):
            rec_calls["n"] += 1
            if rec_calls["n"] == 1:
                raise ConnectionError("transient reconcile blip")
            raise make_api_error(-2013, "Order does not exist")

        fc.order_market_buy = _buy
        fc.get_order = _get_order

        order = conn._submit_order_idempotent(fc.order_market_buy, "SOLUSDT", "BUY", quoteOrderQty=50.0)
        self.assertEqual(len(buy_calls), 2)
        self.assertEqual(rec_calls["n"], 2)
        self.assertEqual(order["status"], "FILLED")

    def test_final_not_found_sets_confirmed_unsent_true(self):
        """If every attempt confirms -2013 NOT_FOUND, last_order_confirmed_unsent becomes True."""
        conn, fc, _ = make_spot_connector(MAX_RETRIES=2, RETRY_DELAY=0)
        fc.order_market_buy = lambda **kw: (_ for _ in ()).throw(RuntimeError("timeout"))
        fc.get_order = lambda symbol, origClientOrderId: (_ for _ in ()).throw(make_api_error(-2013, "Order does not exist"))

        with self.assertRaises(RuntimeError):
            conn._submit_order_idempotent(fc.order_market_buy, "SOLUSDT", "BUY", quoteOrderQty=50.0)
        self.assertTrue(conn.last_order_confirmed_unsent)

    def test_transient_api_error_and_duplicate_2010_with_reconcile_error_never_resubmit(self):
        """BinanceAPIException(-1001) or duplicate -2010 with reconcile ERROR must never re-call fn()."""
        conn, fc, _ = make_spot_connector(MAX_RETRIES=3, RETRY_DELAY=0)
        calls = []
        rec_calls = []

        fc.order_market_buy = lambda **kw: (calls.append(kw) or (_ for _ in ()).throw(make_api_error(-1001, "Internal error", 503)))
        fc.get_order = lambda symbol, origClientOrderId: (rec_calls.append(origClientOrderId) or (_ for _ in ()).throw(ConnectionError("down")))

        with self.assertRaises(BinanceAPIException):
            conn._submit_order_idempotent(fc.order_market_buy, "SOLUSDT", "BUY", quoteOrderQty=50.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(rec_calls), 3)
        self.assertFalse(conn.last_order_confirmed_unsent)

        # -2010 Duplicate with reconcile ERROR keeps last_order_confirmed_unsent=False
        calls.clear()
        rec_calls.clear()
        fc.order_market_buy = lambda **kw: (calls.append(kw) or (_ for _ in ()).throw(make_api_error(-2010, "Duplicate order sent.")))
        with self.assertRaises(BinanceAPIException):
            conn._submit_order_idempotent(fc.order_market_buy, "SOLUSDT", "BUY", quoteOrderQty=50.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(rec_calls), 3)
        self.assertFalse(conn.last_order_confirmed_unsent)


# =============================================================================
# 2. [C-2] Spot _limit_maker_buy_with_fallback error classification
# =============================================================================
class TestC2SpotLimitMakerErrorClassification(unittest.TestCase):
    def test_confirmed_post_only_reject_2010_falls_back_to_market(self):
        conn, fc, _ = make_spot_connector()
        rotated = []
        mkt_calls = []

        fc.create_order = lambda **kw: (_ for _ in ()).throw(
            make_api_error(-2010, "Order would immediately match and take.")
        )
        fc.order_market_buy = lambda **kw: (
            mkt_calls.append(kw)
            or {"symbol": kw["symbol"], "clientOrderId": kw["newClientOrderId"], "status": "FILLED", "executedQty": "0.5", "cummulativeQuoteQty": "50.0"}
        )

        res = conn._limit_maker_buy_with_fallback(
            "SOLUSDT", 50.0, client_oid="lm-1", on_oid_update=lambda o: (rotated.append(o) or True)
        )
        self.assertIsNotNone(res)
        self.assertEqual(len(rotated), 1)
        self.assertNotEqual(rotated[0], "lm-1")
        self.assertEqual(len(mkt_calls), 1)
        self.assertEqual(mkt_calls[0]["newClientOrderId"], rotated[0])

    def test_duplicate_2010_reconciles_lm_oid_without_erasing_or_market_fallback(self):
        conn, fc, _ = make_spot_connector()
        rotated = []
        mkt_calls = []

        fc.create_order = lambda **kw: (_ for _ in ()).throw(
            make_api_error(-2010, "Duplicate order sent.")
        )
        fc.order_market_buy = lambda **kw: (mkt_calls.append(kw) or {})
        fc.get_order = lambda symbol, origClientOrderId: {
            "symbol": symbol,
            "clientOrderId": origClientOrderId,
            "status": "FILLED",
            "executedQty": "0.5",
            "cummulativeQuoteQty": "50.0",
        }

        res = conn._limit_maker_buy_with_fallback(
            "SOLUSDT", 50.0, client_oid="lm-dup", on_oid_update=lambda o: (rotated.append(o) or True)
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["clientOrderId"], "lm-dup")
        self.assertEqual(rotated, [], "on_oid_update must NEVER erase lm_oid on duplicate")
        self.assertEqual(mkt_calls, [], "must NEVER fire market buy on duplicate -2010")

    def test_ambiguous_1001_503_reconciles_and_never_rotates_or_double_buys(self):
        conn, fc, _ = make_spot_connector()
        rotated = []
        mkt_calls = []

        fc.create_order = lambda **kw: (_ for _ in ()).throw(
            make_api_error(-1001, "Internal error; unable to process your request.", status_code=503)
        )
        fc.order_market_buy = lambda **kw: (mkt_calls.append(kw) or {})
        fc.get_order = lambda symbol, origClientOrderId: (_ for _ in ()).throw(ConnectionError("timeout"))

        res = conn._limit_maker_buy_with_fallback(
            "SOLUSDT", 50.0, client_oid="lm-amb", on_oid_update=lambda o: (rotated.append(o) or True)
        )
        self.assertIsNone(res)
        self.assertFalse(conn.last_order_confirmed_unsent, "ambiguous error with reconcile ERROR must keep pending lock")
        self.assertEqual(rotated, [])
        self.assertEqual(mkt_calls, [])

        # When reconciliation finds the accepted LIMIT_MAKER, return it directly
        fc.get_order = lambda symbol, origClientOrderId: {
            "symbol": symbol, "clientOrderId": origClientOrderId, "status": "FILLED",
            "executedQty": "0.5", "cummulativeQuoteQty": "50.0",
        }
        res_found = conn._limit_maker_buy_with_fallback(
            "SOLUSDT", 50.0, client_oid="lm-amb-2", on_oid_update=lambda o: (rotated.append(o) or True)
        )
        self.assertIsNotNone(res_found)
        self.assertEqual(res_found["clientOrderId"], "lm-amb-2")
        self.assertEqual(rotated, [])
        self.assertEqual(mkt_calls, [])

    def test_permanent_non_retryable_and_insufficient_balance_fail_fast(self):
        conn, fc, _ = make_spot_connector()
        rotated = []
        mkt_calls = []
        fc.order_market_buy = lambda **kw: (mkt_calls.append(kw) or {})

        for err in (
            make_api_error(-2010, "Account has insufficient balance for requested action."),
            make_api_error(-1013, "Filter failure: LOT_SIZE"),
            make_api_error(-1111, "Precision is over the maximum defined for this asset."),
        ):
            fc.create_order = lambda _e=err, **kw: (_ for _ in ()).throw(_e)
            res = conn._limit_maker_buy_with_fallback(
                "SOLUSDT", 50.0, client_oid="lm-perm", on_oid_update=lambda o: (rotated.append(o) or True)
            )
            self.assertIsNone(res)
            self.assertTrue(conn.last_order_confirmed_unsent)
        self.assertEqual(rotated, [])
        self.assertEqual(mkt_calls, [])

    def test_1021_syncs_clock_reconciles_and_falls_back_only_when_not_found(self):
        conn, fc, _ = make_spot_connector()
        fc.server_time_offset = 3500
        rotated = []
        mkt_calls = []

        fc.create_order = lambda **kw: (_ for _ in ()).throw(
            make_api_error(-1021, "Timestamp for this request is outside of the recvWindow.")
        )
        fc.get_order = lambda symbol, origClientOrderId: (_ for _ in ()).throw(make_api_error(-2013, "Order does not exist"))
        fc.order_market_buy = lambda **kw: (
            mkt_calls.append(kw)
            or {"symbol": kw["symbol"], "clientOrderId": kw["newClientOrderId"], "status": "FILLED", "executedQty": "0.5", "cummulativeQuoteQty": "50.0"}
        )

        res = conn._limit_maker_buy_with_fallback(
            "SOLUSDT", 50.0, client_oid="lm-1021", on_oid_update=lambda o: (rotated.append(o) or True)
        )
        self.assertIsNotNone(res)
        self.assertGreater(abs(fc.timestamp_offset), 2000)
        self.assertEqual(len(rotated), 1)
        self.assertEqual(len(mkt_calls), 1)


# =============================================================================
# 3. [H-exec] NON_RETRYABLE_CODES (-2011 and -2013)
# =============================================================================
class TestHExecNonRetryableCodes(unittest.TestCase):
    def test_2011_and_2013_are_non_retryable_with_zero_stall(self):
        self.assertIn(-2011, ex_mod.NON_RETRYABLE_CODES)
        self.assertIn(-2013, ex_mod.NON_RETRYABLE_CODES)

        conn, _, _ = make_spot_connector(MAX_RETRIES=3, RETRY_DELAY=5)
        slept = []
        with patch.object(ex_mod.time, "sleep", side_effect=lambda s: slept.append(s)):
            for code, msg in ((-2011, "Unknown order sent."), (-2013, "Order does not exist.")):
                calls = {"n": 0}

                def _fail(_c=code, _m=msg):
                    calls["n"] += 1
                    raise make_api_error(_c, _m)

                with self.assertRaises(BinanceAPIException):
                    conn._retry(_fail)
                self.assertEqual(calls["n"], 1, f"code {code} must fail fast in 1 attempt")
        self.assertEqual(slept, [], "must not sleep 15s on -2011 / -2013")


# =============================================================================
# 4. [H-exec] net_executed_qty via get_my_trades & dust top-up VWAP
# =============================================================================
class TestHExecNetQtyAndDustTopUp(unittest.TestCase):
    def test_net_executed_qty_queries_get_my_trades_when_fills_absent_and_caches(self):
        conn, fc, _ = make_spot_connector()
        trade_calls = []

        def _my_trades(symbol, orderId=None):
            trade_calls.append((symbol, orderId))
            return [
                {"orderId": 42, "commission": "0.0006", "commissionAsset": "SOL"},
                {"orderId": 42, "commission": "0.0004", "commissionAsset": "SOL"},
                {"orderId": 42, "commission": "0.0001", "commissionAsset": "BNB"},
                {"orderId": 99, "commission": "0.5000", "commissionAsset": "SOL"},  # different orderId ignored
            ]

        fc.get_my_trades = _my_trades
        order_no_fills = {"orderId": 42, "executedQty": "1.0000", "cummulativeQuoteQty": "100.0"}

        net1 = conn.net_executed_qty(order_no_fills, "SOLUSDT")
        net2 = conn.net_executed_qty(order_no_fills, "SOLUSDT")
        self.assertAlmostEqual(net1, 0.999, places=6)
        self.assertAlmostEqual(net2, 0.999, places=6)
        self.assertEqual(len(trade_calls), 1, "second call must hit cache")
        self.assertEqual(trade_calls[0], ("SOLUSDT", 42))

    def test_net_executed_qty_degrades_gracefully_if_get_my_trades_fails(self):
        conn, fc, _ = make_spot_connector(MAX_RETRIES=1)
        fc.get_my_trades = lambda **kw: (_ for _ in ()).throw(RuntimeError("api down"))
        order = {"orderId": 77, "executedQty": "1.0"}
        self.assertAlmostEqual(conn.net_executed_qty(order, "SOLUSDT"), 1.0, places=6)

    def test_dust_topup_preserves_weighted_avg_price_and_both_leg_commissions(self):
        conn, fc, _ = make_spot_connector(LIMIT_MAKER_WAIT_SEC=1.0)
        fc.filters["SOLUSDT"] = [
            {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01"},
            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
            {"filterType": "NOTIONAL", "minNotional": "10.0"},
        ]
        fc.order_book = {"bids": [["100.00", "50"]], "asks": [["102.00", "50"]]}

        # Maker order fills dust: 0.04 SOL @ $100 = $4 (< $10 minNotional), polled via get_order (NO fills array!)
        fc.create_order = lambda **kw: {
            "orderId": 1001, "symbol": "SOLUSDT", "clientOrderId": kw["newClientOrderId"],
            "status": "NEW", "executedQty": "0.0", "cummulativeQuoteQty": "0.0",
        }
        fc.get_order = lambda symbol, origClientOrderId: {
            "orderId": 1001, "symbol": symbol, "clientOrderId": origClientOrderId,
            "status": "CANCELED", "executedQty": "0.04", "cummulativeQuoteQty": "4.00",
        }
        fc.get_my_trades = lambda symbol, orderId=None: (
            [{"orderId": 1001, "commission": "0.00004", "commissionAsset": "SOL"}] if orderId == 1001 else []
        )
        # Market top-up buys remaining $16 @ $102 (0.16 SOL with fills array + 0.00016 SOL fee)
        fc.order_market_buy = lambda **kw: {
            "orderId": 1002, "symbol": "SOLUSDT", "clientOrderId": kw["newClientOrderId"],
            "status": "FILLED", "executedQty": "0.16", "cummulativeQuoteQty": "16.32",
            "fills": [{"price": "102.00", "qty": "0.16", "commission": "0.00016", "commissionAsset": "SOL"}],
        }

        with patch.object(ex_mod.time, "sleep", return_value=None):
            merged = conn._limit_maker_buy_with_fallback("SOLUSDT", 20.0, client_oid="lm-dust")

        self.assertIsNotNone(merged)
        self.assertAlmostEqual(float(merged["executedQty"]), 0.20, places=6)
        # True weighted avg = (0.04 * 100 + 0.16 * 102) / 0.20 = 20.32 / 0.20 = 101.60 (NOT 102.00!)
        self.assertAlmostEqual(conn.avg_fill_price(merged), 101.60, places=4)
        # Net qty deducts BOTH legs' SOL commissions: 0.20 - (0.00004 + 0.00016) = 0.19980
        self.assertAlmostEqual(conn.net_executed_qty(merged, "SOLUSDT"), 0.19980, places=6)


# =============================================================================
# 5. [H-exec] Spot OCO, cancel_oco_order, get_min_notional, MARKET_LOT_SIZE,
#    market_sell cleanup, and Spot close_position_maker_with_fallback
# =============================================================================
class TestHExecSpotOcoLotAndMakerExit(unittest.TestCase):
    def test_create_oco_sell_guards_zero_free_balance(self):
        conn, fc, _ = make_spot_connector()
        fc.balances = [{"asset": "USDT", "free": "100.0", "locked": "0.0"}, {"asset": "SOL", "free": "0.0", "locked": "1.0"}]
        called = []
        fc._post = lambda *a, **k: (called.append((a, k)) or {"orderListId": 1})

        res = conn.create_oco_sell("SOLUSDT", 1.0, take_profit=110.0, stop_loss=95.0)
        self.assertIsNone(res)
        self.assertEqual(called, [], "must NOT submit OCO when free balance <= 0")
        self.assertFalse(conn.last_oco_filter_rejected, "locked/zero free balance is transient, not permanent filter reject")

    def test_create_oco_sell_sets_last_oco_immediate_trigger_on_2010(self):
        conn, fc, _ = make_spot_connector()
        fc._post = lambda *a, **k: (_ for _ in ()).throw(
            make_api_error(-2010, "The relationship of the prices for the orders is not correct.")
        )
        res = conn.create_oco_sell("SOLUSDT", 1.0, take_profit=110.0, stop_loss=95.0)
        self.assertIsNone(res)
        self.assertTrue(conn.last_oco_immediate_trigger)

        # Next successful OCO resets the flag cleanly
        fc._post = lambda *a, **k: {"orderListId": 505}
        res2 = conn.create_oco_sell("SOLUSDT", 1.0, take_profit=110.0, stop_loss=95.0)
        self.assertEqual(res2["orderListId"], 505)
        self.assertFalse(conn.last_oco_immediate_trigger)

    def test_create_oco_sell_timeout_reconciles_via_v3_get_order_list(self):
        conn, fc, _ = make_spot_connector()
        sent_lids = []
        reconciled_lids = []

        def _post(path, signed=False, **kw):
            sent_lids.append(kw["data"]["listClientOrderId"])
            raise TimeoutError("Read timed out after Binance accepted OCO")

        def _v3_get_order_list(origClientOrderId=None):
            reconciled_lids.append(origClientOrderId)
            return {"orderListId": 888, "listClientOrderId": origClientOrderId, "listOrderStatus": "EXECUTING"}

        fc._post = _post
        fc.v3_get_order_list = _v3_get_order_list

        res = conn.create_oco_sell("SOLUSDT", 1.0, take_profit=110.0, stop_loss=95.0)
        self.assertIsNotNone(res)
        self.assertEqual(res["orderListId"], 888)
        self.assertEqual(len(sent_lids), 1)
        self.assertEqual(reconciled_lids, sent_lids)

    def test_create_oco_sell_404_and_order_oco_sell_use_v3_params(self):
        conn, fc, _ = make_spot_connector()
        oco_sell_calls = []

        fc._post = lambda *a, **k: (_ for _ in ()).throw(make_api_error(-1, "Not Found", status_code=404))
        fc.order_oco_sell = lambda **kw: (oco_sell_calls.append(kw) or {"orderListId": 4041})

        res = conn.create_oco_sell("SOLUSDT", 1.0, take_profit=110.0, stop_loss=95.0)
        self.assertEqual(res["orderListId"], 4041)
        self.assertEqual(len(oco_sell_calls), 1)
        kw = oco_sell_calls[0]
        self.assertEqual(kw["aboveType"], "LIMIT_MAKER")
        self.assertEqual(kw["belowType"], "STOP_LOSS_LIMIT")
        self.assertIn("abovePrice", kw)
        self.assertIn("belowStopPrice", kw)
        self.assertIn("belowPrice", kw)
        self.assertNotIn("stopLimitPrice", kw)
        self.assertNotIn("stopPrice", kw)

        # Also test else branch (no _post, has order_oco_sell)
        oco_sell_calls.clear()
        delattr(fc, "_post")
        res2 = conn.create_oco_sell("SOLUSDT", 1.0, take_profit=110.0, stop_loss=95.0)
        self.assertEqual(res2["orderListId"], 4041)
        self.assertEqual(oco_sell_calls[0]["aboveType"], "LIMIT_MAKER")
        self.assertNotIn("stopLimitPrice", oco_sell_calls[0])

    def test_cancel_oco_order_targeted_v3_and_2011_2013_and_fallback(self):
        conn, fc, _ = make_spot_connector()
        del_list_calls = []
        bulk_cancel_calls = []

        fc.v3_delete_order_list = lambda symbol, orderListId: (del_list_calls.append((symbol, orderListId)) or {"orderListId": orderListId})
        fc.cancel_open_orders = lambda symbol: (bulk_cancel_calls.append(symbol) or [])

        self.assertTrue(conn.cancel_oco_order("SOLUSDT", "777"))
        self.assertEqual(del_list_calls, [("SOLUSDT", 777)])
        self.assertEqual(bulk_cancel_calls, [], "must NOT wipe unrelated open orders on symbol")

        # -2011 and -2013 treated as already closed (True)
        for code in (-2011, -2013):
            fc.v3_delete_order_list = lambda _c=code, **kw: (_ for _ in ()).throw(make_api_error(_c, "already gone"))
            self.assertTrue(conn.cancel_oco_order("SOLUSDT", 777))

        # Other API errors return False
        fc.v3_delete_order_list = lambda **kw: (_ for _ in ()).throw(make_api_error(-1001, "server error", status_code=503))
        self.assertFalse(conn.cancel_oco_order("SOLUSDT", 777))

        # When v3_delete_order_list is absent (e.g. FakeClient), falls back to cancel_open_orders
        delattr(fc, "v3_delete_order_list")
        self.assertTrue(conn.cancel_oco_order("SOLUSDT", 777))
        self.assertEqual(bulk_cancel_calls, ["SOLUSDT"])

    def test_get_min_notional_and_alias_and_fallback(self):
        conn, fc, _ = make_spot_connector()
        fc.filters["SOLUSDT"] = [{"filterType": "NOTIONAL", "minNotional": "5.00000000"}]
        fc.filters["ETHUSDT"] = [{"filterType": "MIN_NOTIONAL", "minNotional": "10.0"}]
        fc.filters["NOFILTUSDT"] = [{"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01"}]
        conn._info_cache.clear()

        self.assertAlmostEqual(conn.get_min_notional("SOLUSDT"), 5.0)
        self.assertAlmostEqual(conn._get_min_notional("SOLUSDT"), 5.0)
        self.assertAlmostEqual(conn.get_min_notional("ETHUSDT"), 10.0)
        self.assertAlmostEqual(conn.get_min_notional("NOFILTUSDT"), 5.0)
        fc.get_symbol_info = lambda s: None
        conn._info_cache.clear()
        self.assertAlmostEqual(conn.get_min_notional("MISSINGUSDT"), 5.0)

    def test_spot_market_lot_size_and_market_sell_no_dead_balance_query(self):
        conn, fc, _ = make_spot_connector()
        fc.filters["SOLUSDT"] = [
            {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
            {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.05", "minQty": "0.10"},
            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
        ]
        fc.filters["ZEROUSDT"] = [
            {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.005"},
            {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.00000000", "minQty": "0.00000000"},
        ]
        conn._info_cache.clear()

        self.assertAlmostEqual(conn._round_lot("SOLUSDT", 1.29), 1.25, places=6)
        self.assertAlmostEqual(conn._get_min_qty("SOLUSDT"), 0.10, places=6)
        # Zero MARKET_LOT_SIZE must NOT zero out LOT_SIZE
        self.assertAlmostEqual(conn._round_lot("ZEROUSDT", 0.1239), 0.123, places=6)
        self.assertAlmostEqual(conn._get_min_qty("ZEROUSDT"), 0.005, places=6)

        # market_sell below minQty must fail fast without calling get_account()
        acct_calls = []
        fc.get_account = lambda: (acct_calls.append(1) or {"balances": []})
        fc.order_market_sell = lambda **kw: (_ for _ in ()).throw(AssertionError("should not sell dust"))
        self.assertIsNone(conn.market_sell("SOLUSDT", 0.05))
        self.assertTrue(conn.last_order_confirmed_unsent)
        self.assertEqual(acct_calls, [], "dead min(actual, quantity) get_account() call must be removed")

    def test_spot_close_position_maker_with_fallback_signature_and_paths(self):
        # Verify exact signature parity with BinanceFuturesConnector
        spot_sig = inspect.signature(ex_mod.BinanceConnector.close_position_maker_with_fallback)
        fut_sig = inspect.signature(ex_mod.BinanceFuturesConnector.close_position_maker_with_fallback)
        self.assertEqual(list(spot_sig.parameters.keys()), list(fut_sig.parameters.keys()))

        conn, fc, _ = make_spot_connector(MAKER_EXIT_WAIT_SEC=1.0)
        fc.order_book = {"bids": [["99.90", "10"]], "asks": [["100.20", "10"]]}

        # 1. Immediate LIMIT_MAKER fill at best_ask -> 0 market sells
        lm_calls = []
        mkt_calls = []
        fc.create_order = lambda **kw: (
            lm_calls.append(kw)
            or {"orderId": 1, "symbol": "SOLUSDT", "clientOrderId": kw["newClientOrderId"], "status": "FILLED", "executedQty": kw["quantity"], "cummulativeQuoteQty": str(float(kw["quantity"]) * float(kw["price"]))}
        )
        fc.order_market_sell = lambda **kw: (mkt_calls.append(kw) or {})
        r1 = conn.close_position_maker_with_fallback("SOLUSDT", 1.0, side="LONG", client_oid="ex-1")
        self.assertEqual(lm_calls[0]["type"], "LIMIT_MAKER")
        self.assertEqual(lm_calls[0]["side"], "SELL")
        self.assertEqual(lm_calls[0]["price"], "100.2")
        self.assertEqual(mkt_calls, [])
        self.assertAlmostEqual(conn.avg_fill_price(r1), 100.20, places=4)

        # 2. Confirmed -2010 post-only reject -> rotates OID and falls back to market_sell
        rotated = []
        fc.create_order = lambda **kw: (_ for _ in ()).throw(
            make_api_error(-2010, "Order would immediately match and take.")
        )
        fc.order_market_sell = lambda **kw: (
            mkt_calls.append(kw)
            or {"orderId": 2, "symbol": "SOLUSDT", "clientOrderId": kw["newClientOrderId"], "status": "FILLED", "executedQty": kw["quantity"], "cummulativeQuoteQty": "100.00"}
        )
        r2 = conn.close_position_maker_with_fallback(
            "SOLUSDT", 1.0, side="LONG", client_oid="ex-2", on_oid_update=lambda o: (rotated.append(o) or True)
        )
        self.assertEqual(r2["orderId"], 2)
        self.assertEqual(len(rotated), 1)
        self.assertEqual(len(mkt_calls), 1)

        # 3. Partial maker fill (0.4 @ $100.20) + sellable remainder (0.6 @ $100.00) -> merged weighted avg!
        mkt_calls.clear()
        rotated.clear()
        fc.create_order = lambda **kw: {"orderId": 3, "status": "NEW", "executedQty": "0.0"}
        fc.get_order = lambda symbol, origClientOrderId: {
            "orderId": 3, "symbol": symbol, "clientOrderId": origClientOrderId,
            "status": "CANCELED", "executedQty": "0.40", "cummulativeQuoteQty": "40.08",
        }
        fc.cancel_order = lambda symbol, origClientOrderId: {"status": "CANCELED"}
        fc.order_market_sell = lambda **kw: (
            mkt_calls.append(kw)
            or {"orderId": 4, "symbol": "SOLUSDT", "clientOrderId": kw["newClientOrderId"], "status": "FILLED", "executedQty": kw["quantity"], "cummulativeQuoteQty": "60.00"}
        )
        with patch.object(ex_mod.time, "sleep", return_value=None):
            r3 = conn.close_position_maker_with_fallback(
                "SOLUSDT", 1.0, side="LONG", client_oid="ex-3", on_oid_update=lambda o: (rotated.append(o) or True)
            )
        self.assertEqual(len(mkt_calls), 1)
        self.assertAlmostEqual(float(mkt_calls[0]["quantity"]), 0.60, places=4)
        self.assertAlmostEqual(float(r3["executedQty"]), 1.00, places=4)
        self.assertAlmostEqual(conn.avg_fill_price(r3), 100.08, places=4)

        # 4. Partial maker fill leaving unsellable dust remainder (0.02 SOL = $2 < $5 minNotional) -> no doomed market sell
        mkt_calls.clear()
        fc.get_order = lambda symbol, origClientOrderId: {
            "orderId": 5, "symbol": symbol, "clientOrderId": origClientOrderId,
            "status": "CANCELED", "executedQty": "0.98", "cummulativeQuoteQty": "98.196",
        }
        with patch.object(ex_mod.time, "sleep", return_value=None):
            r4 = conn.close_position_maker_with_fallback("SOLUSDT", 1.0, side="LONG", client_oid="ex-4")
        self.assertEqual(mkt_calls, [], "must NOT market-sell unsellable dust remainder")
        self.assertAlmostEqual(float(r4["executedQty"]), 0.98, places=4)

        # 5. Unfilled timeout (0 fills after cancel) -> rotates OID & sells full qty at market
        mkt_calls.clear()
        rotated.clear()
        lm_state = {"status": "NEW"}
        fc.create_order = lambda **kw: {"orderId": 6, "status": "NEW", "executedQty": "0.0"}
        fc.get_order = lambda symbol, origClientOrderId: {
            "orderId": 6, "symbol": symbol, "clientOrderId": origClientOrderId,
            "status": lm_state["status"], "executedQty": "0.0", "cummulativeQuoteQty": "0.0",
        }
        fc.cancel_order = lambda symbol, origClientOrderId: (lm_state.update({"status": "CANCELED"}) or {"status": "CANCELED"})
        fc.order_market_sell = lambda **kw: (
            mkt_calls.append(kw)
            or {"orderId": 7, "symbol": "SOLUSDT", "clientOrderId": kw["newClientOrderId"], "status": "FILLED", "executedQty": kw["quantity"], "cummulativeQuoteQty": "99.90"}
        )
        with patch.object(ex_mod.time, "sleep", return_value=None):
            r5 = conn.close_position_maker_with_fallback(
                "SOLUSDT", 1.0, side="LONG", client_oid="ex-5", on_oid_update=lambda o: (rotated.append(o) or True)
            )
        self.assertEqual(len(rotated), 1)
        self.assertEqual(len(mkt_calls), 1)
        self.assertEqual(r5["orderId"], 7)

        # 6. Ambiguous -1001 or duplicate -2010 on maker close -> reconciles lm_oid, NEVER rotates OID or double-sells!
        mkt_calls.clear()
        rotated.clear()
        fc.create_order = lambda **kw: (_ for _ in ()).throw(make_api_error(-1001, "Internal error", status_code=503))
        fc.get_order = lambda symbol, origClientOrderId: (_ for _ in ()).throw(ConnectionError("timeout"))
        r6 = conn.close_position_maker_with_fallback(
            "SOLUSDT", 1.0, side="LONG", client_oid="ex-6", on_oid_update=lambda o: (rotated.append(o) or True)
        )
        self.assertIsNone(r6)
        self.assertFalse(conn.last_order_confirmed_unsent)
        self.assertEqual(rotated, [])
        self.assertEqual(mkt_calls, [])

    def test_futures_cancel_oco_order_and_get_min_notional_parity(self):
        """Ensure BinanceFuturesConnector safely supports cancel_oco_order('ALGO:...') and get_min_notional()."""
        fc = SpotMockClient()
        fc.futures_time = lambda: {"serverTime": int(time.time() * 1000)}
        fc.futures_get_position_mode = lambda: {"dualSidePosition": False}
        fc.futures_get_multi_assets_mode = lambda: {"multiAssetsMargin": False}
        fc.futures_exchange_info = lambda: {
            "symbols": [{
                "symbol": "ETHUSDT", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.001", "stepSize": "0.001"},
                    {"filterType": "MIN_NOTIONAL", "notional": "20.0"},
                ],
            }]
        }
        cancelled_syms = []
        fc.futures_cancel_all_open_orders = lambda symbol: (cancelled_syms.append(symbol) or {"code": 200})

        cfg = make_cfg(TRADING_MARKET="futures", USE_TESTNET=False, MAX_RETRIES=1, RETRY_DELAY=0)
        with patch.object(ex_mod, "Client", return_value=fc):
            fconn = ex_mod.BinanceFuturesConnector(cfg)

        self.assertAlmostEqual(fconn.get_min_notional("ETHUSDT"), 20.0)
        self.assertTrue(fconn.cancel_oco_order("ETHUSDT", "ALGO:101:102"))
        self.assertEqual(cancelled_syms, ["ETHUSDT"])

    def test_real_python_binance_client_oco_v3_and_targeted_cancel_wire_paths(self):
        """Verify against real binance.client.Client class (offline mocked HTTP) that v3 OCO, 404 fallback
        into order_oco_sell, targeted v3_delete_order_list, and timeout v3_get_order_list emit valid v3 wire calls."""
        from binance.client import Client as RealClient

        real_cli = RealClient.__new__(RealClient)
        real_cli.session = types.SimpleNamespace(mount=lambda *a, **k: None, close=lambda: None)
        real_cli.timestamp_offset = 0
        real_cli.get_server_time = lambda: {"serverTime": int(time.time() * 1000)}
        real_cli.get_account = lambda: {"balances": [{"asset": "SOL", "free": "1.0", "locked": "0.0"}]}
        real_cli.get_symbol_info = lambda symbol: {
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                {"filterType": "NOTIONAL", "minNotional": "5.0"},
            ]
        }
        req_log = []
        post_count = {"n": 0}

        def _fake_request_api(method, path, signed=False, version="v3", **kw):
            data = dict(kw.get("data") or {})
            req_log.append((method, path, version, data))
            if method == "post" and path == "orderList/oco":
                post_count["n"] += 1
                if post_count["n"] == 1:
                    # Force 404 on primary _post so we exercise the 404 fallback through real order_oco_sell!
                    raise make_api_error(-1, "Not Found", status_code=404)
                return {"orderListId": 12345}
            if method == "delete" and path == "orderList":
                return {"orderListId": data.get("orderListId")}
            if method == "get" and path == "orderList":
                return {"orderListId": 12345, "listClientOrderId": data.get("origClientOrderId"), "listOrderStatus": "EXECUTING"}
            return {}

        real_cli._request_api = _fake_request_api

        cfg = make_cfg(TRADING_MARKET="spot", USE_TESTNET=False, MAX_RETRIES=1, RETRY_DELAY=0)
        with patch.object(ex_mod, "Client", return_value=real_cli):
            conn = ex_mod.BinanceConnector(cfg)

        oco = conn.create_oco_sell("SOLUSDT", 1.0, take_profit=110.0, stop_loss=95.0)
        self.assertEqual(oco["orderListId"], 12345)
        self.assertEqual(post_count["n"], 2)
        # Both primary _post and 404 fallback (via real order_oco_sell -> create_oco_order) sent valid v3 params
        for idx in (0, 1):
            self.assertEqual(req_log[idx][0], "post")
            self.assertEqual(req_log[idx][1], "orderList/oco")
            self.assertEqual(req_log[idx][3]["side"], "SELL")
            self.assertEqual(req_log[idx][3]["aboveType"], "LIMIT_MAKER")
            self.assertEqual(req_log[idx][3]["belowType"], "STOP_LOSS_LIMIT")
            self.assertNotIn("stopLimitPrice", req_log[idx][3])
            self.assertNotIn("stopPrice", req_log[idx][3])

        self.assertTrue(conn.cancel_oco_order("SOLUSDT", 12345))
        self.assertEqual(req_log[2][0], "delete")
        self.assertEqual(req_log[2][1], "orderList")
        self.assertEqual(req_log[2][3]["orderListId"], 12345)


# =============================================================================
# 6. [C-5] systemd service files & vps_setup.sh checks
# =============================================================================
class TestC5SystemdAndDeployFiles(unittest.TestCase):
    def test_systemd_units_omit_environment_file_and_set_graceful_shutdown(self):
        for rel in ("deploy/cryptobot.service", "deploy/cryptobot-dashboard.service"):
            content = (Path(ROOT) / rel).read_text(encoding="utf-8")
            active_lines = [ln.strip() for ln in content.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            self.assertFalse(
                any(ln.startswith("EnvironmentFile=") for ln in active_lines),
                f"{rel} must NOT contain an active EnvironmentFile= directive",
            )
            self.assertIn("KillSignal=SIGINT", active_lines, f"{rel} must set KillSignal=SIGINT")
            self.assertIn("TimeoutStopSec=30", active_lines, f"{rel} must set TimeoutStopSec=30")

        setup_txt = (Path(ROOT) / "deploy/vps_setup.sh").read_text(encoding="utf-8")
        self.assertIn("chmod 600", setup_txt)
        self.assertIn("audit.py --live", setup_txt)


# =============================================================================
# 7. [M-1/M-2] audit.py Spot checks & check_perms.py clock offset + key perms
# =============================================================================
class TestM1M2AuditAndCheckPermsSpot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_audit_testnet_api_key_fix_and_loser_mfe_trade_id_grouping(self):
        cfg = make_cfg(
            TRADING_MARKET="spot",
            USE_TESTNET=True,
            API_KEY="spot_testnet_key_1234",
            POSITIONS_FILE="positions.json",
            TRADE_LOG_FILE="trade_log.json",
            LOSS_STATE_FILE="loss_state.json",
            SCANNER_STATE_FILE="scanner_state.json",
        )
        # Ensure cfg has NO legacy TESTNET_API_KEY / BINANCE_API_KEY attributes
        for bad_attr in ("TESTNET_API_KEY", "BINANCE_API_KEY"):
            if hasattr(cfg, bad_attr):
                delattr(cfg, bad_attr)

        # Trade t-win: partial +$2.00 (MFE 3%) + runner -$0.50 (MFE 1%) = net WIN +$1.50 (not a loser!)
        # Trade t-loss: -$1.00 (MFE 0.8%) = real loser!
        with open(os.path.join(self.tmp, "trade_log.json"), "w", encoding="utf-8") as f:
            json.dump([
                {"trade_id": "t-win", "net_pnl_usdt": 2.0, "mfe_pct": 3.0},
                {"trade_id": "t-win", "net_pnl_usdt": -0.5, "mfe_pct": 1.0},
                {"trade_id": "t-loss", "net_pnl_usdt": -1.0, "mfe_pct": 0.8},
            ], f)

        with patch.object(audit_mod, "cfg", cfg):
            res = audit_mod.run_audit(base_dir=self.tmp, check_live=False)

        self.assertFalse(any("blank" in w.lower() for w in res["warnings"]))
        self.assertTrue(any("credentials configured" in p.lower() for p in res["passes"]))
        self.assertEqual(res["trade_stats"]["total"], 2)
        self.assertEqual(res["trade_stats"]["wins"], 1)
        self.assertEqual(res["trade_stats"]["losses"], 1)
        self.assertAlmostEqual(res["trade_stats"]["avg_loser_mfe_pct"], 0.8, places=2)

    def test_audit_live_spot_checks_usdt_bnb_holdings_perms_and_oco(self):
        cfg = make_cfg(
            TRADING_MARKET="spot",
            USE_TESTNET=False,
            API_KEY="live_key_1234567890",
            MIN_BNB_FEE_RESERVE_USDT=1.0,
            POSITIONS_FILE="positions.json",
            TRADE_LOG_FILE="trade_log.json",
            LOSS_STATE_FILE="loss_state.json",
            SCANNER_STATE_FILE="scanner_state.json",
        )
        with open(os.path.join(self.tmp, "positions.json"), "w", encoding="utf-8") as f:
            json.dump({
                "SOLUSDT": {
                    "entry_price": 100.0,
                    "quantity": 1.0,
                    "stop_loss": 95.0,
                    "take_profit": 115.0,
                    "side": "LONG",
                    "details": {"oco_order_list_id": 901},
                }
            }, f)

        # Case A: Healthy live Spot account (perm enabled, BNB OK, SOL held, OCO 901 open)
        conn, fc, _ = make_spot_connector(USE_TESTNET=False)
        fc.balances = [
            {"asset": "USDT", "free": "45.50", "locked": "4.50"},
            {"asset": "SOL", "free": "0.0", "locked": "1.0"},
            {"asset": "BNB", "free": "0.005", "locked": "0.0"},
        ]
        fc.get_account_api_permissions = lambda: {"enableSpotAndMarginTrading": True, "enableWithdrawals": False}
        fc.get_open_oco_orders = lambda: [{"orderListId": 901, "symbol": "SOLUSDT"}]

        with patch.object(audit_mod, "cfg", cfg), patch("exchange.create_connector", return_value=conn):
            res_ok = audit_mod.run_audit(base_dir=self.tmp, check_live=True)

        self.assertTrue(res_ok["ok"], f"Expected ok=True, got issues={res_ok['issues']}")
        self.assertAlmostEqual(res_ok["live"]["usdt_free"], 45.50, places=2)
        self.assertAlmostEqual(res_ok["live"]["usdt_locked"], 4.50, places=2)
        self.assertTrue(res_ok["live"]["spot_trading_enabled"])
        self.assertEqual(res_ok["live"]["open_oco_count"], 1)
        self.assertTrue(any("Live Spot OCO verified OPEN" in p for p in res_ok["passes"]))
        self.assertTrue(any("Spot BNB fee reserve OK" in p for p in res_ok["passes"]))

        # Case B: Read-only key, 0 BNB, ghost SOL holding, untracked ETH holding, missing live OCO!
        fc.balances = [
            {"asset": "USDT", "free": "45.50", "locked": "0.0"},
            {"asset": "SOL", "free": "0.0", "locked": "0.0"},
            {"asset": "ETH", "free": "0.05", "locked": "0.0"},
            {"asset": "BNB", "free": "0.0", "locked": "0.0"},
        ]
        fc.price_map["ETHUSDT"] = 2000.0
        fc.get_account_api_permissions = lambda: {"enableSpotAndMarginTrading": False, "enableWithdrawals": True}
        fc.get_open_oco_orders = lambda: []
        conn.invalidate_balance_cache()

        with patch.object(audit_mod, "cfg", cfg), patch("exchange.create_connector", return_value=conn):
            res_bad = audit_mod.run_audit(base_dir=self.tmp, check_live=True)

        self.assertFalse(res_bad["ok"])
        self.assertTrue(any("enableSpotAndMarginTrading=False" in i for i in res_bad["issues"]))
        self.assertTrue(any("SPOT HOLDING MISMATCH" in i for i in res_bad["issues"]))
        self.assertTrue(any("MISSING LIVE SPOT OCO" in i for i in res_bad["issues"]))
        self.assertTrue(any("ZERO_BNB" in w for w in res_bad["warnings"]))
        self.assertTrue(any("UNTRACKED SPOT HOLDING" in w for w in res_bad["warnings"]))

    def test_check_perms_sets_clock_offset_and_fails_loudly_on_readonly_key(self):
        cfg_live = make_cfg(
            TRADING_MARKET="spot",
            USE_TESTNET=False,
            API_KEY="abcdefgh12345678",
            API_SECRET="secret1234567890",
            MIN_BNB_FEE_RESERVE_USDT=1.0,
        )

        # Case 1: Read-Only key (acct['canTrade']=True, api_perms['enableSpotAndMarginTrading']=False) -> MUST exit(1)!
        fc_ro = SpotMockClient()
        fc_ro.server_time_offset = 4200
        fc_ro.get_account_api_permissions = lambda: {
            "enableSpotAndMarginTrading": False,
            "enableWithdrawals": False,
            "ipRestrict": True,
        }
        buf_ro = io.StringIO()
        with patch.object(perms_mod, "cfg", cfg_live), \
             patch.object(perms_mod, "Client", return_value=fc_ro), \
             redirect_stdout(buf_ro):
            with self.assertRaises(SystemExit) as cm:
                perms_mod.main()

        out_ro = buf_ro.getvalue()
        self.assertEqual(cm.exception.code, 1)
        self.assertGreater(abs(fc_ro.timestamp_offset), 3000, "timestamp_offset must be synced from serverTime")
        self.assertIn("[FAIL]", out_ro)
        self.assertNotIn("[SUCCESS]", out_ro)
        self.assertIn("enableSpotAndMarginTrading=False", out_ro)

        # Case 2: Authorized Live Spot key -> prints [SUCCESS] and returns normally
        fc_ok = SpotMockClient()
        fc_ok.server_time_offset = -2500
        fc_ok.get_account_api_permissions = lambda: {
            "enableSpotAndMarginTrading": True,
            "enableWithdrawals": False,
            "ipRestrict": True,
        }
        buf_ok = io.StringIO()
        with patch.object(perms_mod, "cfg", cfg_live), \
             patch.object(perms_mod, "Client", return_value=fc_ok), \
             redirect_stdout(buf_ok):
            perms_mod.main()

        out_ok = buf_ok.getvalue()
        self.assertGreater(abs(fc_ok.timestamp_offset), 1500)
        self.assertIn("[SUCCESS]", out_ok)

        # Case 3: Spot Testnet skips /sapi get_account_api_permissions and skips BNB warning
        cfg_tn = make_cfg(
            TRADING_MARKET="spot",
            USE_TESTNET=True,
            API_KEY="tnkey1234567890",
            API_SECRET="tnsec1234567890",
        )
        fc_tn = SpotMockClient()
        fc_tn.balances = [{"asset": "USDT", "free": "1000.0", "locked": "0.0"}]
        fc_tn.get_account_api_permissions = lambda: (_ for _ in ()).throw(AssertionError("must not call /sapi on Testnet"))
        buf_tn = io.StringIO()
        with patch.object(perms_mod, "cfg", cfg_tn), \
             patch.object(perms_mod, "Client", return_value=fc_tn), \
             redirect_stdout(buf_tn):
            perms_mod.main()

        out_tn = buf_tn.getvalue()
        self.assertIn("[SUCCESS]", out_tn)
        self.assertNotIn("ZERO BNB BALANCE", out_tn)


if __name__ == "__main__":
    unittest.main()
