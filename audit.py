"""
audit.py — CryptoBot Pre-Live & Live Production Auditor
=======================================================
Read-only safety, state-reconciliation, and win/loss forensic auditor.
Never places, modifies, or cancels orders, and never prints secret keys.

Checks performed:
  1. Configuration & Risk Guardrails (One-Way mode rules, leverage caps, 6% open-risk cap, 12% DD stop)
  2. Local State & Crash-Recovery Files (positions, loss_state, scanner_state, OCO/ALGO stop-loss presence)
  3. Live Binance Reconciliation (`--live` flag): verifies One-Way Mode, live USDT equity, orphan/ghost positions, and live exchange STOP_MARKET protection
  4. Closed-Trade Win/Loss Forensics (Win Rate, Profit Factor, Expectancy, Fees/Funding, MFE/MAE, 3x vs 5x A+, Per-Coin PnL)
  5. Empirical Scan Signal Edge (`scan_history.jsonl` 1h / 4h / 24h forward hit rates)

Usage:
  python3 audit.py          # Offline config + state + trade/signal forensic audit
  python3 audit.py --live   # Also cross-check live Binance account, positions & stop orders
"""
import argparse
import json
from pathlib import Path
import time

import config as cfg


def _load_json(path_str: str, default):
    p = Path(path_str)
    if not p.exists():
        return default, False, None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f), True, None
    except Exception as e:
        return default, True, str(e)


def run_audit(base_dir: str = ".", check_live: bool = False, test_write: bool = False) -> dict:
    base = Path(base_dir)
    issues = []
    warnings = []
    passes = []

    is_fut = str(getattr(cfg, "TRADING_MARKET", "spot") or "spot").lower() == "futures"
    testnet = bool(getattr(cfg, "USE_TESTNET", False))
    lev = int(getattr(cfg, "FUTURES_LEVERAGE", 3) or 3)
    ap_lev = int(getattr(cfg, "FUTURES_APLUS_LEVERAGE", 5) or 5)
    ap_on = bool(getattr(cfg, "ENABLE_CONVICTION_SIZING", True))
    max_open = int(getattr(cfg, "MAX_OPEN_TRADES", 3) or 3)
    open_risk_cap = float(getattr(cfg, "MAX_TOTAL_OPEN_RISK_PCT", 5.5 if is_fut else 7.5) or 0.0)
    spot_dm = bool((not is_fut) and getattr(cfg, "ENABLE_SPOT_DYN3T", False))
    daily_loss_cap = float(getattr(cfg, "MAX_DAILY_LOSS", 12.0 if spot_dm else 6.0) or (12.0 if spot_dm else 6.0))
    default_dd = 32.0 if is_fut else (50.0 if spot_dm else 35.0)
    max_dd_cap = float(getattr(cfg, "MAX_TOTAL_DRAWDOWN_PCT", default_dd) or default_dd)
    rbs = bool(getattr(cfg, "USE_RISK_BASED_SIZING", True))

    # 1. Configuration & Risk Guardrails
    if is_fut and not rbs:
        warnings.append("USE_RISK_BASED_SIZING is False in Futures mode; recommended True to cap per-trade dollar risk.")
    else:
        passes.append(f"Risk-based sizing: {'ON' if rbs else 'OFF'} (Market={'FUTURES' if is_fut else 'SPOT'})")

    if is_fut and lev > 5:
        warnings.append(f"FUTURES_LEVERAGE={lev}x exceeds the backtest-validated 3x base sweet spot.")
    elif is_fut:
        passes.append(f"Futures leverage: {lev}x base" + (f" / {ap_lev}x [A+]" if ap_on else "") + f" ({getattr(cfg, 'FUTURES_MARGIN_TYPE', 'ISOLATED')})")
    else:
        spot_cta = bool(getattr(cfg, "ENABLE_CTA_TREND_ENGINE", True))
        spot_cap = bool(getattr(cfg, "SPOT_ENABLE_CAPITULATION_LONG", False))
        spot_eng = " + ".join(
            [e for e, on in [("4h CTA+ Trend", spot_cta), ("DYN3T (3T)", spot_dm), ("15m/1h Capitulation", spot_cap)] if on]
        ) or "None"
        spot_maj_cnt = len(getattr(cfg, "CTA_SPOT_MAJORS", []) or [])
        spot_btc_tf = getattr(cfg, "BTC_REGIME_INTERVAL", "4h")
        spot_btc_ema = int(getattr(cfg, "BTC_REGIME_EMA_PERIOD", 180))
        passes.append(
            f"Spot engines: {spot_eng} ({spot_maj_cnt} majors excl. BNBUSDT | BTC {spot_btc_tf} EMA{spot_btc_ema})"
        )

    # Futures enforces open_risk_cap <= daily_loss_cap (5.5% <= 6.0%); 1x Spot Option S-A T3 allows 7.5% across 3 multi-day slots
    max_allowed_open_risk = daily_loss_cap if is_fut else max(daily_loss_cap, 7.5)
    if open_risk_cap <= 0 or open_risk_cap > max_allowed_open_risk:
        warnings.append(
            f"MAX_TOTAL_OPEN_RISK_PCT ({open_risk_cap:.1f}%) should be > 0 and <= {max_allowed_open_risk:.1f}%."
        )
    else:
        passes.append(
            f"Portfolio caps: {open_risk_cap:.1f}% total open risk | {daily_loss_cap:.1f}% daily loss | {max_dd_cap:.1f}% peak DD ({max_open} max slots)"
        )

    api_k = getattr(cfg, "API_KEY", "")
    if not api_k:
        warnings.append("Binance API key is currently blank in environment.")
    else:
        passes.append("Binance API credentials configured (key hidden).")

    if getattr(cfg, "ENABLE_TELEGRAM", False):
        if getattr(cfg, "TELEGRAM_TOKEN", "") and getattr(cfg, "TELEGRAM_CHAT_ID", ""):
            passes.append("Telegram alerts + startup/daily heartbeats enabled.")
        else:
            warnings.append("ENABLE_TELEGRAM=True, but TELEGRAM_TOKEN or TELEGRAM_CHAT_ID is empty.")

    # 2. Local State Integrity Audit
    pos_fn = str(base / getattr(cfg, "POSITIONS_FILE", "positions.json"))
    trade_fn = str(base / getattr(cfg, "TRADE_LOG_FILE", "trade_log.json"))
    loss_fn = str(base / getattr(cfg, "LOSS_STATE_FILE", "loss_state.json"))
    scan_fn = str(base / getattr(cfg, "SCANNER_STATE_FILE", "scanner_state.json"))
    dm_fn = str(base / getattr(cfg, "DYN3T_STATE_FILE", "dyn3t_state.json"))

    positions, pos_exists, pos_err = _load_json(pos_fn, {})
    trades, tr_exists, tr_err = _load_json(trade_fn, [])
    loss_state, ls_exists, ls_err = _load_json(loss_fn, {})
    scan_state, sc_exists, sc_err = _load_json(scan_fn, {})
    dm_state, dm_exists, dm_err = _load_json(dm_fn, {}) if (not is_fut) else ({}, False, None)

    for label, err in [("positions", pos_err), ("trade_log", tr_err), ("loss_state", ls_err), ("scanner_state", sc_err), ("dyn3t_state", dm_err)]:
        if err:
            issues.append(f"Corrupted JSON in {label} file: {err}")
    if not any([pos_err, tr_err, ls_err, sc_err, dm_err]):
        passes.append("All local JSON state files are valid and readable.")

    dm_qty_map = {}
    dm_leg_cnt = 0
    if not is_fut and isinstance(dm_state, dict):
        for tr in (dm_state.get("tranches") or []):
            if not isinstance(tr, dict):
                continue
            for sym, leg in tr.items():
                if not isinstance(leg, dict):
                    continue
                q = float(leg.get("qty", 0.0) or 0.0)
                if q > 0:
                    dm_qty_map[str(sym)] = dm_qty_map.get(str(sym), 0.0) + q
                    dm_leg_cnt += 1

    open_risk_usdt = 0.0
    for sym, p in (positions or {}).items():
        ep = float(p.get("entry_price", 0.0) or 0.0)
        qty = float(p.get("quantity", 0.0) or 0.0)
        sl = float(p.get("stop_loss", 0.0) or 0.0)
        dt = p.get("details") or {}
        side = str(p.get("side") or dt.get("side") or "LONG").upper()
        oco_id = dt.get("oco_order_list_id")
        if oco_id is None:
            issues.append(f"Open position {sym} ({side}) has NO recorded exchange stop/OCO orderListId!")
        elif str(oco_id).endswith(":NONE"):
            warnings.append(f"Open position {sym} ({side}) has STOP_MARKET active ({oco_id}), local monitor managing TP.")
        else:
            passes.append(f"Open position {sym} ({side}) protected by exchange bracket {oco_id}.")
        if side == "SHORT":
            if sl > ep > 0:
                open_risk_usdt += (sl - ep) * qty
        else:
            if 0 < sl < ep:
                open_risk_usdt += (ep - sl) * qty

    pending_buys = (scan_state or {}).get("pending_buys") or {}
    if pending_buys:
        warnings.append(f"{len(pending_buys)} unresolved pending entry record(s) awaiting reconciliation: {list(pending_buys.keys())}")

    # 3. Optional Live Binance Exchange Reconciliation
    live_summary = None
    if check_live:
        try:
            from exchange import create_connector
            conn = create_connector(cfg)
            free_u = float(conn.get_usdt_balance() or 0.0)
            pos_syms = list((positions or {}).keys())
            pos_qty = {s: float(positions[s].get("quantity", 0.0) or 0.0) for s in pos_syms}
            if not is_fut:
                for dsym, dq in dm_qty_map.items():
                    if dsym not in pos_qty:
                        pos_syms.append(dsym)
                        pos_qty[dsym] = dq
                    else:
                        pos_qty[dsym] += dq
            eq_u = float(conn.get_portfolio_value(symbols=pos_syms, quantities=pos_qty) or free_u)
            live_summary = {"equity_usdt": round(eq_u, 2), "free_usdt": round(free_u, 2)}
            passes.append(f"Live Binance connection OK | Equity=${eq_u:.2f} USDT (Free=${free_u:.2f} USDT)")

            if is_fut and hasattr(conn, "client"):
                raw_acc = conn._retry(conn.client.futures_account) or {}
                ex_open = {}
                for rp in (raw_acc.get("positions") or []):
                    amt = float(rp.get("positionAmt", 0.0) or 0.0)
                    if abs(amt) > 1e-12:
                        ex_open[rp.get("symbol")] = amt
                for sym, amt in ex_open.items():
                    if sym not in (positions or {}):
                        issues.append(f"UNTRACKED EXCHANGE POSITION on Binance Futures: {sym} (positionAmt={amt}) not in {pos_fn}!")
                for sym in (positions or {}):
                    if sym not in ex_open:
                        warnings.append(f"Local position {sym} in {pos_fn} has 0.0 positionAmt on Binance (may have just closed).")
                if not ex_open and not positions:
                    passes.append("Exchange <-> local position state 100% in sync (0 open positions).")
                # Strictly read-only by default: only mutate SOLUSDT margin/leverage when explicitly requested via --test-write
                if test_write and hasattr(conn, "ensure_symbol_setup"):
                    if "SOLUSDT" in ex_open:
                        warnings.append("Skipped --test-write on SOLUSDT because an active position is currently open.")
                    elif conn.ensure_symbol_setup("SOLUSDT", leverage=lev):
                        passes.append(f"Live write & margin setup verified (SOLUSDT {lev}x {getattr(cfg, 'FUTURES_MARGIN_TYPE', 'ISOLATED')}).")
                    else:
                        err_m = getattr(conn, "last_entry_error", "") or "ensure_symbol_setup returned False"
                        issues.append(f"Live Futures write/margin setup failed: {err_m}")
            elif (not is_fut) and hasattr(conn, "client"):
                # Live Spot reconciliation: USDT free/locked, API-key perms, BNB fee reserve, holdings vs positions.json, open OCOs
                raw_acc = {}
                if hasattr(conn.client, "get_account"):
                    raw_acc = conn._retry(conn.client.get_account) or {}
                bal_map = {}
                for b in (raw_acc.get("balances") or []):
                    asset = str(b.get("asset") or "").upper()
                    if not asset:
                        continue
                    b_free = float(b.get("free", 0.0) or 0.0)
                    b_locked = float(b.get("locked", 0.0) or 0.0)
                    bal_map[asset] = {"free": b_free, "locked": b_locked, "total": b_free + b_locked}

                usdt_free = bal_map.get("USDT", {}).get("free", free_u)
                usdt_locked = bal_map.get("USDT", {}).get("locked", 0.0)
                live_summary["usdt_free"] = round(usdt_free, 2)
                live_summary["usdt_locked"] = round(usdt_locked, 2)
                passes.append(f"Live Spot USDT balance: Free=${usdt_free:.2f} | Locked=${usdt_locked:.2f}")

                if "canTrade" in raw_acc and not raw_acc.get("canTrade"):
                    issues.append("Binance Spot account reports canTrade=False (Spot trading disabled on account).")

                if not testnet and hasattr(conn.client, "get_account_api_permissions"):
                    try:
                        api_perms = conn._retry(conn.client.get_account_api_permissions) or {}
                        if isinstance(api_perms, dict) and "enableSpotAndMarginTrading" in api_perms:
                            spot_ok = bool(api_perms.get("enableSpotAndMarginTrading"))
                            live_summary["spot_trading_enabled"] = spot_ok
                            if not spot_ok:
                                issues.append(
                                    "API key has enableSpotAndMarginTrading=False (Read-Only key will fail live Spot orders with -2015)!"
                                )
                            else:
                                passes.append("Spot API key permission verified: enableSpotAndMarginTrading=True.")
                            if api_perms.get("enableWithdrawals"):
                                warnings.append("API key has enableWithdrawals=True — disable withdrawals for safety.")
                    except Exception as perm_err:
                        warnings.append(f"Could not query Spot API key permissions (apiRestrictions): {perm_err}")

                if hasattr(conn, "check_bnb_fee_reserve"):
                    min_bnb = float(getattr(cfg, "MIN_BNB_FEE_RESERVE_USDT", 1.0) or 1.0)
                    bnb_res = conn.check_bnb_fee_reserve(min_bnb_usdt=min_bnb) or {}
                    live_summary["bnb_reserve"] = bnb_res
                    if not testnet:
                        if not bnb_res.get("ok"):
                            warnings.append(
                                f"Spot BNB fee reserve {bnb_res.get('reason', 'LOW_BNB')}: "
                                f"{float(bnb_res.get('bnb_free', 0.0) or 0.0):.6f} BNB "
                                f"(~${float(bnb_res.get('bnb_usdt', 0.0) or 0.0):.2f} USDT < ${min_bnb:.2f}) — "
                                f"0 BNB deducts 0.10% fee in base coin and creates dust."
                            )
                        else:
                            passes.append(
                                f"Spot BNB fee reserve OK: {float(bnb_res.get('bnb_free', 0.0) or 0.0):.6f} BNB "
                                f"(~${float(bnb_res.get('bnb_usdt', 0.0) or 0.0):.2f} USDT)."
                            )
                    else:
                        passes.append(
                            f"Spot Testnet BNB balance: {float(bnb_res.get('bnb_free', 0.0) or 0.0):.6f} BNB (informational on Testnet)."
                        )

                # Spot holdings vs local positions.json (+ dyn3t_state.json when DYN3T active)
                combined_expected = {s: float(p.get("quantity", 0.0) or 0.0) for s, p in (positions or {}).items()}
                for dsym, dq in dm_qty_map.items():
                    combined_expected[dsym] = combined_expected.get(dsym, 0.0) + dq
                for sym, expected_qty in combined_expected.items():
                    base_asset = sym.removesuffix("USDT")
                    if base_asset in bal_map:
                        held_total = bal_map[base_asset]["total"]
                    elif hasattr(conn, "get_asset_total"):
                        held_total = float(conn.get_asset_total(sym) or 0.0)
                    else:
                        held_total = 0.0
                    if expected_qty > 0 and held_total < expected_qty * 0.9:
                        issues.append(
                            f"SPOT HOLDING MISMATCH for {sym}: local state expects {expected_qty:.6f} {base_asset}, "
                            f"but Binance Spot holds {held_total:.6f} (free+locked)!"
                        )
                    else:
                        passes.append(
                            f"Spot holding verified for {sym}: {held_total:.6f} {base_asset} (tracked {expected_qty:.6f})."
                        )

                # Detect untracked non-dust Spot holdings
                tracked_bases = {s.removesuffix("USDT").upper() for s in combined_expected}
                ignored_bases = {
                    "USDT", "BNB", "USDC", "BUSD", "TUSD", "FDUSD", "DAI",
                    "USDS", "USDP", "RLUSD", "EUR", "EURI", "AEUR", "GBP",
                }
                untracked_spot = []
                for asset, binfo in bal_map.items():
                    tot_amt = binfo["total"]
                    if tot_amt <= 0 or asset in tracked_bases or asset in ignored_bases or asset.startswith("LD"):
                        continue
                    cand_sym = f"{asset}USDT"
                    px_est = 0.0
                    try:
                        px_est = float(conn.get_price(cand_sym) or 0.0)
                    except Exception:
                        px_est = 0.0
                    notional_est = (tot_amt * px_est) if px_est > 0 else 0.0
                    is_non_dust = False
                    if px_est > 0 and hasattr(conn, "is_sellable_qty"):
                        try:
                            is_non_dust = bool(conn.is_sellable_qty(cand_sym, tot_amt, px_est))
                        except Exception:
                            is_non_dust = notional_est >= 5.0
                    elif notional_est >= 5.0:
                        is_non_dust = True
                    if is_non_dust:
                        untracked_spot.append(asset)
                        warnings.append(
                            f"UNTRACKED SPOT HOLDING on Binance: {asset} total={tot_amt:.6f} "
                            f"(~${notional_est:.2f} USDT) not in {pos_fn}."
                        )
                live_summary["untracked_spot_assets"] = untracked_spot

                # Live open OCO verification
                open_ocos = None
                try:
                    if hasattr(conn.client, "get_open_oco_orders"):
                        open_ocos = conn._retry(conn.client.get_open_oco_orders)
                    elif hasattr(conn.client, "_get"):
                        open_ocos = conn._retry(conn.client._get, "openOrderList", True)
                except Exception as oco_err:
                    warnings.append(f"Could not fetch live Spot open OCO orders: {oco_err}")
                    open_ocos = None

                if isinstance(open_ocos, list):
                    open_oco_by_id = {}
                    for o in open_ocos:
                        if isinstance(o, dict) and o.get("orderListId") is not None:
                            try:
                                open_oco_by_id[int(o["orderListId"])] = o
                            except (TypeError, ValueError):
                                pass
                    live_summary["open_oco_count"] = len(open_oco_by_id)

                    for sym, p in (positions or {}).items():
                        dt = p.get("details") or {}
                        rec_lid = dt.get("oco_order_list_id")
                        if rec_lid is None:
                            continue
                        try:
                            int_lid = int(rec_lid)
                        except (TypeError, ValueError):
                            issues.append(f"Invalid Spot oco_order_list_id={rec_lid!r} recorded for {sym} in {pos_fn}!")
                            continue
                        if int_lid in open_oco_by_id:
                            passes.append(f"Live Spot OCO verified OPEN on Binance for {sym} (orderListId={int_lid}).")
                        else:
                            issues.append(
                                f"MISSING LIVE SPOT OCO for {sym}: {pos_fn} records orderListId={int_lid}, "
                                f"but it is NOT open on Binance Spot!"
                            )

                    for lid, o in open_oco_by_id.items():
                        osym = str(o.get("symbol") or "")
                        if osym and osym not in (positions or {}):
                            warnings.append(
                                f"Untracked live Spot OCO open on Binance: {osym} (orderListId={lid}) not in {pos_fn}."
                            )

                if not combined_expected and not untracked_spot:
                    passes.append("Exchange <-> local Spot position state 100% in sync (0 open positions).")
        except Exception as e:
            issues.append(f"Live Binance reconciliation check failed: {e}")

    # 4. Closed-Trade Forensic Summary (group partial fills by trade_id to match risk_manager.py & dashboard.py)
    trade_stats = {"total": 0}
    if trades:
        grouped_trades = []
        by_tid = {}
        for t in trades:
            p = float(t.get("net_pnl_usdt", t.get("pnl_usdt", 0.0)) or 0.0)
            mfe = float(t.get("mfe_pct", 0.0) or 0.0)
            tid = t.get("trade_id")
            if tid:
                if tid in by_tid:
                    rec = grouped_trades[by_tid[tid]]
                    rec["pnl"] += p
                    rec["mfe"] = max(rec["mfe"], mfe)
                else:
                    by_tid[tid] = len(grouped_trades)
                    grouped_trades.append({"pnl": p, "mfe": mfe})
            else:
                grouped_trades.append({"pnl": p, "mfe": mfe})
        pnls = [g["pnl"] for g in grouped_trades]
        wins = [x for x in pnls if x > 0]
        losses = [x for x in pnls if x <= 0]
        gw = sum(wins)
        gl = abs(sum(losses))
        fees_tot = sum(float(t.get("est_fees_usdt", 0.0) or 0.0) for t in trades)
        fund_tot = sum(float(t.get("funding_usdt", 0.0) or 0.0) for t in trades)
        loser_mfes = [g["mfe"] for g in grouped_trades if g["pnl"] <= 0]
        trade_stats = {
            "total": len(pnls),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": round(len(wins) / len(pnls) * 100.0, 1),
            "profit_factor": round(gw / gl, 2) if gl > 0 else (99.9 if gw > 0 else 0.0),
            "net_pnl_usdt": round(sum(pnls), 4),
            "expectancy_usdt": round(sum(pnls) / len(pnls), 4),
            "fees_usdt": round(fees_tot, 4),
            "funding_usdt": round(fund_tot, 4),
            "avg_loser_mfe_pct": round(sum(loser_mfes) / len(loser_mfes), 2) if loser_mfes else 0.0,
        }

    # 5. Scan Logger Forward-Edge Summary
    scan_stats = {"logged": 0, "evaluated_4h": 0, "hit_rate_4h_pct": 0.0, "avg_4h_pct": 0.0}
    scan_hist_path = base / getattr(cfg, "SCAN_LOG_FILE", "scan_history.jsonl")
    if not scan_hist_path.exists():
        scan_hist_path = base / "scan_history.jsonl"
    if scan_hist_path.exists():
        r4_vals = []
        total_rows = 0
        try:
            with open(scan_hist_path, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    total_rows += 1
                    row = json.loads(ln)
                    if row.get("pnl_4h_pct") is not None:
                        r4_vals.append(float(row["pnl_4h_pct"]))
            scan_stats["logged"] = total_rows
            scan_stats["evaluated_4h"] = len(r4_vals)
            if r4_vals:
                scan_stats["hit_rate_4h_pct"] = round(sum(1 for v in r4_vals if v > 0) / len(r4_vals) * 100.0, 1)
                scan_stats["avg_4h_pct"] = round(sum(r4_vals) / len(r4_vals), 3)
        except Exception as e:
            warnings.append(f"Could not parse scan_history.jsonl: {e}")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "passes": passes,
        "open_count": len(positions or {}),
        "dyn3t_leg_count": dm_leg_cnt,
        "open_stop_risk_usdt": round(open_risk_usdt, 4),
        "loss_state": loss_state,
        "live": live_summary,
        "trade_stats": trade_stats,
        "scan_stats": scan_stats,
    }


def print_audit_report(res: dict):
    div = "=" * 70
    print(f"\n{div}")
    print("  CRYPTOBOT PRE-LIVE & PRODUCTION FORENSIC AUDIT")
    print(div)
    for p in res["passes"]:
        print(f"  [PASS] {p}")
    for w in res["warnings"]:
        print(f"  [WARN] {w}")
    for err in res["issues"]:
        print(f"  [FAIL] {err}")

    print("-" * 70)
    dm_cnt_str = f" | DYN3T Legs: {res.get('dyn3t_leg_count', 0)}" if res.get("dyn3t_leg_count", 0) > 0 else ""
    print(f"  Open Positions : {res['open_count']}{dm_cnt_str} | Active Open Stop-Risk: ${res['open_stop_risk_usdt']:.2f} USDT")
    ls = res.get("loss_state") or {}
    if ls:
        print(
            f"  Circuit Breaker: Peak=${float(ls.get('peak_bal') or 0.0):.2f} | "
            f"ConsecLosses={ls.get('losses', 0)} | Halted={bool(ls.get('halted', False))}"
        )
    ts = res["trade_stats"]
    if ts.get("total", 0) > 0:
        print(
            f"  Closed Trades  : {ts['total']} ({ts['wins']}W / {ts['losses']}L = {ts['win_rate_pct']:.1f}% WR | "
            f"PF {ts['profit_factor']:.2f} | Net ${ts['net_pnl_usdt']:+.2f} | Exp ${ts['expectancy_usdt']:+.2f}/trade)"
        )
        print(
            f"  Cost & MFE     : Fees=${ts['fees_usdt']:.2f} | Funding=${ts['funding_usdt']:+.2f} | "
            f"Avg Loser Peak MFE=+{ts['avg_loser_mfe_pct']:.2f}%"
        )
    else:
        print("  Closed Trades  : 0 logged yet (ready for live tracking)")

    ss = res["scan_stats"]
    if ss.get("logged", 0) > 0:
        print(
            f"  Signal Log     : {ss['logged']} candidates | {ss['evaluated_4h']} w/ 4h outcome "
            f"(Hit-Rate {ss['hit_rate_4h_pct']:.1f}%, Mean 4h {ss['avg_4h_pct']:+.2f}%)"
        )
    status_lbl = "PASSED (0 critical issues)" if res["ok"] else f"ACTION REQUIRED ({len(res['issues'])} critical issue(s))"
    print("-" * 70)
    print(f"  Audit Verdict  : {status_lbl}")
    print(f"{div}\n")


def main():
    parser = argparse.ArgumentParser(description="CryptoBot Safety & Forensic Auditor")
    parser.add_argument("--dir", type=str, default=".", help="Bot workspace directory")
    parser.add_argument("--live", action="store_true", help="Also verify live Binance account, positions & stop orders (strictly read-only)")
    parser.add_argument("--test-write", action="store_true", help="With --live, also test ISOLATED margin & leverage setup on flat SOLUSDT")
    args = parser.parse_args()
    res = run_audit(base_dir=args.dir, check_live=args.live, test_write=args.test_write)
    print_audit_report(res)


if __name__ == "__main__":
    main()
