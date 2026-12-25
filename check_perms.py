"""
check_perms.py — Binance API Key & Permissions Diagnostic Tool
==============================================================
Validates:
  1. API Key & Secret configuration
  2. Server connectivity & time synchronization
  3. Spot trading permissions
  4. Current USDT & Crypto balances
"""

import sys
import time
import subprocess
import logging
from binance.client import Client
from binance.exceptions import BinanceAPIException
import config as cfg

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("PermissionsCheck")

def main():
    print("=" * 60)
    print("      BINANCE API KEY & PERMISSIONS DIAGNOSTIC")
    print("=" * 60)

    is_futures = str(getattr(cfg, 'TRADING_MARKET', 'spot') or 'spot').lower() == 'futures'
    is_testnet = getattr(cfg, 'USE_TESTNET', False)
    if is_futures:
        mode = "FUTURES TESTNET (USD-M)" if is_testnet else f"LIVE USD-M FUTURES ({getattr(cfg, 'FUTURES_LEVERAGE', 2)}x {getattr(cfg, 'FUTURES_MARGIN_TYPE', 'ISOLATED')})"
    else:
        mode = "SPOT TESTNET" if is_testnet else "LIVE SPOT"
    try:
        git_rev = subprocess.check_output(['git', 'log', '-n', '1', '--oneline'], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        git_rev = "unknown"
    max_t = float(getattr(cfg, 'MAX_TRADE_USDT', 20.0) or 0.0)
    size_desc = f"${max_t:.2f} USDT" if max_t > 0 else f"AUTO-COMPOUND ({getattr(cfg, 'SCANNER_TRADE_PCT', 99)}%)"
    rbs_on = getattr(cfg, 'USE_RISK_BASED_SIZING', False)
    lm_on = getattr(cfg, 'USE_LIMIT_MAKER_ENTRY', False)
    print(f"[*] Git Version        : {git_rev}")
    print(f"[*] Target Environment : {mode}")
    print("\n--- Active Trading & Risk Settings (.env + config.py) ---")
    print(f"  TRADING_MARKET       : {getattr(cfg, 'TRADING_MARKET', 'spot').upper()}")
    if is_futures:
        print(f"  FUTURES_LEVERAGE     : {getattr(cfg, 'FUTURES_LEVERAGE', 2)}x ({getattr(cfg, 'FUTURES_MARGIN_TYPE', 'ISOLATED')})")
        print(f"  FUTURES_DIRECTION    : {getattr(cfg, 'FUTURES_DIRECTION', 'both')} (Short min vol: ${float(getattr(cfg, 'FUTURES_SHORT_MIN_VOLUME_USDT', 50000000)):,.0f})")
        print(f"  STATE_FILES          : {getattr(cfg, 'POSITIONS_FILE', 'positions_futures.json')} / {getattr(cfg, 'TRADE_LOG_FILE', 'trade_log_futures.json')}")
    lev_cfg = int(getattr(cfg, 'FUTURES_LEVERAGE', 2) or 2)
    fut_notional_note = f" (margin per slot -> ${max_t * lev_cfg:.2f} notional)" if (is_futures and max_t > 0) else ""
    print(f"  MAX_TRADE_USDT       : {size_desc}{fut_notional_note}")
    print(f"  USE_RISK_BASED_SIZING: {'ON (' + str(getattr(cfg, 'MAX_RISK_PER_TRADE_PCT', 2.5)) + '% max risk/trade)' if rbs_on else 'OFF'}")
    print(f"  MAX_OPEN_TRADES      : {getattr(cfg, 'MAX_OPEN_TRADES', 1)}")
    print(f"  USE_LIMIT_MAKER_ENTRY: {'ON (' + str(getattr(cfg, 'LIMIT_MAKER_WAIT_SEC', 6.0)) + 's best-bid chase -> Market)' if lm_on else 'OFF (Market only)'}")
    print(f"  MIN_SCAN_VOLUME_USDT : ${float(getattr(cfg, 'MIN_SCAN_VOLUME_USDT', 20000000)):,.0f} USDT")
    print(f"  MIN_LISTING_AGE_DAYS : {getattr(cfg, 'MIN_LISTING_AGE_DAYS', 60)} days ({'ON' if getattr(cfg, 'ENABLE_LISTING_AGE_FILTER', True) else 'OFF'})")
    print(f"  FUTURES_CONFIRMATION : {'ON (Public OI + Funding)' if getattr(cfg, 'ENABLE_FUTURES_CONFIRMATION', True) else 'OFF'}")
    print(f"  WARN_ZERO_BNB        : {'ON' if getattr(cfg, 'WARN_ZERO_BNB', True) else 'OFF'} (Min ${float(getattr(cfg, 'MIN_BNB_FEE_RESERVE_USDT', 1.0)):.2f} USDT)")
    print()

    api_key = getattr(cfg, 'API_KEY', '')
    api_secret = getattr(cfg, 'API_SECRET', '')

    if not api_key or not api_secret:
        print("[!] ERROR: API_KEY or API_SECRET is empty.")
        print("    Please set BINANCE_API_KEY and BINANCE_API_SECRET in your .env file.")
        sys.exit(1)

    print(f"[*] API Key (masked)   : {api_key[:6]}...{api_key[-4:]}")

    try:
        client = Client(api_key, api_secret, testnet=getattr(cfg, 'USE_TESTNET', False))
        if is_futures and is_testnet:
            demo_url = str(getattr(cfg, 'FUTURES_TESTNET_URL', 'https://demo-fapi.binance.com/fapi') or '').strip().rstrip('/')
            if demo_url:
                client.FUTURES_TESTNET_URL = demo_url

        if is_futures:
            f_time = client.futures_time()
            local_ms = int(time.time() * 1000)
            client.timestamp_offset = int(f_time['serverTime']) - local_ms
            print(f"[+] Futures Time Check : OK ({f_time['serverTime']} | offset={client.timestamp_offset:+d} ms)")
            f_acct = client.futures_account()
            can_trade_fut = f_acct.get('canTrade', True)
            pm = client.futures_get_position_mode()
            dual_side = bool((pm or {}).get('dualSidePosition', False))
            multi_asset = False
            try:
                ma = client.futures_get_multi_assets_mode()
                multi_asset = bool((ma or {}).get('multiAssetsMargin', False))
            except Exception:
                multi_asset = False
            mtype = str(getattr(cfg, 'FUTURES_MARGIN_TYPE', 'ISOLATED') or 'ISOLATED').upper()
            print("\n--- USD-M Futures Account Status ---")
            print(f"  Futures Trading      : {'YES' if can_trade_fut else 'NO [!] (Enable Futures in Binance API Management)'}")
            print(f"  Position Mode        : {'HEDGE MODE [!] (Switch to One-Way Mode in Binance Futures settings before starting)' if dual_side else 'ONE-WAY MODE (OK)'}")
            if mtype == 'ISOLATED' and multi_asset:
                print("  Asset Margin Mode    : MULTI-ASSETS MODE [!] (Blocks ISOLATED margin -4168! Switch to Single-Asset Mode)")
            else:
                print(f"  Asset Margin Mode    : {'MULTI-ASSETS' if multi_asset else 'SINGLE-ASSET (OK)'}")
            print(f"  Total Wallet Balance : ${float(f_acct.get('totalWalletBalance', 0) or 0):.2f} USDT")
            print(f"  Total Margin Equity  : ${float(f_acct.get('totalMarginBalance', 0) or 0):.2f} USDT")
            print(f"  Available Margin     : ${float(f_acct.get('availableBalance', 0) or 0):.2f} USDT")
            print("\n" + "=" * 60)
            if can_trade_fut:
                print("[SUCCESS] API Key is valid and authorized for USD-M Futures trading!")
            else:
                print("[FAIL] API Key connected, but FUTURES TRADING is disabled on Binance.")
                print("=" * 60)
                sys.exit(1)
            print("=" * 60)
            return

        # Check server time & apply clock offset so signed endpoints never fail with -1021
        server_time = client.get_server_time()
        local_ms = int(time.time() * 1000)
        client.timestamp_offset = int(server_time['serverTime']) - local_ms
        print(f"[+] Server Time Check  : OK ({server_time['serverTime']} | offset={client.timestamp_offset:+d} ms)")

        # Check account status & API-key trading permissions
        acct = client.get_account()
        acct_can_trade = bool(acct.get('canTrade', False))
        can_withdraw = bool(acct.get('canWithdraw', False))
        can_deposit = bool(acct.get('canDeposit', False))

        key_spot_enabled = acct_can_trade
        key_withdraw_enabled = can_withdraw
        key_perm_error = None
        if not is_testnet:
            try:
                api_perms = client.get_account_api_permissions() or {}
                if isinstance(api_perms, dict) and 'enableSpotAndMarginTrading' in api_perms:
                    key_spot_enabled = bool(api_perms.get('enableSpotAndMarginTrading', False))
                    key_withdraw_enabled = bool(api_perms.get('enableWithdrawals', False))
                else:
                    key_spot_enabled = False
                    key_perm_error = "Response missing 'enableSpotAndMarginTrading'"
            except Exception as pe:
                key_spot_enabled = False
                key_perm_error = str(pe)

        spot_authorized = bool(acct_can_trade and key_spot_enabled)

        print("\n--- Account & API Key Permissions ---")
        print(f"  Account canTrade     : {'YES' if acct_can_trade else 'NO [!]'}")
        if is_testnet:
            print("  API Key Spot Perm    : SKIPPED (Spot Testnet does not expose /sapi/v1/account/apiRestrictions)")
        elif key_perm_error:
            print(f"  API Key Spot Perm    : ERROR [!] ({key_perm_error})")
        else:
            print(f"  API Key Spot Trading : {'YES' if key_spot_enabled else 'NO [!] (Read-Only key! Enable Spot & Margin Trading in API Management)'}")
        print(f"  Withdrawals Allowed  : {'YES [!] (Disable withdrawals for safety!)' if key_withdraw_enabled else 'NO (Recommended: keep disabled for safety)'}")
        print(f"  Deposits Allowed     : {'YES' if can_deposit else 'NO'}")

        # List non-zero balances
        print("\n--- Current Account Balances ---")
        all_balances = acct.get('balances', [])
        balances = [b for b in all_balances if float(b['free']) > 0 or float(b['locked']) > 0]
        if not balances:
            print("  [i] All balances are 0.00")
        else:
            for b in balances:
                free = float(b['free'])
                locked = float(b['locked'])
                print(f"  {b['asset']:<8}: Free = {free:<12.6f} | Locked = {locked:<12.6f}")

        # Check BNB fee reserve on Live Spot only (skip misleading warning on Spot Testnet)
        print("\n--- BNB Fee Reserve Check ---")
        if is_testnet:
            print("  [i] Skipped on Spot Testnet.")
        else:
            bnb_free = 0.0
            for b in all_balances:
                if b.get('asset') == 'BNB':
                    bnb_free = float(b.get('free', 0) or 0)
                    break
            bnb_usdt = 0.0
            if bnb_free > 0:
                try:
                    bnb_px = float(client.get_symbol_ticker(symbol='BNBUSDT')['price'])
                    bnb_usdt = bnb_free * bnb_px
                except Exception:
                    bnb_usdt = 0.0
            min_bnb_usdt = float(getattr(cfg, 'MIN_BNB_FEE_RESERVE_USDT', 1.0) or 1.0)
            if bnb_free <= 0:
                print("  [WARNING] ZERO BNB BALANCE (0.00 BNB)!")
                print("            Without BNB, Binance deducts 0.10% fees from bought altcoins, creating")
                print("            unsellable LOT_SIZE dust and forfeiting the 25% BNB fee discount.")
                print("            Recommended: Keep ~$2-$5 of BNB in Spot and enable 'Use BNB to pay fees'.")
            elif 0 < bnb_usdt < min_bnb_usdt:
                print(f"  [WARNING] LOW BNB FEE RESERVE: {bnb_free:.6f} BNB (~${bnb_usdt:.2f} USDT < ${min_bnb_usdt:.2f})")
                print("            Top up BNB soon so Spot fees do not fall back to base-asset deduction.")
            else:
                val_str = f" (~${bnb_usdt:.2f} USDT)" if bnb_usdt > 0 else ""
                print(f"  [OK] BNB Fee Reserve: {bnb_free:.6f} BNB{val_str}")

        print("\n" + "=" * 60)
        if spot_authorized:
            print("[SUCCESS] API Key is valid and authorized for automated Spot trading!")
            print("=" * 60)
        else:
            if not acct_can_trade:
                print("[FAIL] Account connected, but SPOT TRADING (canTrade) is disabled on Binance.")
            elif key_perm_error:
                print(f"[FAIL] Could not verify API key Spot trading permission: {key_perm_error}")
            else:
                print("[FAIL] API Key connected, but enableSpotAndMarginTrading=False (Read-Only key)!")
                print("       Enable 'Spot & Margin Trading' in Binance API Management before running live.")
            print("=" * 60)
            sys.exit(1)

    except BinanceAPIException as e:
        print(f"\n[!] Binance API Error ({e.code}): {e.message}")
        if e.code == -2014 or e.code == -2015:
            if getattr(cfg, 'USE_TESTNET', False):
                print("    -> TESTNET MODE IS ON: Normal binance.com keys do NOT work on Testnet!")
                print("    -> Go to https://testnet.binance.vision/ -> Log in with GitHub -> Generate HMAC_SHA256 Key")
                print("    -> Put those keys in BINANCE_TESTNET_API_KEY and BINANCE_TESTNET_API_SECRET in .env")
            else:
                print("    -> Check your API key/secret, or verify your IP whitelist settings on Binance.")
    except Exception as e:
        print(f"\n[!] Connection Failed: {e}")

if __name__ == "__main__":
    main()
