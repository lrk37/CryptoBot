# CryptoBot — Automated Binance Spot & USDⓈ-M Futures Trading Engine

[![CI](https://github.com/lrk37/CryptoBot/actions/workflows/ci.yml/badge.svg)](https://github.com/lrk37/CryptoBot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/Unit%20Tests-99%20Passing-2ea44f)
![License](https://img.shields.io/badge/Custody-Non--Custodial%20%2F%20Self--Hosted-blue)

A production-hardened, non-custodial **Binance Spot (`1x`) & USDⓈ-M Perpetual Futures (`3x` / `5x` Isolated)** systematic trading engine written in Python. Built with strict closed-candle evaluation, exchange-side protective brackets, idempotent crash-recovery order handling, post-only maker execution, automated Telegram reporting with dark-mode chart snapshots, a read-only web dashboard, and a **6-year (`2021–2026`) out-of-sample backtesting lab** across 26 liquid perpetual majors.

> **Disclaimer:** This repository is software engineering and quantitative research code, not financial advice or a promise of profits. Trading leveraged derivatives carries substantial risk of loss. Always test on Testnet/Demo first and keep custody of your own API keys (withdrawals disabled + IP-restricted).

---

## 1. System Architecture (Upgrade C — Live Defaults)

```mermaid
flowchart TD
    A["Every 5 Min: Candle-Aligned Scan\n(26 Liquid USD-M Majors Pinned)"] --> B["Macro BTC Regime Gate\n(Closed 4h BTC vs EMA180, Fail-Closed)"]
    B --> C["Engine 1: 4h Multi-Speed CTA Trend\n• 3-Speed EWMA Forecast (12/48, 24/96, 48/192)\n• 20d Donchian Breakout/Breakdown\n• Free 4h Taker-Buy Flow Confirm (tb_base/vol)\n• Ranked by 30d Relative Strength vs BTC"]
    B --> D["Engine 2: 1h Funding-Squeeze LONG\n• Finalized Settled /fapi/v1/fundingRate\n  (4h/8h interval normalized, no live-tick noise)\n• Close <= Lower BB(20,2) & RSI <= 32\n• 24h OI <= +5% Guard (blocks crowded buildup)\n• Hard ATR <= 2.5% & SL >= 1.8x ATR Checks"]
    C --> E["Risk-Based Sizing & Safety Layer\n• 3 Slots | 1.8% CTA / 2.5% [A+] / 1.5% FS Risk\n• 5.5% Aggregate Open Stop-Risk Cap\n• Fee/Slippage Buffer + minNotional Guard"]
    D --> E
    E --> F["Execution Engine (exchange.py)\n• Post-Only GTX Entry Chase -> Market Fallback\n• Native Exchange MARK_PRICE Brackets (/algoOrder)\n• Idempotent clientOrderId / clientAlgoId Recovery"]
    F --> G["30s Position Monitor & Exits\n• Instant Market STOP_LOSS (always urgent)\n• 5s reduceOnly GTX Maker Chase on Non-Urgent\n  Exits (TREND_INVALIDATED, TP, MAX_HOLD)\n• Rolling 4h Chandelier Trail + 20h Stagnation Cut"]
    G --> H["Observability\n• Telegram Cards + Dark-Mode Chart PNGs\n• Read-Only Web Dashboard (127.0.0.1)\n• Read-Only Live Forensic Audit (audit.py)"]
```

Switch between **`1x` Spot** (`TRADING_MARKET=spot`, safe default) and **USDⓈ-M Perpetual Futures** (`TRADING_MARKET=futures`) with a single `.env` flag — each mode isolates its own state files, logs, and trade history.

---

## 2. Key Engineering Highlights

### Quantitative Strategy & Signal Integrity (`scanner.py`, `config.py`)
- **26 Pinned Tier-1 Majors (`CTA_FUTURES_MAJORS`):** `BTC, ETH, BNB, SOL, XRP, DOGE, ADA, AVAX, LINK, AAVE, LTC, DOT, NEAR, ATOM, APT, SUI, ARB, BCH, UNI, TRX, ETC, FIL, OP, INJ, FET, HBAR`. Illiquid micro-caps are hard-blocked.
- **Cross-Sectional `RS30` Ranking:** `4h CTA` signals always take priority over `1h Funding-Squeeze`, ranked by directional 30-day Relative Strength vs BTC (strongest leaders for `LONG`, weakest laggards for `SHORT`).
- **Zero-Extra-API Order-Flow Confirmation:** Validates `4h CTA` breakouts using `taker_buy_base / volume` already included inside Binance kline responses (`>= 0.50` for `LONG`, `<= 0.50` for `SHORT`).
- **Settled Funding Parity (`76add78`):** `1h Funding-Squeeze` reads finalized `GET /fapi/v1/fundingRate` normalized for `4h` vs `8h` intervals via `fundingInfo` (never noisy ticking `premiumIndex.lastFundingRate`), matching historical backtests 1:1.
- **24h Open Interest Guard:** Blocks `1h FS-LONG` when `openInterestHist` 24h OI delta exceeds `+5.0%` (avoiding crowded leverage-build liquidation cascades).
- **Zero Repainting / Fail-Closed:** Indicators run strictly on closed candles (`iloc[:-1]`); listing-age checks use Futures `onboardDate` with zero extra HTTP and fail closed if unavailable. Per-symbol kline caching eliminates redundant REST calls.

### Execution Safety & Crash Recovery (`exchange.py`, `bot.py`, `risk_manager.py`)
- **Fail-Closed Account Verification:** Verifies One-Way Mode (`dualSidePosition=False`) and rejects Multi-Assets Mode (`-4168`) when `ISOLATED` margin is configured.
- **Idempotent Entry & Exit Orders:** Every order uses deterministic `clientOrderId` / `clientAlgoId` tracking persisted atomically before submission. Ambiguous errors (`-1001` / `-1003` / timeouts) strictly reconcile against Binance before any retry or fallback — preventing duplicate positions.
- **Maker Execution Alpha:** Uses post-only `GTX` limit chase on entries (`6s`) and non-urgent exits (`5s`, `reduceOnly=True`, with partial-fill remainder market close and weighted-average price merging). **`STOP_LOSS` and liquidation exits always stay instant market.**
- **Exchange-Side `MARK_PRICE` Protection:** Places `STOP_MARKET` + `TAKE_PROFIT_MARKET` conditional brackets via `/fapi/v1/algoOrder` (handling `-4130` reuse, `-2021` no-widening guard, `actualOrderId == "0"`, and preserving live `STOP_MARKET` if TP is rejected).
- **Portfolio Risk & Realized-Peak Circuit Breakers:** Risk-based sizing includes a `0.40%` fee/slippage cushion inside stop distance, blocks high `minNotional` risk-inflation on small accounts, tracks realized-only `_peak_balance` (immune to floating MTM spikes), enforces `5.5%` max aggregate open risk across `3` slots, `6.0%` daily loss halt, `32.0%` peak-DD kill-switch, and sends once-per-halt Telegram alerts with exact resume timestamps.

### Monitoring, Charts & Tooling
- **Telegram Cards (`notifier.py`) & Charts (`chart_logger.py`):** Sends DST-aware entry/exit cards (`engine | score | ATR%`, leverage, SL/TP, net P&L incl. funding), dark-mode PNG charts with H/L candlestick wicks (`EMA9/21/50`, Bollinger Bands, `RSI(14)`, `MACD`), daily heartbeats (even during loss halts), and critical stop alerts.
- **Read-Only Forensic Auditor (`audit.py`):** Reconciles local state files against live Binance Futures positions **read-only by default** (`--test-write` opt-in for margin/leverage write checks) and groups partial fills by `trade_id`.
- **Read-Only Web Dashboard (`dashboard.py`):** Zero-dependency `http.server` UI bound to `127.0.0.1` by default (optional HTTP Basic Auth via `DASHBOARD_PASSWORD`).

---

## 3. 6-Year Out-of-Sample Data Lab (`2021-01` → `2026-12`)

Tested on **~1.2M hourly candles** and **155,000+ finalized settled funding events** from `data.binance.vision` across **26 liquid USD-M Perpetual Majors**, strictly split into **In-Sample (`2021–24H1`, 3.5Y)** and **Untouched Out-of-Sample (`2024H2–26`, 2.5Y)** — closed-bar evaluation, isolated margin liquidation checks, funding settlements, fees, and slippage included.

### A. Before vs. After (Scale-Free `$1,000` & Realistic `$58.85` Live Start w/ Binance `minNotional`)

| Configuration (`0` Liquidations Across 6Y) | IS (`2021–24H1`) | OOS (`2024H2–26`) | Full 6Y Return | Max DD | Sharpe | PF | Win Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline v5C (`17m, 2s, raw score, taker`) — `$1,000` | `-26.2%` | `+38.6%` | `+2.2%` | `42.9%` | `0.16` | `1.01` | `57.0%` |
| **Upgrade C (`26m, 3s, RS30 + TBR + Maker`) — `$1,000`** | **`+154.0%`** | **`+40.9%`** | **`+257.9%` (`+24.2%/yr`)** | **`35.6%`** | **`0.83`** | **`1.18`** | **`59.7%`** |
| Upgrade B (`26m, 2s, RS30 + TBR + Maker`) — `$1,000` | `+216.5%` | `+64.8%` | `+421.6%` (`+32.4%/yr`) | `41.5%` | `0.98` | `1.24` | `60.3%` |
| Upgrade C (`26m, 3s, realistic $58.85 minNotional`) | `+194.2%` | `+48.7%` | **`+367.8%` (`$275.29`)** | **`28.5%`** | **`0.97`** | **`1.21`** | **`60.7%`** |

### B. Year-by-Year Breakdown (`$1,000` Scale-Free — **6 / 6 Green Years**)
| Variant | `2021` | `2022` *(Bear)* | `2023` *(Chop)* | `2024` | `2025` | `2026` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`17m, 2s, taker`) | `-26.5%` | `+0.8%` | `+7.6%` | `-7.0%` | `+12.1%` | `+23.1%` |
| **Upgrade C (`26m, 3s, FullMaker`)** | **`+39.1%`** | **`+43.3%`** | **`+36.8%`** | **`+1.4%`** | **`+8.6%`** | **`+19.2%`** |

### C. Open Interest & Regime Study (`589` Daily Binance Vision `metrics` Archives, `313` Matched `1h FS-LONG` Trades)
| Condition | IS (`2021–24H1`) | OOS (`2024H2–26`) | All 6 Years |
| :--- | :---: | :---: | :---: |
| `BTC < -10%` below EMA180 & `OI_24h <= +5%` *(panic squeeze)* | `N=22, 72.7% WR, PF 3.34` | `N=17, 76.5% WR, PF 2.86` | **`N=39, 74.4% WR, PF 3.08`** |
| `BTC >= -10%` & `OI_24h > +5%` *(crowded buildup — blocked)* | `N=36, 55.6% WR, PF 0.80` | `N=30, 53.3% WR, PF 0.53` | **`N=66, 54.5% WR, PF 0.66`** |

### D. Rejected Overfitting Traps (Strict OOS Discipline)
- **`ADX >= 25` filter on `4h CTA`:** `+103.4%` IS → **`-24.9%` OOS (`DD 49.2%`)** — rejected.
- **`FS-LONG` `taker_buy >= 0.48`:** Degraded **both** IS (`-1.0%`) and OOS (`-6.6%`) — rejected.
- **Note on Maker Realism:** `FullMaker` assumes post-only fills on every entry and non-urgent exit; live results will realistically land between taker-entry + maker-exit (`+261%` on `$58.85` 6Y) and full-maker (`+368%`).

---

## 4. Repository Structure

| File | Purpose |
| :--- | :--- |
| `bot.py` | Main daemon (`ScannerEngine`: candle-aligned scan thread + 30s monitor thread, crash-safe order reconciliation, maker non-urgent exit routing, heartbeats, once-per-halt alerts, `--reset-breaker`). |
| `scanner.py` | Multi-engine market scanner (`4h CTA` w/ `RS30` + `tb_base/vol`, `1h` settled Funding-Squeeze w/ `24h OI` guard, fail-closed `BTC 4h EMA180` regime gate, Spot Dual-TF fallback, kline dedup cache). |
| `exchange.py` | Dual-market `BinanceConnector` (Spot) & `BinanceFuturesConnector` (USDⓈ-M) with One-Way/Multi-Assets guards, `/fapi/v1/algoOrder` brackets, idempotent GTX entry & non-urgent exit chase, settled `/fapi/v1/fundingRate`, and `openInterestHist`. |
| `risk_manager.py` | Atomic position/trade/loss state persistence, ATR stops/TPs, rolling 4h Chandelier trail, ATR-adaptive BE & trailing offset, `20h` stagnation cut, realized-only peak DD, unified net PnL accounting. |
| `config.py` | Central configuration (`TRADING_MARKET=spot` / `USE_TESTNET=True` safe defaults; full `.env` overrides documented in `.env.example`). |
| `notifier.py` | Telegram `MarkdownV2` alerts, startup/daily heartbeats, DST-aware timestamps, metadata lines. |
| `chart_logger.py` | Dark-mode matplotlib trade entry/exit chart generator (with H/L wicks & indicators). |
| `scan_logger.py` | Empirical forward-return logger (`scan_history*.jsonl`) with bounded freshness windows (`1h`/`4h`/`24h` expiration). |
| `audit.py` | Pre-live & production forensic audit (strictly read-only `--live`; optional `--test-write`). |
| `dashboard.py` | Zero-dependency read-only live web command center (`127.0.0.1:8050`). |
| `check_perms.py` | API key, time sync, Futures mode & balance diagnostic CLI. |
| `backtest.py` | Spot & USDⓈ-M Futures backtester w/ isolated margin liquidation, `1h`/`4h`/`8h` funding settlement, and `tb_base` taker-flow parity. |
| `experiment.py` | Gate 0 accounting/no-lookahead verification harness + weekly block-bootstrap validation. |
| `validate.py` | Walk-forward, basket, Monte Carlo, and slippage stress-test CLI. |
| `tests/test_patches.py` | **99 automated unit & crash-recovery tests** (CI runs on every push/PR). |
| `deploy/` | Automated Ubuntu VPS setup script (`vps_setup.sh`) & `systemd` service units. |

---

## 5. Local Testing & Verification

```bash
# 1. Create virtualenv & install dependencies
python -m venv .venv
source .venv/bin/activate      # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt

# 2. Run all 99 offline unit tests + Gate 0 harness check
python -m unittest discover -s tests -v

# 3. Run standalone Gate 0 accounting / no-lookahead audit
python experiment.py gate0

# 4. Run offline forensic config & state audit
python audit.py
```

---

## 6. 24/7 Ubuntu VPS Deployment

```bash
git clone https://github.com/lrk37/CryptoBot.git ~/CryptoBot && cd ~/CryptoBot && bash deploy/vps_setup.sh
```

Configure `~/CryptoBot/.env` (see [`.env.example`](.env.example) for all options):
```env
TRADING_MARKET=futures        # or 'spot'
USE_TESTNET=True              # Set False only after Testnet/Demo verification
BINANCE_API_KEY=...
BINANCE_API_SECRET=...

# Upgrade C calibrated Futures defaults (auto-applied when TRADING_MARKET=futures)
MAX_TRADE_USDT=0
MAX_OPEN_TRADES=3
USE_RISK_BASED_SIZING=True
MAX_RISK_PER_TRADE_PCT=1.5
CTA_RISK_PER_TRADE_PCT=1.8
CTA_APLUS_RISK_PCT=2.5
MAX_TOTAL_OPEN_RISK_PCT=5.5
MAX_TOTAL_DRAWDOWN_PCT=32.0
```

Verify and launch:
```bash
cd ~/CryptoBot
./venv/bin/python check_perms.py
./venv/bin/python audit.py --live          # Strictly read-only live reconciliation
sudo systemctl restart cryptobot
sudo systemctl status cryptobot --no-pager -n 15
```

> **Security:** Keep withdrawals **disabled**, enable **IP restriction** to your VPS IPv4 on Binance API Management, and never commit `.env` or live state/log files (`.gitignore` excludes them by default).
