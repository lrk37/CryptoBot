"""
backtest.py — Quantitative Strategy Backtester for CryptoBot
=============================================================
Uses the SAME stop / take-profit / break-even / trailing rules as the live bot
(shared helpers `compute_stops` and `exit_triggers` in risk_manager.py) and reads the
entry threshold from config.py (override with --min_score).

What it models:   closed-bar Dual-Timeframe (15m + 1h) Capitulation & Momentum signals,
                  per-symbol EMA200 trend regime, 24h safe-dump (-18%) and parabolic (+25%)
                  guards, entry at the NEXT bar's open, taker fees (0.10%/side), slippage
                  (0.05%/side), conservative intra-bar ordering (stop checked before TP),
                  fee-and-slippage-adjusted break-even, time-decaying EMA21 profit-take,
                  and 12h post-stop-loss symbol lockout. (Multi-symbol portfolio capacity
                  and chronological cross-market execution are modeled in validate.py.)
What it CANNOT model from OHLCV klines alone: live L2 order-book bid-ask spread (<= 0.25%)
                  and top-20 order-book depth imbalance (historical klines do not include
                  L2 order-book snapshots), or live cross-pair BTC regime gating when
                  evaluating a single symbol in isolation.

Use --baseline N to compare against N runs of RANDOM entries with the same exits and costs:
if random entries do about as well, the signal is not adding anything.
"""

import os
import sys
import math
import argparse
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import requests

try:
    from binance.client import Client
except ImportError:
    Client = None

import config as cfg
from risk_manager import compute_stops, cta_ewma_speeds, exit_triggers

DATA_DIR = Path("data")

# Map interval strings to minutes for dynamic calculations
INTERVAL_MINUTES = {
    '1m': 1, '3m': 3, '5m': 5, '15m': 15, '30m': 30,
    '1h': 60, '2h': 120, '4h': 240, '1d': 1440,
}


def _bar_minutes(interval: str) -> int:
    """Minutes per bar for a given candle interval."""
    return INTERVAL_MINUTES.get(interval, 15)


def fetch_historical_candles(symbol: str, interval: str = "15m", days: int = None,
                             start_date: str = None, end_date: str = None,
                             refresh: bool = False) -> pd.DataFrame:
    """Fetch historical klines from Binance and cache to data/.

    Supports either:
    - days=N: fetches past N days ending now
    - start_date, end_date: fetches exact date range (e.g., '2023-12-01', '2026-01-01')
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if start_date:
        tag = f"{start_date}_{end_date}" if end_date else f"{start_date}_now"
        cache_file = DATA_DIR / f"{symbol}_{interval}_{tag}.csv"
        start_str = f"{start_date} UTC"
        end_str = f"{end_date} UTC" if end_date else None
    else:
        d = days or 60
        cache_file = DATA_DIR / f"{symbol}_{interval}_{d}d.csv"
        start_str = f"{d} days ago UTC"
        end_str = None

    if cache_file.exists() and not refresh:
        df = pd.read_csv(cache_file, parse_dates=['open_time'], index_col='open_time')
        # Warn if cache is stale (newest bar > 2 days old) when fetching relative days
        if not end_date:
            try:
                newest = pd.Timestamp(df.index[-1])
                age_days = (pd.Timestamp.now(tz='UTC') - newest).total_seconds() / 86400.0
                if age_days > 2:
                    print(f"[!] Cached data for {symbol} is {age_days:.0f} days old "
                          f"(ends {newest.strftime('%Y-%m-%d')}). Use --refresh to re-download.")
            except Exception:
                pass
        print(f"[*] Using cached {len(df)} bars from {cache_file} "
              f"({df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')})")
        return df

    date_desc = f"{start_str} to {end_str}" if end_str else start_str
    print(f"[*] Downloading {interval} data for {symbol} ({date_desc}) from Binance...")
    client = Client(getattr(cfg, 'API_KEY', ''), getattr(cfg, 'API_SECRET', ''))

    if end_str:
        raw_klines = client.get_historical_klines(symbol, interval, start_str, end_str=end_str)
    else:
        raw_klines = client.get_historical_klines(symbol, interval, start_str)

    if not raw_klines:
        raise ValueError(f"No kline data returned for {symbol}")

    df = pd.DataFrame(raw_klines, columns=[
        'open_time', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_vol', 'trades', 'tb_base', 'tb_quote', 'ignore'
    ])
    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
    df.set_index('open_time', inplace=True)

    for col in ('open', 'high', 'low', 'close', 'volume', 'quote_vol'):
        df[col] = df[col].astype(float)

    df = df[['open', 'high', 'low', 'close', 'volume', 'quote_vol']]
    df.to_csv(cache_file)
    print(f"[+] Saved {len(df)} candles to {cache_file} "
          f"({df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')})")
    return df


def fetch_historical_funding(symbol: str, days: int = 90, refresh: bool = False) -> pd.Series:
    """Fetch historical 8h Perpetual funding rates from public Binance fapi (rounded to exact hours)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = DATA_DIR / f"{symbol}_funding_{days}d.csv"
    if cache_file.exists() and not refresh:
        try:
            fdf = pd.read_csv(cache_file, parse_dates=['fundingTime'], index_col='fundingTime')
            fdf.index = fdf.index.round('1h')
            fdf = fdf[~fdf.index.duplicated(keep='last')]
            return fdf['fundingRate'].astype(float)
        except Exception:
            pass
    end_ms = int(pd.Timestamp.now(tz='UTC').timestamp() * 1000)
    start_ms = end_ms - int(days) * 86400_000
    rows = []
    cur = start_ms
    sess = requests.Session()
    try:
        while cur < end_ms:
            r = sess.get(
                'https://fapi.binance.com/fapi/v1/fundingRate',
                params={'symbol': symbol, 'startTime': cur, 'endTime': end_ms, 'limit': 1000},
                timeout=10,
            )
            if r.status_code != 200:
                break
            batch = r.json()
            if not batch:
                break
            rows.extend(batch)
            last_ts = int(batch[-1]['fundingTime'])
            if last_ts <= cur or len(batch) < 1000:
                break
            cur = last_ts + 1000
    except Exception:
        return pd.Series(dtype=float)
    if not rows:
        return pd.Series(dtype=float)
    fdf = pd.DataFrame(rows)
    fdf['fundingTime'] = pd.to_datetime(fdf['fundingTime'].astype('int64'), unit='ms', utc=True).dt.round('1min')
    fdf['fundingRate'] = fdf['fundingRate'].astype(float)
    fdf = fdf.drop_duplicates(subset=['fundingTime']).set_index('fundingTime').sort_index()
    fdf[['fundingRate']].to_csv(cache_file)
    return fdf['fundingRate']

class StrategyBacktester:
    def __init__(self,
                 initial_capital: float = 1000.0,
                 trade_size_usdt: float = 100.0,
                 fee_pct: float = None,
                 slippage_pct: float = 0.05,
                 min_score: float = None,
                 market: str = None,
                 leverage: float = None,
                 direction: str = None,
                 enable_cta_trend: bool = None,
                 use_risk_sizing: bool = None):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.trade_size_usdt = trade_size_usdt
        self.market = str(market or getattr(cfg, 'TRADING_MARKET', 'spot') or 'spot').strip().lower()
        self.is_futures = (self.market == 'futures')
        self.leverage = float(leverage if leverage is not None else (getattr(cfg, 'FUTURES_LEVERAGE', 2) if self.is_futures else 1.0))
        if not self.is_futures:
            self.leverage = 1.0
        self.direction = str(direction or (getattr(cfg, 'FUTURES_DIRECTION', 'both') if self.is_futures else 'long_only')).lower()
        self.enable_cta_trend = bool(
            enable_cta_trend if enable_cta_trend is not None else getattr(cfg, 'ENABLE_CTA_TREND_ENGINE', False)
        )
        self.use_risk_sizing = bool(use_risk_sizing if use_risk_sizing is not None else self.is_futures)
        eff_fee = float(fee_pct) if fee_pct is not None else (0.05 if self.is_futures else 0.10)
        self.fee_pct = eff_fee / 100.0
        self.slippage_pct = slippage_pct / 100.0
        # Threshold comes from config.py unless explicitly overridden
        self.min_score = float(min_score) if min_score is not None else float(getattr(cfg, 'MIN_SCORE_TO_TRADE', 60))
        self.trades = []
        self.period_days = None

    def run(self, symbol: str, df: pd.DataFrame, entry_mode: str = 'signal',
            random_prob: float = 0.0, seed: int = None, _check_entry_bar: bool = True,
            interval: str = '15m', start_bar: int = 55,
            btc_df: pd.DataFrame = None, funding_series: pd.Series = None) -> dict:
        """entry_mode='signal' -> the strategy's scoring; 'random' -> enter with probability
        `random_prob` on every eligible bar (baseline with identical exits and costs)."""
        self.trades = []
        self.capital = self.initial_capital
        self._bar_minutes = _bar_minutes(interval)
        self._equity_curve = []  # bar-by-bar mark-to-market equity (includes intra-trade)

        close = df['close']
        high = df['high']
        low = df['low']
        open_p = df['open']
        vol = df['volume']

        try:
            self.period_days = max((df.index[-1] - df.index[0]).total_seconds() / 86400.0, 1.0)
        except Exception:
            self.period_days = max((len(df) * self._bar_minutes) / 1440.0, 1.0)

        # Technical Indicators
        ema9 = close.ewm(span=9, adjust=False).mean()
        ema21 = close.ewm(span=21, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()
        ema200 = close.ewm(span=200, adjust=False).mean()
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_low_series = bb_mid - 2.0 * bb_std
        bb_up_series = bb_mid + 2.0 * bb_std
        strategy_mode = getattr(cfg, 'STRATEGY_MODE', 'capitulation')

        fund_clean = None
        fund_ffill = None
        if self.is_futures and funding_series is not None and not funding_series.empty and isinstance(df.index, pd.DatetimeIndex):
            fs = funding_series.copy()
            fs.index = fs.index.round('1min')
            fund_clean = fs[~fs.index.duplicated(keep='last')]
            fund_ffill = fund_clean.reindex(df.index, method='ffill').fillna(0.0) * 100.0

        df_4h_cta = None
        if self.enable_cta_trend and isinstance(df.index, pd.DatetimeIndex):
            agg_4h = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
            if 'tb_base' in df.columns:
                agg_4h['tb_base'] = 'sum'
            d4 = df.resample('4h').agg(agg_4h).dropna()
            donch_b = int(getattr(cfg, 'CTA_DONCHIAN_BARS', 120) or 120)
            if len(d4) >= max(205, donch_b + 5):
                c4, h4, l4 = d4['close'], d4['high'], d4['low']
                tr4 = pd.concat([h4 - l4, (h4 - c4.shift()).abs(), (l4 - c4.shift()).abs()], axis=1).max(axis=1)
                atr4 = tr4.ewm(alpha=1 / 14, adjust=False).mean()
                atr4_safe = atr4.replace(0, np.nan)
                d4['forecast'] = sum(
                    w * (c4.ewm(span=fast, adjust=False).mean() - c4.ewm(span=slow, adjust=False).mean()) / atr4_safe
                    for fast, slow, w in cta_ewma_speeds(cfg)
                )
                d4['atr4'] = atr4
                d4['ema200'] = c4.ewm(span=200, adjust=False).mean()
                d4['hi_chan'] = h4.shift(1).rolling(donch_b).max()
                d4['lo_chan'] = l4.shift(1).rolling(donch_b).min()
                if 'tb_base' in d4.columns:
                    d4['tbr4'] = (d4['tb_base'] / d4['volume'].replace(0, np.nan)).fillna(0.5)
                # Shift 4h open_time by +4h so bar at HH+4:00 evaluates only completed 4h candle
                d4.index = d4.index + pd.Timedelta(hours=4)
                df_4h_cta = d4

        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr_series = tr.rolling(14).mean()

        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi_series = (100 - (100 / (1 + rs))).fillna(50.0)

        vol_ma = vol.rolling(20).mean()

        # Optional Dual-Timeframe (1h + 15m) precomputation when running on 15m candles
        dual_tf = getattr(cfg, 'ENABLE_DUAL_TIMEFRAME', True) and strategy_mode == 'capitulation' and interval == '15m'
        one_hour_only = set(getattr(cfg, 'ONE_HOUR_ONLY_SYMBOLS', []))
        df_1h = None
        ema21_1h_aligned = None
        if dual_tf and isinstance(df.index, pd.DatetimeIndex):
            df_1h = df.resample('1h').agg({
                'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
            }).dropna()
            if len(df_1h) >= 30:
                c1 = df_1h['close']
                h1 = df_1h['high']
                l1 = df_1h['low']
                v1 = df_1h['volume']
                e21_1 = c1.ewm(span=21, adjust=False).mean()
                e200_1 = c1.ewm(span=200, adjust=False).mean()
                bb_low_1 = c1.rolling(20).mean() - 2.0 * c1.rolling(20).std()
                tr1 = pd.concat([h1 - l1, (h1 - c1.shift()).abs(), (l1 - c1.shift()).abs()], axis=1).max(axis=1)
                atr1 = tr1.rolling(14).mean()
                atr_pct_1 = (atr1 / c1.replace(0, np.nan)) * 100.0
                d1 = c1.diff()
                g1 = d1.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
                ls1 = (-d1.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
                rsi1 = (100 - (100 / (1 + g1 / ls1.replace(0, np.nan)))).fillna(50.0)
                vr1 = v1 / v1.rolling(20).mean().replace(0, np.nan)
                st1 = ((e21_1 - c1) / c1) * 100.0
                bull1 = c1 >= (e200_1 * 0.992)
                pct24_1 = ((c1 - c1.shift(24)) / c1.shift(24)) * 100.0
                hi24_1 = h1.rolling(24).max()
                dd_hi24_1 = ((c1 - hi24_1) / hi24_1.replace(0, np.nan)) * 100.0
                s1_base = np.where((c1 <= bb_low_1) & (rsi1 <= 20.0) & (st1 >= 4.0) & (vr1 >= 2.0), 85.0,
                          np.where(bull1 & (c1 <= bb_low_1) & (rsi1 <= 26.0) & (st1 >= 2.0) & (vr1 >= 1.5), 78.0,
                          np.where((c1 <= bb_low_1) & (rsi1 <= 28.0) & (st1 >= 1.5) & (vr1 >= 1.2), 62.0, 20.0)))
                pen1 = np.where(pct24_1 > 15.0, -20.0, 0.0)
                max_dump_1 = getattr(cfg, 'MAX_24H_DUMP_PCT', -18.0)
                max_hi_dump_1 = getattr(cfg, 'MAX_24H_HIGH_DUMP_PCT', max_dump_1)
                max_pump_1 = getattr(cfg, 'PARABOLIC_PUMP_MAX_PCT', 25.0)
                min_atr_1 = getattr(cfg, 'STABLECOIN_ATR_THRESHOLD', 0.3)
                blk1 = (
                    (pct24_1 < max_dump_1)
                    | (pct24_1 > max_pump_1)
                    | (dd_hi24_1 < max_hi_dump_1)
                    | (atr_pct_1 < min_atr_1)
                )
                s1 = np.where(blk1, 0.0, s1_base + pen1)
                df_1h['score'] = s1
                df_1h['atr'] = atr1
                df_1h['ema21'] = e21_1
                # 1h candle opening at HH:00 finishes at HH+1:00, which is the close of the HH:45 15m bar
                e21_closed = e21_1.copy()
                e21_closed.index = e21_closed.index + pd.Timedelta(minutes=45)
                ema21_1h_aligned = e21_closed.reindex(df.index).ffill()
            else:
                df_1h = None

        btc_bull_aligned = None
        if (
            btc_df is not None
            and strategy_mode == 'capitulation'
            and getattr(cfg, 'ENABLE_BTC_REGIME_FILTER', True)
            and isinstance(df.index, pd.DatetimeIndex)
            and isinstance(btc_df.index, pd.DatetimeIndex)
            and not btc_df.empty
        ):
            reg_tf = (
                str(getattr(cfg, 'FUTURES_BTC_REGIME_INTERVAL', '4h') or '4h')
                if self.is_futures else str(getattr(cfg, 'BTC_REGIME_INTERVAL', '4h') or '4h')
            )
            reg_ema = (
                int(getattr(cfg, 'FUTURES_BTC_REGIME_EMA_PERIOD', 180) or 180)
                if self.is_futures else int(getattr(cfg, 'BTC_REGIME_EMA_PERIOD', 180) or 180)
            )
            used_4h_reg = False
            if reg_tf == '4h':
                btc_4h = btc_df.resample('4h').agg({'close': 'last'}).dropna()
                if len(btc_4h) >= reg_ema:
                    btc_ema4 = btc_4h['close'].ewm(span=reg_ema, adjust=False).mean()
                    btc_bull_4h = (btc_4h['close'] >= btc_ema4).copy()
                    btc_bull_4h.index = btc_bull_4h.index + pd.Timedelta(hours=4)
                    btc_bull_aligned = btc_bull_4h.reindex(df.index, method='ffill').fillna(False).astype(bool)
                    used_4h_reg = True
                elif not self.is_futures:
                    btc_bull_aligned = pd.Series(False, index=df.index, dtype=bool)
                    used_4h_reg = True
            if not used_4h_reg:
                btc_1h = btc_df.resample('1h').agg({'close': 'last'}).dropna()
                btc_ema_period = int(getattr(cfg, 'BTC_REGIME_EMA_PERIOD', 200))
                if len(btc_1h) >= btc_ema_period:
                    btc_ema = btc_1h['close'].ewm(span=btc_ema_period, adjust=False).mean()
                    btc_bull_1h = (btc_1h['close'] >= btc_ema).copy()
                    # Shift 1h open_time by +1h so bar i only evaluates completed 1h BTC candles
                    btc_bull_1h.index = btc_bull_1h.index + pd.Timedelta(hours=1)
                    btc_bull_aligned = btc_bull_1h.reindex(df.index, method='ffill').fillna(False).astype(bool)
                else:
                    # Fail closed when BTC history < EMA period (matches scanner.check_btc_regime)
                    btc_bull_aligned = pd.Series(False, index=df.index, dtype=bool)

        position = None
        cooldown_until_idx = 0
        rng = np.random.default_rng(seed) if entry_mode == 'random' else None

        # Exit parameters: identical to the live bot
        trig = exit_triggers(cfg)
        be_trigger = trig['be_trigger_pct'] / 100.0
        trail_trigger = trig['trail_trigger_pct'] / 100.0
        be_stop_pct = trig['fees_pct'] / 100.0
        be_enabled = getattr(cfg, 'ENABLE_BREAK_EVEN_STOP', True)
        trailing_enabled = getattr(cfg, 'SCANNER_TRAILING_STOP', True)
        trailing_offset = getattr(cfg, 'SCANNER_TRAILING_OFFSET', 1.2) / 100.0
        bars_per_hour = 60 / self._bar_minutes
        max_hold_bars = int(getattr(cfg, 'MAX_SCANNER_HOLD_HOURS', 8) * bars_per_hour)

        def try_exit(i, curr_bar, curr_time):
            """Evaluate exits for the open position on bar i (also used for the ENTRY bar itself)."""
            nonlocal position, cooldown_until_idx
            bars_held = i - position['entry_idx']
            high_price = curr_bar['high']
            low_price = curr_bar['low']
            close_price = curr_bar['close']

            # Snapshot pre-bar stop and peak before updating with current bar's range
            # (prevents same-bar lookahead where a green candle's high arms BE/trailing
            # and retroactively stops out against the same candle's starting low/open).
            is_short = (position.get('side', 'LONG') == 'SHORT')
            is_cta = (position.get('kind', 'scanner') == 'cta_trend')
            prev_sl = position['stop_loss']
            prev_highest = position['highest']
            prev_lowest = position['lowest']

            if high_price > position['highest']:
                position['highest'] = high_price
            if low_price < position['lowest']:
                position['lowest'] = low_price

            exit_price = None
            reason = None

            # 0. Binance Isolated Margin Liquidation check (maintenance margin 0.50% + 1.25% clearance fee + funding erosion)
            pos_lev = float(position.get('leverage', self.leverage) or 1.0)
            if self.is_futures and pos_lev > 1.0:
                notional_en = position['entry_price_net'] * position['qty']
                en_fee_est = notional_en * self.fee_pct
                eff_margin = max(0.0, float(position.get('margin_usdt', 0.0)) + min(0.0, float(position.get('funding_usdt', 0.0))))
                maint_and_liq = notional_en * 0.0175
                max_loss_liq = max(0.0, eff_margin - en_fee_est - maint_and_liq)
                if is_short:
                    liq_px = position['entry_price_net'] + (max_loss_liq / max(position['qty'], 1e-12))
                    if high_price >= liq_px and (liq_px <= prev_sl or prev_sl <= 0):
                        exit_price, reason = max(liq_px, curr_bar['open']), "LIQUIDATION"
                else:
                    liq_px = position['entry_price_net'] - (max_loss_liq / max(position['qty'], 1e-12))
                    if low_price <= liq_px and (liq_px >= prev_sl or prev_sl <= 0):
                        exit_price, reason = min(liq_px, curr_bar['open']), "LIQUIDATION"

            if exit_price is not None:
                pass
            elif is_cta:
                chand_mult = float(getattr(cfg, 'CTA_CHANDELIER_ATR_MULT', 3.5) or 3.5)
                cta_be_max = float(getattr(cfg, 'CTA_BREAK_EVEN_TRIGGER_PCT', 3.2) or 0.0)
                cta_be_mult = float(getattr(cfg, 'CTA_ADAPTIVE_BE_ATR_MULT', 1.8) or 0.0)
                pos_atr_bt = float(position.get('atr', 0.0) or 0.0)
                if cta_be_max > 0 and pos_atr_bt > 0 and position['entry_price'] > 0 and cta_be_mult > 0:
                    cta_be_min = float(getattr(cfg, 'CTA_MIN_BREAK_EVEN_PCT', 2.0) or 2.0)
                    atr_pct_bt = (pos_atr_bt / position['entry_price']) * 100.0
                    cta_be_trig = min(cta_be_max, max(cta_be_min, cta_be_mult * atr_pct_bt)) / 100.0
                else:
                    cta_be_trig = cta_be_max / 100.0
                stag_h = float(getattr(cfg, 'CTA_STAGNATION_HOURS', 20.0) or 0.0)
                stag_mfe = float(getattr(cfg, 'CTA_STAGNATION_MAX_MFE_PCT', 1.8) or 1.8) / 100.0
                stag_loss = float(getattr(cfg, 'CTA_STAGNATION_LOSS_PCT', 1.5) or 1.5) / 100.0
                if is_short:
                    peak_gain = (position['entry_price'] - position['lowest']) / position['entry_price']
                    if high_price >= prev_sl:
                        exit_price, reason = max(prev_sl, curr_bar['open']), "STOP_LOSS"
                    elif low_price <= position['take_profit']:
                        exit_price, reason = min(position['take_profit'], curr_bar['open']), "TAKE_PROFIT"
                    else:
                        if cta_be_trig > 0 and be_enabled and peak_gain >= cta_be_trig and not position['be_activated']:
                            position['stop_loss'] = min(position['stop_loss'], position['entry_price'] * (1 - be_stop_pct - 2 * self.slippage_pct))
                            position['be_activated'] = True
                        if stag_h > 0 and bars_held * self._bar_minutes >= stag_h * 60.0 and peak_gain < stag_mfe and close_price >= position['entry_price'] * (1.0 + stag_loss):
                            exit_price, reason = close_price, "TREND_INVALIDATED"
                        elif df_4h_cta is not None and curr_time in df_4h_cta.index:
                            r4 = df_4h_cta.loc[curr_time]
                            atr4_v = float(r4['atr4']) if not np.isnan(r4['atr4']) else position['atr']
                            if bars_held * self._bar_minutes >= 1440 and float(r4['forecast']) > 0.15:
                                exit_price, reason = curr_bar['open'], "TREND_INVALIDATED"
                            else:
                                position['stop_loss'] = min(position['stop_loss'], position['lowest'] + chand_mult * atr4_v)
                else:
                    peak_gain = (position['highest'] - position['entry_price']) / position['entry_price']
                    if low_price <= prev_sl:
                        exit_price, reason = min(prev_sl, curr_bar['open']), "STOP_LOSS"
                    elif high_price >= position['take_profit']:
                        exit_price, reason = max(position['take_profit'], curr_bar['open']), "TAKE_PROFIT"
                    else:
                        if cta_be_trig > 0 and be_enabled and peak_gain >= cta_be_trig and not position['be_activated']:
                            position['stop_loss'] = max(position['stop_loss'], position['entry_price'] * (1 + be_stop_pct + 2 * self.slippage_pct))
                            position['be_activated'] = True
                        if stag_h > 0 and bars_held * self._bar_minutes >= stag_h * 60.0 and peak_gain < stag_mfe and close_price <= position['entry_price'] * (1.0 - stag_loss):
                            exit_price, reason = close_price, "TREND_INVALIDATED"
                        elif df_4h_cta is not None and curr_time in df_4h_cta.index:
                            r4 = df_4h_cta.loc[curr_time]
                            atr4_v = float(r4['atr4']) if not np.isnan(r4['atr4']) else position['atr']
                            if bars_held * self._bar_minutes >= 1440 and float(r4['forecast']) < -0.15:
                                exit_price, reason = curr_bar['open'], "TREND_INVALIDATED"
                            else:
                                position['stop_loss'] = max(position['stop_loss'], position['highest'] - chand_mult * atr4_v)
            elif is_short:
                prev_peak_gain = (position['entry_price'] - prev_lowest) / position['entry_price']
                peak_gain = (position['entry_price'] - position['lowest']) / position['entry_price']
                if high_price >= prev_sl:
                    exit_price, reason = max(prev_sl, curr_bar['open']), "STOP_LOSS"
                elif low_price <= position['take_profit']:
                    exit_price, reason = min(position['take_profit'], curr_bar['open']), "TAKE_PROFIT"
                else:
                    if trailing_enabled and prev_peak_gain >= trail_trigger:
                        trail_level = prev_lowest * (1 + trailing_offset)
                        if high_price >= trail_level:
                            exit_price, reason = max(trail_level, curr_bar['open']), "TRAILING_STOP"
                    if exit_price is None and trailing_enabled and peak_gain >= trail_trigger:
                        curr_trail_level = position['lowest'] * (1 + trailing_offset)
                        if close_price >= curr_trail_level:
                            exit_price, reason = curr_trail_level, "TRAILING_STOP"
                    if exit_price is None and strategy_mode == 'capitulation' and bars_held >= 1:
                        decay_bars = 2 if interval == '1h' else 3
                        req_mult = 1.0 - (0.0055 if bars_held >= decay_bars else 0.012)
                        if close_price <= ema21.iloc[i] and close_price <= position['entry_price'] * req_mult:
                            exit_price, reason = close_price, "TAKE_PROFIT"
                    if exit_price is None and bars_held >= max_hold_bars:
                        if bars_held >= 2 * max_hold_bars:
                            exit_price, reason = close_price, "HOLD_TIMEOUT"
                        elif close_price > ema21.iloc[i]:
                            exit_price, reason = close_price, "TREND_INVALIDATED"
                if exit_price is None and be_enabled and peak_gain >= be_trigger and not position['be_activated']:
                    max_be = position['entry_price'] * (1 - be_stop_pct - 2 * self.slippage_pct)
                    if max_be < position['stop_loss']:
                        position['stop_loss'] = max_be
                        position['be_activated'] = True
            else:
                prev_peak_gain = (prev_highest - position['entry_price']) / position['entry_price']
                peak_gain = (position['highest'] - position['entry_price']) / position['entry_price']

                if low_price <= prev_sl:                                    # 1. Stop loss active at bar open (conservative)
                    exit_price = min(prev_sl, curr_bar['open'])
                    reason = "STOP_LOSS"
                elif high_price >= position['take_profit']:                 # 2. Take profit
                    exit_price = max(position['take_profit'], curr_bar['open'])
                    reason = "TAKE_PROFIT"
                else:
                    if trailing_enabled and prev_peak_gain >= trail_trigger:  # 3a. Trailing stop armed on prior bar
                        trail_level = prev_highest * (1 - trailing_offset)
                        if low_price <= trail_level:
                            exit_price = min(trail_level, curr_bar['open'])
                            reason = "TRAILING_STOP"
                    if exit_price is None and trailing_enabled and peak_gain >= trail_trigger:  # 3b. Same-bar peak reversal by close
                        curr_trail_level = position['highest'] * (1 - trailing_offset)
                        if close_price <= curr_trail_level:
                            exit_price = curr_trail_level
                            reason = "TRAILING_STOP"
                    if exit_price is None and strategy_mode == 'capitulation' and bars_held >= 1:  # 3c. EMA21 reversion profit-take
                        if position.get('tf') == '1h' and ema21_1h_aligned is not None:
                            if bars_held >= 4 and getattr(curr_time, 'minute', 45) == 45:
                                target_ema = ema21_1h_aligned.iloc[i]
                                req_mult = 1.0055 if bars_held >= 8 else 1.012
                                if not np.isnan(target_ema) and close_price >= target_ema and close_price >= position['entry_price'] * req_mult:
                                    exit_price = close_price
                                    reason = "TAKE_PROFIT"
                        else:
                            decay_bars = 2 if interval == '1h' else 3
                            req_mult = 1.0055 if bars_held >= decay_bars else 1.012
                            if close_price >= ema21.iloc[i] and close_price >= position['entry_price'] * req_mult:
                                exit_price = close_price
                                reason = "TAKE_PROFIT"
                    if exit_price is None and bars_held >= max_hold_bars:   # 4. Trend invalidation / hard timeout
                        if bars_held >= 2 * max_hold_bars:
                            exit_price = close_price
                            reason = "HOLD_TIMEOUT"
                        elif position.get('tf') == '1h' and ema21_1h_aligned is not None:
                            if getattr(curr_time, 'minute', 45) == 45 and close_price < ema21_1h_aligned.iloc[i]:
                                exit_price = close_price
                                reason = "TREND_INVALIDATED"
                        elif close_price < ema21.iloc[i]:
                            exit_price = close_price
                            reason = "TREND_INVALIDATED"

                # Arm Break-Even at end of bar if position remains open (covers round-trip fees + slippage)
                if exit_price is None and be_enabled and peak_gain >= be_trigger and not position['be_activated']:
                    min_be = position['entry_price'] * (1 + be_stop_pct + 2 * self.slippage_pct)
                    if min_be > position['stop_loss']:
                        position['stop_loss'] = min_be
                        position['be_activated'] = True

            if exit_price is not None:
                # Apply exit slippage & fees (+ accumulated Perpetual 8h funding)
                if is_short:
                    exit_price_net = exit_price * (1 + self.slippage_pct)
                    trade_val_entry = position['entry_price_net'] * position['qty']
                    trade_val_exit = exit_price_net * position['qty']
                    gross_price_pnl = trade_val_entry - trade_val_exit
                    mfe = ((position['entry_price'] - position['lowest']) / position['entry_price']) * 100.0
                    mae = ((position['entry_price'] - position['highest']) / position['entry_price']) * 100.0
                else:
                    exit_price_net = exit_price * (1 - self.slippage_pct)
                    trade_val_entry = position['entry_price_net'] * position['qty']
                    trade_val_exit = exit_price_net * position['qty']
                    gross_price_pnl = trade_val_exit - trade_val_entry
                    mfe = ((position['highest'] - position['entry_price']) / position['entry_price']) * 100.0
                    mae = ((position['lowest'] - position['entry_price']) / position['entry_price']) * 100.0

                fee_entry = trade_val_entry * self.fee_pct
                fee_exit = trade_val_exit * self.fee_pct
                total_fees = fee_entry + fee_exit
                funding_usdt = float(position.get('funding_usdt', 0.0))
                margin_used = max(position.get('margin_usdt', trade_val_entry / max(self.leverage, 1.0)), 1e-9)

                if self.is_futures and reason == "LIQUIDATION":
                    eff_m = max(0.0, margin_used + min(0.0, funding_usdt))
                    price_pnl_usdt = -eff_m
                elif self.is_futures:
                    eff_m = max(0.0, margin_used + min(0.0, funding_usdt))
                    price_pnl_usdt = max(-eff_m, gross_price_pnl - total_fees)
                else:
                    price_pnl_usdt = gross_price_pnl - total_fees
                pnl_usdt = price_pnl_usdt + funding_usdt
                pnl_pct = (pnl_usdt / margin_used) * 100.0

                self.capital += price_pnl_usdt  # funding_usdt was settled bar-by-bar onto self.capital
                strat_name = 'cta_trend' if is_cta else ('climax_short' if is_short else 'capitulation_long')

                self.trades.append({
                    'symbol': symbol,
                    'side': position.get('side', 'LONG'),
                    'kind': position.get('kind', 'scanner'),
                    'strategy': strat_name,
                    'leverage': round(float(position.get('leverage', self.leverage) or 1.0), 2),
                    'margin_usdt': round(margin_used, 4),
                    'entry_time': position['entry_time'],
                    'exit_time': curr_time,
                    'entry_price': position['entry_price'],
                    'exit_price': exit_price,
                    'pnl_pct': pnl_pct,
                    'pnl_usdt': pnl_usdt,
                    'funding_usdt': round(funding_usdt, 4),
                    'mfe_pct': mfe,
                    'mae_pct': mae,
                    'bars_held': bars_held,
                    'reason': reason,
                    'score': position['score'],
                    'sl_pct': position['sl_pct'],
                    'tp_pct': position['tp_pct'],
                    'capital_after': self.capital
                })

                position = None
                is_sl_lockout = (
                    strategy_mode == 'capitulation'
                    and pnl_usdt < 0
                    and reason in ('STOP_LOSS', 'TREND_INVALIDATED', 'HOLD_TIMEOUT')
                )
                if is_sl_lockout:
                    cooldown_until_idx = i + (12 if interval == '1h' else 48)
                else:
                    cooldown_until_idx = i + max(4, int(60 / self._bar_minutes))

        for i in range(max(start_bar, 55), len(df)):
            curr_bar = df.iloc[i]
            curr_time = df.index[i]

            # Settle 8h Perpetual funding on open Futures positions (00:00, 08:00, 16:00 UTC)
            if self.is_futures and position is not None and fund_clean is not None and curr_time in fund_clean.index:
                fr = float(fund_clean.loc[curr_time])
                notional_now = position['qty'] * float(curr_bar['open'])
                f_pnl = (-notional_now * fr) if position.get('side', 'LONG') == 'LONG' else (notional_now * fr)
                self.capital += f_pnl
                position['funding_usdt'] = float(position.get('funding_usdt', 0.0)) + f_pnl

            # Bar-by-bar equity: mark-to-market including open position
            if position is not None:
                if position.get('side', 'LONG') == 'SHORT':
                    unrealised = (position['entry_price_net'] - curr_bar['close']) * position['qty']
                else:
                    unrealised = (curr_bar['close'] - position['entry_price_net']) * position['qty']
                self._equity_curve.append(self.capital + unrealised)
            else:
                self._equity_curve.append(self.capital)

            # In trade: check exit
            if position is not None:
                try_exit(i, curr_bar, curr_time)
                continue

            # Looking for entry on closed bar i-1
            if i < cooldown_until_idx:
                continue

            atr_val = atr_series.iloc[i-1]
            if np.isnan(atr_val) or atr_val <= 0:
                continue

            entry_tf = interval
            entry_side = 'LONG'
            entry_kind = 'scanner'
            if entry_mode == 'random':
                if rng.random() >= random_prob:
                    continue
                score = 0.0
            else:
                p_close = close.iloc[i-1]
                p_high = high.iloc[i-1]
                p_low = low.iloc[i-1]
                p_open = open_p.iloc[i-1]
                p_vol = vol.iloc[i-1]
                is_btc_bull = bool(btc_bull_aligned.iloc[i]) if btc_bull_aligned is not None else True

                pct_24h = 0.0
                if strategy_mode == 'capitulation':
                    min_atr_pct = getattr(cfg, 'STABLECOIN_ATR_THRESHOLD', 0.3)
                    atr_pct_bar = (atr_val / p_close * 100.0) if p_close > 0 else 0.0
                    if atr_pct_bar < min_atr_pct:
                        continue
                    bars_24h = 24 if interval == '1h' else 96
                    max_dump = getattr(cfg, 'MAX_24H_DUMP_PCT', -18.0)
                    max_high_dump = getattr(cfg, 'MAX_24H_HIGH_DUMP_PCT', max_dump)
                    pump_penalty = 0.0
                    valid_long_24h = True
                    if i - 1 >= bars_24h and close.iloc[i - 1 - bars_24h] > 0:
                        pct_24h = ((p_close - close.iloc[i - 1 - bars_24h]) / close.iloc[i - 1 - bars_24h]) * 100.0
                        if pct_24h < max_dump or pct_24h > getattr(cfg, 'PARABOLIC_PUMP_MAX_PCT', 25.0):
                            valid_long_24h = False
                        elif pct_24h > 15.0:
                            pump_penalty = -20.0
                    if valid_long_24h and i >= bars_24h:
                        hi_24h = float(high.iloc[i - bars_24h:i].max())
                        if hi_24h > 0 and ((p_close - hi_24h) / hi_24h) * 100.0 < max_high_dump:
                            valid_long_24h = False

                    best_candidates = []  # (score, side, kind, atr_to_use, tf_to_use)

                    # A. Long Capitulation (always on Spot; gated on Futures by FUTURES_ENABLE_CAPITULATION_LONG)
                    run_cap_long = (not self.is_futures) or bool(getattr(cfg, 'FUTURES_ENABLE_CAPITULATION_LONG', False))
                    if run_cap_long and valid_long_24h and (not self.is_futures or self.direction in ('long_only', 'both')):
                        l_score = 0.0
                        l_atr = atr_val
                        l_tf = interval
                        if not (dual_tf and symbol in one_hour_only):
                            bb_low_val = bb_low_series.iloc[i-1]
                            if not np.isnan(bb_low_val) and p_close <= bb_low_val:
                                rsi_val = rsi_series.iloc[i-1]
                                v_ma = vol_ma.iloc[i-1]
                                v_ratio = p_vol / v_ma if (not np.isnan(v_ma) and v_ma > 0) else 1.0
                                stretch_pct = ((ema21.iloc[i-1] - p_close) / p_close) * 100.0 if p_close > 0 else 0.0
                                is_bull = p_close >= (ema200.iloc[i-1] * 0.992)

                                if interval == '15m':
                                    rsi_bull, st_bull, vr_bull = 25.0, 2.0, 1.5
                                    rsi_bear, st_bear, vr_bear = 20.0, 3.2, 2.0
                                else:
                                    rsi_bull, st_bull, vr_bull = 26.0, 2.0, 1.5
                                    rsi_bear, st_bear, vr_bear = 20.0, 4.0, 2.0

                                if rsi_val <= rsi_bear and stretch_pct >= st_bear and v_ratio >= vr_bear:
                                    l_score = 85.0 + pump_penalty
                                elif is_bull and rsi_val <= rsi_bull and stretch_pct >= st_bull and v_ratio >= vr_bull:
                                    l_score = 78.0 + pump_penalty
                                elif rsi_val <= 28.0 and stretch_pct >= 1.5 and v_ratio >= 1.2:
                                    l_score = 62.0 + pump_penalty
                                else:
                                    l_score = 20.0 + pump_penalty

                        allow_1h_fallback = (symbol in one_hour_only) or (pct_24h <= -1.5)
                        if l_score < self.min_score and df_1h is not None and allow_1h_fallback and getattr(curr_time, 'minute', -1) == 0:
                            prev_1h_ts = curr_time - pd.Timedelta(hours=1)
                            if prev_1h_ts in df_1h.index:
                                row_1h = df_1h.loc[prev_1h_ts]
                                s_1h = float(row_1h['score'])
                                atr_1h = float(row_1h['atr'])
                                if s_1h >= self.min_score and not np.isnan(atr_1h) and atr_1h > 0:
                                    l_score = s_1h
                                    l_atr = atr_1h
                                    l_tf = '1h'

                        high_thresh = float(getattr(cfg, 'HIGH_SCORE_THRESHOLD', 85))
                        fund_ok = True if fund_ffill is None else (float(fund_ffill.iloc[i-1]) <= 0.05)
                        block_bear_long = (
                            self.is_futures
                            and getattr(cfg, 'FUTURES_BLOCK_LONGS_IN_BEAR_BTC', True)
                            and btc_bull_aligned is not None
                            and (not is_btc_bull)
                        )
                        if (
                            l_score >= self.min_score
                            and fund_ok
                            and (not block_bear_long)
                            and (btc_bull_aligned is None or is_btc_bull or l_score >= high_thresh)
                        ):
                            best_candidates.append((l_score, 'LONG', 'scanner', l_atr, l_tf))

                    # B. Futures Extreme Climax Short (gated by FUTURES_ENABLE_CLIMAX_SHORT + BTC Bull block)
                    if self.is_futures and bool(getattr(cfg, 'FUTURES_ENABLE_CLIMAX_SHORT', False)) and self.direction in ('short_only', 'both'):
                        block_bull = getattr(cfg, 'FUTURES_BLOCK_SHORTS_IN_BULL_BTC', True)
                        if not (block_bull and btc_bull_aligned is not None and is_btc_bull):
                            bb_up_val = bb_up_series.iloc[i-1]
                            rsi_val = rsi_series.iloc[i-1]
                            v_ma = vol_ma.iloc[i-1]
                            v_ratio = p_vol / v_ma if (not np.isnan(v_ma) and v_ma > 0) else 1.0
                            stretch_up = ((p_close - ema21.iloc[i-1]) / p_close) * 100.0 if p_close > 0 else 0.0
                            req_st_up = 3.8 if interval == '15m' else 4.8
                            max_sh_pump = float(getattr(cfg, 'FUTURES_SHORT_MAX_24H_PUMP_PCT', 14.0))
                            lo_24h = float(low.iloc[max(0, i - bars_24h):i].min()) if i >= bars_24h else p_low
                            pump_lo = ((p_close - lo_24h) / lo_24h * 100.0) if lo_24h > 0 else 0.0
                            fund_now = 0.0 if fund_ffill is None else float(fund_ffill.iloc[i-1])
                            if (
                                not np.isnan(bb_up_val)
                                and p_close >= bb_up_val
                                and rsi_val >= 83.0
                                and stretch_up >= req_st_up
                                and v_ratio >= 2.2
                                and -18.0 <= pct_24h <= max_sh_pump
                                and pump_lo <= (max_sh_pump + 4.0)
                                and fund_now >= -0.03
                            ):
                                s_sc = 86.0 + (3.0 if fund_now >= 0.03 else 0.0)
                                if s_sc >= self.min_score:
                                    best_candidates.append((s_sc, 'SHORT', 'scanner', atr_val, interval))

                    # B2. Hybrid v5C Funding-Squeeze Contrarian (Futures Only, 1h closed bars, Tier-1 Majors)
                    if (
                        self.is_futures
                        and getattr(cfg, 'ENABLE_FUNDING_SQUEEZE_ENGINE', True)
                        and fund_ffill is not None
                        and (interval == '1h' or getattr(curr_time, 'minute', -1) == 0)
                    ):
                        cta_majors_fs = set(getattr(cfg, 'CTA_FUTURES_MAJORS', []) or [])
                        fs_maj_ok = (not getattr(cfg, 'FUNDING_SQUEEZE_MAJORS_ONLY', True)) or (not cta_majors_fs) or (symbol in cta_majors_fs)
                        max_fs_atr = float(getattr(cfg, 'FUNDING_SQUEEZE_MAX_ATR_PCT', 2.5) or 0.0)
                        if fs_maj_ok and (max_fs_atr <= 0 or atr_pct_bar <= max_fs_atr):
                            fn_fs = float(fund_ffill.iloc[i - 1])
                            fs_rsi = float(rsi_series.iloc[i - 1])
                            bb_lo_fs = bb_low_series.iloc[i - 1]
                            bb_up_fs = bb_up_series.iloc[i - 1]
                            fs_crash = abs(float(getattr(cfg, 'FUNDING_SQUEEZE_CRASH_GUARD_PCT', 22.0) or 22.0))
                            hi24_fs = float(high.iloc[max(0, i - bars_24h):i].max()) if i >= bars_24h else p_high
                            dd24_fs = ((p_close - hi24_fs) / hi24_fs * 100.0) if hi24_fs > 0 else 0.0
                            if (
                                self.direction in ('long_only', 'both')
                                and fn_fs <= float(getattr(cfg, 'FUNDING_SQUEEZE_LONG_MAX_PCT', -0.030))
                                and not np.isnan(bb_lo_fs)
                                and p_close <= bb_lo_fs
                                and fs_rsi <= float(getattr(cfg, 'FUNDING_SQUEEZE_LONG_MAX_RSI', 32.0))
                                and -fs_crash <= pct_24h <= fs_crash
                                and dd24_fs >= -fs_crash
                            ):
                                best_candidates.append((82.0 + min(abs(fn_fs) * 40.0, 5.0), 'LONG', 'scanner', atr_val, '1h'))
                            elif (
                                bool(getattr(cfg, 'FUNDING_SQUEEZE_ENABLE_SHORT', False))
                                and self.direction in ('short_only', 'both')
                                and (btc_bull_aligned is None or not is_btc_bull)
                                and fn_fs >= float(getattr(cfg, 'FUNDING_SQUEEZE_SHORT_MIN_PCT', 0.035))
                                and not np.isnan(bb_up_fs)
                                and p_close >= bb_up_fs
                                and fs_rsi >= float(getattr(cfg, 'FUNDING_SQUEEZE_SHORT_MIN_RSI', 70.0))
                                and -18.0 <= pct_24h <= float(getattr(cfg, 'FUTURES_SHORT_MAX_24H_PUMP_PCT', 14.0))
                            ):
                                best_candidates.append((82.0 + min(fn_fs * 40.0, 5.0), 'SHORT', 'scanner', atr_val, '1h'))

                    # C. 4h Multi-Speed CTA Trend Rider (Breakout LONG / Breakdown SHORT)
                    if df_4h_cta is not None and curr_time in df_4h_cta.index:
                        r4 = df_4h_cta.loc[curr_time]
                        fc4 = float(r4['forecast'])
                        atr4_v = float(r4['atr4'])
                        c4_v = float(r4['close'])
                        min_fc = float(getattr(cfg, 'CTA_MIN_FORECAST', 0.85) or 0.85)
                        min_cta_atr = float(getattr(cfg, 'CTA_MIN_ATR_PCT', 1.15) or 0.4)
                        majors = set(getattr(cfg, 'CTA_SPOT_MAJORS', [
                            'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT', 'DOGEUSDT',
                            'ADAUSDT', 'AVAXUSDT', 'LINKUSDT', 'AAVEUSDT', 'LTCUSDT', 'DOTUSDT',
                            'NEARUSDT', 'ATOMUSDT', 'APTUSDT', 'SUIUSDT', 'ARBUSDT',
                            'BCHUSDT', 'UNIUSDT', 'TRXUSDT', 'ETCUSDT', 'FILUSDT', 'OPUSDT',
                            'INJUSDT', 'FETUSDT', 'HBARUSDT',
                        ]))
                        fut_majors = set(getattr(cfg, 'CTA_FUTURES_MAJORS', []) or [])
                        spot_ok = self.is_futures or (not getattr(cfg, 'CTA_SPOT_MAJORS_ONLY', True)) or (symbol in majors)
                        fut_ok = (not self.is_futures) or (not getattr(cfg, 'CTA_FUTURES_MAJORS_ONLY', True)) or (not fut_majors) or (symbol in fut_majors)
                        if fut_ok and not np.isnan(fc4) and not np.isnan(atr4_v) and atr4_v > 0 and c4_v > 0 and (atr4_v / c4_v * 100.0) >= min_cta_atr and not np.isnan(r4['hi_chan']):
                            req_tbr = bool(getattr(cfg, 'CTA_REQUIRE_TAKER_BUY_CONFIRM', False)) and ('tbr4' in df_4h_cta.columns)
                            tbr_v = float(r4['tbr4']) if req_tbr else 0.5
                            if spot_ok and (not self.is_futures or self.direction in ('long_only', 'both')):
                                if (btc_bull_aligned is None or is_btc_bull) and fc4 >= min_fc and c4_v > float(r4['hi_chan']) and c4_v > float(r4['ema200']) and ((not req_tbr) or tbr_v >= 0.50):
                                    best_candidates.append((90.0 + min(abs(fc4), 6.0), 'LONG', 'cta_trend', atr4_v, '4h'))
                            if self.is_futures and self.direction in ('short_only', 'both'):
                                fund_now = 0.0 if fund_ffill is None else float(fund_ffill.iloc[i-1])
                                if (btc_bull_aligned is None or not is_btc_bull) and fc4 <= -min_fc and c4_v < float(r4['lo_chan']) and c4_v < float(r4['ema200']) and fund_now >= -0.025 and ((not req_tbr) or tbr_v <= 0.50):
                                    best_candidates.append((90.0 + min(abs(fc4), 6.0), 'SHORT', 'cta_trend', atr4_v, '4h'))

                    if not best_candidates:
                        continue
                    best_candidates.sort(key=lambda x: x[0], reverse=True)
                    score, entry_side, entry_kind, atr_val, entry_tf = best_candidates[0]
                else:
                    # Hard Block: Doji filter
                    c_range = p_high - p_low
                    if c_range > 0 and (abs(p_close - p_open) / c_range) < 0.15:
                        continue

                    # Hard Block: EMA9 slope
                    ema9_val = ema9.iloc[i-1]
                    ema9_prev = ema9.iloc[i-3]
                    if (ema9_val - ema9_prev) / ema9_prev < -0.001:
                        continue

                    # Scoring rules (same as scanner.py, minus order-book / pump-penalty components)
                    score = 0.0
                    # 1. EMA alignment
                    if ema9.iloc[i-1] > ema21.iloc[i-1] > ema50.iloc[i-1]:
                        score += 25.0
                    elif ema9.iloc[i-1] > ema21.iloc[i-1]:
                        score += 15.0

                    # 2. RSI band: reward true breakout momentum (55-68) instead of sluggish consolidation
                    rsi_val = rsi_series.iloc[i-1]
                    if 55 <= rsi_val <= 68:
                        score += 25.0
                    elif 48 <= rsi_val < 55:
                        score += 15.0
                    elif 68 < rsi_val <= 73:
                        score += 10.0
                    elif 73 < rsi_val <= 75:
                        score += 0.0
                    elif rsi_val > 75:
                        score -= 20.0
                    else:
                        score -= 15.0

                    # 3. Volume surge
                    v_ma = vol_ma.iloc[i-1]
                    v_ratio = p_vol / v_ma if (not np.isnan(v_ma) and v_ma > 0) else 1.0
                    if v_ratio >= 2.0:
                        score += 25.0
                    elif v_ratio >= 1.5:
                        score += 15.0
                    elif v_ratio < 1.0:
                        score -= 10.0

                    # 4. Breakout
                    recent_20_h = high.iloc[i-21:i-1].max()
                    if p_close > recent_20_h:
                        b_dist = p_close - recent_20_h
                        b_ratio = b_dist / atr_val
                        if b_ratio >= 0.2:
                            score += 25.0
                        else:
                            score += 10.0

                    if score < self.min_score:
                        continue

            # Enter at next bar's open with entry slippage
            entry_market_price = curr_bar['open']
            is_short_entry = (entry_side == 'SHORT')
            entry_price_net = entry_market_price * (1 - self.slippage_pct if is_short_entry else 1 + self.slippage_pct)

            sl, tp, _, _ = compute_stops(cfg, entry_kind, entry_market_price, atr_val, side=entry_side)  # same as live
            margin_cap = min(self.trade_size_usdt, self.capital * (0.92 if self.is_futures else 0.95))
            notional_cap = margin_cap * self.leverage
            if self.use_risk_sizing:
                risk_pct = float(
                    getattr(cfg, 'CTA_RISK_PER_TRADE_PCT', 3.5)
                    if entry_kind == 'cta_trend'
                    else getattr(cfg, 'MAX_RISK_PER_TRADE_PCT', 2.5)
                )
                sl_dist_pct = abs(entry_market_price - sl) / max(entry_market_price, 1e-9)
                target_notional = (self.capital * (risk_pct / 100.0)) / max(sl_dist_pct, 1e-6)
                notional_size = min(target_notional, notional_cap)
                margin_size = notional_size / max(self.leverage, 1.0)
            else:
                margin_size = margin_cap
                notional_size = notional_cap

            min_notional = 5.25 if self.is_futures else 11.0
            min_margin = (min_notional / max(self.leverage, 1.0)) if self.is_futures else 5.0
            if notional_size < min_notional or margin_size < min_margin:
                continue

            qty = notional_size / entry_price_net

            position = {
                'symbol': symbol,
                'side': entry_side,
                'kind': entry_kind,
                'leverage': self.leverage,
                'atr': atr_val,
                'margin_usdt': margin_size,
                'funding_usdt': 0.0,
                'entry_time': curr_time,
                'entry_idx': i,
                'entry_price': entry_market_price,
                'entry_price_net': entry_price_net,
                'qty': qty,
                'stop_loss': sl,
                'take_profit': tp,
                'sl_pct': abs(entry_market_price - sl) / entry_market_price * 100.0,
                'tp_pct': abs(tp - entry_market_price) / entry_market_price * 100.0,
                'highest': entry_market_price,
                'lowest': entry_market_price,
                'score': score,
                'be_activated': False,
                'tf': entry_tf
            }

            # The entry bar's own range counts: we buy at its open, so its low can hit the stop.
            # (Older versions skipped this, which silently removed some quick stop-outs.)
            if _check_entry_bar:
                try_exit(i, curr_bar, curr_time)

        # Force close open position at the end of data if any
        if position is not None:
            last_bar = df.iloc[-1]
            last_time = df.index[-1]
            exit_market_price = last_bar['close']
            is_short_end = (position.get('side', 'LONG') == 'SHORT')
            exit_price_net = exit_market_price * (1 + self.slippage_pct if is_short_end else 1 - self.slippage_pct)

            trade_val_entry = position['entry_price_net'] * position['qty']
            trade_val_exit = exit_price_net * position['qty']

            fee_entry = trade_val_entry * self.fee_pct
            fee_exit = trade_val_exit * self.fee_pct
            total_fees = fee_entry + fee_exit
            funding_usdt = float(position.get('funding_usdt', 0.0))

            gross_end = (trade_val_entry - trade_val_exit) if is_short_end else (trade_val_exit - trade_val_entry)
            price_pnl_usdt = gross_end - total_fees
            pnl_usdt = price_pnl_usdt + funding_usdt
            margin_used = max(position.get('margin_usdt', trade_val_entry / max(self.leverage, 1.0)), 1e-9)
            pnl_pct = (pnl_usdt / margin_used) * 100.0

            self.capital += price_pnl_usdt

            self.trades.append({
                'symbol': symbol,
                'side': position.get('side', 'LONG'),
                'kind': position.get('kind', 'scanner'),
                'strategy': 'cta_trend' if position.get('kind') == 'cta_trend' else ('climax_short' if is_short_end else 'capitulation_long'),
                'leverage': round(float(position.get('leverage', self.leverage) or 1.0), 2),
                'margin_usdt': round(margin_used, 4),
                'entry_time': position['entry_time'],
                'exit_time': last_time,
                'bars_held': len(df) - 1 - position['entry_idx'],
                'entry_price': position['entry_price'],
                'exit_price': exit_market_price,
                'exit_reason': 'END_OF_DATA',
                'pnl_usdt': pnl_usdt,
                'pnl_pct': pnl_pct,
                'funding_usdt': round(funding_usdt, 4),
                'highest_reached_pct': (position['highest'] - position['entry_price']) / position['entry_price'] * 100.0,
                'lowest_reached_pct': (position['lowest'] - position['entry_price']) / position['entry_price'] * 100.0,
                'score': position['score'],
                'sl_pct': position['sl_pct'],
                'tp_pct': position['tp_pct'],
                'capital_after': self.capital
            })
            position = None

        return self.compute_metrics()

    def compute_metrics(self) -> dict:
        if not self.trades:
            return {'total_trades': 0, 'error': 'No trades executed during backtest period.'}

        df_t = pd.DataFrame(self.trades)
        wins = df_t[df_t['pnl_usdt'] > 0]
        losses = df_t[df_t['pnl_usdt'] <= 0]

        total_trades = len(df_t)
        win_count = len(wins)
        loss_count = len(losses)
        win_rate = (win_count / total_trades) * 100.0

        gross_profit = float(wins['pnl_usdt'].sum()) if win_count > 0 else 0.0
        gross_loss = float(abs(losses['pnl_usdt'].sum())) if loss_count > 0 else 0.0
        net_profit = gross_profit - gross_loss
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')

        # Accounting Invariant Assertion: tracked equity must exactly equal initial_capital + net_profit
        expected_capital = round(self.initial_capital + net_profit, 2)
        actual_capital = round(self.capital, 2)
        if abs(actual_capital - expected_capital) > 0.02:
            raise AssertionError(
                f"Accounting mismatch in StrategyBacktester: tracked capital=${actual_capital:.2f} "
                f"does not match initial capital (${self.initial_capital:.2f}) + net P&L (${net_profit:.2f}) "
                f"= expected ${expected_capital:.2f} (delta: ${actual_capital - expected_capital:+.2f})."
            )

        avg_win = float(wins['pnl_pct'].mean()) if win_count > 0 else 0.0
        avg_loss = float(abs(losses['pnl_pct'].mean())) if loss_count > 0 else 0.0
        payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else 0.0

        # Expectancy = (Win% * AvgWin) - (Loss% * AvgLoss)
        expectancy = ((win_rate / 100.0) * avg_win) - (((100 - win_rate) / 100.0) * avg_loss)

        # Drawdown: use bar-by-bar equity (includes intra-trade mark-to-market)
        # so that every intratrade adverse excursion is captured, not just
        # closed-trade equity snapshots.
        if self._equity_curve:
            eq = pd.Series([self.initial_capital] + self._equity_curve)
        else:
            eq = pd.Series([self.initial_capital] + df_t['capital_after'].tolist())
        peaks = eq.cummax()
        drawdowns = (eq - peaks) / peaks.replace(0, 1) * 100.0
        max_drawdown = abs(drawdowns.min())

        # Sharpe & Sortino (trade-level approximations).
        # These are computed from per-trade returns scaled by sqrt(trades/year).
        # For a proper portfolio-level Sharpe, use periodic (e.g. daily) returns
        # from the mark-to-market equity curve, including flat periods.
        returns = df_t['pnl_pct'] / 100.0
        mean_ret = returns.mean()
        std_ret = returns.std()
        downside_dev = float(np.sqrt(np.mean(np.minimum(returns.values, 0.0) ** 2)))

        trades_per_year = total_trades * 365.0 / (self.period_days or 90.0)
        annual_factor = math.sqrt(trades_per_year)
        sharpe = (mean_ret / std_ret * annual_factor) if (std_ret and std_ret > 0) else 0.0
        sortino = (mean_ret / downside_dev * annual_factor) if downside_dev > 0 else 0.0

        bar_min = getattr(self, '_bar_minutes', 15)
        liq_count = int((df_t['reason'] == 'LIQUIDATION').sum()) if 'reason' in df_t.columns else 0

        strategy_breakdown = {}
        if 'strategy' in df_t.columns:
            for s_key, grp in df_t.groupby('strategy'):
                gw = grp[grp['pnl_usdt'] > 0]
                gl = grp[grp['pnl_usdt'] <= 0]
                gp_s = float(gw['pnl_usdt'].sum()) if len(gw) > 0 else 0.0
                gl_s = float(abs(gl['pnl_usdt'].sum())) if len(gl) > 0 else 0.0
                strategy_breakdown[str(s_key)] = {
                    'trades': int(len(grp)),
                    'win_rate_pct': round(len(gw) / max(len(grp), 1) * 100.0, 2),
                    'profit_factor': round(gp_s / gl_s, 2) if gl_s > 0 else float('inf'),
                    'expectancy_pct': round(float(grp['pnl_pct'].mean()), 2),
                    'net_profit_usdt': round(gp_s - gl_s, 2),
                    'liquidations': int((grp['reason'] == 'LIQUIDATION').sum()) if 'reason' in grp.columns else 0,
                }

        return {
            'initial_capital': self.initial_capital,
            'final_capital': round(self.capital, 2),
            'net_profit_usdt': round(net_profit, 2),
            'net_return_pct': round(((self.capital - self.initial_capital) / self.initial_capital) * 100.0, 2),
            'total_trades': total_trades,
            'win_rate_pct': round(win_rate, 2),
            'win_count': win_count,
            'loss_count': loss_count,
            'liquidations': liq_count,
            'profit_factor': round(profit_factor, 2),
            'max_drawdown_pct': round(max_drawdown, 2),
            'sharpe_ratio': round(sharpe, 2),
            'sortino_ratio': round(sortino, 2),
            'avg_win_pct': round(avg_win, 2),
            'avg_loss_pct': round(avg_loss, 2),
            'payoff_ratio': round(payoff_ratio, 2),
            'expectancy_pct': round(expectancy, 2),
            'avg_bars_held': round(df_t['bars_held'].mean(), 1),
            'avg_hold_minutes': round(df_t['bars_held'].mean() * bar_min, 1),
            'bar_minutes': bar_min,
            'strategy_breakdown': strategy_breakdown,
        }


def random_baseline(symbol: str, df: pd.DataFrame, actual_trades: list, n_runs: int,
                    capital: float, trade_size: float, min_score: float = None, seed: int = 42,
                    interval: str = '15m', market: str = None, leverage: float = None,
                    enable_cta_trend: bool = None, funding_series: pd.Series = None) -> dict:
    """Run `n_runs` backtests with RANDOM entries (same exits, fees, slippage, leverage, and funding), calibrated to
    take about as many trades as the real strategy did. Tells you whether the signal beats coin-flip entries."""
    n_actual = len(actual_trades)
    if n_actual == 0:
        return {}
    in_pos = sum(t['bars_held'] for t in actual_trades)
    eligible = max(len(df) - 55 - in_pos - 4 * n_actual, 1)
    prob = min(n_actual / eligible, 1.0)

    nets, exps, counts = [], [], []
    for k in range(n_runs):
        bt = StrategyBacktester(
            initial_capital=capital, trade_size_usdt=trade_size, min_score=min_score,
            market=market, leverage=leverage, enable_cta_trend=enable_cta_trend,
        )
        m = bt.run(
            symbol, df, entry_mode='random', random_prob=prob, seed=seed + k,
            interval=interval, funding_series=funding_series,
        )
        if 'error' in m:
            continue
        nets.append(m['net_return_pct'])
        exps.append(float(np.mean([t['pnl_pct'] for t in bt.trades])))
        counts.append(m['total_trades'])
    return {'runs': len(nets), 'prob': prob, 'nets': nets, 'exps': exps, 'counts': counts}


def print_config():
    trig = exit_triggers(cfg)
    print("-" * 65)
    print(" EFFECTIVE SETTINGS (same helpers as the live bot)")
    print(f"  Entry threshold : score >= {getattr(cfg, 'MIN_SCORE_TO_TRADE', 60)} (override with --min_score)")
    if getattr(cfg, 'SCANNER_USE_ATR_STOPS', True):
        print(f"  Stop loss       : ATR x{getattr(cfg, 'SCANNER_ATR_SL_MULTIPLIER', 3.0)}, "
              f"clamped to {getattr(cfg, 'MIN_SL_PCT', 1.5)}%..{getattr(cfg, 'SCANNER_MAX_STOP_LOSS_PCT', 3.5)}% below entry")
        print(f"  Take profit     : ATR x{getattr(cfg, 'SCANNER_ATR_TP_MULTIPLIER', 4.0)}, at least {getattr(cfg, 'MIN_TP_PCT', 0)}% above entry")
    else:
        print(f"  Stop / Take     : fixed -{getattr(cfg, 'SCANNER_STOP_LOSS_PCT', 2.5)}% / +{getattr(cfg, 'SCANNER_TAKE_PROFIT_PCT', 5.0)}%")
    print(f"  Break-even arms : +{trig['be_trigger_pct']:.1f}% (stop moves to entry +{trig['fees_pct']:.1f}%)")
    print(f"  Trailing arms   : +{trig['trail_trigger_pct']:.1f}% peak, offset {getattr(cfg, 'SCANNER_TRAILING_OFFSET', 1.2)}%")
    h = getattr(cfg, 'MAX_SCANNER_HOLD_HOURS', 8)
    print(f"  Timeouts        : after {h}h exit if a candle closes below EMA21; hard exit at {2 * h}h")
    print("-" * 65)


def print_report(symbol: str, metrics: dict):
    print("\n" + "=" * 65)
    print(f"       BACKTEST RESULTS REPORT: {symbol}")
    print("=" * 65)
    if 'error' in metrics:
        print(f"[-] {metrics['error']}")
        print("=" * 65 + "\n")
        return

    print(f" Initial Capital : ${metrics['initial_capital']:,.2f}")
    print(f" Final Capital   : ${metrics['final_capital']:,.2f}")
    print(f" Net Profit      : ${metrics['net_profit_usdt']:+,.2f} ({metrics['net_return_pct']:+.2f}%)")
    print(f" Total Trades    : {metrics['total_trades']} (Wins: {metrics['win_count']}, Losses: {metrics['loss_count']}, Liquidations: {metrics.get('liquidations', 0)})")
    print(f" Win Rate        : {metrics['win_rate_pct']:.2f}%")
    print(f" Profit Factor   : {metrics['profit_factor']:.2f}")
    print(f" Max Drawdown    : {metrics['max_drawdown_pct']:.2f}%")
    print(f" Sharpe Ratio    : {metrics['sharpe_ratio']:.2f}")
    print(f" Sortino Ratio   : {metrics['sortino_ratio']:.2f}")
    print(f" Avg Win / Loss  : {metrics['avg_win_pct']:+.2f}% / -{metrics['avg_loss_pct']:.2f}%")
    print(f" Payoff Ratio    : {metrics['payoff_ratio']:.2f}")
    print(f" Trade Expectancy: {metrics['expectancy_pct']:+.2f}% per trade (net of fees and slippage)")
    if metrics.get('strategy_breakdown'):
        print(" Per-Strategy Breakdown:")
        for sk, sv in metrics['strategy_breakdown'].items():
            print(f"   - {sk:<18}: {sv['trades']:>3} trades | WR {sv['win_rate_pct']:>5.1f}% | PF {sv['profit_factor']:>5.2f} | Net ${sv['net_profit_usdt']:+7.2f}")
    bar_min = metrics.get('bar_minutes', 15)
    hold_mins = metrics['avg_bars_held'] * bar_min
    if hold_mins >= 60:
        print(f" Avg Hold Time   : {hold_mins / 60:.1f} hours ({metrics['avg_bars_held']:.1f} bars × {bar_min}m)")
    else:
        print(f" Avg Hold Time   : {hold_mins:.0f} mins ({metrics['avg_bars_held']:.1f} bars × {bar_min}m)")
    print(f" Sharpe / Sortino: {metrics['sharpe_ratio']:.2f} / {metrics['sortino_ratio']:.2f}  (trade-level approx.)")
    print("=" * 65 + "\n")


def print_baseline(metrics: dict, base: dict):
    if not base or not base.get('runs'):
        print("[-] Baseline skipped (no trades).")
        return
    nets = np.array(base['nets'])
    exps = np.array(base['exps'])
    actual = metrics['net_return_pct']
    beat = float(np.mean(nets >= actual)) * 100.0
    print("-" * 65)
    print(f" RANDOM-ENTRY BASELINE ({base['runs']} runs, same exits/costs, ~{np.mean(base['counts']):.0f} trades each)")
    print(f"  Expectancy / trade : mean {exps.mean():+.2f}%   (strategy: {metrics['expectancy_pct']:+.2f}%)")
    print(f"  Net return         : mean {nets.mean():+.1f}%, 5th-95th pct {np.percentile(nets, 5):+.1f}% .. {np.percentile(nets, 95):+.1f}%"
          f"   (strategy: {actual:+.1f}%)")
    print(f"  Random runs that did at least as well as the strategy: {beat:.0f}%")
    print("  -> If that share is large, the entry signal is not adding anything over coin-flip entries.")
    print("-" * 65 + "\n")


def main():
    parser = argparse.ArgumentParser(description="CryptoBot Strategy Backtester")
    parser.add_argument("--symbol", type=str, default="SOLUSDT", help="Binance trading pair (e.g. SOLUSDT, BTCUSDT)")
    parser.add_argument("--days", type=int, default=60, help="Days of historical data to backtest")
    parser.add_argument("--interval", type=str, default="15m", help="Candle interval (15m, 1h, etc.)")
    parser.add_argument("--capital", type=float, default=1000.0, help="Starting simulated capital in USDT")
    parser.add_argument("--trade_size", type=float, default=100.0, help="Trade size in USDT per order")
    parser.add_argument("--min_score", type=float, default=None, help="Entry score threshold (default: MIN_SCORE_TO_TRADE from config.py)")
    parser.add_argument("--baseline", type=int, default=0, help="Also run N random-entry baselines with the same exits/costs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the baseline")
    parser.add_argument("--market", choices=['spot', 'futures'], default=None, help="Market mode: 'spot' or 'futures'")
    parser.add_argument("--leverage", type=float, default=None, help="Futures leverage (default: FUTURES_LEVERAGE)")
    parser.add_argument("--cta_trend", action='store_true', help="Force-enable 4h Multi-Speed CTA Trend Rider")
    parser.add_argument("--no_cta_trend", action='store_true', help="Force-disable 4h Multi-Speed CTA Trend Rider")
    parser.add_argument("--refresh", action='store_true', help="Re-download data even if cached")
    args = parser.parse_args()

    try:
        df = fetch_historical_candles(args.symbol, interval=args.interval, days=args.days,
                                      refresh=args.refresh)
        btc_df = None
        if getattr(cfg, 'ENABLE_BTC_REGIME_FILTER', True):
            if args.symbol == 'BTCUSDT':
                btc_df = df
            else:
                try:
                    btc_df = fetch_historical_candles('BTCUSDT', interval=args.interval, days=args.days, refresh=False)
                except Exception:
                    btc_df = None
        cta_override = False if args.no_cta_trend else (True if args.cta_trend else None)
        tester = StrategyBacktester(
            initial_capital=args.capital, trade_size_usdt=args.trade_size,
            min_score=args.min_score, market=args.market, leverage=args.leverage,
            enable_cta_trend=cta_override,
        )
        fund_s = fetch_historical_funding(args.symbol, days=args.days, refresh=args.refresh) if tester.is_futures else None
        print_config()
        if args.min_score is not None:
            print(f" (using --min_score {args.min_score})")
        metrics = tester.run(args.symbol, df, interval=args.interval, btc_df=btc_df, funding_series=fund_s)
        print_report(args.symbol, metrics)
        if args.baseline > 0 and 'error' not in metrics:
            base = random_baseline(args.symbol, df, tester.trades, args.baseline,
                                   args.capital, args.trade_size, args.min_score, args.seed,
                                   interval=args.interval, market=args.market, leverage=args.leverage,
                                   enable_cta_trend=cta_override, funding_series=fund_s)
            print_baseline(metrics, base)
    except Exception as e:
        print(f"[ERROR] Backtest failed: {e}")

if __name__ == "__main__":
    main()
