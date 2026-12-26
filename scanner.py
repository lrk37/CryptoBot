"""
scanner.py — Dynamic All-Market Scanner
========================================
Features & Improvements:
  - Scans all tradeable USDT pairs on Binance Spot
  - BTC Market Regime Filter (1h EMA20 check)
  - Fully Auditable Score Math (raw_score, pump_penalty, final_score)
  - Option B Graduated Orderbook Scoring (<0.8 block, 1.0-1.2:+3, 1.2-1.5:+6, 1.5-2.0:+8, >2.0:+10)
  - Tiered 24h Pump Penalty (-5, -10, -20, >20% hard block)
  - Last-closed-candle analysis for Doji & pattern checks
  - Volatility-adjusted breakout quality (Breakout / ATR >= 0.2)
"""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Dict
import pandas as pd
import numpy as np

log = logging.getLogger(__name__)

@dataclass
class ScanResult:
    symbol: str
    score: float
    raw_score: float
    pump_penalty: float
    reason: str
    close_price: float
    rsi: float
    volume_ratio: float
    pct_change_24h: float
    atr: float
    breakout_atr_ratio: float
    bid_ask_ratio: float
    last_closed_time: int
    ema_score: float = 0.0
    rsi_score: float = 0.0
    vol_score: float = 0.0
    breakout_score: float = 0.0
    ob_score: float = 0.0
    rs_30d: float = 0.0
    candidate_type: str = "standard"
    timeframe: str = "15m"
    side: str = "LONG"
    is_aplus: bool = False


class MarketScanner:
    def __init__(self, exchange, cfg):
        self.exchange = exchange
        self.cfg = cfg
        self._btc_regime_cache = None
        self._btc_cache_time = 0
        self._btc_cache_hour = -1
        self._btc_rs_cache = None
        self._btc_rs_cache_time = 0.0
        self._scan_kline_cache = threading.local()

    def check_btc_regime(self) -> str:
        """Returns 'BULLISH' if last closed BTC candle >= regime EMA (default 4h EMA180), otherwise 'BEARISH' (fails closed)."""
        if not getattr(self.cfg, 'ENABLE_BTC_REGIME_FILTER', True):
            return "BULLISH"

        now = time.time()
        curr_hour = int(now // 3600)
        ttl = getattr(self.cfg, 'BTC_REGIME_CACHE_SEC', 300)
        if self._btc_regime_cache and (now - self._btc_cache_time < ttl) and self._btc_cache_hour == curr_hour:
            return self._btc_regime_cache

        try:
            is_fut = (getattr(self.cfg, 'TRADING_MARKET', 'spot') == 'futures')
            interval = (
                getattr(self.cfg, 'FUTURES_BTC_REGIME_INTERVAL', '4h')
                if is_fut else getattr(self.cfg, 'BTC_REGIME_INTERVAL', '4h')
            )
            ema_period = int(
                getattr(self.cfg, 'FUTURES_BTC_REGIME_EMA_PERIOD', 180)
                if is_fut else getattr(self.cfg, 'BTC_REGIME_EMA_PERIOD', 180)
            )
            limit = max(ema_period + 300, 500)
            df = self.exchange.get_candles('BTCUSDT', interval=interval, limit=limit)
            if df is None or len(df) < ema_period + 1:
                log.warning(
                    f"[BTC REGIME] Insufficient BTC candles ({0 if df is None else len(df)} < {ema_period + 1}) "
                    f"- failing closed (BEARISH)"
                )
                return "BEARISH"

            # Exclude still-forming candle so regime is evaluated strictly on completed candles
            df_closed = df.iloc[:-1] if len(df) >= 2 else df
            ema_series = df_closed['close'].ewm(span=ema_period, adjust=False).mean()

            btc_price = float(df_closed['close'].iloc[-1])
            ema_val = float(ema_series.iloc[-1])

            status = "BULLISH" if btc_price >= ema_val else "BEARISH"
            self._btc_regime_cache = status
            self._btc_cache_time = now
            self._btc_cache_hour = curr_hour

            log.info(f"[BTC REGIME] BTC={btc_price:.0f} EMA{ema_period}={ema_val:.0f} -> {status}")
            return status
        except Exception as e:
            log.warning(f"[BTC REGIME] Check failed: {e} - failing closed (BEARISH)")
            return "BEARISH"

    def scan_market(self, active_symbols: List[str] = None, btc_regime: str = None) -> List[ScanResult]:
        """Scan all tradeable USDT pairs and return top candidates ordered by score."""
        active_symbols = set(active_symbols or [])
        start_time = time.time()
        log.info("[SCANNER] Starting full market scan...")

        try:
            all_symbols = self.exchange.get_all_usdt_symbols()
        except Exception as e:
            log.error(f"[SCANNER] Failed to fetch symbol list: {e}")
            return []

        is_fut = str(getattr(self.cfg, 'TRADING_MARKET', 'spot') or 'spot').strip().lower() == 'futures'
        blacklist = set(getattr(self.cfg, 'SNIPE_BLACKLIST', []))
        # BNBUSDT stays blacklisted on Spot to protect BNB fee reserves; USD-M Futures pays fees in USDT.
        if is_fut:
            blacklist.discard('BNBUSDT')
        known_stable_prefixes = {'USD', 'EUR', 'GBP', 'DAI', 'BUSD', 'USDC', 'USDT', 'TUSD', 'FDUSD', 'RLUSD', 'USDS', 'USDP', 'AEUR', 'EURI'}
        candidates = []
        for s in all_symbols:
            if s in blacklist or s in active_symbols:
                continue
            base = s.removesuffix('USDT')
            if base in known_stable_prefixes or base.startswith('USD') or base.endswith('USD'):
                continue
            candidates.append(s)

        log.info(f"[SCANNER] {len(candidates)} tradeable USDT pairs (after blacklist/stablecoin filter)")

        # Step 1: Pre-filter illiquid coins using a single batch API call
        passed_prefilter = []
        min_vol = getattr(self.cfg, 'MIN_SCAN_VOLUME_USDT', 5000000)
        tickers_24h = self.exchange.get_24h_tickers()

        for sym in candidates:
            try:
                t = tickers_24h.get(sym)
                if not t:
                    continue
                vol_24h = float(t.get('quoteVolume', 0))
                if vol_24h < min_vol:
                    continue
                passed_prefilter.append(sym)
            except Exception:
                continue

        log.info(f"[SCANNER] {len(passed_prefilter)} passed volume pre-filter (>= ${min_vol:,.0f} USDT)")

        # Keep the MOST LIQUID pairs when capping. (Previously the cap kept whichever pairs Binance listed first.)
        passed_prefilter.sort(key=lambda s: float((tickers_24h.get(s) or {}).get('quoteVolume', 0) or 0), reverse=True)
        max_scan = getattr(self.cfg, 'MAX_SCAN_CANDIDATES', 60)
        passed_prefilter = passed_prefilter[:max_scan]

        # Pin validated CTA majors so quiet weekends or meme-coin volume surges never crowd majors out of the Top N
        if getattr(self.cfg, 'ENABLE_CTA_TREND_ENGINE', False):
            pin_list = []
            if is_fut and getattr(self.cfg, 'CTA_FUTURES_MAJORS_ONLY', False):
                pin_list = list(getattr(self.cfg, 'CTA_FUTURES_MAJORS', []) or [])
            elif (not is_fut) and getattr(self.cfg, 'CTA_SPOT_MAJORS_ONLY', False):
                pin_list = list(getattr(self.cfg, 'CTA_SPOT_MAJORS', []) or [])
            if pin_list:
                avail_set = set(candidates)
                pinned = [
                    m for m in pin_list
                    if m in avail_set and m not in passed_prefilter and m in tickers_24h
                ]
                if pinned:
                    passed_prefilter.extend(pinned)
                    log.info(f"[SCANNER] Pinned {len(pinned)} CTA major(s) outside Top-{max_scan} volume window: {', '.join(pinned)}")

        self._last_tickers_24h = tickers_24h
        results = []
        min_score_cfg = getattr(self.cfg, 'MIN_SCORE_TO_TRADE', 60)
        def _call_analyze(sym_name: str):
            if btc_regime is not None:
                try:
                    return self._analyze_symbol(sym_name, btc_regime=btc_regime)
                except TypeError:
                    pass
            return self._analyze_symbol(sym_name)

        max_workers = int(getattr(self.cfg, 'SCANNER_MAX_WORKERS', 6) or 1)
        if max_workers > 1 and len(passed_prefilter) > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(passed_prefilter))) as pool:
                analyzed = list(pool.map(_call_analyze, passed_prefilter))
            for res in analyzed:
                if res and res.score >= min_score_cfg:
                    results.append(res)
        else:
            for sym in passed_prefilter:
                res = _call_analyze(sym)
                if res and res.score >= min_score_cfg:
                    results.append(res)

        # Always prioritize 4h CTA Trend over mean-reversion on BOTH Spot and Futures,
        # and apply 30d Relative Strength vs BTC ranking whenever ENABLE_RS30_RANKING is enabled
        if getattr(self.cfg, 'ENABLE_RS30_RANKING', False):
            results.sort(
                key=lambda x: (
                    1 if getattr(x, 'candidate_type', '') == 'cta_trend' else 0,
                    round(float(getattr(x, 'rs_30d', 0.0) or 0.0), 6),
                    round(float(x.score), 4),
                    float(getattr(x, 'breakout_atr_ratio', 0.0) or 0.0),
                ),
                reverse=True,
            )
        else:
            results.sort(
                key=lambda x: (
                    1 if getattr(x, 'candidate_type', '') == 'cta_trend' else 0,
                    round(float(x.score), 4),
                    float(getattr(x, 'breakout_atr_ratio', 0.0) or 0.0),
                ),
                reverse=True,
            )
        top_n = getattr(self.cfg, 'SCANNER_TOP_N', 5)
        final_results = results[:top_n]

        elapsed = time.time() - start_time
        log.info(f"[SCANNER] Scan complete in {elapsed:.1f}s - {len(final_results)} candidates")
        for r in final_results:
            side_tag = f"[{getattr(r, 'side', 'LONG')}] " if getattr(self.cfg, 'TRADING_MARKET', 'spot') == 'futures' else ""
            log.info(f"  -> {side_tag}{r.symbol}: Score={r.score:.0f} (Raw={r.raw_score:.0f}, Pen={r.pump_penalty:.0f}) | Price={r.close_price:.6f} | 24h={r.pct_change_24h:+.2f}% - {r.reason}")

        return final_results

    def _is_1h_window_fresh(self) -> bool:
        """Return False during the second half of the hour when closed 1h signals exceed MAX_SIGNAL_AGE_SEC."""
        base_max_age = float(getattr(self.cfg, 'MAX_SIGNAL_AGE_SEC', 0) or 0)
        if base_max_age <= 0:
            return True
        max_1h_age = max(base_max_age, 1800.0)
        return (time.time() % 3600.0) <= max_1h_age

    def _is_4h_window_fresh(self) -> bool:
        """Return True within 45 minutes of a 4h UTC candle close (00:00, 04:00, 08:00, 12:00, 16:00, 20:00)."""
        base_max_age = float(getattr(self.cfg, 'MAX_SIGNAL_AGE_SEC', 0) or 0)
        if base_max_age <= 0:
            return True
        max_4h_age = max(base_max_age, 2700.0)
        return (time.time() % 14400.0) <= max_4h_age

    def _get_btc_30d_return(self) -> Optional[float]:
        """Return closed-candle 30-day BTC return (cached 1h) for causal cross-sectional RS30 ranking."""
        now = time.time()
        if self._btc_rs_cache is not None and (now - self._btc_rs_cache_time) < 3600.0:
            return self._btc_rs_cache
        try:
            df_b = self.exchange.get_candles('BTCUSDT', interval='1d', limit=36)
            if df_b is None or len(df_b) < 32:
                return None
            closed_b = df_b.iloc[:-1] if len(df_b) >= 2 else df_b
            if len(closed_b) < 31:
                return None
            c_now = float(closed_b['close'].iloc[-1])
            c_30 = float(closed_b['close'].iloc[-31])
            if c_30 > 0:
                ret = (c_now - c_30) / c_30
                self._btc_rs_cache = ret
                self._btc_rs_cache_time = now
                return ret
        except Exception as e:
            log.debug(f"[SCANNER RS30] BTC 30d lookup skipped: {e}")
        return None

    def _get_candles_cached(self, symbol: str, interval: str, limit: int, cache: Optional[dict] = None):
        """Fetch candles using a per-symbol scan cache so 1h klines are never requested 3x in one scan."""
        if cache is None:
            cache = getattr(self._scan_kline_cache, 'cache', None)
        if cache is not None:
            key = (symbol, interval)
            cached = cache.get(key)
            if cached is not None and len(cached) >= min(limit, 50):
                return cached
        df = self.exchange.get_candles(symbol, interval=interval, limit=limit)
        if cache is not None and df is not None:
            cache[(symbol, interval)] = df
        return df

    def _analyze_cta_trend_4h(self, symbol: str, is_futures: bool, direction: str) -> Optional[ScanResult]:
        """Multi-Speed 4h CTA Trend Rider (Man AHL / Carver 3-Speed EWMA + 20d Donchian + Chandelier ATR)."""
        if not getattr(self.cfg, 'ENABLE_CTA_TREND_ENGINE', False):
            return None
        if not is_futures and getattr(self.cfg, 'CTA_SPOT_MAJORS_ONLY', True):
            majors = set(getattr(self.cfg, 'CTA_SPOT_MAJORS', [
                'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT', 'DOGEUSDT',
                'ADAUSDT', 'AVAXUSDT', 'LINKUSDT', 'AAVEUSDT', 'LTCUSDT', 'DOTUSDT',
                'NEARUSDT', 'ATOMUSDT', 'APTUSDT', 'SUIUSDT', 'ARBUSDT',
                'BCHUSDT', 'UNIUSDT', 'TRXUSDT', 'ETCUSDT', 'FILUSDT', 'OPUSDT',
                'INJUSDT', 'FETUSDT', 'HBARUSDT',
            ]))
            if symbol not in majors:
                return None
        if is_futures and getattr(self.cfg, 'CTA_FUTURES_MAJORS_ONLY', False):
            fut_majors = set(getattr(self.cfg, 'CTA_FUTURES_MAJORS', []) or [])
            if fut_majors and symbol not in fut_majors:
                return None
        try:
            tf = getattr(self.cfg, 'CTA_TREND_INTERVAL', '4h')
            donch_bars = max(20, int(getattr(self.cfg, 'CTA_DONCHIAN_BARS', 120) or 120))
            req_bars = max(220, donch_bars + 90)
            df = self.exchange.get_candles(symbol, interval=tf, limit=max(500, req_bars + 10))
            if df is None or len(df) < req_bars:
                return None
            if not isinstance(df.index, pd.DatetimeIndex):
                return None
            df_closed = df.iloc[:-1] if len(df) >= 2 else df
            if len(df_closed) < 205:
                return None
            # Guard against simplified unit-test stubs that return 15m/1h frames regardless of requested interval
            bar_span = df_closed.index[-1] - df_closed.index[-2]
            if bar_span < pd.Timedelta(hours=3, minutes=50):
                return None

            close = df_closed['close']
            high = df_closed['high']
            low = df_closed['low']
            vol = df_closed['volume']
            last_close = float(close.iloc[-1])
            if last_close <= 0:
                return None
            last_closed_time = int(df_closed.index[-1].timestamp())

            tr = pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs(),
            ], axis=1).max(axis=1)
            atr_series = tr.ewm(alpha=1 / 14, adjust=False).mean()
            atr_val = float(atr_series.iloc[-1])
            min_cta_atr_pct = float(getattr(self.cfg, 'CTA_MIN_ATR_PCT', 1.15) or 0.4)
            if np.isnan(atr_val) or atr_val <= 0 or (atr_val / last_close * 100.0) < min_cta_atr_pct:
                return None

            # 3-speed ATR-normalized EWMA forecast (Option A / Option S-A: 8/32, 16/64, 32/128 on both Spot & Futures)
            from risk_manager import cta_ewma_speeds
            atr_safe = atr_series.replace(0, np.nan)
            forecast = float(sum(
                w * (close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()) / atr_safe
                for fast, slow, w in cta_ewma_speeds(self.cfg)
            ).iloc[-1])
            if np.isnan(forecast):
                return None

            ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])
            hi_chan = float(high.iloc[-(donch_bars + 1):-1].max())
            lo_chan = float(low.iloc[-(donch_bars + 1):-1].min())
            min_fc = float(getattr(self.cfg, 'CTA_MIN_FORECAST', 0.85) or 0.85)

            t_side = None
            if direction in ('both', 'long_only') and forecast >= min_fc and last_close > hi_chan and last_close > ema200:
                t_side = 'LONG'
            elif is_futures and direction in ('both', 'short_only') and forecast <= -min_fc and last_close < lo_chan and last_close < ema200:
                t_side = 'SHORT'
            if t_side is None:
                return None

            # Upgrade C: Free 4h taker-buy order-flow confirmation (column 9 of klines; respected on both Spot & Futures when enabled)
            tbr_val = None
            if (
                getattr(self.cfg, 'CTA_REQUIRE_TAKER_BUY_CONFIRM', False)
                and 'tb_base' in df_closed.columns
            ):
                v_last = float(vol.iloc[-1])
                tb_last = float(df_closed['tb_base'].iloc[-1])
                if v_last > 0 and not np.isnan(tb_last):
                    tbr_val = tb_last / v_last
                    if t_side == 'LONG' and tbr_val < 0.50:
                        log.debug(f"[SCANNER CTA 4H] {symbol} LONG skipped - weak taker buy ratio ({tbr_val:.3f} < 0.50)")
                        return None
                    if t_side == 'SHORT' and tbr_val > 0.50:
                        log.debug(f"[SCANNER CTA 4H] {symbol} SHORT skipped - weak taker sell ratio ({tbr_val:.3f} > 0.50)")
                        return None

            # Forming-bar chase / reversal guard
            curr_px = float(df['close'].iloc[-1])
            if t_side == 'LONG' and (curr_px > last_close * 1.015 or curr_px < last_close * 0.990):
                return None
            if t_side == 'SHORT' and (curr_px < last_close * 0.985 or curr_px > last_close * 1.010):
                return None

            if getattr(self.cfg, 'ENABLE_LISTING_AGE_FILTER', True) and hasattr(self.exchange, 'get_listing_age_days'):
                min_age = int(getattr(self.cfg, 'MIN_LISTING_AGE_DAYS', 60) or 0)
                if min_age > 0:
                    age_d = self.exchange.get_listing_age_days(symbol, min_days=min_age)
                    if age_d is None or age_d < min_age:
                        return None

            max_spread = float(getattr(self.cfg, 'MAX_SPREAD_PCT', 0.25) or 0.25)
            if hasattr(self.exchange, 'get_spread_pct'):
                try:
                    if float(self.exchange.get_spread_pct(symbol)) > max_spread:
                        return None
                except Exception:
                    return None

            if t_side == 'SHORT' and getattr(self.cfg, 'ENABLE_FUTURES_CONFIRMATION', True) and hasattr(self.exchange, 'get_futures_sentiment'):
                try:
                    f_sent = self.exchange.get_futures_sentiment(symbol, period='4h')
                    if f_sent and f_sent.get('available') and float(f_sent.get('funding_pct', 0.0) or 0.0) < -0.025:
                        return None
                except Exception:
                    pass

            rsi_s = close.diff()
            g = rsi_s.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
            ls = (-rsi_s.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
            rsi_val = float((100.0 - 100.0 / (1.0 + g / ls.replace(0, np.nan))).fillna(50.0).iloc[-1])
            vol_ma = float(vol.rolling(20).mean().iloc[-1])
            vol_ratio = float(vol.iloc[-1] / vol_ma) if vol_ma > 0 else 1.0
            ref_24h = float(close.iloc[-7]) if len(close) >= 7 else last_close
            pct_24h = ((last_close - ref_24h) / ref_24h * 100.0) if ref_24h > 0 else 0.0

            # Wilder ADX(14) on closed 4h bars to detect A+ high-conviction trend alignment
            up_m = high.diff()
            dn_m = -low.diff()
            pdm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=df_closed.index)
            mdm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=df_closed.index)
            atr_safe = atr_series.replace(0, np.nan)
            pdi = 100.0 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
            mdi = 100.0 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
            dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
            adx_val = float(dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0.0).iloc[-1])
            is_aplus = bool(abs(forecast) >= 1.6 and vol_ratio >= 1.5 and adx_val >= 25.0)

            # 30-day directional Relative Strength vs BTC (strongest longs / weakest shorts; works on both Spot & Futures)
            rs_30d = 0.0
            if getattr(self.cfg, 'ENABLE_RS30_RANKING', False) and symbol != 'BTCUSDT' and len(close) >= 182:
                btc_ret = self._get_btc_30d_return()
                c_30 = float(close.iloc[-181])
                if btc_ret is not None and c_30 > 0:
                    coin_ret = (last_close - c_30) / c_30
                    rs_30d = (coin_ret - btc_ret) if t_side == 'LONG' else -(coin_ret - btc_ret)

            # 4h CTA scores 90..96 so Tier-1 multi-day trends ALWAYS outrank 1h mean-reversion signals (matching 2Y/6Y backtests)
            score = round(90.0 + min(abs(forecast), 6.0), 2)
            label = "20d Donchian breakout" if t_side == 'LONG' else "20d Donchian breakdown"
            aplus_tag = " [A+]" if is_aplus else ""
            rs_tag = f", RS30={rs_30d * 100:+.1f}%" if getattr(self.cfg, 'ENABLE_RS30_RANKING', False) else ""
            tbr_tag = f", TBR={tbr_val:.2f}" if tbr_val is not None else ""
            return ScanResult(
                symbol=symbol,
                score=score,
                raw_score=score,
                pump_penalty=0.0,
                reason=f"CTA 4h Trend {t_side}{aplus_tag} ({label}, Forecast={forecast:+.2f}, ADX={adx_val:.0f}, Vol={vol_ratio:.1f}x{rs_tag}{tbr_tag})",
                close_price=curr_px,
                rsi=rsi_val,
                volume_ratio=vol_ratio,
                pct_change_24h=pct_24h,
                atr=atr_val,
                breakout_atr_ratio=round(abs(forecast), 3),
                bid_ask_ratio=1.0,
                last_closed_time=last_closed_time,
                ema_score=35.0,
                rsi_score=25.0,
                vol_score=26.0,
                breakout_score=round(min(abs(forecast), 6.0), 2),
                ob_score=0.0,
                rs_30d=round(rs_30d, 6),
                candidate_type="cta_trend",
                timeframe=tf,
                side=t_side,
                is_aplus=is_aplus,
            )
        except Exception as e:
            log.debug(f"[SCANNER CTA 4H] {symbol} skipped: {e}")
            return None

    def _is_regime_allowed(self, cand: ScanResult, btc_regime: Optional[str], is_futures: bool) -> bool:
        if not btc_regime or cand is None:
            return True
        c_side = str(getattr(cand, 'side', 'LONG') or 'LONG').upper()
        c_type = str(getattr(cand, 'candidate_type', 'standard') or 'standard')
        high_thresh = float(getattr(self.cfg, 'HIGH_SCORE_THRESHOLD', 85))
        if c_type == 'cta_trend':
            if c_side == 'LONG' and btc_regime != 'BULLISH':
                return False
            if c_side == 'SHORT' and btc_regime != 'BEARISH':
                return False
            return True
        if c_type == 'funding_squeeze':
            # Hybrid v5C: Short-Squeeze LONGs allowed in any regime; Long-Squeeze SHORTs strictly Bear-gated
            if c_side == 'SHORT' and btc_regime != 'BEARISH':
                return False
            return True
        if c_side == 'SHORT' and btc_regime == 'BULLISH' and getattr(self.cfg, 'FUTURES_BLOCK_SHORTS_IN_BULL_BTC', True):
            return False
        if is_futures and c_side == 'LONG' and btc_regime == 'BEARISH' and getattr(self.cfg, 'FUTURES_BLOCK_LONGS_IN_BEAR_BTC', True):
            return False
        if btc_regime == 'BEARISH' and not (
            getattr(self.cfg, 'STRATEGY_MODE', 'capitulation') == 'capitulation' and cand.score >= high_thresh
        ):
            return False
        return True

    def _analyze_symbol(self, symbol: str, btc_regime: str = None) -> Optional[ScanResult]:
        default_tf = getattr(self.cfg, 'SCANNER_INTERVAL', '15m')
        dual_tf = getattr(self.cfg, 'ENABLE_DUAL_TIMEFRAME', True)
        one_hour_only = set(getattr(self.cfg, 'ONE_HOUR_ONLY_SYMBOLS', []))
        min_score = getattr(self.cfg, 'MIN_SCORE_TO_TRADE', 75)
        is_futures = str(getattr(self.cfg, 'TRADING_MARKET', 'spot') or 'spot').lower() == 'futures'
        direction = str(getattr(self.cfg, 'FUTURES_DIRECTION', 'both') or 'both').lower() if is_futures else 'long_only'

        self._scan_kline_cache.cache = {}
        try:
            run_cap_long = (
                bool(getattr(self.cfg, 'FUTURES_ENABLE_CAPITULATION_LONG', False))
                if is_futures
                else bool(getattr(self.cfg, 'SPOT_ENABLE_CAPITULATION_LONG', False))
            )
            best_long = None
            if run_cap_long and direction in ('both', 'long_only'):
                if dual_tf and symbol in one_hour_only:
                    if self._is_1h_window_fresh():
                        best_long = self._analyze_symbol_tf(symbol, '1h')
                else:
                    res = self._analyze_symbol_tf(symbol, default_tf)
                    best_long = res
                    if dual_tf and default_tf == '15m' and (res is None or res.score < min_score):
                        if self._is_1h_window_fresh():
                            pct_hint = None
                            t_map = getattr(self, '_last_tickers_24h', None) or {}
                            if symbol in t_map:
                                try:
                                    pct_hint = float((t_map.get(symbol) or {}).get('priceChangePercent', 0.0) or 0.0)
                                except (TypeError, ValueError):
                                    pct_hint = None
                            dip_24h = res.pct_change_24h if res is not None else pct_hint
                            if dip_24h is None or dip_24h <= -1.5:
                                res_1h = self._analyze_symbol_tf(symbol, '1h')
                                if res_1h and res_1h.score >= min_score:
                                    best_long = res_1h

            best_short = None
            if (
                is_futures
                and bool(getattr(self.cfg, 'FUTURES_ENABLE_CLIMAX_SHORT', False))
                and direction in ('both', 'short_only')
                and getattr(self.cfg, 'STRATEGY_MODE', 'capitulation') == 'capitulation'
            ):
                t_map = getattr(self, '_last_tickers_24h', None) or {}
                vol_24h = 0.0
                if symbol in t_map:
                    try:
                        vol_24h = float((t_map.get(symbol) or {}).get('quoteVolume', 0.0) or 0.0)
                    except (TypeError, ValueError):
                        vol_24h = 0.0
                min_short_vol = float(getattr(self.cfg, 'FUTURES_SHORT_MIN_VOLUME_USDT', 50_000_000) or 0.0)
                # Only evaluate Shorts when 24h volume passes the stricter $50M major-coin floor (or when t_map wasn't populated in direct unit tests)
                if not t_map or vol_24h >= min_short_vol:
                    if dual_tf and symbol in one_hour_only:
                        if self._is_1h_window_fresh():
                            best_short = self._analyze_short_climax_tf(symbol, '1h')
                    else:
                        s_res = self._analyze_short_climax_tf(symbol, default_tf)
                        best_short = s_res
                        if dual_tf and default_tf == '15m' and (s_res is None or s_res.score < min_score):
                            if self._is_1h_window_fresh():
                                s_1h = self._analyze_short_climax_tf(symbol, '1h')
                                if s_1h and s_1h.score >= min_score:
                                    best_short = s_1h

            candidates_out = [c for c in (best_long, best_short) if c is not None]
            if (
                is_futures
                and getattr(self.cfg, 'ENABLE_FUNDING_SQUEEZE_ENGINE', False)
                and getattr(self.cfg, 'STRATEGY_MODE', 'capitulation') == 'capitulation'
                and self._is_1h_window_fresh()
            ):
                fs_res = self._analyze_funding_squeeze_1h(
                    symbol, direction=direction, btc_regime=btc_regime
                )
                if fs_res is not None:
                    candidates_out.append(fs_res)
            if getattr(self.cfg, 'ENABLE_CTA_TREND_ENGINE', False) and self._is_4h_window_fresh():
                cta_res = self._analyze_cta_trend_4h(symbol, is_futures=is_futures, direction=direction)
                if cta_res is not None:
                    candidates_out.append(cta_res)
            if btc_regime:
                candidates_out = [c for c in candidates_out if self._is_regime_allowed(c, btc_regime, is_futures)]
            if not candidates_out:
                return None
            candidates_out.sort(
                key=lambda x: (
                    1 if getattr(x, 'candidate_type', '') == 'cta_trend' else 0,
                    round(float(x.score), 4),
                    float(getattr(x, 'breakout_atr_ratio', 0.0) or 0.0),
                ),
                reverse=True,
            )
            return candidates_out[0]
        finally:
            self._scan_kline_cache.cache = None

    def _analyze_funding_squeeze_1h(
        self, symbol: str, direction: str = 'both', btc_regime: Optional[str] = None,
        kline_cache: Optional[dict] = None,
    ) -> Optional[ScanResult]:
        """Hybrid v5C: Crash-Safe Perpetual Funding-Squeeze Contrarian on closed 1h bars (Tier-1 Majors).

        - Short-Squeeze LONG (73.9% WR, PF 1.45 in 2Y backtest): 8h-equiv funding <= -0.030% + 1h Close <= Lower BB + RSI <= 32.
        - Long-Squeeze SHORT: Disabled by default (`FUNDING_SQUEEZE_ENABLE_SHORT=False`; 0 trades on majors in 2Y backtest).
        """
        try:
            t_map = getattr(self, '_last_tickers_24h', None) or {}
            cta_majors = set(getattr(self.cfg, 'CTA_FUTURES_MAJORS', []) or [])
            if getattr(self.cfg, 'FUNDING_SQUEEZE_MAJORS_ONLY', True) and cta_majors and symbol not in cta_majors:
                return None
            min_fs_vol = float(getattr(self.cfg, 'FUNDING_SQUEEZE_MIN_VOLUME_USDT', 50_000_000) or 0.0)
            if t_map and symbol not in cta_majors:
                try:
                    vol_24h = float((t_map.get(symbol) or {}).get('quoteVolume', 0.0) or 0.0)
                except (TypeError, ValueError):
                    vol_24h = 0.0
                if vol_24h < min_fs_vol:
                    return None

            # Use finalized/settled fundingRate (1:1 parity with backtest.py) so noisy live predicted
            # spikes right after a settlement boundary (e.g. ATOMUSDT 2026-12-21 01:00 UTC) never fire.
            fund_pct = None
            if hasattr(self.exchange, 'get_settled_funding_8h_equiv_cached'):
                fund_pct = self.exchange.get_settled_funding_8h_equiv_cached(symbol)
            elif hasattr(self.exchange, 'get_funding_8h_equiv_cached'):
                fund_pct = self.exchange.get_funding_8h_equiv_cached(symbol)
            elif hasattr(self.exchange, 'get_futures_sentiment'):
                f_sent = self.exchange.get_futures_sentiment(symbol, period='1h')
                if f_sent and f_sent.get('available'):
                    fund_pct = float(f_sent.get('funding_pct', 0.0) or 0.0)
            if fund_pct is None:
                return None

            long_max_f = float(getattr(self.cfg, 'FUNDING_SQUEEZE_LONG_MAX_PCT', -0.030))
            short_min_f = float(getattr(self.cfg, 'FUNDING_SQUEEZE_SHORT_MIN_PCT', 0.035))
            allow_fs_short = bool(getattr(self.cfg, 'FUNDING_SQUEEZE_ENABLE_SHORT', False))
            fs_side = None
            if direction in ('both', 'long_only') and fund_pct <= long_max_f:
                fs_side = 'LONG'
            elif allow_fs_short and direction in ('both', 'short_only') and fund_pct >= short_min_f and btc_regime != 'BULLISH':
                fs_side = 'SHORT'
            if fs_side is None:
                return None

            limit = getattr(self.cfg, 'SCANNER_CANDLE_LIMIT', 500)
            df = self._get_candles_cached(symbol, '1h', limit, cache=kline_cache)
            if df is None or len(df) < 50:
                return None

            curr_market_price = float(df['close'].iloc[-1])
            df_closed = df.iloc[:-1] if len(df) >= 2 else df
            if len(df_closed) < 40:
                return None

            close = df_closed['close']
            high = df_closed['high']
            low = df_closed['low']
            vol = df_closed['volume']
            last_close = float(close.iloc[-1])
            if last_close <= 0 or len(close) < 25:
                return None
            last_closed_time = int(df_closed.index[-1].timestamp())

            ref_24h = float(close.iloc[-25])
            pct_24h = ((last_close - ref_24h) / ref_24h) * 100.0 if ref_24h > 0 else 0.0
            rolling_24h_high = float(high.iloc[-24:].max())
            rolling_24h_low = float(low.iloc[-24:].min())
            dd_from_high_24h = ((last_close - rolling_24h_high) / rolling_24h_high) * 100.0 if rolling_24h_high > 0 else 0.0
            pump_from_low_24h = ((last_close - rolling_24h_low) / rolling_24h_low) * 100.0 if rolling_24h_low > 0 else 0.0
            crash_lim = abs(float(getattr(self.cfg, 'FUNDING_SQUEEZE_CRASH_GUARD_PCT', 22.0) or 22.0))
            max_short_pump = float(getattr(self.cfg, 'FUTURES_SHORT_MAX_24H_PUMP_PCT', 14.0))

            if fs_side == 'LONG':
                if pct_24h < -crash_lim or dd_from_high_24h < -crash_lim or pct_24h > crash_lim:
                    return None
            else:
                if pct_24h > max_short_pump or pump_from_low_24h > (max_short_pump + 4.0) or pct_24h < -18.0:
                    return None

            # Forming-candle chase/breakdown guard
            live_close = float(df['close'].iloc[-1])
            live_high = float(df['high'].iloc[-1])
            live_low = float(df['low'].iloc[-1])
            max_bounce = float(getattr(self.cfg, 'MAX_FORMING_BOUNCE_PCT', 0.45)) / 100.0
            max_high_b = float(getattr(self.cfg, 'MAX_FORMING_HIGH_PCT', 0.85)) / 100.0
            max_dump = abs(float(getattr(self.cfg, 'MAX_FORMING_DUMP_PCT', -1.20))) / 100.0
            if fs_side == 'LONG':
                if live_close > last_close * (1.0 + max_bounce) or live_high >= last_close * (1.0 + max_high_b):
                    return None
                if live_close < last_close * (1.0 - max_dump):
                    return None
            else:
                if live_close < last_close * (1.0 - max_bounce) or live_low <= last_close * (1.0 - max_high_b):
                    return None
                if live_close > last_close * (1.0 + max_dump):
                    return None

            tr = pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs(),
            ], axis=1).max(axis=1)
            atr_val = float(tr.rolling(14).mean().iloc[-1])
            atr_pct = ((atr_val / last_close) * 100.0) if (last_close > 0 and not np.isnan(atr_val)) else 0.0
            if atr_pct < float(getattr(self.cfg, 'STABLECOIN_ATR_THRESHOLD', 0.3) or 0.3):
                return None

            # Hard Max-ATR% & Stop-Geometry Guard (prevents placing <1.8x ATR stops on 4-5% ATR coins!)
            max_fs_atr = float(getattr(self.cfg, 'FUNDING_SQUEEZE_MAX_ATR_PCT', 2.5) or 0.0)
            if max_fs_atr > 0 and atr_pct > max_fs_atr:
                log.info(f"[SCANNER FS] {symbol} skipped - 1h ATR too volatile ({atr_pct:.2f}% > {max_fs_atr:.2f}%)")
                return None
            min_sl_atr_ratio = float(getattr(self.cfg, 'MIN_SL_ATR_RATIO', 1.8) or 0.0)
            if min_sl_atr_ratio > 0 and atr_pct > 0:
                from risk_manager import compute_stops
                sl_chk, _, _, _ = compute_stops(self.cfg, 'scanner', curr_market_price, atr_val, side=fs_side)
                eff_sl_pct = abs(curr_market_price - sl_chk) / max(curr_market_price, 1e-12) * 100.0
                if eff_sl_pct < (atr_pct * min_sl_atr_ratio):
                    log.info(
                        f"[SCANNER FS] {symbol} skipped - clamped SL {eff_sl_pct:.2f}% < "
                        f"{min_sl_atr_ratio:.1f}x ATR ({atr_pct * min_sl_atr_ratio:.2f}%)"
                    )
                    return None

            bb_mid = float(close.rolling(20).mean().iloc[-1])
            bb_std = float(close.rolling(20).std().iloc[-1])
            if np.isnan(bb_std) or bb_std <= 0:
                return None
            bb_low = bb_mid - 2.0 * bb_std
            bb_up = bb_mid + 2.0 * bb_std

            delta = close.diff()
            avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
            avg_loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
            g_last = float(avg_gain.iloc[-1])
            l_last = float(avg_loss.iloc[-1])
            rsi = (100.0 if g_last > 0.0 else 50.0) if l_last == 0.0 else (100.0 - 100.0 / (1.0 + g_last / l_last))

            max_long_rsi = float(getattr(self.cfg, 'FUNDING_SQUEEZE_LONG_MAX_RSI', 32.0))
            min_short_rsi = float(getattr(self.cfg, 'FUNDING_SQUEEZE_SHORT_MIN_RSI', 70.0))
            if fs_side == 'LONG' and not (last_close <= bb_low and rsi <= max_long_rsi):
                return None
            if fs_side == 'SHORT' and not (last_close >= bb_up and rsi >= min_short_rsi):
                return None

            # Upgrade C: Block crowded 24h OI buildup (> +5%) on 1h FS LONG (6Y Data Lab: PF 0.66 poison bucket)
            max_oi_24h = float(getattr(self.cfg, 'FUNDING_SQUEEZE_MAX_OI_24H_PCT', 5.0) or 0.0)
            if fs_side == 'LONG' and max_oi_24h > 0 and hasattr(self.exchange, 'get_oi_change_24h_pct'):
                try:
                    oi_24h = self.exchange.get_oi_change_24h_pct(symbol)
                    if oi_24h is not None and oi_24h > max_oi_24h:
                        log.info(f"[SCANNER FS] {symbol} skipped - crowded 24h OI buildup ({oi_24h:+.1f}% > +{max_oi_24h:.1f}%)")
                        return None
                except Exception:
                    pass

            # Standard live listing-age (fail-closed), spread, and orderbook wall checks
            if getattr(self.cfg, 'ENABLE_LISTING_AGE_FILTER', True):
                min_age_days = int(getattr(self.cfg, 'MIN_LISTING_AGE_DAYS', 60) or 0)
                if min_age_days > 0 and hasattr(self.exchange, 'get_listing_age_days'):
                    age_days = self.exchange.get_listing_age_days(symbol, min_days=min_age_days)
                    if age_days is None or age_days < min_age_days:
                        return None

            max_spread = float(getattr(self.cfg, 'MAX_SPREAD_PCT', 0.25) or 0.25)
            if hasattr(self.exchange, 'get_spread_pct'):
                try:
                    if float(self.exchange.get_spread_pct(symbol)) > max_spread:
                        return None
                except Exception:
                    return None

            ob_ratio = 1.0
            if hasattr(self.exchange, 'get_orderbook_imbalance'):
                try:
                    ob_ratio = float(self.exchange.get_orderbook_imbalance(symbol, depth=10))
                except Exception:
                    ob_ratio = 0.0
                if fs_side == 'LONG' and ob_ratio < float(getattr(self.cfg, 'MIN_ORDERBOOK_RATIO', 0.70)):
                    return None
                if fs_side == 'SHORT' and (ob_ratio <= 0 or ob_ratio > 2.8):
                    return None

            vol_ma = float(vol.rolling(20).mean().iloc[-1])
            vol_ratio = float(vol.iloc[-1] / vol_ma) if vol_ma > 0 else 1.0
            ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
            stretch_pct = abs(ema21 - last_close) / last_close * 100.0
            # Score 82..87 (below 4h CTA 90..96 so Tier-1 trend waves always keep slot priority)
            score = round(82.0 + min(abs(fund_pct) * 40.0, 5.0), 2)
            aplus_ok = bool(getattr(self.cfg, 'FUNDING_SQUEEZE_APLUS_ENABLED', False))
            is_aplus = bool(aplus_ok and abs(fund_pct) >= 0.060)
            ap_tag = " [A+]" if is_aplus else ""
            label = "Short-Squeeze LONG" if fs_side == 'LONG' else "Long-Squeeze SHORT"

            return ScanResult(
                symbol=symbol,
                score=score,
                raw_score=score,
                pump_penalty=0.0,
                reason=f"Funding {label}{ap_tag} (8hFund={fund_pct:+.3f}%, RSI={rsi:.1f}, Vol={vol_ratio:.1f}x)",
                close_price=curr_market_price,
                rsi=float(rsi),
                volume_ratio=float(vol_ratio),
                pct_change_24h=float(pct_24h),
                atr=float(atr_val),
                breakout_atr_ratio=round(stretch_pct / atr_pct, 3) if atr_pct > 0 else 0.0,
                bid_ask_ratio=round(ob_ratio, 2),
                last_closed_time=last_closed_time,
                ema_score=30.0,
                rsi_score=30.0,
                vol_score=25.0,
                breakout_score=round(min(abs(fund_pct) * 40.0, 8.0), 2),
                ob_score=0.0,
                candidate_type="funding_squeeze",
                timeframe="1h",
                side=fs_side,
                is_aplus=is_aplus,
            )
        except Exception as e:
            log.debug(f"[SCANNER FUNDING SQUEEZE] {symbol} skipped: {e}")
            return None

    def _analyze_short_climax_tf(self, symbol: str, tf: str, kline_cache: Optional[dict] = None) -> Optional[ScanResult]:
        """Validated Futures Extreme Climax Short (RSI >= 83 + Upper BB + Climax Volume + Anti-Squeeze Guards)."""
        try:
            limit = getattr(self.cfg, 'SCANNER_CANDLE_LIMIT', 500)
            df = self._get_candles_cached(symbol, tf, limit, cache=kline_cache)
            if df is None or len(df) < 50:
                return None

            curr_market_price = float(df['close'].iloc[-1])
            df_closed = df.iloc[:-1] if len(df) >= 2 else df
            if len(df_closed) < 40:
                return None

            close = df_closed['close']
            high = df_closed['high']
            low = df_closed['low']
            vol = df_closed['volume']

            last_close = float(close.iloc[-1])
            last_closed_time = int(df_closed.index[-1].timestamp())
            bars_24h = 24 if tf == '1h' else 96
            if len(close) < bars_24h or last_close <= 0:
                return None

            ref_24h = float(close.iloc[-bars_24h - 1]) if len(close) > bars_24h else float(close.iloc[-bars_24h])
            pct_24h = ((last_close - ref_24h) / ref_24h) * 100.0 if ref_24h > 0 else 0.0
            rolling_24h_low = float(low.iloc[-bars_24h:].min())
            pump_from_low_24h = ((last_close - rolling_24h_low) / rolling_24h_low) * 100.0 if rolling_24h_low > 0 else 0.0

            # Anti-Squeeze Guard: never short runaway multi-wave short squeezes (> +14% 24h or > +18% off 24h low)
            max_short_pump = float(getattr(self.cfg, 'FUTURES_SHORT_MAX_24H_PUMP_PCT', 14.0))
            if pct_24h > max_short_pump or pump_from_low_24h > (max_short_pump + 4.0) or pct_24h < -18.0:
                return None

            tr = pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs()
            ], axis=1).max(axis=1)
            atr_val = float(tr.rolling(14).mean().iloc[-1])
            atr_pct = ((atr_val / last_close) * 100.0) if (last_close > 0 and not np.isnan(atr_val)) else 0.0
            if atr_pct < getattr(self.cfg, 'STABLECOIN_ATR_THRESHOLD', 0.3):
                return None
            max_sh_atr = float(getattr(self.cfg, 'FUNDING_SQUEEZE_MAX_ATR_PCT', 2.5) or 0.0)
            if max_sh_atr > 0 and atr_pct > max_sh_atr:
                return None
            min_sl_atr_ratio = float(getattr(self.cfg, 'MIN_SL_ATR_RATIO', 1.8) or 0.0)
            if min_sl_atr_ratio > 0 and atr_pct > 0:
                from risk_manager import compute_stops
                sl_chk, _, _, _ = compute_stops(self.cfg, 'scanner', curr_market_price, atr_val, side='SHORT')
                eff_sl_pct = abs(curr_market_price - sl_chk) / max(curr_market_price, 1e-12) * 100.0
                if eff_sl_pct < (atr_pct * min_sl_atr_ratio):
                    return None

            # Forming-bar guard: skip if move already reversed downward or is actively squeezing higher
            live_close = float(df['close'].iloc[-1])
            live_low = float(df['low'].iloc[-1])
            max_drop_mult = 1.0 - float(getattr(self.cfg, 'MAX_FORMING_BOUNCE_PCT', 0.45)) / 100.0
            max_low_mult = 1.0 - float(getattr(self.cfg, 'MAX_FORMING_HIGH_PCT', 0.85)) / 100.0
            max_squeeze_mult = 1.0 + abs(float(getattr(self.cfg, 'MAX_FORMING_DUMP_PCT', -1.20))) / 100.0
            if live_close < last_close * max_drop_mult or live_low <= last_close * max_low_mult:
                return None
            if live_close > last_close * max_squeeze_mult:
                return None

            ema21 = close.ewm(span=21, adjust=False).mean()
            bb_mid = close.rolling(20).mean().iloc[-1]
            bb_std = close.rolling(20).std().iloc[-1]
            bb_up = bb_mid + 2.0 * bb_std if not np.isnan(bb_std) else last_close * 999.0

            delta = close.diff()
            avg_gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
            avg_loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
            g_last = float(avg_gain.iloc[-1])
            l_last = float(avg_loss.iloc[-1])
            if l_last == 0.0:
                rsi = 100.0 if g_last > 0.0 else 50.0
            else:
                rsi = 100.0 - (100.0 / (1.0 + (g_last / l_last)))

            vol_ma = float(vol.rolling(20).mean().iloc[-1])
            vol_ratio = float(vol.iloc[-1] / vol_ma) if vol_ma > 0 else 1.0
            stretch_up_pct = ((last_close - float(ema21.iloc[-1])) / last_close) * 100.0
            req_stretch = 3.8 if tf == '15m' else 4.8

            if not (last_close >= bb_up and rsi >= 83.0 and stretch_up_pct >= req_stretch and vol_ratio >= 2.2):
                return None

            # Passed Extreme Climax technical gate -> run listing-age (fail-closed), spread, orderbook, and funding checks
            if getattr(self.cfg, 'ENABLE_LISTING_AGE_FILTER', True):
                min_age_days = int(getattr(self.cfg, 'MIN_LISTING_AGE_DAYS', 60) or 0)
                if min_age_days > 0 and hasattr(self.exchange, 'get_listing_age_days'):
                    age_days = self.exchange.get_listing_age_days(symbol, min_days=min_age_days)
                    if age_days is None or age_days < min_age_days:
                        return None

            max_spread = getattr(self.cfg, 'MAX_SPREAD_PCT', 0.25)
            if hasattr(self.exchange, 'get_spread_pct'):
                try:
                    if float(self.exchange.get_spread_pct(symbol)) > max_spread:
                        return None
                except Exception:
                    return None

            try:
                bid_ask = float(self.exchange.get_orderbook_imbalance(symbol, depth=10))
            except Exception:
                bid_ask = 1.0
            # Block shorting into massive 3x+ bid-wall buying imbalance
            if bid_ask <= 0 or bid_ask > 2.8:
                return None

            ema_score = 30.0
            rsi_score = 31.0
            vol_score = 25.0
            ob_score = 3.0 if bid_ask <= 0.85 else 0.0
            reasons = [f"Extreme climax SHORT (RSI={rsi:.1f}, Stretch=+{stretch_up_pct:.2f}%, Vol={vol_ratio:.1f}x)"]

            if getattr(self.cfg, 'ENABLE_FUTURES_CONFIRMATION', True) and hasattr(self.exchange, 'get_futures_sentiment'):
                try:
                    f_sent = self.exchange.get_futures_sentiment(symbol, period=tf)
                except Exception:
                    f_sent = None
                if f_sent and f_sent.get('available'):
                    fund_pct = float(f_sent.get('funding_pct', 0.0) or 0.0)
                    # Never short when funding is deeply negative (trapped shorts fueling an active short squeeze!)
                    if fund_pct < -0.03:
                        log.info(f"[SCANNER] {symbol} ({tf}) SHORT skipped - negative funding squeeze risk ({fund_pct:+.4f}%)")
                        return None
                    if fund_pct >= 0.03:
                        ob_score += 3.0
                        reasons.append(f"Crowded long funding ({fund_pct:+.3f}%)")

            raw_score = ema_score + rsi_score + vol_score + ob_score
            return ScanResult(
                symbol=symbol,
                score=raw_score,
                raw_score=raw_score,
                pump_penalty=0.0,
                reason=", ".join(reasons),
                close_price=curr_market_price,
                rsi=rsi,
                volume_ratio=vol_ratio,
                pct_change_24h=pct_24h,
                atr=atr_val,
                breakout_atr_ratio=round(stretch_up_pct / atr_pct, 3) if atr_pct > 0 else 0.0,
                bid_ask_ratio=round(bid_ask, 2),
                last_closed_time=last_closed_time,
                ema_score=ema_score,
                rsi_score=rsi_score,
                vol_score=vol_score,
                breakout_score=0.0,
                ob_score=ob_score,
                timeframe=tf,
                side="SHORT",
            )
        except Exception as e:
            log.warning(f"[SCANNER SHORT ERROR] Failed to analyze {symbol}: {e}")
            return None

    def _analyze_symbol_tf(self, symbol: str, tf: str, kline_cache: Optional[dict] = None) -> Optional[ScanResult]:
        try:
            limit = getattr(self.cfg, 'SCANNER_CANDLE_LIMIT', 500)
            df = self._get_candles_cached(symbol, tf, limit, cache=kline_cache)

            if df is None or len(df) < 50:
                return None

            # Current live market price
            curr_market_price = float(df['close'].iloc[-1])

            # IMPORTANT: All indicators and patterns are calculated on CLOSED candles only to eliminate repainting
            df_closed = df.iloc[:-1] if len(df) >= 2 else df
            if len(df_closed) < 40:
                return None

            close = df_closed['close']
            high = df_closed['high']
            low = df_closed['low']
            open_p = df_closed['open']
            vol = df_closed['volume']

            last_close = close.iloc[-1]
            last_open = open_p.iloc[-1]
            last_high = high.iloc[-1]
            last_low = low.iloc[-1]
            last_closed_time = int(df_closed.index[-1].timestamp())

            # 24h Percentage Change & Intraday Drawdown from 24h High (24 bars on 1h, 96 bars on 15m)
            strategy_mode = getattr(self.cfg, 'STRATEGY_MODE', 'capitulation')
            bars_24h = 24 if tf == '1h' else 96
            if len(close) > bars_24h:
                ref_24h = close.iloc[-bars_24h - 1]
                pct_24h = ((last_close - ref_24h) / ref_24h) * 100.0 if ref_24h > 0 else 0.0
            elif len(close) == bars_24h:
                ref_24h = close.iloc[-bars_24h]
                pct_24h = ((last_close - ref_24h) / ref_24h) * 100.0 if ref_24h > 0 else 0.0
            else:
                if strategy_mode == 'capitulation':
                    log.info(f"[SCANNER] {symbol} ({tf}) skipped - insufficient 24h candle history ({len(close)} < {bars_24h})")
                    return None
                pct_24h = 0.0

            rolling_24h_high = float(high.iloc[-bars_24h:].max()) if len(high) >= bars_24h else float(high.max())
            dd_from_high_24h = ((last_close - rolling_24h_high) / rolling_24h_high) * 100.0 if rolling_24h_high > 0 else 0.0

            # --- TIERED 24h PUMP & CRASH GUARD ---
            parabolic_max = getattr(self.cfg, 'PARABOLIC_PUMP_MAX_PCT', 25.0)
            max_dump = getattr(self.cfg, 'MAX_24H_DUMP_PCT', -18.0)
            max_high_dump = getattr(self.cfg, 'MAX_24H_HIGH_DUMP_PCT', max_dump)
            pump_penalty = 0.0
            if pct_24h > parabolic_max:
                log.info(f"[SCANNER] {symbol} hard-blocked (parabolic 24h pump = {pct_24h:+.1f}% > {parabolic_max:.0f}%)")
                return None
            if strategy_mode == 'capitulation' and pct_24h < max_dump:
                log.info(f"[SCANNER] {symbol} hard-blocked (falling-knife 24h dump = {pct_24h:+.1f}% < {max_dump:.1f}%)")
                return None
            if strategy_mode == 'capitulation' and dd_from_high_24h < max_high_dump:
                log.info(f"[SCANNER] {symbol} hard-blocked (intraday crash off 24h high = {dd_from_high_24h:+.1f}% < {max_high_dump:.1f}%)")
                return None
            elif pct_24h > 15.0:
                pump_penalty = -20.0
            elif strategy_mode != 'capitulation' and pct_24h > 10.0:
                pump_penalty = -10.0
            elif strategy_mode != 'capitulation' and pct_24h > 6.0:
                pump_penalty = -5.0

            # Calculate indicators on closed bars
            ema9 = close.ewm(span=9, adjust=False).mean()
            ema21 = close.ewm(span=21, adjust=False).mean()
            ema50 = close.ewm(span=50, adjust=False).mean()
            ema200 = close.ewm(span=200, adjust=False).mean()

            # --- HARD BLOCK 1: EMA Slope Check (Breakout mode only) ---
            if strategy_mode != 'capitulation' and len(ema9) >= 3:
                ema9_slope = (ema9.iloc[-1] - ema9.iloc[-3]) / ema9.iloc[-3]
                if ema9_slope < -0.001:  # Allow flat, block falling
                    log.info(f"[SCANNER] {symbol} skipped - EMA9 slope is falling ({ema9_slope:.4f})")
                    return None

            # --- HARD BLOCK 2: Doji Filter on last closed candle (Breakout mode only; hammers are valid in capitulation) ---
            closed_range = last_high - last_low
            if strategy_mode != 'capitulation' and closed_range > 0:
                body_size = abs(last_close - last_open)
                body_ratio = body_size / closed_range
                doji_thresh = getattr(self.cfg, 'DOJI_MAX_BODY_RATIO', 0.15)
                if body_ratio < doji_thresh:
                    log.info(f"[SCANNER] {symbol} skipped - doji on last closed candle (body={body_ratio:.0%} < {doji_thresh:.0%})")
                    return None

            # Calculate ATR & Volatility
            tr = pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs()
            ], axis=1).max(axis=1)
            atr_val = tr.rolling(14).mean().iloc[-1]

            # --- HARD BLOCK 4: Stablecoin & Low-Volatility Filter ---
            min_atr_pct = getattr(self.cfg, 'STABLECOIN_ATR_THRESHOLD', 0.3)
            atr_pct = ((atr_val / last_close) * 100.0) if (last_close > 0 and not np.isnan(atr_val)) else 0.0
            if atr_pct < min_atr_pct:
                log.info(f"[SCANNER] {symbol} skipped - ATR volatility too low ({atr_pct:.3f}% < {min_atr_pct}%)")
                return None

            # RSI Calculation (EWM)
            delta = close.diff()
            gain = delta.clip(lower=0)
            loss = (-delta.clip(upper=0))
            avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
            avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
            rs = avg_gain / avg_loss.replace(0, np.nan)
            rsi = float((100 - 100 / (1 + rs)).fillna(50.0).iloc[-1])

            # Volume Ratio vs 20-candle MA
            vol_ma = vol.rolling(20).mean().iloc[-1]
            vol_ratio = vol.iloc[-1] / vol_ma if vol_ma > 0 else 1.0

            # --- COMPONENT SCORING BREAKDOWN ---
            ema_score = 0.0
            rsi_score = 0.0
            vol_score = 0.0
            breakout_score = 0.0
            breakout_atr_ratio = 0.0
            reasons = []

            if strategy_mode == 'capitulation':
                # Guard against chasing late after bounce OR catching an actively accelerating breakdown
                live_close = float(df['close'].iloc[-1])
                live_high = float(df['high'].iloc[-1])
                max_bounce_mult = 1.0 + float(getattr(self.cfg, 'MAX_FORMING_BOUNCE_PCT', 0.45)) / 100.0
                max_high_mult = 1.0 + float(getattr(self.cfg, 'MAX_FORMING_HIGH_PCT', 0.85)) / 100.0
                max_dump_mult = 1.0 + float(getattr(self.cfg, 'MAX_FORMING_DUMP_PCT', -1.20)) / 100.0
                if last_close > 0 and (live_close > last_close * max_bounce_mult or live_high >= last_close * max_high_mult):
                    log.info(
                        f"[SCANNER] {symbol} ({tf}) skipped - forming candle already bounced "
                        f"(closed={last_close:.4f}, live={live_close:.4f}, high={live_high:.4f})"
                    )
                    return None
                if last_close > 0 and live_close < last_close * max_dump_mult:
                    log.info(
                        f"[SCANNER] {symbol} ({tf}) skipped - forming candle actively breaking down "
                        f"(closed={last_close:.4f}, live={live_close:.4f})"
                    )
                    return None

                bb_mid = close.rolling(20).mean().iloc[-1]
                bb_std = close.rolling(20).std().iloc[-1]
                bb_low = bb_mid - 2.0 * bb_std if not np.isnan(bb_std) else last_close
                stretch_pct = ((ema21.iloc[-1] - last_close) / last_close) * 100.0 if last_close > 0 else 0.0
                breakout_atr_ratio = (stretch_pct / atr_pct) if atr_pct > 0 else 0.0

                is_bull = last_close >= (ema200.iloc[-1] * 0.992)
                if tf == '15m':
                    rsi_bull, st_bull, vr_bull = 25.0, 2.0, 1.5
                    rsi_bear, st_bear, vr_bear = 20.0, 3.2, 2.0
                else:
                    rsi_bull, st_bull, vr_bull = 26.0, 2.0, 1.5
                    rsi_bear, st_bear, vr_bear = 20.0, 4.0, 2.0

                if last_close <= bb_low and rsi <= rsi_bear and stretch_pct >= st_bear and vol_ratio >= vr_bear:
                    ema_score = 30.0
                    rsi_score = 30.0
                    vol_score = 25.0
                    reasons.append(f"Extreme capitulation (RSI={rsi:.1f}, Stretch=-{stretch_pct:.2f}%, Vol={vol_ratio:.1f}x)")
                elif is_bull and last_close <= bb_low and rsi <= rsi_bull and stretch_pct >= st_bull and vol_ratio >= vr_bull:
                    ema_score = 28.0
                    rsi_score = 25.0
                    vol_score = 25.0
                    reasons.append(f"Bull-regime oversold flush (RSI={rsi:.1f}, Stretch=-{stretch_pct:.2f}%, Vol={vol_ratio:.1f}x)")
                elif last_close <= bb_low and rsi <= 28.0 and stretch_pct >= 1.5 and vol_ratio >= 1.2:
                    ema_score = 22.0
                    rsi_score = 20.0
                    vol_score = 20.0
                    reasons.append(f"Moderate oversold flush (RSI={rsi:.1f}, Stretch=-{stretch_pct:.2f}%, Vol={vol_ratio:.1f}x)")
                else:
                    ema_score = 10.0
                    rsi_score = 10.0
                    reasons.append(f"No capitulation setup (RSI={rsi:.1f}, Stretch=-{stretch_pct:.2f}%)")
            else:
                # 1. EMA Alignment
                if ema9.iloc[-1] > ema21.iloc[-1] > ema50.iloc[-1]:
                    ema_score = 25.0
                    reasons.append("Perfect EMA alignment (9>21>50)")
                elif ema9.iloc[-1] > ema21.iloc[-1]:
                    ema_score = 15.0
                    reasons.append("EMA9 > EMA21")

                # 2. Smooth Dynamic RSI Scoring Band: reward true breakout momentum (55-68)
                if 55 <= rsi <= 68:
                    rsi_score = 25.0
                    reasons.append(f"RSI momentum sweet spot ({rsi:.1f})")
                elif 48 <= rsi < 55:
                    rsi_score = 15.0
                    reasons.append(f"RSI building ({rsi:.1f})")
                elif 68 < rsi <= 73:
                    rsi_score = 10.0
                    reasons.append(f"RSI strong but extended ({rsi:.1f})")
                elif 73 < rsi <= 75:
                    rsi_score = 0.0
                    reasons.append(f"RSI approaching overbought ({rsi:.1f})")
                elif rsi > 75:
                    rsi_score = -20.0
                    reasons.append(f"RSI overbought ({rsi:.1f})")
                else:
                    rsi_score = -15.0
                    reasons.append(f"RSI weak ({rsi:.1f})")

                # 3. Volume Surge
                if vol_ratio >= 2.0:
                    vol_score = 25.0
                    reasons.append(f"Huge volume surge ({vol_ratio:.1f}x)")
                elif vol_ratio >= 1.5:
                    vol_score = 15.0
                    reasons.append(f"Solid volume ({vol_ratio:.1f}x)")
                elif vol_ratio < 1.0:
                    vol_score = -10.0
                    reasons.append(f"Low volume ({vol_ratio:.1f}x)")

                # 4. Volatility-Adjusted Breakout Quality (20 bars before the breakout candle)
                recent_20_high = high.iloc[-21:-1].max() if len(high) >= 22 else high.max()

                if last_close > recent_20_high:
                    breakout_dist = last_close - recent_20_high
                    breakout_atr_ratio = (breakout_dist / atr_val) if atr_val > 0 else 0.0

                    if breakout_atr_ratio >= 0.2:
                        breakout_score = 25.0
                        reasons.append(f"Clean 20-bar breakout (dist={breakout_atr_ratio:.2f} ATR)")
                    else:
                        breakout_score = 10.0
                        reasons.append("Minor breakout")

            # Fast-path: in capitulation mode, skip expensive L2 orderbook HTTP calls when candle
            # cannot possibly reach tradeable threshold (max orderbook bonus is +5).
            base_score = ema_score + rsi_score + vol_score + breakout_score + pump_penalty
            if strategy_mode == 'capitulation' and base_score + 5.0 < 60.0:
                return ScanResult(
                    symbol=symbol,
                    score=base_score,
                    raw_score=ema_score + rsi_score + vol_score + breakout_score,
                    pump_penalty=pump_penalty,
                    reason=", ".join(reasons),
                    close_price=curr_market_price,
                    rsi=float(rsi),
                    volume_ratio=float(vol_ratio),
                    pct_change_24h=float(pct_24h),
                    atr=float(atr_val) if not np.isnan(atr_val) else 0.0,
                    breakout_atr_ratio=round(breakout_atr_ratio, 3),
                    bid_ask_ratio=1.0,
                    last_closed_time=last_closed_time,
                    ema_score=ema_score,
                    rsi_score=rsi_score,
                    vol_score=vol_score,
                    breakout_score=breakout_score,
                    ob_score=0.0,
                    timeframe=tf
                )

            # --- HARD BLOCK 3a: Listing Age Filter (fail-closed: skip unseasoned or unverifiable listings) ---
            if strategy_mode == 'capitulation' and getattr(self.cfg, 'ENABLE_LISTING_AGE_FILTER', True):
                min_age_days = int(getattr(self.cfg, 'MIN_LISTING_AGE_DAYS', 60) or 0)
                if min_age_days > 0 and hasattr(self.exchange, 'get_listing_age_days'):
                    age_days = self.exchange.get_listing_age_days(symbol, min_days=min_age_days)
                    if age_days is None or age_days < min_age_days:
                        log.info(f"[SCANNER] {symbol} skipped - new/unverified listing ({age_days}d < {min_age_days}d minimum)")
                        return None

            # --- HARD BLOCK 3b: Bid-Ask Spread Filter (only queried for actual setup candidates) ---
            max_spread = getattr(self.cfg, 'MAX_SPREAD_PCT', 0.25)
            if hasattr(self.exchange, 'get_spread_pct'):
                try:
                    spread_pct = float(self.exchange.get_spread_pct(symbol))
                except Exception:
                    spread_pct = 99.0
                if spread_pct > max_spread:
                    log.info(f"[SCANNER] {symbol} skipped - spread too wide ({spread_pct:.3f}% > {max_spread:.2f}%)")
                    return None

            # --- HARD BLOCK 3c: Orderbook ratio ---
            min_ob = getattr(self.cfg, 'MIN_ORDERBOOK_RATIO', 0.70)
            try:
                ob_ratio = float(self.exchange.get_orderbook_imbalance(symbol, depth=10))
            except Exception:
                ob_ratio = 0.0
            if ob_ratio < min_ob:
                log.info(f"[SCANNER] {symbol} skipped - orderbook ratio ({ob_ratio:.2f} < {min_ob:.2f})")
                return None

            # --- HARD BLOCK 3d & BONUS: Public Futures OI + Funding Confirmation ---
            futures_bonus = 0.0
            if strategy_mode == 'capitulation' and getattr(self.cfg, 'ENABLE_FUTURES_CONFIRMATION', True):
                if hasattr(self.exchange, 'get_futures_sentiment'):
                    try:
                        f_sent = self.exchange.get_futures_sentiment(symbol, period=tf)
                    except Exception:
                        f_sent = None
                    if f_sent and f_sent.get('available'):
                        oi_chg = float(f_sent.get('oi_change_pct', 0.0) or 0.0)
                        fund_pct = float(f_sent.get('funding_pct', 0.0) or 0.0)
                        max_oi_spike = float(getattr(self.cfg, 'FUTURES_MAX_OI_SPIKE_PCT', 5.0))
                        max_fund = float(getattr(self.cfg, 'FUTURES_MAX_FUNDING_PCT', 0.05))
                        oi_flush_thr = float(getattr(self.cfg, 'FUTURES_OI_FLUSH_PCT', -1.5))
                        if oi_chg > max_oi_spike:
                            log.info(
                                f"[SCANNER] {symbol} ({tf}) skipped - Futures OI surging into dump "
                                f"(OI={oi_chg:+.2f}% > +{max_oi_spike:.1f}%, aggressive short/absorption risk)"
                            )
                            return None
                        if fund_pct > max_fund:
                            log.info(
                                f"[SCANNER] {symbol} ({tf}) skipped - Futures funding still overcrowded long "
                                f"(funding={fund_pct:+.4f}% > +{max_fund:.4f}%)"
                            )
                            return None
                        if oi_chg <= oi_flush_thr:
                            futures_bonus += 2.0
                            reasons.append(f"Futures OI flush ({oi_chg:+.1f}%)")
                        if fund_pct <= -0.005:
                            futures_bonus += 2.0
                            reasons.append(f"Neg funding ({fund_pct:+.3f}%)")

            ob_score = 0.0
            if ob_ratio >= 2.0:
                ob_score = 10.0
            elif ob_ratio >= 1.5:
                ob_score = 8.0
            elif ob_ratio >= 1.2:
                ob_score = 6.0
            elif ob_ratio >= 1.0:
                ob_score = 3.0
            if strategy_mode == 'capitulation':
                # Cap combined orderbook + futures bonus at +6 on Tier-2 (base 78 -> max 84 < 85 Bear gate)
                pre_bonus = ema_score + rsi_score + vol_score + breakout_score
                max_total_bonus = 6.0 if pre_bonus < 85.0 else 9.0
                ob_score = min(ob_score + futures_bonus, max_total_bonus)

            # 5. Orderbook / Futures Boost
            if ob_score > 0:
                reasons.append(f"Microstructure boost +{ob_score:.0f} (OB={ob_ratio:.2f})")

            # 6. 24h Pump Penalty
            if pump_penalty < 0:
                reasons.append(f"24h pump penalty ({pump_penalty:+.0f})")

            raw_score = ema_score + rsi_score + vol_score + breakout_score + ob_score
            final_score = raw_score + pump_penalty
            reason_str = ", ".join(reasons)

            return ScanResult(
                symbol=symbol,
                score=final_score,
                raw_score=raw_score,
                pump_penalty=pump_penalty,
                reason=reason_str,
                close_price=curr_market_price,
                rsi=float(rsi),
                volume_ratio=float(vol_ratio),
                pct_change_24h=float(pct_24h),
                atr=float(atr_val) if not np.isnan(atr_val) else 0.0,
                breakout_atr_ratio=round(breakout_atr_ratio, 3),
                bid_ask_ratio=round(ob_ratio, 2),
                last_closed_time=last_closed_time,
                ema_score=ema_score,
                rsi_score=rsi_score,
                vol_score=vol_score,
                breakout_score=breakout_score,
                ob_score=ob_score,
                timeframe=tf,
                is_aplus=bool(strategy_mode == 'capitulation' and rsi <= 20.0 and vol_ratio >= 2.2),
            )

        except Exception as e:
            log.warning(f"[SCANNER ERROR] Failed to analyze {symbol}: {e}")
            return None
