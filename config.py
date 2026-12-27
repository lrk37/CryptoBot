"""
=============================================================
  CRYPTOBOT — Configuration
=============================================================
  ⚠️  WARNING: Crypto trading carries significant risk.
      Start on TESTNET. Only risk what you can afford to lose.
=============================================================
  STRATEGY: Option S-A (4h CTA+ Trend Rider) on Spot & Futures
  - Spot (1x Long-Only, T3): 4h Multi-Speed CTA+ Trend (fc8, 3.5x init SL /
    2.8x rolling Chandelier, 60% right-tail TP, RS30, TBR >= 0.50) across
    25 verified majors (excl. BNBUSDT to protect the 0.075% BNB fee reserve),
    4h BTC EMA180 regime gate, 3 slots, 2.5%/3.5% A+ risk sizing, 7.5% open
    risk cap, 35.0% peak DD kill-switch, Maker exits, 1h Capitulation OFF
  - USD-M Futures (3x/5x A+ Isolated): 4h CTA+ LONG/SHORT across 26 majors
    + 1h Funding-Squeeze LONG, 1.8%/2.5% risk, 5.5% open risk cap, 32.0% DD
  - 6% daily circuit breaker & 4h consecutive loss protection
=============================================================
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- 1. API, Market Mode & Environment Credentials (Safe Default: Spot + Testnet) ---
# Set TRADING_MARKET='spot' (default) or 'futures' (USD-M Perpetual Futures with separate state files)
TRADING_MARKET = os.getenv('TRADING_MARKET', 'spot').strip().lower()
if TRADING_MARKET not in ('spot', 'futures'):
    TRADING_MARKET = 'spot'
IS_FUTURES = (TRADING_MARKET == 'futures')

USE_TESTNET = os.getenv('USE_TESTNET', 'True').lower() in ('true', '1', 't')
if USE_TESTNET:
    if IS_FUTURES:
        API_KEY = (
            os.getenv('BINANCE_FUTURES_TESTNET_API_KEY', '')
            or os.getenv('BINANCE_TESTNET_API_KEY', '')
            or os.getenv('BINANCE_API_KEY', '')
        )
        API_SECRET = (
            os.getenv('BINANCE_FUTURES_TESTNET_API_SECRET', '')
            or os.getenv('BINANCE_TESTNET_API_SECRET', '')
            or os.getenv('BINANCE_API_SECRET', '')
        )
    else:
        API_KEY = os.getenv('BINANCE_TESTNET_API_KEY', '') or os.getenv('BINANCE_API_KEY', '')
        API_SECRET = os.getenv('BINANCE_TESTNET_API_SECRET', '') or os.getenv('BINANCE_API_SECRET', '')
else:
    API_KEY = os.getenv('BINANCE_API_KEY', '')
    API_SECRET = os.getenv('BINANCE_API_SECRET', '')

# --- 1b. USD-M Futures Mode Settings (Active only when TRADING_MARKET='futures') ---
# Binance migrated Futures Demo Trading from testnet.binancefuture.com to demo-fapi.binance.com
FUTURES_TESTNET_URL = os.getenv('FUTURES_TESTNET_URL', 'https://demo-fapi.binance.com/fapi').strip().rstrip('/')
FUTURES_LEVERAGE = max(1, min(int(os.getenv('FUTURES_LEVERAGE', '3')), 10))
FUTURES_MARGIN_TYPE = os.getenv('FUTURES_MARGIN_TYPE', 'ISOLATED').strip().upper()
if FUTURES_MARGIN_TYPE not in ('ISOLATED', 'CROSSED'):
    FUTURES_MARGIN_TYPE = 'ISOLATED'
# 'both' = Long + Short | 'long_only' | 'short_only'
FUTURES_DIRECTION = os.getenv('FUTURES_DIRECTION', 'both').strip().lower()
if FUTURES_DIRECTION not in ('both', 'long_only', 'short_only'):
    FUTURES_DIRECTION = 'both'
FUTURES_BLOCK_SHORTS_IN_BULL_BTC = os.getenv('FUTURES_BLOCK_SHORTS_IN_BULL_BTC', 'True').lower() in ('true', '1', 't')
FUTURES_BLOCK_LONGS_IN_BEAR_BTC = os.getenv('FUTURES_BLOCK_LONGS_IN_BEAR_BTC', 'True').lower() in ('true', '1', 't')
FUTURES_BTC_REGIME_INTERVAL = os.getenv('FUTURES_BTC_REGIME_INTERVAL', '4h').strip()
FUTURES_BTC_REGIME_EMA_PERIOD = int(os.getenv('FUTURES_BTC_REGIME_EMA_PERIOD', '180'))
ENABLE_CONVICTION_SIZING = os.getenv('ENABLE_CONVICTION_SIZING', 'True').lower() in ('true', '1', 't')
FUTURES_APLUS_LEVERAGE = max(1, min(int(os.getenv('FUTURES_APLUS_LEVERAGE', '5')), 7))
FUTURES_SHORT_MIN_VOLUME_USDT = float(os.getenv('FUTURES_SHORT_MIN_VOLUME_USDT', '50000000'))
FUTURES_SHORT_MAX_STOP_LOSS_PCT = float(os.getenv('FUTURES_SHORT_MAX_STOP_LOSS_PCT', '4.5'))
FUTURES_SHORT_ATR_SL_MULTIPLIER = float(os.getenv('FUTURES_SHORT_ATR_SL_MULTIPLIER', '4.2'))
FUTURES_SHORT_ATR_TP_MULTIPLIER = float(os.getenv('FUTURES_SHORT_ATR_TP_MULTIPLIER', '2.8'))
FUTURES_SHORT_MIN_TP_PCT = float(os.getenv('FUTURES_SHORT_MIN_TP_PCT', '2.4'))
FUTURES_SHORT_MAX_24H_PUMP_PCT = float(os.getenv('FUTURES_SHORT_MAX_24H_PUMP_PCT', '14.0'))
# 2Y 13-major decomposition proved 1h Capitulation LONG (PF 0.39) & Climax SHORT (PF 0.95) are net-negative on Futures;
# disable both on Futures by default so capital focuses strictly on the 3 proven engines (4h CTA LONG/SHORT + 1h FS LONG).
FUTURES_ENABLE_CAPITULATION_LONG = os.getenv('FUTURES_ENABLE_CAPITULATION_LONG', 'False').lower() in ('true', '1', 't')
FUTURES_ENABLE_CLIMAX_SHORT = os.getenv('FUTURES_ENABLE_CLIMAX_SHORT', 'False').lower() in ('true', '1', 't')
# Spot 15m/1h Capitulation toggle (Option S-A default: False — disables -88% 0/6-green-year 1h Capitulation drag on Spot)
SPOT_ENABLE_CAPITULATION_LONG = os.getenv('SPOT_ENABLE_CAPITULATION_LONG', 'False').lower() in ('true', '1', 't')

# --- 1c. 4h Multi-Speed CTA Trend Rider Engine (Spot Bull Breakouts + Futures Bull/Bear Trends) ---
ENABLE_CTA_TREND_ENGINE = os.getenv('ENABLE_CTA_TREND_ENGINE', 'True').lower() in ('true', '1', 't')
CTA_TREND_INTERVAL = os.getenv('CTA_TREND_INTERVAL', '4h').strip()
CTA_DONCHIAN_BARS = int(os.getenv('CTA_DONCHIAN_BARS', '120'))  # 20 days on 4h candles
# Option A / Option S-A (F1_CTA+_T2.8_TP60_fc8) on BOTH Spot & Futures:
# initial SL stays 3.5x ATR, rolling Chandelier tightens to 2.8x, right-tail TP expands to 60%,
# and 3-speed 4h EWMA uses 8/32, 16/64, 32/128.
CTA_INITIAL_SL_ATR_MULT = float(os.getenv('CTA_INITIAL_SL_ATR_MULT', '3.5'))
CTA_CHANDELIER_ATR_MULT = float(os.getenv('CTA_CHANDELIER_ATR_MULT', '2.8'))
CTA_EWMA_FAST_SPAN = max(2, int(os.getenv('CTA_EWMA_FAST_SPAN', '8')))  # 3-speed 4h EWMA: (f,4f,0.35),(2f,8f,0.35),(4f,16f,0.30) -> 8/32, 16/64, 32/128
CTA_MIN_FORECAST = float(os.getenv('CTA_MIN_FORECAST', '0.85'))
CTA_MIN_ATR_PCT = float(os.getenv('CTA_MIN_ATR_PCT', '1.15'))  # Skip sleepy low-ATR 4h charts (<1.15% ATR/price)
CTA_MAX_STOP_LOSS_PCT = float(os.getenv('CTA_MAX_STOP_LOSS_PCT', '12.0'))
CTA_MAX_TP_PCT = float(os.getenv('CTA_MAX_TP_PCT', '60.0'))
CTA_RISK_PER_TRADE_PCT = float(os.getenv('CTA_RISK_PER_TRADE_PCT', '1.8' if IS_FUTURES else '2.5'))
CTA_APLUS_RISK_PCT = float(os.getenv('CTA_APLUS_RISK_PCT', '2.5' if IS_FUTURES else '3.5'))
SCANNER_APLUS_RISK_PCT = float(os.getenv('SCANNER_APLUS_RISK_PCT', '2.0' if IS_FUTURES else '2.5'))
CTA_REQUIRE_TAKER_BUY_CONFIRM = os.getenv('CTA_REQUIRE_TAKER_BUY_CONFIRM', 'True').lower() in ('true', '1', 't')
ENABLE_RS30_RANKING = os.getenv('ENABLE_RS30_RANKING', 'True').lower() in ('true', '1', 't')
CTA_BREAK_EVEN_TRIGGER_PCT = float(os.getenv('CTA_BREAK_EVEN_TRIGGER_PCT', '3.2'))
CTA_MIN_BREAK_EVEN_PCT = float(os.getenv('CTA_MIN_BREAK_EVEN_PCT', '2.0'))
CTA_ADAPTIVE_BE_ATR_MULT = float(os.getenv('CTA_ADAPTIVE_BE_ATR_MULT', '1.8'))  # ATR-adaptive BE: min(3.2%, max(2.0%, 1.8x 4h ATR%))
CTA_STAGNATION_HOURS = float(os.getenv('CTA_STAGNATION_HOURS', '20.0'))
CTA_STAGNATION_MAX_MFE_PCT = float(os.getenv('CTA_STAGNATION_MAX_MFE_PCT', '1.8'))
CTA_STAGNATION_LOSS_PCT = float(os.getenv('CTA_STAGNATION_LOSS_PCT', '1.5'))
# Spot CTA universe expanded to 25 verified Tier-1 majors (= CTA_FUTURES_MAJORS minus 'BNBUSDT';
# 'BNBUSDT' stays strictly blacklisted on Spot in SNIPE_BLACKLIST to protect the 0.075% BNB fee reserve).
# 6Y 1x Spot Option S-A (T3): +343.5% STD / +384.5% BNB / +429.1% MAKER, 29.3-30.8% MaxDD, Sharpe 0.97-1.06, 6/6 green years.
CTA_SPOT_MAJORS_ONLY = os.getenv('CTA_SPOT_MAJORS_ONLY', 'True').lower() in ('true', '1', 't')
CTA_SPOT_MAJORS = [
    'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT', 'DOGEUSDT',
    'ADAUSDT', 'AVAXUSDT', 'LINKUSDT', 'AAVEUSDT', 'LTCUSDT', 'DOTUSDT',
    'NEARUSDT', 'ATOMUSDT', 'APTUSDT', 'SUIUSDT', 'ARBUSDT',
    'BCHUSDT', 'UNIUSDT', 'TRXUSDT', 'ETCUSDT', 'FILUSDT', 'OPUSDT',
    'INJUSDT', 'FETUSDT', 'HBARUSDT',
]
# Futures CTA universe expanded to 26 ultra-liquid Tier-1 majors (6Y Data Lab: 2021-2026, 6/6 green years,
# +367.8% / 28.5% MaxDD / Sharpe 0.97 on $58.85 with RS30 + TBR + 3 slots + Maker exits).
# Pinned in scan_market() so temporary meme-coin volume spikes never push majors out of the Top N,
# while blocking illiquid micro-caps like FFUSDT / FIGHTUSDT.
CTA_FUTURES_MAJORS_ONLY = os.getenv('CTA_FUTURES_MAJORS_ONLY', 'True').lower() in ('true', '1', 't')
CTA_FUTURES_MAJORS = [
    'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT', 'DOGEUSDT',
    'ADAUSDT', 'AVAXUSDT', 'LINKUSDT', 'AAVEUSDT', 'LTCUSDT', 'DOTUSDT',
    'NEARUSDT', 'ATOMUSDT', 'APTUSDT', 'SUIUSDT', 'ARBUSDT',
    'BCHUSDT', 'UNIUSDT', 'TRXUSDT', 'ETCUSDT', 'FILUSDT', 'OPUSDT',
    'INJUSDT', 'FETUSDT', 'HBARUSDT',
]

# --- 1d. Hybrid v5C: Crash-Safe Funding-Squeeze Contrarian (Futures Only, 1h Closed Bars, Tier-1 Majors) ---
# 2Y decomposition: 1h FS LONG on majors delivered 73.9% WR, PF 1.45 (46 trades); 1h FS SHORT had 0 trades on majors -> disabled!
ENABLE_FUNDING_SQUEEZE_ENGINE = os.getenv('ENABLE_FUNDING_SQUEEZE_ENGINE', 'True').lower() in ('true', '1', 't')
FUNDING_SQUEEZE_MAJORS_ONLY = os.getenv('FUNDING_SQUEEZE_MAJORS_ONLY', 'True').lower() in ('true', '1', 't')
FUNDING_SQUEEZE_ENABLE_SHORT = os.getenv('FUNDING_SQUEEZE_ENABLE_SHORT', 'False').lower() in ('true', '1', 't')
FUNDING_SQUEEZE_APLUS_ENABLED = os.getenv('FUNDING_SQUEEZE_APLUS_ENABLED', 'False').lower() in ('true', '1', 't')
FUNDING_SQUEEZE_LONG_MAX_PCT = float(os.getenv('FUNDING_SQUEEZE_LONG_MAX_PCT', '-0.030'))   # <= -0.030% / 8h equiv
FUNDING_SQUEEZE_SHORT_MIN_PCT = float(os.getenv('FUNDING_SQUEEZE_SHORT_MIN_PCT', '0.035'))  # >= +0.035% / 8h equiv
FUNDING_SQUEEZE_LONG_MAX_RSI = float(os.getenv('FUNDING_SQUEEZE_LONG_MAX_RSI', '32.0'))
FUNDING_SQUEEZE_SHORT_MIN_RSI = float(os.getenv('FUNDING_SQUEEZE_SHORT_MIN_RSI', '70.0'))
FUNDING_SQUEEZE_CRASH_GUARD_PCT = float(os.getenv('FUNDING_SQUEEZE_CRASH_GUARD_PCT', '22.0'))
FUNDING_SQUEEZE_MIN_VOLUME_USDT = float(os.getenv('FUNDING_SQUEEZE_MIN_VOLUME_USDT', '50000000'))
FUNDING_SQUEEZE_MAX_ATR_PCT = float(os.getenv('FUNDING_SQUEEZE_MAX_ATR_PCT', '2.5'))
FUNDING_SQUEEZE_MAX_OI_24H_PCT = float(os.getenv('FUNDING_SQUEEZE_MAX_OI_24H_PCT', '5.0'))  # Block crowded OI buildup (6Y PF 0.66 poison)
MIN_SL_ATR_RATIO = float(os.getenv('MIN_SL_ATR_RATIO', '1.8'))  # Never enter non-CTA if clamped SL < 1.8x ATR!

# --- 1e. Spot-Only DYN3T: Dynamic 3-Tranche Dual-Momentum Rotation (1x Long-Only Idle Cash) ---
# Verified 6Y 1x Spot (25 majors excl. BNBUSDT, strict causal bar order): +2,137% (14-phase med) to +3,441% (MAKER)
# vs +342%-+428% for CTA+ alone, with 0 leverage, 0 shorts, 0 liquidations. Requires ~$100-$150+ equity for 3T sizing
# (accounts below ~$100 gracefully skip DYN3T legs while CTA+ runs normally). Strictly disabled on Futures.
ENABLE_SPOT_DYN3T = (
    (not IS_FUTURES)
    and (os.getenv('ENABLE_SPOT_DYN3T', 'True').lower() in ('true', '1', 't'))
)
DYN3T_TOP_K = int(os.getenv('DYN3T_TOP_K', '3'))
DYN3T_RANK_BUFFER = int(os.getenv('DYN3T_RANK_BUFFER', '2'))          # Hold existing leg if still in top K+2=5
DYN3T_REBAL_HOURS = int(os.getenv('DYN3T_REBAL_HOURS', '336'))        # 14 days (biweekly)
DYN3T_TRANCHE_OFFSETS = (0, 112, 224)                                 # 3 staggered tranches (0h, 4.67d, 9.33d)
DYN3T_MOM_LOOKBACK_DAYS = int(os.getenv('DYN3T_MOM_LOOKBACK_DAYS', '14'))
DYN3T_BTC_EMA_DAYS = int(os.getenv('DYN3T_BTC_EMA_DAYS', '200'))      # BTC 1d EMA200 macro filter
DYN3T_BTC_RET_DAYS = int(os.getenv('DYN3T_BTC_RET_DAYS', '30'))       # BTC 30d return > 0 macro filter
DYN3T_STOP_LOSS_PCT = float(os.getenv('DYN3T_STOP_LOSS_PCT', '25.0')) # Hard -25% client stop-loss per leg
DYN3T_MAX_EQUITY_FRAC = float(os.getenv('DYN3T_MAX_EQUITY_FRAC', '0.70'))  # Cap idle cash deployed at 70% of equity
DYN3T_STATE_FILE = os.getenv('DYN3T_STATE_FILE', 'dyn3t_state.json')

# --- 2. Strategy & Dual-Timeframe Scanner Settings ---
ENABLE_SCANNER = True
STRATEGY_MODE = 'capitulation'  # 'capitulation' (Dual-Regime Mean Reversion) or 'breakout'
ENABLE_DUAL_TIMEFRAME = True
ONE_HOUR_ONLY_SYMBOLS = [
    'BTCUSDT',
    'ETHUSDT',
    'SOLUSDT',
    'XRPUSDT',
]
SCANNER_INTERVAL = '15m'
SCANNER_CANDLE_LIMIT = 500  # Sufficient bars for converged EMA200 warmup
SCANNER_TOP_N = 3
SCANNER_RESCAN_INTERVAL = 300
ALIGN_SCANS_TO_CANDLE = True
SCAN_ALIGN_OFFSET_SEC = 3
MAX_SIGNAL_AGE_SEC = 480  # Skip 15m signals > 8m after closed bar (1h signals scale proportionally)
MIN_SCAN_VOLUME_USDT = float(os.getenv('MIN_SCAN_VOLUME_USDT', '20000000'))
MAX_SCAN_CANDIDATES = int(os.getenv('MAX_SCAN_CANDIDATES', '50'))
MIN_SCORE_TO_TRADE = float(os.getenv('MIN_SCORE_TO_TRADE', '75'))
ENABLE_LISTING_AGE_FILTER = os.getenv('ENABLE_LISTING_AGE_FILTER', 'True').lower() in ('true', '1', 't')
MIN_LISTING_AGE_DAYS = int(os.getenv('MIN_LISTING_AGE_DAYS', '60'))
ENABLE_FUTURES_CONFIRMATION = os.getenv('ENABLE_FUTURES_CONFIRMATION', 'True').lower() in ('true', '1', 't')
FUTURES_MAX_OI_SPIKE_PCT = float(os.getenv('FUTURES_MAX_OI_SPIKE_PCT', '5.0'))
FUTURES_MAX_FUNDING_PCT = float(os.getenv('FUTURES_MAX_FUNDING_PCT', '0.05'))
FUTURES_OI_FLUSH_PCT = float(os.getenv('FUTURES_OI_FLUSH_PCT', '-1.5'))

# --- 3. BTC Market Regime & Confirmation Gate ---
ENABLE_BTC_REGIME_FILTER = True
BTC_REGIME_EMA_PERIOD = int(os.getenv('BTC_REGIME_EMA_PERIOD', '180'))
BTC_REGIME_INTERVAL = os.getenv('BTC_REGIME_INTERVAL', '4h').strip()
BTC_REGIME_CACHE_SEC = 300
ENABLE_HIGH_SCORE_OVERRIDE = True
HIGH_SCORE_THRESHOLD = 85
REQUIRE_CONFIRMATION = False

# --- 4. Position Sizing & Order Execution ---
SCANNER_TRADE_PCT = float(os.getenv('SCANNER_TRADE_PCT', '99'))
MAX_TRADE_USDT = float(os.getenv('MAX_TRADE_USDT', '20' if IS_FUTURES else '0'))  # Spot default 0 scales dynamically with equity via risk sizing; Futures default unchanged
MIN_NOTIONAL_USDT = float(os.getenv('MIN_NOTIONAL_USDT', '11'))
USE_RISK_BASED_SIZING = os.getenv('USE_RISK_BASED_SIZING', 'True').lower() in ('true', '1', 't')
MAX_RISK_PER_TRADE_PCT = float(os.getenv('MAX_RISK_PER_TRADE_PCT', '1.5' if IS_FUTURES else '2.5'))
RISK_SIZING_COST_BUFFER_PCT = float(os.getenv('RISK_SIZING_COST_BUFFER_PCT', '0.40' if IS_FUTURES else '0.30'))
USE_QUOTE_ORDER_QTY = True
USE_LIMIT_MAKER_ENTRY = os.getenv('USE_LIMIT_MAKER_ENTRY', 'True').lower() in ('true', '1', 't')
LIMIT_MAKER_WAIT_SEC = float(os.getenv('LIMIT_MAKER_WAIT_SEC', '6.0'))
USE_MAKER_NONURGENT_EXITS = os.getenv('USE_MAKER_NONURGENT_EXITS', 'True').lower() in ('true', '1', 't')
MAKER_EXIT_WAIT_SEC = float(os.getenv('MAKER_EXIT_WAIT_SEC', '5.0'))
USE_EXCHANGE_OCO = True
OCO_STOP_LIMIT_OFFSET_PCT = 0.8  # Place OCO stopLimitPrice 0.8% below stopPrice trigger
ROUND_TRIP_FEE_PCT = float(os.getenv('ROUND_TRIP_FEE_PCT', '0.10' if IS_FUTURES else '0.2'))
WARN_ZERO_BNB = os.getenv('WARN_ZERO_BNB', 'True').lower() in ('true', '1', 't')
MIN_BNB_FEE_RESERVE_USDT = float(os.getenv('MIN_BNB_FEE_RESERVE_USDT', '1.0'))

# --- 5. Dynamic Stop-Loss, Take-Profit & Trailing Parameters ---
# Validated across 90d Dual-TF (93 trades, 87.1% WR, PF 3.23) & 365d Full-Year 1h (99 trades, 71.7% WR, PF 1.94):
# Break-Even & Trailing arm together at +1.8% while OCO TP sits strictly higher (>= +2.0% / 2.2x ATR).
MIN_SL_PCT = 1.5
MIN_TP_PCT = 2.0
SCANNER_USE_ATR_STOPS = True
SCANNER_ATR_SL_MULTIPLIER = 4.2 if IS_FUTURES else 4.8
SCANNER_ATR_TP_MULTIPLIER = 2.8 if IS_FUTURES else 2.2
SCANNER_STOP_LOSS_PCT = 4.5
SCANNER_MAX_STOP_LOSS_PCT = 4.5 if IS_FUTURES else 4.8
SCANNER_TAKE_PROFIT_PCT = 2.6 if IS_FUTURES else 2.2
SCANNER_TRAILING_STOP = True
SCANNER_TRAILING_OFFSET = 1.0 if IS_FUTURES else 0.7
MIN_TRAILING_PROFIT_PCT = 1.9 if IS_FUTURES else 1.6    # +0.10% Fut / +0.20% Spot fees => arms at +2.0% Fut / +1.8% Spot
ENABLE_BREAK_EVEN_STOP = True
BREAK_EVEN_TRIGGER_PCT = 2.0 if IS_FUTURES else 1.8
BREAK_EVEN_SLIPPAGE_BUFFER_PCT = 0.10
MAX_SCANNER_HOLD_HOURS = 12 if IS_FUTURES else 8

# --- 6. Technical Indicator & Safety Filter Thresholds ---
EMA_SLOW = 21
STABLECOIN_ATR_THRESHOLD = 0.3
DOJI_MAX_BODY_RATIO = 0.15
MAX_SPREAD_PCT = 0.25
MIN_ORDERBOOK_RATIO = 0.70
PARABOLIC_PUMP_MAX_PCT = 25.0
MAX_24H_DUMP_PCT = -18.0
MAX_24H_HIGH_DUMP_PCT = -18.0    # Also block intraday crashes >18% off the rolling 24h high
MAX_FORMING_BOUNCE_PCT = 0.45    # Skip if forming bar already bounced >0.45% above signal close
MAX_FORMING_HIGH_PCT = 0.85      # Skip if forming bar wick already ran >=0.85% above signal close
MAX_FORMING_DUMP_PCT = -1.20     # Skip if forming bar is actively collapsing >1.2% below signal close
SCANNER_MAX_WORKERS = 6          # Parallel kline fetch threads (cuts 50-symbol scan from ~25s to ~3s)

# Stablecoins, wrapped tokens & fee token (BNB; excluded on Spot only, unlocked on USD-M Futures in scanner.py)
SNIPE_BLACKLIST = [
    'BNBUSDT',
    'USDCUSDT',
    'BUSDUSDT',
    'TUSDUSDT',
    'USDTUSDT',
    'DAIUSDT',
    'FDUSDUSDT',
    'RLUSDUSDT',
    'USDSUSDT',
    'USDPUSDT',
    'EURIUSDT',
    'AEURUSDT',
    'EURUSDT',
    'GBPUSDT',
    'WBTCUSDT',
    'WBETHUSDT',
]

# --- 7. Portfolio Risk & Circuit Breaker Limits ---
MAX_DAILY_LOSS = float(os.getenv('MAX_DAILY_LOSS', '12.0' if (not IS_FUTURES and ENABLE_SPOT_DYN3T) else '6'))
MAX_TOTAL_DRAWDOWN_PCT = float(
    os.getenv(
        'MAX_TOTAL_DRAWDOWN_PCT',
        '32.0' if IS_FUTURES else ('50.0' if ENABLE_SPOT_DYN3T else '35.0'),
    )
)  # Aligned above 6Y MaxDD: Futures 32%, Spot CTA+ 35%, Spot CTA++DYN3T 50% (14-phase med DD 45%)
MAX_TOTAL_OPEN_RISK_PCT = float(os.getenv('MAX_TOTAL_OPEN_RISK_PCT', '5.5' if IS_FUTURES else '7.5'))   # Aggregate stop-loss risk cap across all open slots (Futures: 5.5%; Spot T3: 7.5%)
MAX_OPEN_TRADES = int(os.getenv('MAX_OPEN_TRADES', '3'))
MAX_CONSECUTIVE_LOSSES = 2
CONSECUTIVE_LOSS_COOLDOWN_SEC = int(os.getenv('CONSECUTIVE_LOSS_COOLDOWN_SEC', '14400'))
COOLDOWN_AFTER_SL_SEC = 43200
SYMBOL_COOLDOWN_SEC = 3600
POLL_INTERVAL = 30
MAX_RETRIES = 3
RETRY_DELAY = 5
SUBMITTING_RECOVERY_GRACE_SEC = 15
SUBMITTING_NOT_FOUND_CONFIRMATIONS = 2
BALANCE_CACHE_TTL = 10
POSITIONS_FILE = os.getenv('POSITIONS_FILE', 'positions_futures.json' if IS_FUTURES else 'positions.json')
TRADE_LOG_FILE = os.getenv('TRADE_LOG_FILE', 'trade_log_futures.json' if IS_FUTURES else 'trade_log.json')
LOSS_STATE_FILE = os.getenv('LOSS_STATE_FILE', 'loss_state_futures.json' if IS_FUTURES else 'loss_state.json')
SCANNER_STATE_FILE = os.getenv('SCANNER_STATE_FILE', 'scanner_state_futures.json' if IS_FUTURES else 'scanner_state.json')
SCAN_LOG_FILE = os.getenv('SCAN_LOG_FILE', 'scan_history_futures.jsonl' if IS_FUTURES else 'scan_history.jsonl')

# --- 8. Telegram & Logging ---
ENABLE_TELEGRAM = os.getenv('ENABLE_TELEGRAM', 'False').lower() in ('true', '1', 't')
ENABLE_STARTUP_NOTIFICATION = os.getenv('ENABLE_STARTUP_NOTIFICATION', 'True').lower() in ('true', '1', 't')
ENABLE_DAILY_HEARTBEAT = True    # Send once-daily Telegram status & expectancy summary
TELEGRAM_SEND_CHARTS = True      # Automatically attach Entry/Exit PNG chart snapshots to Telegram
TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN', '')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID', '')
DISPLAY_TIMEZONE = os.getenv('DISPLAY_TIMEZONE', 'Europe/Belgrade')  # DST-aware CET/CEST (UTC+1/UTC+2)
DISPLAY_TZ_OFFSET_HOURS = int(os.getenv('DISPLAY_TZ_OFFSET_HOURS', '1'))  # Fallback fixed offset (UTC+1)
LOG_FILE = os.getenv('LOG_FILE', 'bot_futures.log' if IS_FUTURES else 'bot.log')
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO').upper()
