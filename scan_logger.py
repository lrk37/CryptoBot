"""
scan_logger.py — Empirical Forward Return Tracker for CryptoBot
================================================================
As recommended by institutional review:
At each 5m market scan, records top candidates with scores and orderbook depth.
Tracks actual market price 1 hour and 4 hours later to measure real-world
predictive edge and statistical validity without risking capital.
"""

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import config as _cfg
    _DEFAULT_SCAN_LOG = getattr(_cfg, 'SCAN_LOG_FILE', 'scan_history.jsonl')
except Exception:
    _DEFAULT_SCAN_LOG = "scan_history.jsonl"

log = logging.getLogger(__name__)
SCAN_LOG_FILE = Path(_DEFAULT_SCAN_LOG)
MAX_SCAN_LOG_LINES = 1000

def log_scan_candidates(candidates: list, exchange=None):
    """
    Append top scan candidates to scan_history.jsonl with a timestamp,
    initial entry price, and score breakdown.
    """
    if not candidates:
        return

    now = time.time()
    records = []
    for c in candidates[:5]:  # Top 5 candidates per scan
        record = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'ts': now,
            'symbol': c.symbol,
            'side': str(getattr(c, 'side', 'LONG') or 'LONG').upper(),
            'candidate_type': str(getattr(c, 'candidate_type', 'standard') or 'standard'),
            'timeframe': str(getattr(c, 'timeframe', '15m') or '15m'),
            'is_aplus': bool(getattr(c, 'is_aplus', False)),
            'score': c.score,
            'raw_score': getattr(c, 'raw_score', c.score),
            'ema_score': getattr(c, 'ema_score', 0),
            'rsi_score': getattr(c, 'rsi_score', 0),
            'vol_score': getattr(c, 'vol_score', 0),
            'breakout_score': getattr(c, 'breakout_score', 0),
            'ob_score': getattr(c, 'ob_score', 0),
            'rsi': getattr(c, 'rsi', 0),
            'volume_ratio': getattr(c, 'volume_ratio', 0),
            'bid_ask_ratio': getattr(c, 'bid_ask_ratio', 1.0),
            'price_at_scan': c.close_price,
            'price_1h': None,
            'pnl_1h_pct': None,
            'price_4h': None,
            'pnl_4h_pct': None,
            'price_24h': None,
            'pnl_24h_pct': None,
        }
        records.append(record)

    try:
        with open(SCAN_LOG_FILE, 'a', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
    except Exception as e:
        log.warning(f"[SCAN LOGGER] Failed to append scan history: {e}")

MAX_LIVE_LOOKUPS_PER_TICK = 10


def update_forward_returns(exchange, price_map: dict = None):
    """
    Inspect previous scan logs and fill in price_1h and price_4h once enough
    time has elapsed, computing the empirical forward return.
    Reuses batch ticker maps and deduplicates/caps live REST lookups per tick.
    """
    if not SCAN_LOG_FILE.exists() or not exchange:
        return

    now = time.time()
    updated = False
    new_lines = []
    symbol_prices = {}
    if price_map:
        for sym_k, t_obj in price_map.items():
            try:
                if isinstance(t_obj, dict):
                    px_v = float(t_obj.get('lastPrice') or t_obj.get('price') or 0.0)
                else:
                    px_v = float(t_obj or 0.0)
                if px_v > 0:
                    symbol_prices[sym_k] = px_v
            except (TypeError, ValueError):
                pass
    live_lookups = 0

    def _resolve_price(sym: str) -> float:
        nonlocal live_lookups
        if sym in symbol_prices:
            return symbol_prices[sym]
        if live_lookups >= MAX_LIVE_LOOKUPS_PER_TICK:
            return 0.0
        live_lookups += 1
        try:
            px_v = float(exchange.get_price(sym) or 0.0)
        except Exception:
            px_v = 0.0
        symbol_prices[sym] = px_v
        return px_v

    try:
        with open(SCAN_LOG_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    age = now - r.get('ts', now)
                    sym = r['symbol']
                    base_price = r.get('price_at_scan', 0)

                    is_short = str(r.get('side', 'LONG') or 'LONG').upper() == 'SHORT'
                    # Update 1h / 4h / 24h returns ONLY within bounded freshness windows so long halts/downtime
                    # never stamp 72-hour-stale prices into 1h/4h forward-return buckets!
                    if r.get('price_1h') is None and 3600 <= age <= 5400 and base_price > 0:
                        curr_p = _resolve_price(sym)
                        if curr_p and curr_p > 0:
                            r['price_1h'] = curr_p
                            raw_1h = ((base_price - curr_p) if is_short else (curr_p - base_price)) / base_price * 100.0
                            r['pnl_1h_pct'] = round(raw_1h, 3)
                            updated = True
                    elif r.get('price_1h') is None and age > 5400:
                        r['price_1h'] = 'EXPIRED'
                        updated = True

                    if r.get('price_4h') is None and 14400 <= age <= 18000 and base_price > 0:
                        curr_p = _resolve_price(sym)
                        if curr_p and curr_p > 0:
                            r['price_4h'] = curr_p
                            raw_4h = ((base_price - curr_p) if is_short else (curr_p - base_price)) / base_price * 100.0
                            r['pnl_4h_pct'] = round(raw_4h, 3)
                            updated = True
                    elif r.get('price_4h') is None and age > 18000:
                        r['price_4h'] = 'EXPIRED'
                        updated = True

                    if r.get('price_24h') is None and 86400 <= age <= 100800 and base_price > 0:
                        curr_p = _resolve_price(sym)
                        if curr_p and curr_p > 0:
                            r['price_24h'] = curr_p
                            raw_24h = ((base_price - curr_p) if is_short else (curr_p - base_price)) / base_price * 100.0
                            r['pnl_24h_pct'] = round(raw_24h, 3)
                            updated = True
                    elif r.get('price_24h') is None and age > 100800:
                        r['price_24h'] = 'EXPIRED'
                        updated = True

                    new_lines.append(json.dumps(r) + "\n")
                except Exception as line_err:
                    log.debug(f"[SCAN LOGGER] Row update skipped: {line_err}")
                    new_lines.append(line + "\n")

        trimmed = len(new_lines) > MAX_SCAN_LOG_LINES
        if trimmed:
            new_lines = new_lines[-MAX_SCAN_LOG_LINES:]

        if updated or trimmed:
            tmp_file = Path(f"{SCAN_LOG_FILE}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                with open(tmp_file, 'w', encoding='utf-8') as f:
                    f.writelines(new_lines)
                os.replace(tmp_file, SCAN_LOG_FILE)
            finally:
                if tmp_file.exists():
                    try:
                        os.remove(tmp_file)
                    except OSError:
                        pass
    except Exception as e:
        log.warning(f"[SCAN LOGGER] Failed updating forward returns: {e}")
