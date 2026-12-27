"""notifier.py — Telegram Alerts (MarkdownV2)"""
import logging
import re
import time
from datetime import datetime, timezone, timedelta
try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None
import requests

log = logging.getLogger(__name__)

def _escape_md2(text: str) -> str:
    """Escape special characters for Telegram MarkdownV2.
    F-25: Fixed regex (removed corrupted 'vast', correct single backslash).
    F-33: Changed default from None to required str parameter."""
    return re.sub(r'([_*\[\]()~`>#+\-=|{}.!\\])', r'\\\1', str(text))

class TelegramNotifier:
    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = cfg.ENABLE_TELEGRAM
        self.token = cfg.TELEGRAM_TOKEN
        self.chat_id = cfg.TELEGRAM_CHAT_ID
        self.tz_name = getattr(cfg, 'DISPLAY_TIMEZONE', 'Europe/Belgrade')
        self.tz_offset_hours = int(getattr(cfg, 'DISPLAY_TZ_OFFSET_HOURS', 1))
        self.send_charts = getattr(cfg, 'TELEGRAM_SEND_CHARTS', True)
        self._url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        self._photo_url = f"https://api.telegram.org/bot{self.token}/sendPhoto"

    @staticmethod
    def _fmt_px(px: float) -> str:
        val = float(px or 0.0)
        abs_v = abs(val)
        if abs_v == 0:
            return "0.0000"
        if abs_v >= 1.0:
            return f"{val:.4f}"
        if abs_v >= 0.01:
            return f"{val:.6f}"
        if abs_v >= 0.000001:
            return f"{val:.8f}"
        return f"{val:.10f}"

    def send_photo(self, photo_path: str, caption: str = "") -> bool:
        """Send a saved chart PNG image directly to Telegram chat."""
        if not self.enabled or not self.token or not self.chat_id or not self.send_charts:
            return False
        if not photo_path:
            return False
        try:
            with open(photo_path, "rb") as img_file:
                data = {"chat_id": self.chat_id}
                if caption:
                    data["caption"] = caption[:1024]
                resp = requests.post(
                    self._photo_url,
                    data=data,
                    files={"photo": img_file},
                    timeout=15,
                )
            if resp.status_code != 200:
                log.warning(f"Telegram sendPhoto HTTP {resp.status_code}: {resp.text}")
                return False
            return True
        except Exception as e:
            log.warning(f"Telegram sendPhoto error: {e}")
            return False

    def send(self, msg, parse_mode=None) -> bool:
        if not self.enabled or not self.token or not self.chat_id:
            return False
        try:
            payload = {'chat_id': self.chat_id, 'text': msg}
            if parse_mode:
                payload['parse_mode'] = parse_mode
            resp = requests.post(self._url, json=payload, timeout=10)
            if resp.status_code != 200:
                log.warning(f"Telegram API HTTP {resp.status_code}: {resp.text}")
                # Fallback: if MarkdownV2 formatting caused a 400 error, retry as plain text
                if parse_mode:
                    fb_resp = requests.post(self._url, json={'chat_id': self.chat_id, 'text': msg}, timeout=10)
                    if fb_resp.status_code == 200:
                        return True
                return False
            return True
        except Exception as e:
            log.warning(f"Telegram connection error: {e}")
            return False

    @staticmethod
    def _format_duration(seconds: float) -> str:
        seconds = max(0, int(seconds))
        if seconds < 60:
            return f"{seconds}s"
        if seconds < 3600:
            return f"{seconds // 60}m {seconds % 60}s"
        hours = seconds // 3600
        mins = (seconds % 3600) // 60
        return f"{hours}h {mins}m"

    def _format_ts(self, epoch_sec: float = None) -> str:
        ts = epoch_sec if epoch_sec is not None else time.time()
        if ZoneInfo is not None and self.tz_name:
            try:
                tz = ZoneInfo(self.tz_name)
                dt = datetime.fromtimestamp(ts, tz=tz)
                off_sec = int(dt.utcoffset().total_seconds()) if dt.utcoffset() else self.tz_offset_hours * 3600
                off_h = off_sec // 3600
                sign = f"+{off_h}" if off_h >= 0 else str(off_h)
                return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} (UTC{sign})"
            except Exception:
                pass
        tz = timezone(timedelta(hours=self.tz_offset_hours))
        dt = datetime.fromtimestamp(ts, tz=tz)
        sign = f"+{self.tz_offset_hours}" if self.tz_offset_hours >= 0 else str(self.tz_offset_hours)
        return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} (UTC{sign})"

    def trade_opened(self, symbol, side, price, qty, sl, tp, timeframe: str = None, max_hold_hours: int = 8, open_time: float = None,
                     engine: str = None, score: float = None, atr_pct: float = None):
        # F-26: Use code spans for values (no escaping needed inside backticks).
        # Only escape text outside code spans.
        side_esc = _escape_md2(side)
        tf_tag = f" \\[`{timeframe}`\\]" if timeframe else ""
        open_str = self._format_ts(open_time)
        notional = float(price or 0.0) * float(qty or 0.0)
        is_short_sig = ('SHORT' in str(side).upper()) or (str(side).upper() == 'SELL')
        if price and price > 0:
            sl_pct = ((float(price) - float(sl)) / float(price) * 100.0) if is_short_sig else ((float(sl) - float(price)) / float(price) * 100.0)
            tp_pct = ((float(price) - float(tp)) / float(price) * 100.0) if is_short_sig else ((float(tp) - float(price)) / float(price) * 100.0)
        else:
            sl_pct, tp_pct = 0.0, 0.0
        div = "━━━━━━━━━━━━━━━━━━━━━━"
        hold_line = (
            "\u23f1 *Est\\. Hold:* `1d - 5d` \\(`Chandelier Trail`\\)"
            if max_hold_hours <= 0
            else f"\u23f1 *Est\\. Hold:* `30m - 3h` \\(Max `{max_hold_hours}h`\\)"
        )
        meta_parts = []
        if engine:
            meta_parts.append(f"`{engine}`")
        if score is not None and float(score) > 0:
            meta_parts.append(f"Score `{float(score):.0f}`")
        if atr_pct is not None and float(atr_pct) > 0:
            meta_parts.append(f"ATR `{float(atr_pct):.2f}%`")
        meta_joined = " \\| ".join(meta_parts)
        meta_line = f"\U0001f9e0 *Setup:* {meta_joined}\n" if meta_parts else ""
        msg = (
            f"\U0001f7e2 *{side_esc} SIGNAL EXECUTED* \U0001f7e2\n"
            f"`{div}`\n"
            f"\U0001fa99 *Pair:* `{symbol}`{tf_tag}\n"
            f"{meta_line}"
            f"\U0001f4b5 *Size:* `${notional:.2f} USDT` \\(`{qty}`\\)\n"
            f"\U0001f3af *Entry:* `{self._fmt_px(price)}`\n"
            f"`{div}`\n"
            f"\U0001f4c8 *Take\\-Profit:* `{self._fmt_px(tp)}` \\(`{tp_pct:+.2f}%`\\)\n"
            f"\U0001f6e1 *Stop\\-Loss:* `{self._fmt_px(sl)}` \\(`{sl_pct:+.2f}%`\\)\n"
            f"`{div}`\n"
            f"\U0001f552 *Opened:* `{open_str}`\n"
            f"{hold_line}"
        )
        self.send(msg, parse_mode='MarkdownV2')

    def trade_closed(self, symbol, reason, entry, close, pnl, duration_sec: float = None, pnl_usdt: float = None,
                     open_time: float = None, close_time: float = None):
        is_win = (pnl_usdt > 0) if pnl_usdt is not None else (pnl > 0)
        badge = "\U0001f3c6 *TRADE CLOSED — WIN* \u2705" if is_win else "\U0001f534 *TRADE CLOSED — LOSS* \U0001f6e1"
        rsn = _escape_md2(reason)
        pnl_str = f"`{pnl:+.2f}%` \\(`{pnl_usdt:+.2f} USDT`\\)" if pnl_usdt is not None else f"`{pnl:+.2f}%`"
        now_ts = close_time if close_time is not None else time.time()
        if open_time is None and duration_sec is not None:
            open_time = now_ts - duration_sec
        div = "━━━━━━━━━━━━━━━━━━━━━━"
        open_line = f"\n\U0001f552 *Opened:* `{self._format_ts(open_time)}`" if open_time is not None else ""
        close_line = f"\n\U0001f3c1 *Closed:* `{self._format_ts(now_ts)}`"
        dur_line = f"\n\u23f1 *Duration:* `{self._format_duration(duration_sec)}`" if duration_sec is not None else ""
        msg = (
            f"{badge}\n"
            f"`{div}`\n"
            f"\U0001fa99 *Pair:* `{symbol}`\n"
            f"\U0001f3f7 *Exit:* {rsn}\n"
            f"`{div}`\n"
            f"\U0001f4e5 *Entry:* `{self._fmt_px(entry)}`\n"
            f"\U0001f4e4 *Exit:* `{self._fmt_px(close)}`\n"
            f"\U0001f4b0 *PnL:* {pnl_str}"
            f"{dur_line}\n"
            f"`{div}`"
            f"{open_line}{close_line}"
        )
        self.send(msg, parse_mode='MarkdownV2')

    def alert(self, msg):
        text = str(msg).lstrip()
        if text.startswith("⚠️"):
            text = text.removeprefix("⚠️").lstrip()
        return self.send(f"⚠️ {text}")

    def _format_mode_summary(self) -> tuple[str, str]:
        c = getattr(self, 'cfg', None)
        is_fut = str(getattr(c, 'TRADING_MARKET', 'spot') or 'spot').lower() == 'futures'
        testnet = bool(getattr(c, 'USE_TESTNET', False))
        if is_fut:
            lev = int(getattr(c, 'FUTURES_LEVERAGE', 3) or 3)
            ap_on = bool(getattr(c, 'ENABLE_CONVICTION_SIZING', True))
            ap_lev = int(getattr(c, 'FUTURES_APLUS_LEVERAGE', 5) or 5)
            lev_lbl = f"{lev}x/{ap_lev}x A+" if (ap_on and ap_lev > lev) else f"{lev}x"
            mtype = str(getattr(c, 'FUTURES_MARGIN_TYPE', 'ISOLATED') or 'ISOLATED').upper()
            fdir = str(getattr(c, 'FUTURES_DIRECTION', 'both') or 'both').upper()
            env_tag = " [TESTNET]" if testnet else ""
            mode_str = f"USDⓈ-M Futures ({lev_lbl} {mtype} | {fdir}){env_tag}"
        else:
            env_tag = " [TESTNET]" if testnet else " [LIVE]"
            mode_str = f"Binance Spot (1x | LONG ONLY){env_tag}"
        cta_on = bool(getattr(c, 'ENABLE_CTA_TREND_ENGINE', True))
        dm_on = bool((not is_fut) and getattr(c, 'ENABLE_SPOT_DYN3T', False))
        fs_on = bool(is_fut and getattr(c, 'ENABLE_FUNDING_SQUEEZE_ENGINE', True))
        cap_on = (
            bool(getattr(c, 'FUTURES_ENABLE_CAPITULATION_LONG', False))
            if is_fut else bool(getattr(c, 'SPOT_ENABLE_CAPITULATION_LONG', False))
        )
        sh_on = bool(is_fut and getattr(c, 'FUTURES_ENABLE_CLIMAX_SHORT', False))
        eng_parts = []
        if cta_on:
            eng_parts.append("4h CTA Trend" if is_fut else "4h CTA+ Trend")
        if dm_on:
            eng_parts.append("DYN3T (3T)")
        if fs_on:
            eng_parts.append("1h FS-Long")
        if cap_on or sh_on:
            eng_parts.append("15m/1h Sniper")
        engines_str = " + ".join(eng_parts) if eng_parts else "15m/1h Capitulation Sniper"
        return mode_str, engines_str

    def startup_heartbeat(
        self,
        portfolio_val: float,
        free_usdt: float,
        peak_val: float,
        open_positions: list[str] = None,
        stats: dict = None,
        is_restart: bool = False,
    ) -> bool:
        c = getattr(self, 'cfg', None)
        is_fut = str(getattr(c, 'TRADING_MARKET', 'spot') or 'spot').lower() == 'futures'
        mode_str, engines_str = self._format_mode_summary()
        max_open = int(getattr(c, 'MAX_OPEN_TRADES', 3) or 3)
        open_cap = float(getattr(c, 'MAX_TOTAL_OPEN_RISK_PCT', 5.5 if is_fut else 7.5) or (5.5 if is_fut else 7.5))
        dm_on = bool((not is_fut) and getattr(c, 'ENABLE_SPOT_DYN3T', False))
        default_dd = 32.0 if is_fut else (50.0 if dm_on else 35.0)
        max_dd = float(getattr(c, 'MAX_TOTAL_DRAWDOWN_PCT', default_dd) or default_dd)
        wins = int((stats or {}).get('wins', 0))
        losses = int((stats or {}).get('losses', 0))
        wr = float((stats or {}).get('win_rate_pct', 0.0))
        net = float((stats or {}).get('net_pnl_usdt', 0.0))
        pf = float((stats or {}).get('profit_factor', 0.0))
        open_list = list(open_positions or [])
        open_detail = f"{len(open_list)} / {max_open}" + (f" ({', '.join(open_list)})" if open_list else "")
        header = "🔄 CRYPTOBOT RESTARTED & ONLINE" if is_restart else "🚀 CRYPTOBOT STARTED & ONLINE"
        div = "━━━━━━━━━━━━━━━━━━━━━━"
        msg = (
            f"{header}\n"
            f"{div}\n"
            f"⚙️ Mode:        {mode_str}\n"
            f"🧠 Engines:     {engines_str}\n"
            f"💼 Equity:      ${portfolio_val:.2f} USDT (Free: ${free_usdt:.2f} | Peak: ${peak_val:.2f})\n"
            f"🛡 Risk Limits: {open_cap:.1f}% Open Risk | {max_dd:.1f}% Max DD\n"
            f"📂 Open Trades: {open_detail}\n"
            f"📊 Win Record:  {wins}W - {losses}L ({wr:.1f}% WR | PF: {pf:.2f})\n"
            f"💵 Net Profit:  ${net:+.2f} USDT\n"
            f"🕒 Started At:  {self._format_ts()}\n"
            f"{div}"
        )
        return self.send(msg)

    def daily_heartbeat(self, portfolio_val: float, peak_val: float, open_count: int, stats: dict):
        mode_str, _ = self._format_mode_summary()
        wins = int((stats or {}).get('wins', 0))
        losses = int((stats or {}).get('losses', 0))
        wr = float((stats or {}).get('win_rate_pct', 0.0))
        exp = float((stats or {}).get('expectancy_usdt', 0.0))
        net = float((stats or {}).get('net_pnl_usdt', 0.0))
        pf = float((stats or {}).get('profit_factor', 0.0))
        div = "━━━━━━━━━━━━━━━━━━━━━━"
        msg = (
            f"💓 CRYPTOBOT DAILY HEARTBEAT\n"
            f"{div}\n"
            f"⚙️ Mode:        {mode_str}\n"
            f"💼 Equity:      ${portfolio_val:.2f} USDT (Peak: ${peak_val:.2f})\n"
            f"📂 Open Trades: {open_count}\n"
            f"📊 Win Record:  {wins}W - {losses}L ({wr:.1f}% WR | PF: {pf:.2f})\n"
            f"💵 Net Profit:  ${net:+.2f} USDT (Exp: ${exp:+.2f}/trade)\n"
            f"{div}"
        )
        return self.send(msg)

    def error(self, msg):
        return self.send(f"🚨 CRITICAL ERROR:\n{msg}")

