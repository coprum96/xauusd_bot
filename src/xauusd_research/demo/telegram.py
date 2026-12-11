"""Non-blocking Telegram notifications for XAUUSD demo-run.

Credentials come only from the environment: ``XAUUSD_TELEGRAM_BOT_TOKEN`` and
``XAUUSD_TELEGRAM_CHAT_ID``. They are never read from config and never written
to logs unmasked. Missing credentials disable alerts and trading continues.

Gold alerts use a separate private chat from the GBPJPY bot. The GBPJPY
``TELEGRAM_CHAT_ID`` is never used as a destination.
"""

from __future__ import annotations

import html
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger("xauusd_research.demo.telegram")

ENV_TOKEN = "XAUUSD_TELEGRAM_BOT_TOKEN"
ENV_CHAT = "XAUUSD_TELEGRAM_CHAT_ID"
GBPJPY_CHAT_ENV = "TELEGRAM_CHAT_ID"
TESTING_ENV = "XAUUSD_BOT_TESTING"
LABEL = "XAUUSD DEMO"
_ISRAEL = ZoneInfo("Asia/Jerusalem")


def is_testing() -> bool:
    if str(os.environ.get(TESTING_ENV, "")).strip().lower() in ("1", "true", "yes"):
        return True
    return bool(os.environ.get("PYTEST_CURRENT_TEST"))


def mask_token(token: str) -> str:
    if not token:
        return "(empty)"
    if len(token) <= 8:
        return "***"
    return f"{token[:4]}…{token[-4:]}"


def maybe_load_dotenv(root: Path) -> None:
    if is_testing():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(root) / ".env", override=False)
    except Exception:  # noqa: BLE001
        logger.warning("could not load .env for Telegram", exc_info=True)


@dataclass(frozen=True)
class TelegramConfig:
    token: str
    chat_id: str
    timeout_seconds: float = 5.0
    blocked_reason: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id and not self.blocked_reason)


def load_telegram_config(timeout_seconds: float = 5.0, env: Optional[dict[str, str]] = None) -> TelegramConfig:
    source = env if env is not None else os.environ
    token = str(source.get(ENV_TOKEN, "") or "").strip()
    chat_id = str(source.get(ENV_CHAT, "") or "").strip()
    other = str(source.get(GBPJPY_CHAT_ENV, "") or "").strip()
    blocked = ""
    if chat_id and (chat_id.startswith("-") or chat_id.startswith("@") or not chat_id.isdigit() or int(chat_id) <= 0):
        blocked = "XAUUSD Telegram chat must be a private chat"
    elif chat_id and other and chat_id == other:
        blocked = "XAUUSD Telegram chat must be separate from the GBPJPY chat"
    return TelegramConfig(
        token=token,
        chat_id=chat_id,
        timeout_seconds=timeout_seconds,
        blocked_reason=blocked,
    )


def send_telegram_message(
    cfg: TelegramConfig,
    text: str,
    *,
    allow_live: bool = False,
    parse_mode: str = "HTML",
) -> tuple[bool, str]:
    if not cfg.enabled:
        return False, cfg.blocked_reason or "telegram disabled (missing XAUUSD_TELEGRAM_BOT_TOKEN or XAUUSD_TELEGRAM_CHAT_ID)"
    if is_testing() and not allow_live:
        logger.warning("Telegram send blocked (testing, allow_live=False)")
        return False, "blocked in testing"
    try:
        url = f"https://api.telegram.org/bot{cfg.token}/sendMessage"
        payload: dict[str, str] = {"chat_id": cfg.chat_id, "text": text[:3500]}
        if parse_mode:
            payload["parse_mode"] = parse_mode
            payload["disable_web_page_preview"] = "true"
        body = urllib.parse.urlencode(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST")
        with urllib.request.urlopen(request, timeout=cfg.timeout_seconds) as response:
            if 200 <= int(response.status) < 300:
                return True, "ok"
            return False, f"HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - must never break trading
        return False, f"{type(exc).__name__}"


class TelegramNotifier:
    """Background queue: short timeout, retry once, never blocks the trading loop."""

    def __init__(self, cfg: TelegramConfig, *, max_retries: int = 1) -> None:
        self.cfg = cfg
        self.max_retries = max_retries
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=200)
        self._thread: Optional[threading.Thread] = None
        if not cfg.enabled:
            logger.warning(
                "Telegram notifications disabled: set %s and %s in the environment to enable",
                ENV_TOKEN,
                ENV_CHAT,
            )
            return
        self._thread = threading.Thread(target=self._worker, name="xauusd-telegram-notifier", daemon=True)
        self._thread.start()
        logger.info("Telegram notifier started (token %s)", mask_token(cfg.token))

    def notify(self, text: str) -> None:
        if not self.cfg.enabled:
            return
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            logger.warning("Telegram queue full — dropping notification")

    def close(self) -> None:
        if not self.cfg.enabled:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=self.cfg.timeout_seconds + 1.0)

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                ok, detail = send_telegram_message(self.cfg, item, allow_live=False)
                if ok:
                    continue
                for _ in range(self.max_retries):
                    time.sleep(0.5)
                    ok, detail = send_telegram_message(self.cfg, item, allow_live=False)
                    if ok:
                        break
                if not ok:
                    logger.warning("Telegram unreachable (%s) — notification dropped", detail)
            except Exception:  # noqa: BLE001 - worker must stay alive and never log secrets
                logger.warning("Telegram notification dropped")


@dataclass
class RecordingNotifier:
    """Test double: records messages, never opens HTTP."""

    messages: list[str] = field(default_factory=list)
    cfg: TelegramConfig = field(default_factory=lambda: TelegramConfig("", ""))

    def notify(self, text: str) -> None:
        self.messages.append(text)

    def close(self) -> None:
        return


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=False)


def israel_hhmm(moment: Optional[datetime] = None) -> str:
    when = moment.astimezone(_ISRAEL) if moment is not None else datetime.now(tz=_ISRAEL)
    return when.strftime("%H:%M")


def msg_entry(
    *,
    direction: str,
    symbol: str,
    price: float,
    sl: float,
    tp: float,
    lot: float,
    risk_usd: float,
    risk_r: float,
    rr: float,
    when: Optional[datetime] = None,
) -> str:
    t = israel_hhmm(when)
    side = direction.upper()
    return (
        f"<b>{LABEL}</b>\n"
        f"📈 <b>ВХОД {_esc(side)} {_esc(symbol)}</b>\n"
        f"цена {_esc(f'{price:.2f}')} · SL {_esc(f'{sl:.2f}')} · TP {_esc(f'{tp:.2f}')}\n"
        f"лот {_esc(f'{lot:.2f}')} · риск ${_esc(f'{risk_usd:.0f}')} ({_esc(f'{risk_r:.1f}')}R) · RR {_esc(f'{rr:.1f}')}\n"
        f"{_esc(t)}"
    )


def msg_close(
    *,
    win: bool,
    r_mult: float,
    pnl_usd: float,
    entry: float,
    exit_price: float,
    duration: str,
    day_r: float,
    trades_today: int,
    max_trades: int,
    when: Optional[datetime] = None,
) -> str:
    t = israel_hhmm(when)
    emoji = "🟢" if win else "🔴"
    sign_r = f"{r_mult:+.1f}"
    sign_usd = f"{pnl_usd:+.0f}"
    return (
        f"<b>{LABEL}</b>\n"
        f"{emoji} <b>ЗАКРЫТО {_esc(sign_r)}R ({_esc(sign_usd)}$)</b>\n"
        f"вход {_esc(f'{entry:.2f}')} → выход {_esc(f'{exit_price:.2f}')} · {_esc(duration)}\n"
        f"день {_esc(f'{day_r:+.1f}')}R · сделки {_esc(trades_today)}/{_esc(max_trades)}\n"
        f"{_esc(t)}"
    )


def duration_label(start: datetime, end: datetime) -> str:
    minutes = max(0, int((end - start).total_seconds() // 60))
    if minutes < 60:
        return f"{minutes}м"
    hours, mins = divmod(minutes, 60)
    return f"{hours}ч {mins}м" if mins else f"{hours}ч"
