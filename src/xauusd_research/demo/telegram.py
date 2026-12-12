"""Non-blocking Telegram notifications for XAUUSD demo-run.

Credentials come only from the environment: ``XAUUSD_TELEGRAM_BOT_TOKEN`` and
``XAUUSD_TELEGRAM_CHAT_ID``. They are never read from config and never written
to logs. GBPJPY ``TELEGRAM_*`` credentials are never used.
"""

from __future__ import annotations

import html
import json
import logging
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, TextIO
from zoneinfo import ZoneInfo

logger = logging.getLogger("xauusd_research.demo.telegram")

ENV_TOKEN = "XAUUSD_TELEGRAM_BOT_TOKEN"
ENV_CHAT = "XAUUSD_TELEGRAM_CHAT_ID"
# Fallback names (same as GBPJPY) if the XAUUSD_* keys are empty.
ENV_TOKEN_FALLBACK = "TELEGRAM_BOT_TOKEN"
ENV_CHAT_FALLBACK = "TELEGRAM_CHAT_ID"
# Kept for old .env files; ignored for enable/disable.
ENV_EXPECTED_BOT = "XAUUSD_TELEGRAM_EXPECTED_BOT_USERNAME"
ENV_ALERTS = "XAUUSD_TELEGRAM_ALERTS"
TESTING_ENV = "XAUUSD_BOT_TESTING"
LABEL = "XAUUSD DEMO"
NOTIFY_TEST_TEXT = "Тест XAUUSD: Telegram подключён"
_ISRAEL = ZoneInfo("Asia/Jerusalem")
_TOKEN_IN_URL = re.compile(r"(https://api\.telegram\.org/bot)[^/\s]+", re.IGNORECASE)

TelegramTransport = Callable[[str, str, dict[str, str], float], tuple[bool, Any, str]]


def is_testing() -> bool:
    if str(os.environ.get(TESTING_ENV, "")).strip().lower() in ("1", "true", "yes"):
        return True
    return bool(os.environ.get("PYTEST_CURRENT_TEST"))


def redact_secrets(text: str) -> str:
    """Strip token-bearing URL fragments and other credential-like material."""
    if not text:
        return text
    return _TOKEN_IN_URL.sub(r"\1<redacted>", str(text))


def maybe_load_dotenv(root: Path) -> None:
    if is_testing():
        return
    try:
        from dotenv import load_dotenv

        # Cwd first (where the operator usually keeps .env), then package root.
        load_dotenv(Path.cwd() / ".env", override=False)
        load_dotenv(Path(root) / ".env", override=False)
    except Exception:  # noqa: BLE001
        logger.warning("could not load .env for Telegram")


def _env_value(source: dict[str, str], *names: str) -> str:
    for name in names:
        raw = str(source.get(name, "") or "").strip().strip("'").strip('"')
        if raw:
            return raw
    return ""


def _normalize_bot_username(value: str) -> str:
    return str(value or "").strip().lstrip("@")


def _chat_display_name(chat: dict[str, Any]) -> str:
    title = str(chat.get("title") or "").strip()
    if title:
        return title
    first = str(chat.get("first_name") or "").strip()
    last = str(chat.get("last_name") or "").strip()
    name = " ".join(part for part in (first, last) if part).strip()
    if name:
        return name
    username = str(chat.get("username") or "").strip()
    if username:
        return f"@{username.lstrip('@')}"
    return "(unnamed private chat)"


@dataclass(frozen=True)
class TelegramConfig:
    token: str
    chat_id: str
    expected_bot_username: str = ""
    alerts_opt_in: bool = True
    timeout_seconds: float = 5.0
    blocked_reason: str = ""
    target_verified: bool = False
    verified_bot_username: str = ""
    verified_chat_name: str = ""

    @property
    def credentials_present(self) -> bool:
        return bool(self.token and self.chat_id)

    @property
    def enabled(self) -> bool:
        """Alerts when token+chat are set and the private chat was verified."""
        return self.credentials_present and self.target_verified and not self.blocked_reason


def _token_fingerprint(token: str) -> str:
    text = str(token or "")
    if not text:
        return "empty"
    tail = text[-4:] if len(text) >= 4 else text
    return f"len={len(text)} colon={'yes' if ':' in text else 'no'} ends_with=...{tail}"


def telegram_env_debug(env: Optional[dict[str, str]] = None, *, root: Optional[Path] = None) -> str:
    """Safe debug lines for operators. Never includes the full token."""
    source = env if env is not None else os.environ
    xau_token = _env_value(source, ENV_TOKEN)
    plain_token = _env_value(source, ENV_TOKEN_FALLBACK)
    xau_chat = _env_value(source, ENV_CHAT)
    plain_chat = _env_value(source, ENV_CHAT_FALLBACK)
    chosen_token_key = ENV_TOKEN if xau_token else (ENV_TOKEN_FALLBACK if plain_token else "(none)")
    chosen_chat_key = ENV_CHAT if xau_chat else (ENV_CHAT_FALLBACK if plain_chat else "(none)")
    chosen = _env_value(source, ENV_TOKEN, ENV_TOKEN_FALLBACK)
    cwd_env = Path.cwd() / ".env"
    root_env = (Path(root) / ".env") if root is not None else None
    lines = [
        f"cwd={Path.cwd()}",
        f".env cwd exists={cwd_env.is_file()} path={cwd_env}",
    ]
    if root_env is not None:
        lines.append(f".env root exists={root_env.is_file()} path={root_env}")
    lines.extend(
        [
            f"key_used_for_token={chosen_token_key}",
            f"key_used_for_chat={chosen_chat_key}",
            f"{ENV_TOKEN} set={'yes' if xau_token else 'no'}",
            f"{ENV_TOKEN_FALLBACK} set={'yes' if plain_token else 'no'}",
            f"{ENV_CHAT} set={'yes' if xau_chat else 'no'}",
            f"{ENV_CHAT_FALLBACK} set={'yes' if plain_chat else 'no'}",
            f"token_fingerprint={_token_fingerprint(chosen)}",
            f"chat_id_len={len(xau_chat or plain_chat)}",
        ]
    )
    return "\n".join(lines)


def load_telegram_config(timeout_seconds: float = 5.0, env: Optional[dict[str, str]] = None) -> TelegramConfig:
    source = env if env is not None else os.environ
    token = _env_value(source, ENV_TOKEN, ENV_TOKEN_FALLBACK)
    chat_id = _env_value(source, ENV_CHAT, ENV_CHAT_FALLBACK)
    blocked = ""
    if chat_id and (
        chat_id.startswith("-")
        or chat_id.startswith("@")
        or not chat_id.isdigit()
        or int(chat_id) <= 0
    ):
        blocked = f"{ENV_CHAT} must be a private numeric chat id (digits only, not a group)"
    return TelegramConfig(
        token=token,
        chat_id=chat_id,
        timeout_seconds=timeout_seconds,
        blocked_reason=blocked,
    )


def require_telegram_alerts_ready(env: Optional[dict[str, str]] = None) -> TelegramConfig:
    """Fail closed when start_demo needs XAUUSD Telegram credentials."""
    cfg = load_telegram_config(env=env)
    if not cfg.token:
        raise ValueError(f"missing {ENV_TOKEN}")
    if not cfg.chat_id:
        raise ValueError(f"missing {ENV_CHAT}")
    if cfg.blocked_reason:
        raise ValueError(cfg.blocked_reason)
    return cfg


def _default_transport(
    method: str,
    token: str,
    params: dict[str, str],
    timeout_seconds: float,
) -> tuple[bool, Any, str]:
    """HTTP transport. Never returns the token or a token-bearing URL."""
    url = f"https://api.telegram.org/bot{token}/{method}"
    try:
        if params:
            body = urllib.parse.urlencode(params).encode("utf-8")
            request = urllib.request.Request(url, data=body, method="POST")
        else:
            request = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8", errors="replace")
            status = int(response.status)
            if not (200 <= status < 300):
                return False, None, f"HTTP {status}"
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                return False, None, "invalid Telegram JSON"
            if not isinstance(payload, dict):
                return False, None, "invalid Telegram payload"
            if payload.get("ok") is not True:
                return False, None, "Telegram rejected the request"
            return True, payload.get("result"), "ok"
    except urllib.error.HTTPError as exc:
        return False, None, f"HTTP {exc.code}"
    except TimeoutError:
        return False, None, "ambiguous delivery (timeout)"
    except Exception as exc:  # noqa: BLE001 - never surface raw exception text
        name = type(exc).__name__
        if name in {"URLError", "timeout", "TimeoutError"}:
            return False, None, "ambiguous delivery (network)"
        return False, None, name


def call_telegram(
    cfg: TelegramConfig,
    method: str,
    params: Optional[dict[str, str]] = None,
    *,
    allow_live: bool = False,
    transport: Optional[TelegramTransport] = None,
) -> tuple[bool, Any, str]:
    if not cfg.token:
        return False, None, f"missing {ENV_TOKEN}"
    if is_testing() and not allow_live and transport is None:
        logger.warning("Telegram call blocked (testing, allow_live=False)")
        return False, None, "blocked in testing"
    runner = transport or _default_transport
    try:
        ok, result, detail = runner(method, cfg.token, dict(params or {}), cfg.timeout_seconds)
        return bool(ok), result, redact_secrets(str(detail))
    except Exception:  # noqa: BLE001
        return False, None, "Telegram transport failure"


def verify_telegram_target(
    cfg: TelegramConfig,
    *,
    require_expected_bot: bool = False,
    allow_live: bool = False,
    transport: Optional[TelegramTransport] = None,
) -> tuple[TelegramConfig, str]:
    """Fail closed unless getMe/getChat confirm a bot and a private chat."""
    if cfg.blocked_reason:
        return replace(cfg, target_verified=False), cfg.blocked_reason
    if not cfg.token:
        return replace(cfg, target_verified=False), f"missing {ENV_TOKEN}"
    if not cfg.chat_id:
        return replace(cfg, target_verified=False), f"missing {ENV_CHAT}"

    ok_me, me, detail_me = call_telegram(cfg, "getMe", allow_live=allow_live, transport=transport)
    if not ok_me or not isinstance(me, dict):
        return replace(cfg, target_verified=False), f"getMe failed: {detail_me}"
    bot_username = _normalize_bot_username(str(me.get("username") or ""))
    if not bot_username:
        return replace(cfg, target_verified=False), "getMe did not return a bot username"
    if require_expected_bot and cfg.expected_bot_username:
        if bot_username.lower() != cfg.expected_bot_username.lower():
            return replace(cfg, target_verified=False), f"bot username does not match {ENV_EXPECTED_BOT}"

    ok_chat, chat, detail_chat = call_telegram(
        cfg,
        "getChat",
        {"chat_id": cfg.chat_id},
        allow_live=allow_live,
        transport=transport,
    )
    if not ok_chat or not isinstance(chat, dict):
        return replace(cfg, target_verified=False), f"getChat failed: {detail_chat}"
    chat_type = str(chat.get("type") or "")
    if chat_type != "private":
        return replace(cfg, target_verified=False), f"{ENV_CHAT} must resolve to a private chat"
    chat_id_remote = str(chat.get("id") or "")
    if chat_id_remote and chat_id_remote != cfg.chat_id:
        return replace(cfg, target_verified=False), f"{ENV_CHAT} does not match getChat id"
    return (
        replace(
            cfg,
            target_verified=True,
            verified_bot_username=bot_username,
            verified_chat_name=_chat_display_name(chat),
            blocked_reason="",
        ),
        "ok",
    )


def send_telegram_message(
    cfg: TelegramConfig,
    text: str,
    *,
    allow_live: bool = False,
    parse_mode: str = "HTML",
    require_opt_in: bool = True,
    transport: Optional[TelegramTransport] = None,
) -> tuple[bool, str]:
    if not cfg.credentials_present:
        missing = [name for name, value in ((ENV_TOKEN, cfg.token), (ENV_CHAT, cfg.chat_id)) if not value]
        return False, f"missing {', '.join(missing)}"
    if cfg.blocked_reason:
        return False, cfg.blocked_reason
    if not cfg.target_verified:
        return False, "telegram target is not verified"

    params: dict[str, str] = {"chat_id": cfg.chat_id, "text": text[:3500]}
    if parse_mode:
        params["parse_mode"] = parse_mode
        params["disable_web_page_preview"] = "true"
    ok, _result, detail = call_telegram(
        cfg,
        "sendMessage",
        params,
        allow_live=allow_live,
        transport=transport,
    )
    if ok:
        return True, "ok"
    return False, detail


class TelegramNotifier:
    """Background queue: short timeout, retry once, never blocks the trading loop."""

    def __init__(
        self,
        cfg: TelegramConfig,
        *,
        max_retries: int = 1,
        transport: Optional[TelegramTransport] = None,
        allow_live: bool = False,
    ) -> None:
        self.max_retries = max_retries
        self._transport = transport
        self._allow_live = allow_live
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=200)
        self._thread: Optional[threading.Thread] = None
        self.cfg = cfg
        if cfg.blocked_reason or not cfg.credentials_present:
            reason = cfg.blocked_reason or f"set {ENV_TOKEN} and {ENV_CHAT}"
            logger.warning("Telegram notifications disabled: %s", reason)
            return
        verified, detail = verify_telegram_target(
            cfg,
            require_expected_bot=False,
            allow_live=allow_live,
            transport=transport,
        )
        self.cfg = verified
        if not verified.target_verified:
            logger.warning("Telegram notifications disabled (fail closed): %s", detail)
            return
        self._thread = threading.Thread(target=self._worker, name="xauusd-telegram-notifier", daemon=True)
        self._thread.start()
        logger.info(
            "Telegram notifier started for @%s → %s",
            verified.verified_bot_username,
            verified.verified_chat_name,
        )

    def notify(self, text: str) -> None:
        if not self.cfg.enabled:
            return
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            logger.warning("Telegram queue full — dropping notification")

    def close(self) -> None:
        if self._thread is None:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=self.cfg.timeout_seconds + 1.0)

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                ok, detail = send_telegram_message(
                    self.cfg,
                    item,
                    allow_live=self._allow_live,
                    transport=self._transport,
                )
                if ok:
                    continue
                for _ in range(self.max_retries):
                    time.sleep(0.5)
                    ok, detail = send_telegram_message(
                        self.cfg,
                        item,
                        allow_live=self._allow_live,
                        transport=self._transport,
                    )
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
    reason: str = "",
    when: Optional[datetime] = None,
) -> str:
    t = israel_hhmm(when)
    emoji = "🟢" if win else "🔴"
    sign_r = f"{r_mult:+.1f}"
    sign_usd = f"{pnl_usd:+.0f}"
    reason_line = f"причина {_esc(reason)}\n" if reason else ""
    return (
        f"<b>{LABEL}</b>\n"
        f"{emoji} <b>ЗАКРЫТО {_esc(sign_r)}R ({_esc(sign_usd)}$)</b>\n"
        f"вход {_esc(f'{entry:.2f}')} → выход {_esc(f'{exit_price:.2f}')} · {_esc(duration)}\n"
        f"{reason_line}"
        f"день {_esc(f'{day_r:+.1f}')}R · сделки {_esc(trades_today)}/{_esc(max_trades)}\n"
        f"{_esc(t)}"
    )


def duration_label(start: datetime, end: datetime) -> str:
    minutes = max(0, int((end - start).total_seconds() // 60))
    if minutes < 60:
        return f"{minutes}м"
    hours, mins = divmod(minutes, 60)
    return f"{hours}ч {mins}м" if mins else f"{hours}ч"


def infer_close_reason(record: dict[str, Any], exit_price: float) -> str:
    explicit = str(record.get("close_reason") or "").strip()
    if explicit:
        return explicit
    comment = str(record.get("comment") or "").strip().lower()
    if "flat" in comment:
        return "flatten"
    try:
        exit_px = float(exit_price)
        sl = float(record.get("sl") or 0.0)
        tp = float(record.get("tp") or 0.0)
    except (TypeError, ValueError):
        return "закрытие"
    tolerance = 0.05
    if tp > 0 and abs(exit_px - tp) <= tolerance:
        return "TP"
    if sl > 0 and abs(exit_px - sl) <= tolerance:
        return "SL"
    return "закрытие"


def notify_test(
    timeout_seconds: float = 5.0,
    env: Optional[dict[str, str]] = None,
    *,
    transport: Optional[TelegramTransport] = None,
    input_fn: Callable[[str], str] = input,
    stdout: Optional[TextIO] = None,
) -> tuple[bool, str]:
    """One-shot operator check. Never touches MT5. Sends only after typed Y."""
    out = stdout if stdout is not None else __import__("sys").stdout
    cfg = load_telegram_config(timeout_seconds=timeout_seconds, env=env)
    if not cfg.token:
        return (
            False,
            f"missing {ENV_TOKEN} in .env (or {ENV_TOKEN_FALLBACK}). "
            f"Put .env in the project folder and use: {ENV_TOKEN}=...",
        )
    if not cfg.chat_id:
        return (
            False,
            f"missing {ENV_CHAT} in .env (or {ENV_CHAT_FALLBACK}). "
            f"Use your private numeric chat id, digits only.",
        )
    if cfg.blocked_reason:
        return False, cfg.blocked_reason

    verified, detail = verify_telegram_target(
        cfg,
        require_expected_bot=False,
        allow_live=True,
        transport=transport,
    )
    if not verified.target_verified:
        return False, detail

    out.write(f"bot: @{verified.verified_bot_username}\n")
    out.write(f"chat: {verified.verified_chat_name}\n")
    out.write("Send one test message to this private chat? Type Y to confirm: ")
    out.flush()
    try:
        answer = input_fn("")
    except EOFError:
        return False, "confirmation cancelled"
    if str(answer).strip() != "Y":
        return False, "confirmation cancelled"

    ok, send_detail = send_telegram_message(
        verified,
        NOTIFY_TEST_TEXT,
        allow_live=True,
        parse_mode="",
        require_opt_in=False,
        transport=transport,
    )
    if ok:
        return True, "sent"
    if "ambiguous" in send_detail.lower():
        return False, f"uncertain delivery: {send_detail}; not retried"
    return False, f"send not confirmed: {send_detail}; not retried"


def run_notify_test(*, root: Optional[Path] = None) -> int:
    """CLI entry: load project-root .env only, never initialize MT5 or the runner."""
    import sys

    project_root = root if root is not None else Path.cwd()
    maybe_load_dotenv(project_root)
    print(telegram_env_debug(root=project_root))
    ok, detail = notify_test()
    if ok:
        print(detail)
        return 0
    print(f"error: Telegram notify-test failed: {detail}", file=sys.stderr)
    if "401" in str(detail):
        print(
            "hint: HTTP 401 = Telegram rejected the token that was actually loaded. "
            f"Check key_used_for_token above. Prefer only {ENV_TOKEN}=... and delete stale "
            f"{ENV_TOKEN_FALLBACK}. Revoke/reissue in @BotFather if needed.",
            file=sys.stderr,
        )
    return 2
