"""Telegram alerts for XAUUSD demo. Mocked transport only — no real messages."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from xauusd_research.demo.constants import GOLD_MAGIC, STATE_RELATIVE
from xauusd_research.demo.state import GoldDemoState, save_state
from xauusd_research.demo.telegram import (
    ENV_ALERTS,
    ENV_CHAT,
    ENV_EXPECTED_BOT,
    ENV_TOKEN,
    NOTIFY_TEST_TEXT,
    RecordingNotifier,
    TelegramNotifier,
    call_telegram,
    load_telegram_config,
    msg_close,
    msg_entry,
    notify_test,
    redact_secrets,
    send_telegram_message,
    verify_telegram_target,
)
from xauusd_research.demo.cli import build_parser as build_demo_parser
from xauusd_research.cli import _build_parser as build_research_parser

from test_demo_run import (
    _epoch_for,
    _ready_terminal,
    _risk_file,
    _runner,
    london_long_frame,
)


def _env(**overrides: str) -> dict[str, str]:
    base = {
        ENV_TOKEN: "000000000:TESTTOKEN_XAUUSD_ONLY",
        ENV_CHAT: "424242",
        ENV_EXPECTED_BOT: "xauusd_alerts_bot",
        ENV_ALERTS: "1",
    }
    base.update(overrides)
    return base


def _ok_transport(
    *,
    bot_username: str = "xauusd_alerts_bot",
    chat_type: str = "private",
    chat_id: str = "424242",
    chat_first: str = "Owner",
    send_ok: bool = True,
    send_detail: str = "ok",
):
    calls: list[str] = []

    def transport(method: str, token: str, params: dict[str, str], timeout: float):
        calls.append(method)
        assert "TELEGRAM_BOT_TOKEN" not in token  # must be XAUUSD token path
        if method == "getMe":
            return True, {"id": 1, "is_bot": True, "username": bot_username, "first_name": "XAU"}, "ok"
        if method == "getChat":
            return True, {
                "id": int(chat_id),
                "type": chat_type,
                "first_name": chat_first,
            }, "ok"
        if method == "sendMessage":
            if send_ok:
                return True, {"message_id": 1}, "ok"
            return False, None, send_detail
        return False, None, f"unexpected {method}"

    transport.calls = calls  # type: ignore[attr-defined]
    return transport


def test_group_and_channel_chats_are_rejected_at_config():
    for chat in ("-100123", "@golddesk", "0", "not-a-number"):
        cfg = load_telegram_config(env=_env(**{ENV_CHAT: chat}))
        assert not cfg.enabled
        assert ENV_CHAT in cfg.blocked_reason


def test_telegram_uses_xauusd_credentials_only_and_ignores_gbpjpy():
    cfg = load_telegram_config(
        env={
            ENV_TOKEN: "gold-token",
            ENV_CHAT: "424242",
            ENV_EXPECTED_BOT: "xauusd_alerts_bot",
            ENV_ALERTS: "1",
            "TELEGRAM_BOT_TOKEN": "gbp-token",
            "TELEGRAM_CHAT_ID": "424242",
        }
    )
    assert cfg.token == "gold-token"
    assert cfg.chat_id == "424242"
    assert cfg.blocked_reason == ""
    # Same numeric chat id as GBPJPY is allowed; bot identity is verified separately.
    assert cfg.alerts_opt_in is True

    missing = load_telegram_config(env={"TELEGRAM_CHAT_ID": "gbp-chat", "TELEGRAM_BOT_TOKEN": "gbp-token"})
    assert not missing.credentials_present
    assert not missing.enabled


def test_alerts_disabled_by_default_without_opt_in():
    cfg = load_telegram_config(env=_env(**{ENV_ALERTS: ""}))
    assert cfg.alerts_opt_in is False
    assert not cfg.enabled
    transport = _ok_transport()
    verified, _ = verify_telegram_target(cfg, transport=transport, allow_live=True)
    ok, detail = send_telegram_message(verified, "nope", allow_live=True, transport=transport)
    assert ok is False
    assert ENV_ALERTS in detail
    assert "sendMessage" not in transport.calls


def test_wrong_bot_or_non_private_chat_fail_closed():
    wrong_bot = _ok_transport(bot_username="gbpjpy_bot")
    cfg = load_telegram_config(env=_env())
    verified, detail = verify_telegram_target(cfg, transport=wrong_bot, allow_live=True)
    assert not verified.target_verified
    assert ENV_EXPECTED_BOT in detail

    group = _ok_transport(chat_type="supergroup")
    verified_group, detail_group = verify_telegram_target(cfg, transport=group, allow_live=True)
    assert not verified_group.target_verified
    assert "private" in detail_group


def test_missing_or_invalid_settings_name_the_setting_not_the_value():
    ok, detail = notify_test(env={}, transport=_ok_transport(), input_fn=lambda _: "Y")
    assert ok is False
    assert ENV_TOKEN in detail
    assert "TESTTOKEN" not in detail

    ok2, detail2 = notify_test(
        env={ENV_TOKEN: "tok", ENV_CHAT: "@channel"},
        transport=_ok_transport(),
        input_fn=lambda _: "Y",
    )
    assert ok2 is False
    assert ENV_CHAT in detail2
    assert "@channel" not in detail2


def test_notify_test_cancelled_confirmation_sends_nothing():
    transport = _ok_transport()
    buf = io.StringIO()
    ok, detail = notify_test(
        env=_env(),
        transport=transport,
        input_fn=lambda _: "n",
        stdout=buf,
    )
    assert ok is False
    assert "cancelled" in detail
    assert "sendMessage" not in transport.calls
    assert "@xauusd_alerts_bot" in buf.getvalue()
    assert "Owner" in buf.getvalue()


def test_notify_test_sends_exactly_one_utf8_message_after_y():
    transport = _ok_transport()
    sent: list[str] = []

    def wrapping(method, token, params, timeout):
        ok, result, detail = transport(method, token, params, timeout)
        if method == "sendMessage":
            sent.append(params.get("text", ""))
        return ok, result, detail

    wrapping.calls = transport.calls  # type: ignore[attr-defined]
    ok, detail = notify_test(
        env=_env(),
        transport=wrapping,
        input_fn=lambda _: "Y",
        stdout=io.StringIO(),
    )
    assert ok is True
    assert detail == "sent"
    assert sent == [NOTIFY_TEST_TEXT]
    assert transport.calls.count("sendMessage") == 1


def test_notify_test_ambiguous_delivery_is_reported_without_retry():
    transport = _ok_transport(send_ok=False, send_detail="ambiguous delivery (timeout)")
    ok, detail = notify_test(
        env=_env(),
        transport=transport,
        input_fn=lambda _: "Y",
        stdout=io.StringIO(),
    )
    assert ok is False
    assert "uncertain" in detail.lower()
    assert "not retried" in detail
    assert transport.calls.count("sendMessage") == 1


def test_redact_secrets_strips_token_from_urls():
    raw = "boom https://api.telegram.org/bot123:SECRET/sendMessage headers"
    cleaned = redact_secrets(raw)
    assert "SECRET" not in cleaned
    assert "<redacted>" in cleaned


def test_send_is_blocked_in_tests_without_transport():
    cfg = load_telegram_config(env=_env())
    verified, _ = verify_telegram_target(cfg, transport=_ok_transport(), allow_live=True)
    assert verified.target_verified
    ok, detail = send_telegram_message(verified, "should not send")
    assert ok is False
    assert detail == "blocked in testing"


def test_telegram_messages_are_short_russian_labeled_and_include_close_reason():
    when = pd.Timestamp("2026-01-12 08:05:10", tz="UTC").to_pydatetime()
    entry = msg_entry(
        direction="long",
        symbol="XAUUSD",
        price=1990.54,
        sl=1989.00,
        tp=2000.00,
        lot=0.10,
        risk_usd=25,
        risk_r=1.0,
        rr=1.5,
        when=when,
    )
    close = msg_close(
        win=True,
        r_mult=1.5,
        pnl_usd=37.4,
        entry=1990.54,
        exit_price=2000.00,
        duration="42м",
        day_r=1.5,
        trades_today=1,
        max_trades=5,
        reason="TP",
        when=when,
    )
    be = msg_close(
        win=False,
        r_mult=0.0,
        pnl_usd=0.0,
        entry=1990.54,
        exit_price=1990.54,
        duration="5м",
        day_r=0.0,
        trades_today=1,
        max_trades=5,
        reason="SL",
        when=when,
    )
    assert entry.startswith("<b>XAUUSD DEMO</b>")
    assert "ВХОД LONG XAUUSD" in entry
    assert "причина TP" in close
    assert "причина SL" in be
    assert "ЗАКРЫТО +0.0R (+0$)" in be


def test_cli_exposes_notify_test_on_research_and_demo():
    research = build_research_parser().parse_args(["notify-test"])
    assert research.command == "notify-test"
    demo = build_demo_parser().parse_args(["notify-test"])
    assert demo.command == "notify-test"
    assert build_demo_parser().parse_args(["check-telegram"]).command == "check-telegram"
    assert build_demo_parser().parse_args(["prepare-live-news"]).command == "prepare-live-news"
    assert build_demo_parser().parse_args(["ensure-risk"]).command == "ensure-risk"


def test_require_telegram_alerts_ready_for_start_demo():
    from xauusd_research.demo.telegram import require_telegram_alerts_ready

    with pytest.raises(ValueError, match="ALERTS"):
        require_telegram_alerts_ready(
            env=_env(**{ENV_ALERTS: "", ENV_EXPECTED_BOT: "xauusd_alerts_bot"})
        )
    with pytest.raises(ValueError, match="EXPECTED"):
        require_telegram_alerts_ready(env=_env(**{ENV_EXPECTED_BOT: "", ENV_ALERTS: "1"}))
    cfg = require_telegram_alerts_ready(
        env=_env(**{ENV_EXPECTED_BOT: "xauusd_alerts_bot", ENV_ALERTS: "1"})
    )
    assert cfg.expected_bot_username == "xauusd_alerts_bot"
    assert cfg.alerts_opt_in is True


def test_entry_alert_recorded_without_real_send(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    notifier = RecordingNotifier()
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    runner._tg = notifier
    result = runner.run_once()
    assert result.sent == 1
    assert len(notifier.messages) == 1
    saved = json.loads((tmp_path / STATE_RELATIVE).read_text(encoding="utf-8"))
    assert saved["notified_entry_tickets"]
    text = notifier.messages[0]
    assert "XAUUSD DEMO" in text
    assert "ВХОД" in text
    assert "XAUUSD" in text

    again = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    again._tg = notifier
    again.run_once()
    assert len(notifier.messages) == 1


def test_exit_alert_includes_reason_and_keeps_breakeven(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(
        SimpleNamespace(
            ticket=55,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.54,
            sl=1989.0,
            tp=2000.0,
            type=0,
            comment="xau_v2_demo",
            time=terminal.tick.time,
        )
    )
    save_state(
        tmp_path / STATE_RELATIVE,
        GoldDemoState(
            day="2026-01-12",
            trades=1,
            reconciled={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "price_open": 1990.54,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "open_risk_usd": 15.4,
                    "opened_utc": "2026-01-12T08:05:10+00:00",
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                    "close_reason": "flatten",
                }
            },
        ),
    )
    notifier = RecordingNotifier()
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    runner._tg = notifier
    runner.run_once()
    assert notifier.messages == []
    terminal.deals.extend(
        [
            SimpleNamespace(
                position_id=55,
                magic=GOLD_MAGIC,
                symbol="XAUUSD",
                profit=0.0,
                commission=0.0,
                swap=0.0,
                fee=0.0,
                price=1990.54,
                time=_epoch_for(now),
                entry=0,
                volume=0.10,
            ),
            SimpleNamespace(
                position_id=55,
                magic=0,
                symbol="XAUUSD",
                profit=0.0,
                commission=0.0,
                swap=0.0,
                fee=0.0,
                price=1990.54,
                time=_epoch_for(now),
                entry=1,
                volume=0.10,
            ),
        ]
    )
    runner.run_once()
    assert len(notifier.messages) == 1
    text = notifier.messages[0]
    assert "XAUUSD DEMO" in text
    assert "ЗАКРЫТО" in text
    assert "причина flatten" in text
    assert "+0.0R (+0$)" in text
    runner.run_once()
    assert len(notifier.messages) == 1


def test_no_order_path_does_not_alert_entry(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    notifier = RecordingNotifier()
    runner = _runner(tmp_path, terminal, now, london_long_frame(), preset="london_sweep_reclaim")
    runner._tg = notifier
    result = runner.run_once()
    assert result.sent == 0
    assert terminal.mutations == []
    assert notifier.messages == []


def test_disabled_notifier_drops_book_awaiting_sends(tmp_path: Path):
    transport = _ok_transport()
    notifier = TelegramNotifier(load_telegram_config(env=_env(**{ENV_ALERTS: ""})), transport=transport, allow_live=True)
    assert not notifier.cfg.enabled
    notifier.notify("should stay local")
    notifier.close()
    assert "sendMessage" not in transport.calls


def test_verified_opt_in_notifier_routes_to_private_chat():
    transport = _ok_transport()
    cfg = load_telegram_config(env=_env())
    notifier = TelegramNotifier(cfg, transport=transport, allow_live=True, max_retries=0)
    assert notifier.cfg.enabled
    assert notifier.cfg.verified_bot_username == "xauusd_alerts_bot"
    notifier.notify("ping")
    notifier.close()
    assert "getMe" in transport.calls
    assert "getChat" in transport.calls
    assert "sendMessage" in transport.calls


def test_call_telegram_never_returns_token_fragments():
    def leaky(method, token, params, timeout):
        return False, None, f"https://api.telegram.org/bot{token}/sendMessage failed"

    cfg = load_telegram_config(env=_env())
    ok, _result, detail = call_telegram(cfg, "sendMessage", {"chat_id": "1", "text": "x"}, allow_live=True, transport=leaky)
    assert ok is False
    assert "TESTTOKEN" not in detail
    assert "<redacted>" in detail
