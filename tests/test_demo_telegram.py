"""Telegram alerts for XAUUSD demo entries and exits. No real messages."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from xauusd_research.demo.constants import GOLD_MAGIC, STATE_RELATIVE
from xauusd_research.demo.fake_terminal import FakeTerminal
from xauusd_research.demo.state import GoldDemoState, save_state
from xauusd_research.demo.telegram import (
    ENV_CHAT,
    ENV_TOKEN,
    RecordingNotifier,
    load_telegram_config,
    msg_close,
    msg_entry,
    send_telegram_message,
)
from xauusd_research.demo.runner import GoldDemoRunner
from xauusd_research.news import NewsCalendar, NewsEvent

from test_demo_run import (
    _epoch_for,
    _ready_terminal,
    _risk_file,
    _runner,
    london_long_frame,
)


def test_group_and_channel_chats_are_rejected():
    for chat in ("-100123", "@golddesk", "0"):
        cfg = load_telegram_config(env={ENV_TOKEN: "gold-token", ENV_CHAT: chat})
        assert not cfg.enabled


def test_telegram_uses_separate_chat_and_ignores_gbpjpy_chat():
    cfg = load_telegram_config(
        env={
            ENV_TOKEN: "gold-token",
            ENV_CHAT: "424242",
            "TELEGRAM_BOT_TOKEN": "gbp-token",
            "TELEGRAM_CHAT_ID": "gbp-chat",
        }
    )
    assert cfg.enabled
    assert cfg.chat_id == "424242"
    assert cfg.token == "gold-token"

    same = load_telegram_config(
        env={ENV_TOKEN: "gold-token", ENV_CHAT: "424242", "TELEGRAM_CHAT_ID": "424242"}
    )
    assert not same.enabled
    assert "separate" in same.blocked_reason

    missing = load_telegram_config(env={"TELEGRAM_CHAT_ID": "gbp-chat", "TELEGRAM_BOT_TOKEN": "gbp-token"})
    assert not missing.enabled


def test_telegram_messages_are_short_russian_and_labeled():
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
        when=when,
    )
    assert entry.startswith("<b>XAUUSD DEMO</b>")
    assert "ВХОД LONG XAUUSD" in entry
    assert "PREVIEW" not in entry
    assert close.startswith("<b>XAUUSD DEMO</b>")
    assert "ЗАКРЫТО" in close
    assert "PREVIEW" not in close


def test_send_is_blocked_in_tests_and_does_not_open_http():
    cfg = load_telegram_config(env={ENV_TOKEN: "gold-token", ENV_CHAT: "424242"})
    ok, detail = send_telegram_message(cfg, "should not send")
    assert ok is False
    assert detail == "blocked in testing"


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
    assert "PREVIEW" not in text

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


def test_exit_alert_recorded_after_realized_pnl(tmp_path: Path):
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
                commission=-0.5,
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
                profit=20.0,
                commission=-0.5,
                swap=-0.2,
                fee=-0.1,
                price=1992.50,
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
    assert "PREVIEW" not in text
    runner.run_once()
    assert len(notifier.messages) == 1


def test_no_send_does_not_alert_entry(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    notifier = RecordingNotifier()
    runner = _runner(tmp_path, terminal, now, london_long_frame(), preset="london_sweep_reclaim")
    runner._tg = notifier
    result = runner.run_once()
    assert result.sent == 0
    assert terminal.mutations == []
    assert notifier.messages == []


def test_missing_credentials_are_noop():
    from xauusd_research.demo.telegram import TelegramNotifier

    notifier = TelegramNotifier(load_telegram_config(env={}))
    notifier.notify("should stay local")
    notifier.close()
    assert notifier.cfg.enabled is False
