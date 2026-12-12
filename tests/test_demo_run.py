"""Synthetic demo-run guards, no-send default, session rules, and reconciliation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from xauusd_research.demo.clock import server_epoch_to_utc, server_wall_to_utc
from xauusd_research.demo.constants import (
    ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
    GOLD_MAGIC,
    GOLD_SYMBOL,
    KILL_SWITCH_RELATIVE,
    LOCK_RELATIVE,
    LOG_RELATIVE,
    STATE_RELATIVE,
)
from xauusd_research.demo.errors import ClockError, GuardError, OwnershipError, PreflightError, QuoteError, RiskConfigError
from xauusd_research.demo.fake_terminal import FakeTerminal
from xauusd_research.demo.guards import assert_magic_available, owned_positions
from xauusd_research.demo.preflight import run_preflight
from xauusd_research.demo.risk_config import load_risk_config, parse_risk_config
from xauusd_research.demo.cli import preflight_payload
from xauusd_research.demo.filling import ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN, allowed_filling
from xauusd_research.demo.preflight import LiveSymbolSpec, read_live_spec
from xauusd_research.demo.runner import GoldDemoRunner, select_presets
from xauusd_research.demo.state import load_state
from xauusd_research.demo.state import GoldDemoState, save_state
from xauusd_research.news import NewsCalendar, NewsEvent
from xauusd_research.research_v2.bars import complete_closed_m5
from xauusd_research.research_v2.signals import (
    LONDON_ENTRY_CUTOFF,
    LONDON_FLATTEN,
    PRIMARY_PRESETS,
    generate_setups,
)


def _minutes(start: pd.Timestamp, end: pd.Timestamp, price: float = 2000.0, spread: float = 0.04) -> list[tuple]:
    rows = []
    cursor = start
    while cursor < end:
        rows.append((cursor, price, price + 0.40, price - 0.40, price, spread))
        cursor = cursor + pd.Timedelta(minutes=1)
    return rows


def _paint(rows: list[tuple], start: pd.Timestamp, end: pd.Timestamp, o, h, l, c) -> list[tuple]:
    out = []
    for row in rows:
        ts = row[0]
        if start <= ts < end:
            out.append((ts, o, h, l, c, row[5]))
        else:
            out.append(row)
    return out


def _frame(rows: list[tuple]) -> pd.DataFrame:
    index = pd.DatetimeIndex([r[0] for r in rows], tz="UTC", name="time")
    return pd.DataFrame(
        {
            "open": [r[1] for r in rows],
            "high": [r[2] for r in rows],
            "low": [r[3] for r in rows],
            "close": [r[4] for r in rows],
            "tick_volume": [10.0] * len(rows),
            "spread": [r[5] for r in rows],
        },
        index=index,
    )


def _london_history() -> list[tuple]:
    day = "2026-01-12"
    start = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=3)
    end = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=12)
    rows = _minutes(start, end, price=2000.0)
    day0 = pd.Timestamp(day, tz="UTC")
    rows = _paint(rows, day0, day0 + pd.Timedelta(hours=8), 2000.0, 2000.4, 1999.6, 2000.0)
    rows = _paint(rows, day0, day0 + pd.Timedelta(minutes=5), 2000.0, 2010.0, 1990.0, 2000.0)
    rows = _paint(rows, day0 + pd.Timedelta(hours=8), day0 + pd.Timedelta(hours=11), 2000.0, 2000.4, 1999.6, 2000.0)
    return rows


def _set_m5(rows: list[tuple], open_ts: pd.Timestamp, o, h, l, c) -> list[tuple]:
    return _paint(rows, open_ts, open_ts + pd.Timedelta(minutes=5), o, h, l, c)


def london_long_frame() -> pd.DataFrame:
    rows = _london_history()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    sweep = day0 + pd.Timedelta(hours=8)
    rows = _set_m5(rows, sweep, 1990.2, 1990.4, 1989.70, 1990.40)
    confirm_close = sweep + pd.Timedelta(minutes=5)
    rows = _paint(rows, confirm_close, day0 + pd.Timedelta(hours=11), 1990.50, 1990.70, 1990.20, 1990.50)
    return _frame(rows)


def ny_long_frame() -> pd.DataFrame:
    day = "2026-01-12"
    open_utc = pd.Timestamp(f"{day} 14:30", tz="UTC")
    start = open_utc - pd.Timedelta(days=2)
    end = open_utc + pd.Timedelta(hours=4)
    rows = _minutes(start, end, price=2000.0)
    rows = _paint(rows, open_utc, open_utc + pd.Timedelta(minutes=15), 2000.0, 2000.6, 1999.4, 2000.0)
    rows = _paint(rows, open_utc, open_utc + pd.Timedelta(minutes=5), 2000.0, 2001.0, 1999.0, 2000.0)
    breakout = open_utc + pd.Timedelta(minutes=15)
    rows = _set_m5(rows, breakout, 2000.5, 2002.6, 2000.4, 2002.4)
    retest = breakout + pd.Timedelta(minutes=5)
    rows = _set_m5(rows, retest, 2002.0, 2002.2, 2000.85, 2001.40)
    confirm_close = retest + pd.Timedelta(minutes=5)
    rows = _paint(rows, confirm_close, open_utc + pd.Timedelta(hours=3), 2001.45, 2001.60, 2001.30, 2001.45)
    return _frame(rows)


def _epoch_for(now: pd.Timestamp) -> int:
    # Winter US standard time: server wall = UTC+2.
    wall = (pd.Timestamp(now).tz_convert("UTC") + pd.Timedelta(hours=2)).tz_localize(None)
    return int(pd.Timestamp(wall, tz="UTC").timestamp())


def _ready_terminal(now: pd.Timestamp, bid: float, ask: float) -> FakeTerminal:
    terminal = FakeTerminal()
    terminal.tick.bid = bid
    terminal.tick.ask = ask
    terminal.tick.time = _epoch_for(now)
    return terminal


def _risk_file(tmp_path: Path, **overrides) -> Path:
    payload = {
        "risk_per_trade_pct": 0.25,
        "max_concurrent_exposure_lots": 1.0,
        "max_daily_loss_usd": 250.0,
        "max_trades_per_day": 2,
    }
    payload.update(overrides)
    path = tmp_path / "gold_risk.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _covering_news(now: pd.Timestamp) -> NewsCalendar:
    return NewsCalendar(
        events=[
            NewsEvent(time_utc=now - pd.Timedelta(days=20), currency="EUR", impact="low", name="cover-start"),
            NewsEvent(time_utc=now + pd.Timedelta(days=20), currency="EUR", impact="low", name="cover-end"),
        ]
    )


def _runner(tmp_path: Path, terminal: FakeTerminal, now: pd.Timestamp, m1: pd.DataFrame, **kwargs) -> GoldDemoRunner:
    return GoldDemoRunner(
        terminal,
        root=tmp_path,
        now=now,
        max_quote_age_seconds=kwargs.pop("max_quote_age_seconds", 15),
        m1=m1,
        news=kwargs.pop("news", _covering_news(now)),
        **kwargs,
    )


def test_gold_paths_and_magic_are_separate():
    assert GOLD_MAGIC not in {770031, 20260606}
    assert_magic_available(GOLD_MAGIC)
    assert LOCK_RELATIVE.startswith("logs/xauusd_demo/")
    assert STATE_RELATIVE.startswith("state/xauusd_demo/")
    assert LOG_RELATIVE.startswith("logs/xauusd_demo/")
    assert KILL_SWITCH_RELATIVE.startswith("state/xauusd_demo/")


def test_preflight_accepts_demo_pepperstone_xauusd():
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    report = run_preflight(terminal, now=now, max_quote_age_seconds=15)
    assert report.server == "Pepperstone-Demo"
    assert report.symbol == "XAUUSD"
    assert report.spec.contract_size == 100.0
    assert terminal.mutations == []
    assert terminal.login_calls == 0


def test_preflight_rejects_real_account_wrong_server_and_suffix():
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.account.trade_mode = 2
    with pytest.raises(GuardError, match="not DEMO"):
        run_preflight(terminal, now=now, max_quote_age_seconds=15)
    terminal.account.trade_mode = 0
    terminal.account.server = "Pepperstone-Live"
    with pytest.raises(GuardError, match="Pepperstone-Demo"):
        run_preflight(terminal, now=now, max_quote_age_seconds=15)
    terminal.account.server = "Pepperstone-Demo"
    with pytest.raises(GuardError, match="XAUUSD"):
        run_preflight(terminal, now=now, max_quote_age_seconds=15, symbol="XAUUSD.a")
    terminal.symbol.name = "XAUUSD.a"
    with pytest.raises(GuardError, match="XAUUSD"):
        run_preflight(terminal, now=now, max_quote_age_seconds=15)


def test_stale_missing_quote_and_missing_age_fail_closed():
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.tick.time = _epoch_for(now - pd.Timedelta(seconds=60))
    with pytest.raises(QuoteError, match="stale"):
        run_preflight(terminal, now=now, max_quote_age_seconds=15)
    terminal.tick = None
    with pytest.raises(QuoteError, match="missing"):
        run_preflight(_ready_terminal(now, 1990.50, 1990.54), now=now, max_quote_age_seconds=None)
    missing = _ready_terminal(now, 1990.50, 1990.54)
    missing.tick = None
    with pytest.raises(QuoteError, match="missing"):
        run_preflight(missing, now=now, max_quote_age_seconds=15)


def test_missing_account_or_spec_fails_closed():
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.account = None
    with pytest.raises(GuardError, match="missing"):
        run_preflight(terminal, now=now, max_quote_age_seconds=15)
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.symbol.trade_tick_size = 0
    with pytest.raises(PreflightError, match="tick size"):
        run_preflight(terminal, now=now, max_quote_age_seconds=15)


def test_ambiguous_clock_fails_closed():
    with pytest.raises(ClockError):
        server_wall_to_utc(pd.Timestamp("2026-01-12 10:00:00", tz="UTC"))
    with pytest.raises(ClockError):
        server_epoch_to_utc(0)
    # A wall time that cannot be assigned a unique US server offset.
    ambiguous = pd.Timestamp("2026-03-08 04:30:00")
    # Either conversion succeeds uniquely or fails closed; it must not return two instants.
    try:
        converted = server_wall_to_utc(ambiguous)
        assert converted.tzinfo is not None
    except ClockError:
        pass


def test_risk_config_rejects_missing_and_placeholders(tmp_path: Path):
    with pytest.raises(RiskConfigError, match="required"):
        load_risk_config(None)
    with pytest.raises(RiskConfigError):
        parse_risk_config({})
    with pytest.raises(RiskConfigError, match="placeholder"):
        parse_risk_config(
            {
                "risk_per_trade_pct": "FILL_GOLD_RISK",
                "max_concurrent_exposure_lots": 1.0,
                "max_daily_loss_usd": 100.0,
                "max_trades_per_day": 2,
            }
        )
    example = Path(__file__).resolve().parents[1] / "config" / "demo" / "xauusd_risk.example.json"
    with pytest.raises(RiskConfigError):
        load_risk_config(example)
    loaded = load_risk_config(_risk_file(tmp_path))
    assert loaded.max_trades_per_day == 2


def test_default_no_send_does_not_mutate(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    result = _runner(tmp_path, terminal, now, london_long_frame(), preset="london_sweep_reclaim").run_once()
    assert result.sent == 0
    assert terminal.mutations == []
    assert "orders_disabled" in result.skipped


def test_enable_orders_without_risk_config_fails_before_send(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=None,
    )
    with pytest.raises(RiskConfigError):
        runner.run_once()
    assert terminal.mutations == []


def test_guards_block_mutations_for_account_server_symbol(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    risk = _risk_file(tmp_path)
    for mutate in ("account", "server", "symbol"):
        terminal = _ready_terminal(now, 1990.50, 1990.54)
        if mutate == "account":
            terminal.account.trade_mode = 2
        elif mutate == "server":
            terminal.account.server = "Other-Demo"
        else:
            terminal.symbol.name = "XAUUSDm"
        runner = _runner(
            tmp_path / mutate,
            terminal,
            now,
            london_long_frame(),
            preset="london_sweep_reclaim",
            enable_demo_orders=True,
            risk_config_path=risk,
        )
        with pytest.raises((GuardError, PreflightError)):
            runner.run_once()
        assert terminal.mutations == []


def test_enabled_orders_send_exact_xauusd_after_guards(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 1
    assert terminal.mutations
    assert terminal.mutations[0]["symbol"] == GOLD_SYMBOL
    assert terminal.mutations[0]["magic"] == GOLD_MAGIC
    assert terminal.login_calls == 0


def test_london_session_rules_unchanged():
    built = generate_setups(complete_closed_m5(london_long_frame()), PRIMARY_PRESETS[0])
    assert built.setups, built.skips
    setup = built.setups[0]
    assert LONDON_ENTRY_CUTOFF == "10:00"
    assert LONDON_FLATTEN == "11:00"
    assert setup.cutoff_utc == pd.Timestamp("2026-01-12 10:00", tz="UTC")
    assert setup.flatten_utc == pd.Timestamp("2026-01-12 11:00", tz="UTC")
    assert setup.confirm_close < setup.cutoff_utc
    assert setup.target_mode == "absolute"


def test_london_entry_at_cutoff_is_not_sent(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 10:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 0
    assert terminal.mutations == []


def test_ny_session_rules_unchanged_and_cutoff(tmp_path: Path):
    built = generate_setups(complete_closed_m5(ny_long_frame()), PRIMARY_PRESETS[1])
    assert built.setups, built.skips
    setup = built.setups[0]
    assert setup.cutoff_utc == pd.Timestamp("2026-01-12 16:00", tz="UTC")
    assert setup.flatten_utc == pd.Timestamp("2026-01-12 17:00", tz="UTC")
    assert setup.target_mode == "r_from_fill"
    assert setup.confirm_close == pd.Timestamp("2026-01-12 14:55", tz="UTC")

    now = pd.Timestamp("2026-01-12 14:55:10", tz="UTC")
    terminal = _ready_terminal(now, 2001.45, 2001.49)
    result = _runner(tmp_path, terminal, now, ny_long_frame(), preset="ny_compressed_orb_retest").run_once()
    assert result.sent == 0
    assert terminal.mutations == []
    assert "orders_disabled" in result.skipped

    late = pd.Timestamp("2026-01-12 16:00:00", tz="UTC")
    terminal_late = _ready_terminal(late, 2001.45, 2001.49)
    late_result = _runner(
        tmp_path / "late",
        terminal_late,
        late,
        ny_long_frame(),
        preset="ny_compressed_orb_retest",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert late_result.sent == 0
    assert terminal_late.mutations == []


def test_news_blackout_blocks_entry(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    news = NewsCalendar(
        events=[
            NewsEvent(time_utc=now - pd.Timedelta(days=2), currency="EUR", impact="low", name="cover-start"),
            NewsEvent(time_utc=now, currency="USD", impact="high", name="CPI"),
            NewsEvent(time_utc=now + pd.Timedelta(days=2), currency="EUR", impact="low", name="cover-end"),
        ],
    )
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        news=news,
    ).run_once()
    assert result.sent == 0
    assert "news_blackout" in result.skipped
    assert terminal.mutations == []


def test_ownership_guards_before_close_and_modify(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(
        SimpleNamespace(
            ticket=77,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
            sl=1990.0,
            tp=1995.0,
            type=0,
            comment="xau_v2_demo",
            time=terminal.tick.time,
        )
    )
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    with pytest.raises(OwnershipError, match="not reconciled"):
        runner.run_once()
    assert terminal.mutations == []

    foreign = SimpleNamespace(
        ticket=88,
        symbol="GBPJPY",
        magic=GOLD_MAGIC,
        volume=0.10,
        price_open=190.0,
        sl=189.0,
        tp=191.0,
        type=0,
        comment="x",
        time=terminal.tick.time,
    )
    with pytest.raises(OwnershipError, match="other than XAUUSD"):
        owned_positions(
            [foreign],
            account=terminal.account,
            reconciled={"88": {"symbol": "GBPJPY", "magic": GOLD_MAGIC, "volume": 0.10}},
        )


def test_netted_unattributed_position_fails_closed(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.account.margin_mode = ACCOUNT_MARGIN_MODE_RETAIL_NETTING
    terminal.positions.append(
        SimpleNamespace(
            ticket=91,
            symbol="XAUUSD",
            magic=0,
            volume=0.20,
            price_open=1990.5,
            sl=0.0,
            tp=0.0,
            type=0,
            comment="",
            time=terminal.tick.time,
        )
    )
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    with pytest.raises(OwnershipError):
        runner.run_once()
    assert terminal.mutations == []


def test_flatten_closes_only_reconciled_gold_ticket(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(
        SimpleNamespace(
            ticket=55,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
            sl=1989.0,
            tp=2000.0,
            type=0,
            comment="xau_v2_demo",
            time=terminal.tick.time,
        )
    )
    terminal.positions.append(
        SimpleNamespace(
            ticket=56,
            symbol="XAUUSD",
            magic=20260606,
            volume=0.10,
            price_open=1990.5,
            sl=1989.0,
            tp=2000.0,
            type=0,
            comment="other",
            time=terminal.tick.time,
        )
    )
    save_state(
        tmp_path / STATE_RELATIVE,
        GoldDemoState(
            day="2026-01-12",
            reconciled={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                }
            },
        ),
    )
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.closed == 1
    assert terminal.mutations[0]["position"] == 55
    assert terminal.mutations[0]["symbol"] == "XAUUSD"
    assert all(item.get("position") != 56 for item in terminal.mutations)


def test_modify_runs_guards_and_updates_owned_stops(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:10:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(
        SimpleNamespace(
            ticket=61,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
            sl=0.0,
            tp=0.0,
            type=0,
            comment="xau_v2_demo",
            time=terminal.tick.time,
        )
    )
    save_state(
        tmp_path / STATE_RELATIVE,
        GoldDemoState(
            day="2026-01-12",
            reconciled={
                "61": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                }
            },
        ),
    )
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.modified == 1
    assert terminal.mutations[0]["action"] == 6
    assert terminal.mutations[0]["symbol"] == "XAUUSD"

    terminal.account.trade_mode = 2
    terminal.mutations.clear()
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    with pytest.raises(GuardError, match="not DEMO"):
        runner.run_once()
    assert terminal.mutations == []


def test_rejected_submission_is_not_duplicated(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.send_mode = "reject"
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    first = runner.run_once()
    assert first.sent == 0
    assert len(terminal.mutations) == 1
    assert terminal.positions == []
    second = runner.run_once()
    assert second.sent == 0
    assert len(terminal.mutations) == 1


def test_unknown_submission_reconciles_without_resend(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.send_mode = "unknown"
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    first = runner.run_once()
    assert first.sent == 0
    assert len(terminal.mutations) == 1
    state = json.loads((tmp_path / STATE_RELATIVE).read_text(encoding="utf-8"))
    assert state["pending"]["status"] == "unknown"
    second = runner.run_once()
    assert second.sent == 0
    assert len(terminal.mutations) == 1


def test_unknown_submission_adopts_unique_matching_position(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.send_mode = "unknown"
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    runner.run_once()
    pending = json.loads((tmp_path / STATE_RELATIVE).read_text(encoding="utf-8"))["pending"]
    terminal.positions.append(
        SimpleNamespace(
            ticket=7001,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=float(pending["volume"]),
            price_open=1990.54,
            sl=float(pending["sl"]),
            tp=float(pending["tp"]),
            type=0,
            comment="xau_v2_demo",
            time=terminal.tick.time,
        )
    )
    runner.run_once()
    state = json.loads((tmp_path / STATE_RELATIVE).read_text(encoding="utf-8"))
    assert state["pending"] is None
    assert "7001" in state["reconciled"]
    assert len(terminal.mutations) == 1


def test_kill_switch_blocks_new_entries(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    path = tmp_path / KILL_SWITCH_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("stop\n", encoding="utf-8")
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 0
    assert "kill_switch" in result.skipped
    assert terminal.mutations == []


def test_corrupt_state_fails_closed(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    path = tmp_path / STATE_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not-json", encoding="utf-8")
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    with pytest.raises(Exception, match="unreadable"):
        runner.run_once()
    assert terminal.mutations == []
    assert path.read_text(encoding="utf-8") == "{not-json"


def test_placeholder_risk_rejected_when_orders_enabled(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    example = Path(__file__).resolve().parents[1] / "config" / "demo" / "xauusd_risk.example.json"
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=example,
    )
    with pytest.raises(RiskConfigError):
        runner.run_once()
    assert terminal.mutations == []


def test_preflight_payload_omits_login():
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    report = run_preflight(terminal, now=now, max_quote_age_seconds=15)
    payload = preflight_payload(report)
    assert "login" not in payload
    assert "1001" not in json.dumps(payload)
    assert payload["orders_sent"] == 0


def test_select_presets_priority_is_asia_london_ny():
    assert select_presets(["ny_compressed_orb_retest", "london_sweep_reclaim"]) == [
        "london_sweep_reclaim",
        "ny_compressed_orb_retest",
    ]
    assert select_presets(["both"]) == [
        "asia_tokyo_orb_retest",
        "london_sweep_reclaim",
        "ny_compressed_orb_retest",
    ]
    assert select_presets("asia_tokyo_orb_retest") == ["asia_tokyo_orb_retest"]


def test_once_runs_one_cycle_and_continuous_holds_lock(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    runner = _runner(tmp_path, terminal, now, london_long_frame(), preset="london_sweep_reclaim")
    runner.run(once=True, max_cycles=5)
    assert runner.cycles_run == 1

    seen = []

    def sleeper(_seconds: float) -> None:
        seen.append((tmp_path / "cont" / LOCK_RELATIVE).is_file())

    continuous = _runner(
        tmp_path / "cont",
        _ready_terminal(now, 1990.50, 1990.54),
        now,
        london_long_frame(),
        preset=["london_sweep_reclaim", "ny_compressed_orb_retest"],
        now_fn=lambda: now,
        sleeper=sleeper,
    )
    continuous.run(once=False, max_cycles=3)
    assert continuous.cycles_run == 3
    assert seen == [True, True]
    assert not (tmp_path / "cont" / LOCK_RELATIVE).exists()


def test_continuous_manages_exit_on_later_cycle(tmp_path: Path):
    start = pd.Timestamp("2026-01-12 10:30:00", tz="UTC")
    later = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(start, 1990.50, 1990.54)
    terminal.positions.append(
        SimpleNamespace(
            ticket=55,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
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
            reconciled={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                }
            },
        ),
    )
    stamps = iter([start, later, later])

    def now_fn():
        current = next(stamps, later)
        terminal.tick.time = _epoch_for(current)
        return current

    runner = _runner(
        tmp_path,
        terminal,
        start,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        now_fn=now_fn,
        sleeper=lambda _seconds: None,
    )
    runner.run(once=False, max_cycles=2)
    assert any(item.get("position") == 55 for item in terminal.mutations)
    assert terminal.mutations[0]["type_filling"] in {ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN}


def test_shared_trade_cap_blocks_second_preset_entry(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    save_state(tmp_path / STATE_RELATIVE, GoldDemoState(day="2026-01-12", trades=1))
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset=["both"],
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path, max_trades_per_day=1),
    ).run_once()
    assert result.sent == 0
    assert "max_trades" in result.skipped
    assert terminal.mutations == []


def test_shared_exposure_blocks_another_entry(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(
        SimpleNamespace(
            ticket=55,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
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
            reconciled={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                }
            },
        ),
    )
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset=["both"],
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path, max_concurrent_exposure_lots=0.10),
    ).run_once()
    assert result.sent == 0
    assert "one_position_at_a_time" in result.skipped


def test_login_change_blocks_mutation(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    runner.run_once()
    assert len(terminal.mutations) == 1
    terminal.account.login = 2002
    terminal.mutations.clear()
    with pytest.raises(GuardError, match="account changed"):
        runner.run_once()
    assert terminal.mutations == []


def test_refetch_missing_ticket_blocks_close(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(
        SimpleNamespace(
            ticket=55,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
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
            reconciled={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                }
            },
        ),
    )
    original = terminal.positions_get
    calls = {"n": 0}

    def wrapped(symbol=None, ticket=None):
        rows = original(symbol=symbol, ticket=ticket)
        if ticket is not None:
            calls["n"] += 1
            if calls["n"] >= 1:
                return []
        return rows

    terminal.positions_get = wrapped
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    with pytest.raises(OwnershipError, match="ticket"):
        runner.run_once()
    assert terminal.mutations == []


def test_fill_policy_follows_symbol_capabilities():
    base = dict(
        name="XAUUSD",
        digits=2,
        point=0.01,
        tick_size=0.01,
        tick_value=1.0,
        contract_size=100.0,
        volume_min=0.01,
        volume_step=0.01,
        volume_max=50.0,
        stops_level=0.0,
    )
    assert allowed_filling(LiveSymbolSpec(**base, filling_mode=1, trade_exemode=1)) == ORDER_FILLING_FOK
    assert allowed_filling(LiveSymbolSpec(**base, filling_mode=2, trade_exemode=0)) == ORDER_FILLING_IOC
    assert allowed_filling(LiveSymbolSpec(**base, filling_mode=1, trade_exemode=2)) == ORDER_FILLING_FOK
    assert allowed_filling(LiveSymbolSpec(**base, filling_mode=2, trade_exemode=2)) == ORDER_FILLING_IOC
    assert allowed_filling(LiveSymbolSpec(**base, filling_mode=0, trade_exemode=3)) == ORDER_FILLING_RETURN
    with pytest.raises(PreflightError):
        allowed_filling(LiveSymbolSpec(**base, filling_mode=0, trade_exemode=2))
    with pytest.raises(PreflightError):
        allowed_filling(LiveSymbolSpec(**base, filling_mode=None, trade_exemode=1))
    with pytest.raises(PreflightError):
        allowed_filling(LiveSymbolSpec(**base, filling_mode=0, trade_exemode=1))


def test_entry_uses_allowed_filling_and_order_check(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.symbol.filling_mode = 2
    terminal.symbol.trade_exemode = 0
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 1
    assert terminal.checks
    assert terminal.checks[0]["type_filling"] == ORDER_FILLING_IOC
    assert terminal.mutations[0]["type_filling"] == ORDER_FILLING_IOC
    assert terminal.checks[0]["price"] == terminal.mutations[0]["price"]
    assert terminal.checks[0]["volume"] == terminal.mutations[0]["volume"]

    blocked = _ready_terminal(now, 1990.50, 1990.54)
    blocked.check_mode = "fail"
    failed = _runner(
        tmp_path / "check",
        blocked,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    rejected = failed.run_once()
    assert rejected.sent == 0
    assert "order_check_rejected" in rejected.skipped
    assert blocked.mutations == []


def test_changed_quote_fails_closed(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    original = terminal.symbol_info_tick
    reads = {"n": 0}

    def changing(symbol):
        tick = original(symbol)
        reads["n"] += 1
        if reads["n"] >= 3:
            tick.bid = float(tick.bid) + 1.0
            tick.ask = float(tick.ask) + 1.0
        return tick

    terminal.symbol_info_tick = changing
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 0
    assert "quote_changed" in result.skipped
    assert terminal.mutations == []


def test_prices_snap_to_tick_grid(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.503, 1990.547)
    terminal.symbol.trade_tick_size = 0.01
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 1
    request = terminal.mutations[0]
    for key in ("price", "sl", "tp"):
        steps = round(float(request[key]) / 0.01)
        assert abs(float(request[key]) - steps * 0.01) < 1e-9
    lots = float(request["volume"])
    assert abs(lots / 0.01 - round(lots / 0.01)) < 1e-8


def test_stale_news_blocks_entry_but_not_protective_exit(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    stale = NewsCalendar(
        events=[NewsEvent(time_utc=now - pd.Timedelta(days=3), currency="EUR", impact="low", name="old")]
    )
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        news=stale,
    ).run_once()
    assert result.sent == 0
    assert "stale_news" in result.skipped
    assert terminal.mutations == []

    flatten_at = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    closer = _ready_terminal(flatten_at, 1990.50, 1990.54)
    closer.positions.append(
        SimpleNamespace(
            ticket=55,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
            sl=1989.0,
            tp=2000.0,
            type=0,
            comment="xau_v2_demo",
            time=closer.tick.time,
        )
    )
    save_state(
        tmp_path / "exit" / STATE_RELATIVE,
        GoldDemoState(
            day="2026-01-12",
            reconciled={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                }
            },
        ),
    )
    closed = _runner(
        tmp_path / "exit",
        closer,
        flatten_at,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        news=stale,
    ).run_once()
    assert closed.closed == 1
    assert closer.mutations[0]["position"] == 55
    assert "type_filling" in closer.mutations[0]


def test_kill_switch_does_not_block_protective_exit(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    path = tmp_path / KILL_SWITCH_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("stop\n", encoding="utf-8")
    terminal.positions.append(
        SimpleNamespace(
            ticket=55,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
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
            reconciled={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                }
            },
        ),
    )
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.closed == 1
    assert terminal.mutations[0]["position"] == 55


def test_non_usd_account_blocks_new_entry(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.account.currency = "EUR"
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 0
    assert "non_usd_account" in result.skipped
    assert terminal.mutations == []


def test_actual_usd_loss_books_fees_once_across_restart(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(
        SimpleNamespace(
            ticket=55,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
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
            reconciled={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                }
            },
        ),
    )
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    runner.run_once()
    state = load_state(tmp_path / STATE_RELATIVE)
    assert "55" in state.awaiting_pnl
    assert state.realized_loss_usd == 0.0
    terminal.deals.append(
        SimpleNamespace(
            position_id=55,
            magic=GOLD_MAGIC,
            symbol="XAUUSD",
            profit=0.0,
            commission=-0.5,
            swap=0.0,
            fee=0.0,
            time=_epoch_for(now),
            entry=0,
            volume=0.10,
        )
    )
    terminal.deals.append(
        SimpleNamespace(
            position_id=55,
            magic=0,
            symbol="XAUUSD",
            profit=-10.0,
            commission=-1.0,
            swap=-0.5,
            fee=-0.25,
            time=_epoch_for(now),
            entry=1,
            volume=0.10,
        )
    )
    runner.run_once()
    booked = load_state(tmp_path / STATE_RELATIVE)
    assert booked.realized_loss_usd == pytest.approx(12.25)
    assert "55" in booked.booked_close_tickets
    assert "55" not in booked.awaiting_pnl

    restarted = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    restarted.run_once()
    again = load_state(tmp_path / STATE_RELATIVE)
    assert again.realized_loss_usd == pytest.approx(12.25)
    assert again.booked_close_tickets.count("55") == 1


def test_day_rollover_books_prior_close_once(tmp_path: Path):
    close_time = pd.Timestamp("2026-01-12 21:30:00", tz="UTC")
    next_day = pd.Timestamp("2026-01-12 22:30:00", tz="UTC")
    terminal = _ready_terminal(next_day, 1990.50, 1990.54)
    save_state(
        tmp_path / STATE_RELATIVE,
        GoldDemoState(
            day="2026-01-12",
            realized_loss_usd=4.0,
            awaiting_pnl={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                }
            },
        ),
    )
    terminal.deals.append(
        SimpleNamespace(
            position_id=55,
            magic=GOLD_MAGIC,
            symbol="XAUUSD",
            profit=0.0,
            commission=0.0,
            swap=0.0,
            fee=0.0,
            time=_epoch_for(close_time),
            entry=0,
            volume=0.10,
        )
    )
    terminal.deals.append(
        SimpleNamespace(
            position_id=55,
            magic=GOLD_MAGIC,
            symbol="XAUUSD",
            profit=-3.0,
            commission=-0.4,
            swap=-0.1,
            fee=0.0,
            time=_epoch_for(close_time),
            entry=1,
            volume=0.10,
        )
    )
    _runner(
        tmp_path,
        terminal,
        next_day,
        london_long_frame(),
        preset="london_sweep_reclaim",
    ).run_once()
    state = load_state(tmp_path / STATE_RELATIVE)
    assert state.day == "2026-01-13"
    assert "55" in state.booked_close_tickets
    assert state.realized_loss_usd == pytest.approx(0.0)
    _runner(
        tmp_path,
        terminal,
        next_day,
        london_long_frame(),
        preset="london_sweep_reclaim",
    ).run_once()
    again = load_state(tmp_path / STATE_RELATIVE)
    assert again.booked_close_tickets.count("55") == 1
    assert again.realized_loss_usd == pytest.approx(0.0)


def test_partial_fill_records_actual_volume(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.send_mode = "partial"
    terminal.partial_fraction = 0.5
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 1
    state = load_state(tmp_path / STATE_RELATIVE)
    assert len(state.reconciled) == 1
    recorded = next(iter(state.reconciled.values()))
    assert recorded["volume"] == pytest.approx(float(terminal.positions[0].volume))
    assert recorded["volume"] < float(terminal.mutations[0]["volume"])


def test_restart_does_not_duplicate_filled_signal(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    first = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    assert first.run_once().sent == 1
    assert len(terminal.mutations) == 1
    restarted = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    )
    restarted.run_once()
    assert len(terminal.mutations) == 1


def test_default_no_send_on_continuous_run(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="both",
        now_fn=lambda: now,
        sleeper=lambda _seconds: None,
    )
    result = runner.run(once=False, max_cycles=2)
    assert result.sent == 0
    assert terminal.mutations == []
    assert runner.cycles_run == 2


def test_reconnect_after_disconnect(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.connected = False
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        now_fn=lambda: now,
        sleeper=lambda _seconds: None,
    )
    runner.run(once=True)
    assert terminal.attach_calls >= 1
    assert terminal.connected is True
    assert terminal.mutations == []


def test_missed_signal_is_not_acted_on(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:07:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 0
    assert "missed_signal" in result.skipped
    assert terminal.mutations == []


def test_shutdown_manages_due_exit_and_logs(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(
        SimpleNamespace(
            ticket=55,
            symbol="XAUUSD",
            magic=GOLD_MAGIC,
            volume=0.10,
            price_open=1990.5,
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
            reconciled={
                "55": {
                    "symbol": "XAUUSD",
                    "magic": GOLD_MAGIC,
                    "volume": 0.10,
                    "direction": "long",
                    "sl": 1989.0,
                    "tp": 2000.0,
                    "flatten_utc": "2026-01-12T11:00:00+00:00",
                }
            },
        ),
    )
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        now_fn=lambda: now,
    )
    runner.run(once=True)
    log = (tmp_path / LOG_RELATIVE).read_text(encoding="utf-8")
    assert "shutdown" in log
    assert any(item.get("position") == 55 for item in terminal.mutations)


def test_market_execution_entry_uses_symbol_filling(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.symbol.trade_exemode = 2
    terminal.symbol.filling_mode = 1
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 1
    assert terminal.mutations[0]["type_filling"] == ORDER_FILLING_FOK
    assert terminal.mutations[0]["type_filling"] != ORDER_FILLING_RETURN


def test_loss_tick_value_is_used_when_present(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    spec = read_live_spec(terminal)
    assert spec.tick_value == 1.0
    terminal.symbol.trade_tick_value_loss = 0
    with pytest.raises(PreflightError, match="loss tick"):
        read_live_spec(terminal)


def test_infinite_risk_limit_is_rejected():
    with pytest.raises(RiskConfigError, match="finite"):
        parse_risk_config(
            {
                "risk_per_trade_pct": 0.25,
                "max_concurrent_exposure_lots": 1.0,
                "max_daily_loss_usd": float("inf"),
                "max_trades_per_day": 2,
            }
        )


def _owned_position(ticket: int, *, sl: float, tp: float) -> SimpleNamespace:
    return SimpleNamespace(
        ticket=ticket,
        symbol="XAUUSD",
        magic=GOLD_MAGIC,
        volume=0.10,
        price_open=1990.5,
        sl=sl,
        tp=tp,
        type=0,
        comment="xau_v2_demo",
        time=0,
    )


def _owned_state(ticket: int, *, sl: float, tp: float, flatten: str) -> GoldDemoState:
    return GoldDemoState(
        day="2026-01-12",
        reconciled={
            str(ticket): {
                "symbol": "XAUUSD",
                "magic": GOLD_MAGIC,
                "volume": 0.10,
                "direction": "long",
                "sl": sl,
                "tp": tp,
                "flatten_utc": flatten,
            }
        },
    )


def test_ambiguous_close_stays_pending_across_restart_and_shutdown(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(_owned_position(55, sl=1989.0, tp=2000.0))
    terminal.send_mode = "placed"
    save_state(tmp_path / STATE_RELATIVE, _owned_state(55, sl=1989.0, tp=2000.0, flatten="2026-01-12T11:00:00+00:00"))
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        now_fn=lambda: now,
    )
    runner.run_once()
    state = load_state(tmp_path / STATE_RELATIVE)
    assert state.pending is not None
    assert state.pending["kind"] == "close"
    assert len(terminal.mutations) == 1
    assert terminal.positions and int(terminal.positions[0].ticket) == 55

    runner.run_once()
    assert len(terminal.mutations) == 1
    assert load_state(tmp_path / STATE_RELATIVE).pending["kind"] == "close"

    restarted = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        now_fn=lambda: now,
    )
    restarted.run(once=True)
    assert len(terminal.mutations) == 1
    pending = load_state(tmp_path / STATE_RELATIVE).pending
    assert pending is not None
    assert pending["kind"] == "close"
    assert pending["ticket"] == "55"


def test_ambiguous_modify_stays_pending_across_restart_and_shutdown(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:10:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(_owned_position(61, sl=0.0, tp=0.0))
    terminal.send_mode = "unknown"
    save_state(tmp_path / STATE_RELATIVE, _owned_state(61, sl=1989.0, tp=2000.0, flatten="2026-01-12T11:00:00+00:00"))
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        now_fn=lambda: now,
    )
    runner.run_once()
    state = load_state(tmp_path / STATE_RELATIVE)
    assert state.pending is not None
    assert state.pending["kind"] == "modify"
    assert len(terminal.mutations) == 1
    assert float(terminal.positions[0].sl) == 0.0

    runner.run_once()
    assert len(terminal.mutations) == 1

    restarted = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        now_fn=lambda: now,
    )
    restarted.run(once=True)
    assert len(terminal.mutations) == 1
    pending = load_state(tmp_path / STATE_RELATIVE).pending
    assert pending is not None
    assert pending["kind"] == "modify"
    assert float(terminal.positions[0].sl) == 0.0


def test_invalid_news_coverage_blocks_entry_but_not_due_exit(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    bad = tmp_path / "live_news.json"
    bad.write_text("{not-json", encoding="utf-8")
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        live_news_path=bad,
    ).run_once()
    assert result.sent == 0
    assert "stale_news" in result.skipped
    assert terminal.mutations == []

    flatten_at = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    closer = _ready_terminal(flatten_at, 1990.50, 1990.54)
    closer.positions.append(_owned_position(55, sl=1989.0, tp=2000.0))
    save_state(
        tmp_path / "exit" / STATE_RELATIVE,
        _owned_state(55, sl=1989.0, tp=2000.0, flatten="2026-01-12T11:00:00+00:00"),
    )
    closed = _runner(
        tmp_path / "exit",
        closer,
        flatten_at,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        live_news_path=bad,
    ).run_once()
    assert closed.closed == 1
    assert closer.mutations[0]["position"] == 55


def test_incomplete_deal_history_blocks_new_entry(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    save_state(
        tmp_path / STATE_RELATIVE,
        GoldDemoState(
            day="2026-01-12",
            awaiting_pnl={"55": {"symbol": "XAUUSD", "magic": GOLD_MAGIC, "volume": 0.10}},
        ),
    )
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 0
    assert "unaccounted_close" in result.skipped
    assert terminal.mutations == []
    state = load_state(tmp_path / STATE_RELATIVE)
    assert "55" in state.awaiting_pnl
    assert "55" not in state.booked_close_tickets


def test_sixth_combined_entry_is_blocked(tmp_path: Path):
    with pytest.raises(RiskConfigError, match="5"):
        parse_risk_config(
            {
                "risk_per_trade_pct": 0.25,
                "max_concurrent_exposure_lots": 1.0,
                "max_daily_loss_usd": 250.0,
                "max_trades_per_day": 6,
            }
        )
    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    save_state(tmp_path / STATE_RELATIVE, GoldDemoState(day="2026-01-12", trades=5))
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset=["both"],
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path, max_trades_per_day=5),
    ).run_once()
    assert result.sent == 0
    assert "max_trades" in result.skipped
    assert terminal.mutations == []

    lower = _ready_terminal(now, 1990.50, 1990.54)
    save_state(tmp_path / "lower" / STATE_RELATIVE, GoldDemoState(day="2026-01-12", trades=2))
    capped = _runner(
        tmp_path / "lower",
        lower,
        now,
        london_long_frame(),
        preset=["both"],
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path, max_trades_per_day=2),
    ).run_once()
    assert capped.sent == 0
    assert "max_trades" in capped.skipped
    assert lower.mutations == []


def test_shutdown_without_opt_in_sends_nothing(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.positions.append(_owned_position(55, sl=0.0, tp=0.0))
    save_state(
        tmp_path / STATE_RELATIVE,
        _owned_state(55, sl=1989.0, tp=2000.0, flatten="2026-01-12T11:00:00+00:00"),
    )
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        now_fn=lambda: now,
    )
    result = runner.run(once=True)
    assert result.sent == 0
    assert terminal.mutations == []
    assert terminal.checks == []


def test_working_partial_close_is_not_followed_by_remainder_close(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.symbol.trade_exemode = 3
    terminal.symbol.filling_mode = 0
    terminal.positions.append(_owned_position(55, sl=1989.0, tp=2000.0))
    terminal.send_mode = "placed_partial"
    save_state(tmp_path / STATE_RELATIVE, _owned_state(55, sl=1989.0, tp=2000.0, flatten="2026-01-12T11:00:00+00:00"))
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        now_fn=lambda: now,
    )
    runner.run_once()
    assert len(terminal.mutations) == 1
    assert terminal.mutations[0]["type_filling"] == 2
    assert abs(float(terminal.positions[0].volume) - 0.06) < 1e-9
    runner.run_once()
    assert len(terminal.mutations) == 1
    pending = load_state(tmp_path / STATE_RELATIVE).pending
    assert pending is not None
    assert pending["kind"] == "close"

    restarted = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        now_fn=lambda: now,
    )
    restarted.run(once=True)
    assert len(terminal.mutations) == 1
    pending = load_state(tmp_path / STATE_RELATIVE).pending
    assert pending is not None
    assert pending["kind"] == "close"
    assert abs(float(terminal.positions[0].volume) - 0.06) < 1e-9


def test_canceled_partial_close_allows_one_sized_follow_up(tmp_path: Path):
    now = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.symbol.trade_exemode = 3
    terminal.symbol.filling_mode = 0
    terminal.positions.append(_owned_position(55, sl=1989.0, tp=2000.0))
    terminal.send_mode = "placed_partial"
    save_state(tmp_path / STATE_RELATIVE, _owned_state(55, sl=1989.0, tp=2000.0, flatten="2026-01-12T11:00:00+00:00"))
    runner = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        now_fn=lambda: now,
    )
    runner.run_once()
    assert len(terminal.mutations) == 1
    terminal.orders[0].state = 2
    terminal.send_mode = "success"
    runner.run_once()
    assert len(terminal.mutations) == 2
    assert abs(float(terminal.mutations[1]["volume"]) - 0.06) < 1e-9
    assert terminal.mutations[1]["position"] == 55
    runner.run_once()
    assert len(terminal.mutations) == 2


def _write_live_news(path: Path, *, start: str, end: str, verified: str, events: list[dict]) -> None:
    path.write_text(
        json.dumps(
            {
                "coverage_start_utc": start,
                "coverage_end_utc": end,
                "verified_at_utc": verified,
                "events": events,
            }
        ),
        encoding="utf-8",
    )


def test_news_coverage_window_and_qualifying_event(tmp_path: Path):
    from xauusd_research.demo.live_news import live_news_blocks_entry, live_news_covers_entry, load_live_news

    at = pd.Timestamp("2026-01-12 15:00:00", tz="UTC")
    short = tmp_path / "short.json"
    _write_live_news(
        short,
        start="2026-01-12T14:00:00+00:00",
        end="2026-01-12T15:15:00+00:00",
        verified="2026-01-12T14:30:00+00:00",
        events=[],
    )
    snapshot = load_live_news(short)
    assert snapshot.ok
    assert not live_news_covers_entry(snapshot, at, at)

    complete = tmp_path / "complete.json"
    _write_live_news(
        complete,
        start="2026-01-12T14:00:00+00:00",
        end="2026-01-12T16:00:00+00:00",
        verified="2026-01-12T14:30:00+00:00",
        events=[
            {
                "time_utc": "2026-01-12T15:25:00+00:00",
                "currency": "USD",
                "impact": "high",
                "name": "CPI",
            }
        ],
    )
    covered = load_live_news(complete)
    assert covered.ok
    assert live_news_covers_entry(covered, at, at)
    assert live_news_blocks_entry(covered, at, at)

    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    early = tmp_path / "early.json"
    _write_live_news(
        early,
        start="2026-01-12T07:00:00+00:00",
        end="2026-01-12T08:20:10+00:00",
        verified="2026-01-12T07:30:00+00:00",
        events=[],
    )
    blocked = _runner(
        tmp_path / "early-run",
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        live_news_path=early,
    ).run_once()
    assert blocked.sent == 0
    assert "stale_news" in blocked.skipped
    assert terminal.mutations == []

    event_path = tmp_path / "event.json"
    _write_live_news(
        event_path,
        start="2026-01-12T07:00:00+00:00",
        end="2026-01-12T09:00:00+00:00",
        verified="2026-01-12T07:30:00+00:00",
        events=[
            {
                "time_utc": (now + pd.Timedelta(minutes=25)).isoformat(),
                "currency": "USD",
                "impact": "high",
                "name": "CPI",
            }
        ],
    )
    event_terminal = _ready_terminal(now, 1990.50, 1990.54)
    event_result = _runner(
        tmp_path / "event-run",
        event_terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        live_news_path=event_path,
    ).run_once()
    assert event_result.sent == 0
    assert "news_blackout" in event_result.skipped
    assert event_terminal.mutations == []

    flatten_at = pd.Timestamp("2026-01-12 11:00:00", tz="UTC")
    closer = _ready_terminal(flatten_at, 1990.50, 1990.54)
    closer.positions.append(_owned_position(55, sl=1989.0, tp=2000.0))
    save_state(
        tmp_path / "exit" / STATE_RELATIVE,
        _owned_state(55, sl=1989.0, tp=2000.0, flatten="2026-01-12T11:00:00+00:00"),
    )
    closed = _runner(
        tmp_path / "exit",
        closer,
        flatten_at,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
        live_news_path=early,
    ).run_once()
    assert closed.closed == 1
    assert closer.mutations[0]["position"] == 55


def test_slipped_partial_fill_open_risk_uses_actual_fill(tmp_path: Path):
    from xauusd_research.demo.preflight import read_live_spec
    from xauusd_research.demo.sizing_live import open_risk_usd

    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    terminal = _ready_terminal(now, 1990.50, 1990.54)
    terminal.send_mode = "partial"
    terminal.partial_fraction = 0.5
    terminal.partial_slip = 0.20
    result = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert result.sent == 1
    state = load_state(tmp_path / STATE_RELATIVE)
    record = next(iter(state.reconciled.values()))
    position = terminal.positions[0]
    spec = read_live_spec(terminal)
    ok, measured, reason = open_risk_usd(
        fill_price=position.price_open,
        volume=position.volume,
        stop=position.sl,
        verified_stop=record["sl"],
        spec=spec,
    )
    assert ok, reason
    expected = abs(float(position.price_open) - float(position.sl)) / spec.tick_size * spec.tick_value * float(position.volume)
    assert measured == pytest.approx(expected)
    assert record["open_risk_usd"] == pytest.approx(expected)
    assert record["volume"] == pytest.approx(float(position.volume))
    assert record["price_open"] == pytest.approx(float(position.price_open))
    assert float(position.price_open) == pytest.approx(float(terminal.mutations[0]["price"]) + 0.20)

    position.sl = 0.0
    ticket = next(iter(state.reconciled))
    state.reconciled[ticket]["sl"] = 0.0
    state.attempted_signals = []
    save_state(tmp_path / STATE_RELATIVE, state)
    blocked = _runner(
        tmp_path,
        terminal,
        now,
        london_long_frame(),
        preset="london_sweep_reclaim",
        enable_demo_orders=True,
        risk_config_path=_risk_file(tmp_path),
    ).run_once()
    assert blocked.sent == 0
    assert "unknown_open_risk" in blocked.skipped
    assert len(terminal.mutations) == 1


def test_live_news_empty_events_need_explicit_coverage(tmp_path: Path):
    from xauusd_research.demo.live_news import live_news_covers_entry, load_live_news

    now = pd.Timestamp("2026-01-12 08:05:10", tz="UTC")
    path = tmp_path / "live_news.json"
    path.write_text(
        json.dumps(
            {
                "coverage_start_utc": "2026-01-10T00:00:00+00:00",
                "coverage_end_utc": "2026-01-14T00:00:00+00:00",
                "verified_at_utc": "2026-01-12T06:00:00+00:00",
                "events": [],
            }
        ),
        encoding="utf-8",
    )
    snapshot = load_live_news(path)
    assert snapshot.ok
    assert snapshot.calendar is not None
    assert snapshot.calendar.events == []
    assert live_news_covers_entry(snapshot, now)
    stale = tmp_path / "stale.json"
    stale.write_text(
        json.dumps(
            {
                "coverage_start_utc": "2026-01-01T00:00:00+00:00",
                "coverage_end_utc": "2026-01-02T00:00:00+00:00",
                "verified_at_utc": "2026-01-01T06:00:00+00:00",
                "events": [],
            }
        ),
        encoding="utf-8",
    )
    assert not live_news_covers_entry(load_live_news(stale), now)


def test_live_news_verified_at_allows_72h_weekend_gap(tmp_path: Path):
    from xauusd_research.demo.constants import LIVE_NEWS_MAX_AGE_HOURS
    from xauusd_research.demo.live_news import live_news_covers_entry, load_live_news

    assert LIVE_NEWS_MAX_AGE_HOURS == 72
    now = pd.Timestamp("2026-12-14 07:00:00", tz="UTC")
    fresh = tmp_path / "fresh.json"
    _write_live_news(
        fresh,
        start="2026-12-12T00:00:00+00:00",
        end="2026-12-19T00:00:00+00:00",
        verified="2026-12-12T14:00:00+00:00",  # Saturday → Monday London (~41h)
        events=[],
    )
    assert live_news_covers_entry(load_live_news(fresh), now)
    too_old = tmp_path / "too_old.json"
    _write_live_news(
        too_old,
        start="2026-12-12T00:00:00+00:00",
        end="2026-12-19T00:00:00+00:00",
        verified="2026-12-11T06:00:00+00:00",  # >72h before Monday
        events=[],
    )
    assert not live_news_covers_entry(load_live_news(too_old), now)


def test_prepare_live_news_includes_known_usd_highs(tmp_path: Path):
    from xauusd_research.demo.live_news import live_news_covers_entry, load_live_news, prepare_live_news

    path = tmp_path / "xauusd_live_news.json"
    payload = prepare_live_news(
        path,
        now=pd.Timestamp("2026-12-12 12:00:00", tz="UTC"),
        coverage_days=7,
    )
    assert path.is_file()
    names = {event["name"] for event in payload["events"]}
    assert "PPI" in names
    assert "Retail Sales" in names
    assert "S&P Global Manufacturing PMI" in names
    snapshot = load_live_news(path)
    assert snapshot.ok
    assert live_news_covers_entry(snapshot, pd.Timestamp("2026-12-14 08:00:00", tz="UTC"))


def test_prepare_live_news_refuses_empty_without_allow(tmp_path: Path):
    from xauusd_research.demo.live_news import prepare_live_news

    path = tmp_path / "empty.json"
    with pytest.raises(ValueError, match="no known USD high-impact"):
        prepare_live_news(
            path,
            now=pd.Timestamp("2027-03-01 12:00:00", tz="UTC"),
            coverage_days=7,
            known_events=(),
        )
    assert not path.exists()
    payload = prepare_live_news(
        path,
        now=pd.Timestamp("2027-03-01 12:00:00", tz="UTC"),
        coverage_days=7,
        known_events=(),
        allow_empty=True,
    )
    assert payload["events"] == []
    assert path.is_file()


def test_ensure_risk_copies_defaults(tmp_path: Path):
    from xauusd_research.demo.risk_config import ensure_risk_config

    defaults = tmp_path / "defaults.json"
    defaults.write_text(
        json.dumps(
            {
                "risk_per_trade_pct": 1.0,
                "max_concurrent_exposure_lots": 0.5,
                "max_daily_loss_usd": 1500,
                "max_trades_per_day": 5,
            }
        ),
        encoding="utf-8",
    )
    target = tmp_path / "nested" / "xauusd_risk.json"
    risk = ensure_risk_config(target, defaults_path=defaults)
    assert target.is_file()
    assert risk.risk_per_trade_pct == 1.0
    assert risk.max_trades_per_day == 5
    # second call keeps existing file unless force=True
    target.write_text(
        json.dumps(
            {
                "risk_per_trade_pct": 0.25,
                "max_concurrent_exposure_lots": 0.05,
                "max_daily_loss_usd": 50,
                "max_trades_per_day": 2,
            }
        ),
        encoding="utf-8",
    )
    again = ensure_risk_config(target, defaults_path=defaults)
    assert again.risk_per_trade_pct == 0.25
    forced = ensure_risk_config(target, defaults_path=defaults, force=True)
    assert forced.max_daily_loss_usd == 1500
    assert forced.max_trades_per_day == 5


def test_cli_prepare_live_news_and_ensure_risk(tmp_path: Path):
    from xauusd_research.demo import cli as demo_cli

    defaults = tmp_path / "defaults.json"
    defaults.write_text(
        json.dumps(
            {
                "risk_per_trade_pct": 0.5,
                "max_concurrent_exposure_lots": 0.1,
                "max_daily_loss_usd": 100,
                "max_trades_per_day": 3,
            }
        ),
        encoding="utf-8",
    )
    risk_path = tmp_path / "xauusd_risk.json"
    news_path = tmp_path / "xauusd_live_news.json"
    assert demo_cli.main(["ensure-risk", "--path", str(risk_path), "--defaults", str(defaults)]) == 0
    assert risk_path.is_file()
    assert demo_cli.main(["prepare-live-news", "--path", str(news_path), "--days", "7"]) == 0
    assert news_path.is_file()
