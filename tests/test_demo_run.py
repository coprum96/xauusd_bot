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
from xauusd_research.demo.runner import GoldDemoRunner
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


def _runner(tmp_path: Path, terminal: FakeTerminal, now: pd.Timestamp, m1: pd.DataFrame, **kwargs) -> GoldDemoRunner:
    return GoldDemoRunner(
        terminal,
        root=tmp_path,
        now=now,
        max_quote_age_seconds=kwargs.pop("max_quote_age_seconds", 15),
        m1=m1,
        news=kwargs.pop("news", NewsCalendar(events=[])),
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
        events=[NewsEvent(time_utc=now, currency="USD", impact="high", name="CPI")],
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
