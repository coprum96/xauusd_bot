"""Synthetic coverage for exploratory research-v2. No real-data performance run."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from xauusd_research.config import COST_SCENARIOS, InstrumentSpec, load_instrument_spec
from xauusd_research.news import NewsCalendar, NewsEvent
from xauusd_research.research_v2.bars import complete_closed_m5, wilder_atr
from xauusd_research.research_v2.engine import run_v2_backtest
from xauusd_research.research_v2.loader import ScopedInputError, load_scoped_m1
from xauusd_research.research_v2.signals import PRIMARY_PRESETS, generate_setups
from xauusd_research.strategies.base import Preset, load_presets
from xauusd_research.timeutils import localize_mt5_server_index


EXPECTED_HASHES = {
    "mom_london_1_0atr_slope": "c53cdd2ad7fb4ddc",
    "mom_ny_0_9atr": "3323ea6a32ba6472",
    "rb_london_1_5r": "66b4a5b7354ee5c4",
    "rb_london_2r_slope": "f2033a2fa7503825",
    "rb_ny_1_5r": "1d801bc7a581be9f",
    "tp_london_slope": "ea64f7396e6320d0",
}


def _spec() -> InstrumentSpec:
    return InstrumentSpec(
        symbol="XAUUSD",
        symbol_suffix="",
        broker_name="TestBroker",
        server_name="TestServer-Demo",
        server_timezone="Etc/GMT-2",
        server_dst_rule="US",
        digits=2,
        point=0.01,
        tick_size=0.01,
        tick_value=1.0,
        trade_contract_size=100.0,
        volume_min=0.01,
        volume_step=0.01,
        volume_max=50.0,
        stops_level=0.0,
        commission_per_lot_per_side_usd=0.0,
    )


def _empty_news() -> NewsCalendar:
    return NewsCalendar(events=[], coverage_warning=None)


def _frame(rows: list[tuple]) -> pd.DataFrame:
    index = pd.DatetimeIndex([r[0] for r in rows], tz="UTC", name="time")
    return pd.DataFrame(
        {
            "open": [r[1] for r in rows],
            "high": [r[2] for r in rows],
            "low": [r[3] for r in rows],
            "close": [r[4] for r in rows],
            "tick_volume": [10.0] * len(rows),
            "spread": [r[5] if len(r) > 5 else 0.20 for r in rows],
        },
        index=index,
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


def _london_history(day: str = "2026-01-12") -> list[tuple]:
    """Weekday London winter day plus prior complete M5 history for ATR."""
    start = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=3)
    end = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=12)
    rows = _minutes(start, end, price=2000.0)
    day0 = pd.Timestamp(day, tz="UTC")
    # Reference range 00:00-08:00 London = UTC in winter. Keep L=1990, H=2010.
    rows = _paint(rows, day0, day0 + pd.Timedelta(hours=8), 2000.0, 2000.4, 1999.6, 2000.0)
    rows = _paint(rows, day0, day0 + pd.Timedelta(minutes=5), 2000.0, 2010.0, 1990.0, 2000.0)
    # Quiet bars through the sweep window until overwritten by a test.
    rows = _paint(rows, day0 + pd.Timedelta(hours=8), day0 + pd.Timedelta(hours=11), 2000.0, 2000.4, 1999.6, 2000.0)
    return rows


def _set_m5(rows: list[tuple], open_ts: pd.Timestamp, o, h, l, c) -> list[tuple]:
    return _paint(rows, open_ts, open_ts + pd.Timedelta(minutes=5), o, h, l, c)


def _long_sweep_rows(reclaim_next: bool = False) -> pd.DataFrame:
    rows = _london_history()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    sweep = day0 + pd.Timedelta(hours=8)
    # ATR is near the quiet true range. A sweep of 0.20A below 1990 needs a clear excursion.
    if reclaim_next:
        rows = _set_m5(rows, sweep, 1990.2, 1990.4, 1989.70, 1989.90)
        rows = _set_m5(rows, sweep + pd.Timedelta(minutes=5), 1990.1, 1990.5, 1989.85, 1990.40)
        confirm_close = sweep + pd.Timedelta(minutes=10)
    else:
        rows = _set_m5(rows, sweep, 1990.2, 1990.4, 1989.70, 1990.40)
        confirm_close = sweep + pd.Timedelta(minutes=5)
    # Stay between the absolute stop and the midpoint until the 11:00 flatten.
    rows = _paint(rows, confirm_close, day0 + pd.Timedelta(hours=11), 1990.50, 1990.70, 1990.20, 1990.50)
    rows = _paint(rows, day0 + pd.Timedelta(hours=11), day0 + pd.Timedelta(hours=11, minutes=2), 1990.50, 1990.60, 1990.40, 1990.50)
    return _frame(rows)


def _short_sweep_rows() -> pd.DataFrame:
    rows = _london_history()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    sweep = day0 + pd.Timedelta(hours=8)
    rows = _set_m5(rows, sweep, 2009.8, 2010.30, 2009.6, 2009.60)
    confirm_close = sweep + pd.Timedelta(minutes=5)
    rows = _paint(rows, confirm_close, day0 + pd.Timedelta(hours=11), 2009.50, 2009.70, 2009.30, 2009.50)
    return _frame(rows)


def test_original_six_preset_hashes_unchanged():
    root = Path(__file__).resolve().parents[1]
    presets = []
    for path in sorted((root / "config" / "presets").glob("*.json")):
        presets.append(Preset(**json.loads(path.read_text(encoding="utf-8"))))
    assert len(presets) == 6
    got = {p.name: p.params_hash() for p in presets}
    assert got == EXPECTED_HASHES
    # Serialization stays the dataclass field order used by the original registry.
    sample = presets[0].to_dict()
    payload = json.dumps(sample, sort_keys=True, default=str)
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16] == presets[0].params_hash()


def test_original_registry_still_caps_at_six(tmp_path: Path):
    src = Path(__file__).resolve().parents[1] / "config" / "presets"
    dest = tmp_path / "presets"
    dest.mkdir()
    for path in src.glob("*.json"):
        dest.joinpath(path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = load_presets(dest)
    assert len(loaded) == 6
    extra = dest / "extra.json"
    extra.write_text((src / "rb_london_1_5r.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="max 6 presets"):
        load_presets(dest)


def test_wilder_atr_differs_from_simple_mean_and_uses_closed_values():
    index = pd.date_range("2026-01-05", periods=20, freq="5min", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [2000.0] * 20,
            "high": [2001.0] * 20,
            "low": [1999.0] * 20,
            "close": [2000.0] * 20,
        },
        index=index,
    )
    frame.loc[index[16], "high"] = 2010.0
    atr = wilder_atr(frame, 14)
    assert pd.isna(atr.iloc[12])
    assert atr.iloc[13] == pytest.approx(2.0)
    # The spike is not visible before its own bar.
    assert atr.iloc[15] == pytest.approx(2.0)
    assert atr.iloc[16] > atr.iloc[15]


def test_london_windows_are_dst_aware():
    winter = _long_sweep_rows()
    m5 = complete_closed_m5(winter)
    built = generate_setups(m5, PRIMARY_PRESETS[0])
    assert built.setups, built.skips
    setup = built.setups[0]
    assert setup.direction == "long"
    # Winter London 08:00 is 08:00 UTC; confirmation close of the 08:00 bar is 08:05 UTC.
    assert setup.signal_time == pd.Timestamp("2026-01-12 08:00", tz="UTC")
    assert setup.confirm_close == pd.Timestamp("2026-01-12 08:05", tz="UTC")
    assert setup.flatten_utc == pd.Timestamp("2026-01-12 11:00", tz="UTC")

    # Summer: 2026-07-06 is a Monday, London is UTC+1, so 08:00 local is 07:00 UTC.
    rows = _london_history("2026-07-06")
    day_local_open = pd.Timestamp("2026-07-06 07:00", tz="UTC")
    # Rebuild reference in summer UTC. _london_history paints 00:00-08:00 UTC, which is wrong for summer.
    # Paint the summer reference 23:00 previous day? London 00:00 BST = 23:00 previous UTC.
    start = pd.Timestamp("2026-07-05 23:00", tz="UTC")
    rows = _paint(rows, start, start + pd.Timedelta(hours=8), 2000.0, 2000.4, 1999.6, 2000.0)
    rows = _paint(rows, start, start + pd.Timedelta(minutes=5), 2000.0, 2010.0, 1990.0, 2000.0)
    rows = _set_m5(rows, day_local_open, 1990.2, 1990.4, 1989.70, 1990.40)
    summer = generate_setups(complete_closed_m5(_frame(rows)), PRIMARY_PRESETS[0])
    assert summer.setups, summer.skips
    assert summer.setups[0].signal_time == day_local_open
    assert summer.setups[0].flatten_utc == pd.Timestamp("2026-07-06 10:00", tz="UTC")


def test_london_short_mirror_and_next_bar_reclaim():
    short = generate_setups(complete_closed_m5(_short_sweep_rows()), PRIMARY_PRESETS[0])
    assert short.setups, short.skips
    assert short.setups[0].direction == "short"
    assert short.setups[0].sl > 2010.30

    nxt = generate_setups(complete_closed_m5(_long_sweep_rows(reclaim_next=True)), PRIMARY_PRESETS[0])
    assert nxt.setups, nxt.skips
    assert nxt.setups[0].signal_time == pd.Timestamp("2026-01-12 08:05", tz="UTC")
    assert nxt.setups[0].direction == "long"


def test_london_expiry_two_sided_and_no_lookahead():
    rows = _london_history()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    sweep = day0 + pd.Timedelta(hours=8)
    rows = _set_m5(rows, sweep, 1990.2, 1990.4, 1989.70, 1989.90)
    # Failed reclaim stays outside, without itself qualifying as a fresh sweep.
    rows = _set_m5(rows, sweep + pd.Timedelta(minutes=5), 1989.96, 1989.98, 1989.94, 1989.92)
    expired = generate_setups(complete_closed_m5(_frame(rows)), PRIMARY_PRESETS[0])
    assert not expired.setups
    assert any(reason == "reclaim_expired" for _, _, reason in expired.skips)

    rows = _london_history()
    rows = _set_m5(rows, sweep, 2000.0, 2010.30, 1989.70, 2000.0)
    two = generate_setups(complete_closed_m5(_frame(rows)), PRIMARY_PRESETS[0])
    assert not two.setups
    assert any(reason == "two_sided_sweep" for _, _, reason in two.skips)

    # A later bar must not change the frozen range or the first setup.
    base = generate_setups(complete_closed_m5(_long_sweep_rows()), PRIMARY_PRESETS[0])
    mutated_rows = _london_history()
    mutated_rows = _set_m5(mutated_rows, sweep, 1990.2, 1990.4, 1989.70, 1990.40)
    mutated_rows = _paint(
        mutated_rows,
        sweep + pd.Timedelta(minutes=5),
        day0 + pd.Timedelta(hours=11),
        1990.50,
        2100.0,
        1990.20,
        1990.50,
    )
    mutated = generate_setups(complete_closed_m5(_frame(mutated_rows)), PRIMARY_PRESETS[0])
    assert base.setups[0].sl == mutated.setups[0].sl
    assert base.setups[0].tp == mutated.setups[0].tp
    assert base.setups[0].atr == mutated.setups[0].atr


def test_london_incomplete_range_and_gap():
    frame = _long_sweep_rows()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    dropped = frame.drop(frame.loc[day0 : day0 + pd.Timedelta(minutes=2)].index)
    built = generate_setups(complete_closed_m5(dropped), PRIMARY_PRESETS[0])
    assert not any(s.local_date == "2026-01-12" and s.signal_time.date().isoformat() == "2026-01-12" for s in built.setups)
    assert any(reason == "incomplete_reference_range" for _, _, reason in built.skips)

    gapped = _long_sweep_rows().drop(pd.Timestamp("2026-01-12 08:02", tz="UTC"))
    # The sweep bar itself becomes incomplete, so the window gaps before a complete sweep.
    gap_built = generate_setups(complete_closed_m5(gapped), PRIMARY_PRESETS[0])
    assert not gap_built.setups or gap_built.setups[0].signal_time != pd.Timestamp("2026-01-12 08:00", tz="UTC")


def test_weekend_is_ignored():
    rows = _london_history("2026-01-10")  # Saturday
    day0 = pd.Timestamp("2026-01-10", tz="UTC")
    rows = _set_m5(rows, day0 + pd.Timedelta(hours=8), 1990.2, 1990.4, 1989.70, 1990.40)
    built = generate_setups(complete_closed_m5(_frame(rows)), PRIMARY_PRESETS[0])
    assert all(pd.Timestamp(s.local_date).weekday() < 5 for s in built.setups)


def _ny_rows(direction: str = "long", summer: bool = False) -> pd.DataFrame:
    day = "2026-07-06" if summer else "2026-01-12"
    # Winter NY 09:30 = 14:30 UTC. Summer NY 09:30 = 13:30 UTC.
    open_utc = pd.Timestamp(f"{day} 13:30" if summer else f"{day} 14:30", tz="UTC")
    start = open_utc - pd.Timedelta(days=2)
    end = open_utc + pd.Timedelta(hours=4)
    rows = _minutes(start, end, price=2000.0)
    # Opening range three bars: keep width small relative to ATR.
    rows = _paint(rows, open_utc, open_utc + pd.Timedelta(minutes=15), 2000.0, 2000.6, 1999.4, 2000.0)
    rows = _paint(rows, open_utc, open_utc + pd.Timedelta(minutes=5), 2000.0, 2001.0, 1999.0, 2000.0)
    breakout = open_utc + pd.Timedelta(minutes=15)  # 09:45
    if direction == "long":
        rows = _set_m5(rows, breakout, 2000.5, 2002.6, 2000.4, 2002.4)
        retest = breakout + pd.Timedelta(minutes=5)
        rows = _set_m5(rows, retest, 2002.0, 2002.2, 2000.85, 2001.40)
        confirm_close = retest + pd.Timedelta(minutes=5)
        rows = _paint(rows, confirm_close, open_utc + pd.Timedelta(hours=3), 2001.45, 2001.60, 2001.30, 2001.45)
    else:
        rows = _set_m5(rows, breakout, 1999.5, 1999.6, 1997.4, 1997.6)
        retest = breakout + pd.Timedelta(minutes=5)
        rows = _set_m5(rows, retest, 1998.0, 1999.15, 1997.8, 1998.60)
        confirm_close = retest + pd.Timedelta(minutes=5)
        rows = _paint(rows, confirm_close, open_utc + pd.Timedelta(hours=3), 1998.50, 1998.65, 1998.40, 1998.50)
    return _frame(rows)


def test_ny_long_and_short_retest_and_dst():
    winter = generate_setups(complete_closed_m5(_ny_rows("long")), PRIMARY_PRESETS[1])
    assert winter.setups, winter.skips
    assert winter.setups[0].direction == "long"
    assert winter.setups[0].signal_time == pd.Timestamp("2026-01-12 14:50", tz="UTC")
    assert winter.setups[0].flatten_utc == pd.Timestamp("2026-01-12 17:00", tz="UTC")
    assert winter.setups[0].cutoff_utc == pd.Timestamp("2026-01-12 16:00", tz="UTC")

    short = generate_setups(complete_closed_m5(_ny_rows("short")), PRIMARY_PRESETS[1])
    assert short.setups, short.skips
    assert short.setups[0].direction == "short"

    summer = generate_setups(complete_closed_m5(_ny_rows("long", summer=True)), PRIMARY_PRESETS[1])
    assert summer.setups, summer.skips
    assert summer.setups[0].signal_time == pd.Timestamp("2026-07-06 13:50", tz="UTC")
    assert summer.setups[0].cutoff_utc == pd.Timestamp("2026-07-06 15:00", tz="UTC")


def test_ny_cancel_through_edge_and_expiry():
    frame = _ny_rows("long")
    retest = pd.Timestamp("2026-01-12 14:50", tz="UTC")
    cancelled = frame.copy()
    # Close back through H=2001.0 on the first retest bar.
    mask = (cancelled.index >= retest) & (cancelled.index < retest + pd.Timedelta(minutes=5))
    cancelled.loc[mask, ["open", "high", "low", "close"]] = [2000.5, 2000.8, 2000.2, 2000.6]
    built = generate_setups(complete_closed_m5(cancelled), PRIMARY_PRESETS[1])
    assert not built.setups
    assert any(reason == "close_through_broken_edge" for _, _, reason in built.skips)

    expired = frame.copy()
    for offset in (0, 5, 10):
        ts = retest + pd.Timedelta(minutes=offset)
        mask = (expired.index >= ts) & (expired.index < ts + pd.Timedelta(minutes=5))
        # Stay above H without touching it, so no retest and no cancel.
        expired.loc[mask, ["open", "high", "low", "close"]] = [2002.0, 2002.4, 2001.6, 2002.1]
    built = generate_setups(complete_closed_m5(expired), PRIMARY_PRESETS[1])
    assert not built.setups
    assert any(reason == "retest_expired" for _, _, reason in built.skips)


def _asia_rows(direction: str = "long") -> pd.DataFrame:
    # Tokyo has no DST. 09:00 JST = 00:00 UTC.
    open_utc = pd.Timestamp("2026-01-13 00:00", tz="UTC")
    start = open_utc - pd.Timedelta(days=2)
    end = open_utc + pd.Timedelta(hours=4)
    rows = _minutes(start, end, price=2000.0)
    rows = _paint(rows, open_utc, open_utc + pd.Timedelta(minutes=15), 2000.0, 2000.6, 1999.4, 2000.0)
    rows = _paint(rows, open_utc, open_utc + pd.Timedelta(minutes=5), 2000.0, 2001.0, 1999.0, 2000.0)
    breakout = open_utc + pd.Timedelta(minutes=15)  # 09:15 Tokyo
    if direction == "long":
        rows = _set_m5(rows, breakout, 2000.5, 2002.6, 2000.4, 2002.4)
        retest = breakout + pd.Timedelta(minutes=5)
        rows = _set_m5(rows, retest, 2002.0, 2002.2, 2000.85, 2001.40)
        confirm_close = retest + pd.Timedelta(minutes=5)
        rows = _paint(rows, confirm_close, open_utc + pd.Timedelta(hours=3), 2001.45, 2001.60, 2001.30, 2001.45)
    else:
        rows = _set_m5(rows, breakout, 1999.5, 1999.6, 1997.4, 1997.6)
        retest = breakout + pd.Timedelta(minutes=5)
        rows = _set_m5(rows, retest, 1998.0, 1999.15, 1997.8, 1998.60)
        confirm_close = retest + pd.Timedelta(minutes=5)
        rows = _paint(rows, confirm_close, open_utc + pd.Timedelta(hours=3), 1998.50, 1998.65, 1998.40, 1998.50)
    return _frame(rows)


def test_asia_tokyo_orb_long_and_short():
    asia = next(p for p in PRIMARY_PRESETS if p.name == "asia_tokyo_orb_retest")
    long = generate_setups(complete_closed_m5(_asia_rows("long")), asia)
    assert long.setups, long.skips
    assert long.setups[0].direction == "long"
    assert long.setups[0].signal_time == pd.Timestamp("2026-01-13 00:20", tz="UTC")
    assert long.setups[0].flatten_utc == pd.Timestamp("2026-01-13 03:00", tz="UTC")
    assert long.setups[0].cutoff_utc == pd.Timestamp("2026-01-13 02:00", tz="UTC")

    short = generate_setups(complete_closed_m5(_asia_rows("short")), asia)
    assert short.setups, short.skips
    assert short.setups[0].direction == "short"


def test_absolute_stop_is_not_recentered_and_fill_uses_exact_minute(repo_paths):
    spec = load_instrument_spec()
    frame = _long_sweep_rows()
    built = generate_setups(complete_closed_m5(frame), PRIMARY_PRESETS[0])
    setup = built.setups[0]
    result = run_v2_backtest(
        frame,
        PRIMARY_PRESETS[0],
        scenario=COST_SCENARIOS[0],
        spec=spec,
        news=_empty_news(),
    )
    assert result.trades, result.skips
    trade = result.trades[0]
    assert trade.sl == pytest.approx(setup.sl)
    assert trade.tp == pytest.approx(setup.tp)
    assert trade.entry_time == setup.confirm_close
    # Recentered stop would sit a signal-distance away from the fill, not at the absolute level.
    assert trade.sl != pytest.approx(trade.entry - abs(trade.entry - setup.sl) - 1.0) or trade.sl == pytest.approx(setup.sl)

    missing = frame.drop(setup.confirm_close)
    skipped = run_v2_backtest(
        missing,
        PRIMARY_PRESETS[0],
        scenario=COST_SCENARIOS[0],
        spec=spec,
        news=_empty_news(),
    )
    assert not skipped.trades
    assert any(s.reason == "no_exact_next_m1" for s in skipped.skips)


def test_ny_stop_stays_absolute_and_target_is_from_fill(repo_paths):
    spec = load_instrument_spec()
    frame = _ny_rows("long")
    setup = generate_setups(complete_closed_m5(frame), PRIMARY_PRESETS[1]).setups[0]
    result = run_v2_backtest(
        frame,
        PRIMARY_PRESETS[1],
        scenario=COST_SCENARIOS[0],
        spec=spec,
        news=_empty_news(),
    )
    assert result.trades, [(s.reason, s.signal_time) for s in result.skips]
    trade = result.trades[0]
    assert trade.sl == pytest.approx(setup.sl)
    assert trade.tp == pytest.approx(trade.entry + 1.5 * (trade.entry - trade.sl))


def test_spread_guard_uses_scenario_spread(repo_paths):
    spec = load_instrument_spec()
    frame = _long_sweep_rows()
    # Raw spread stays small; 2x scenario effective spread should be able to trip the guard
    # when the raw spread alone would not. Use a moderate spread relative to stop distance.
    frame = frame.copy()
    frame["spread"] = 0.04
    normal = run_v2_backtest(frame, PRIMARY_PRESETS[0], scenario=COST_SCENARIOS[0], spec=spec, news=_empty_news())
    assert normal.trades, normal.skips
    stop = normal.trades[0].stop_distance
    # Raw spread stays under the normal fraction and crosses it after the 2x scenario multiplier.
    frame["spread"] = 0.10 * stop
    kept = run_v2_backtest(frame, PRIMARY_PRESETS[0], scenario=COST_SCENARIOS[0], spec=spec, news=_empty_news())
    stressed = run_v2_backtest(frame, PRIMARY_PRESETS[0], scenario=COST_SCENARIOS[1], spec=spec, news=_empty_news())
    assert kept.trades
    assert not stressed.trades
    assert any(s.reason == "spread_gt_fraction_of_stop" for s in stressed.skips)


def test_force_close_at_cutoff(repo_paths):
    spec = load_instrument_spec()
    frame = _long_sweep_rows()
    result = run_v2_backtest(
        frame,
        PRIMARY_PRESETS[0],
        scenario=COST_SCENARIOS[0],
        spec=spec,
        news=_empty_news(),
    )
    assert result.trades
    assert result.trades[0].exit_time <= pd.Timestamp("2026-01-12 11:00", tz="UTC") or result.trades[0].exit_reason != "session_end"
    if result.trades[0].exit_reason == "session_end":
        assert result.trades[0].exit_time == pd.Timestamp("2026-01-12 11:00", tz="UTC")


def test_news_blackout_at_confirmation(repo_paths):
    spec = load_instrument_spec()
    frame = _long_sweep_rows()
    setup = generate_setups(complete_closed_m5(frame), PRIMARY_PRESETS[0]).setups[0]
    news = NewsCalendar(
        events=[NewsEvent(setup.confirm_close, "USD", "high", "NFP")],
        coverage_warning=None,
    )
    result = run_v2_backtest(frame, PRIMARY_PRESETS[0], scenario=COST_SCENARIOS[0], spec=spec, news=news)
    assert not result.trades
    assert any(s.reason == "news_blackout" for s in result.skips)


def _write_spec(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "symbol": "XAUUSD",
                "symbol_suffix": "",
                "broker_name": "TestBroker",
                "server_name": "TestServer-Demo",
                "server_timezone": "Etc/GMT-2",
                "server_dst_rule": "US",
                "digits": 2,
                "point": 0.01,
                "tick_size": 0.01,
                "tick_value": 1.0,
                "trade_contract_size": 100.0,
                "volume_min": 0.01,
                "volume_step": 0.01,
                "volume_max": 50.0,
                "stops_level": 0.0,
                "commission_per_lot_per_side_usd": 0.0,
            }
        ),
        encoding="utf-8",
    )


def _continuous_stamps(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    stamps = []
    cursor = first
    while cursor <= last:
        if cursor.weekday() < 5:
            stamps.append(cursor)
        cursor = cursor + pd.Timedelta(minutes=1)
    if stamps[0] != first:
        stamps.insert(0, first)
    if stamps[-1] != last and last.weekday() < 5:
        stamps.append(last)
    return stamps


def _server_csv(path: Path, stamps_utc: list[pd.Timestamp], *, summer: bool = False) -> None:
    # US winter server offset +2, summer +3. Naive server time = UTC + offset.
    lines = ["datetime,open,high,low,close,tick_volume,spread"]
    for ts in stamps_utc:
        offset = 3 if (summer or ts >= pd.Timestamp("2026-03-08", tz="UTC")) else 2
        if ts >= pd.Timestamp("2026-11-01", tz="UTC"):
            offset = 2
        server = (ts + pd.Timedelta(hours=offset)).tz_localize(None)
        lines.append(f"{server.strftime('%Y-%m-%d %H:%M:%S')},2000,2000.4,1999.6,2000,10,20")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bounds(path: Path, first: pd.Timestamp, train_end: pd.Timestamp) -> None:
    path.write_text(
        json.dumps(
            {
                "status": "FROZEN",
                "train_end": train_end.isoformat(),
                "validation_end": "2026-07-15T21:00:00+00:00",
                "data_first": first.isoformat(),
                "data_last": "2026-12-09T10:16:00+00:00",
                "notes": "test bounds",
            }
        ),
        encoding="utf-8",
    )


def test_scoped_loader_rejects_post_cutoff_and_full_export(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    train_end = pd.Timestamp("2026-01-12 10:20", tz="UTC")
    _bounds(bounds, first, train_end)

    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    good = tmp_path / "scoped.csv"
    _server_csv(good, stamps)
    loaded = load_scoped_m1(
        good,
        bounds_path=bounds,
        spec_path=spec,
        allow_synthetic=True,
        schedule=_continuous_fixture_schedule(),
    )
    assert loaded.first_bar == first
    assert loaded.train_rows > 0 and loaded.validation_rows > 0
    assert loaded.frame.index[-1] < pd.Timestamp("2026-07-15 21:00", tz="UTC")
    # Winter conversion: server = UTC+2, round-trip matches.
    winter_stamps = [ts for ts in stamps if ts < pd.Timestamp("2026-03-08", tz="UTC")][:6]
    raw = pd.DatetimeIndex([(ts + pd.Timedelta(hours=2)).tz_localize(None) for ts in winter_stamps])
    converted = localize_mt5_server_index(raw, server_timezone="Etc/GMT-2", server_dst_rule="US")
    assert list(converted) == winter_stamps

    late = tmp_path / "late.csv"
    _server_csv(late, stamps + [pd.Timestamp("2026-07-15 21:00", tz="UTC")], summer=True)
    with pytest.raises(ScopedInputError, match="at or after validation_end"):
        load_scoped_m1(late, bounds_path=bounds, spec_path=spec, allow_synthetic=True)

    full = tmp_path / "XAUUSD_M1.csv"
    _server_csv(full, stamps)
    with pytest.raises(ScopedInputError, match="full export"):
        load_scoped_m1(full, bounds_path=bounds, spec_path=spec, allow_synthetic=True)

    wrong_first = tmp_path / "wrong_first.csv"
    _server_csv(wrong_first, stamps[1:])
    with pytest.raises(ScopedInputError, match="expected first bar"):
        load_scoped_m1(wrong_first, bounds_path=bounds, spec_path=spec, allow_synthetic=True)


def test_summer_broker_conversion(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-07-06 10:17", tz="UTC")
    train_end = pd.Timestamp("2026-07-06 10:20", tz="UTC")
    _bounds(bounds, first, train_end)
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    path = tmp_path / "scoped_summer.csv"
    _server_csv(path, stamps, summer=True)
    loaded = load_scoped_m1(
        path,
        bounds_path=bounds,
        spec_path=spec,
        allow_synthetic=True,
        schedule=_continuous_fixture_schedule(),
    )
    assert list(loaded.frame.index) == stamps


def test_cli_help_does_not_change_original_parser():
    from xauusd_research.cli import _build_parser

    parser = _build_parser()
    actions = {action.dest for action in parser._subparsers._group_actions[0]._choices_actions}  # type: ignore[attr-defined]
    # Existing commands remain present. The v2 command is a separate entry point.
    names = set(parser._subparsers._group_actions[0].choices)  # type: ignore[attr-defined]
    assert "research" in names
    assert "research-v2" not in names
    _ = actions


def test_research_v2_cli_synthetic_fixture(tmp_path: Path, repo_paths):
    from xauusd_research.research_v2.cli import main

    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    news = tmp_path / "news.csv"
    _write_pepperstone_spec(spec)
    # Build a scoped file spanning train and validation using server time.
    first = pd.Timestamp("2026-01-12 00:00", tz="UTC")
    train_end = pd.Timestamp("2026-01-13 00:00", tz="UTC")
    _bounds(bounds, first, train_end)
    from xauusd_research.research_v2.session_schedule import default_session_schedule

    stamps = _open_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"), default_session_schedule())
    if stamps[0] != first:
        stamps.insert(0, first)
    if stamps[-1] != pd.Timestamp("2026-07-15 20:59", tz="UTC"):
        stamps.append(pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    csv_path = tmp_path / "scoped_cli.csv"
    _server_csv(csv_path, stamps)
    news.write_text(
        "event_time_utc,currency,impact,event_name\n"
        "2026-01-11T12:00:00Z,USD,high,NFP\n"
        "2026-01-15T12:00:00Z,USD,high,CPI\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports_v2"
    state = tmp_path / "state_v2"
    code = main(
        [
            "--csv",
            str(csv_path),
            "--spec",
            str(spec),
            "--bounds",
            str(bounds),
            "--news",
            str(news),
            "--reports",
            str(reports),
            "--state",
            str(state),
            "--allow-synthetic",
        ]
    )
    assert code == 0
    summary = (reports / "summary.md").read_text(encoding="utf-8")
    assert "exploratory" in summary
    assert "london_sweep_reclaim" in summary
    assert "ny_compressed_orb_retest" in summary
    assert "asia_tokyo_orb_retest" in summary
    logged = [json.loads(line) for line in (state / "variants.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert sum(1 for row in logged if row["role"] == "primary") == 3
    assert sum(1 for row in logged if row["role"] == "sensitivity") == 6
    assert all(row["exploratory"] for row in logged)
    assert all(row["ranked"] is False for row in logged)
    # Original variants log is not the v2 namespace.
    assert state.resolve() != repo_paths.variants_log.resolve()


def _london_late_rows(fill_at: str) -> pd.DataFrame:
    rows = _london_history()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    if fill_at == "10:00":
        sweep = day0 + pd.Timedelta(hours=9, minutes=55)
        rows = _set_m5(rows, sweep, 1990.2, 1990.4, 1989.70, 1990.40)
        confirm_close = sweep + pd.Timedelta(minutes=5)
    else:
        sweep = day0 + pd.Timedelta(hours=9, minutes=55)
        rows = _set_m5(rows, sweep, 1990.2, 1990.4, 1989.70, 1989.90)
        rows = _set_m5(rows, sweep + pd.Timedelta(minutes=5), 1990.1, 1990.5, 1989.85, 1990.40)
        confirm_close = sweep + pd.Timedelta(minutes=10)
    rows = _paint(rows, confirm_close, day0 + pd.Timedelta(hours=11), 1990.50, 1990.70, 1990.20, 1990.50)
    return _frame(rows)


def test_london_entry_at_1000_and_1005_rejected(repo_paths):
    spec = load_instrument_spec()
    for label, expected_fill in (("10:00", "2026-01-12 10:00"), ("10:05", "2026-01-12 10:05")):
        frame = _london_late_rows(label)
        built = generate_setups(complete_closed_m5(frame), PRIMARY_PRESETS[0])
        if built.setups:
            assert built.setups[0].confirm_close == pd.Timestamp(expected_fill, tz="UTC")
            assert built.setups[0].cutoff_utc == pd.Timestamp("2026-01-12 10:00", tz="UTC")
            assert built.setups[0].flatten_utc == pd.Timestamp("2026-01-12 11:00", tz="UTC")
        result = run_v2_backtest(
            frame, PRIMARY_PRESETS[0], scenario=COST_SCENARIOS[0], spec=spec, news=_empty_news()
        )
        assert not result.trades
        assert any(s.reason == "entry_cutoff" for s in result.skips) or not any(
            t.entry_time == pd.Timestamp(expected_fill, tz="UTC") for t in result.trades
        )
        assert all(t.entry_time < pd.Timestamp("2026-01-12 10:00", tz="UTC") for t in result.trades)


def test_london_continues_after_expired_sweep_until_first_reclaim():
    rows = _london_history()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    first = day0 + pd.Timedelta(hours=8)
    rows = _set_m5(rows, first, 1990.2, 1990.4, 1989.70, 1989.90)
    rows = _set_m5(rows, first + pd.Timedelta(minutes=5), 1989.90, 1989.95, 1989.60, 1989.80)
    later = day0 + pd.Timedelta(hours=8, minutes=20)
    rows = _set_m5(rows, later, 1990.2, 1990.4, 1989.20, 1990.40)
    built = generate_setups(complete_closed_m5(_frame(rows)), PRIMARY_PRESETS[0])
    assert built.setups, built.skips
    assert built.setups[0].signal_time >= first + pd.Timedelta(minutes=5)
    assert built.setups[0].signal_time <= later
    assert built.setups[0].direction == "long"
    assert len([s for s in built.setups if s.local_date == "2026-01-12"]) == 1


def test_london_two_sided_any_edge_excursion_skips_day():
    rows = _london_history()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    sweep = day0 + pd.Timedelta(hours=8)
    # Long sweep by the declared amount, then the next bar exceeds the high by a small amount.
    rows = _set_m5(rows, sweep, 1990.2, 1990.4, 1989.70, 1989.90)
    rows = _set_m5(rows, sweep + pd.Timedelta(minutes=5), 1990.1, 2010.05, 1989.85, 1990.40)
    later = day0 + pd.Timedelta(hours=8, minutes=30)
    rows = _set_m5(rows, later, 1990.2, 1990.4, 1989.70, 1990.40)
    built = generate_setups(complete_closed_m5(_frame(rows)), PRIMARY_PRESETS[0])
    assert not built.setups
    assert any(reason == "two_sided_sweep" for _, _, reason in built.skips)


def test_timestamp_preflight_rejects_cutoff_before_ohlc_parse(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    train_end = pd.Timestamp("2026-01-12 10:20", tz="UTC")
    _bounds(bounds, first, train_end)
    stamps = list(pd.date_range(first, periods=6, freq="min", tz="UTC"))
    path = tmp_path / "late_bad_ohlc.csv"
    _server_csv(path, stamps)
    late_server = pd.Timestamp("2026-07-15 21:00", tz="UTC") + pd.Timedelta(hours=3)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{late_server.tz_localize(None).strftime('%Y-%m-%d %H:%M:%S')},not-a-price,x,y,z,10,20\n")
    with pytest.raises(ScopedInputError, match="at or after validation_end"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=spec, allow_synthetic=True)


def test_loader_rejects_missing_spread(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    path = tmp_path / "no_spread.csv"
    path.write_text(
        "datetime,open,high,low,close,tick_volume\n"
        "2026-01-12 12:17:00,2000,2000.4,1999.6,2000,10\n",
        encoding="utf-8",
    )
    with pytest.raises(ScopedInputError, match="spread"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=spec, allow_synthetic=True)


def test_loader_rejects_truncated_validation(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = list(pd.date_range(first, periods=6, freq="min", tz="UTC"))
    path = tmp_path / "truncated.csv"
    _server_csv(path, stamps)
    with pytest.raises(ScopedInputError, match="truncated"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=spec, allow_synthetic=True)


def test_loader_timezone_uses_independent_known_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from xauusd_research.research_v2 import loader as loader_mod

    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = list(pd.date_range(first, periods=6, freq="min", tz="UTC"))
    path = tmp_path / "winter_known.csv"
    _server_csv(path, stamps)

    real = loader_mod.localize_mt5_server_index

    def shifted(index, *, server_timezone, server_dst_rule="none"):
        return real(index, server_timezone=server_timezone, server_dst_rule=server_dst_rule) + pd.Timedelta(hours=1)

    monkeypatch.setattr(loader_mod, "localize_mt5_server_index", shifted)
    with pytest.raises(ScopedInputError, match="timezone"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=spec, allow_synthetic=True)

    winter = loader_mod.independent_server_to_utc(pd.Timestamp("2026-01-15 12:00:00"), dst_rule="US")
    summer = loader_mod.independent_server_to_utc(pd.Timestamp("2026-07-06 13:00:00"), dst_rule="US")
    assert winter == pd.Timestamp("2026-01-15 10:00:00", tz="UTC")
    assert summer == pd.Timestamp("2026-07-06 10:00:00", tz="UTC")


def test_news_blackout_uses_confirmation_close_not_m5_open(repo_paths):
    spec = load_instrument_spec()
    frame = _long_sweep_rows()
    setup = generate_setups(complete_closed_m5(frame), PRIMARY_PRESETS[0]).setups[0]
    # Event whose +15 minute edge lands on the M5 open label, not on confirmation close or fill.
    event_time = setup.signal_time - pd.Timedelta(minutes=15)
    news = NewsCalendar(events=[NewsEvent(event_time, "USD", "high", "NFP")], coverage_warning=None)
    assert news.blackout(setup.signal_time)
    assert not news.blackout(setup.confirm_close)
    result = run_v2_backtest(frame, PRIMARY_PRESETS[0], scenario=COST_SCENARIOS[0], spec=spec, news=news)
    assert result.trades, result.skips
    assert not any(s.reason == "news_blackout" for s in result.skips)


def test_train_position_does_not_exit_across_split(repo_paths):
    spec = load_instrument_spec()
    frame = _long_sweep_rows()
    train_end = pd.Timestamp("2026-01-12 09:00", tz="UTC")
    result = run_v2_backtest(
        frame,
        PRIMARY_PRESETS[0],
        scenario=COST_SCENARIOS[0],
        spec=spec,
        news=_empty_news(),
        train_end=train_end,
        validation_end=pd.Timestamp("2026-07-15 21:00", tz="UTC"),
    )
    assert result.trades, result.skips
    trade = result.trades[0]
    assert trade.entry_time < train_end
    assert trade.exit_time < train_end


def test_protocol_london_cutoff_matches_code_constants():
    from xauusd_research.research_v2 import signals as sig

    root = Path(__file__).resolve().parents[1]
    protocol = json.loads((root / "config" / "research_v2" / "protocol.json").read_text(encoding="utf-8"))
    london = next(p for p in protocol["presets"] if p["name"] == "london_sweep_reclaim")
    assert london["entry_cutoff"] == "10:00"
    assert london["flatten"] == "11:00"
    assert london.get("entry_cutoff_strictly_before") is True
    assert sig.LONDON_ENTRY_CUTOFF == london["entry_cutoff"]
    assert sig.LONDON_FLATTEN == london["flatten"]
    assert sig.LONDON_ENTRY_CUTOFF_STRICTLY_BEFORE is True
    doc = (root / "docs" / "research_v2_protocol.md").read_text(encoding="utf-8")
    assert "10:00" in doc
    assert "strictly before" in doc.lower()
    assert "changelog" in doc.lower() or "amendment" in doc.lower()


def test_london_failed_reclaim_bar_can_start_fresh_sweep():
    rows = _london_history()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    first = day0 + pd.Timedelta(hours=8)
    # First sweep does not reclaim on its own bar or the next bar.
    rows = _set_m5(rows, first, 1990.2, 1990.4, 1989.70, 1989.90)
    # Failed reclaim bar closes outside, and itself qualifies as a fresh long sweep.
    failed_reclaim = first + pd.Timedelta(minutes=5)
    rows = _set_m5(rows, failed_reclaim, 1989.90, 1989.95, 1988.80, 1989.70)
    # Next bar reclaims the fresh sweep.
    reclaim = failed_reclaim + pd.Timedelta(minutes=5)
    # Reclaim bar closes inside but does not itself qualify as a fresh sweep.
    rows = _set_m5(rows, reclaim, 1989.80, 1990.50, 1989.90, 1990.40)
    built = generate_setups(complete_closed_m5(_frame(rows)), PRIMARY_PRESETS[0])
    assert built.setups, built.skips
    assert built.setups[0].signal_time == reclaim
    assert built.setups[0].direction == "long"
    # Stop is anchored on the failed reclaim bar, which started the fresh sweep.
    assert built.setups[0].sl < 1988.80


def test_london_failed_reclaim_bar_short_can_start_fresh_sweep():
    rows = _london_history()
    day0 = pd.Timestamp("2026-01-12", tz="UTC")
    first = day0 + pd.Timedelta(hours=8)
    rows = _set_m5(rows, first, 2009.8, 2010.30, 2009.6, 2010.10)
    failed_reclaim = first + pd.Timedelta(minutes=5)
    rows = _set_m5(rows, failed_reclaim, 2010.10, 2011.40, 2010.05, 2010.20)
    reclaim = failed_reclaim + pd.Timedelta(minutes=5)
    # Reclaim bar closes inside but does not itself qualify as a fresh short sweep.
    rows = _set_m5(rows, reclaim, 2010.10, 2010.15, 2009.60, 2009.70)
    built = generate_setups(complete_closed_m5(_frame(rows)), PRIMARY_PRESETS[0])
    assert built.setups, built.skips
    assert built.setups[0].signal_time == reclaim
    assert built.setups[0].direction == "short"
    assert built.setups[0].sl > 2011.40


def test_loader_rejects_validation_end_beyond_one_trading_day(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-13 20:59", tz="UTC"))
    path = tmp_path / "short_end.csv"
    _server_csv(path, stamps)
    with pytest.raises(ScopedInputError, match="truncated|trading"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=spec, allow_synthetic=True)


def _continuous_fixture_schedule(exceptions=()):
    from xauusd_research.research_v2.session_schedule import DatedException, SessionSchedule

    return SessionSchedule(
        broker="TestServer-Demo",
        platform="MT5",
        symbol="XAUUSD",
        timezone_name="UTC",
        dst_rule="none",
        session_open="00:00",
        weekday_session_end="23:59",
        friday_session_end="23:59",
        exceptions=tuple(exceptions),
        hours_source="synthetic fixture schedule",
    )


def _broker_fixture_schedule(exceptions=()):
    from xauusd_research.research_v2.session_schedule import SessionSchedule

    return SessionSchedule(
        broker="TestServer-Demo",
        platform="MT5",
        symbol="XAUUSD",
        timezone_name="Etc/GMT-2",
        dst_rule="US",
        session_open="01:01",
        weekday_session_end="23:59",
        friday_session_end="23:55",
        exceptions=tuple(exceptions),
        hours_source="synthetic fixture schedule",
    )


def _exception(start: str, end: str, reason: str, source: str):
    from xauusd_research.research_v2.session_schedule import DatedException

    return DatedException(
        start_utc=pd.Timestamp(start),
        end_utc=pd.Timestamp(end),
        reason=reason,
        source=source,
    )


def _open_stamps(start: pd.Timestamp, end: pd.Timestamp, schedule) -> list[pd.Timestamp]:
    from xauusd_research.research_v2.session_schedule import recurring_closed

    stamps = []
    cursor = start
    while cursor <= end:
        if not recurring_closed(cursor, schedule):
            stamps.append(cursor)
        cursor = cursor + pd.Timedelta(minutes=1)
    return stamps


def _index(stamps: list[pd.Timestamp]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(stamps)


def test_documented_synthetic_holiday_gap_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    from xauusd_research.research_v2.session_schedule import reject_internal_gaps

    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    gap_start = pd.Timestamp("2026-02-24 20:45", tz="UTC")
    gap_end = pd.Timestamp("2026-02-26 01:01", tz="UTC")
    stamps = [ts for ts in stamps if ts <= gap_start or ts >= gap_end]
    holiday = _exception(
        "2026-02-24T20:46:00Z",
        "2026-02-26T01:01:00Z",
        "synthetic holiday closure",
        "synthetic://holiday-fixture",
    )
    schedule = _continuous_fixture_schedule((holiday,))
    path = tmp_path / "documented_holiday_gap.csv"
    _server_csv(path, stamps)
    loaded = load_scoped_m1(
        path, bounds_path=bounds, spec_path=spec, allow_synthetic=True, schedule=schedule
    )
    assert loaded.first_bar == first
    out = capsys.readouterr().out
    assert "accepted exceptional gap" in out
    assert str(gap_start) in out or gap_start.isoformat() in out
    assert str(gap_end) in out or gap_end.isoformat() in out
    assert "duration=" in out
    assert "synthetic://holiday-fixture" in out
    accepted = reject_internal_gaps(_index(stamps), schedule)
    assert accepted
    assert accepted[0]["source"] == "synthetic://holiday-fixture"


def test_missing_minute_just_outside_holiday_start_fails():
    from xauusd_research.research_v2.session_schedule import SessionGapError, reject_internal_gaps

    holiday = _exception(
        "2026-02-24T20:46:00Z",
        "2026-02-26T01:01:00Z",
        "synthetic holiday closure",
        "synthetic://holiday-fixture",
    )
    schedule = _continuous_fixture_schedule((holiday,))
    stamps = [
        pd.Timestamp("2026-02-24 20:43", tz="UTC"),
        pd.Timestamp("2026-02-24 20:44", tz="UTC"),
        pd.Timestamp("2026-02-26 01:01", tz="UTC"),
        pd.Timestamp("2026-02-26 01:02", tz="UTC"),
    ]
    with pytest.raises(SessionGapError, match="first uncovered UTC minute") as caught:
        reject_internal_gaps(_index(stamps), schedule)
    message = str(caught.value)
    assert "2026-02-24 20:45:00+00:00" in message
    assert "2026-02-24 20:44:00+00:00" in message
    assert "2026-02-26 01:01:00+00:00" in message


def test_missing_minute_just_outside_holiday_end_fails():
    from xauusd_research.research_v2.session_schedule import SessionGapError, reject_internal_gaps

    holiday = _exception(
        "2026-02-24T20:46:00Z",
        "2026-02-26T01:01:00Z",
        "synthetic holiday closure",
        "synthetic://holiday-fixture",
    )
    schedule = _continuous_fixture_schedule((holiday,))
    stamps = [
        pd.Timestamp("2026-02-24 20:44", tz="UTC"),
        pd.Timestamp("2026-02-24 20:45", tz="UTC"),
        pd.Timestamp("2026-02-26 01:02", tz="UTC"),
        pd.Timestamp("2026-02-26 01:03", tz="UTC"),
    ]
    with pytest.raises(SessionGapError, match="first uncovered UTC minute") as caught:
        reject_internal_gaps(_index(stamps), schedule)
    message = str(caught.value)
    assert "2026-02-26 01:01:00+00:00" in message
    assert "2026-02-24 20:45:00+00:00" in message
    assert "2026-02-26 01:02:00+00:00" in message


def test_119_minute_trading_session_hole_fails():
    from xauusd_research.research_v2.session_schedule import SessionGapError, reject_internal_gaps

    schedule = _continuous_fixture_schedule()
    start = pd.Timestamp("2026-02-24 10:00", tz="UTC")
    stamps = [start, start + pd.Timedelta(minutes=120)]
    with pytest.raises(SessionGapError, match="first uncovered UTC minute") as caught:
        reject_internal_gaps(_index(stamps), schedule)
    message = str(caught.value)
    assert "2026-02-24 10:01:00+00:00" in message
    assert str(start) in message
    assert str(start + pd.Timedelta(minutes=120)) in message


def test_unscheduled_tuesday_to_thursday_outage_fails():
    from xauusd_research.research_v2.session_schedule import SessionGapError, reject_internal_gaps

    schedule = _continuous_fixture_schedule()
    start = pd.Timestamp("2026-03-03 12:00", tz="UTC")
    end = pd.Timestamp("2026-03-05 12:00", tz="UTC")
    stamps = [start, end]
    with pytest.raises(SessionGapError, match="first uncovered UTC minute") as caught:
        reject_internal_gaps(_index(stamps), schedule)
    message = str(caught.value)
    assert "2026-03-03 12:01:00+00:00" in message
    assert str(start) in message
    assert str(end) in message


def test_regular_daily_and_weekend_gaps_across_dst():
    from xauusd_research.research_v2.session_schedule import reject_internal_gaps

    schedule = _broker_fixture_schedule()
    windows = [
        (pd.Timestamp("2026-01-13 12:00", tz="UTC"), pd.Timestamp("2026-01-15 12:00", tz="UTC")),
        (pd.Timestamp("2026-01-16 12:00", tz="UTC"), pd.Timestamp("2026-01-19 12:00", tz="UTC")),
        (pd.Timestamp("2026-07-07 12:00", tz="UTC"), pd.Timestamp("2026-07-09 12:00", tz="UTC")),
        (pd.Timestamp("2026-07-10 12:00", tz="UTC"), pd.Timestamp("2026-07-13 12:00", tz="UTC")),
        (pd.Timestamp("2026-03-06 12:00", tz="UTC"), pd.Timestamp("2026-03-09 12:00", tz="UTC")),
        (pd.Timestamp("2026-10-30 12:00", tz="UTC"), pd.Timestamp("2026-11-02 12:00", tz="UTC")),
    ]
    for start, end in windows:
        stamps = _open_stamps(start, end, schedule)
        assert not stamps or stamps[0] == start
        reject_internal_gaps(_index(stamps), schedule)

    from xauusd_research.research_v2.session_schedule import recurring_closed

    # Independent UTC boundaries for the documented server-time session.
    assert not recurring_closed(pd.Timestamp("2026-01-09 21:55", tz="UTC"), schedule)
    assert recurring_closed(pd.Timestamp("2026-01-09 21:56", tz="UTC"), schedule)
    assert not recurring_closed(pd.Timestamp("2026-01-11 23:01", tz="UTC"), schedule)
    assert recurring_closed(pd.Timestamp("2026-01-11 23:00", tz="UTC"), schedule)
    assert not recurring_closed(pd.Timestamp("2026-07-10 20:55", tz="UTC"), schedule)
    assert recurring_closed(pd.Timestamp("2026-07-10 20:56", tz="UTC"), schedule)
    assert not recurring_closed(pd.Timestamp("2026-07-12 22:01", tz="UTC"), schedule)
    assert recurring_closed(pd.Timestamp("2026-07-12 22:00", tz="UTC"), schedule)
    assert recurring_closed(pd.Timestamp("2026-03-08 22:00", tz="UTC"), schedule)
    assert not recurring_closed(pd.Timestamp("2026-03-08 22:01", tz="UTC"), schedule)
    assert recurring_closed(pd.Timestamp("2026-11-01 23:00", tz="UTC"), schedule)
    assert not recurring_closed(pd.Timestamp("2026-11-01 23:01", tz="UTC"), schedule)


def test_joined_windows_pass_only_with_full_coverage():
    from xauusd_research.research_v2.session_schedule import SessionGapError, reject_internal_gaps

    stamps = [
        pd.Timestamp("2026-02-24 20:44", tz="UTC"),
        pd.Timestamp("2026-02-24 20:45", tz="UTC"),
        pd.Timestamp("2026-02-25 12:00", tz="UTC"),
    ]
    left = _exception(
        "2026-02-24T20:46:00Z",
        "2026-02-25T06:00:00Z",
        "synthetic holiday left",
        "synthetic://join-left",
    )
    adjacent = _exception(
        "2026-02-25T06:00:00Z",
        "2026-02-25T12:00:00Z",
        "synthetic holiday right",
        "synthetic://join-right",
    )
    overlapping = _exception(
        "2026-02-25T05:30:00Z",
        "2026-02-25T12:00:00Z",
        "synthetic holiday overlap",
        "synthetic://join-overlap",
    )
    separated = _exception(
        "2026-02-25T06:01:00Z",
        "2026-02-25T12:00:00Z",
        "synthetic holiday separated",
        "synthetic://join-separated",
    )
    adjacent_ok = reject_internal_gaps(_index(stamps), _continuous_fixture_schedule((left, adjacent)))
    assert adjacent_ok
    overlap_ok = reject_internal_gaps(_index(stamps), _continuous_fixture_schedule((left, overlapping)))
    assert overlap_ok
    with pytest.raises(SessionGapError, match="first uncovered UTC minute") as caught:
        reject_internal_gaps(_index(stamps), _continuous_fixture_schedule((left, separated)))
    assert "2026-02-25 06:00:00+00:00" in str(caught.value)


def test_gap_over_four_days_fails():
    from xauusd_research.research_v2.session_schedule import SessionGapError, reject_internal_gaps

    start = pd.Timestamp("2026-03-02 10:00", tz="UTC")
    end = start + pd.Timedelta(days=4, minutes=1)
    cover = _exception(
        (start + pd.Timedelta(minutes=1)).isoformat(),
        end.isoformat(),
        "synthetic long closure",
        "synthetic://long-closure",
    )
    schedule = _continuous_fixture_schedule((cover,))
    with pytest.raises(SessionGapError, match="4 days") as caught:
        reject_internal_gaps(_index([start, end]), schedule)
    message = str(caught.value)
    assert str(start) in message
    assert str(end) in message


def test_default_schedule_leaves_christmas_2024_exception_unset():
    from xauusd_research.research_v2.session_schedule import default_session_schedule

    schedule = default_session_schedule()
    assert schedule.broker == "Pepperstone-Demo"
    assert schedule.platform == "MT5"
    assert schedule.symbol == "XAUUSD"
    assert schedule.exceptions == ()
    assert not any("2024-12-24" in str(exc.start_utc) for exc in schedule.exceptions)


def test_protocol_documents_closure_coverage_rule():
    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "research_v2_protocol.md").read_text(encoding="utf-8")
    assert "documented closed sessions" in doc
    assert "first uncovered UTC minute" in doc
    assert "four-day" in doc or "4 days" in doc
    assert "Christmas 2024" in doc
    assert "unset" in doc.lower()


def test_loader_rejects_half_trading_day_gap(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    gap_start = pd.Timestamp("2026-03-03 10:00", tz="UTC")
    gap_end = pd.Timestamp("2026-03-03 16:00", tz="UTC")
    stamps = [ts for ts in stamps if not (gap_start <= ts < gap_end)]
    path = tmp_path / "half_day_gap.csv"
    _server_csv(path, stamps)
    with pytest.raises(ScopedInputError, match="first uncovered UTC minute"):
        load_scoped_m1(
            path,
            bounds_path=bounds,
            spec_path=spec,
            allow_synthetic=True,
            schedule=_continuous_fixture_schedule(),
        )


def test_loader_rejects_five_day_gap(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    gap_start = pd.Timestamp("2026-03-02 00:00", tz="UTC")
    gap_end = gap_start + pd.Timedelta(days=5)
    stamps = [ts for ts in stamps if not (gap_start <= ts < gap_end)]
    path = tmp_path / "five_day_gap.csv"
    _server_csv(path, stamps)
    with pytest.raises(ScopedInputError, match="4 days"):
        load_scoped_m1(
            path,
            bounds_path=bounds,
            spec_path=spec,
            allow_synthetic=True,
            schedule=_continuous_fixture_schedule(),
        )


def test_loader_rejects_internal_gap_larger_than_market_closure(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    gap_start = pd.Timestamp("2026-03-02 00:00", tz="UTC")
    gap_end = gap_start + pd.Timedelta(days=3)
    stamps = [ts for ts in stamps if not (gap_start <= ts < gap_end)]
    path = tmp_path / "internal_gap.csv"
    _server_csv(path, stamps)
    with pytest.raises(ScopedInputError, match="first uncovered UTC minute"):
        load_scoped_m1(
            path,
            bounds_path=bounds,
            spec_path=spec,
            allow_synthetic=True,
            schedule=_continuous_fixture_schedule(),
        )


def test_news_coverage_uses_usd_high_impact_only(tmp_path: Path):
    from xauusd_research.research_v2.evaluate import scoped_news_coverage

    path = tmp_path / "news_relevant_gap.csv"
    lines = ["event_time_utc,currency,impact,event_name"]
    lines.append("2026-01-02T12:00:00Z,USD,high,NFP")
    lines.append("2026-04-14T12:00:00Z,USD,high,CPI")
    cursor = pd.Timestamp("2026-01-03", tz="UTC")
    while cursor < pd.Timestamp("2026-04-14", tz="UTC"):
        lines.append(f"{cursor.strftime('%Y-%m-%d')}T12:00:00Z,USD,medium,Unemployment Claims")
        lines.append(f"{cursor.strftime('%Y-%m-%d')}T15:00:00Z,EUR,high,ECB")
        cursor += pd.Timedelta(days=5)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    warning = scoped_news_coverage(
        path,
        data_start=pd.Timestamp("2026-01-01 00:00", tz="UTC"),
        data_end=pd.Timestamp("2026-04-15 00:00", tz="UTC"),
    )
    assert warning
    text = warning.lower()
    assert "gap" in text or "missing" in text or "incomplete" in text
    assert "usd" in text or "high" in text or "relevant" in text


def test_news_coverage_warns_on_internal_gap(tmp_path: Path):
    from xauusd_research.research_v2.evaluate import scoped_news_coverage

    path = tmp_path / "news_gap.csv"
    path.write_text(
        "event_time_utc,currency,impact,event_name\n"
        "2026-01-01T12:00:00Z,USD,high,NFP\n"
        "2026-02-01T12:00:00Z,USD,high,CPI\n",
        encoding="utf-8",
    )
    warning = scoped_news_coverage(
        path,
        data_start=pd.Timestamp("2026-01-01 00:00", tz="UTC"),
        data_end=pd.Timestamp("2026-02-01 18:00", tz="UTC"),
    )
    assert warning
    assert "gap" in warning.lower() or "missing" in warning.lower()


def _write_pepperstone_spec(path: Path, **overrides) -> None:
    _write_spec(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["broker_name"] = "Pepperstone"
    raw["server_name"] = "Pepperstone-Demo"
    raw["symbol"] = "XAUUSD"
    raw["symbol_suffix"] = ""
    raw.update(overrides)
    path.write_text(json.dumps(raw), encoding="utf-8")


def _utc_from_server(server: str, offset: int) -> pd.Timestamp:
    return (pd.Timestamp(server) - pd.Timedelta(hours=offset)).tz_localize("UTC")


def _mt5_native_csv(
    path: Path,
    stamps_utc: list[pd.Timestamp],
    *,
    spread: bool = True,
    duplicate_open: bool = False,
    late_bad_prices: bool = False,
) -> None:
    header = ["<DATE>", "<TIME>", "<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>", "<TICKVOL>", "<VOL>"]
    if spread:
        header.append("<SPREAD>")
    if duplicate_open:
        header.append("OPEN")
    lines = ["\t".join(header)]
    for ts in stamps_utc:
        offset = 3 if ts >= pd.Timestamp("2026-03-08", tz="UTC") else 2
        if ts >= pd.Timestamp("2026-11-01", tz="UTC"):
            offset = 2
        server = (ts + pd.Timedelta(hours=offset)).tz_localize(None)
        row = [
            server.strftime("%Y.%m.%d"),
            server.strftime("%H:%M:%S"),
            "2000",
            "2000.4",
            "1999.6",
            "2000",
            "10",
            "0",
        ]
        if spread:
            row.append("20")
        if duplicate_open:
            row.append("2000")
        lines.append("\t".join(row))
    if late_bad_prices:
        late_server = pd.Timestamp("2026-07-15 21:00", tz="UTC") + pd.Timedelta(hours=3)
        bad = [
            late_server.strftime("%Y.%m.%d"),
            late_server.strftime("%H:%M:%S"),
            "not-a-price",
            "x",
            "y",
            "z",
            "10",
            "0",
        ]
        if spread:
            bad.append("20")
        lines.append("\t".join(bad))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_native_mt5_angle_bracket_headers_load(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_pepperstone_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    path = tmp_path / "native_scoped.csv"
    _mt5_native_csv(path, stamps)
    loaded = load_scoped_m1(
        path,
        bounds_path=bounds,
        spec_path=spec,
        allow_synthetic=True,
        schedule=replace(_continuous_fixture_schedule(), broker="Pepperstone-Demo"),
    )
    assert loaded.first_bar == first
    assert loaded.train_rows > 0 and loaded.validation_rows > 0


def test_native_mt5_missing_spread_rejected(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_pepperstone_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    path = tmp_path / "native_no_spread.csv"
    _mt5_native_csv(path, [first], spread=False)
    with pytest.raises(ScopedInputError, match="spread"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=spec, allow_synthetic=True)


def test_native_mt5_duplicate_canonical_names_rejected(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_pepperstone_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    path = tmp_path / "native_duplicate.csv"
    _mt5_native_csv(path, [first], duplicate_open=True)
    with pytest.raises(ScopedInputError, match="duplicate canonical"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=spec, allow_synthetic=True)


def test_native_mt5_cutoff_fails_before_price_parse(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_pepperstone_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = list(pd.date_range(first, periods=6, freq="min", tz="UTC"))
    path = tmp_path / "native_late.csv"
    _mt5_native_csv(path, stamps, late_bad_prices=True)
    with pytest.raises(ScopedInputError, match="at or after validation_end"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=spec, allow_synthetic=True)


def test_half_open_daily_and_friday_closes_pass_summer_and_winter():
    from xauusd_research.research_v2.session_schedule import default_session_schedule, recurring_closed, reject_internal_gaps

    schedule = default_session_schedule()
    daily = [
        ("2026-01-12 23:58:00", "2026-01-13 01:01:00", 2),
        ("2026-07-06 23:58:00", "2026-07-07 01:01:00", 3),
    ]
    for last_open, next_open, offset in daily:
        start = _utc_from_server(last_open, offset)
        end = _utc_from_server(next_open, offset)
        reject_internal_gaps(_index([start, end]), schedule)
        assert not recurring_closed(start, schedule)
        assert recurring_closed(start + pd.Timedelta(minutes=1), schedule)
        assert not recurring_closed(end, schedule)

    friday = [
        ("2026-01-16 23:54:00", "2026-01-19 01:01:00", 2, 2),
        ("2026-07-10 23:54:00", "2026-07-13 01:01:00", 3, 3),
    ]
    for last_open, next_open, start_offset, end_offset in friday:
        start = _utc_from_server(last_open, start_offset)
        end = _utc_from_server(next_open, end_offset)
        reject_internal_gaps(_index([start, end]), schedule)
        assert not recurring_closed(start, schedule)
        assert recurring_closed(start + pd.Timedelta(minutes=1), schedule)


def test_missing_last_open_minute_fails_summer_and_winter():
    from xauusd_research.research_v2.session_schedule import SessionGapError, default_session_schedule, reject_internal_gaps

    schedule = default_session_schedule()
    cases = [
        ("2026-01-12 23:57:00", "2026-01-13 01:01:00", "2026-01-12 23:58:00", 2),
        ("2026-07-06 23:57:00", "2026-07-07 01:01:00", "2026-07-06 23:58:00", 3),
        ("2026-01-16 23:53:00", "2026-01-19 01:01:00", "2026-01-16 23:54:00", 2),
        ("2026-07-10 23:53:00", "2026-07-13 01:01:00", "2026-07-10 23:54:00", 3),
    ]
    for prev, nxt, missing, offset in cases:
        start = _utc_from_server(prev, offset)
        end = _utc_from_server(nxt, offset)
        uncovered = _utc_from_server(missing, offset)
        with pytest.raises(SessionGapError, match="first uncovered UTC minute") as caught:
            reject_internal_gaps(_index([start, end]), schedule)
        assert str(uncovered) in str(caught.value)
        assert str(start) in str(caught.value)
        assert str(end) in str(caught.value)


def test_missing_next_scheduled_open_fails_summer_and_winter():
    from xauusd_research.research_v2.session_schedule import SessionGapError, default_session_schedule, reject_internal_gaps

    schedule = default_session_schedule()
    cases = [
        ("2026-01-12 23:58:00", "2026-01-13 01:02:00", "2026-01-13 01:01:00", 2),
        ("2026-07-06 23:58:00", "2026-07-07 01:02:00", "2026-07-07 01:01:00", 3),
    ]
    for prev, nxt, missing, offset in cases:
        start = _utc_from_server(prev, offset)
        end = _utc_from_server(nxt, offset)
        uncovered = _utc_from_server(missing, offset)
        with pytest.raises(SessionGapError, match="first uncovered UTC minute") as caught:
            reject_internal_gaps(_index([start, end]), schedule)
        assert str(uncovered) in str(caught.value)


def test_unexplained_intraday_gap_still_fails():
    from xauusd_research.research_v2.session_schedule import SessionGapError, default_session_schedule, reject_internal_gaps

    schedule = default_session_schedule()
    start = _utc_from_server("2026-01-12 12:00:00", 2)
    end = _utc_from_server("2026-01-12 12:05:00", 2)
    with pytest.raises(SessionGapError, match="first uncovered UTC minute") as caught:
        reject_internal_gaps(_index([start, end]), schedule)
    assert str(start + pd.Timedelta(minutes=1)) in str(caught.value)


def test_mismatched_schedule_identity_rejected_including_injected(tmp_path: Path):
    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_pepperstone_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    path = tmp_path / "identity.csv"
    _server_csv(path, stamps)
    mismatched = _continuous_fixture_schedule()
    from dataclasses import replace

    mismatched = replace(mismatched, broker="OtherServer-Demo")
    with pytest.raises(ScopedInputError, match="schedule identity"):
        load_scoped_m1(
            path,
            bounds_path=bounds,
            spec_path=spec,
            allow_synthetic=True,
            schedule=mismatched,
        )

    wrong_server = tmp_path / "wrong_server.json"
    _write_pepperstone_spec(wrong_server, server_name="OtherServer-Demo")
    with pytest.raises(ScopedInputError, match="schedule identity"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=wrong_server, allow_synthetic=True)

    suffixed = tmp_path / "suffixed.json"
    _write_pepperstone_spec(suffixed, symbol_suffix=".a")
    with pytest.raises(ScopedInputError, match="schedule identity"):
        load_scoped_m1(path, bounds_path=bounds, spec_path=suffixed, allow_synthetic=True)


def test_gap_diagnostic_reports_all_gaps_without_writing_state(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    from xauusd_research.research_v2.loader import diagnose_scoped_gaps

    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_pepperstone_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    hole_start = pd.Timestamp("2026-03-03 10:00", tz="UTC")
    hole_end = pd.Timestamp("2026-03-03 10:05", tz="UTC")
    stamps = [ts for ts in stamps if not (hole_start < ts < hole_end)]
    path = tmp_path / "diagnose_gaps.csv"
    _server_csv(path, stamps)
    state = tmp_path / "state_v2"
    reports = tmp_path / "reports_v2"
    rows = diagnose_scoped_gaps(
        path,
        bounds_path=bounds,
        spec_path=spec,
        allow_synthetic=True,
        schedule=replace(_continuous_fixture_schedule(), broker="Pepperstone-Demo"),
    )
    assert rows
    assert any(row["coverage"] == "uncovered" for row in rows)
    assert any(row["coverage"] == "covered" for row in rows)
    uncovered = next(row for row in rows if row["coverage"] == "uncovered")
    assert uncovered["first_uncovered"]
    assert uncovered["missing_minutes"] >= 1
    assert "utc_start" in uncovered and "server_start" in uncovered
    out = capsys.readouterr().out
    assert "missing_minutes=" in out
    assert "coverage=uncovered" in out
    assert "server " in out or "server_start" in out
    assert not state.exists()
    assert not reports.exists()
    assert not (tmp_path / "state").exists()


def test_gap_diagnostic_preflight_before_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    from xauusd_research.research_v2.loader import diagnose_scoped_gaps

    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_pepperstone_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = list(pd.date_range(first, periods=6, freq="min", tz="UTC"))
    path = tmp_path / "diagnose_late.csv"
    _mt5_native_csv(path, stamps, late_bad_prices=True)
    with pytest.raises(ScopedInputError, match="at or after validation_end"):
        diagnose_scoped_gaps(path, bounds_path=bounds, spec_path=spec, allow_synthetic=True)
    out = capsys.readouterr().out
    assert "missing_minutes=" not in out
    assert "coverage=" not in out


def test_gap_diagnostic_cli_does_not_run_evaluator(tmp_path: Path):
    from xauusd_research.research_v2.cli import main

    spec = tmp_path / "spec.json"
    bounds = tmp_path / "bounds.json"
    _write_pepperstone_spec(spec)
    first = pd.Timestamp("2026-01-12 10:17", tz="UTC")
    _bounds(bounds, first, pd.Timestamp("2026-01-12 10:20", tz="UTC"))
    stamps = _continuous_stamps(first, pd.Timestamp("2026-07-15 20:59", tz="UTC"))
    path = tmp_path / "diagnose_cli.csv"
    _server_csv(path, stamps)
    reports = tmp_path / "reports_v2"
    state = tmp_path / "state_v2"
    code = main(
        [
            "--csv",
            str(path),
            "--spec",
            str(spec),
            "--bounds",
            str(bounds),
            "--reports",
            str(reports),
            "--state",
            str(state),
            "--allow-synthetic",
            "--diagnose-gaps",
        ]
    )
    assert code in (0, 2)
    assert not reports.exists()
    assert not state.exists()
    assert not (state / "variants.jsonl").exists()


def test_protocol_documents_half_open_sessions_and_header_rules():
    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "research_v2_protocol.md").read_text(encoding="utf-8")
    assert "half-open" in doc
    assert "MetaQuotes" in doc
    assert "does not establish every historical quote session" in doc
    assert "angle-bracket" in doc or "angle bracket" in doc
    assert "Pepperstone-Demo" in doc
