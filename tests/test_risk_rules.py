from __future__ import annotations

from collections import Counter
from unittest.mock import patch

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, load_instrument_spec
from xauusd_research.data.loader import load_m1
from xauusd_research.engine.backtest import run_backtest
from xauusd_research.news import load_news_calendar
from xauusd_research.strategies.base import Signal, load_presets


def test_hard_rules_enforced(repo_paths):
    m1, bounds = load_m1(mode="research", allow_synthetic=True)
    m1 = m1.iloc[: 20 * 24 * 60]
    spec = load_instrument_spec()
    news = load_news_calendar(data_start=bounds.first, data_end=bounds.last)
    preset = load_presets()[0]
    result = run_backtest(m1, preset, scenario=COST_SCENARIOS[0], spec=spec, news=news)

    for i, a in enumerate(result.trades):
        for b in result.trades[i + 1 :]:
            assert a.exit_time <= b.entry_time or b.exit_time <= a.entry_time

    counts: Counter[str] = Counter()
    for t in result.trades:
        day = str(t.entry_time.tz_convert("Asia/Jerusalem").date())
        counts[f"{day}:{t.session}"] += 1
    assert all(v <= 2 for v in counts.values())


def test_one_position_blocks_overlapping_entries(repo_paths):
    m1, _bounds = load_m1(mode="research", allow_synthetic=True)
    m1 = m1.iloc[: 5 * 24 * 60]
    spec = load_instrument_spec()
    preset = load_presets()[0]

    t0 = m1.index[500].floor("5min")
    t1 = t0 + pd.Timedelta(minutes=5)
    sigs = [
        Signal("london", "long", t0, 2000.0, 1990.0, 2015.0, 10.0),
        Signal("london", "long", t1, 2000.0, 1990.0, 2015.0, 10.0),
    ]

    def _fake_exit(m1_df, pos, **kwargs):
        from xauusd_research.models import Trade

        return Trade(
            preset="",
            session=pos.signal.session,
            direction=pos.signal.direction,
            signal_time=pos.signal.signal_time,
            entry_time=pos.entry_time,
            entry=pos.entry,
            sl=pos.sl,
            tp=pos.tp,
            lots=pos.lots,
            risk_usd=pos.risk_usd,
            risk_usd_nominal=pos.risk_usd_nominal,
            spread_at_entry=pos.spread_at_entry,
            slippage=pos.slippage,
            exit_time=pos.entry_time + pd.Timedelta(hours=2),
            exit_price=pos.entry,
            exit_reason="session_end",
            r_net=0.0,
            stop_distance=pos.stop_distance,
        )

    def _wide_session(day, session, use_alt=False):
        start = pd.Timestamp(day).tz_localize("UTC") if pd.Timestamp(day).tzinfo is None else pd.Timestamp(day)
        # Wide window covering any signal time that day
        rs = start
        re = start + pd.Timedelta(hours=2)
        es = start
        ee = start + pd.Timedelta(hours=20)
        return rs, re, es, ee

    from xauusd_research.news import NewsCalendar

    with (
        patch("xauusd_research.engine.backtest.generate_signals", return_value=sigs),
        patch("xauusd_research.engine.backtest._simulate_exit", side_effect=_fake_exit),
        patch("xauusd_research.engine.backtest.session_windows_utc", side_effect=_wide_session),
        patch("xauusd_research.engine.backtest.is_friday_late_israel", return_value=False),
        patch("xauusd_research.engine.backtest.minutes_after_entry_open", return_value=30),
    ):
        result = run_backtest(
            m1, preset, scenario=COST_SCENARIOS[0], spec=spec, news=NewsCalendar([])
        )

    assert len(result.trades) == 1
    assert any(s.reason == "one_position_at_a_time" for s in result.skips)
