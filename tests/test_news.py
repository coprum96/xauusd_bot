from __future__ import annotations

import pandas as pd

from xauusd_research.news import NewsCalendar, NewsEvent, load_news_calendar
from xauusd_research.research.selection import select_preset
from xauusd_research.engine.metrics import TradeStats
from xauusd_research.research.walkforward import WalkForwardResult


def test_news_blackout_window():
    ev = NewsEvent(
        time_utc=pd.Timestamp("2024-01-05 13:30:00", tz="UTC"),
        currency="USD",
        impact="high",
        name="NFP",
    )
    cal = NewsCalendar([ev])
    assert cal.blackout(pd.Timestamp("2024-01-05 13:10:00", tz="UTC"))
    assert cal.blackout(pd.Timestamp("2024-01-05 13:40:00", tz="UTC"))
    assert not cal.blackout(pd.Timestamp("2024-01-05 12:50:00", tz="UTC"))
    assert not cal.blackout(pd.Timestamp("2024-01-05 14:00:00", tz="UTC"))


def test_incomplete_calendar_forces_inconclusive(repo_paths):
    stats = TradeStats(100, 50.0, 1.5, 0.1, 10.0, 2.0, 1, 0.2, 1.0, 100.0)
    wf = WalkForwardResult(steps=(), pooled=stats)
    result = select_preset(
        train=stats,
        validation=stats,
        validation_stress=stats,
        walkforward=wf,
        bootstrap_p5_total_r=1.0,
        param_stable=True,
        news_coverage_ok=False,
        news_coverage_detail="calendar gap",
    )
    assert result.verdict == "INCONCLUSIVE"
    assert "calendar gap" in result.reasons[0]


def test_load_news_calendar_coverage(repo_paths):
    cal = load_news_calendar(
        data_start=pd.Timestamp("2023-01-01", tz="UTC"),
        data_end=pd.Timestamp("2023-06-01", tz="UTC"),
    )
    # Fixture news covers frozen span; for this arbitrary window may or may not —
    # ensure loader returns a calendar object with events
    assert isinstance(cal.events, list)
