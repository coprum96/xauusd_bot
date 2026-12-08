from __future__ import annotations

import pandas as pd

from xauusd_research.news import NewsCalendar, NewsEvent


def test_news_blackout_window():
    ev = NewsEvent(
        time_utc=pd.Timestamp("2024-01-05 13:30:00", tz="UTC"),
        currency="USD",
        impact="high",
        name="NFP",
    )
    cal = NewsCalendar([ev])
    assert cal.blackout(pd.Timestamp("2024-01-05 13:10:00", tz="UTC"))  # 20 min before
    assert cal.blackout(pd.Timestamp("2024-01-05 13:40:00", tz="UTC"))  # 10 min after
    assert not cal.blackout(pd.Timestamp("2024-01-05 12:50:00", tz="UTC"))  # 40 min before
    assert not cal.blackout(pd.Timestamp("2024-01-05 14:00:00", tz="UTC"))  # 30 min after
