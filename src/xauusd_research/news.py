"""High-impact USD news blackout. Calendar is editable CSV with UTC timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from xauusd_research.config import Paths, ResearchDefaults


HIGH_IMPACT_NAMES = {
    "NFP",
    "CPI",
    "FOMC",
    "FED CHAIR",
    "FED CHAIR SPEECH",
    "NONFARM",
    "NON-FARM",
    "INTEREST RATE",
    "FOMC MINUTES",
}

NEWS_COLUMNS = ("event_time_utc", "currency", "impact", "event_name")


@dataclass(frozen=True)
class NewsEvent:
    time_utc: pd.Timestamp
    currency: str
    impact: str
    name: str


@dataclass
class NewsCalendar:
    events: list[NewsEvent]
    coverage_warning: str | None = None

    @property
    def covers_data(self) -> bool:
        return self.coverage_warning is None

    def blackout(self, ts: pd.Timestamp, *, before_min: int | None = None, after_min: int | None = None) -> bool:
        defaults = ResearchDefaults()
        before = defaults.news_blackout_before_min if before_min is None else before_min
        after = defaults.news_blackout_after_min if after_min is None else after_min
        t = pd.Timestamp(ts).tz_convert("UTC")
        for ev in self.events:
            if ev.currency.upper() != "USD":
                continue
            if ev.impact.lower() != "high":
                continue
            start = ev.time_utc - pd.Timedelta(minutes=before)
            end = ev.time_utc + pd.Timedelta(minutes=after)
            if start <= t <= end:
                return True
        return False


def load_news_calendar(
    path: Path | None = None,
    *,
    data_start: pd.Timestamp | None = None,
    data_end: pd.Timestamp | None = None,
) -> NewsCalendar:
    """Load a full UTC news CSV. See ``config/news_calendar.md`` for the format."""
    paths = Paths()
    path = path or paths.news_csv
    if not path.is_file():
        return NewsCalendar(events=[], coverage_warning=f"news calendar missing: {path}")

    frame = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in frame.columns}
    for r in NEWS_COLUMNS:
        if r not in cols:
            raise ValueError(
                f"news calendar missing column {r}. Required: {list(NEWS_COLUMNS)}. "
                "See config/news_calendar.md."
            )

    events: list[NewsEvent] = []
    for _, row in frame.iterrows():
        ts = pd.Timestamp(row[cols["event_time_utc"]])
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        events.append(
            NewsEvent(
                time_utc=ts,
                currency=str(row[cols["currency"]]),
                impact=str(row[cols["impact"]]),
                name=str(row[cols["event_name"]]),
            )
        )
    events.sort(key=lambda e: e.time_utc)

    warning = None
    if data_start is not None and data_end is not None and events:
        first, last = events[0].time_utc, events[-1].time_utc
        if first > data_start + pd.Timedelta(days=7) or last < data_end - pd.Timedelta(days=7):
            warning = (
                f"news calendar ({first.date()} → {last.date()}) does not cover "
                f"full data period ({data_start.date()} → {data_end.date()})"
            )
    elif not events:
        warning = "news calendar is empty — news blackout is NOT applied"

    return NewsCalendar(events=events, coverage_warning=warning)


def assert_calendar_covers(calendar: NewsCalendar) -> None:
    if calendar.coverage_warning:
        raise ValueError(calendar.coverage_warning)
