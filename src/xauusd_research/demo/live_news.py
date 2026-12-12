"""Live USD high-impact calendar for demo entries. Separate from the historical CSV."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from xauusd_research.demo.constants import LIVE_NEWS_MAX_AGE_HOURS
from xauusd_research.news import NewsCalendar, NewsEvent

# Operator-verified USD high-impact releases for the week of 2026-12-14.
# Times are UTC (US Eastern winter = UTC-5).
KNOWN_USD_HIGH_EVENTS: tuple[dict[str, str], ...] = (
    {
        "time_utc": "2026-12-15T13:30:00+00:00",
        "currency": "USD",
        "impact": "high",
        "name": "PPI",
    },
    {
        "time_utc": "2026-12-16T13:30:00+00:00",
        "currency": "USD",
        "impact": "high",
        "name": "Retail Sales",
    },
    {
        "time_utc": "2026-12-16T13:30:00+00:00",
        "currency": "USD",
        "impact": "high",
        "name": "Retail Sales Control Group",
    },
    {
        "time_utc": "2026-12-16T14:45:00+00:00",
        "currency": "USD",
        "impact": "high",
        "name": "S&P Global Manufacturing PMI",
    },
    {
        "time_utc": "2026-12-16T14:45:00+00:00",
        "currency": "USD",
        "impact": "high",
        "name": "S&P Global Services PMI",
    },
)


@dataclass
class LiveNewsSnapshot:
    calendar: NewsCalendar | None
    coverage_start: pd.Timestamp | None = None
    coverage_end: pd.Timestamp | None = None
    verified_at: pd.Timestamp | None = None
    ok: bool = False
    reason: str = "missing"


def _aware_utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("timestamp must include an explicit timezone")
    return stamp.tz_convert("UTC")


def load_live_news(path: Path | None) -> LiveNewsSnapshot:
    if path is None or not Path(path).is_file():
        return LiveNewsSnapshot(calendar=None, ok=False, reason="missing")
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return LiveNewsSnapshot(calendar=None, ok=False, reason="invalid")
    if not isinstance(raw, dict):
        return LiveNewsSnapshot(calendar=None, ok=False, reason="invalid")
    allowed = {"coverage_start_utc", "coverage_end_utc", "verified_at_utc", "events"}
    if set(raw) - allowed:
        return LiveNewsSnapshot(calendar=None, ok=False, reason="invalid")
    try:
        start = _aware_utc(raw["coverage_start_utc"])
        end = _aware_utc(raw["coverage_end_utc"])
        verified = _aware_utc(raw["verified_at_utc"])
    except (KeyError, TypeError, ValueError):
        return LiveNewsSnapshot(calendar=None, ok=False, reason="invalid")
    if end <= start:
        return LiveNewsSnapshot(calendar=None, ok=False, reason="invalid")
    events_raw = raw.get("events")
    if not isinstance(events_raw, list):
        return LiveNewsSnapshot(calendar=None, ok=False, reason="invalid")
    events: list[NewsEvent] = []
    try:
        for item in events_raw:
            if not isinstance(item, dict):
                raise ValueError("event must be an object")
            if set(item) - {"time_utc", "currency", "impact", "name"}:
                raise ValueError("event has unexpected fields")
            currency = str(item["currency"]).strip().upper()
            impact = str(item["impact"]).strip().lower()
            if currency != "USD" or impact != "high":
                raise ValueError("event must be USD high impact")
            when = _aware_utc(item["time_utc"])
            if when < start or when > end:
                raise ValueError("event is outside verified coverage")
            name = str(item["name"]).strip()
            if not name:
                raise ValueError("event name is missing")
            events.append(NewsEvent(time_utc=when, currency="USD", impact="high", name=name))
    except (KeyError, TypeError, ValueError):
        return LiveNewsSnapshot(calendar=None, ok=False, reason="invalid")
    events.sort(key=lambda event: event.time_utc)
    return LiveNewsSnapshot(
        calendar=NewsCalendar(events=events),
        coverage_start=start,
        coverage_end=end,
        verified_at=verified,
        ok=True,
        reason="",
    )


def _coverage_points(now: pd.Timestamp, confirm: pd.Timestamp | None) -> list[pd.Timestamp]:
    points = [pd.Timestamp(now).tz_convert("UTC")]
    if confirm is not None:
        points.append(pd.Timestamp(confirm).tz_convert("UTC"))
    return points


def live_news_covers_entry(
    snapshot: LiveNewsSnapshot,
    now: pd.Timestamp,
    confirm: pd.Timestamp | None = None,
) -> bool:
    if not snapshot.ok or snapshot.calendar is None:
        return False
    if snapshot.coverage_start is None or snapshot.coverage_end is None or snapshot.verified_at is None:
        return False
    stamp = pd.Timestamp(now).tz_convert("UTC")
    if snapshot.verified_at > stamp:
        return False
    if stamp - snapshot.verified_at > pd.Timedelta(hours=LIVE_NEWS_MAX_AGE_HOURS):
        return False
    for point in _coverage_points(now, confirm):
        start = point - pd.Timedelta(minutes=15)
        end = point + pd.Timedelta(minutes=30)
        if not (snapshot.coverage_start <= start and snapshot.coverage_end >= end):
            return False
    return True


def live_news_blocks_entry(
    snapshot: LiveNewsSnapshot,
    now: pd.Timestamp,
    confirm: pd.Timestamp | None = None,
) -> bool:
    if snapshot.calendar is None:
        return False
    for point in _coverage_points(now, confirm):
        start = point - pd.Timedelta(minutes=15)
        end = point + pd.Timedelta(minutes=30)
        for event in snapshot.calendar.events:
            if event.currency.upper() != "USD" or event.impact.lower() != "high":
                continue
            if start <= event.time_utc <= end:
                return True
    return False


def _events_in_window(
    events: Sequence[dict[str, str]],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in events:
        when = _aware_utc(item["time_utc"])
        if start <= when <= end:
            out.append(
                {
                    "time_utc": when.isoformat(),
                    "currency": "USD",
                    "impact": "high",
                    "name": str(item["name"]).strip(),
                }
            )
    return out


def prepare_live_news(
    path: Path,
    *,
    now: pd.Timestamp | None = None,
    coverage_days: int = 7,
    known_events: Sequence[dict[str, str]] = KNOWN_USD_HIGH_EVENTS,
    allow_empty: bool = False,
) -> dict[str, Any]:
    """Write verified live coverage for the next ``coverage_days`` and stamp verified_at.

    Refuses an empty event list by default so a stale hardcoded schedule cannot
    silently open a blackout-free trading week. Pass ``allow_empty=True`` only
    after the operator has verified there are no USD high-impact releases.
    """
    stamp = pd.Timestamp.now(tz="UTC") if now is None else _aware_utc(now)
    start = stamp.floor("D") - pd.Timedelta(hours=1)
    end = start + pd.Timedelta(days=int(coverage_days))
    events = _events_in_window(known_events, start, end)
    if not events and not allow_empty:
        raise ValueError(
            "no known USD high-impact events fall inside the coverage window; "
            "extend KNOWN_USD_HIGH_EVENTS or pass --allow-empty after manual verification"
        )
    payload = {
        "coverage_start_utc": start.isoformat(),
        "coverage_end_utc": end.isoformat(),
        "verified_at_utc": stamp.isoformat(),
        "events": events,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    snapshot = load_live_news(target)
    if not snapshot.ok:
        raise ValueError(f"prepared live news failed validation: {snapshot.reason}")
    return payload
