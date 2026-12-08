"""Gold session windows defined in Asia/Jerusalem, converted to UTC per date."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time

import pandas as pd

from xauusd_research.timeutils import israel_wall_to_utc, utc_to_israel


@dataclass(frozen=True)
class SessionDef:
    name: str
    range_start: time
    range_end: time
    entry_start: time
    entry_end: time
    # Optional pre-declared alternative windows (at most one per session)
    alt_name: str | None = None
    alt_range_start: time | None = None
    alt_range_end: time | None = None
    alt_entry_start: time | None = None
    alt_entry_end: time | None = None


# Gold-specific — NOT copied from GBPJPY.
SESSIONS: dict[str, SessionDef] = {
    "london": SessionDef(
        name="london",
        range_start=time(8, 0),
        range_end=time(10, 0),
        entry_start=time(10, 0),
        entry_end=time(14, 0),
        alt_name="london_alt",
        alt_range_start=time(7, 30),
        alt_range_end=time(9, 30),
        alt_entry_start=time(9, 30),
        alt_entry_end=time(13, 30),
    ),
    "newyork": SessionDef(
        name="newyork",
        range_start=time(14, 0),
        range_end=time(15, 30),
        entry_start=time(15, 30),
        entry_end=time(19, 0),
        alt_name="newyork_alt",
        alt_range_start=time(14, 30),
        alt_range_end=time(16, 0),
        alt_entry_start=time(16, 0),
        alt_entry_end=time(19, 30),
    ),
}


def session_windows_utc(day: pd.Timestamp, session: SessionDef, *, use_alt: bool = False) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    if use_alt:
        if session.alt_range_start is None:
            raise ValueError(f"session {session.name} has no alternative window")
        rs, re_ = session.alt_range_start, session.alt_range_end
        es, ee = session.alt_entry_start, session.alt_entry_end
    else:
        rs, re_ = session.range_start, session.range_end
        es, ee = session.entry_start, session.entry_end
    assert re_ is not None and es is not None and ee is not None
    return (
        israel_wall_to_utc(day, rs),
        israel_wall_to_utc(day, re_),
        israel_wall_to_utc(day, es),
        israel_wall_to_utc(day, ee),
    )


def trading_days(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Unique Israel calendar days present in the index (normalized)."""
    israel = index.tz_convert("Asia/Jerusalem")
    days = pd.DatetimeIndex(israel.normalize().unique())
    return [pd.Timestamp(d) for d in days]


def is_friday_late_israel(ts: pd.Timestamp, *, late_hour: int = 16) -> bool:
    local = utc_to_israel(ts)
    return local.weekday() == 4 and local.hour >= late_hour


def minutes_after_entry_open(ts: pd.Timestamp, entry_start_utc: pd.Timestamp) -> float:
    return (pd.Timestamp(ts) - entry_start_utc).total_seconds() / 60.0
