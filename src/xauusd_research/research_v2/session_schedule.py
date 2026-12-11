"""V2-only session schedule for scoped M1 internal-gap coverage."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from xauusd_research.timeutils import utc_to_mt5_server_wall

MAX_HOLIDAY_GAP = pd.Timedelta(days=4)

PEPPERSTONE_HOURS_SOURCE = "https://pepperstone.com/en/about-us/trading-hours"


class SessionGapError(ValueError):
    """Raised when a scoped M1 gap is not covered by documented closures."""


@dataclass(frozen=True)
class DatedException:
    """UTC closed interval. ``start_utc`` is inclusive and ``end_utc`` is exclusive."""

    start_utc: pd.Timestamp
    end_utc: pd.Timestamp
    reason: str
    source: str

    def __post_init__(self) -> None:
        start = pd.Timestamp(self.start_utc)
        end = pd.Timestamp(self.end_utc)
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        else:
            start = start.tz_convert("UTC")
        if end.tzinfo is None:
            end = end.tz_localize("UTC")
        else:
            end = end.tz_convert("UTC")
        object.__setattr__(self, "start_utc", start)
        object.__setattr__(self, "end_utc", end)


@dataclass(frozen=True)
class SessionSchedule:
    broker: str
    platform: str
    symbol: str
    timezone_name: str
    dst_rule: str
    session_open: str
    weekday_session_end: str
    friday_session_end: str
    exceptions: tuple[DatedException, ...]
    hours_source: str


def default_session_schedule() -> SessionSchedule:
    """Pepperstone MT5 XAUUSD recurring hours. Dated historical exceptions stay unset."""
    return SessionSchedule(
        broker="Pepperstone",
        platform="MT5",
        symbol="XAUUSD",
        timezone_name="Etc/GMT-2",
        dst_rule="US",
        session_open="01:01",
        weekday_session_end="23:59",
        friday_session_end="23:55",
        exceptions=(),
        hours_source=PEPPERSTONE_HOURS_SOURCE,
    )


def _minutes(value: str) -> int:
    hour, minute = value.split(":")
    return int(hour) * 60 + int(minute)


def _wall_time(utc_minute: pd.Timestamp, schedule: SessionSchedule) -> pd.Timestamp:
    utc = pd.Timestamp(utc_minute).tz_convert("UTC")
    rule = (schedule.dst_rule or "none").strip().upper()
    if rule == "US":
        return utc_to_mt5_server_wall(
            utc,
            server_timezone=schedule.timezone_name,
            server_dst_rule="US",
        )
    if schedule.timezone_name.upper() == "UTC":
        return utc.tz_localize(None)
    local = utc.tz_convert(schedule.timezone_name)
    return local.tz_localize(None)


def recurring_closed(utc_minute: pd.Timestamp, schedule: SessionSchedule) -> bool:
    """True when the UTC minute is outside the recurring open session."""
    wall = _wall_time(utc_minute, schedule)
    weekday = int(wall.weekday())
    minutes = int(wall.hour) * 60 + int(wall.minute)
    if weekday >= 5:
        return True
    open_m = _minutes(schedule.session_open)
    end_m = _minutes(schedule.friday_session_end if weekday == 4 else schedule.weekday_session_end)
    return not (open_m <= minutes <= end_m)


def _covering_exceptions(minute: pd.Timestamp, schedule: SessionSchedule) -> list[DatedException]:
    return [exc for exc in schedule.exceptions if exc.start_utc <= minute < exc.end_utc]


def reject_internal_gaps(index: pd.DatetimeIndex, schedule: SessionSchedule) -> list[dict[str, str]]:
    """Accept a gap only when every missing minute is covered by documented closures."""
    accepted: list[dict[str, str]] = []
    if len(index) < 2:
        return accepted
    previous = pd.Timestamp(index[0]).tz_convert("UTC")
    for stamp in index[1:]:
        current = pd.Timestamp(stamp).tz_convert("UTC")
        delta = current - previous
        if delta <= pd.Timedelta(minutes=1):
            previous = current
            continue
        first_uncovered: pd.Timestamp | None = None
        sources: list[str] = []
        used_exception = False
        minute = previous + pd.Timedelta(minutes=1)
        while minute < current:
            hits = _covering_exceptions(minute, schedule)
            if hits:
                used_exception = True
                for exc in hits:
                    if exc.source not in sources:
                        sources.append(exc.source)
            elif not recurring_closed(minute, schedule):
                first_uncovered = minute
                break
            minute = minute + pd.Timedelta(minutes=1)
        if delta > MAX_HOLIDAY_GAP:
            extra = (
                f"; first uncovered UTC minute {first_uncovered}" if first_uncovered is not None else ""
            )
            raise SessionGapError(
                f"internal gap {previous} → {current}: longer than 4 days{extra}"
            )
        if first_uncovered is not None:
            raise SessionGapError(
                f"internal gap {previous} → {current}: first uncovered UTC minute {first_uncovered}"
            )
        if used_exception:
            accepted.append(
                {
                    "start": str(previous),
                    "end": str(current),
                    "duration": str(delta),
                    "source": ",".join(sources),
                }
            )
        previous = current
    return accepted
