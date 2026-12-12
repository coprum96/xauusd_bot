"""UTC-first time helpers. Internally every timestamp is tz-aware UTC."""

from __future__ import annotations

from datetime import time, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

UTC = timezone.utc

TIMEFRAME_MINUTES: dict[str, int] = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
}

ISRAEL_TZ = "Asia/Jerusalem"


def timeframe_minutes(timeframe: str) -> int:
    try:
        return TIMEFRAME_MINUTES[timeframe.upper()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown timeframe {timeframe!r}; supported: {sorted(TIMEFRAME_MINUTES)}"
        ) from exc


def timeframe_delta(timeframe: str) -> pd.Timedelta:
    return pd.Timedelta(minutes=timeframe_minutes(timeframe))


def get_zoneinfo(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Unknown time zone {name!r}") from exc


def localize_naive_to_utc(index: pd.DatetimeIndex, tz: ZoneInfo) -> pd.DatetimeIndex:
    """Interpret naive wall-clock times in ``tz`` and convert to UTC.

    DST gaps shift forward; the repeated hour at DST end uses pandas ``infer``.
    """
    if index.tz is not None:
        return index.tz_convert("UTC")
    try:
        localized = index.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
    except Exception as exc:
        raise ValueError(
            f"Cannot localize timestamps to {tz.key!r}: {exc}. "
            "Export in UTC or fix duplicated wall-clock times."
        ) from exc
    return localized.tz_convert("UTC")


def to_utc_timestamp(value: pd.Timestamp | str, assume_tz: ZoneInfo) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize(assume_tz)
    return ts.tz_convert("UTC")


def israel_wall_to_utc(day: pd.Timestamp | str, wall: time) -> pd.Timestamp:
    """Combine a calendar date with an Israel wall-clock time and return UTC.

    Handles Israel DST per date. Callers must not assume a fixed UTC offset —
    Israel, UK and US change DST on different dates.
    """
    israel = get_zoneinfo(ISRAEL_TZ)
    d = pd.Timestamp(day)
    if d.tzinfo is not None:
        d = d.tz_convert(israel)
    else:
        d = d.tz_localize(israel)
    local = pd.Timestamp(
        year=d.year,
        month=d.month,
        day=d.day,
        hour=wall.hour,
        minute=wall.minute,
        second=wall.second,
        tz=israel,
    )
    return local.tz_convert("UTC")


def utc_to_israel(ts: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_convert(ISRAEL_TZ)


def mt5_server_offset_hours(ts_naive: pd.Timestamp, dst_rule: str) -> int:
    """Return GMT+N hours for an MT5 server clock at a naive server wall timestamp.

    ``dst_rule``:
    - ``none`` / ``fixed``: always +2 (caller should set server_timezone explicitly)
    - ``US``: GMT+2 in US standard time, GMT+3 in US daylight (common MT5 pattern)
    """
    rule = (dst_rule or "none").strip().upper()
    if rule in {"", "NONE", "FIXED", "N/A"}:
        return 2
    if rule == "US":
        # Decide DST using America/New_York on the same calendar date at noon
        ny = get_zoneinfo("America/New_York")
        probe = pd.Timestamp(
            year=ts_naive.year, month=ts_naive.month, day=ts_naive.day, hour=12, tz=ny
        )
        # dst() is non-zero under daylight time
        return 3 if bool(probe.dst()) else 2
    raise ValueError(f"Unknown server_dst_rule {dst_rule!r}; use 'US' or 'none'")


def _us_server_offset_from_utc(ts_utc: pd.Timestamp) -> int:
    """Server offset for a UTC instant under the US GMT+2/+3 rule.

    The offset is defined by the server calendar date. Checking +2 and +3
    keeps a summer wall time on the same clock the inbound conversion used.
    """
    utc = pd.Timestamp(ts_utc).tz_convert("UTC")
    matches: list[int] = []
    for off in (2, 3):
        local_naive = (utc + pd.Timedelta(hours=off)).tz_localize(None)
        if mt5_server_offset_hours(pd.Timestamp(local_naive), "US") == off:
            matches.append(off)
    if len(matches) == 1:
        return matches[0]
    probe = (utc + pd.Timedelta(hours=2)).tz_localize(None)
    return mt5_server_offset_hours(pd.Timestamp(probe), "US")


def utc_to_mt5_server_wall(
    ts: pd.Timestamp,
    *,
    server_timezone: str,
    server_dst_rule: str,
) -> pd.Timestamp:
    """Convert a UTC timestamp to naive broker/server wall time."""
    utc = pd.Timestamp(ts)
    if utc.tzinfo is None:
        utc = utc.tz_localize("UTC")
    else:
        utc = utc.tz_convert("UTC")
    rule = (server_dst_rule or "none").strip().upper()
    if rule == "US":
        off = _us_server_offset_from_utc(utc)
        return (utc + pd.Timedelta(hours=off)).tz_localize(None)
    local = utc.tz_convert(get_zoneinfo(server_timezone))
    return local.tz_localize(None)


def utc_index_to_mt5_server_naive(
    index: pd.DatetimeIndex,
    *,
    server_timezone: str,
    server_dst_rule: str,
) -> pd.DatetimeIndex:
    """Convert a UTC index to naive broker/server wall times."""
    values = [
        utc_to_mt5_server_wall(
            pd.Timestamp(ts),
            server_timezone=server_timezone,
            server_dst_rule=server_dst_rule,
        )
        for ts in index
    ]
    return pd.DatetimeIndex(values)


def round_trip_mt5_server_index(
    index: pd.DatetimeIndex,
    *,
    server_timezone: str,
    server_dst_rule: str,
) -> pd.DatetimeIndex:
    """Server wall time to UTC and back. Internal timestamps stay UTC."""
    utc = localize_mt5_server_index(
        index,
        server_timezone=server_timezone,
        server_dst_rule=server_dst_rule,
    )
    return utc_index_to_mt5_server_naive(
        utc,
        server_timezone=server_timezone,
        server_dst_rule=server_dst_rule,
    )


def localize_mt5_server_index(
    index: pd.DatetimeIndex,
    *,
    server_timezone: str,
    server_dst_rule: str = "none",
) -> pd.DatetimeIndex:
    """Convert naive MT5 server wall times to UTC, honouring US-style GMT+2/+3 if configured."""
    if index.tz is not None:
        return index.tz_convert("UTC")
    rule = (server_dst_rule or "none").strip().upper()
    if rule == "US":
        # Offset by calendar day only (cache unique dates — not per bar)
        days = pd.DatetimeIndex(index.normalize().unique())
        day_to_off = {d: mt5_server_offset_hours(pd.Timestamp(d), "US") for d in days}
        offs = index.normalize().map(lambda d: day_to_off[pd.Timestamp(d)])
        # wall clock interpreted as GMT+off → UTC = wall - off hours
        utc = pd.DatetimeIndex(index) - pd.to_timedelta(offs.astype(int), unit="h")
        return pd.DatetimeIndex(utc, tz="UTC")
    return localize_naive_to_utc(index, get_zoneinfo(server_timezone))
