"""Broker clock conversion. Ambiguous offsets fail closed."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from xauusd_research.demo.errors import ClockError
from xauusd_research.timeutils import mt5_server_offset_hours


def server_epoch_to_utc(epoch: object, *, dst_rule: str = "US") -> pd.Timestamp:
    """Convert an MT5 server timestamp stored as epoch seconds to UTC."""
    if epoch is None:
        raise ClockError("missing broker timestamp")
    try:
        value = float(epoch)
    except (TypeError, ValueError) as exc:
        raise ClockError("broker timestamp is not numeric") from exc
    if value <= 0 or value != value:
        raise ClockError("broker timestamp is missing or invalid")
    wall = pd.Timestamp(datetime.fromtimestamp(value, tz=timezone.utc)).tz_localize(None)
    return server_wall_to_utc(wall, dst_rule=dst_rule)


def server_wall_to_utc(wall: pd.Timestamp, *, dst_rule: str = "US") -> pd.Timestamp:
    """Map a naive server wall time to exactly one UTC instant."""
    stamp = pd.Timestamp(wall)
    if stamp.tzinfo is not None:
        raise ClockError("broker wall time must be naive server time")
    rule = (dst_rule or "").strip().upper()
    if rule != "US":
        raise ClockError(f"unsupported or missing server DST rule {dst_rule!r}")
    matches: list[pd.Timestamp] = []
    for offset in (2, 3):
        utc = (stamp - pd.Timedelta(hours=offset)).tz_localize("UTC")
        if _offset_at_utc(utc) == offset:
            matches.append(utc)
    if len(matches) != 1:
        raise ClockError("ambiguous broker clock offset")
    return matches[0]


def _offset_at_utc(ts_utc: pd.Timestamp) -> int:
    utc = pd.Timestamp(ts_utc).tz_convert("UTC")
    matched: list[int] = []
    for offset in (2, 3):
        local_naive = (utc + pd.Timedelta(hours=offset)).tz_localize(None)
        if mt5_server_offset_hours(pd.Timestamp(local_naive), "US") == offset:
            matched.append(offset)
    if len(matched) != 1:
        raise ClockError("ambiguous broker clock offset")
    return matched[0]


def require_aware_utc(now: pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(now)
    if stamp.tzinfo is None:
        raise ClockError("current time is timezone-naive")
    return stamp.tz_convert("UTC")
