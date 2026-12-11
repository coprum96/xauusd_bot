"""Scoped M1 loader for research v2. Never reads the full export or hold-out."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from xauusd_research.config import load_instrument_spec
from xauusd_research.data.loader import SyntheticDataError, _normalize_columns, synthetic_marker_path
from xauusd_research.models import validate_candles
from xauusd_research.research.splits import SplitBounds, SplitBoundsError, load_frozen_split_bounds
from xauusd_research.timeutils import localize_mt5_server_index

REQUIRED_VALIDATION_END = pd.Timestamp("2026-07-15T21:00:00Z")
FULL_EXPORT_NAME = "XAUUSD_M1.csv"


class ScopedInputError(ValueError):
    """Raised when a v2 input is outside the frozen research scope."""


@dataclass(frozen=True)
class ScopedLoad:
    frame: pd.DataFrame
    bounds: SplitBounds
    checksum: str
    first_bar: pd.Timestamp
    train_rows: int
    validation_rows: int


def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


WINTER_KNOWN_SERVER = pd.Timestamp("2026-01-15 12:00:00")
WINTER_KNOWN_UTC = pd.Timestamp("2026-01-15 10:00:00", tz="UTC")
SUMMER_KNOWN_SERVER = pd.Timestamp("2026-07-06 13:00:00")
SUMMER_KNOWN_UTC = pd.Timestamp("2026-07-06 10:00:00", tz="UTC")


def independent_server_to_utc(ts: pd.Timestamp, *, dst_rule: str, server_timezone: str = "Etc/GMT-2") -> pd.Timestamp:
    """Convert a naive broker wall time with an independent offset rule."""
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is not None:
        return stamp.tz_convert("UTC")
    rule = (dst_rule or "none").strip().upper()
    if rule == "US":
        noon = pd.Timestamp(year=stamp.year, month=stamp.month, day=stamp.day, hour=12, tz="America/New_York")
        offset = 3 if bool(noon.dst()) else 2
        return (stamp - pd.Timedelta(hours=offset)).tz_localize("UTC")
    if rule in {"", "NONE", "FIXED", "N/A"}:
        return (stamp - pd.Timedelta(hours=2)).tz_localize("UTC")
    from xauusd_research.timeutils import get_zoneinfo

    localized = stamp.tz_localize(get_zoneinfo(server_timezone))
    return localized.tz_convert("UTC")


def _timestamp_series(path: Path, sep: str) -> pd.Series:
    header = pd.read_csv(path, sep=sep, nrows=0)
    columns = [str(c) for c in header.columns]
    lowered = {c.strip().lower(): c for c in columns}
    if "datetime" in lowered:
        frame = pd.read_csv(path, sep=sep, usecols=[lowered["datetime"]])
        return frame[lowered["datetime"]]
    if "time" in lowered and "date" not in lowered:
        frame = pd.read_csv(path, sep=sep, usecols=[lowered["time"]])
        return frame[lowered["time"]]
    if "date" in lowered and "time" in lowered:
        frame = pd.read_csv(path, sep=sep, usecols=[lowered["date"], lowered["time"]])
        return frame[lowered["date"]].astype(str) + " " + frame[lowered["time"]].astype(str)
    raise ValueError("CSV must have DATE+TIME or datetime column")


def _convert_timestamps(values: pd.Series, spec) -> pd.DatetimeIndex:
    dt = pd.to_datetime(values, errors="raise")
    if getattr(dt.dt, "tz", None) is not None:
        return pd.DatetimeIndex(dt).tz_convert("UTC")
    converted = [
        independent_server_to_utc(
            pd.Timestamp(value),
            dst_rule=spec.server_dst_rule,
            server_timezone=spec.server_timezone,
        )
        for value in dt
    ]
    return pd.DatetimeIndex(converted)


def _reject_post_cutoff(index: pd.DatetimeIndex, cutoff: pd.Timestamp) -> None:
    late = index[index >= cutoff]
    if len(late):
        raise ScopedInputError(
            f"scoped input contains {len(late)} row(s) at or after validation_end {cutoff}; "
            f"first offending timestamp {late[0]}"
        )


ONE_TRADING_DAY = pd.Timedelta(hours=24)
NORMAL_WEEKEND_GAP = pd.Timedelta(hours=60)
NORMAL_DAILY_CLOSURE = pd.Timedelta(hours=2)


def _spans_weekend(prev: pd.Timestamp, current: pd.Timestamp) -> bool:
    cursor = prev.normalize()
    end = current.normalize()
    while cursor <= end:
        if cursor.weekday() >= 5:
            return True
        cursor = cursor + pd.Timedelta(days=1)
    return False


MAX_HOLIDAY_GAP = pd.Timedelta(days=4)


def _fully_contained_days(prev: pd.Timestamp, current: pd.Timestamp) -> list[pd.Timestamp]:
    days: list[pd.Timestamp] = []
    cursor = prev.normalize() + pd.Timedelta(days=1)
    end = current.normalize()
    while cursor < end:
        days.append(cursor)
        cursor = cursor + pd.Timedelta(days=1)
    return days


def _day_has_bars(index: pd.DatetimeIndex, day: pd.Timestamp) -> bool:
    start = day.normalize()
    stop = start + pd.Timedelta(days=1)
    left = int(index.searchsorted(start, side="left"))
    right = int(index.searchsorted(stop, side="left"))
    return right > left


def _reject_internal_gaps(index: pd.DatetimeIndex) -> list[dict[str, str]]:
    allowed: list[dict[str, str]] = []
    if len(index) < 2:
        return allowed
    previous = pd.Timestamp(index[0]).tz_convert("UTC")
    for stamp in index[1:]:
        current = pd.Timestamp(stamp).tz_convert("UTC")
        delta = current - previous
        if delta <= pd.Timedelta(minutes=1):
            previous = current
            continue
        if delta <= NORMAL_DAILY_CLOSURE and previous.normalize() == current.normalize():
            previous = current
            continue
        if delta <= NORMAL_DAILY_CLOSURE and delta <= pd.Timedelta(hours=2):
            # Short overnight daily break that crosses midnight.
            previous = current
            continue
        contained = _fully_contained_days(previous, current)
        empty_contained = bool(contained) and all(not _day_has_bars(index, day) for day in contained)
        if empty_contained and delta <= MAX_HOLIDAY_GAP and previous.normalize() != current.normalize():
            allowed.append(
                {
                    "start": previous.isoformat(),
                    "end": current.isoformat(),
                    "duration": str(delta),
                }
            )
            previous = current
            continue
        if delta > MAX_HOLIDAY_GAP:
            raise ScopedInputError(
                f"internal gap longer than 4 days: {previous} → {current} ({delta})"
            )
        raise ScopedInputError(
            f"internal gap inside a trading day: {previous} → {current} ({delta})"
        )
    return allowed


def _segment_clean(frame: pd.DataFrame, name: str) -> None:
    if frame.empty:
        raise ScopedInputError(f"{name} segment is empty")
    validate_candles(frame)
    for col in ("open", "high", "low", "close"):
        if int(frame[col].isna().sum()) > 0:
            raise ScopedInputError(f"{name} segment is not clean: NaN in {col}")


def load_scoped_m1(
    path: Path,
    *,
    bounds_path: Path,
    spec_path: Path,
    allow_synthetic: bool = False,
) -> ScopedLoad:
    path = Path(path)
    if path.name == FULL_EXPORT_NAME:
        raise ScopedInputError(
            "research-v2 refuses the full export; pass an independently pre-scoped M1 file"
        )
    if not path.is_file():
        raise FileNotFoundError(f"scoped M1 CSV not found: {path}")
    if not allow_synthetic and synthetic_marker_path(path).is_file():
        raise SyntheticDataError(
            f"refusing synthetic/sample data for research: {synthetic_marker_path(path)}"
        )

    bounds = load_frozen_split_bounds(bounds_path)
    if pd.Timestamp(bounds.validation_end).tz_convert("UTC") != REQUIRED_VALIDATION_END:
        raise SplitBoundsError(
            f"frozen validation_end is {bounds.validation_end}, expected {REQUIRED_VALIDATION_END}"
        )

    spec = load_instrument_spec(spec_path)
    cutoff = pd.Timestamp(bounds.validation_end).tz_convert("UTC")
    with path.open(encoding="utf-8", errors="replace") as fh:
        head = fh.read(4096)
    sep = "\t" if head.count("\t") > head.count(",") else ","

    # Timestamp-only preflight. Do not parse OHLC or spread until the cutoff check passes.
    stamp_values = _timestamp_series(path, sep)
    preflight_index = _convert_timestamps(stamp_values, spec)
    _reject_post_cutoff(preflight_index, cutoff)

    header = pd.read_csv(path, sep=sep, nrows=0)
    header_names = {str(c).strip().lower() for c in header.columns}
    if "spread" not in header_names:
        raise ScopedInputError("CSV missing required column 'spread'")

    raw = pd.read_csv(path, sep=sep)
    raw = _normalize_columns(raw)
    if "datetime" not in raw.columns:
        raise ValueError("CSV must have DATE+TIME or datetime column")
    for col in ("open", "high", "low", "close", "spread"):
        if col not in raw.columns:
            raise ScopedInputError(f"CSV missing required column {col!r}")
    if "tick_volume" not in raw.columns:
        raw["tick_volume"] = 0.0

    dt = pd.to_datetime(raw["datetime"], errors="raise")
    order = dt.argsort(kind="mergesort")
    raw = raw.iloc[order].reset_index(drop=True)
    dt = dt.iloc[order].reset_index(drop=True)

    if getattr(dt.dt, "tz", None) is not None:
        index = pd.DatetimeIndex(dt).tz_convert("UTC")
        independent = index
    else:
        index = localize_mt5_server_index(
            pd.DatetimeIndex(dt),
            server_timezone=spec.server_timezone,
            server_dst_rule=spec.server_dst_rule,
        )
        independent = _convert_timestamps(dt, spec)
        for naive, utc in zip(pd.DatetimeIndex(dt), independent):
            naive_ts = pd.Timestamp(naive)
            if naive_ts == WINTER_KNOWN_SERVER and utc != WINTER_KNOWN_UTC:
                raise ScopedInputError("broker-timezone conversion mismatch on winter fixture")
            if naive_ts == SUMMER_KNOWN_SERVER and utc != SUMMER_KNOWN_UTC:
                raise ScopedInputError("broker-timezone conversion mismatch on summer fixture")
        if independent_server_to_utc(WINTER_KNOWN_SERVER, dst_rule="US") != WINTER_KNOWN_UTC:
            raise ScopedInputError("broker-timezone conversion mismatch on winter fixture")
        if independent_server_to_utc(SUMMER_KNOWN_SERVER, dst_rule="US") != SUMMER_KNOWN_UTC:
            raise ScopedInputError("broker-timezone conversion mismatch on summer fixture")
    if len(index) != len(independent) or any(
        pd.Timestamp(a).tz_convert("UTC") != pd.Timestamp(b).tz_convert("UTC") for a, b in zip(index, independent)
    ):
        raise ScopedInputError("broker-timezone conversion mismatch")
    if str(index.tz) not in ("UTC", "UTC+00:00") and getattr(index.tz, "key", None) != "UTC":
        raise ScopedInputError("broker-timezone conversion did not produce UTC")

    frame = pd.DataFrame(
        {
            "open": raw["open"].astype("float64").to_numpy(),
            "high": raw["high"].astype("float64").to_numpy(),
            "low": raw["low"].astype("float64").to_numpy(),
            "close": raw["close"].astype("float64").to_numpy(),
            "tick_volume": raw["tick_volume"].astype("float64").to_numpy(),
            "spread": raw["spread"].astype("float64").to_numpy() * float(spec.point),
        },
        index=index,
    )
    frame.index.name = "time"
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    validate_candles(frame)

    if frame.empty:
        raise ScopedInputError("scoped input is empty")

    _reject_post_cutoff(frame.index, cutoff)

    expected_first = pd.Timestamp(bounds.first).tz_convert("UTC")
    first_bar = pd.Timestamp(frame.index[0]).tz_convert("UTC")
    if first_bar != expected_first:
        raise ScopedInputError(
            f"expected first bar {expected_first}, found {first_bar}"
        )

    early = frame.index[frame.index < expected_first]
    if len(early):
        raise ScopedInputError("scoped input contains rows before frozen data_first")

    train = frame.loc[frame.index < bounds.train_end]
    validation = frame.loc[(frame.index >= bounds.train_end) & (frame.index < bounds.validation_end)]
    _segment_clean(train, "train")
    _segment_clean(validation, "validation")
    last_bar = pd.Timestamp(frame.index[-1]).tz_convert("UTC")
    end_gap = cutoff - last_bar
    tolerance = min(ONE_TRADING_DAY, NORMAL_WEEKEND_GAP)
    if end_gap > tolerance or last_bar < pd.Timestamp(bounds.train_end).tz_convert("UTC"):
        raise ScopedInputError(
            f"truncated validation: last bar {last_bar} is not within one trading-day gap of {cutoff}"
        )
    if last_bar >= cutoff or first_bar < expected_first:
        raise ScopedInputError("scoped span is outside the frozen bounds")
    allowed_gaps = _reject_internal_gaps(frame.index)
    print("allowed holiday-type gaps:")
    if not allowed_gaps:
        print("  (none)")
    for gap in allowed_gaps:
        print(f"  {gap['start']} → {gap['end']} duration={gap['duration']}")
        print(
            f"warning: allowed holiday-type gap {gap['start']} → {gap['end']} duration={gap['duration']}"
        )

    return ScopedLoad(
        frame=frame,
        bounds=bounds,
        checksum=file_checksum(path),
        first_bar=first_bar,
        train_rows=len(train),
        validation_rows=len(validation),
    )
