"""Scoped M1 loader for research v2. Never reads the full export or hold-out."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from xauusd_research.config import load_instrument_spec
from xauusd_research.data.loader import SyntheticDataError, synthetic_marker_path
from xauusd_research.models import validate_candles
from xauusd_research.research.splits import SplitBounds, SplitBoundsError, load_frozen_split_bounds
from xauusd_research.research_v2.session_schedule import (
    SessionGapError,
    SessionSchedule,
    default_session_schedule,
    inspect_internal_gaps,
    reject_internal_gaps,
)
from xauusd_research.timeutils import localize_mt5_server_index, utc_to_mt5_server_wall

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


def _canonical_header(name: str) -> str:
    text = str(name).strip().lstrip("\ufeff")
    if text.startswith("<") and text.endswith(">"):
        text = text[1:-1].strip()
    return text.strip().lower()


def _raw_headers(path: Path, sep: str) -> list[str]:
    with path.open(encoding="utf-8", errors="replace") as fh:
        line = fh.readline()
    return [part.strip() for part in line.rstrip("\r\n").split(sep)]


def _reject_duplicate_canonical(columns: list[str]) -> None:
    seen: dict[str, str] = {}
    for column in columns:
        name = _canonical_header(column)
        if name in seen:
            raise ScopedInputError(f"duplicate canonical column name {name!r}")
        seen[name] = column


def _timestamp_series(path: Path, sep: str) -> pd.Series:
    columns = _raw_headers(path, sep)
    by_canonical: dict[str, str] = {}
    for column in columns:
        by_canonical.setdefault(_canonical_header(column), column)
    if "datetime" in by_canonical:
        frame = pd.read_csv(path, sep=sep, usecols=[by_canonical["datetime"]])
        return frame[by_canonical["datetime"]]
    if "time" in by_canonical and "date" not in by_canonical:
        frame = pd.read_csv(path, sep=sep, usecols=[by_canonical["time"]])
        return frame[by_canonical["time"]]
    if "date" in by_canonical and "time" in by_canonical:
        frame = pd.read_csv(path, sep=sep, usecols=[by_canonical["date"], by_canonical["time"]])
        return frame[by_canonical["date"]].astype(str) + " " + frame[by_canonical["time"]].astype(str)
    raise ValueError("CSV must have DATE+TIME or datetime column")


def _normalize_v2_columns(frame: pd.DataFrame) -> pd.DataFrame:
    rename = {column: _canonical_header(column) for column in frame.columns}
    frame = frame.rename(columns=rename)
    if "tickvol" in frame.columns and "tick_volume" not in frame.columns:
        frame = frame.rename(columns={"tickvol": "tick_volume"})
    elif "tick_vol" in frame.columns and "tick_volume" not in frame.columns:
        frame = frame.rename(columns={"tick_vol": "tick_volume"})
    elif "volume" in frame.columns and "tick_volume" not in frame.columns:
        frame = frame.rename(columns={"volume": "tick_volume"})
    if "date" in frame.columns and "time" in frame.columns:
        stamp = frame["date"].astype(str) + " " + frame["time"].astype(str)
        frame = frame.drop(columns=["date", "time"])
        frame.insert(0, "datetime", stamp)
    elif "time" in frame.columns and "datetime" not in frame.columns:
        frame = frame.rename(columns={"time": "datetime"})
    return frame


def _assert_schedule_identity(schedule: SessionSchedule, spec, *, default: bool) -> None:
    if schedule.platform != "MT5":
        raise ScopedInputError("schedule identity does not match the configured MT5 platform")
    if schedule.broker != spec.server_name:
        raise ScopedInputError("schedule identity does not match the configured server")
    if schedule.symbol != spec.symbol or str(spec.symbol_suffix or "") != "":
        raise ScopedInputError("schedule identity does not match the exact unsuffixed symbol")
    if schedule.timezone_name != "UTC" and (
        schedule.timezone_name != spec.server_timezone or schedule.dst_rule != spec.server_dst_rule
    ):
        raise ScopedInputError("schedule identity does not match the configured broker clock or DST")
    if default and (
        schedule.timezone_name != spec.server_timezone or schedule.dst_rule != spec.server_dst_rule
    ):
        raise ScopedInputError("schedule identity does not match the configured broker clock or DST")
    if default and (
        spec.server_name != "Pepperstone-Demo"
        or spec.symbol != "XAUUSD"
        or str(spec.symbol_suffix or "") != ""
    ):
        raise ScopedInputError("schedule identity does not match Pepperstone-Demo MT5 XAUUSD")


def _detect_separator(path: Path) -> str:
    with path.open(encoding="utf-8", errors="replace") as fh:
        head = fh.read(4096)
    return "\t" if head.count("\t") > head.count(",") else ","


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
    schedule: SessionSchedule | None = None,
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
    sep = _detect_separator(path)

    # Timestamp-only preflight. Do not parse OHLC or spread until the cutoff check passes.
    stamp_values = _timestamp_series(path, sep)
    preflight_index = _convert_timestamps(stamp_values, spec)
    _reject_post_cutoff(preflight_index, cutoff)

    headers = _raw_headers(path, sep)
    _reject_duplicate_canonical(headers)
    header_names = {_canonical_header(c) for c in headers}
    if "spread" not in header_names:
        raise ScopedInputError("CSV missing required column 'spread'")

    raw = pd.read_csv(path, sep=sep)
    raw = _normalize_v2_columns(raw)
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
    active_schedule = schedule if schedule is not None else default_session_schedule()
    _assert_schedule_identity(active_schedule, spec, default=schedule is None)
    try:
        allowed_gaps = reject_internal_gaps(frame.index, active_schedule)
    except SessionGapError as exc:
        raise ScopedInputError(str(exc)) from exc
    print("accepted exceptional gaps:")
    if not allowed_gaps:
        print("  (none)")
    for gap in allowed_gaps:
        print(
            f"accepted exceptional gap {gap['start']} → {gap['end']} "
            f"duration={gap['duration']} source={gap['source']}"
        )

    return ScopedLoad(
        frame=frame,
        bounds=bounds,
        checksum=file_checksum(path),
        first_bar=first_bar,
        train_rows=len(train),
        validation_rows=len(validation),
    )


def diagnose_scoped_gaps(
    path: Path,
    *,
    bounds_path: Path,
    spec_path: Path,
    allow_synthetic: bool = False,
    schedule: SessionSchedule | None = None,
) -> list[dict[str, object]]:
    """Read-only gap report for an explicitly pre-scoped M1 file. Does not build backtest input."""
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
    sep = _detect_separator(path)

    # Timestamp-only scope preflight before any gap output.
    stamp_values = _timestamp_series(path, sep)
    preflight_index = _convert_timestamps(stamp_values, spec)
    _reject_post_cutoff(preflight_index, cutoff)
    _reject_duplicate_canonical(_raw_headers(path, sep))

    index = pd.DatetimeIndex(preflight_index).sort_values()
    active_schedule = schedule if schedule is not None else default_session_schedule()
    _assert_schedule_identity(active_schedule, spec, default=schedule is None)

    report: list[dict[str, object]] = []
    for gap in inspect_internal_gaps(index, active_schedule):
        start = pd.Timestamp(gap["start"]).tz_convert("UTC")
        end = pd.Timestamp(gap["end"]).tz_convert("UTC")
        start_server = utc_to_mt5_server_wall(
            start, server_timezone=spec.server_timezone, server_dst_rule=spec.server_dst_rule
        )
        end_server = utc_to_mt5_server_wall(
            end, server_timezone=spec.server_timezone, server_dst_rule=spec.server_dst_rule
        )
        first_uncovered = gap["first_uncovered"]
        row = {
            "utc_start": str(start),
            "utc_end": str(end),
            "server_start": str(start_server),
            "server_end": str(end_server),
            "missing_minutes": int(gap["missing_minutes"]),
            "coverage": str(gap["coverage"]),
            "first_uncovered": "" if first_uncovered is None else str(first_uncovered),
            "covered_minutes": int(gap["covered_minutes"]),
        }
        report.append(row)
        print(
            f"gap utc {row['utc_start']} → {row['utc_end']} "
            f"server {row['server_start']} → {row['server_end']} "
            f"missing_minutes={row['missing_minutes']} coverage={row['coverage']} "
            f"first_uncovered={row['first_uncovered'] or 'none'}"
        )
    if not report:
        print("gaps: (none)")
    return report
