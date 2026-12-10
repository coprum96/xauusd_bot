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
    with path.open(encoding="utf-8", errors="replace") as fh:
        head = fh.read(4096)
    sep = "\t" if head.count("\t") > head.count(",") else ","
    raw = pd.read_csv(path, sep=sep)
    raw = _normalize_columns(raw)
    if "datetime" not in raw.columns:
        raise ValueError("CSV must have DATE+TIME or datetime column")
    for col in ("open", "high", "low", "close", "spread"):
        if col not in raw.columns:
            raise ValueError(f"CSV missing required column {col!r}")
    if "tick_volume" not in raw.columns:
        raw["tick_volume"] = 0.0

    dt = pd.to_datetime(raw["datetime"], errors="raise")
    order = dt.argsort(kind="mergesort")
    raw = raw.iloc[order].reset_index(drop=True)
    dt = dt.iloc[order].reset_index(drop=True)

    if getattr(dt.dt, "tz", None) is not None:
        index = pd.DatetimeIndex(dt).tz_convert("UTC")
        converted = index
    else:
        index = localize_mt5_server_index(
            pd.DatetimeIndex(dt),
            server_timezone=spec.server_timezone,
            server_dst_rule=spec.server_dst_rule,
        )
        converted = localize_mt5_server_index(
            pd.DatetimeIndex(dt),
            server_timezone=spec.server_timezone,
            server_dst_rule=spec.server_dst_rule,
        )
    if not index.equals(converted):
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

    cutoff = pd.Timestamp(bounds.validation_end).tz_convert("UTC")
    late = frame.index[frame.index >= cutoff]
    if len(late):
        raise ScopedInputError(
            f"scoped input contains {len(late)} row(s) at or after validation_end {cutoff}; "
            f"first offending timestamp {late[0]}"
        )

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

    return ScopedLoad(
        frame=frame,
        bounds=bounds,
        checksum=file_checksum(path),
        first_bar=first_bar,
        train_rows=len(train),
        validation_rows=len(validation),
    )
