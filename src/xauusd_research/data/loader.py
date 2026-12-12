"""Load XAUUSD M1 CSV. Convert to UTC once at load. Hold-out slice is gated."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from xauusd_research.config import Paths, load_instrument_spec
from xauusd_research.models import validate_candles
from xauusd_research.research.splits import (
    SplitBounds,
    assert_data_matches_frozen,
    load_frozen_split_bounds,
)
from xauusd_research.timeutils import localize_mt5_server_index

LoadMode = Literal["research", "holdout_full"]


class HoldoutAccessError(PermissionError):
    """Raised when a non-holdout command tries to access the hold-out slice."""


class SyntheticDataError(RuntimeError):
    """Research commands must not use synthetic/sample data."""


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    rename = {c: c.strip().lower() for c in frame.columns}
    frame = frame.rename(columns=rename)
    if "tickvol" in frame.columns:
        frame = frame.rename(columns={"tickvol": "tick_volume"})
        frame = frame.drop(columns=[c for c in ("vol", "volume", "tick_vol") if c in frame.columns])
    elif "tick_vol" in frame.columns:
        frame = frame.rename(columns={"tick_vol": "tick_volume"})
        frame = frame.drop(columns=[c for c in ("vol", "volume") if c in frame.columns])
    elif "volume" in frame.columns:
        frame = frame.rename(columns={"volume": "tick_volume"})
        frame = frame.drop(columns=[c for c in ("vol",) if c in frame.columns])
    elif "vol" in frame.columns:
        frame = frame.rename(columns={"vol": "tick_volume"})
    if "date" in frame.columns and "time" in frame.columns:
        stamp = frame["date"].astype(str) + " " + frame["time"].astype(str)
        frame = frame.drop(columns=["date", "time"])
        frame.insert(0, "datetime", stamp)
    elif "time" in frame.columns and "datetime" not in frame.columns:
        frame = frame.rename(columns={"time": "datetime"})
    return frame


def synthetic_marker_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(csv_path.suffix + ".synthetic")


def _read_raw_m1(path: Path, server_timezone: str | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"M1 CSV not found: {path}. Export with `xauusd export-data` on the Windows MT5 machine."
        )
    with path.open(encoding="utf-8", errors="replace") as fh:
        head = fh.read(4096)
    sep = "\t" if head.count("\t") > head.count(",") else ","
    frame = pd.read_csv(path, sep=sep)
    frame = _normalize_columns(frame)

    if "datetime" not in frame.columns:
        raise ValueError("CSV must have DATE+TIME or datetime column")
    for col in ("open", "high", "low", "close", "spread"):
        if col not in frame.columns:
            raise ValueError(f"CSV missing required column {col!r}")
    if "tick_volume" not in frame.columns:
        frame["tick_volume"] = 0.0

    spec = load_instrument_spec()
    tz_name = server_timezone or spec.server_timezone

    dt = pd.to_datetime(frame["datetime"], errors="raise")
    order = dt.argsort(kind="mergesort")
    frame = frame.iloc[order].reset_index(drop=True)
    dt = dt.iloc[order].reset_index(drop=True)

    if getattr(dt.dt, "tz", None) is not None:
        index = pd.DatetimeIndex(dt).tz_convert("UTC")
    else:
        index = localize_mt5_server_index(
            pd.DatetimeIndex(dt),
            server_timezone=tz_name,
            server_dst_rule=spec.server_dst_rule,
        )
    out = pd.DataFrame(
        {
            "open": frame["open"].astype("float64").to_numpy(),
            "high": frame["high"].astype("float64").to_numpy(),
            "low": frame["low"].astype("float64").to_numpy(),
            "close": frame["close"].astype("float64").to_numpy(),
            "tick_volume": frame["tick_volume"].astype("float64").to_numpy(),
            "spread": frame["spread"].astype("float64").to_numpy() * float(spec.point),
        },
        index=index,
    )
    out.index.name = "time"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    validate_candles(out)
    return out


def load_m1(
    path: Path | None = None,
    *,
    server_timezone: str | None = None,
    mode: LoadMode = "research",
    allow_synthetic: bool = False,
) -> tuple[pd.DataFrame, SplitBounds]:
    """Load M1 bars using **frozen** split bounds from ``config/split_bounds.json``.

    Never recomputes or overwrites split boundaries.
    ``mode="research"`` returns train+validation only.
    """
    paths = Paths()
    path = path or paths.data_csv
    if not allow_synthetic and synthetic_marker_path(path).is_file():
        raise SyntheticDataError(
            f"refusing synthetic/sample data for research: {synthetic_marker_path(path)}. "
            "Export real MT5 M1 with `xauusd export-data`."
        )

    full = _read_raw_m1(path, server_timezone=server_timezone)
    bounds = load_frozen_split_bounds()
    assert_data_matches_frozen(full, bounds)

    if mode == "research":
        research = full.loc[full.index < bounds.holdout_start].copy()
        return research, bounds
    if mode == "holdout_full":
        return full, bounds
    raise ValueError(f"unknown load mode {mode!r}")


def holdout_slice(full: pd.DataFrame, bounds: SplitBounds) -> pd.DataFrame:
    return full.loc[full.index >= bounds.holdout_start].copy()


def refuse_holdout_in_research(frame: pd.DataFrame, bounds: SplitBounds) -> None:
    if frame.empty:
        return
    leaked = frame.index[frame.index >= bounds.holdout_start]
    if len(leaked):
        raise HoldoutAccessError(
            f"hold-out bars must not be loaded by research commands; leaked {len(leaked)} bars "
            f"from {leaked[0]} onward"
        )
