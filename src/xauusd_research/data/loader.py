"""Load XAUUSD M1 CSV. Convert to UTC once at load. Hold-out slice is gated."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pandas as pd

from xauusd_research.config import Paths, load_instrument_spec
from xauusd_research.models import validate_candles
from xauusd_research.research.splits import SplitBounds, three_way_boundaries
from xauusd_research.timeutils import localize_mt5_server_index

LoadMode = Literal["research", "holdout_full"]


class HoldoutAccessError(PermissionError):
    """Raised when a non-holdout command tries to access the hold-out slice."""


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    rename = {c: c.strip().lower() for c in frame.columns}
    frame = frame.rename(columns=rename)
    # Prefer tickvol over vol/volume to avoid duplicate tick_volume columns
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


def _read_raw_m1(path: Path, server_timezone: str | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"M1 CSV not found: {path}. Export with `xauusd export-data` on the Windows MT5 machine."
        )
    raw = path.read_text(encoding="utf-8", errors="replace")
    sep = "\t" if raw.count("\t") > raw.count(",") else ","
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

    # Prefer explicit UTC column if export wrote tz-aware UTC
    if getattr(dt.dt, "tz", None) is not None:
        index = pd.DatetimeIndex(dt).tz_convert("UTC")
    else:
        index = localize_mt5_server_index(
            pd.DatetimeIndex(dt),
            server_timezone=tz_name,
            server_dst_rule=spec.server_dst_rule,
        )
    # Spread column from MT5 is in points; convert to price units once.
    out = pd.DataFrame(
        {
            "open": frame["open"].astype("float64"),
            "high": frame["high"].astype("float64"),
            "low": frame["low"].astype("float64"),
            "close": frame["close"].astype("float64"),
            "tick_volume": frame["tick_volume"].astype("float64"),
            "spread": frame["spread"].astype("float64") * float(spec.point),
        },
        index=index,
    )
    out.index.name = "time"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    validate_candles(out)
    return out


def save_split_bounds(bounds: SplitBounds, path: Path | None = None) -> Path:
    paths = Paths()
    path = path or (paths.logs_dir / "split_bounds.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "first": bounds.first.isoformat(),
        "train_end": bounds.train_end.isoformat(),
        "validation_end": bounds.validation_end.isoformat(),
        "holdout_start": bounds.holdout_start.isoformat(),
        "last": bounds.last.isoformat(),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_split_bounds(path: Path | None = None) -> SplitBounds:
    paths = Paths()
    path = path or (paths.logs_dir / "split_bounds.json")
    if not path.is_file():
        raise FileNotFoundError(
            f"split bounds not found: {path}. Load data once via quality-report or research first."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return SplitBounds(
        train_end=pd.Timestamp(raw["train_end"]),
        validation_end=pd.Timestamp(raw["validation_end"]),
        first=pd.Timestamp(raw["first"]),
        last=pd.Timestamp(raw["last"]),
    )


def load_m1(
    path: Path | None = None,
    *,
    server_timezone: str | None = None,
    mode: LoadMode = "research",
) -> tuple[pd.DataFrame, SplitBounds]:
    """Load M1 bars, convert server wall-clock → UTC once.

    ``mode="research"`` (default for all commands except ``xau-holdout``):
    returns train+validation only. Hold-out bars are stripped after bounds are
    computed from the full span and persisted to ``logs/split_bounds.json``.

    ``mode="holdout_full"``: returns the full frame (only for hold-out CLI).
    """
    paths = Paths()
    path = path or paths.data_csv
    full = _read_raw_m1(path, server_timezone=server_timezone)
    bounds = three_way_boundaries(full)
    save_split_bounds(bounds)

    if mode == "research":
        research = full.loc[full.index < bounds.holdout_start].copy()
        return research, bounds
    if mode == "holdout_full":
        return full, bounds
    raise ValueError(f"unknown load mode {mode!r}")


def holdout_slice(full: pd.DataFrame, bounds: SplitBounds) -> pd.DataFrame:
    return full.loc[full.index >= bounds.holdout_start].copy()


def refuse_holdout_in_research(frame: pd.DataFrame, bounds: SplitBounds) -> None:
    """Raise if any hold-out timestamp leaked into a research frame."""
    if frame.empty:
        return
    leaked = frame.index[frame.index >= bounds.holdout_start]
    if len(leaked):
        raise HoldoutAccessError(
            f"hold-out bars must not be loaded by research commands; leaked {len(leaked)} bars "
            f"from {leaked[0]} onward"
        )
