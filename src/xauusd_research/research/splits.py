"""Chronological train / validation / hold-out splits. Frozen bounds are authoritative."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from xauusd_research.config import Paths, ResearchDefaults
from xauusd_research.timeutils import get_zoneinfo


@dataclass(frozen=True)
class SplitBounds:
    train_end: pd.Timestamp
    validation_end: pd.Timestamp
    first: pd.Timestamp
    last: pd.Timestamp

    @property
    def holdout_start(self) -> pd.Timestamp:
        return self.validation_end


class SplitBoundsError(RuntimeError):
    pass


def three_way_boundaries(
    m1: pd.DataFrame,
    timezone: str | None = None,
    *,
    train_fraction: float | None = None,
    validation_fraction: float | None = None,
) -> SplitBounds:
    """Propose 60/20/20 boundaries (used only by freeze-split — never by the loader)."""
    defaults = ResearchDefaults()
    timezone = timezone or defaults.session_timezone
    train_fraction = defaults.train_fraction if train_fraction is None else train_fraction
    validation_fraction = (
        defaults.validation_fraction if validation_fraction is None else validation_fraction
    )
    if m1.empty:
        raise ValueError("M1 data is empty")
    zone = get_zoneinfo(timezone)
    first, last = m1.index[0], m1.index[-1]
    span = last - first
    train_raw = first + span * train_fraction
    val_raw = first + span * (train_fraction + validation_fraction)
    train_end = train_raw.tz_convert(zone).normalize().tz_convert("UTC")
    validation_end = val_raw.tz_convert(zone).normalize().tz_convert("UTC")
    if not (first < train_end < validation_end < last):
        raise ValueError(
            "data span is too short for train/validation/hold-out "
            f"(first={first}, train_end={train_end}, validation_end={validation_end}, last={last})"
        )
    return SplitBounds(train_end=train_end, validation_end=validation_end, first=first, last=last)


def load_frozen_split_bounds(path: Path | None = None) -> SplitBounds:
    paths = Paths()
    path = path or paths.split_bounds_json
    if not path.is_file():
        raise SplitBoundsError(
            f"frozen split bounds missing: {path}. Run `xauusd freeze-split` once after data export."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("status") != "FROZEN":
        raise SplitBoundsError(
            f"split bounds at {path} are not frozen (status={raw.get('status')!r}). "
            "Run `xauusd freeze-split` once."
        )
    for key in ("train_end", "validation_end", "data_first", "data_last"):
        if not raw.get(key):
            raise SplitBoundsError(f"frozen split bounds missing {key}")
    return SplitBounds(
        train_end=pd.Timestamp(raw["train_end"]),
        validation_end=pd.Timestamp(raw["validation_end"]),
        first=pd.Timestamp(raw["data_first"]),
        last=pd.Timestamp(raw["data_last"]),
    )


def write_frozen_split_bounds(bounds: SplitBounds, path: Path | None = None) -> Path:
    """Write frozen bounds once. Refuses if already FROZEN."""
    paths = Paths()
    path = path or paths.split_bounds_json
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("status") == "FROZEN":
            raise SplitBoundsError(
                f"split bounds already frozen at {path}. Refusing to overwrite (no recompute)."
            )
    payload = {
        "status": "FROZEN",
        "train_end": bounds.train_end.isoformat(),
        "validation_end": bounds.validation_end.isoformat(),
        "data_first": bounds.first.isoformat(),
        "data_last": bounds.last.isoformat(),
        "notes": "Frozen once. Loader reads these dates and never recomputes.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def assert_data_matches_frozen(m1: pd.DataFrame, frozen: SplitBounds) -> None:
    """Fail loudly if new data would move a boundary or no longer covers the frozen span."""
    if m1.empty:
        raise SplitBoundsError("M1 data is empty")
    data_first, data_last = m1.index[0], m1.index[-1]
    # Data must cover the frozen span used to define the split
    if data_first > frozen.first + pd.Timedelta(minutes=1):
        raise SplitBoundsError(
            f"data starts at {data_first} but frozen data_first is {frozen.first}; "
            "refusing to shift split boundaries"
        )
    if data_last < frozen.last - pd.Timedelta(minutes=1):
        raise SplitBoundsError(
            f"data ends at {data_last} but frozen data_last is {frozen.last}; "
            "refusing to shift split boundaries"
        )
    # What freeze-split would propose on this file must match the frozen cut points
    proposed = three_way_boundaries(m1)
    if proposed.train_end != frozen.train_end or proposed.validation_end != frozen.validation_end:
        raise SplitBoundsError(
            "recomputed split boundaries differ from frozen config/split_bounds.json:\n"
            f"  frozen train_end={frozen.train_end} validation_end={frozen.validation_end}\n"
            f"  proposed train_end={proposed.train_end} validation_end={proposed.validation_end}\n"
            "Boundaries are frozen once — do not extend/replace data in a way that moves them."
        )


def split_frames(m1: pd.DataFrame, bounds: SplitBounds) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = m1.loc[m1.index < bounds.train_end]
    validation = m1.loc[(m1.index >= bounds.train_end) & (m1.index < bounds.validation_end)]
    holdout = m1.loc[m1.index >= bounds.validation_end]
    return train.copy(), validation.copy(), holdout.copy()


def assert_no_overlap(train: pd.DataFrame, validation: pd.DataFrame, holdout: pd.DataFrame) -> None:
    sets = [set(train.index), set(validation.index), set(holdout.index)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise AssertionError("split frames overlap")
