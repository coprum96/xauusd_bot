"""Chronological train / validation / hold-out splits. No shuffling."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from xauusd_research.config import ResearchDefaults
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


def three_way_boundaries(
    m1: pd.DataFrame,
    timezone: str | None = None,
    *,
    train_fraction: float | None = None,
    validation_fraction: float | None = None,
) -> SplitBounds:
    """60/20/20-style chronological split; boundaries snapped down to session-TZ midnight UTC."""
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


def split_frames(m1: pd.DataFrame, bounds: SplitBounds | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bounds = bounds or three_way_boundaries(m1)
    train = m1.loc[m1.index < bounds.train_end]
    validation = m1.loc[(m1.index >= bounds.train_end) & (m1.index < bounds.validation_end)]
    holdout = m1.loc[m1.index >= bounds.validation_end]
    if not train.empty and not validation.empty:
        assert train.index[-1] < validation.index[0]
    if not validation.empty and not holdout.empty:
        assert validation.index[-1] < holdout.index[0]
    return train.copy(), validation.copy(), holdout.copy()


def assert_no_overlap(train: pd.DataFrame, validation: pd.DataFrame, holdout: pd.DataFrame) -> None:
    sets = [set(train.index), set(validation.index), set(holdout.index)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise AssertionError("split frames overlap")
