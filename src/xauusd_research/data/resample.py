"""Closed-bar resampling. Never includes a partial bar."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from xauusd_research.models import CANDLE_COLUMNS, empty_candles, validate_candles
from xauusd_research.timeutils import timeframe_delta

_AGGREGATION = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "tick_volume": "sum",
    "spread": "last",
    "spread_max": "max",
}


def closed_bars(frame: pd.DataFrame, timeframe: str, as_of: pd.Timestamp) -> pd.DataFrame:
    cutoff = pd.Timestamp(as_of).tz_convert("UTC") - timeframe_delta(timeframe)
    return frame.loc[frame.index <= cutoff]


def resample_ohlcv(
    frame: pd.DataFrame,
    timeframe: str,
    *,
    source_timeframe: str = "M1",
    as_of: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Aggregate source candles into fully closed ``timeframe`` bars.

    Keeps ``spread`` = spread at bar close and ``spread_max`` = max spread in bar.
    """
    validate_candles(frame)
    src = timeframe_delta(source_timeframe)
    dst = timeframe_delta(timeframe)
    if dst % src != pd.Timedelta(0):
        raise ValueError(f"{timeframe} is not a multiple of {source_timeframe}")
    if frame.empty:
        out = empty_candles()
        out["spread_max"] = pd.Series(dtype="float64")
        return out

    work = frame.copy()
    if "spread_max" not in work.columns:
        work["spread_max"] = work["spread"]

    if as_of is None:
        data_end = work.index[-1] + src
    else:
        data_end = pd.Timestamp(as_of).tz_convert("UTC")
        work = closed_bars(work, source_timeframe, data_end)
        if work.empty:
            out = empty_candles()
            out["spread_max"] = pd.Series(dtype="float64")
            return out

    if dst == src:
        result = work.copy()
        if as_of is not None:
            result = closed_bars(result, timeframe, as_of)
        if "spread_max" not in result.columns:
            result["spread_max"] = result["spread"]
        return result

    minutes = int(dst / pd.Timedelta(minutes=1))
    buckets = work.index.floor(f"{minutes}min")
    grouped = work.groupby(buckets, sort=True).agg(_AGGREGATION)
    complete = (grouped.index + dst) <= data_end
    cols = list(CANDLE_COLUMNS) + ["spread_max"]
    result = grouped.loc[complete, cols].astype("float64")
    result.index.name = "time"
    return result
