"""Closed-bar feature lookups — never read a higher-timeframe bar before it closes."""

from __future__ import annotations

import pandas as pd

from xauusd_research.timeutils import timeframe_delta


def closed_htf_asof(series: pd.Series, timeframe: str, decision_time: pd.Timestamp) -> float:
    """Value of the last ``timeframe`` bar that is fully closed at ``decision_time``.

    Candle timestamps are opens. A bar opening at ``t`` closes at ``t + tf``.
    At decision_time ``T``, only bars with ``t + tf <= T`` (i.e. ``t <= T - tf``) are known.
    """
    t = pd.Timestamp(decision_time).tz_convert("UTC")
    last_open = t - timeframe_delta(timeframe)
    val = series.asof(last_open)
    if pd.isna(val):
        return float("nan")
    return float(val)
