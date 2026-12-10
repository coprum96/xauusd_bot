"""Complete closed M5 bars and Wilder ATR(14) for research v2."""

from __future__ import annotations

import pandas as pd

from xauusd_research.models import validate_candles


def wilder_atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder ATR. The value on a bar is known only after that bar has closed."""
    prev_close = frame["close"].shift(1)
    tr = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    values = tr.to_numpy(dtype="float64")
    out = [float("nan")] * len(values)
    if len(values) >= period:
        seed = float(values[:period].mean())
        out[period - 1] = seed
        prev = seed
        for i in range(period, len(values)):
            prev = (prev * (period - 1) + float(values[i])) / period
            out[i] = prev
    return pd.Series(out, index=frame.index, dtype="float64")


def complete_closed_m5(m1: pd.DataFrame) -> pd.DataFrame:
    """Build M5 bars that contain all five M1 minutes and are fully closed."""
    validate_candles(m1)
    if m1.empty:
        out = pd.DataFrame(columns=["open", "high", "low", "close", "tick_volume", "spread", "complete"])
        out.index = pd.DatetimeIndex([], tz="UTC", name="time")
        return out

    work = m1.copy()
    buckets = work.index.floor("5min")
    grouped = work.groupby(buckets, sort=True)
    counts = grouped.size()
    agg = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        tick_volume=("tick_volume", "sum"),
        spread=("spread", "last"),
    )
    # A complete bar has the five constituent minutes, not merely five rows.
    minutes_ok = []
    for bucket, part in grouped:
        expected = pd.date_range(bucket, periods=5, freq="min", tz="UTC")
        minutes_ok.append(len(part) == 5 and part.index.equals(expected))
    complete = pd.Series(minutes_ok, index=agg.index)
    data_end = work.index[-1] + pd.Timedelta(minutes=1)
    closed = (agg.index + pd.Timedelta(minutes=5)) <= data_end
    agg["complete"] = complete & closed & (counts == 5)
    agg.index.name = "time"
    return agg.astype(
        {
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "tick_volume": "float64",
            "spread": "float64",
            "complete": "bool",
        }
    )


def bar_at(m5: pd.DataFrame, ts: pd.Timestamp) -> pd.Series | None:
    if ts not in m5.index:
        return None
    row = m5.loc[ts]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    if not bool(row["complete"]):
        return None
    return row


def contiguous(prev: pd.Timestamp, current: pd.Timestamp) -> bool:
    return current - prev == pd.Timedelta(minutes=5)
