"""ATR and EMA helpers. Closed-bar only — callers must pass already-closed frames."""

from __future__ import annotations

import pandas as pd


def true_range(frame: pd.DataFrame) -> pd.Series:
    prev_close = frame["close"].shift(1)
    return pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    return true_range(frame).rolling(period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def ema_slope(series: pd.Series, lookback: int = 3) -> pd.Series:
    e = ema(series, 50) if series.name != "ema50" else series
    return e.diff(lookback)
