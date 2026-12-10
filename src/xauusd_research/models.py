"""Canonical candle schema and trade records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

CANDLE_COLUMNS = ("open", "high", "low", "close", "tick_volume", "spread")
Direction = Literal["long", "short"]
ExitReason = Literal["SL", "TP", "session_end", "daily_cap"]


def empty_candles() -> pd.DataFrame:
    frame = pd.DataFrame(columns=list(CANDLE_COLUMNS))
    frame.index = pd.DatetimeIndex([], tz="UTC", name="time")
    return frame.astype(
        {
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "tick_volume": "float64",
            "spread": "float64",
        }
    )


def validate_candles(frame: pd.DataFrame) -> None:
    missing = [c for c in CANDLE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"candle frame missing columns: {missing}")
    tz = getattr(frame.index, "tz", None)
    if tz is None:
        raise ValueError("candle index must be tz-aware UTC")
    if str(tz) not in ("UTC", "UTC+00:00"):
        # Accept any UTC-equivalent
        if getattr(tz, "key", None) != "UTC" and tz.utcoffset(None) != pd.Timedelta(0):
            raise ValueError("candle index must be UTC")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("candle index must be monotonic increasing")
    if not frame.index.is_unique:
        raise ValueError("candle index must be unique")
    n = len(frame)
    if n:
        for col in ("open", "high", "low", "close"):
            missing_n = int(frame[col].isna().sum())
            if missing_n / n > 0.001:
                raise ValueError(
                    f"candle {col} is NaN for {missing_n}/{n} rows, more than 0.1%"
                )


@dataclass(frozen=True)
class Trade:
    preset: str
    session: str
    direction: Direction
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry: float
    sl: float
    tp: float
    lots: float
    risk_usd: float
    risk_usd_nominal: float
    spread_at_entry: float
    slippage: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: ExitReason
    r_net: float
    filters_hit: str = ""
    stop_distance: float = 0.0
    commission_usd: float = 0.0


@dataclass
class SkipRecord:
    preset: str
    session: str
    signal_time: pd.Timestamp
    reason: str


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    skips: list[SkipRecord] = field(default_factory=list)
    signals_seen: int = 0
    spread_filter_removed: int = 0
