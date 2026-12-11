"""Convert live MT5 M1 rates into UTC bid candles."""

from __future__ import annotations

from typing import Any

import pandas as pd

from xauusd_research.demo.clock import server_epoch_to_utc
from xauusd_research.demo.constants import SERVER_DST_RULE
from xauusd_research.demo.errors import PreflightError
from xauusd_research.models import empty_candles


def rates_to_m1(rates: Any, *, point: float) -> pd.DataFrame:
    if rates is None:
        raise PreflightError("M1 rates are missing")
    rows = list(rates)
    if not rows:
        raise PreflightError("M1 rates are missing")
    records = []
    index = []
    for row in rows:
        if isinstance(row, dict):
            item = row
        else:
            item = {
                "time": row["time"] if not hasattr(row, "time") else row.time,
                "open": row["open"] if not hasattr(row, "open") else row.open,
                "high": row["high"] if not hasattr(row, "high") else row.high,
                "low": row["low"] if not hasattr(row, "low") else row.low,
                "close": row["close"] if not hasattr(row, "close") else row.close,
                "tick_volume": row["tick_volume"] if not hasattr(row, "tick_volume") else row.tick_volume,
                "spread": row["spread"] if not hasattr(row, "spread") else row.spread,
            }
        if item.get("spread") is None:
            raise PreflightError("M1 spread is missing")
        stamp = server_epoch_to_utc(item["time"], dst_rule=SERVER_DST_RULE)
        index.append(stamp)
        records.append(
            {
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "tick_volume": float(item.get("tick_volume") or 0.0),
                "spread": float(item["spread"]) * float(point),
            }
        )
    frame = pd.DataFrame(records, index=pd.DatetimeIndex(index, tz="UTC", name="time"))
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    if frame.empty:
        return empty_candles()
    return frame
