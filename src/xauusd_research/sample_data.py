"""Synthetic XAUUSD-like M1 bars for tests (not for research conclusions)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from xauusd_research.config import Paths


def make_synthetic_m1(
    *,
    start: str = "2023-01-02 00:00:00",
    days: int = 400,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Server timezone wall clock (Etc/GMT-2 ≈ UTC+2) — naive timestamps for CSV
    idx = pd.date_range(start=start, periods=days * 24 * 60, freq="min")
    # Drop weekends roughly (Sat/Sun)
    idx = idx[idx.day_of_week < 5]
    n = len(idx)
    # Random walk around 2000
    rets = rng.normal(0, 0.15, size=n)
    close = 2000 + np.cumsum(rets)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0.05, 0.4, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.05, 0.4, size=n)
    spread_points = rng.integers(10, 40, size=n)  # points; loader × point
    # Widen around hour 23
    hour = idx.hour
    spread_points = np.where(hour == 23, spread_points * 3, spread_points)

    frame = pd.DataFrame(
        {
            "DATE": idx.strftime("%Y.%m.%d"),
            "TIME": idx.strftime("%H:%M:%S"),
            "OPEN": open_,
            "HIGH": high,
            "LOW": low,
            "CLOSE": close,
            "TICKVOL": rng.integers(10, 200, size=n),
            "VOL": 0,
            "SPREAD": spread_points,
        }
    )
    return frame


def write_synthetic_csv(path: Path | None = None, **kwargs) -> Path:
    """Write synthetic M1 for tests only. Marks the file so research commands refuse it."""
    from xauusd_research.data.loader import synthetic_marker_path

    paths = Paths()
    path = path or paths.data_csv
    path.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_m1(**kwargs).to_csv(path, sep="\t", index=False)
    marker = synthetic_marker_path(path)
    marker.write_text(
        "SYNTHETIC — for pytest only. Research commands refuse this file.\n",
        encoding="utf-8",
    )
    return path
