from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from xauusd_research.data.loader import _read_raw_m1
from xauusd_research.models import validate_candles


def _write_csv(path: Path) -> pd.DataFrame:
    rows = []
    stamps = pd.date_range("2024-01-02 10:00", periods=12, freq="min")
    for i, stamp in enumerate(stamps):
        rows.append(
            {
                "DATE": stamp.strftime("%Y.%m.%d"),
                "TIME": stamp.strftime("%H:%M:%S"),
                "OPEN": 2000.0 + i,
                "HIGH": 2001.0 + i,
                "LOW": 1999.0 + i,
                "CLOSE": 2000.5 + i,
                "TICKVOL": 10 + i,
                "VOL": 0,
                "SPREAD": 12,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(path, sep="\t", index=False)
    return frame


def test_raw_loader_keeps_prices_instead_of_aligning_them_to_nan(tmp_path: Path):
    csv_path = tmp_path / "XAUUSD_M1.csv"
    raw = _write_csv(csv_path)

    # Old construction: RangeIndex series placed on a timestamp index align to NaN.
    source = pd.DataFrame({"close": raw["CLOSE"].astype("float64")})
    broken_index = pd.date_range("2024-01-02 08:00", periods=len(source), freq="min", tz="UTC")
    broken = pd.DataFrame({"close": source["close"]}, index=broken_index)
    assert bool(broken["close"].isna().all())

    loaded = _read_raw_m1(csv_path)
    assert int(loaded["close"].isna().sum()) == 0
    assert list(loaded["close"]) == list(raw["CLOSE"].astype("float64"))
    assert list(loaded["open"]) == list(raw["OPEN"].astype("float64"))
    assert str(loaded.index.tz) == "UTC"


def test_validate_candles_rejects_all_nan_frame():
    idx = pd.date_range("2024-01-02 10:00", periods=8, freq="min", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [float("nan")] * 8,
            "high": [float("nan")] * 8,
            "low": [float("nan")] * 8,
            "close": [float("nan")] * 8,
            "tick_volume": [1.0] * 8,
            "spread": [0.12] * 8,
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="NaN"):
        validate_candles(frame)
