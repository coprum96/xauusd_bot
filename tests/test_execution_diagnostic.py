from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "diagnose_execution.py"
    spec = importlib.util.spec_from_file_location("diagnose_execution", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_nan_close_from_index_alignment_raises():
    import pandas as pd
    import pytest

    diag = _load_script()
    idx = pd.date_range("2024-01-02 10:00", periods=20, freq="min", tz="UTC")
    source = pd.DataFrame(
        {
            "open": [2000.0] * 20,
            "high": [2001.0] * 20,
            "low": [1999.0] * 20,
            "close": [2000.5] * 20,
            "tick_volume": [10.0] * 20,
            "spread": [0.12] * 20,
        }
    )
    # Same construction as the production loader: Series keep the RangeIndex,
    # then the frame is given a DatetimeIndex, so pandas aligns by label and fills NaN.
    broken = pd.DataFrame(
        {
            "open": source["open"].astype("float64"),
            "high": source["high"].astype("float64"),
            "low": source["low"].astype("float64"),
            "close": source["close"].astype("float64"),
            "tick_volume": source["tick_volume"].astype("float64"),
            "spread": source["spread"].astype("float64"),
        },
        index=idx,
    )
    assert bool(broken["close"].isna().all())
    with pytest.raises(ValueError, match="close is NaN"):
        close_only = broken.copy()
        close_only["open"] = 2000.0
        close_only["high"] = 2001.0
        close_only["low"] = 1999.0
        diag.assert_segment_ready(close_only, "train")
    with pytest.raises(ValueError, match="NaN"):
        diag.assert_segment_ready(broken, "train")

    clean = close_only.copy()
    clean["close"] = 2000.5
    assert "close_nan=0" in diag.assert_segment_ready(clean, "train")

    boundary = clean.reindex(pd.RangeIndex(1000))
    boundary.index = pd.date_range("2024-01-02", periods=1000, freq="min", tz="UTC")
    boundary["open"] = 2000.0
    boundary["high"] = 2001.0
    boundary["low"] = 1999.0
    boundary["close"] = 2000.5
    boundary.iloc[0, boundary.columns.get_loc("close")] = float("nan")
    diag.assert_segment_ready(boundary, "train")
    boundary.iloc[1, boundary.columns.get_loc("close")] = float("nan")
    with pytest.raises(ValueError, match="close is NaN"):
        diag.assert_segment_ready(boundary, "train")

    naive = clean.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        diag.assert_segment_ready(naive, "train")
    with pytest.raises(ValueError, match="empty"):
        diag.assert_segment_ready(clean.iloc[0:0], "train")


def test_signals_equal_trades_plus_skips():
    diag = _load_script()
    ok, warning = diag.account_signals(5, 2, 3)
    assert ok is True
    assert warning == ""

    ok, warning = diag.account_signals(5, 2, 2)
    assert ok is False
    assert "WARNING" in warning
    assert "signals_seen 5" in warning
