from __future__ import annotations

import pandas as pd

from xauusd_research.features import closed_htf_asof


def test_closed_htf_asof_ignores_open_m15_bar():
    idx = pd.date_range("2024-01-02 09:00", periods=4, freq="15min", tz="UTC")
    series = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)
    # Decision at 09:20 (inside the 09:15 M15 bar which closes 09:30)
    decision = pd.Timestamp("2024-01-02 09:20", tz="UTC")
    # Only 09:00 bar is closed (closes 09:15)
    assert closed_htf_asof(series, "M15", decision) == 1.0
    # At 09:30 the 09:15 bar is closed
    assert closed_htf_asof(series, "M15", pd.Timestamp("2024-01-02 09:30", tz="UTC")) == 2.0
