from __future__ import annotations

import pandas as pd

from xauusd_research.data.loader import load_m1
from xauusd_research.data.resample import resample_ohlcv
from xauusd_research.indicators import atr, ema
from xauusd_research.strategies.base import load_presets
from xauusd_research.strategies.range_breakout import generate_range_breakout_signals


def test_resample_never_includes_future(repo_paths):
    m1, _ = load_m1(mode="research", allow_synthetic=True)
    m1 = m1.iloc[: 20_000]
    as_of = m1.index[10_000]
    m5 = resample_ohlcv(m1, "M5", as_of=as_of)
    assert m5.index.max() + pd.Timedelta(minutes=5) <= as_of


def test_features_stable_when_truncating(repo_paths):
    m1, _ = load_m1(mode="research", allow_synthetic=True)
    m1 = m1.iloc[: 25_000]
    t = m1.index[12_000]
    full_m15 = resample_ohlcv(m1, "M15")
    trunc = m1.loc[:t]
    trunc_m15 = resample_ohlcv(trunc, "M15")
    closed = trunc_m15.index[trunc_m15.index + pd.Timedelta(minutes=15) <= t]
    for col in ("open", "high", "low", "close"):
        a = full_m15.loc[closed, col]
        b = trunc_m15.loc[closed, col]
        pd.testing.assert_series_equal(a, b)


def test_signals_stable_when_truncating(repo_paths):
    m1, _ = load_m1(mode="research", allow_synthetic=True)
    # Two weeks is enough to prove no look-ahead in signal generation
    m1 = m1.iloc[: 14 * 24 * 60]
    preset = [p for p in load_presets() if p.family == "range_breakout"][0]
    t = m1.index[len(m1) // 2]
    m5 = resample_ohlcv(m1, "M5")
    m15 = resample_ohlcv(m1, "M15")
    sigs_full = [s for s in generate_range_breakout_signals(m5, m15, preset) if s.signal_time <= t]

    trunc = m1.loc[:t]
    m5t = resample_ohlcv(trunc, "M5")
    m15t = resample_ohlcv(trunc, "M15")
    sigs_trunc = generate_range_breakout_signals(m5t, m15t, preset)

    full_times = [s.signal_time for s in sigs_full]
    trunc_times = [s.signal_time for s in sigs_trunc if s.signal_time <= t]
    assert full_times == trunc_times
