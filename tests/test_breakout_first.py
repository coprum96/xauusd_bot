from __future__ import annotations

from dataclasses import replace

from xauusd_research.data.loader import load_m1
from xauusd_research.data.resample import resample_ohlcv
from xauusd_research.strategies.base import load_presets
from xauusd_research.strategies.range_breakout import generate_range_breakout_signals


def test_breakout_first_signal_per_direction(repo_paths):
    m1, _ = load_m1(mode="research", allow_synthetic=True)
    m1 = m1.iloc[: 10 * 24 * 60]
    preset = [p for p in load_presets() if p.family == "range_breakout"][0]
    preset = replace(preset, allow_breakout_reentry_after_stop=False)
    m5 = resample_ohlcv(m1, "M5")
    m15 = resample_ohlcv(m1, "M15")
    sigs = generate_range_breakout_signals(m5, m15, preset)
    # Group by Israel day + direction
    seen: dict[tuple[str, str], int] = {}
    for s in sigs:
        day = str(s.signal_time.tz_convert("Asia/Jerusalem").date())
        key = (day, s.direction)
        seen[key] = seen.get(key, 0) + 1
    assert all(v == 1 for v in seen.values())


def test_breakout_reentry_param_logged(repo_paths):
    m1, _ = load_m1(mode="research", allow_synthetic=True)
    m1 = m1.iloc[: 10 * 24 * 60]
    preset = [p for p in load_presets() if p.family == "range_breakout"][0]
    preset = replace(preset, allow_breakout_reentry_after_stop=True)
    assert "allow_breakout_reentry_after_stop" in preset.to_dict()
    m5 = resample_ohlcv(m1, "M5")
    m15 = resample_ohlcv(m1, "M15")
    sigs = generate_range_breakout_signals(m5, m15, preset)
    if sigs:
        assert any("allow_breakout_reentry_after_stop" in s.filters_hit for s in sigs)
