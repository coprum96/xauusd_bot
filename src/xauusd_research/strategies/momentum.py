"""Momentum with short fixed ATR stop on closed M5 bars."""

from __future__ import annotations

import pandas as pd

from xauusd_research.features import closed_htf_asof
from xauusd_research.indicators import atr, ema
from xauusd_research.sessions import SESSIONS, session_windows_utc, trading_days
from xauusd_research.strategies.base import Preset, Signal
from xauusd_research.timeutils import timeframe_delta


def generate_momentum_signals(
    m5: pd.DataFrame,
    m15: pd.DataFrame,
    h1: pd.DataFrame,
    preset: Preset,
) -> list[Signal]:
    if preset.family != "momentum":
        raise ValueError("preset family must be momentum")
    session = SESSIONS[preset.session]
    m5_atr = atr(m5, 14)
    h1_ema50 = ema(h1["close"], 50)
    m15_ema50 = ema(m15["close"], 50)
    signals: list[Signal] = []
    bar_delta = timeframe_delta("M5")

    for day in trading_days(m5.index):
        try:
            _, _, entry_start, entry_end = session_windows_utc(
                day, session, use_alt=preset.use_alt_window
            )
        except Exception:
            continue

        entry_bars = m5.loc[(m5.index >= entry_start) & (m5.index < entry_end)]
        for ts, row in entry_bars.iterrows():
            decision_time = ts + bar_delta
            if decision_time > entry_end:
                continue

            a5 = m5_atr.asof(ts)
            h_e50 = closed_htf_asof(h1_ema50, "H1", decision_time)
            if pd.isna(a5) or pd.isna(h_e50) or float(a5) <= 0:
                continue

            bar_range = float(row["high"] - row["low"])
            if bar_range < preset.range_atr_x * float(a5):
                continue
            if bar_range <= 0:
                continue

            close = float(row["close"])
            pos = (close - float(row["low"])) / bar_range
            direction = None
            if pos >= 1.0 - preset.close_percentile and close > float(h_e50):
                direction = "long"
            elif pos <= preset.close_percentile and close < float(h_e50):
                direction = "short"
            else:
                continue

            filters = ["h1_trend"]
            if preset.use_m15_ema50_slope_filter:
                e_now = closed_htf_asof(m15_ema50, "M15", decision_time)
                e_prev = closed_htf_asof(
                    m15_ema50, "M15", decision_time - pd.Timedelta(minutes=15 * preset.slope_lookback)
                )
                if pd.isna(e_now) or pd.isna(e_prev):
                    continue
                slope = float(e_now) - float(e_prev)
                if direction == "long" and slope <= 0:
                    continue
                if direction == "short" and slope >= 0:
                    continue
                filters.append("m15_ema50_slope")

            stop_dist = preset.momentum_stop_atr * float(a5)
            if stop_dist <= 0:
                continue
            if direction == "long":
                sl = close - stop_dist
                tp = close + preset.target_r * stop_dist
            else:
                sl = close + stop_dist
                tp = close - preset.target_r * stop_dist

            signals.append(
                Signal(
                    session=preset.session if not preset.use_alt_window else f"{preset.session}_alt",
                    direction=direction,
                    signal_time=ts,
                    entry_level_hint=close,
                    sl=sl,
                    tp=tp,
                    stop_distance=stop_dist,
                    filters_hit=",".join(filters),
                )
            )
    return signals
