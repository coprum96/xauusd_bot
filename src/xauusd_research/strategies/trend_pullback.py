"""Trend pullback: M15 EMA50 slope + H1 EMA50 side; entry after pullback to EMA20-50 resumes."""

from __future__ import annotations

import pandas as pd

from xauusd_research.features import closed_htf_asof
from xauusd_research.indicators import atr, ema
from xauusd_research.sessions import SESSIONS, session_windows_utc, trading_days
from xauusd_research.strategies.base import Preset, Signal
from xauusd_research.timeutils import timeframe_delta


def generate_trend_pullback_signals(
    m5: pd.DataFrame,
    m15: pd.DataFrame,
    h1: pd.DataFrame,
    preset: Preset,
) -> list[Signal]:
    if preset.family != "trend_pullback":
        raise ValueError("preset family must be trend_pullback")
    session = SESSIONS[preset.session]
    m5_atr = atr(m5, 14)
    m15_ema20 = ema(m15["close"], 20)
    m15_ema50 = ema(m15["close"], 50)
    h1_ema50 = ema(h1["close"], 50)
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

            e20 = closed_htf_asof(m15_ema20, "M15", decision_time)
            e50 = closed_htf_asof(m15_ema50, "M15", decision_time)
            e50_prev = closed_htf_asof(
                m15_ema50, "M15", decision_time - pd.Timedelta(minutes=15 * preset.slope_lookback)
            )
            h_e50 = closed_htf_asof(h1_ema50, "H1", decision_time)
            a5 = m5_atr.asof(ts)
            if any(pd.isna(x) for x in (e20, e50, e50_prev, h_e50, a5)) or float(a5) <= 0:
                continue

            slope = float(e50) - float(e50_prev)
            close = float(row["close"])
            zone_lo = min(float(e20), float(e50))
            zone_hi = max(float(e20), float(e50))

            # Pullback into zone then resume: close was near zone and now closes back with trend
            touched = float(row["low"]) <= zone_hi and float(row["high"]) >= zone_lo
            if not touched:
                continue

            direction = None
            if slope > 0 and close > float(h_e50) and close >= zone_hi:
                direction = "long"
            elif slope < 0 and close < float(h_e50) and close <= zone_lo:
                direction = "short"
            else:
                continue

            filters = ["trend_m15_h1"]
            if preset.use_m15_ema50_slope_filter:
                filters.append("m15_ema50_slope")

            # Stop beyond pullback swing, capped by ATR
            lookback = m5.loc[(m5.index >= ts - pd.Timedelta(minutes=30)) & (m5.index <= ts)]
            if direction == "long":
                swing = float(lookback["low"].min())
                dist_swing = close - swing
                dist_cap = preset.max_stop_atr * float(a5)
                stop_dist = min(max(dist_swing, 0.5 * float(a5)), dist_cap)
                if stop_dist <= 0:
                    continue
                sl = close - stop_dist
                tp = close + preset.target_r * stop_dist
            else:
                swing = float(lookback["high"].max())
                dist_swing = swing - close
                dist_cap = preset.max_stop_atr * float(a5)
                stop_dist = min(max(dist_swing, 0.5 * float(a5)), dist_cap)
                if stop_dist <= 0:
                    continue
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
