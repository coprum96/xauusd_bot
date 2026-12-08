"""Range breakout: pre-session range, enter on closed M5 beyond range + ATR buffer."""

from __future__ import annotations

import pandas as pd

from xauusd_research.features import closed_htf_asof
from xauusd_research.indicators import atr, ema
from xauusd_research.sessions import SESSIONS, session_windows_utc, trading_days
from xauusd_research.strategies.base import Preset, Signal
from xauusd_research.timeutils import timeframe_delta


def generate_range_breakout_signals(
    m5: pd.DataFrame,
    m15: pd.DataFrame,
    preset: Preset,
) -> list[Signal]:
    if preset.family != "range_breakout":
        raise ValueError("preset family must be range_breakout")
    session = SESSIONS[preset.session]
    m5_atr = atr(m5, 14)
    m15_atr = atr(m15, 14)
    m15_ema50 = ema(m15["close"], 50)
    signals: list[Signal] = []
    bar_delta = timeframe_delta("M5")

    for day in trading_days(m5.index):
        try:
            range_start, range_end, entry_start, entry_end = session_windows_utc(
                day, session, use_alt=preset.use_alt_window
            )
        except Exception:
            continue

        range_bars = m5.loc[(m5.index >= range_start) & (m5.index < range_end)]
        if range_bars.empty:
            continue
        hi = float(range_bars["high"].max())
        lo = float(range_bars["low"].min())

        fired_long = False
        fired_short = False
        entry_bars = m5.loc[(m5.index >= entry_start) & (m5.index < entry_end)]
        for ts, row in entry_bars.iterrows():
            decision_time = ts + bar_delta
            if decision_time > entry_end:
                continue

            a5 = m5_atr.asof(ts)
            a15 = closed_htf_asof(m15_atr, "M15", decision_time)
            if pd.isna(a15) or pd.isna(a5) or a15 <= 0 or a5 <= 0:
                continue
            buffer = preset.buffer_atr_k * float(a15)

            direction = None
            if float(row["close"]) > hi + buffer:
                direction = "long"
            elif float(row["close"]) < lo - buffer:
                direction = "short"
            else:
                continue

            # First valid signal per range per direction unless re-entry after stop is explicit
            if direction == "long" and fired_long and not preset.allow_breakout_reentry_after_stop:
                continue
            if direction == "short" and fired_short and not preset.allow_breakout_reentry_after_stop:
                continue

            filters: list[str] = []
            if preset.allow_breakout_reentry_after_stop:
                filters.append("allow_breakout_reentry_after_stop")
            if (direction == "long" and fired_long) or (direction == "short" and fired_short):
                filters.append("reentry_after_prior_signal")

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

            close = float(row["close"])
            if direction == "long":
                dist_opp = close - lo
                dist_atr = preset.stop_atr_mult * float(a5)
                stop_dist = min(dist_opp, dist_atr, preset.max_stop_atr * float(a5))
                if stop_dist <= 0:
                    continue
                sl = close - stop_dist
                tp = close + preset.target_r * stop_dist
                fired_long = True
            else:
                dist_opp = hi - close
                dist_atr = preset.stop_atr_mult * float(a5)
                stop_dist = min(dist_opp, dist_atr, preset.max_stop_atr * float(a5))
                if stop_dist <= 0:
                    continue
                sl = close + stop_dist
                tp = close - preset.target_r * stop_dist
                fired_short = True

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
