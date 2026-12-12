"""Backtest engine: next-bar open fills, SL-first, gap-through, session force-close."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, CostScenario, InstrumentSpec, ResearchDefaults, load_instrument_spec
from xauusd_research.costs import (
    apply_entry_price,
    apply_exit_price,
    expanding_typical_spread,
    fill_costs,
    pnl_usd,
    short_ask_ohlc,
    typical_spread_at,
)
from xauusd_research.data.resample import resample_ohlcv
from xauusd_research.models import BacktestResult, SkipRecord, Trade
from xauusd_research.news import NewsCalendar, load_news_calendar
from xauusd_research.sessions import (
    SESSIONS,
    is_friday_late_israel,
    minutes_after_entry_open,
    session_windows_utc,
)
from xauusd_research.sizing import compute_lots
from xauusd_research.strategies.base import Preset, Signal
from xauusd_research.strategies.momentum import generate_momentum_signals
from xauusd_research.strategies.range_breakout import generate_range_breakout_signals
from xauusd_research.strategies.trend_pullback import generate_trend_pullback_signals
from xauusd_research.timeutils import timeframe_delta


@dataclass
class _OpenPos:
    signal: Signal
    entry_time: pd.Timestamp
    entry: float
    sl: float
    tp: float
    lots: float
    risk_usd: float
    risk_usd_nominal: float
    spread_at_entry: float
    slippage: float
    stop_distance: float
    entry_commission: float
    session_end: pd.Timestamp


def generate_signals(preset: Preset, m5: pd.DataFrame, m15: pd.DataFrame, h1: pd.DataFrame) -> list[Signal]:
    if preset.family == "range_breakout":
        return generate_range_breakout_signals(m5, m15, preset)
    if preset.family == "trend_pullback":
        return generate_trend_pullback_signals(m5, m15, h1, preset)
    if preset.family == "momentum":
        return generate_momentum_signals(m5, m15, h1, preset)
    raise ValueError(f"unknown family {preset.family}")


def _bars_until_session_end(m1: pd.DataFrame, entry_time: pd.Timestamp, session_end: pd.Timestamp) -> pd.DataFrame:
    """Bars from entry_time inclusive through the first bar >= session_end (the old break point)."""
    start = int(m1.index.searchsorted(entry_time, side="left"))
    n = len(m1.index)
    if start >= n:
        return m1.iloc[0:0]
    end = int(m1.index.searchsorted(session_end, side="left"))
    if end < start:
        # session_end is before entry: the first walked bar is already past the cutoff
        return m1.iloc[start : start + 1]
    if end < n:
        return m1.iloc[start : end + 1]
    return m1.iloc[start:]


def _simulate_exit(
    m1: pd.DataFrame,
    pos: _OpenPos,
    *,
    typical_series: pd.Series,
    spec: InstrumentSpec,
    scenario: CostScenario,
    news: NewsCalendar,
) -> Trade:
    direction = pos.signal.direction
    bars = _bars_until_session_end(m1, pos.entry_time, pos.session_end)
    exit_time = pos.entry_time
    exit_bid = pos.entry
    exit_reason = "session_end"
    is_stop = False
    exit_spread = pos.spread_at_entry

    opens = bars["open"].to_numpy()
    highs = bars["high"].to_numpy()
    lows = bars["low"].to_numpy()
    closes = bars["close"].to_numpy()
    spreads = bars["spread"].to_numpy()
    index = bars.index

    for i in range(len(bars)):
        ts = index[i]
        bid_o = float(opens[i])
        bid_h = float(highs[i])
        bid_l = float(lows[i])
        raw_spread = float(spreads[i])
        spread = raw_spread * scenario.spread_mult

        if ts >= pos.session_end:
            exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "session_end", False, raw_spread
            break

        if direction == "long":
            if bid_o <= pos.sl:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "SL", True, raw_spread
                break
            if bid_o >= pos.tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "TP", False, raw_spread
                break
            hit_sl = bid_l <= pos.sl
            hit_tp = bid_h >= pos.tp
            if hit_sl and hit_tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.sl, "SL", True, raw_spread
                break
            if hit_sl:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.sl, "SL", True, raw_spread
                break
            if hit_tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.tp, "TP", False, raw_spread
                break
        else:
            ask_o, ask_h, ask_l, _ = short_ask_ohlc(bid_o, bid_h, bid_l, float(closes[i]), spread)
            if ask_o >= pos.sl:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "SL", True, raw_spread
                break
            if ask_o <= pos.tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "TP", False, raw_spread
                break
            hit_sl = ask_h >= pos.sl
            hit_tp = ask_l <= pos.tp
            if hit_sl and hit_tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.sl - spread, "SL", True, raw_spread
                break
            if hit_sl:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.sl - spread, "SL", True, raw_spread
                break
            if hit_tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.tp - spread, "TP", False, raw_spread
                break
    else:
        last_ts = bars.index[-1] if len(bars) else pos.entry_time
        exit_time = last_ts
        exit_bid = float(bars.iloc[-1]["close"]) if len(bars) else pos.entry
        exit_spread = float(bars.iloc[-1]["spread"]) if len(bars) else pos.spread_at_entry
        exit_reason = "session_end"

    typical = typical_spread_at(typical_series, exit_time, fallback=pos.spread_at_entry)
    costs = fill_costs(
        spread_at_bar=exit_spread,
        typical=typical,
        lots=pos.lots,
        spec=spec,
        scenario=scenario,
        stop_or_news=is_stop or news.blackout(exit_time),
    )
    fill = apply_exit_price(exit_bid, direction, costs, is_stop=is_stop)
    exit_commission = float(spec.commission_per_lot_per_side_usd) * pos.lots
    pnl = pnl_usd(
        direction=direction,
        entry=pos.entry,
        exit_price=fill,
        lots=pos.lots,
        contract_size=spec.trade_contract_size,
        entry_commission=pos.entry_commission,
        exit_commission=exit_commission,
    )
    risk = pos.risk_usd if pos.risk_usd > 0 else 1.0

    return Trade(
        preset="",
        session=pos.signal.session,
        direction=direction,
        signal_time=pos.signal.signal_time,
        entry_time=pos.entry_time,
        entry=pos.entry,
        sl=pos.sl,
        tp=pos.tp,
        lots=pos.lots,
        risk_usd=pos.risk_usd,
        risk_usd_nominal=pos.risk_usd_nominal,
        spread_at_entry=pos.spread_at_entry,
        slippage=pos.slippage,
        exit_time=exit_time,
        exit_price=fill,
        exit_reason=exit_reason,  # type: ignore[arg-type]
        r_net=pnl / risk,
        filters_hit=pos.signal.filters_hit,
        stop_distance=pos.stop_distance,
        commission_usd=pos.entry_commission + exit_commission,
    )


def run_backtest(
    m1: pd.DataFrame,
    preset: Preset,
    *,
    scenario: CostScenario | None = None,
    spec: InstrumentSpec | None = None,
    news: NewsCalendar | None = None,
) -> BacktestResult:
    from xauusd_research.progress import note_backtest

    note_backtest()
    defaults = ResearchDefaults()
    scenario = scenario or COST_SCENARIOS[0]
    spec = spec or load_instrument_spec()
    news = news or load_news_calendar(data_start=m1.index[0], data_end=m1.index[-1])

    m5 = resample_ohlcv(m1, "M5")
    m15 = resample_ohlcv(m1, "M15")
    h1 = resample_ohlcv(m1, "H1")
    signals = generate_signals(preset, m5, m15, h1)

    typical_series = expanding_typical_spread(m1)
    spread_frac = (
        preset.spread_fraction_of_stop
        if preset.spread_fraction_of_stop is not None
        else defaults.spread_fraction_of_stop
    )

    result = BacktestResult(signals_seen=len(signals))
    session_trade_count: dict[str, int] = {}
    day_r: dict[str, float] = {}
    loss_streak = 0
    blocked_until: pd.Timestamp | None = None
    position_busy_until: pd.Timestamp | None = None

    session_key = preset.session
    session_def = SESSIONS[session_key]

    for sig in signals:
        day_israel = sig.signal_time.tz_convert("Asia/Jerusalem").normalize()
        try:
            _, _, entry_start, entry_end = session_windows_utc(
                day_israel, session_def, use_alt=preset.use_alt_window
            )
        except Exception:
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "session_window_error"))
            continue

        day_key = str(day_israel.date())
        sess_count_key = f"{day_key}:{sig.session}"

        if blocked_until is not None and sig.signal_time < blocked_until:
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "post_loss_streak_block"))
            continue

        if day_r.get(day_key, 0.0) <= -defaults.daily_loss_cap_r:
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "daily_loss_cap"))
            continue

        if session_trade_count.get(sess_count_key, 0) >= defaults.max_trades_per_session:
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "max_trades_per_session"))
            continue

        if minutes_after_entry_open(sig.signal_time, entry_start) < defaults.avoid_first_minutes_after_open:
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "first_minutes_after_open"))
            continue

        if defaults.avoid_friday_late and is_friday_late_israel(sig.signal_time):
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "friday_late"))
            continue

        if news.blackout(sig.signal_time):
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "news_blackout"))
            continue

        signal_close = sig.signal_time + timeframe_delta("M5")
        idx = int(m1.index.searchsorted(signal_close, side="left"))
        if idx >= len(m1.index):
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "no_next_bar"))
            continue
        entry_time = m1.index[idx]

        if position_busy_until is not None and entry_time < position_busy_until:
            result.skips.append(
                SkipRecord(preset.name, sig.session, sig.signal_time, "one_position_at_a_time")
            )
            continue

        spread_here = float(m1.loc[entry_time, "spread"])
        stop_dist = abs(sig.stop_distance)
        if stop_dist <= 0:
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "zero_stop"))
            continue
        if spread_here > spread_frac * stop_dist:
            result.spread_filter_removed += 1
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "spread_gt_fraction_of_stop"))
            continue

        typical = typical_spread_at(typical_series, entry_time, fallback=spread_here)
        if stop_dist < defaults.min_stop_vs_typical_spread * max(typical, 1e-12):
            result.spread_filter_removed += 1
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, "stop_too_small_vs_spread"))
            continue

        sizing = compute_lots(stop_distance_price=stop_dist, spec=spec)
        if not sizing.allowed:
            result.skips.append(SkipRecord(preset.name, sig.session, sig.signal_time, sizing.reason))
            continue

        costs = fill_costs(
            spread_at_bar=spread_here,
            typical=typical,
            lots=sizing.lots,
            spec=spec,
            scenario=scenario,
            stop_or_news=news.blackout(entry_time),
        )
        bid_open = float(m1.loc[entry_time, "open"])
        entry_px = apply_entry_price(bid_open, sig.direction, costs)
        if sig.direction == "long":
            sl = entry_px - stop_dist
            tp = entry_px + preset.target_r * stop_dist
        else:
            sl = entry_px + stop_dist
            tp = entry_px - preset.target_r * stop_dist

        pos = _OpenPos(
            signal=sig,
            entry_time=entry_time,
            entry=entry_px,
            sl=sl,
            tp=tp,
            lots=sizing.lots,
            risk_usd=sizing.risk_usd_actual,
            risk_usd_nominal=sizing.risk_usd_nominal,
            spread_at_entry=spread_here,
            slippage=costs.slippage_price,
            stop_distance=stop_dist,
            entry_commission=costs.commission_usd,
            session_end=entry_end,
        )
        session_trade_count[sess_count_key] = session_trade_count.get(sess_count_key, 0) + 1

        trade = _simulate_exit(
            m1, pos, typical_series=typical_series, spec=spec, scenario=scenario, news=news
        )
        trade = Trade(**{**trade.__dict__, "preset": preset.name})
        result.trades.append(trade)
        position_busy_until = trade.exit_time

        dkey = str(trade.entry_time.tz_convert("Asia/Jerusalem").date())
        day_r[dkey] = day_r.get(dkey, 0.0) + trade.r_net
        if trade.r_net < 0:
            loss_streak += 1
        else:
            loss_streak = 0
        if loss_streak >= defaults.consecutive_loss_stop:
            blocked_until = trade.exit_time + pd.Timedelta(hours=12)
            loss_streak = 0

    return result
