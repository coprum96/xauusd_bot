"""V2 fills: absolute stops/targets, exact next-M1 open, scenario-effective spread guards."""

from __future__ import annotations

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, CostScenario, InstrumentSpec, ResearchDefaults, load_instrument_spec
from xauusd_research.costs import (
    apply_entry_price,
    expanding_typical_spread,
    fill_costs,
    typical_spread_at,
)
from xauusd_research.engine.backtest import _OpenPos, _simulate_exit
from xauusd_research.models import BacktestResult, SkipRecord, Trade
from xauusd_research.news import NewsCalendar, load_news_calendar
from xauusd_research.research_v2.bars import complete_closed_m5
from xauusd_research.research_v2.signals import V2Preset, V2Setup, generate_setups
from xauusd_research.sessions import is_friday_late_israel
from xauusd_research.sizing import compute_lots
from xauusd_research.strategies.base import Signal


def _skip(result: BacktestResult, setup: V2Setup | None, preset: str, ts: pd.Timestamp, reason: str, session: str = "") -> None:
    result.skips.append(SkipRecord(preset, session or (setup.session if setup else ""), ts, reason))


def run_v2_backtest(
    m1: pd.DataFrame,
    preset: V2Preset,
    *,
    scenario: CostScenario | None = None,
    spec: InstrumentSpec | None = None,
    news: NewsCalendar | None = None,
    train_end: pd.Timestamp | None = None,
    validation_end: pd.Timestamp | None = None,
) -> BacktestResult:
    defaults = ResearchDefaults()
    scenario = scenario or COST_SCENARIOS[0]
    spec = spec or load_instrument_spec()
    if news is None:
        if m1.empty:
            news = NewsCalendar(events=[])
        else:
            news = load_news_calendar(data_start=m1.index[0], data_end=m1.index[-1])

    result = BacktestResult()
    if m1.empty:
        return result

    m5 = complete_closed_m5(m1)
    built = generate_setups(m5, preset, train_end=train_end)
    result.signals_seen = len(built.setups)
    for name, ts, reason in built.skips:
        result.skips.append(SkipRecord(name, preset.name, ts, reason))

    typical_series = expanding_typical_spread(m1)
    spread_frac = defaults.spread_fraction_of_stop
    day_r: dict[str, float] = {}
    loss_streak = 0
    blocked_until: pd.Timestamp | None = None
    position_busy_until: pd.Timestamp | None = None
    used_dates: set[str] = set()

    for setup in built.setups:
        if setup.local_date in used_dates:
            _skip(result, setup, preset.name, setup.signal_time, "one_attempt_per_local_date")
            continue
        used_dates.add(setup.local_date)

        if blocked_until is not None and setup.confirm_close < blocked_until:
            _skip(result, setup, preset.name, setup.signal_time, "post_loss_streak_block")
            continue

        day_key = str(setup.confirm_close.tz_convert("Asia/Jerusalem").date())
        if day_r.get(day_key, 0.0) <= -defaults.daily_loss_cap_r:
            _skip(result, setup, preset.name, setup.signal_time, "daily_loss_cap")
            continue

        if defaults.avoid_friday_late and is_friday_late_israel(setup.confirm_close):
            _skip(result, setup, preset.name, setup.signal_time, "friday_late")
            continue

        if news.blackout(setup.confirm_close):
            _skip(result, setup, preset.name, setup.signal_time, "news_blackout")
            continue

        entry_time = setup.confirm_close
        if entry_time not in m1.index:
            _skip(result, setup, preset.name, setup.signal_time, "no_exact_next_m1")
            continue

        fill_local = entry_time.tz_convert(setup.timezone)
        signal_local_date = setup.signal_time.tz_convert(setup.timezone).date()
        if fill_local.date() != signal_local_date:
            _skip(result, setup, preset.name, setup.signal_time, "next_day_fill")
            continue
        if entry_time >= setup.cutoff_utc:
            _skip(result, setup, preset.name, setup.signal_time, "entry_cutoff")
            continue
        if fill_local.hour > setup.cutoff_utc.tz_convert(setup.timezone).hour or (
            fill_local.hour == setup.cutoff_utc.tz_convert(setup.timezone).hour
            and fill_local.minute >= setup.cutoff_utc.tz_convert(setup.timezone).minute
            and entry_time >= setup.cutoff_utc
        ):
            _skip(result, setup, preset.name, setup.signal_time, "entry_cutoff")
            continue

        if defaults.avoid_friday_late and is_friday_late_israel(entry_time):
            _skip(result, setup, preset.name, setup.signal_time, "friday_late")
            continue
        if news.blackout(entry_time):
            _skip(result, setup, preset.name, setup.signal_time, "news_blackout")
            continue

        if position_busy_until is not None and entry_time < position_busy_until:
            _skip(result, setup, preset.name, setup.signal_time, "one_position_at_a_time")
            continue

        raw_spread = float(m1.loc[entry_time, "spread"])
        effective_spread = raw_spread * float(scenario.spread_mult)
        typical = typical_spread_at(typical_series, entry_time, fallback=raw_spread)
        effective_typical = typical * float(scenario.spread_mult)

        bid_open = float(m1.loc[entry_time, "open"])
        # Provisional costs for the fill; lot size is recomputed from the actual stop distance.
        provisional = fill_costs(
            spread_at_bar=raw_spread,
            typical=typical,
            lots=spec.volume_min,
            spec=spec,
            scenario=scenario,
            stop_or_news=news.blackout(entry_time),
        )
        entry_px = apply_entry_price(bid_open, setup.direction, provisional)
        sl = float(setup.sl)
        if setup.direction == "long":
            if entry_px <= sl:
                _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_stop")
                continue
            stop_dist = entry_px - sl
        else:
            if entry_px >= sl:
                _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_stop")
                continue
            stop_dist = sl - entry_px

        if stop_dist <= 0:
            _skip(result, setup, preset.name, setup.signal_time, "zero_stop")
            continue
        if stop_dist > setup.max_stop_atr * setup.atr:
            _skip(result, setup, preset.name, setup.signal_time, "stop_distance_gt_2atr")
            continue

        if setup.target_mode == "absolute":
            tp = float(setup.tp)
            if setup.direction == "long":
                if entry_px >= tp:
                    _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_target")
                    continue
                reward = tp - entry_px
            else:
                if entry_px <= tp:
                    _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_target")
                    continue
                reward = entry_px - tp
            if setup.min_rr is not None and (reward / stop_dist) < setup.min_rr:
                _skip(result, setup, preset.name, setup.signal_time, "reward_risk_below_min")
                continue
        else:
            if setup.direction == "long":
                tp = entry_px + setup.target_r * stop_dist
                if tp <= entry_px:
                    _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_target")
                    continue
            else:
                tp = entry_px - setup.target_r * stop_dist
                if tp >= entry_px:
                    _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_target")
                    continue

        if effective_spread > spread_frac * stop_dist:
            result.spread_filter_removed += 1
            _skip(result, setup, preset.name, setup.signal_time, "spread_gt_fraction_of_stop")
            continue
        if stop_dist < defaults.min_stop_vs_typical_spread * max(effective_typical, 1e-12):
            result.spread_filter_removed += 1
            _skip(result, setup, preset.name, setup.signal_time, "stop_too_small_vs_spread")
            continue

        sizing = compute_lots(stop_distance_price=stop_dist, spec=spec)
        if not sizing.allowed:
            _skip(result, setup, preset.name, setup.signal_time, sizing.reason)
            continue

        costs = fill_costs(
            spread_at_bar=raw_spread,
            typical=typical,
            lots=sizing.lots,
            spec=spec,
            scenario=scenario,
            stop_or_news=news.blackout(entry_time),
        )
        entry_px = apply_entry_price(bid_open, setup.direction, costs)
        # Recompute stop distance, R levels, and lots on the actual modeled fill.
        if setup.direction == "long":
            if entry_px <= sl:
                _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_stop")
                continue
            stop_dist = entry_px - sl
        else:
            if entry_px >= sl:
                _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_stop")
                continue
            stop_dist = sl - entry_px
        if stop_dist > setup.max_stop_atr * setup.atr:
            _skip(result, setup, preset.name, setup.signal_time, "stop_distance_gt_2atr")
            continue
        if setup.target_mode == "absolute":
            tp = float(setup.tp)
            if setup.direction == "long" and entry_px >= tp:
                _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_target")
                continue
            if setup.direction == "short" and entry_px <= tp:
                _skip(result, setup, preset.name, setup.signal_time, "fill_wrong_side_of_target")
                continue
            reward = (tp - entry_px) if setup.direction == "long" else (entry_px - tp)
            if setup.min_rr is not None and stop_dist > 0 and (reward / stop_dist) < setup.min_rr:
                _skip(result, setup, preset.name, setup.signal_time, "reward_risk_below_min")
                continue
        else:
            tp = entry_px + setup.target_r * stop_dist if setup.direction == "long" else entry_px - setup.target_r * stop_dist

        sizing = compute_lots(stop_distance_price=stop_dist, spec=spec)
        if not sizing.allowed:
            _skip(result, setup, preset.name, setup.signal_time, sizing.reason)
            continue
        costs = fill_costs(
            spread_at_bar=raw_spread,
            typical=typical,
            lots=sizing.lots,
            spec=spec,
            scenario=scenario,
            stop_or_news=news.blackout(entry_time),
        )
        entry_px = apply_entry_price(bid_open, setup.direction, costs)
        if setup.direction == "long":
            stop_dist = entry_px - sl
        else:
            stop_dist = sl - entry_px
        if setup.target_mode != "absolute":
            tp = entry_px + setup.target_r * stop_dist if setup.direction == "long" else entry_px - setup.target_r * stop_dist

        carry = setup.flatten_utc
        exit_frame = m1
        segment_end = None
        if train_end is not None and entry_time < train_end:
            segment_end = train_end
        elif validation_end is not None and entry_time < validation_end:
            segment_end = validation_end
        if segment_end is not None:
            exit_frame = m1.loc[m1.index < segment_end]
            if exit_frame.empty or entry_time not in exit_frame.index:
                _skip(result, setup, preset.name, setup.signal_time, "segment_end")
                continue
            if carry >= segment_end:
                carry = exit_frame.index[-1]
        if validation_end is not None and entry_time >= validation_end:
            _skip(result, setup, preset.name, setup.signal_time, "segment_end")
            continue

        signal = Signal(
            session=setup.session,
            direction=setup.direction,  # type: ignore[arg-type]
            signal_time=setup.signal_time,
            entry_level_hint=entry_px,
            sl=sl,
            tp=tp,
            stop_distance=stop_dist,
            filters_hit="absolute_levels",
        )
        pos = _OpenPos(
            signal=signal,
            entry_time=entry_time,
            entry=entry_px,
            sl=sl,
            tp=tp,
            lots=sizing.lots,
            risk_usd=sizing.risk_usd_actual,
            risk_usd_nominal=sizing.risk_usd_nominal,
            spread_at_entry=raw_spread,
            slippage=costs.slippage_price,
            stop_distance=stop_dist,
            entry_commission=costs.commission_usd,
            session_end=carry,
        )
        trade = _simulate_exit(
            exit_frame, pos, typical_series=typical_series, spec=spec, scenario=scenario, news=news
        )
        if segment_end is not None and trade.exit_time >= segment_end:
            _skip(result, setup, preset.name, setup.signal_time, "segment_end")
            continue
        if train_end is not None and trade.entry_time < train_end and trade.exit_time >= train_end:
            _skip(result, setup, preset.name, setup.signal_time, "segment_end")
            continue
        trade = Trade(**{**trade.__dict__, "preset": preset.name, "sl": sl, "tp": tp, "stop_distance": stop_dist})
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
