"""Old vs new exit/entry lookup must produce identical trades."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xauusd_research.config import COST_SCENARIOS, load_instrument_spec
from xauusd_research.costs import (
    apply_exit_price,
    expanding_typical_spread,
    fill_costs,
    pnl_usd,
    short_ask_ohlc,
    typical_spread_at,
)
from xauusd_research.engine.backtest import _OpenPos, _simulate_exit
from xauusd_research.news import NewsCalendar
from xauusd_research.strategies.base import Signal


def _legacy_simulate_exit(m1, pos, *, typical_series, spec, scenario, news):
    """Frozen copy of the pre-speedup exit walk."""
    direction = pos.signal.direction
    bars = m1.loc[m1.index >= pos.entry_time]
    exit_time = pos.entry_time
    exit_bid = pos.entry
    exit_reason = "session_end"
    is_stop = False
    exit_spread = pos.spread_at_entry

    for ts, row in bars.iterrows():
        bid_o = float(row["open"])
        bid_h = float(row["high"])
        bid_l = float(row["low"])
        spread = float(row["spread"]) * scenario.spread_mult

        if ts >= pos.session_end:
            exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "session_end", False, spread
            break

        if direction == "long":
            if bid_o <= pos.sl:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "SL", True, spread
                break
            if bid_o >= pos.tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "TP", False, spread
                break
            hit_sl = bid_l <= pos.sl
            hit_tp = bid_h >= pos.tp
            if hit_sl and hit_tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.sl, "SL", True, spread
                break
            if hit_sl:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.sl, "SL", True, spread
                break
            if hit_tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.tp, "TP", False, spread
                break
        else:
            ask_o, ask_h, ask_l, _ = short_ask_ohlc(bid_o, bid_h, bid_l, float(row["close"]), spread)
            if ask_o >= pos.sl:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "SL", True, spread
                break
            if ask_o <= pos.tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, bid_o, "TP", False, spread
                break
            hit_sl = ask_h >= pos.sl
            hit_tp = ask_l <= pos.tp
            if hit_sl and hit_tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.sl - spread, "SL", True, spread
                break
            if hit_sl:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.sl - spread, "SL", True, spread
                break
            if hit_tp:
                exit_time, exit_bid, exit_reason, is_stop, exit_spread = ts, pos.tp - spread, "TP", False, spread
                break
    else:
        last_ts = bars.index[-1] if len(bars) else pos.entry_time
        exit_time = last_ts
        exit_bid = float(bars.iloc[-1]["close"]) if len(bars) else pos.entry
        exit_spread = float(bars.iloc[-1]["spread"]) * scenario.spread_mult if len(bars) else pos.spread_at_entry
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
    return {
        "exit_time": exit_time,
        "exit_price": fill,
        "exit_reason": exit_reason,
        "r_net": pnl / risk,
        "exit_bid": exit_bid,
    }


def _random_m1(seed: int = 7, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-03-04 08:00", periods=n, freq="min", tz="UTC")
    close = 2000 + np.cumsum(rng.normal(0, 0.35, size=n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0.05, 0.8, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.05, 0.8, size=n)
    spread = rng.uniform(0.15, 0.45, size=n)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(10, 100, size=n).astype(float),
            "spread": spread,
        },
        index=idx,
    )


def _pos(direction, entry_time, entry, sl, tp, session_end) -> _OpenPos:
    sig = Signal("london", direction, entry_time, entry, sl, tp, abs(entry - sl))
    return _OpenPos(
        signal=sig,
        entry_time=entry_time,
        entry=entry,
        sl=sl,
        tp=tp,
        lots=0.1,
        risk_usd=50.0,
        risk_usd_nominal=50.0,
        spread_at_entry=0.25,
        slippage=0.1,
        stop_distance=abs(entry - sl),
        entry_commission=0.0,
        session_end=session_end,
    )


def _assert_same(old: dict, new) -> None:
    assert old["exit_time"] == new.exit_time
    assert old["exit_reason"] == new.exit_reason
    assert abs(old["exit_price"] - new.exit_price) < 1e-12
    assert abs(old["r_net"] - new.r_net) < 1e-12


def test_old_and_new_exits_match_on_random_m1(repo_paths):
    spec = load_instrument_spec()
    news = NewsCalendar([])
    scenario = COST_SCENARIOS[0]
    m1 = _random_m1()
    typical = expanding_typical_spread(m1)

    cases = []
    # Long TP: wide path up is not guaranteed, so force levels from entry bar
    t_entry = m1.index[40]
    px = float(m1.loc[t_entry, "open"])
    cases.append(_pos("long", t_entry, px, px - 0.4, px + 0.4, m1.index[120]))
    cases.append(_pos("long", t_entry, px, px - 8.0, px + 8.0, m1.index[90]))  # likely session_end
    cases.append(_pos("short", t_entry, px, px + 0.4, px - 0.4, m1.index[120]))
    cases.append(_pos("short", t_entry, px, px + 8.0, px - 8.0, m1.index[90]))
    # session_end before entry: first walked bar is already past cutoff
    cases.append(_pos("long", m1.index[80], px, px - 2.0, px + 2.0, m1.index[50]))
    cases.append(_pos("short", m1.index[80], px, px + 2.0, px - 2.0, m1.index[50]))

    reasons = set()
    for pos in cases:
        old = _legacy_simulate_exit(
            m1, pos, typical_series=typical, spec=spec, scenario=scenario, news=news
        )
        new = _simulate_exit(
            m1, pos, typical_series=typical, spec=spec, scenario=scenario, news=news
        )
        _assert_same(old, new)
        reasons.add(new.exit_reason)

    # Random extra paths so TP/SL/session_end all appear across seeds
    rng = np.random.default_rng(11)
    for seed in range(8):
        m1s = _random_m1(seed=seed, n=250)
        typ = expanding_typical_spread(m1s)
        for _ in range(12):
            i = int(rng.integers(5, 180))
            entry_time = m1s.index[i]
            px = float(m1s.iloc[i]["open"])
            direction = "long" if rng.random() < 0.5 else "short"
            width = float(rng.uniform(0.2, 3.0))
            if direction == "long":
                sl, tp = px - width, px + width
            else:
                sl, tp = px + width, px - width
            end_i = int(rng.integers(0, 240))
            session_end = m1s.index[end_i]
            pos = _pos(direction, entry_time, px, sl, tp, session_end)
            old = _legacy_simulate_exit(
                m1s, pos, typical_series=typ, spec=spec, scenario=scenario, news=news
            )
            new = _simulate_exit(
                m1s, pos, typical_series=typ, spec=spec, scenario=scenario, news=news
            )
            _assert_same(old, new)
            reasons.add(new.exit_reason)

    assert "SL" in reasons
    assert "TP" in reasons
    assert "session_end" in reasons


def test_searchsorted_matches_boolean_mask_entry(repo_paths):
    m1 = _random_m1(seed=3, n=80)
    for signal_close in list(m1.index[::7]) + [m1.index[-1] + pd.Timedelta(minutes=5)]:
        future = m1.index[m1.index >= signal_close]
        idx = int(m1.index.searchsorted(signal_close, side="left"))
        if len(future) == 0:
            assert idx >= len(m1.index)
        else:
            assert m1.index[idx] == future[0]
