from __future__ import annotations

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, load_instrument_spec
from xauusd_research.engine.backtest import _OpenPos, _simulate_exit
from xauusd_research.news import NewsCalendar, NewsEvent
from xauusd_research.strategies.base import Signal


def _bar(ts, o, h, l, c, spread=0.2):
    return pd.DataFrame(
        {"open": [o], "high": [h], "low": [l], "close": [c], "tick_volume": [10], "spread": [spread]},
        index=pd.DatetimeIndex([ts], tz="UTC"),
    )


def test_sl_first_when_both_in_bar(repo_paths):
    spec = load_instrument_spec()
    news = NewsCalendar([])
    t0 = pd.Timestamp("2024-01-02 10:00", tz="UTC")
    t1 = pd.Timestamp("2024-01-02 10:01", tz="UTC")
    m1 = pd.concat(
        [
            _bar(t0, 2000, 2000.1, 1999.9, 2000.0),
            _bar(t1, 2000, 2010, 1990, 2005),  # both SL and TP reachable
        ]
    )
    sig = Signal("london", "long", t0, 2000, 1995, 2005, 5.0)
    pos = _OpenPos(
        signal=sig,
        entry_time=t0,
        entry=2000.0,
        sl=1995.0,
        tp=2005.0,
        lots=0.1,
        risk_usd=50.0,
        risk_usd_nominal=50.0,
        spread_at_entry=0.2,
        slippage=0.1,
        stop_distance=5.0,
        entry_commission=0.0,
        session_end=t1 + pd.Timedelta(hours=1),
    )
    trade = _simulate_exit(m1, pos, typical=0.2, spec=spec, scenario=COST_SCENARIOS[0], news=news)
    assert trade.exit_reason == "SL"


def test_session_end_exits_at_open_before_path(repo_paths):
    spec = load_instrument_spec()
    news = NewsCalendar([])
    t0 = pd.Timestamp("2024-01-02 10:00", tz="UTC")
    t_end = pd.Timestamp("2024-01-02 14:00", tz="UTC")
    m1 = pd.concat(
        [
            _bar(t0, 2000, 2001, 1999, 2000),
            # At session end: open is fine, but low would hit SL if path were evaluated
            _bar(t_end, 2000, 2001, 1990, 1991),
        ]
    )
    sig = Signal("london", "long", t0, 2000, 1995, 2010, 5.0)
    pos = _OpenPos(
        signal=sig,
        entry_time=t0,
        entry=2000.0,
        sl=1995.0,
        tp=2010.0,
        lots=0.1,
        risk_usd=50.0,
        risk_usd_nominal=50.0,
        spread_at_entry=0.2,
        slippage=0.1,
        stop_distance=5.0,
        entry_commission=0.0,
        session_end=t_end,
    )
    trade = _simulate_exit(m1, pos, typical=0.2, spec=spec, scenario=COST_SCENARIOS[0], news=news)
    assert trade.exit_reason == "session_end"
    assert trade.exit_time == t_end


def test_gap_through_stop_fills_at_gap(repo_paths):
    spec = load_instrument_spec()
    news = NewsCalendar([])
    t0 = pd.Timestamp("2024-01-02 10:00", tz="UTC")
    t1 = pd.Timestamp("2024-01-02 10:01", tz="UTC")
    m1 = pd.concat(
        [
            _bar(t0, 2000, 2001, 1999, 2000),
            _bar(t1, 1980, 1985, 1975, 1982),  # gap below SL 1995
        ]
    )
    sig = Signal("london", "long", t0, 2000, 1995, 2010, 5.0)
    pos = _OpenPos(
        signal=sig,
        entry_time=t0,
        entry=2000.0,
        sl=1995.0,
        tp=2010.0,
        lots=0.1,
        risk_usd=50.0,
        risk_usd_nominal=50.0,
        spread_at_entry=0.2,
        slippage=0.1,
        stop_distance=5.0,
        entry_commission=0.0,
        session_end=t1 + pd.Timedelta(hours=1),
    )
    trade = _simulate_exit(m1, pos, typical=0.2, spec=spec, scenario=COST_SCENARIOS[0], news=news)
    assert trade.exit_reason == "SL"
    # Gap fill at open (before exit slippage adjustment) — price should be near 1980 not 1995
    assert trade.exit_price < 1990
