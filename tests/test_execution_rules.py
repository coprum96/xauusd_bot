from __future__ import annotations

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, load_instrument_spec
from xauusd_research.costs import expanding_typical_spread
from xauusd_research.engine.backtest import _OpenPos, _simulate_exit
from xauusd_research.news import NewsCalendar
from xauusd_research.strategies.base import Signal


def _bar(ts, o, h, l, c, spread=0.2):
    return pd.DataFrame(
        {"open": [o], "high": [h], "low": [l], "close": [c], "tick_volume": [10], "spread": [spread]},
        index=pd.DatetimeIndex([ts], tz="UTC"),
    )


def _pos(sig, t0, entry, sl, tp, session_end):
    return _OpenPos(
        signal=sig,
        entry_time=t0,
        entry=entry,
        sl=sl,
        tp=tp,
        lots=0.1,
        risk_usd=50.0,
        risk_usd_nominal=50.0,
        spread_at_entry=0.2,
        slippage=0.1,
        stop_distance=abs(entry - sl),
        entry_commission=0.0,
        session_end=session_end,
    )


def test_sl_first_when_both_in_bar_long(repo_paths):
    spec = load_instrument_spec()
    news = NewsCalendar([])
    t0 = pd.Timestamp("2024-01-02 10:00", tz="UTC")
    t1 = pd.Timestamp("2024-01-02 10:01", tz="UTC")
    m1 = pd.concat([_bar(t0, 2000, 2000.1, 1999.9, 2000.0), _bar(t1, 2000, 2010, 1990, 2005)])
    typical = expanding_typical_spread(m1)
    sig = Signal("london", "long", t0, 2000, 1995, 2005, 5.0)
    trade = _simulate_exit(
        m1,
        _pos(sig, t0, 2000.0, 1995.0, 2005.0, t1 + pd.Timedelta(hours=1)),
        typical_series=typical,
        spec=spec,
        scenario=COST_SCENARIOS[0],
        news=news,
    )
    assert trade.exit_reason == "SL"


def test_short_sl_checked_against_ask(repo_paths):
    """Bid high=2004 with spread 1.0 → ask high=2005 hits short SL at 2005."""
    spec = load_instrument_spec()
    news = NewsCalendar([])
    t0 = pd.Timestamp("2024-01-02 10:00", tz="UTC")
    t1 = pd.Timestamp("2024-01-02 10:01", tz="UTC")
    m1 = pd.concat(
        [
            _bar(t0, 2000, 2000.1, 1999.9, 2000.0, spread=1.0),
            _bar(t1, 2000, 2004, 1998, 2001, spread=1.0),  # ask high = 2005
        ]
    )
    typical = expanding_typical_spread(m1)
    sig = Signal("london", "short", t0, 2000, 2005, 1990, 5.0)
    trade = _simulate_exit(
        m1,
        _pos(sig, t0, 2000.0, 2005.0, 1990.0, t1 + pd.Timedelta(hours=1)),
        typical_series=typical,
        spec=spec,
        scenario=COST_SCENARIOS[0],
        news=news,
    )
    assert trade.exit_reason == "SL"
    # Exit fill is ask (worse than bid)
    assert trade.exit_price >= 2005.0


def test_stressed_short_exit_applies_spread_once(repo_paths):
    """2x spread: ask uses spread once, and the short exit fill adds that same spread once."""
    spec = load_instrument_spec()
    news = NewsCalendar([])
    t0 = pd.Timestamp("2024-01-02 10:00", tz="UTC")
    t1 = pd.Timestamp("2024-01-02 10:01", tz="UTC")
    m1 = pd.concat(
        [
            _bar(t0, 2000, 2000.1, 1999.9, 2000.0, spread=1.0),
            _bar(t1, 2000, 2004, 1998, 2001, spread=1.0),
        ]
    )
    typical = expanding_typical_spread(m1)
    sig = Signal("london", "short", t0, 2000, 2005, 1990, 5.0)
    trade = _simulate_exit(
        m1,
        _pos(sig, t0, 2000.0, 2005.0, 1990.0, t1 + pd.Timedelta(hours=1)),
        typical_series=typical,
        spec=spec,
        scenario=COST_SCENARIOS[1],
        news=news,
    )
    # spread_mult=2, path spread=2.0, exit bid = SL - path spread = 2003.0
    # typical at the exit is the prior bar spread 1.0; stop slippage = 2.0
    # fill = 2003.0 + (1.0 * 2) + 2.0 = 2007.0
    assert trade.exit_reason == "SL"
    assert trade.exit_price == 2007.0


def test_session_end_exits_at_open_before_path(repo_paths):
    spec = load_instrument_spec()
    news = NewsCalendar([])
    t0 = pd.Timestamp("2024-01-02 10:00", tz="UTC")
    t_end = pd.Timestamp("2024-01-02 14:00", tz="UTC")
    m1 = pd.concat(
        [
            _bar(t0, 2000, 2001, 1999, 2000),
            _bar(t_end, 2000, 2001, 1990, 1991),
        ]
    )
    typical = expanding_typical_spread(m1)
    sig = Signal("london", "long", t0, 2000, 1995, 2010, 5.0)
    trade = _simulate_exit(
        m1,
        _pos(sig, t0, 2000.0, 1995.0, 2010.0, t_end),
        typical_series=typical,
        spec=spec,
        scenario=COST_SCENARIOS[0],
        news=news,
    )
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
            _bar(t1, 1980, 1985, 1975, 1982),
        ]
    )
    typical = expanding_typical_spread(m1)
    sig = Signal("london", "long", t0, 2000, 1995, 2010, 5.0)
    trade = _simulate_exit(
        m1,
        _pos(sig, t0, 2000.0, 1995.0, 2010.0, t1 + pd.Timedelta(hours=1)),
        typical_series=typical,
        spec=spec,
        scenario=COST_SCENARIOS[0],
        news=news,
    )
    assert trade.exit_reason == "SL"
    assert trade.exit_price < 1990
