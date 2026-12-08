from __future__ import annotations

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, load_instrument_spec
from xauusd_research.costs import (
    apply_entry_price,
    apply_exit_price,
    expanding_typical_spread,
    fill_costs,
    pnl_usd,
)


def test_position_sizing_and_lot_rounding(repo_paths):
    from xauusd_research.sizing import compute_lots

    spec = load_instrument_spec()
    res = compute_lots(stop_distance_price=5.0, spec=spec, balance=50_000, risk_pct=0.5)
    assert res.allowed
    assert abs(res.lots - 0.50) < 1e-9
    huge = compute_lots(stop_distance_price=10_000.0, spec=spec, balance=50_000, risk_pct=0.5)
    assert not huge.allowed
    assert "stop too small" in huge.reason


def test_bid_ask_long_and_short(repo_paths):
    spec = load_instrument_spec()
    costs = fill_costs(
        spread_at_bar=0.40, typical=0.30, lots=0.1, spec=spec, scenario=COST_SCENARIOS[0]
    )
    # Long enters ask = bid + spread + slip
    long_entry = apply_entry_price(2000.0, "long", costs)
    assert long_entry > 2000.0 + 0.40
    # Short enters bid - slip
    short_entry = apply_entry_price(2000.0, "short", costs)
    assert short_entry < 2000.0

    # Long exit at bid — no second spread charge
    long_exit = apply_exit_price(1995.0, "long", costs, is_stop=True)
    assert long_exit < 1995.0  # stop slippage only
    assert long_exit > 1995.0 - costs.spread_price - 1  # not bid - spread - full friction stack

    # Short exit at ask = bid + spread + slip
    short_exit = apply_exit_price(2005.0, "short", costs, is_stop=True)
    assert short_exit > 2005.0 + 0.40

    stress = fill_costs(
        spread_at_bar=0.40, typical=0.30, lots=0.1, spec=spec, scenario=COST_SCENARIOS[1]
    )
    assert stress.spread_price == 2 * costs.spread_price

    pnl = pnl_usd(
        direction="long",
        entry=2000.0,
        exit_price=2010.0,
        lots=0.1,
        contract_size=100.0,
        entry_commission=0.0,
        exit_commission=0.0,
    )
    assert abs(pnl - 100.0) < 1e-6


def test_expanding_typical_spread_no_lookahead(repo_paths):
    idx = pd.date_range("2024-01-01", periods=5, freq="min", tz="UTC")
    m1 = pd.DataFrame({"spread": [0.1, 0.5, 0.3, 0.9, 0.2]}, index=idx)
    series = expanding_typical_spread(m1)
    # First bar has no past → NaN after shift
    assert pd.isna(series.iloc[0])
    # At bar 1, only bar 0 is visible → 0.1
    assert series.iloc[1] == 0.1
    # At bar 2, median(0.1, 0.5)=0.3
    assert abs(series.iloc[2] - 0.3) < 1e-12
    # Mutating a future bar must not change earlier values
    snap = series.iloc[2]
    m1.iloc[4, 0] = 99.0
    series2 = expanding_typical_spread(m1)
    assert series2.iloc[2] == snap
