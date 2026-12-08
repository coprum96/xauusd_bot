from __future__ import annotations

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, load_instrument_spec
from xauusd_research.costs import apply_entry_price, entry_costs, pnl_usd
from xauusd_research.sizing import compute_lots


def test_position_sizing_and_lot_rounding(repo_paths):
    spec = load_instrument_spec()
    # stop 5.0 USD/oz → loss per 1.0 lot = 5 * 100 = 500; risk 0.5% of 50k = 250 → 0.5 lots
    res = compute_lots(stop_distance_price=5.0, spec=spec, balance=50_000, risk_pct=0.5)
    assert res.allowed
    assert abs(res.lots - 0.50) < 1e-9
    assert abs(res.risk_usd_actual - 250.0) < 1e-6

    # Tiny stop → below min lot → skip
    tiny = compute_lots(stop_distance_price=0.01, spec=spec, balance=50_000, risk_pct=0.5)
    # raw lots huge actually for tiny stop — use huge stop instead
    huge = compute_lots(stop_distance_price=10_000.0, spec=spec, balance=50_000, risk_pct=0.5)
    assert not huge.allowed
    assert "stop too small" in huge.reason


def test_cost_model_and_2x_stress(repo_paths):
    spec = load_instrument_spec()
    normal = entry_costs(
        spread_at_bar=0.30, typical=0.25, lots=0.1, spec=spec, scenario=COST_SCENARIOS[0]
    )
    stress = entry_costs(
        spread_at_bar=0.30, typical=0.25, lots=0.1, spec=spec, scenario=COST_SCENARIOS[1]
    )
    extra = entry_costs(
        spread_at_bar=0.30, typical=0.25, lots=0.1, spec=spec, scenario=COST_SCENARIOS[2]
    )
    assert stress.spread_price == 2 * normal.spread_price
    assert extra.extra_slippage_per_oz == 1.0

    long_entry = apply_entry_price(2000.0, "long", normal)
    assert long_entry > 2000.0
    short_entry = apply_entry_price(2000.0, "short", normal)
    assert short_entry < 2000.0

    pnl = pnl_usd(
        direction="long",
        entry=2000.0,
        exit_price=2010.0,
        lots=0.1,
        contract_size=100.0,
        entry_commission=0.0,
        exit_commission=0.0,
    )
    assert abs(pnl - 100.0) < 1e-6  # 10 * 100 * 0.1
