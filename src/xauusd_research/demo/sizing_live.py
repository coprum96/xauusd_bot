"""Lot size from live symbol specs and the explicit gold risk percent."""

from __future__ import annotations

import math

from xauusd_research.demo.preflight import LiveSymbolSpec

_STEP_EPS = 1e-9


def _round_down(value: float, step: float) -> float:
    steps = math.floor(value / step + _STEP_EPS)
    decimals = max(0, -int(math.floor(math.log10(step) + _STEP_EPS)))
    return round(steps * step, decimals + 2)


def lots_for_risk(
    *,
    stop_distance: float,
    balance: float,
    risk_pct: float,
    spec: LiveSymbolSpec,
) -> tuple[bool, float, float, str]:
    if stop_distance <= 0 or balance <= 0 or spec.tick_size <= 0 or spec.tick_value <= 0:
        return False, 0.0, 0.0, "invalid sizing inputs"
    risk_usd = balance * risk_pct / 100.0
    loss_unit = spec.tick_value if spec.tick_value_loss is None else spec.tick_value_loss
    if loss_unit <= 0:
        return False, 0.0, 0.0, "invalid sizing inputs"
    loss_per_lot = (stop_distance / spec.tick_size) * loss_unit
    raw = risk_usd / loss_per_lot
    lots = _round_down(raw, spec.volume_step)
    lots = min(lots, spec.volume_max)
    if lots < spec.volume_min - _STEP_EPS:
        return False, 0.0, risk_usd, "skipped, stop too small"
    actual = lots * loss_per_lot
    return True, lots, actual, f"lots={lots}"
