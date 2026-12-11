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


def open_risk_usd(
    *,
    fill_price: float | None,
    volume: float | None,
    stop: float | None,
    verified_stop: float | None,
    spec: LiveSymbolSpec,
) -> tuple[bool, float, str]:
    if fill_price is None or volume is None or stop is None or verified_stop is None:
        return False, 0.0, "unknown_open_risk"
    fill = float(fill_price)
    lots = float(volume)
    live_stop = float(stop)
    expected_stop = float(verified_stop)
    if fill <= 0 or lots <= 0 or live_stop <= 0 or expected_stop <= 0:
        return False, 0.0, "unknown_open_risk"
    if abs(live_stop - expected_stop) > float(spec.point) + 1e-9:
        return False, 0.0, "unknown_open_risk"
    loss_unit = spec.tick_value if spec.tick_value_loss is None else spec.tick_value_loss
    if spec.tick_size <= 0 or loss_unit is None or float(loss_unit) <= 0:
        return False, 0.0, "unknown_open_risk"
    risk = abs(fill - live_stop) / float(spec.tick_size) * float(loss_unit) * lots
    return True, risk, ""
