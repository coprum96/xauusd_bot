"""Position sizing from risk for XAUUSD (contract-size based, never pip guesses)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from xauusd_research.config import InstrumentSpec, ResearchDefaults

_STEP_EPS = 1e-9


def _round_down(value: float, step: float) -> float:
    steps = math.floor(value / step + _STEP_EPS)
    decimals = max(0, -int(math.floor(math.log10(step) + _STEP_EPS)))
    return round(steps * step, decimals + 2)


@dataclass(frozen=True)
class SizingResult:
    allowed: bool
    lots: float
    risk_usd_nominal: float
    risk_usd_actual: float
    reason: str


def compute_lots(
    *,
    stop_distance_price: float,
    spec: InstrumentSpec,
    balance: float | None = None,
    risk_pct: float | None = None,
) -> SizingResult:
    """lots = floor(risk_usd / (stop_distance * contract_size) / lot_step) * lot_step.

    If below volume_min → skip ("skipped, stop too small").
    """
    defaults = ResearchDefaults()
    balance = defaults.account_balance_usd if balance is None else balance
    risk_pct = defaults.risk_per_trade_pct if risk_pct is None else risk_pct

    if stop_distance_price <= 0 or balance <= 0 or spec.trade_contract_size <= 0:
        return SizingResult(False, 0.0, 0.0, 0.0, "invalid sizing inputs")

    risk_usd = balance * risk_pct / 100.0
    loss_per_lot = stop_distance_price * spec.trade_contract_size
    raw = risk_usd / loss_per_lot
    lots = _round_down(raw, spec.volume_step)
    lots = min(lots, spec.volume_max)

    if lots < spec.volume_min - _STEP_EPS:
        return SizingResult(
            False,
            0.0,
            risk_usd,
            0.0,
            "skipped, stop too small",
        )

    actual = lots * loss_per_lot
    return SizingResult(True, lots, risk_usd, actual, f"lots={lots} risk_usd={actual:.2f}")
