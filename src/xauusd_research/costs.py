"""Spread, slippage and commission model for XAUUSD."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from xauusd_research.config import CostScenario, InstrumentSpec, ResearchDefaults


@dataclass(frozen=True)
class FillCosts:
    spread_price: float
    slippage_price: float
    commission_usd: float
    extra_slippage_per_oz: float = 0.0

    @property
    def total_price_friction(self) -> float:
        """One-way price friction (spread side + slippage) in price units."""
        return self.spread_price + self.slippage_price + self.extra_slippage_per_oz


def typical_spread(m1: pd.DataFrame) -> float:
    if m1.empty:
        return 0.0
    return float(m1["spread"].median())


def is_rollover_server(ts: pd.Timestamp, server_timezone: str) -> bool:
    local = pd.Timestamp(ts).tz_convert(server_timezone)
    return local.hour == 23


def entry_costs(
    *,
    spread_at_bar: float,
    typical: float,
    lots: float,
    spec: InstrumentSpec,
    scenario: CostScenario,
    stop_or_news: bool = False,
) -> FillCosts:
    defaults = ResearchDefaults()
    mult = scenario.spread_mult
    spread = max(0.0, float(spread_at_bar) * mult)
    slip_mult = (
        defaults.slippage_stop_news_vs_typical_spread
        if stop_or_news
        else defaults.slippage_normal_vs_typical_spread
    )
    slippage = max(0.0, typical * slip_mult * mult)
    commission = float(spec.commission_per_lot_per_side_usd) * float(lots)
    return FillCosts(
        spread_price=spread,
        slippage_price=slippage,
        commission_usd=commission,
        extra_slippage_per_oz=float(scenario.extra_slippage_per_oz_usd),
    )


def apply_entry_price(mid_or_bid_open: float, direction: str, costs: FillCosts) -> float:
    """Candles are bid/mid-like; buys pay ask (= bid + spread), sells sell at bid."""
    friction = costs.slippage_price + costs.extra_slippage_per_oz
    if direction == "long":
        return mid_or_bid_open + costs.spread_price + friction
    return mid_or_bid_open - friction


def apply_exit_price(mid_or_bid: float, direction: str, costs: FillCosts, *, is_stop: bool) -> float:
    friction = costs.slippage_price + costs.extra_slippage_per_oz
    if direction == "long":
        # Exit long on bid, worse if stop slippage
        return mid_or_bid - (friction if is_stop else costs.slippage_price * 0.5)
    # Exit short covers ask
    return mid_or_bid + costs.spread_price + (friction if is_stop else costs.slippage_price * 0.5)


def pnl_usd(
    *,
    direction: str,
    entry: float,
    exit_price: float,
    lots: float,
    contract_size: float,
    entry_commission: float,
    exit_commission: float,
) -> float:
    signed = (exit_price - entry) if direction == "long" else (entry - exit_price)
    return signed * contract_size * lots - entry_commission - exit_commission
