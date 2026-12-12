"""Explicit bid/ask cost model for XAUUSD (candles are bid OHLC + spread)."""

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


def expanding_typical_spread(m1: pd.DataFrame) -> pd.Series:
    """Expanding median of spread using only past bars (shifted — no look-ahead)."""
    if m1.empty:
        return pd.Series(dtype="float64")
    return m1["spread"].expanding(min_periods=1).median().shift(1)


def typical_spread_at(expanding: pd.Series, ts: pd.Timestamp, fallback: float = 0.0) -> float:
    if expanding.empty or ts not in expanding.index:
        val = expanding.asof(ts) if not expanding.empty else float("nan")
    else:
        val = expanding.loc[ts]
    if pd.isna(val):
        return float(fallback)
    return float(val)


def is_rollover_server(
    ts: pd.Timestamp,
    server_timezone: str,
    server_dst_rule: str = "US",
) -> bool:
    from xauusd_research.timeutils import utc_to_mt5_server_wall

    local = utc_to_mt5_server_wall(
        ts, server_timezone=server_timezone, server_dst_rule=server_dst_rule
    )
    return local.hour == 23


def fill_costs(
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
    slippage = max(0.0, typical * slip_mult)
    # Extra scenario slippage is per oz in price units (XAUUSD quote)
    commission = float(spec.commission_per_lot_per_side_usd) * float(lots)
    return FillCosts(
        spread_price=spread,
        slippage_price=slippage,
        commission_usd=commission,
        extra_slippage_per_oz=float(scenario.extra_slippage_per_oz_usd),
    )


# Back-compat alias used by older call sites during transition
entry_costs = fill_costs


def bid_ask(bid: float, spread: float) -> tuple[float, float]:
    return bid, bid + spread


def apply_entry_price(bid_open: float, direction: str, costs: FillCosts) -> float:
    """Longs enter at ask; shorts enter at bid. Slippage worsens the fill."""
    slip = costs.slippage_price + costs.extra_slippage_per_oz
    if direction == "long":
        return bid_open + costs.spread_price + slip  # ask + slippage
    return bid_open - slip  # bid - slippage


def apply_exit_price(bid_level: float, direction: str, costs: FillCosts, *, is_stop: bool) -> float:
    """Longs exit at bid; shorts exit at ask. Do not re-apply entry spread.

    Stop exits pay stop/news slippage only (already in costs when is_stop).
    """
    slip = costs.slippage_price + costs.extra_slippage_per_oz if is_stop else costs.slippage_price * 0.5
    if direction == "long":
        return bid_level - slip  # sell at bid
    return bid_level + costs.spread_price + slip  # cover at ask


def short_ask_ohlc(bid_open: float, bid_high: float, bid_low: float, bid_close: float, spread: float) -> tuple[float, float, float, float]:
    """Ask path for short SL/TP checks: ask = bid + spread on each quote."""
    return (
        bid_open + spread,
        bid_high + spread,
        bid_low + spread,
        bid_close + spread,
    )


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
