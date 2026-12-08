"""R-based summary metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from xauusd_research.models import Trade


@dataclass(frozen=True)
class TradeStats:
    trades: int
    win_rate: float
    profit_factor: float
    avg_r: float
    total_r: float
    max_dd_r: float
    longest_losing_streak: int
    avg_spread: float
    avg_stop_price: float
    avg_risk_usd: float


def _equity_curve(rs: Sequence[float]) -> tuple[float, int]:
    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    streak = 0
    longest = 0
    for r in rs:
        eq += r
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
        if r < 0:
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
    return max_dd, longest


def summarize_trades(trades: Sequence[Trade]) -> TradeStats:
    if not trades:
        return TradeStats(0, float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0, 0.0, 0.0, 0.0)
    rs = [t.r_net for t in trades]
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r < 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = gross_win / gross_loss if gross_loss > 0 else (math.inf if gross_win > 0 else float("nan"))
    max_dd, longest = _equity_curve(rs)
    return TradeStats(
        trades=len(trades),
        win_rate=100.0 * len(wins) / len(rs),
        profit_factor=float(pf),
        avg_r=float(np.mean(rs)),
        total_r=float(np.sum(rs)),
        max_dd_r=float(max_dd),
        longest_losing_streak=int(longest),
        avg_spread=float(np.mean([t.spread_at_entry for t in trades])),
        avg_stop_price=float(np.mean([t.stop_distance for t in trades])),
        avg_risk_usd=float(np.mean([t.risk_usd for t in trades])),
    )


def profit_factor(rs: Sequence[float]) -> float:
    wins = sum(r for r in rs if r > 0)
    losses = abs(sum(r for r in rs if r < 0))
    if losses == 0:
        return math.inf if wins > 0 else float("nan")
    return wins / losses
