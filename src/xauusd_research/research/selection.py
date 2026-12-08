"""Preset selection gates on train + validation only."""

from __future__ import annotations

from dataclasses import dataclass

from xauusd_research.config import ResearchDefaults
from xauusd_research.engine.metrics import TradeStats
from xauusd_research.research.walkforward import WalkForwardResult


@dataclass(frozen=True)
class SelectionResult:
    verdict: str  # PASS / FAIL / INCONCLUSIVE
    reasons: tuple[str, ...]
    passed: bool


def select_preset(
    *,
    train: TradeStats,
    validation: TradeStats,
    validation_stress: TradeStats,
    walkforward: WalkForwardResult,
    bootstrap_p5_total_r: float,
    param_stable: bool,
    news_coverage_ok: bool = True,
    news_coverage_detail: str | None = None,
) -> SelectionResult:
    defaults = ResearchDefaults()
    reasons: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            reasons.append(msg)

    if not news_coverage_ok:
        detail = news_coverage_detail or "news calendar does not cover the full data period"
        return SelectionResult("INCONCLUSIVE", (detail,), False)

    need(train.avg_r > 0 and train.total_r > 0, f"train avg/total R not positive (avg={train.avg_r})")
    need(
        validation.avg_r > 0 and validation.total_r > 0,
        f"validation avg/total R not positive (avg={validation.avg_r})",
    )
    need(
        validation_stress.avg_r > 0 and validation_stress.total_r > 0,
        f"validation 2x-spread stress not positive (avg={validation_stress.avg_r})",
    )

    combined = train.trades + validation.trades
    need(combined >= defaults.min_trades_train_val, f"trades train+val={combined} < {defaults.min_trades_train_val}")
    need(
        validation.trades >= defaults.min_trades_validation,
        f"validation trades={validation.trades} < {defaults.min_trades_validation}",
    )
    pf = validation_stress.profit_factor
    need(
        pf == pf and pf > defaults.min_profit_factor_val_stress,
        f"validation stress PF={pf} <= {defaults.min_profit_factor_val_stress}",
    )
    need(
        validation.max_dd_r <= defaults.max_drawdown_r,
        f"validation max DD {validation.max_dd_r:.2f}R > {defaults.max_drawdown_r}R",
    )

    positive_steps = sum(1 for s in walkforward.steps if s.stats.total_r > 0)
    need(
        positive_steps >= defaults.min_walkforward_positive_steps,
        f"walk-forward positive steps={positive_steps} < {defaults.min_walkforward_positive_steps}",
    )
    need(bootstrap_p5_total_r >= 0, f"bootstrap 5th pct total R={bootstrap_p5_total_r:.3f} < 0")
    need(param_stable, "parameter stability failed (±20% / ±1 step)")

    if not reasons:
        return SelectionResult("PASS", ("all gates passed",), True)

    if combined < defaults.min_trades_train_val or validation.trades < defaults.min_trades_validation:
        return SelectionResult("INCONCLUSIVE", tuple(reasons), False)
    return SelectionResult("FAIL", tuple(reasons), False)
