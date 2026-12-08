"""Walk-forward on train+validation only (hold-out never included)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from xauusd_research.config import CostScenario, InstrumentSpec, ResearchDefaults
from xauusd_research.engine.backtest import run_backtest
from xauusd_research.engine.metrics import TradeStats, summarize_trades
from xauusd_research.news import NewsCalendar
from xauusd_research.strategies.base import Preset


@dataclass(frozen=True)
class WalkForwardStep:
    step: int
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    stats: TradeStats


@dataclass(frozen=True)
class WalkForwardResult:
    steps: tuple[WalkForwardStep, ...]
    pooled: TradeStats


def walk_forward_windows(
    index: pd.DatetimeIndex,
    *,
    fit_months: int | None = None,
    test_months: int | None = None,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    defaults = ResearchDefaults()
    fit_months = defaults.walkforward_fit_months if fit_months is None else fit_months
    test_months = defaults.walkforward_test_months if test_months is None else test_months
    if index.empty:
        return []
    start = index[0]
    end = index[-1]
    windows: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    cursor = start
    step = 0
    while True:
        fit_start = cursor
        fit_end = fit_start + pd.DateOffset(months=fit_months)
        test_start = fit_end
        test_end = test_start + pd.DateOffset(months=test_months)
        if test_end > end:
            break
        windows.append((fit_start, fit_end, test_start, test_end))
        cursor = cursor + pd.DateOffset(months=test_months)
        step += 1
        if step > 50:
            break
    return windows


def run_walk_forward(
    m1_train_val: pd.DataFrame,
    preset: Preset,
    *,
    scenario: CostScenario,
    spec: InstrumentSpec,
    news: NewsCalendar,
) -> WalkForwardResult:
    defaults = ResearchDefaults()
    windows = walk_forward_windows(m1_train_val.index)
    if len(windows) < defaults.walkforward_min_steps:
        # Fall back to equal chronological folds to still produce >= 4 steps when span allows
        windows = _equal_folds(m1_train_val.index, defaults.walkforward_min_steps)

    steps: list[WalkForwardStep] = []
    pooled_trades = []
    for i, (fs, fe, ts, te) in enumerate(windows, start=1):
        test = m1_train_val.loc[(m1_train_val.index >= ts) & (m1_train_val.index < te)]
        # Warm-up: include fit window so indicators exist
        chunk = m1_train_val.loc[(m1_train_val.index >= fs) & (m1_train_val.index < te)]
        if test.empty or chunk.empty:
            continue
        result = run_backtest(chunk, preset, scenario=scenario, spec=spec, news=news)
        # Keep only trades whose entry falls in the test window
        trades = [t for t in result.trades if ts <= t.entry_time < te]
        stats = summarize_trades(trades)
        steps.append(
            WalkForwardStep(step=i, fit_start=fs, fit_end=fe, test_start=ts, test_end=te, stats=stats)
        )
        pooled_trades.extend(trades)

    return WalkForwardResult(steps=tuple(steps), pooled=summarize_trades(pooled_trades))


def _equal_folds(
    index: pd.DatetimeIndex, n_steps: int
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    if index.empty or n_steps < 1:
        return []
    start, end = index[0], index[-1]
    span = end - start
    # fit = 75% of each rolling block, test = 25%
    block = span / (n_steps + 2)
    out = []
    for i in range(n_steps):
        fs = start + block * i
        fe = fs + block * 2
        ts = fe
        te = ts + block
        if te > end:
            break
        out.append((fs, fe, ts, te))
    return out
