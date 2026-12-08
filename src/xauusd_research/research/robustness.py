"""Bootstrap, Monte Carlo shuffle, parameter stability, multiple-testing discount."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from xauusd_research.config import COST_SCENARIOS, InstrumentSpec, ResearchDefaults
from xauusd_research.engine.backtest import run_backtest
from xauusd_research.engine.metrics import summarize_trades
from xauusd_research.models import Trade
from xauusd_research.news import NewsCalendar
from xauusd_research.strategies.base import Preset


@dataclass(frozen=True)
class BootstrapResult:
    p5_total_r: float
    p5_max_dd_r: float


@dataclass(frozen=True)
class MonteCarloResult:
    p95_max_dd_r: float
    longest_losing_streak_p95: int


def bootstrap_trades(trades: list[Trade], n: int | None = None, seed: int = 42) -> BootstrapResult:
    defaults = ResearchDefaults()
    n = defaults.bootstrap_n if n is None else n
    if not trades:
        return BootstrapResult(float("nan"), float("nan"))
    rs = np.array([t.r_net for t in trades], dtype=float)
    rng = np.random.default_rng(seed)
    totals = []
    dds = []
    for _ in range(n):
        sample = rng.choice(rs, size=len(rs), replace=True)
        totals.append(float(sample.sum()))
        eq = np.cumsum(sample)
        peak = np.maximum.accumulate(eq)
        dds.append(float((peak - eq).max()))
    return BootstrapResult(
        p5_total_r=float(np.percentile(totals, 5)),
        p5_max_dd_r=float(np.percentile(dds, 5)),
    )


def monte_carlo_order(trades: list[Trade], n: int | None = None, seed: int = 7) -> MonteCarloResult:
    defaults = ResearchDefaults()
    n = defaults.montecarlo_n if n is None else n
    if not trades:
        return MonteCarloResult(float("nan"), 0)
    rs = np.array([t.r_net for t in trades], dtype=float)
    rng = np.random.default_rng(seed)
    max_dds = []
    streaks = []
    for _ in range(n):
        order = rng.permutation(rs)
        eq = np.cumsum(order)
        peak = np.maximum.accumulate(eq)
        max_dds.append(float((peak - eq).max()))
        streak = longest = 0
        for r in order:
            if r < 0:
                streak += 1
                longest = max(longest, streak)
            else:
                streak = 0
        streaks.append(longest)
    return MonteCarloResult(
        p95_max_dd_r=float(np.percentile(max_dds, 95)),
        longest_losing_streak_p95=int(np.percentile(streaks, 95)),
    )


def deflated_sharpe(rs: list[float], n_variants: int) -> dict[str, float | str]:
    """Crude multiple-testing haircut: Sharpe / sqrt(N_variants).

    This is **not** the Bailey & López de Prado Deflated Sharpe Ratio (DSR).
    It is a conservative back-of-envelope estimate labelled as such in reports.
    """
    if len(rs) < 2:
        return {
            "sharpe": float("nan"),
            "crude_deflated_sharpe": float("nan"),
            "bonferroni_p": float("nan"),
            "method": "crude_sharpe_over_sqrt_N — NOT Bailey/LdP DSR",
        }
    arr = np.array(rs, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1))
    sharpe = mean / std * math.sqrt(len(arr)) if std > 0 else float("nan")
    crude = sharpe / math.sqrt(max(n_variants, 1)) if sharpe == sharpe else float("nan")
    se = std / math.sqrt(len(arr)) if std > 0 else float("inf")
    from math import erfc

    z = abs(mean / se) if se > 0 else 0.0
    p = erfc(z / math.sqrt(2.0))
    p_adj = min(1.0, p * max(n_variants, 1))
    return {
        "sharpe": sharpe,
        "crude_deflated_sharpe": crude,
        "bonferroni_p": p_adj,
        "mean_r": mean,
        "method": "crude_sharpe_over_sqrt_N — NOT Bailey/LdP DSR",
    }


def luck_exposure(trades: list[Trade]) -> dict[str, Any]:
    if not trades:
        return {"flag": False, "details": {}}
    total = sum(t.r_net for t in trades)
    by_month: dict[str, float] = {}
    by_year: dict[str, float] = {}
    by_weekday: dict[str, float] = {}
    by_session: dict[str, float] = {}
    by_hour: dict[str, float] = {}
    for t in trades:
        local = t.entry_time.tz_convert("Asia/Jerusalem")
        by_month[f"{local.year}-{local.month:02d}"] = by_month.get(f"{local.year}-{local.month:02d}", 0.0) + t.r_net
        by_year[str(local.year)] = by_year.get(str(local.year), 0.0) + t.r_net
        by_weekday[str(local.weekday())] = by_weekday.get(str(local.weekday()), 0.0) + t.r_net
        by_session[t.session] = by_session.get(t.session, 0.0) + t.r_net
        by_hour[str(local.hour)] = by_hour.get(str(local.hour), 0.0) + t.r_net

    flags = []
    if total != 0:
        for label, mapping in (("month", by_month),):
            for k, v in mapping.items():
                if abs(v) / abs(total) > 0.30:
                    flags.append(f"{label} {k} contributes {v / total:.0%} of total R")
        for t in trades:
            if abs(t.r_net) / abs(total) > 0.30:
                flags.append(f"single trade {t.entry_time} contributes {t.r_net / total:.0%} of total R")
                break
    return {
        "flag": bool(flags),
        "flags": flags,
        "by_month": by_month,
        "by_year": by_year,
        "by_weekday": by_weekday,
        "by_session": by_session,
        "by_hour": by_hour,
    }


def parameter_stability(
    m1,
    preset: Preset,
    *,
    spec: InstrumentSpec,
    news: NewsCalendar,
) -> tuple[bool, list[dict[str, Any]]]:
    """Vary key params ±20% (or ±1 step for ints); require smooth degradation, not a single spike."""
    scenario = COST_SCENARIOS[0]
    base = run_backtest(m1, preset, scenario=scenario, spec=spec, news=news)
    base_r = summarize_trades(base.trades).total_r
    grid: list[dict[str, Any]] = [{"label": "base", "total_r": base_r}]

    float_keys = [
        ("buffer_atr_k", preset.buffer_atr_k),
        ("stop_atr_mult", preset.stop_atr_mult),
        ("target_r", preset.target_r),
        ("momentum_stop_atr", preset.momentum_stop_atr),
        ("range_atr_x", preset.range_atr_x),
    ]
    rows = []
    for key, val in float_keys:
        if val == 0:
            continue
        for mult, tag in ((0.8, "-20%"), (1.2, "+20%")):
            varied = replace(preset, **{key: val * mult})
            res = run_backtest(m1, varied, scenario=scenario, spec=spec, news=news)
            total = summarize_trades(res.trades).total_r
            rows.append({"param": key, "variation": tag, "total_r": total})
            grid.append({"label": f"{key}{tag}", "total_r": total})

    # Integer step
    for key, val in (("slope_lookback", preset.slope_lookback),):
        for delta, tag in ((-1, "-1"), (1, "+1")):
            new_v = max(1, val + delta)
            varied = replace(preset, **{key: new_v})
            res = run_backtest(m1, varied, scenario=scenario, spec=spec, news=news)
            total = summarize_trades(res.trades).total_r
            rows.append({"param": key, "variation": tag, "total_r": total})
            grid.append({"label": f"{key}{tag}", "total_r": total})

    # Reject if only base is positive and all neighbors are deep negative while base is huge
    neighbor_rs = [r["total_r"] for r in rows]
    if not neighbor_rs:
        return True, grid
    # Smooth: neighbors should not all flip sign relative to a barely-positive base spike
    if base_r > 0 and all(r < 0 for r in neighbor_rs) and abs(base_r) > 2 * max(abs(min(neighbor_rs)), 1e-9):
        return False, grid
    # Also reject if max neighbor is >> all others and base (needle)
    all_r = [base_r] + neighbor_rs
    if max(all_r) > 0 and max(all_r) == base_r and max(neighbor_rs) < 0.2 * base_r and base_r > 5:
        return False, grid
    return True, grid
