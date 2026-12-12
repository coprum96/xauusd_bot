"""Exploratory research-v2 evaluation. Reuses cost, risk, report, walk-forward, and verdict machinery."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, InstrumentSpec, ResearchDefaults
from xauusd_research.engine.metrics import TradeStats, summarize_trades
from xauusd_research.news import NewsCalendar, load_news_calendar
from xauusd_research.research.report import fmt_stats, write_summary_md, write_trades_csv
from xauusd_research.research.robustness import bootstrap_trades, luck_exposure, monte_carlo_order
from xauusd_research.research.selection import SelectionResult
from xauusd_research.research.splits import SplitBounds
from xauusd_research.research.variants import append_variant, count_variants
from xauusd_research.research.walkforward import WalkForwardResult, WalkForwardStep, walk_forward_windows
from xauusd_research.research_v2.engine import run_v2_backtest
from xauusd_research.research_v2.loader import ScopedLoad
from xauusd_research.research_v2.signals import PRIMARY_PRESETS, V2Preset, sensitivity_presets


def scoped_news_coverage(
    path: Path,
    *,
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
) -> str | None:
    """Warn when scoped news coverage has endpoint gaps or missing events inside the range."""
    calendar = load_news_calendar(path, data_start=data_start, data_end=data_end)
    if not Path(path).is_file():
        return calendar.coverage_warning or f"news calendar missing: {path}"
    frame = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in frame.columns}
    if "event_time_utc" not in cols:
        return "news calendar missing event_time_utc"
    parsed = pd.to_datetime(frame[cols["event_time_utc"]], utc=True, errors="coerce")
    if parsed.isna().any():
        return "news calendar has missing events"
    if "currency" not in cols or "impact" not in cols:
        return "news calendar missing currency or impact"
    relevant: list[pd.Timestamp] = []
    for ts, currency, impact in zip(parsed, frame[cols["currency"]], frame[cols["impact"]]):
        if pd.isna(ts):
            return "news calendar has missing events"
        if str(currency).upper() != "USD" or str(impact).lower() != "high":
            continue
        relevant.append(pd.Timestamp(ts).tz_convert("UTC"))
    relevant.sort()
    start = pd.Timestamp(data_start).tz_convert("UTC")
    end = pd.Timestamp(data_end).tz_convert("UTC")
    if not relevant:
        return "relevant USD high-impact news coverage is incomplete: events are missing"
    near = [ts for ts in relevant if start - pd.Timedelta(days=7) <= ts <= end + pd.Timedelta(days=7)]
    if not near:
        return "relevant USD high-impact news coverage is incomplete: events are missing inside the scoped range"
    if relevant[0] > start + pd.Timedelta(days=7) or relevant[-1] < end - pd.Timedelta(days=7):
        # Endpoint coverage uses the relevant events only.
        if not any(ts <= start + pd.Timedelta(days=7) for ts in relevant) or not any(
            ts >= end - pd.Timedelta(days=7) for ts in relevant
        ):
            return "relevant USD high-impact news coverage is incomplete at the scoped range endpoints"
    covering = [ts for ts in relevant if start - pd.Timedelta(days=7) <= ts <= end + pd.Timedelta(days=7)]
    for left, right in zip(covering, covering[1:]):
        if right - left > pd.Timedelta(days=16) and right > start and left < end:
            return (
                f"relevant USD high-impact news coverage has a gap inside the scoped range "
                f"({left} → {right}); events are missing"
            )
    if covering and covering[0] > start + pd.Timedelta(days=7):
        return "relevant USD high-impact news coverage is incomplete: gap at the start of the scoped range"
    if covering and covering[-1] < end - pd.Timedelta(days=7):
        return "relevant USD high-impact news coverage is incomplete: gap at the end of the scoped range"
    return None


def select_v2(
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

    combined = train.trades + validation.trades
    if not news_coverage_ok:
        detail = news_coverage_detail or "news calendar does not cover the scoped test range"
        extra = []
        if combined < defaults.min_trades_train_val or validation.trades < defaults.min_trades_validation:
            extra.append("insufficient sample")
        return SelectionResult("INCONCLUSIVE", tuple([detail, *extra]), False)

    need(train.avg_r > 0 and train.total_r > 0, f"train avg/total R not positive (avg={train.avg_r})")
    need(
        validation.avg_r > 0 and validation.total_r > 0,
        f"validation avg/total R not positive (avg={validation.avg_r})",
    )
    need(
        validation_stress.avg_r > 0 and validation_stress.total_r > 0,
        f"validation 2x-spread stress not positive (avg={validation_stress.avg_r})",
    )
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
    need(
        bootstrap_p5_total_r > 0,
        f"bootstrap 5th pct total R={bootstrap_p5_total_r:.3f} is not strictly > 0",
    )
    need(param_stable, "parameter stability failed (declared neighbors)")

    if combined < defaults.min_trades_train_val or validation.trades < defaults.min_trades_validation:
        return SelectionResult("INCONCLUSIVE", tuple(reasons or ("insufficient sample",)), False)
    if not reasons:
        return SelectionResult("PASS", ("all gates passed", "exploratory; no automatic promotion"), True)
    return SelectionResult("FAIL", tuple(reasons), False)


def _stability(base_r: float, neighbor_rs: list[float]) -> bool:
    if not neighbor_rs:
        return True
    if base_r > 0 and all(r < 0 for r in neighbor_rs) and abs(base_r) > 2 * max(abs(min(neighbor_rs)), 1e-9):
        return False
    all_r = [base_r] + neighbor_rs
    if max(all_r) > 0 and max(all_r) == base_r and max(neighbor_rs) < 0.2 * base_r and base_r > 5:
        return False
    return True


def _walk_forward(
    m1: pd.DataFrame,
    preset: V2Preset,
    *,
    spec: InstrumentSpec,
    news: NewsCalendar,
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
) -> WalkForwardResult:
    defaults = ResearchDefaults()
    windows = walk_forward_windows(m1.index)
    if len(windows) < defaults.walkforward_min_steps:
        from xauusd_research.research.walkforward import _equal_folds

        windows = _equal_folds(m1.index, defaults.walkforward_min_steps)

    steps: list[WalkForwardStep] = []
    pooled = []
    for i, (fs, fe, ts, te) in enumerate(windows, start=1):
        test = m1.loc[(m1.index >= ts) & (m1.index < te)]
        chunk = m1.loc[(m1.index >= fs) & (m1.index < te)]
        if test.empty or chunk.empty:
            continue
        result = run_v2_backtest(
            chunk,
            preset,
            scenario=COST_SCENARIOS[0],
            spec=spec,
            news=news,
            train_end=train_end,
            validation_end=validation_end,
        )
        trades = [t for t in result.trades if ts <= t.entry_time < te]
        steps.append(
            WalkForwardStep(step=i, fit_start=fs, fit_end=fe, test_start=ts, test_end=te, stats=summarize_trades(trades))
        )
        pooled.extend(trades)
    return WalkForwardResult(steps=tuple(steps), pooled=summarize_trades(pooled))


def _neighbors(preset: V2Preset) -> list[V2Preset]:
    if preset.kind == "london_sweep":
        return [replace(preset, sweep_atr=0.16, role="sensitivity"), replace(preset, sweep_atr=0.24, role="sensitivity")]
    if preset.kind in {"ny_orb", "asia_orb"}:
        return [
            replace(preset, range_cap_atr=2.00, role="sensitivity"),
            replace(preset, range_cap_atr=3.00, role="sensitivity"),
        ]
    return []


def run_research_v2(
    scoped: ScopedLoad,
    *,
    spec: InstrumentSpec,
    news_path: Path,
    reports_dir: Path,
    state_dir: Path,
) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    variants_path = state_dir / "variants.jsonl"
    if not variants_path.exists():
        variants_path.write_text("", encoding="utf-8")

    m1 = scoped.frame
    bounds: SplitBounds = scoped.bounds
    news = load_news_calendar(news_path, data_start=m1.index[0], data_end=m1.index[-1])
    gap_warning = scoped_news_coverage(news_path, data_start=m1.index[0], data_end=m1.index[-1])
    if gap_warning:
        news.coverage_warning = gap_warning
    train = m1.loc[m1.index < bounds.train_end]
    validation = m1.loc[(m1.index >= bounds.train_end) & (m1.index < bounds.validation_end)]

    summary = [
        "# XAUUSD research-v2 summary (exploratory, train + validation only)",
        "",
        "Both presets are exploratory. Sensitivity checks are not ranked and are not selected.",
        "Already-viewed validation is not confirmatory. No automatic promotion.",
        "",
        f"- Scoped checksum (SHA-256): `{scoped.checksum}`",
        f"- First bar: `{scoped.first_bar}`",
        f"- Train rows: {scoped.train_rows}; validation rows: {scoped.validation_rows}",
        f"- Train ends: `{bounds.train_end}`",
        f"- Validation ends: `{bounds.validation_end}` (hold-out not loaded)",
        f"- News: {news.coverage_warning or 'calendar covers the scoped test range'}",
        "",
    ]

    verdicts: list[dict[str, Any]] = []
    sensitivity_cache: dict[str, float] = {}

    for preset in sensitivity_presets():
        combined = run_v2_backtest(
            m1,
            preset,
            scenario=COST_SCENARIOS[0],
            spec=spec,
            news=news,
            train_end=bounds.train_end,
            validation_end=bounds.validation_end,
        )
        total = summarize_trades(combined.trades).total_r
        key = f"{preset.name}:{preset.sweep_atr}:{preset.range_cap_atr}"
        sensitivity_cache[key] = total
        append_variant(
            {
                "namespace": "research-v2",
                "role": "sensitivity",
                "exploratory": True,
                "ranked": False,
                "preset": preset.name,
                "params": {
                    "sweep_atr": preset.sweep_atr,
                    "range_cap_atr": preset.range_cap_atr,
                },
                "params_hash": preset.params_hash(),
                "total_r": total,
                "trades": len(combined.trades),
                "scoped_checksum": scoped.checksum,
            },
            path=variants_path,
        )

    for preset in PRIMARY_PRESETS:
        preset_dir = reports_dir / preset.name
        preset_dir.mkdir(parents=True, exist_ok=True)
        scenario_stats: dict[str, Any] = {}
        for scenario in COST_SCENARIOS:
            tr = run_v2_backtest(
                train,
                preset,
                scenario=scenario,
                spec=spec,
                news=news,
                train_end=bounds.train_end,
                validation_end=bounds.validation_end,
            )
            va = run_v2_backtest(
                validation,
                preset,
                scenario=scenario,
                spec=spec,
                news=news,
                train_end=bounds.train_end,
                validation_end=bounds.validation_end,
            )
            scenario_stats[scenario.name] = {
                "train": summarize_trades(tr.trades),
                "validation": summarize_trades(va.trades),
                "train_trades": tr.trades,
                "val_trades": va.trades,
                "spread_filter_removed": tr.spread_filter_removed + va.spread_filter_removed,
                "skips": tr.skips + va.skips,
                "train_signals": tr.signals_seen,
                "val_signals": va.signals_seen,
            }

        normal = scenario_stats["normal"]
        stress = scenario_stats["2x_spread"]
        wf = _walk_forward(
            m1,
            preset,
            spec=spec,
            news=news,
            train_end=bounds.train_end,
            validation_end=bounds.validation_end,
        )
        combined_trades = normal["train_trades"] + normal["val_trades"]
        boot = bootstrap_trades(combined_trades)
        mc = monte_carlo_order(combined_trades)
        luck = luck_exposure(combined_trades)

        base_combined = run_v2_backtest(
            m1,
            preset,
            scenario=COST_SCENARIOS[0],
            spec=spec,
            news=news,
            train_end=bounds.train_end,
            validation_end=bounds.validation_end,
        )
        base_r = summarize_trades(base_combined.trades).total_r
        neighbor_rows = []
        neighbor_rs = []
        for neighbor in _neighbors(preset):
            key = f"{neighbor.name}:{neighbor.sweep_atr}:{neighbor.range_cap_atr}"
            total = sensitivity_cache[key]
            neighbor_rs.append(total)
            label = (
                f"sweep_atr={neighbor.sweep_atr}"
                if preset.kind == "london_sweep"
                else f"range_cap_atr={neighbor.range_cap_atr}"
            )
            neighbor_rows.append({"label": label, "total_r": total})
        stable = _stability(base_r, neighbor_rs)

        selection = select_v2(
            train=normal["train"],
            validation=normal["validation"],
            validation_stress=stress["validation"],
            walkforward=wf,
            bootstrap_p5_total_r=boot.p5_total_r if boot.p5_total_r == boot.p5_total_r else -1.0,
            param_stable=stable,
            news_coverage_ok=news.covers_data,
            news_coverage_detail=news.coverage_warning,
        )

        append_variant(
            {
                "namespace": "research-v2",
                "role": "primary",
                "exploratory": True,
                "ranked": False,
                "preset": preset.name,
                "params_hash": preset.params_hash(),
                "verdict": selection.verdict,
                "reasons": list(selection.reasons),
                "train_total_r": normal["train"].total_r,
                "val_total_r": normal["validation"].total_r,
                "train_trades": normal["train"].trades,
                "val_trades": normal["validation"].trades,
                "scoped_checksum": scoped.checksum,
            },
            path=variants_path,
        )

        write_trades_csv(preset_dir / "trades_train.csv", normal["train_trades"])
        write_trades_csv(preset_dir / "trades_validation.csv", normal["val_trades"])

        lines = [
            f"# Preset `{preset.name}`",
            "",
            "Status: **exploratory**. Not a promotion candidate by itself.",
            "",
            f"hash=`{preset.params_hash()}` timezone=`{preset.timezone}`",
            "",
            f"- Train signals: {normal['train_signals']}; validation signals: {normal['val_signals']}",
            f"- Train trades: {normal['train'].trades}; validation trades: {normal['validation'].trades}",
            "",
            "## Cost scenarios",
            "",
        ]
        for sname, block in scenario_stats.items():
            lines.append(f"### {sname}")
            lines.append(f"- Train: {fmt_stats(block['train'])}")
            lines.append(f"- Validation: {fmt_stats(block['validation'])}")
            lines.append(f"- Spread-filter removed signals: {block['spread_filter_removed']}")
            lines.append("")

        lines += ["## Walk-forward (train+val only)", ""]
        for step in wf.steps:
            lines.append(
                f"- Step {step.step}: test `{step.test_start.date()}→{step.test_end.date()}` {fmt_stats(step.stats)}"
            )
        lines.append(f"- Pooled OOS: {fmt_stats(wf.pooled)}")
        boot_p5 = boot.p5_total_r
        lines += [
            "",
            "## Robustness",
            "",
            f"- Bootstrap 5th pct total R: {boot_p5:.3f}; 5th pct maxDD: {boot.p5_max_dd_r:.3f}",
            f"- Monte Carlo 95th pct maxDD: {mc.p95_max_dd_r:.3f}; "
            f"95th pct longest losing streak: {mc.longest_losing_streak_p95}",
            f"- Parameter stability: {'PASS' if stable else 'FAIL'}",
            f"- Luck flags: {luck.get('flags') or 'none'}",
            "",
            "## Declared sensitivity neighbors (not ranked)",
            "",
            f"- base: total R = {base_r:.3f}",
        ]
        for row in neighbor_rows:
            lines.append(f"- {row['label']}: total R = {row['total_r']:.3f}")

        skip_counts: dict[str, int] = {}
        for sk in normal["skips"]:
            skip_counts[sk.reason] = skip_counts.get(sk.reason, 0) + 1
        lines += ["", "## Skipped signals and days (normal costs)", ""]
        if not skip_counts:
            lines.append("- none")
        for reason, n in sorted(skip_counts.items(), key=lambda item: -item[1]):
            lines.append(f"- {reason}: {n}")

        lines += ["", f"## Verdict: **{selection.verdict}**", ""]
        for reason in selection.reasons:
            lines.append(f"- {reason}")
        write_summary_md(preset_dir / "report.md", lines)

        verdicts.append(
            {
                "preset": preset.name,
                "verdict": selection.verdict,
                "reasons": list(selection.reasons),
                "exploratory": True,
                "train_trades": normal["train"].trades,
                "validation_trades": normal["validation"].trades,
            }
        )
        summary += [
            f"### {preset.name} — **{selection.verdict}** (exploratory)",
            f"- Train: {fmt_stats(normal['train'])}",
            f"- Validation: {fmt_stats(normal['validation'])}",
            f"- Stress (2x spread) val: {fmt_stats(stress['validation'])}",
            *[f"- {r}" for r in selection.reasons],
            "",
        ]

    summary += [
        "## Logged trials",
        "",
        f"- Primary trials: 2",
        f"- Sensitivity checks: 4",
        f"- Variants in research-v2 state: {count_variants(variants_path)}",
        "- No ranking and no neighbor selection.",
        "",
        "No automatic promotion. Hold-out was not run.",
        "",
    ]
    write_summary_md(reports_dir / "summary.md", summary)
    (state_dir / "last_run.json").write_text(
        json.dumps(
            {
                "checksum": scoped.checksum,
                "first_bar": str(scoped.first_bar),
                "verdicts": verdicts,
                "exploratory": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"verdicts": verdicts, "summary_path": str(reports_dir / "summary.md"), "checksum": scoped.checksum}
