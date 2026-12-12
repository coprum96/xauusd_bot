"""End-to-end research on train+validation (never hold-out)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, Paths, assert_spec_ready
from xauusd_research.data.loader import refuse_holdout_in_research
from xauusd_research.engine.backtest import run_backtest
from xauusd_research.models import validate_candles
from xauusd_research.engine.metrics import summarize_trades
from xauusd_research.news import load_news_calendar
from xauusd_research.research.report import fmt_stats, stats_row, write_summary_md, write_trades_csv
from xauusd_research.research.robustness import (
    bootstrap_trades,
    deflated_sharpe,
    luck_exposure,
    monte_carlo_order,
    parameter_stability,
)
from xauusd_research.research.selection import select_preset
from xauusd_research.research.splits import SplitBounds
from xauusd_research.research.variants import append_variant, count_variants
from xauusd_research.research.walkforward import run_walk_forward
from xauusd_research.progress import begin, done, finished, presets_in_config, stage
from xauusd_research.strategies.base import Preset, load_presets, write_default_presets


def preflight_research(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    presets: list[Preset],
    *,
    spec,
    news,
) -> list[str]:
    """Print segment health and abort when a preset has signals but no trades."""
    lines: list[str] = []
    for segment_name, segment in (("train", train), ("validation", validation)):
        validate_candles(segment)
        nan_close = int(segment["close"].isna().sum()) if len(segment) else 0
        for preset in presets:
            result = run_backtest(
                segment,
                preset,
                scenario=COST_SCENARIOS[0],
                spec=spec,
                news=news,
            )
            line = (
                f"preflight {preset.name} {segment_name}: rows={len(segment)} "
                f"nan_close={nan_close} signals={result.signals_seen} trades={len(result.trades)}"
            )
            print(line, flush=True)
            lines.append(line)
            if result.signals_seen > 0 and len(result.trades) == 0:
                raise RuntimeError(
                    f"{preset.name} {segment_name}: signals={result.signals_seen} but trades=0"
                )
    return lines


def run_research(
    m1_research: pd.DataFrame,
    bounds: SplitBounds,
    *,
    presets: list[Preset] | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    refuse_holdout_in_research(m1_research, bounds)
    paths = Paths()
    reports_dir = reports_dir or paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    write_default_presets()
    presets = presets or load_presets()
    n_presets = presets_in_config()
    begin(n_presets)

    spec = assert_spec_ready()
    news = load_news_calendar(data_start=bounds.first, data_end=bounds.last)
    train = m1_research.loc[m1_research.index < bounds.train_end]
    validation = m1_research.loc[
        (m1_research.index >= bounds.train_end) & (m1_research.index < bounds.validation_end)
    ]
    preflight_research(train, validation, presets, spec=spec, news=news)

    summary_lines = [
        "# XAUUSD research summary (train + validation only)",
        "",
        f"- Data span (full): `{bounds.first}` → `{bounds.last}`",
        f"- Train ends: `{bounds.train_end}`",
        f"- Validation ends / hold-out starts: `{bounds.validation_end}` (**hold-out not evaluated**)",
        f"- Instrument: {spec.full_symbol} contract={spec.trade_contract_size} digits={spec.digits}",
        f"- News: {news.coverage_warning or 'calendar loaded'}",
        "",
        "## Presets",
        "",
    ]

    table_rows: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []

    for i, preset in enumerate(presets, start=1):
        preset_dir = reports_dir / preset.name
        preset_dir.mkdir(parents=True, exist_ok=True)

        # Three cost scenarios on train and validation
        scenario_stats: dict[str, Any] = {}
        stage(i, preset.name, "cost_scenarios")
        for scenario in COST_SCENARIOS:
            tr = run_backtest(train, preset, scenario=scenario, spec=spec, news=news)
            va = run_backtest(validation, preset, scenario=scenario, spec=spec, news=news)
            scenario_stats[scenario.name] = {
                "train": summarize_trades(tr.trades),
                "validation": summarize_trades(va.trades),
                "train_trades": tr.trades,
                "val_trades": va.trades,
                "spread_filter_removed": tr.spread_filter_removed + va.spread_filter_removed,
                "skips": tr.skips + va.skips,
            }

        normal = scenario_stats["normal"]
        stress = scenario_stats["2x_spread"]

        stage(i, preset.name, "walk_forward")
        wf = run_walk_forward(
            m1_research, preset, scenario=COST_SCENARIOS[0], spec=spec, news=news
        )
        combined_trades = normal["train_trades"] + normal["val_trades"]
        stage(i, preset.name, "bootstrap")
        boot = bootstrap_trades(combined_trades)
        mc = monte_carlo_order(combined_trades)
        stage(i, preset.name, "parameter_stability")
        stable, grid = parameter_stability(m1_research, preset, spec=spec, news=news)
        luck = luck_exposure(combined_trades)

        selection = select_preset(
            train=normal["train"],
            validation=normal["validation"],
            validation_stress=stress["validation"],
            walkforward=wf,
            bootstrap_p5_total_r=boot.p5_total_r if boot.p5_total_r == boot.p5_total_r else -1.0,
            param_stable=stable,
            news_coverage_ok=news.covers_data,
            news_coverage_detail=news.coverage_warning,
        )

        # Log variant (including rejects)
        append_variant(
            {
                "preset": preset.name,
                "params": preset.to_dict(),
                "params_hash": preset.params_hash(),
                "verdict": selection.verdict,
                "reasons": list(selection.reasons),
                "train_total_r": normal["train"].total_r,
                "val_total_r": normal["validation"].total_r,
                "train_trades": normal["train"].trades,
                "val_trades": normal["validation"].trades,
            }
        )

        write_trades_csv(preset_dir / "trades_train.csv", normal["train_trades"])
        write_trades_csv(preset_dir / "trades_validation.csv", normal["val_trades"])

        # Per-preset markdown
        lines = [
            f"# Preset `{preset.name}`",
            "",
            f"Family: `{preset.family}` session=`{preset.session}` hash=`{preset.params_hash()}`",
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
            table_rows.append({"preset": preset.name, "scenario": sname, **stats_row("train", block["train"])})
            table_rows.append(
                {"preset": preset.name, "scenario": sname, **stats_row("validation", block["validation"])}
            )

        lines += ["## Walk-forward (train+val only)", ""]
        for step in wf.steps:
            lines.append(
                f"- Step {step.step}: test `{step.test_start.date()}→{step.test_end.date()}` "
                f"{fmt_stats(step.stats)}"
            )
            table_rows.append(
                {
                    "preset": preset.name,
                    "scenario": "normal",
                    **stats_row(f"wf{step.step}", step.stats),
                }
            )
        lines.append(f"- Pooled OOS: {fmt_stats(wf.pooled)}")
        lines += [
            "",
            "## Robustness",
            "",
            f"- Bootstrap 5th pct total R: {boot.p5_total_r:.3f}; 5th pct maxDD: {boot.p5_max_dd_r:.3f}",
            f"- Monte Carlo 95th pct maxDD: {mc.p95_max_dd_r:.3f}; "
            f"95th pct longest losing streak: {mc.longest_losing_streak_p95}",
            f"- Parameter stability: {'PASS' if stable else 'FAIL'}",
            f"- Luck flags: {luck.get('flags') or 'none'}",
            "",
            "## Parameter grid",
            "",
        ]
        for g in grid:
            lines.append(f"- {g['label']}: total R = {g['total_r']:.3f}")

        # Skip reasons summary
        skip_counts: dict[str, int] = {}
        for sk in normal["skips"]:
            skip_counts[sk.reason] = skip_counts.get(sk.reason, 0) + 1
        lines += ["", "## Skipped signals (normal costs)", ""]
        for reason, n in sorted(skip_counts.items(), key=lambda x: -x[1]):
            lines.append(f"- {reason}: {n}")

        lines += [
            "",
            f"## Verdict: **{selection.verdict}**",
            "",
        ]
        for r in selection.reasons:
            lines.append(f"- {r}")
        write_summary_md(preset_dir / "report.md", lines)
        stage(i, preset.name, "report")
        done(i, selection.verdict)

        verdicts.append(
            {
                "preset": preset.name,
                "verdict": selection.verdict,
                "reasons": list(selection.reasons),
                "train": fmt_stats(normal["train"]),
                "validation": fmt_stats(normal["validation"]),
                "stress_val": fmt_stats(stress["validation"]),
            }
        )
        summary_lines += [
            f"### {preset.name} — **{selection.verdict}**",
            f"- Train: {fmt_stats(normal['train'])}",
            f"- Validation: {fmt_stats(normal['validation'])}",
            f"- Stress (2x spread) val: {fmt_stats(stress['validation'])}",
            *[f"- {r}" for r in selection.reasons],
            "",
        ]

    n_variants = count_variants()
    # Deflated sharpe across all normal-cost validation trades pooled? Use per-preset avg R list
    mean_rs = []
    for v in verdicts:
        # parse not needed; recompute quickly from table
        pass
    for preset in presets:
        va = run_backtest(
            validation, preset, scenario=COST_SCENARIOS[0], spec=spec, news=news
        )
        mean_rs.extend([t.r_net for t in va.trades])
    mt = deflated_sharpe(mean_rs, n_variants)

    passed = [v["preset"] for v in verdicts if v["verdict"] == "PASS"]
    summary_lines += [
        "## Multiple testing",
        "",
        f"- Variants logged (all-time in `state/variants.jsonl`): **{n_variants}**",
        f"- Method: **{mt.get('method')}**",
        f"- Sharpe (validation trades pooled): {mt.get('sharpe')}",
        f"- Crude deflated estimate Sharpe/√N: {mt.get('crude_deflated_sharpe')}",
        f"- Bonferroni-adjusted p(mean R): {mt.get('bonferroni_p')}",
        "",
        "## One-line recommendation",
        "",
    ]
    if passed:
        summary_lines.append(
            f"Freeze preset(s) `{', '.join(passed)}` and only then consider `xau-holdout` (one shot)."
        )
    else:
        summary_lines.append(
            "**No preset PASS.** Stop — do not tune until a pre-declared new candidate set is justified. "
            "'No edge found' is a valid result."
        )

    write_summary_md(reports_dir / "summary.md", summary_lines)
    finished(str(reports_dir / "summary.md"))

    # CSV table
    import csv

    csv_path = reports_dir / "summary_table.csv"
    if table_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table_rows[0].keys()))
            w.writeheader()
            w.writerows(table_rows)

    return {
        "verdicts": verdicts,
        "n_variants": n_variants,
        "passed": passed,
        "summary_path": str(reports_dir / "summary.md"),
        "multiple_testing": mt,
        "news_warning": news.coverage_warning,
    }
