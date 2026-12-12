"""CLI: export-data, fill-spec, freeze-split, quality-report, research, …, xau-holdout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from xauusd_research.config import COST_SCENARIOS, Paths, assert_spec_ready, load_instrument_spec
from xauusd_research.strategies.base import load_presets, write_default_presets


def _cmd_export_data(args: argparse.Namespace) -> int:
    from xauusd_research.data.export_mt5 import export_m1

    path = export_m1(years=args.years, out_csv=args.out, symbol=args.symbol)
    print(f"exported {path}")
    return 0


def _cmd_fill_spec(args: argparse.Namespace) -> int:
    from xauusd_research.data.export_mt5 import fill_spec_from_mt5

    path = fill_spec_from_mt5(symbol=args.symbol)
    print(f"wrote {path}")
    print(path.read_text(encoding="utf-8"))
    return 0


def _cmd_freeze_split(args: argparse.Namespace) -> int:
    from xauusd_research.data.loader import _read_raw_m1
    from xauusd_research.research.splits import (
        SplitBoundsError,
        three_way_boundaries,
        write_frozen_split_bounds,
    )

    csv_path = args.csv or Paths().data_csv
    m1 = _read_raw_m1(csv_path)
    bounds = three_way_boundaries(m1)
    try:
        path = write_frozen_split_bounds(bounds)
    except SplitBoundsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"froze split bounds → {path}")
    print(
        f"train_end={bounds.train_end} validation_end={bounds.validation_end} "
        f"data={bounds.first}→{bounds.last}"
    )
    return 0


def _cmd_quality_report(args: argparse.Namespace) -> int:
    from xauusd_research.data.loader import _read_raw_m1
    from xauusd_research.data.quality import write_data_quality_report
    from xauusd_research.research.splits import load_frozen_split_bounds

    csv_path = args.csv or Paths().data_csv
    m1 = _read_raw_m1(csv_path)
    bounds = load_frozen_split_bounds()
    spec = load_instrument_spec()
    path = write_data_quality_report(m1, server_timezone=spec.server_timezone, path=args.out)
    print(f"wrote {path}")
    print(f"frozen split: train_end={bounds.train_end} holdout_start={bounds.holdout_start}")
    return 0


def _cmd_research(args: argparse.Namespace) -> int:
    from xauusd_research.config import SpecNotReadyError
    from xauusd_research.data.loader import SyntheticDataError, load_m1
    from xauusd_research.research.pipeline import run_research

    try:
        assert_spec_ready()
    except SpecNotReadyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_default_presets()
    try:
        m1, bounds = load_m1(args.csv, mode="research", allow_synthetic=False)
    except SyntheticDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = run_research(m1, bounds, reports_dir=args.reports)
    print(json.dumps({k: result[k] for k in ("passed", "n_variants", "summary_path", "news_warning")}, indent=2))
    print("\nVerdicts:")
    for v in result["verdicts"]:
        print(f"  {v['preset']}: {v['verdict']}")
    print(f"\nVariants logged: {result['n_variants']}")
    print(f"Summary: {result['summary_path']}")
    print("Hold-out was NOT run.")
    return 0


def _cmd_walk_forward(args: argparse.Namespace) -> int:
    from xauusd_research.data.loader import load_m1
    from xauusd_research.news import load_news_calendar
    from xauusd_research.research.report import fmt_stats, write_summary_md
    from xauusd_research.research.variants import append_variant
    from xauusd_research.research.walkforward import run_walk_forward

    assert_spec_ready()
    write_default_presets()
    m1, bounds = load_m1(args.csv, mode="research")
    spec = load_instrument_spec()
    news = load_news_calendar(data_start=bounds.first, data_end=bounds.last)
    presets = load_presets()
    if args.preset:
        presets = [p for p in presets if p.name == args.preset]
    lines = ["# Walk-forward (train+validation only)", ""]
    for preset in presets:
        wf = run_walk_forward(m1, preset, scenario=COST_SCENARIOS[0], spec=spec, news=news)
        lines.append(f"## {preset.name}")
        for step in wf.steps:
            lines.append(
                f"- Step {step.step}: {step.test_start.date()}→{step.test_end.date()} {fmt_stats(step.stats)}"
            )
        lines.append(f"- Pooled: {fmt_stats(wf.pooled)}")
        lines.append("")
        append_variant(
            {
                "preset": preset.name,
                "kind": "walk_forward",
                "params_hash": preset.params_hash(),
                "pooled_total_r": wf.pooled.total_r,
                "steps": len(wf.steps),
            }
        )
    out = (args.reports or Paths().reports_dir) / "walkforward.md"
    write_summary_md(out, lines)
    print(f"wrote {out}")
    return 0


def _cmd_robustness(args: argparse.Namespace) -> int:
    from xauusd_research.data.loader import load_m1
    from xauusd_research.engine.backtest import run_backtest
    from xauusd_research.news import load_news_calendar
    from xauusd_research.research.report import write_summary_md
    from xauusd_research.research.robustness import (
        bootstrap_trades,
        deflated_sharpe,
        luck_exposure,
        monte_carlo_order,
        parameter_stability,
    )
    from xauusd_research.research.variants import count_variants

    assert_spec_ready()
    write_default_presets()
    m1, bounds = load_m1(args.csv, mode="research")
    spec = load_instrument_spec()
    news = load_news_calendar(data_start=bounds.first, data_end=bounds.last)
    presets = load_presets()
    if args.preset:
        presets = [p for p in presets if p.name == args.preset]
    lines = ["# Robustness", ""]
    for preset in presets:
        res = run_backtest(m1, preset, scenario=COST_SCENARIOS[0], spec=spec, news=news)
        boot = bootstrap_trades(res.trades)
        mc = monte_carlo_order(res.trades)
        stable, grid = parameter_stability(m1, preset, spec=spec, news=news)
        luck = luck_exposure(res.trades)
        mt = deflated_sharpe([t.r_net for t in res.trades], count_variants())
        lines += [
            f"## {preset.name}",
            f"- Bootstrap p5 total R: {boot.p5_total_r}",
            f"- Bootstrap p5 maxDD: {boot.p5_max_dd_r}",
            f"- MC p95 maxDD: {mc.p95_max_dd_r}",
            f"- MC p95 losing streak: {mc.longest_losing_streak_p95}",
            f"- Param stable: {stable}",
            f"- Luck: {luck.get('flags')}",
            f"- Multiple-testing estimate: {mt}",
            "",
        ]
        for g in grid:
            lines.append(f"  - {g['label']}: {g['total_r']:.3f}")
        lines.append("")
    out = (args.reports or Paths().reports_dir) / "robustness.md"
    write_summary_md(out, lines)
    print(f"wrote {out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    summary = (args.reports or Paths().reports_dir) / "summary.md"
    if not summary.is_file():
        print("No summary.md yet — run `xauusd research` first.", file=sys.stderr)
        return 1
    print(summary.read_text(encoding="utf-8"))
    return 0


def _cmd_freeze(args: argparse.Namespace) -> int:
    from xauusd_research.research.holdout import HoldoutLockError, freeze_preset

    write_default_presets()
    presets = {p.name: p for p in load_presets()}
    if args.preset not in presets:
        print(f"unknown preset {args.preset}", file=sys.stderr)
        return 1
    try:
        path = freeze_preset(presets[args.preset])
    except HoldoutLockError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"frozen {args.preset} → {path}")
    return 0


def _cmd_holdout(args: argparse.Namespace) -> int:
    from xauusd_research.data.loader import holdout_slice, load_m1
    from xauusd_research.engine.backtest import run_backtest
    from xauusd_research.engine.metrics import summarize_trades
    from xauusd_research.news import load_news_calendar
    from xauusd_research.research.holdout import (
        HoldoutLockError,
        PresetNotFrozenError,
        assert_can_run_holdout,
        write_holdout_log_entry,
    )
    from xauusd_research.research.report import fmt_stats, write_summary_md, write_trades_csv

    try:
        preset, frozen = assert_can_run_holdout(args.preset)
    except (HoldoutLockError, PresetNotFrozenError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    write_holdout_log_entry(preset=preset, extra={"frozen": frozen, "status": "started"})

    full, bounds = load_m1(args.csv, mode="holdout_full")
    holdout = holdout_slice(full, bounds)
    spec = load_instrument_spec()
    news = load_news_calendar(data_start=bounds.first, data_end=bounds.last)

    lines = [f"# Hold-out one-shot: `{preset.name}`", "", f"params_hash={preset.params_hash()}", ""]
    for scenario in COST_SCENARIOS:
        res = run_backtest(holdout, preset, scenario=scenario, spec=spec, news=news)
        stats = summarize_trades(res.trades)
        lines.append(f"## {scenario.name}")
        lines.append(fmt_stats(stats))
        lines.append("")
        out_dir = Paths().reports_dir / "holdout" / preset.name
        write_trades_csv(out_dir / f"trades_{scenario.name}.csv", res.trades)

    path = Paths().reports_dir / "holdout" / preset.name / "holdout_report.md"
    write_summary_md(path, lines)
    write_holdout_log_entry(preset=preset, extra={"status": "completed", "report": str(path)})
    print(f"wrote {path}")
    print(path.read_text(encoding="utf-8"))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="xauusd", description="XAUUSD research-only toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export-data", help="MT5 read-only M1 export (Windows)")
    exp.add_argument("--years", type=float, default=2.0)
    exp.add_argument("--out", type=Path, default=None)
    exp.add_argument("--symbol", type=str, default=None)
    exp.set_defaults(func=_cmd_export_data)

    fs = sub.add_parser("fill-spec", help="Fill config/xauusd_spec.json from MT5 (Windows)")
    fs.add_argument("--symbol", type=str, default=None)
    fs.set_defaults(func=_cmd_fill_spec)

    fsp = sub.add_parser("freeze-split", help="Freeze train/val/hold-out dates once into config/split_bounds.json")
    fsp.add_argument("--csv", type=Path, default=None)
    fsp.set_defaults(func=_cmd_freeze_split)

    q = sub.add_parser("quality-report", help="Write reports/data_quality.md")
    q.add_argument("--csv", type=Path, default=None)
    q.add_argument("--out", type=Path, default=None)
    q.set_defaults(func=_cmd_quality_report)

    r = sub.add_parser("research", help="Train/validation research (hold-out locked out)")
    r.add_argument("--csv", type=Path, default=None)
    r.add_argument("--reports", type=Path, default=None)
    r.set_defaults(func=_cmd_research)

    wf = sub.add_parser("walk-forward", help="Walk-forward on train+validation only")
    wf.add_argument("--csv", type=Path, default=None)
    wf.add_argument("--preset", type=str, default=None)
    wf.add_argument("--reports", type=Path, default=None)
    wf.set_defaults(func=_cmd_walk_forward)

    rob = sub.add_parser("robustness", help="Bootstrap / MC / param stability")
    rob.add_argument("--csv", type=Path, default=None)
    rob.add_argument("--preset", type=str, default=None)
    rob.add_argument("--reports", type=Path, default=None)
    rob.set_defaults(func=_cmd_robustness)

    rep = sub.add_parser("report", help="Print reports/summary.md")
    rep.add_argument("--reports", type=Path, default=None)
    rep.set_defaults(func=_cmd_report)

    fr = sub.add_parser("freeze", help="Freeze a PASS preset before one-shot hold-out")
    fr.add_argument("--preset", required=True)
    fr.set_defaults(func=_cmd_freeze)

    nt = sub.add_parser(
        "notify-test",
        help="One-shot Telegram check using XAUUSD_TELEGRAM_* from .env (no MT5)",
    )
    nt.set_defaults(func=_cmd_notify_test)

    return p


def _cmd_notify_test(args: argparse.Namespace) -> int:
    from xauusd_research.config import Paths
    from xauusd_research.demo.telegram import run_notify_test

    return run_notify_test(root=Paths().root)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def holdout_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="xau-holdout", description="One-shot XAUUSD hold-out")
    parser.add_argument("--preset", required=True)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args(argv)
    return _cmd_holdout(args)


if __name__ == "__main__":
    raise SystemExit(main())
