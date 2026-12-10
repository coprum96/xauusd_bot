"""Trace production signals into trades and skip reasons. Does not change strategy logic."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xauusd_research.config import COST_SCENARIOS, Paths, ResearchDefaults, load_instrument_spec
from xauusd_research.data.resample import resample_ohlcv
from xauusd_research.engine.backtest import generate_signals, run_backtest
from xauusd_research.news import load_news_calendar
from xauusd_research.research.splits import load_frozen_split_bounds
from xauusd_research.signal_diagnostic import split_train_validation
from xauusd_research.strategies.base import Preset, load_presets

PRESETS = ("rb_london_1_5r", "mom_ny_0_9atr")


def _load_funnel():
    path = Path(__file__).resolve().parent / "diagnose_signals.py"
    spec = importlib.util.spec_from_file_location("diagnose_signals", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def account_signals(signals_seen: int, n_trades: int, n_skips: int) -> tuple[bool, str]:
    """Return whether every seen signal became a trade or a skip."""
    if signals_seen == n_trades + n_skips:
        return True, ""
    return (
        False,
        f"WARNING: signals_seen {signals_seen} != trades {n_trades} + skips {n_skips}",
    )


def describe_segment(segment: pd.DataFrame, name: str) -> str:
    """One-line summary of a segment. Does not raise."""
    n = len(segment)
    tz = getattr(segment.index, "tz", None)
    first = segment.index[0] if n else ""
    last = segment.index[-1] if n else ""
    close_nan = int(segment["close"].isna().sum()) if n and "close" in segment.columns else 0
    return f"{name}: rows={n} tz={tz} first={first} last={last} close_nan={close_nan}"


def assert_segment_ready(segment: pd.DataFrame, name: str) -> str:
    """Refuse a segment that cannot produce signals. Returns a one-line summary."""
    summary = describe_segment(segment, name)
    print(summary, flush=True)
    if segment.empty:
        raise ValueError(f"{summary}: {name} is empty")
    tz = getattr(segment.index, "tz", None)
    if tz is None or str(tz) not in ("UTC", "UTC+00:00"):
        raise ValueError(f"{summary}: {name} index is not timezone-aware UTC (tz={tz})")
    n = len(segment)
    for col in ("open", "high", "low", "close"):
        if col not in segment.columns:
            raise ValueError(f"{summary}: {name} is missing column {col}")
        missing = int(segment[col].isna().sum())
        if missing / n > 0.001:
            raise ValueError(
                f"{summary}: {name} {col} is NaN for {missing}/{n} rows, more than 0.1%"
            )
    return summary


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def settings_hash(preset: Preset) -> str:
    payload = {
        "preset": preset.to_dict(),
        "scenario": COST_SCENARIOS[0].name,
        "settings": asdict(ResearchDefaults()),
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def funnel_production_counts(path: Path) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    if not path.is_file():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[2] == "production_signals":
            counts[(parts[0], parts[1])] = int(parts[3])
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execution diagnostic for zero trades")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--spec", type=Path, default=None)
    parser.add_argument("--bounds", type=Path, default=None)
    parser.add_argument("--funnel", type=Path, default=ROOT / "reports" / "signal_funnel.txt")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "execution_diagnostic.txt")
    args = parser.parse_args(argv)

    csv_path = args.csv or Paths().data_csv
    if not csv_path.is_file():
        text = "real data is not in the repo\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(text, end="")
        return 2

    spec_path = args.spec or Paths().spec_json
    bounds_path = args.bounds or Paths().split_bounds_json
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        args.out.unlink()

    try:
        text = _run(csv_path, spec_path, bounds_path, args.funnel)
    except Exception as exc:
        failed = f"FAILED: {exc}\n"
        args.out.write_text(failed, encoding="utf-8")
        print(failed, end="")
        raise

    args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def _run(csv_path: Path, spec_path: Path, bounds_path: Path, funnel_path: Path) -> str:
    funnel_loader = _load_funnel()
    bounds = load_frozen_split_bounds(bounds_path)
    frame = funnel_loader.load_train_validation(csv_path, spec_path, bounds)
    train, validation = split_train_validation(frame, bounds)

    spec = load_instrument_spec(spec_path)
    news = load_news_calendar(data_start=bounds.first, data_end=bounds.validation_end)
    presets = {p.name: p for p in load_presets()}
    funnel = funnel_production_counts(funnel_path)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()

    with csv_path.open(encoding="utf-8") as fh:
        csv_rows = sum(1 for _ in fh) - 1

    lines = [
        "Execution diagnostic (train and validation only)",
        f"git commit: {sha}",
        f"git dirty: {'yes' if dirty else 'no'}",
        f"input CSV: {csv_path}",
        f"input SHA256: {file_sha256(csv_path)}",
        f"CSV rows: {csv_rows}",
        f"research rows: {len(frame)}",
        f"research date range: {frame.index[0]} -> {frame.index[-1]}",
        f"research rows with missing close: {int(frame['close'].isna().sum())}",
        f"frozen train_end: {bounds.train_end}",
        f"frozen validation_end: {bounds.validation_end}",
        f"frozen data_first: {bounds.first}",
        f"frozen data_last: {bounds.last}",
        assert_segment_ready(train, "train"),
        assert_segment_ready(validation, "validation"),
        "",
    ]

    for name in PRESETS:
        preset = presets[name]
        lines.append(f"preset {name} settings hash: {settings_hash(preset)}")
        lines.append(f"preset {name} params hash: {preset.params_hash()}")
        for split, segment in (("train", train), ("validation", validation)):
            assert_segment_ready(segment, f"{name} {split}")
            m5 = resample_ohlcv(segment, "M5")
            m15 = resample_ohlcv(segment, "M15")
            h1 = resample_ohlcv(segment, "H1")
            generated = len(generate_signals(preset, m5, m15, h1))
            result = run_backtest(
                segment,
                preset,
                scenario=COST_SCENARIOS[0],
                spec=spec,
                news=news,
            )
            if generated != result.signals_seen:
                raise RuntimeError(
                    f"{name} {split}: generate_signals={generated} != signals_seen={result.signals_seen}"
                )
            reasons = Counter(skip.reason for skip in result.skips)
            n_trades = len(result.trades)
            n_skips = len(result.skips)
            ok, warning = account_signals(result.signals_seen, n_trades, n_skips)
            funnel_n = funnel.get((name, split))
            lines.append(
                f"{name} {split}: generate_signals={generated} signals_seen={result.signals_seen} "
                f"trades={n_trades} skips={n_skips}"
            )
            if reasons:
                for reason, count in sorted(reasons.items()):
                    lines.append(f"  skip {reason}: {count}")
            else:
                lines.append("  skip reasons: none")
            lines.append(
                f"  signals_seen = trades + skips: {'yes' if ok else 'no'}"
            )
            if warning:
                lines.append(f"  {warning}")
            if not ok:
                raise RuntimeError(warning)
            if funnel_n is None:
                lines.append("  funnel production_signals: missing")
            else:
                lines.append(
                    f"  funnel production_signals={funnel_n} difference={result.signals_seen - funnel_n}"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
