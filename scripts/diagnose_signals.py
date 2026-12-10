"""Count signal-funnel stages on frozen train and validation data. Does not change strategy rules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xauusd_research.config import ResearchDefaults, load_instrument_spec
from xauusd_research.costs import expanding_typical_spread, typical_spread_at
from xauusd_research.data.loader import _normalize_columns
from xauusd_research.data.resample import resample_ohlcv
from xauusd_research.engine.backtest import generate_signals
from xauusd_research.research.splits import SplitBounds, load_frozen_split_bounds
from xauusd_research.sessions import SESSIONS, is_friday_late_israel, minutes_after_entry_open, session_windows_utc
from xauusd_research.signal_diagnostic import diagnose_segment, split_train_validation
from xauusd_research.strategies.base import Preset, load_presets
from xauusd_research.timeutils import localize_mt5_server_index, timeframe_delta


def _load_bounds(path: Path) -> SplitBounds:
    return load_frozen_split_bounds(path)


def load_train_validation(csv_path: Path, spec_path: Path, bounds: SplitBounds) -> pd.DataFrame:
    """Read the export, convert server time to UTC, and keep train+validation only."""
    with csv_path.open(encoding="utf-8", errors="replace") as fh:
        head = fh.read(4096)
    sep = "\t" if head.count("\t") > head.count(",") else ","
    frame = pd.read_csv(csv_path, sep=sep)
    frame = _normalize_columns(frame)
    spec = load_instrument_spec(spec_path)
    dt = pd.to_datetime(frame["datetime"], errors="raise")
    if getattr(dt.dt, "tz", None) is not None:
        index = pd.DatetimeIndex(dt).tz_convert("UTC")
    else:
        index = localize_mt5_server_index(
            pd.DatetimeIndex(dt),
            server_timezone=spec.server_timezone,
            server_dst_rule=spec.server_dst_rule,
        )
    out = pd.DataFrame(
        {
            "open": frame["open"].astype("float64").to_numpy(),
            "high": frame["high"].astype("float64").to_numpy(),
            "low": frame["low"].astype("float64").to_numpy(),
            "close": frame["close"].astype("float64").to_numpy(),
            "tick_volume": frame["tick_volume"].astype("float64").to_numpy()
            if "tick_volume" in frame.columns
            else 0.0,
            "spread": frame["spread"].astype("float64").to_numpy() * float(spec.point),
        },
        index=index,
    )
    out.index.name = "time"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    # Drop hold-out rows before any signal count. They are not inspected.
    return out.loc[out.index < bounds.validation_end].copy()


def _spread_counts(m1: pd.DataFrame, preset: Preset, spec) -> tuple[int, int, int, int]:
    defaults = ResearchDefaults()
    m5 = resample_ohlcv(m1, "M5")
    m15 = resample_ohlcv(m1, "M15")
    h1 = resample_ohlcv(m1, "H1")
    signals = generate_signals(preset, m5, m15, h1)
    typical_series = expanding_typical_spread(m1)
    spread_frac = (
        preset.spread_fraction_of_stop
        if preset.spread_fraction_of_stop is not None
        else defaults.spread_fraction_of_stop
    )
    session_pass = 0
    session_reject = 0
    spread_pass = 0
    spread_reject = 0
    session_def = SESSIONS[preset.session]
    for sig in signals:
        day_israel = sig.signal_time.tz_convert("Asia/Jerusalem").normalize()
        try:
            _, _, entry_start, _ = session_windows_utc(
                day_israel, session_def, use_alt=preset.use_alt_window
            )
        except Exception:
            session_reject += 1
            continue
        if minutes_after_entry_open(sig.signal_time, entry_start) < defaults.avoid_first_minutes_after_open:
            session_reject += 1
            continue
        if defaults.avoid_friday_late and is_friday_late_israel(sig.signal_time):
            session_reject += 1
            continue
        session_pass += 1
        signal_close = sig.signal_time + timeframe_delta("M5")
        idx = int(m1.index.searchsorted(signal_close, side="left"))
        if idx >= len(m1.index):
            spread_reject += 1
            continue
        entry_time = m1.index[idx]
        spread_here = float(m1.loc[entry_time, "spread"])
        stop_dist = abs(sig.stop_distance)
        typical = typical_spread_at(typical_series, entry_time, fallback=spread_here)
        if stop_dist <= 0 or spread_here > spread_frac * stop_dist:
            spread_reject += 1
            continue
        if stop_dist < defaults.min_stop_vs_typical_spread * max(typical, 1e-12):
            spread_reject += 1
            continue
        spread_pass += 1
    return session_pass, session_reject, spread_pass, spread_reject


def _rows_for(segment: pd.DataFrame, preset: Preset, split: str, spec) -> list[str]:
    row = diagnose_segment(segment, preset, split)
    lines = []
    prev = None
    for stage in row.stages:
        rejected = 0 if prev is None else max(prev - stage.count, 0)
        lines.append(
            f"{preset.name:28} {split:11} {stage.name:42} {stage.count:10d} {rejected:10d}"
        )
        prev = stage.count
    session_pass, session_reject, spread_pass, spread_reject = _spread_counts(segment, preset, spec)
    lines.append(
        f"{preset.name:28} {split:11} {'session_filter':42} {session_pass:10d} {session_reject:10d}"
    )
    lines.append(
        f"{preset.name:28} {split:11} {'spread_filter':42} {spread_pass:10d} {spread_reject:10d}"
    )
    lines.append(
        f"{preset.name:28} {split:11} {'production_mismatch':42} {int(row.mismatch):10d} {0:10d}"
    )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Signal funnel counts on train and validation")
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "XAUUSD_M1.csv")
    parser.add_argument("--spec", type=Path, default=ROOT / "config" / "xauusd_spec.json")
    parser.add_argument("--bounds", type=Path, default=ROOT / "config" / "split_bounds.json")
    parser.add_argument("--presets", type=Path, default=ROOT / "config" / "presets")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "signal_funnel.txt")
    args = parser.parse_args(argv)

    if not args.csv.is_file():
        print("real data is not available")
        return 2
    bounds = _load_bounds(args.bounds)
    spec = load_instrument_spec(args.spec)
    frame = load_train_validation(args.csv, args.spec, bounds)
    train, validation = split_train_validation(frame, bounds)
    presets = load_presets(args.presets)

    lines = [
        "Signal funnel (train and validation only)",
        "session_filter and spread_filter count the same thresholds as the backtest, without replaying news blackout, position limits, or loss caps",
        f"timezone: UTC internally; server time converted with {spec.server_timezone} and DST rule {spec.server_dst_rule}",
        f"train bars: {len(train)}  range: {train.index[0] if len(train) else ''} -> {train.index[-1] if len(train) else ''}",
        f"validation bars: {len(validation)}  range: {validation.index[0] if len(validation) else ''} -> {validation.index[-1] if len(validation) else ''}",
        f"train_end: {bounds.train_end}  validation_end: {bounds.validation_end}",
        "",
        f"{'preset':28} {'split':11} {'stage':42} {'passed':>10} {'rejected':>10}",
    ]
    for preset in presets:
        if preset.family not in {"range_breakout", "momentum", "trend_pullback"}:
            continue
        if preset.family == "trend_pullback":
            # Count production signals only; the stage diagnostic covers the two requested families.
            for split, segment in (("train", train), ("validation", validation)):
                m5 = resample_ohlcv(segment, "M5")
                m15 = resample_ohlcv(segment, "M15")
                h1 = resample_ohlcv(segment, "H1")
                n = len(generate_signals(preset, m5, m15, h1))
                lines.append(
                    f"{preset.name:28} {split:11} {'production_signals':42} {n:10d} {0:10d}"
                )
            continue
        lines.extend(_rows_for(train, preset, "train", spec))
        lines.extend(_rows_for(validation, preset, "validation", spec))

    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
