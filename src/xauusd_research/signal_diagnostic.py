"""Opt-in signal-funnel diagnostic. Does not run the backtest or touch hold-out."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from xauusd_research.config import load_instrument_spec
from xauusd_research.data.resample import resample_ohlcv
from xauusd_research.engine.backtest import generate_signals
from xauusd_research.features import closed_htf_asof
from xauusd_research.indicators import atr, ema
from xauusd_research.models import empty_candles, validate_candles
from xauusd_research.research.splits import SplitBounds, load_frozen_split_bounds
from xauusd_research.sessions import SESSIONS, session_windows_utc, trading_days
from xauusd_research.strategies.base import Preset, load_presets
from xauusd_research.timeutils import localize_mt5_server_index, timeframe_delta

DIAGNOSTIC_PRESETS = ("rb_london_1_5r", "mom_ny_0_9atr")

# Files whose contents can change signal counts or the research slice.
RESULT_FILES = (
    "src/xauusd_research/data/loader.py",
    "src/xauusd_research/data/resample.py",
    "src/xauusd_research/timeutils.py",
    "src/xauusd_research/features.py",
    "src/xauusd_research/indicators.py",
    "src/xauusd_research/sessions.py",
    "src/xauusd_research/strategies/base.py",
    "src/xauusd_research/strategies/range_breakout.py",
    "src/xauusd_research/strategies/momentum.py",
    "src/xauusd_research/engine/backtest.py",
    "src/xauusd_research/research/splits.py",
    "src/xauusd_research/research/pipeline.py",
    "config/presets/rb_london_1_5r.json",
    "config/presets/mom_ny_0_9atr.json",
    "config/split_bounds.json",
    "config/xauusd_spec.json",
)


class OutOfScopeError(ValueError):
    """Raised when a frame contains rows outside train+validation."""


class AmbiguousTimestampError(ValueError):
    """Raised when timestamps are duplicated or otherwise ambiguous."""


def _reject_duplicate_timestamps(index: pd.Index, message: str = "ambiguous duplicate timestamps") -> None:
    if index.has_duplicates:
        raise AmbiguousTimestampError(message)


def _reject_mixed_offsets(values: pd.Series) -> None:
    offsets = set()
    for value in values:
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is None:
            continue
        offsets.add(stamp.utcoffset())
    if len(offsets) > 1:
        raise AmbiguousTimestampError("ambiguous mixed timestamp offsets")


class ProvenanceError(RuntimeError):
    """Raised when the original run cannot be verified."""


@dataclass
class StageCount:
    name: str
    count: int


@dataclass
class SegmentDiagnosis:
    preset: str
    split: str
    m1_count: int
    m1_start_utc: str
    m1_end_utc: str
    m5_count: int
    m15_count: int
    h1_count: int
    session_conversion_failures: int
    stages: list[StageCount] = field(default_factory=list)
    diagnostic_signals: int = 0
    production_signals: int = 0
    first_zero_stage: str = ""
    mismatch: bool = False

    def stage_map(self) -> dict[str, int]:
        return {s.name: s.count for s in self.stages}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reject_out_of_scope(frame: pd.DataFrame, bounds: SplitBounds) -> None:
    """Refuse rows at or after the validation end, or before the frozen start.

    The check looks only at timestamps. It does not slice, print, or score hold-out rows.
    """
    if frame.empty:
        return
    index = frame.index
    if index.tz is None:
        raise OutOfScopeError("scoped input must be timezone-aware UTC before the scope check")
    _reject_duplicate_timestamps(index)
    if bool((index >= bounds.validation_end).any()):
        raise OutOfScopeError("scoped input contains rows at or after validation_end")
    if bool((index < bounds.first).any()):
        raise OutOfScopeError("scoped input contains rows before the frozen data start")


def split_train_validation(
    frame: pd.DataFrame, bounds: SplitBounds
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the frozen cutoffs. Train is index < train_end; validation ends before validation_end."""
    reject_out_of_scope(frame, bounds)
    train = frame.loc[frame.index < bounds.train_end].copy()
    validation = frame.loc[
        (frame.index >= bounds.train_end) & (frame.index < bounds.validation_end)
    ].copy()
    return train, validation


def convert_scoped_frame(frame: pd.DataFrame, spec_path: Path | None = None) -> pd.DataFrame:
    """Convert a scoped raw or UTC frame with the same rules as the research loader."""
    if "datetime" in frame.columns or isinstance(frame.index, pd.DatetimeIndex):
        if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
            out = frame.copy()
            if str(out.index.tz) not in ("UTC", "UTC+00:00"):
                out.index = out.index.tz_convert("UTC")
            _reject_duplicate_timestamps(out.index)
            out = out.sort_index()
            validate_candles(out)
            return out

    spec = load_instrument_spec(spec_path)
    raw_server_time = "date" in frame.columns and "time" in frame.columns
    if "datetime" in frame.columns:
        raw_time = frame["datetime"]
    elif raw_server_time:
        raw_time = frame["date"].astype(str) + " " + frame["time"].astype(str)
    else:
        raise ValueError("scoped input needs UTC time or DATE and TIME columns")

    if "datetime" in frame.columns:
        _reject_mixed_offsets(raw_time)
    if raw_server_time:
        source_stamps = frame["date"].astype(str) + " " + frame["time"].astype(str)
        _reject_duplicate_timestamps(pd.Index(source_stamps))
    try:
        dt = pd.to_datetime(raw_time, errors="raise", utc=False)
    except (ValueError, TypeError) as exc:
        if "Mixed timezones" in str(exc):
            raise AmbiguousTimestampError("ambiguous mixed timestamp offsets") from exc
        raise
    if getattr(dt.dt, "tz", None) is not None:
        index = pd.DatetimeIndex(dt).tz_convert("UTC")
    elif raw_server_time:
        index = localize_mt5_server_index(
            pd.DatetimeIndex(dt),
            server_timezone=spec.server_timezone,
            server_dst_rule=spec.server_dst_rule,
        )
    else:
        raise ValueError("UTC datetime values must include an explicit offset")
    cols = {c.lower(): c for c in frame.columns}
    def col(*names: str) -> str:
        for name in names:
            if name in cols:
                return cols[name]
        raise ValueError(f"scoped input missing one of {names}")

    spread = frame[col("spread")].astype("float64")
    if "date" in cols:
        # Raw MT5 spread is in points. A scoped UTC frame already stores price spread.
        spread = spread * float(spec.point)
    out = pd.DataFrame(
        {
            "open": frame[col("open")].astype("float64").to_numpy(),
            "high": frame[col("high")].astype("float64").to_numpy(),
            "low": frame[col("low")].astype("float64").to_numpy(),
            "close": frame[col("close")].astype("float64").to_numpy(),
            "tick_volume": (
                frame[col("tick_volume", "tickvol")].astype("float64").to_numpy()
                if any(n in cols for n in ("tick_volume", "tickvol"))
                else 0.0
            ),
            "spread": spread.to_numpy(),
        },
        index=index,
    )
    out.index.name = "time"
    _reject_duplicate_timestamps(out.index, "ambiguous timestamps collide after UTC conversion")
    out = out.sort_index()
    validate_candles(out)
    return out


def load_scoped_csv(path: Path, spec_path: Path | None = None) -> pd.DataFrame:
    """Read only the caller-supplied scoped file. Never opens the full M1 export."""
    with path.open(encoding="utf-8", errors="replace") as fh:
        head = fh.read(4096)
    sep = "\t" if head.count("\t") > head.count(",") else ","
    raw = pd.read_csv(path, sep=sep)
    raw = raw.rename(columns={c: c.strip().lower() for c in raw.columns})
    if "time" in raw.columns and "datetime" not in raw.columns and "date" not in raw.columns:
        raw = raw.rename(columns={"time": "datetime"})
        return convert_scoped_frame(raw, spec_path)
    return convert_scoped_frame(raw, spec_path)


def _span(frame: pd.DataFrame) -> tuple[str, str]:
    if frame.empty:
        return "", ""
    return frame.index[0].isoformat(), frame.index[-1].isoformat()


def _first_zero(stages: list[StageCount]) -> str:
    for stage in stages:
        if stage.count == 0:
            return stage.name
    return ""


def _coverage(m5: pd.DataFrame, preset: Preset) -> dict[str, int]:
    session = SESSIONS[preset.session]
    failures = 0
    days_range = 0
    range_bars = 0
    days_entry = 0
    entry_bars = 0
    days = trading_days(m5.index) if len(m5.index) else []
    for day in days:
        try:
            range_start, range_end, entry_start, entry_end = session_windows_utc(
                day, session, use_alt=preset.use_alt_window
            )
        except Exception:
            failures += 1
            continue
        ranged = m5.loc[(m5.index >= range_start) & (m5.index < range_end)]
        entered = m5.loc[(m5.index >= entry_start) & (m5.index < entry_end)]
        if not ranged.empty:
            days_range += 1
            range_bars += int(len(ranged))
        if not entered.empty:
            days_entry += 1
            entry_bars += int(len(entered))
    return {
        "trading_days": len(days),
        "session_conversion_failures": failures,
        "session_windows_ok": len(days) - failures,
        "days_with_range_bars": days_range,
        "range_bars": range_bars,
        "days_with_entry_bars": days_entry,
        "entry_bars": entry_bars,
    }


def _count_range_breakout(m5: pd.DataFrame, m15: pd.DataFrame, preset: Preset) -> tuple[list[StageCount], int]:
    session = SESSIONS[preset.session]
    m5_atr = atr(m5, 14) if not m5.empty else pd.Series(dtype="float64")
    m15_atr = atr(m15, 14) if not m15.empty else pd.Series(dtype="float64")
    m15_ema50 = ema(m15["close"], 50) if not m15.empty else pd.Series(dtype="float64")
    bar_delta = timeframe_delta("M5")
    inside = 0
    m5_atr_ok = 0
    m15_atr_ok = 0
    atr_ready = 0
    beyond = 0
    after_first = 0
    after_slope = 0
    positive_stop = 0
    emitted = 0

    days = trading_days(m5.index) if len(m5.index) else []
    for day in days:
        try:
            range_start, range_end, entry_start, entry_end = session_windows_utc(
                day, session, use_alt=preset.use_alt_window
            )
        except Exception:
            continue
        range_bars = m5.loc[(m5.index >= range_start) & (m5.index < range_end)]
        if range_bars.empty:
            continue
        hi = float(range_bars["high"].max())
        lo = float(range_bars["low"].min())
        fired_long = False
        fired_short = False
        entry_bars = m5.loc[(m5.index >= entry_start) & (m5.index < entry_end)]
        for ts, row in entry_bars.iterrows():
            decision_time = ts + bar_delta
            if decision_time > entry_end:
                continue
            inside += 1
            a5 = m5_atr.asof(ts)
            a15 = closed_htf_asof(m15_atr, "M15", decision_time)
            if not pd.isna(a5) and float(a5) > 0:
                m5_atr_ok += 1
            if not pd.isna(a15) and float(a15) > 0:
                m15_atr_ok += 1
            if pd.isna(a15) or pd.isna(a5) or a15 <= 0 or a5 <= 0:
                continue
            atr_ready += 1
            buffer = preset.buffer_atr_k * float(a15)
            direction = None
            if float(row["close"]) > hi + buffer:
                direction = "long"
            elif float(row["close"]) < lo - buffer:
                direction = "short"
            else:
                continue
            beyond += 1
            if direction == "long" and fired_long and not preset.allow_breakout_reentry_after_stop:
                continue
            if direction == "short" and fired_short and not preset.allow_breakout_reentry_after_stop:
                continue
            after_first += 1
            if preset.use_m15_ema50_slope_filter:
                e_now = closed_htf_asof(m15_ema50, "M15", decision_time)
                e_prev = closed_htf_asof(
                    m15_ema50, "M15", decision_time - pd.Timedelta(minutes=15 * preset.slope_lookback)
                )
                if pd.isna(e_now) or pd.isna(e_prev):
                    continue
                slope = float(e_now) - float(e_prev)
                if direction == "long" and slope <= 0:
                    continue
                if direction == "short" and slope >= 0:
                    continue
            after_slope += 1
            close = float(row["close"])
            if direction == "long":
                dist_opp = close - lo
                dist_atr = preset.stop_atr_mult * float(a5)
                stop_dist = min(dist_opp, dist_atr, preset.max_stop_atr * float(a5))
                if stop_dist <= 0:
                    continue
                fired_long = True
            else:
                dist_opp = hi - close
                dist_atr = preset.stop_atr_mult * float(a5)
                stop_dist = min(dist_opp, dist_atr, preset.max_stop_atr * float(a5))
                if stop_dist <= 0:
                    continue
                fired_short = True
            positive_stop += 1
            emitted += 1

    stages = [
        StageCount("entry_bars_closed_inside_window", inside),
        StageCount("bars_with_m5_atr", m5_atr_ok),
        StageCount("bars_with_closed_m15_atr", m15_atr_ok),
        StageCount("bars_with_atr_ready", atr_ready),
        StageCount("bars_beyond_range_buffer", beyond),
        StageCount("bars_after_first_signal_rule", after_first),
        StageCount("bars_after_slope_filter", after_slope),
        StageCount("bars_with_positive_stop", positive_stop),
        StageCount("diagnostic_signals", emitted),
    ]
    return stages, emitted


def _count_momentum(
    m5: pd.DataFrame, m15: pd.DataFrame, h1: pd.DataFrame, preset: Preset
) -> tuple[list[StageCount], int]:
    session = SESSIONS[preset.session]
    m5_atr = atr(m5, 14) if not m5.empty else pd.Series(dtype="float64")
    h1_ema50 = ema(h1["close"], 50) if not h1.empty else pd.Series(dtype="float64")
    m15_ema50 = ema(m15["close"], 50) if not m15.empty else pd.Series(dtype="float64")
    bar_delta = timeframe_delta("M5")
    inside = 0
    m5_atr_ok = 0
    h1_ok = 0
    features_ready = 0
    wide_enough = 0
    positive_range = 0
    directional = 0
    after_slope = 0
    positive_stop = 0
    emitted = 0

    days = trading_days(m5.index) if len(m5.index) else []
    for day in days:
        try:
            _, _, entry_start, entry_end = session_windows_utc(
                day, session, use_alt=preset.use_alt_window
            )
        except Exception:
            continue
        entry_bars = m5.loc[(m5.index >= entry_start) & (m5.index < entry_end)]
        for ts, row in entry_bars.iterrows():
            decision_time = ts + bar_delta
            if decision_time > entry_end:
                continue
            inside += 1
            a5 = m5_atr.asof(ts)
            h_e50 = closed_htf_asof(h1_ema50, "H1", decision_time)
            if not pd.isna(a5) and float(a5) > 0:
                m5_atr_ok += 1
            if not pd.isna(h_e50):
                h1_ok += 1
            if pd.isna(a5) or pd.isna(h_e50) or float(a5) <= 0:
                continue
            features_ready += 1
            bar_range = float(row["high"] - row["low"])
            if bar_range < preset.range_atr_x * float(a5):
                continue
            wide_enough += 1
            if bar_range <= 0:
                continue
            positive_range += 1
            close = float(row["close"])
            pos = (close - float(row["low"])) / bar_range
            direction = None
            if pos >= 1.0 - preset.close_percentile and close > float(h_e50):
                direction = "long"
            elif pos <= preset.close_percentile and close < float(h_e50):
                direction = "short"
            else:
                continue
            directional += 1
            if preset.use_m15_ema50_slope_filter:
                e_now = closed_htf_asof(m15_ema50, "M15", decision_time)
                e_prev = closed_htf_asof(
                    m15_ema50, "M15", decision_time - pd.Timedelta(minutes=15 * preset.slope_lookback)
                )
                if pd.isna(e_now) or pd.isna(e_prev):
                    continue
                slope = float(e_now) - float(e_prev)
                if direction == "long" and slope <= 0:
                    continue
                if direction == "short" and slope >= 0:
                    continue
            after_slope += 1
            stop_dist = preset.momentum_stop_atr * float(a5)
            if stop_dist <= 0:
                continue
            positive_stop += 1
            emitted += 1

    stages = [
        StageCount("entry_bars_closed_inside_window", inside),
        StageCount("bars_with_m5_atr", m5_atr_ok),
        StageCount("bars_with_closed_h1_ema50", h1_ok),
        StageCount("bars_with_features_ready", features_ready),
        StageCount("bars_with_range_at_least_atr_multiple", wide_enough),
        StageCount("bars_with_positive_bar_range", positive_range),
        StageCount("bars_matching_close_percentile_and_h1_trend", directional),
        StageCount("bars_after_slope_filter", after_slope),
        StageCount("bars_with_positive_stop", positive_stop),
        StageCount("diagnostic_signals", emitted),
    ]
    return stages, emitted


def diagnose_segment(m1: pd.DataFrame, preset: Preset, split: str) -> SegmentDiagnosis:
    """Warm up this segment alone, then count each signal stage."""
    if m1.empty:
        m5 = empty_candles()
        m15 = empty_candles()
        h1 = empty_candles()
    else:
        validate_candles(m1)
        m5 = resample_ohlcv(m1, "M5")
        m15 = resample_ohlcv(m1, "M15")
        h1 = resample_ohlcv(m1, "H1")

    production = generate_signals(preset, m5, m15, h1) if not m1.empty else []
    cover = _coverage(m5, preset) if not m5.empty else {
        "trading_days": 0,
        "session_conversion_failures": 0,
        "session_windows_ok": 0,
        "days_with_range_bars": 0,
        "range_bars": 0,
        "days_with_entry_bars": 0,
        "entry_bars": 0,
    }
    start, end = _span(m1)
    stages = [
        StageCount("m1_bars", int(len(m1))),
        StageCount("m5_bars", int(len(m5))),
        StageCount("m15_bars", int(len(m15))),
        StageCount("h1_bars", int(len(h1))),
        StageCount("trading_days", cover["trading_days"]),
        StageCount("session_windows_ok", cover["session_windows_ok"]),
        StageCount("days_with_range_bars", cover["days_with_range_bars"]),
        StageCount("range_bars", cover["range_bars"]),
        StageCount("days_with_entry_bars", cover["days_with_entry_bars"]),
        StageCount("entry_bars", cover["entry_bars"]),
    ]
    if preset.family == "range_breakout":
        rule_stages, emitted = _count_range_breakout(m5, m15, preset) if not m1.empty else (
            [
                StageCount("entry_bars_closed_inside_window", 0),
                StageCount("bars_with_m5_atr", 0),
                StageCount("bars_with_closed_m15_atr", 0),
                StageCount("bars_with_atr_ready", 0),
                StageCount("bars_beyond_range_buffer", 0),
                StageCount("bars_after_first_signal_rule", 0),
                StageCount("bars_after_slope_filter", 0),
                StageCount("bars_with_positive_stop", 0),
                StageCount("diagnostic_signals", 0),
            ],
            0,
        )
    elif preset.family == "momentum":
        rule_stages, emitted = _count_momentum(m5, m15, h1, preset) if not m1.empty else (
            [
                StageCount("entry_bars_closed_inside_window", 0),
                StageCount("bars_with_m5_atr", 0),
                StageCount("bars_with_closed_h1_ema50", 0),
                StageCount("bars_with_features_ready", 0),
                StageCount("bars_with_range_at_least_atr_multiple", 0),
                StageCount("bars_with_positive_bar_range", 0),
                StageCount("bars_matching_close_percentile_and_h1_trend", 0),
                StageCount("bars_after_slope_filter", 0),
                StageCount("bars_with_positive_stop", 0),
                StageCount("diagnostic_signals", 0),
            ],
            0,
        )
    else:
        raise ValueError(f"diagnostic does not cover family {preset.family}")
    stages.extend(rule_stages)
    production_n = len(production)
    stages.append(StageCount("production_signals", production_n))
    return SegmentDiagnosis(
        preset=preset.name,
        split=split,
        m1_count=int(len(m1)),
        m1_start_utc=start,
        m1_end_utc=end,
        m5_count=int(len(m5)),
        m15_count=int(len(m15)),
        h1_count=int(len(h1)),
        session_conversion_failures=cover["session_conversion_failures"],
        stages=stages,
        diagnostic_signals=emitted,
        production_signals=production_n,
        first_zero_stage=_first_zero(stages),
        mismatch=emitted != production_n,
    )


def diagnose_presets(
    frame: pd.DataFrame,
    bounds: SplitBounds,
    presets: list[Preset],
) -> list[SegmentDiagnosis]:
    train, validation = split_train_validation(frame, bounds)
    wanted = {p.name: p for p in presets}
    results: list[SegmentDiagnosis] = []
    for name in DIAGNOSTIC_PRESETS:
        if name not in wanted:
            raise ValueError(f"preset {name} is not available")
        preset = wanted[name]
        results.append(diagnose_segment(train, preset, "train"))
        results.append(diagnose_segment(validation, preset, "validation"))
    return results


def format_markdown(results: list[SegmentDiagnosis]) -> str:
    lines = [
        "| preset | split | M1 | UTC span | M5 | M15 | H1 | session failures | diagnostic signals | production signals | first zero stage | mismatch |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in results:
        span = f"{row.m1_start_utc} → {row.m1_end_utc}" if row.m1_count else ""
        first = row.first_zero_stage or "none"
        if row.mismatch:
            first = f"mismatch:{first}" if row.first_zero_stage else "mismatch"
        lines.append(
            f"| {row.preset} | {row.split} | {row.m1_count} | {span} | {row.m5_count} | "
            f"{row.m15_count} | {row.h1_count} | {row.session_conversion_failures} | "
            f"{row.diagnostic_signals} | {row.production_signals} | {first} | "
            f"{'yes' if row.mismatch else 'no'} |"
        )
    lines.append("")
    for row in results:
        detail = ", ".join(f"{s.name}={s.count}" for s in row.stages)
        lines.append(f"- {row.preset} {row.split}: {detail}")
    return "\n".join(lines) + "\n"


def verify_provenance(repo: Path, provenance: dict[str, Any], *, revision: str, dirty_paths: list[str]) -> list[str]:
    """Return the missing or mismatched provenance items. Empty means verified."""
    missing: list[str] = []
    expected_rev = str(provenance.get("code_revision") or "")
    if not expected_rev:
        missing.append("original run code revision is not recorded")
    else:
        import subprocess

        known = subprocess.run(
            ["git", "cat-file", "-e", f"{expected_rev}^{{commit}}"],
            cwd=repo,
            capture_output=True,
            text=True,
        )
        if known.returncode != 0:
            missing.append("original run code revision is not present")
        # The diagnostic commit changes HEAD, so result identity is checked by file hash below.
        _ = revision

    affecting = sorted(p for p in dirty_paths if p in RESULT_FILES)
    recorded_dirty = provenance.get("local_changes_affecting_results")
    if recorded_dirty is None:
        missing.append("local changes that affect results were not recorded for the original run")
    elif sorted(affecting) != sorted(recorded_dirty):
        missing.append("local changes that affect results differ from the original run")

    recorded_hashes = provenance.get("result_file_sha256") or {}
    for rel in RESULT_FILES:
        path = repo / rel
        if rel not in recorded_hashes:
            missing.append(f"result file identity is missing for {rel}")
        elif not path.is_file() or file_sha256(path) != recorded_hashes[rel]:
            missing.append(f"result file identity does not match for {rel}")

    scoped = provenance.get("scoped_input")
    expected_hash = provenance.get("scoped_input_sha256")
    if not scoped or not expected_hash:
        missing.append("verified train+validation input identity is missing")
    else:
        scoped_path = Path(scoped)
        if not scoped_path.is_file():
            missing.append("verified train+validation input is missing")
        elif file_sha256(scoped_path) != expected_hash:
            missing.append("scoped input identity does not match the recorded hash")

    spec_path = repo / "config" / "xauusd_spec.json"
    if not spec_path.is_file():
        missing.append("broker timestamp settings are missing")
    else:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if provenance.get("server_timezone") != spec.get("server_timezone") or provenance.get(
            "server_dst_rule"
        ) != spec.get("server_dst_rule"):
            missing.append("broker timestamp handling does not match the recorded settings")

    presets = provenance.get("preset_sha256") or {}
    for name in DIAGNOSTIC_PRESETS:
        path = repo / "config" / "presets" / f"{name}.json"
        if name not in presets:
            missing.append(f"preset values for {name} were not recorded")
        elif not path.is_file() or file_sha256(path) != presets[name]:
            missing.append(f"preset values for {name} do not match the original run")

    bounds_path = repo / "config" / "split_bounds.json"
    if not bounds_path.is_file():
        missing.append("frozen split cutoffs are missing")
    else:
        bounds = json.loads(bounds_path.read_text(encoding="utf-8"))
        if bounds.get("status") != "FROZEN":
            missing.append("split cutoffs are not frozen")
        elif (
            provenance.get("train_end") != bounds.get("train_end")
            or provenance.get("validation_end") != bounds.get("validation_end")
        ):
            missing.append("frozen split cutoffs do not match the original run")
    return missing


def _not_run(reason: str) -> int:
    print("NOT RUN")
    print(reason)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m xauusd_research.signal_diagnostic",
        description="Opt-in zero-signal funnel. Does not run the backtest.",
    )
    parser.add_argument("--scoped-input", type=Path, default=None)
    parser.add_argument("--provenance", type=Path, default=None)
    parser.add_argument("--repo", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.scoped_input is None:
        return _not_run("missing input: verified train+validation scoped input was not supplied")
    if args.provenance is None or not args.provenance.is_file():
        return _not_run("missing input: original-run provenance record was not supplied")

    repo = args.repo or Path(__file__).resolve().parents[2]
    try:
        provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _not_run("missing input: original-run provenance record could not be read")
    recorded_scoped = provenance.get("scoped_input")
    if not recorded_scoped:
        return _not_run("missing input: verified train+validation input identity is missing")
    if Path(recorded_scoped).resolve() != args.scoped_input.resolve():
        return _not_run("missing input: supplied scoped input is not the verified train+validation file")

    import subprocess

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
    dirty_paths = []
    for line in dirty.splitlines():
        if len(line) > 3:
            dirty_paths.append(line[3:].strip())
    problems = verify_provenance(repo, provenance, revision=revision, dirty_paths=dirty_paths)
    if problems:
        return _not_run("missing input: " + "; ".join(problems))

    try:
        bounds = load_frozen_split_bounds(repo / "config" / "split_bounds.json")
        frame = load_scoped_csv(args.scoped_input, repo / "config" / "xauusd_spec.json")
        reject_out_of_scope(frame, bounds)
    except OutOfScopeError as exc:
        print(f"rejected: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        return _not_run(f"missing input: scoped input or frozen split could not be verified ({exc})")
    if frame.empty or frame.index[0] != bounds.first:
        return _not_run("missing input: scoped input does not start at the frozen data start")
    if frame.index[-1] < bounds.validation_end - pd.Timedelta(days=3):
        return _not_run("missing input: scoped input ends before the validation cutoff")
    presets = load_presets(repo / "config" / "presets")
    results = diagnose_presets(frame, bounds, presets)
    print(format_markdown(results), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
