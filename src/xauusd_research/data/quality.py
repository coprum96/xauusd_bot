"""Data quality report for XAUUSD M1. Flags issues; does not silently delete spikes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from xauusd_research.config import Paths, ResearchDefaults
from xauusd_research.timeutils import timeframe_delta, utc_to_mt5_server_wall


def _atr_proxy(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = frame["close"].shift(1)
    tr = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def analyze_quality(
    m1: pd.DataFrame,
    *,
    server_timezone: str,
    server_dst_rule: str | None = None,
) -> dict:
    defaults = ResearchDefaults()
    warnings: list[str] = []
    n = len(m1)
    if n == 0:
        return {"warnings": ["EMPTY DATA"], "n_bars": 0}

    diffs = m1.index.to_series().diff().dropna()
    expected = timeframe_delta("M1")
    if server_dst_rule is None:
        from xauusd_research.config import load_instrument_spec

        server_dst_rule = load_instrument_spec().server_dst_rule

    # Classify gaps
    gaps = diffs[diffs > expected]
    weekend_gaps = 0
    daily_break_gaps = 0
    other_gaps = 0
    other_gap_examples: list[str] = []
    for ts, delta in gaps.items():
        prev = ts - delta
        # weekend: Friday night → Sunday night (server time)
        prev_s = utc_to_mt5_server_wall(
            prev, server_timezone=server_timezone, server_dst_rule=server_dst_rule
        )
        ts_s = utc_to_mt5_server_wall(
            ts, server_timezone=server_timezone, server_dst_rule=server_dst_rule
        )
        if prev_s.weekday() == 4 and ts_s.weekday() == 6:
            weekend_gaps += 1
            continue
        # daily break around 23:00 server time
        if prev_s.hour >= 22 and ts_s.hour <= 1 and delta <= pd.Timedelta(hours=2):
            daily_break_gaps += 1
            continue
        other_gaps += 1
        if len(other_gap_examples) < 10:
            other_gap_examples.append(f"{prev.isoformat()} → {ts.isoformat()} ({delta})")

    dupes = int(m1.index.duplicated().sum())
    zero_vol = int((m1["tick_volume"] <= 0).sum())
    bad_ohlc = int((m1["high"] < m1["low"]).sum())

    atr = _atr_proxy(m1)
    move = m1["high"] - m1["low"]
    spikes = (move > defaults.spike_atr_multiple * atr) & atr.notna()
    n_spikes = int(spikes.sum())

    spread = m1["spread"]
    spread_med = float(spread.median()) if n else 0.0
    spread_outliers = int((spread > max(spread_med * 10, 1e-9)).sum()) if n else 0

    # Stale / flat runs: identical close for >= 30 minutes
    flat = m1["close"].diff().fillna(0.0).eq(0)
    flat_run = 0
    max_flat = 0
    for v in flat.astype(int):
        flat_run = flat_run + 1 if v else 0
        max_flat = max(max_flat, flat_run)

    if other_gaps > 0:
        warnings.append(f"{other_gaps} unexpected gaps (beyond weekend / daily break / holidays)")
    if dupes:
        warnings.append(f"{dupes} duplicate timestamps (loader keeps last)")
    if zero_vol > n * 0.05:
        warnings.append(f"high zero-volume share: {zero_vol}/{n}")
    if bad_ohlc:
        warnings.append(f"{bad_ohlc} bars with high < low")
    if n_spikes:
        warnings.append(
            f"{n_spikes} bars flagged as spikes (range > {defaults.spike_atr_multiple}×ATR) — NOT deleted"
        )
    if spread_outliers > 0:
        warnings.append(f"{spread_outliers} spread outliers (>10× median)")
    if max_flat >= 30:
        warnings.append(f"stale/flat close run of {max_flat} minutes")
    if not warnings:
        warnings.append("no major quality issues flagged")

    poor = any("unexpected gaps" in w or "high < low" in w or "spike" in w for w in warnings)

    return {
        "n_bars": n,
        "first": m1.index[0].isoformat(),
        "last": m1.index[-1].isoformat(),
        "weekend_gaps": weekend_gaps,
        "daily_break_gaps": daily_break_gaps,
        "other_gaps": other_gaps,
        "other_gap_examples": other_gap_examples,
        "duplicates": dupes,
        "zero_volume_bars": zero_vol,
        "high_lt_low": bad_ohlc,
        "spike_flags": n_spikes,
        "spread_median_price": spread_med,
        "spread_outliers": spread_outliers,
        "max_flat_minutes": max_flat,
        "warnings": warnings,
        "poor_data": poor,
    }


def write_data_quality_report(
    m1: pd.DataFrame,
    *,
    server_timezone: str,
    path: Path | None = None,
) -> Path:
    paths = Paths()
    path = path or (paths.reports_dir / "data_quality.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    from xauusd_research.config import load_instrument_spec

    report = analyze_quality(
        m1,
        server_timezone=server_timezone,
        server_dst_rule=load_instrument_spec().server_dst_rule,
    )
    lines = [
        "# XAUUSD M1 data quality",
        "",
        f"- Bars: **{report['n_bars']}**",
        f"- First (UTC): `{report.get('first', '')}`",
        f"- Last (UTC): `{report.get('last', '')}`",
        f"- Weekend gaps (expected): {report.get('weekend_gaps', 0)}",
        f"- Daily-break gaps ~23:00 server (expected): {report.get('daily_break_gaps', 0)}",
        f"- Other gaps: {report.get('other_gaps', 0)}",
        f"- Duplicates: {report.get('duplicates', 0)}",
        f"- Zero-volume bars: {report.get('zero_volume_bars', 0)}",
        f"- high < low: {report.get('high_lt_low', 0)}",
        f"- Spike flags (not deleted): {report.get('spike_flags', 0)}",
        f"- Spread median (price units): {report.get('spread_median_price', 0):.5f}",
        f"- Spread outliers: {report.get('spread_outliers', 0)}",
        f"- Max flat-price run (minutes): {report.get('max_flat_minutes', 0)}",
        "",
        "## Warnings",
        "",
    ]
    for w in report["warnings"]:
        lines.append(f"- {w}")
    if report.get("other_gap_examples"):
        lines += ["", "## Example unexpected gaps", ""]
        for ex in report["other_gap_examples"]:
            lines.append(f"- `{ex}`")
    if report.get("poor_data"):
        lines += ["", "**DATA QUALITY WARNING: treat results with caution.**", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
