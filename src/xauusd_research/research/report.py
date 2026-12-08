"""Markdown + CSV research reports."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

from xauusd_research.config import Paths
from xauusd_research.engine.metrics import TradeStats
from xauusd_research.models import Trade


def stats_row(label: str, stats: TradeStats) -> dict[str, Any]:
    return {
        "split": label,
        "trades": stats.trades,
        "win_rate_pct": None if stats.win_rate != stats.win_rate else round(stats.win_rate, 2),
        "profit_factor": None if stats.profit_factor != stats.profit_factor else round(stats.profit_factor, 3),
        "avg_r": None if stats.avg_r != stats.avg_r else round(stats.avg_r, 4),
        "total_r": round(stats.total_r, 4),
        "max_dd_r": round(stats.max_dd_r, 4),
        "longest_losing_streak": stats.longest_losing_streak,
        "avg_spread": round(stats.avg_spread, 5),
        "avg_stop_price": round(stats.avg_stop_price, 4),
        "avg_risk_usd": round(stats.avg_risk_usd, 2),
    }


def write_trades_csv(path: Path, trades: Sequence[Trade]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "preset",
        "session",
        "signal_time_utc",
        "entry_time",
        "entry",
        "SL",
        "TP",
        "lots",
        "risk_usd",
        "spread_at_entry",
        "slippage",
        "exit_time",
        "exit_reason",
        "R_net",
        "filters_hit",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for t in trades:
            w.writerow(
                {
                    "preset": t.preset,
                    "session": t.session,
                    "signal_time_utc": t.signal_time.isoformat(),
                    "entry_time": t.entry_time.isoformat(),
                    "entry": t.entry,
                    "SL": t.sl,
                    "TP": t.tp,
                    "lots": t.lots,
                    "risk_usd": t.risk_usd,
                    "spread_at_entry": t.spread_at_entry,
                    "slippage": t.slippage,
                    "exit_time": t.exit_time.isoformat(),
                    "exit_reason": t.exit_reason,
                    "R_net": t.r_net,
                    "filters_hit": t.filters_hit,
                }
            )


def write_summary_md(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt_stats(stats: TradeStats) -> str:
    wr = "-" if stats.win_rate != stats.win_rate else f"{stats.win_rate:.1f}"
    avg = "-" if stats.avg_r != stats.avg_r else f"{stats.avg_r:.3f}"
    pf = "-" if stats.profit_factor != stats.profit_factor else f"{stats.profit_factor:.2f}"
    return (
        f"n={stats.trades} win%={wr} PF={pf} avgR={avg} "
        f"totR={stats.total_r:.2f} maxDD={stats.max_dd_r:.2f} streak={stats.longest_losing_streak}"
    )
