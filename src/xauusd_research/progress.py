"""Research progress: print and append flushed lines to logs/research_*.log."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from xauusd_research.config import Paths

_active: ResearchProgress | None = None


class ResearchProgress:
    def __init__(self, n_presets: int, logs_dir: Path | None = None) -> None:
        self.n = n_presets
        self.backtests = 0
        self.completed = 0
        self._t0 = time.perf_counter()
        self._stage_t0 = self._t0
        logs_dir = logs_dir or Paths().logs_dir
        logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = logs_dir / f"research_{stamp}.log"
        self._fh = self.path.open("w", encoding="utf-8")

    def _emit(self, line: str) -> None:
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def start(self) -> None:
        self._emit("START")
        self._stage_t0 = time.perf_counter()

    def stage(self, i: int, name: str, stage: str) -> None:
        now = time.perf_counter()
        last = now - self._stage_t0
        self._stage_t0 = now
        self._emit(
            f"variant {i}/{self.n} {name}: {stage} "
            f"({self.backtests} backtests so far, {last:.3f}s)"
        )

    def done(self, i: int, verdict: str) -> None:
        self.completed += 1
        elapsed = time.perf_counter() - self._t0
        remaining = max(self.n - self.completed, 0)
        eta = (elapsed / self.completed) * remaining if self.completed else 0.0
        self._emit(
            f"DONE {i}/{self.n} verdict={verdict} elapsed={elapsed:.1f}s ETA={eta:.1f}s"
        )

    def finished(self, summary_path: str) -> None:
        self._emit(f"FINISHED {summary_path}")
        self._fh.close()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


def begin(n_presets: int, logs_dir: Path | None = None) -> ResearchProgress:
    global _active
    _active = ResearchProgress(n_presets, logs_dir=logs_dir)
    _active.start()
    return _active


def note_backtest() -> None:
    if _active is not None:
        _active.backtests += 1


def stage(i: int, name: str, label: str) -> None:
    if _active is not None:
        _active.stage(i, name, label)


def done(i: int, verdict: str) -> None:
    if _active is not None:
        _active.done(i, verdict)


def finished(summary_path: str) -> None:
    global _active
    if _active is not None:
        _active.finished(summary_path)
        _active = None


def presets_in_config() -> int:
    return len(list(Paths().presets_dir.glob("*.json")))
