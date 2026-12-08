"""Preset schema and signal type. Max 6 presets total."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from xauusd_research.config import Paths

Family = Literal["range_breakout", "trend_pullback", "momentum"]


@dataclass(frozen=True)
class Preset:
    name: str
    family: Family
    session: str  # london | newyork
    use_alt_window: bool = False
    # range breakout
    buffer_atr_k: float = 0.15
    stop_atr_mult: float = 1.25
    max_stop_atr: float = 2.0
    target_r: float = 1.5
    # momentum
    range_atr_x: float = 1.2
    close_percentile: float = 0.20
    momentum_stop_atr: float = 0.9
    # shared optional filter
    use_m15_ema50_slope_filter: bool = False
    slope_lookback: int = 3
    # spread filters (logged; defaults from ResearchDefaults if omitted at runtime)
    spread_fraction_of_stop: float | None = None
    # range breakout: default first signal per range/direction only
    allow_breakout_reentry_after_stop: bool = False
    notes: str = ""

    def params_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Signal:
    session: str
    direction: Literal["long", "short"]
    signal_time: pd.Timestamp  # closed M5 bar open time
    entry_level_hint: float
    sl: float
    tp: float
    stop_distance: float
    filters_hit: str = ""


def load_presets(directory: Path | None = None) -> list[Preset]:
    paths = Paths()
    directory = directory or paths.presets_dir
    files = sorted(directory.glob("*.json"))
    presets: list[Preset] = []
    for path in files:
        raw = json.loads(path.read_text(encoding="utf-8"))
        presets.append(Preset(**raw))
    if len(presets) > 6:
        raise ValueError(f"max 6 presets allowed; found {len(presets)} in {directory}")
    return presets


def file_content_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_default_presets(directory: Path | None = None) -> list[Path]:
    """Create the six gold candidate presets if the directory is empty."""
    paths = Paths()
    directory = directory or paths.presets_dir
    directory.mkdir(parents=True, exist_ok=True)
    existing = list(directory.glob("*.json"))
    if existing:
        return existing

    specs = [
        Preset(
            name="rb_london_1_5r",
            family="range_breakout",
            session="london",
            target_r=1.5,
            use_m15_ema50_slope_filter=False,
        ),
        Preset(
            name="rb_london_2r_slope",
            family="range_breakout",
            session="london",
            target_r=2.0,
            use_m15_ema50_slope_filter=True,
        ),
        Preset(
            name="rb_ny_1_5r",
            family="range_breakout",
            session="newyork",
            target_r=1.5,
        ),
        Preset(
            name="tp_london_slope",
            family="trend_pullback",
            session="london",
            use_m15_ema50_slope_filter=True,
            target_r=1.5,
        ),
        Preset(
            name="mom_ny_0_9atr",
            family="momentum",
            session="newyork",
            momentum_stop_atr=0.9,
            target_r=1.5,
        ),
        Preset(
            name="mom_london_1_0atr_slope",
            family="momentum",
            session="london",
            momentum_stop_atr=1.0,
            use_m15_ema50_slope_filter=True,
            target_r=1.5,
        ),
    ]
    written: list[Path] = []
    for p in specs:
        path = directory / f"{p.name}.json"
        path.write_text(json.dumps(p.to_dict(), indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written
