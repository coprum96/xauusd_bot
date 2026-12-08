"""Paths, instrument spec, research defaults. Spec numbers come from JSON — never guessed in code."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

PLACEHOLDER_MARKERS = ("FILL_FROM_MT5", "FILL_", "TODO", "CHANGEME")


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    symbol_suffix: str
    broker_name: str
    server_name: str
    server_timezone: str
    server_dst_rule: str
    digits: int
    point: float
    tick_size: float
    tick_value: float
    trade_contract_size: float
    volume_min: float
    volume_step: float
    volume_max: float
    stops_level: float
    commission_per_lot_per_side_usd: float
    notes: str = ""

    @property
    def full_symbol(self) -> str:
        return f"{self.symbol}{self.symbol_suffix}"


@dataclass(frozen=True)
class CostScenario:
    name: str
    spread_mult: float = 1.0
    extra_slippage_per_oz_usd: float = 0.0


COST_SCENARIOS: tuple[CostScenario, ...] = (
    CostScenario("normal", 1.0, 0.0),
    CostScenario("2x_spread", 2.0, 0.0),
    CostScenario("2x_spread_plus_1usd_oz", 2.0, 1.0),
)


@dataclass
class ResearchDefaults:
    account_balance_usd: float = 50_000.0
    risk_per_trade_pct: float = 0.5
    train_fraction: float = 0.60
    validation_fraction: float = 0.20
    max_trades_per_session: int = 2
    daily_loss_cap_r: float = 3.0
    consecutive_loss_stop: int = 3
    spread_fraction_of_stop: float = 0.15
    min_stop_vs_typical_spread: float = 3.0
    slippage_normal_vs_typical_spread: float = 0.5
    slippage_stop_news_vs_typical_spread: float = 2.0
    avoid_first_minutes_after_open: int = 10
    avoid_friday_late: bool = True
    news_blackout_before_min: int = 30
    news_blackout_after_min: int = 15
    max_drawdown_r: float = 15.0
    min_trades_train_val: int = 200
    min_trades_validation: int = 60
    min_profit_factor_val_stress: float = 1.15
    min_walkforward_positive_steps: int = 3
    walkforward_fit_months: int = 6
    walkforward_test_months: int = 2
    walkforward_min_steps: int = 4
    bootstrap_n: int = 5_000
    montecarlo_n: int = 5_000
    spike_atr_multiple: float = 8.0
    session_timezone: str = "Asia/Jerusalem"
    max_presets: int = 6


@dataclass
class Paths:
    root: Path = ROOT
    data_csv: Path = field(default_factory=lambda: ROOT / "data" / "XAUUSD_M1.csv")
    spec_json: Path = field(default_factory=lambda: ROOT / "config" / "xauusd_spec.json")
    news_csv: Path = field(default_factory=lambda: ROOT / "config" / "news_calendar.csv")
    split_bounds_json: Path = field(default_factory=lambda: ROOT / "config" / "split_bounds.json")
    presets_dir: Path = field(default_factory=lambda: ROOT / "config" / "presets")
    reports_dir: Path = field(default_factory=lambda: ROOT / "reports")
    logs_dir: Path = field(default_factory=lambda: ROOT / "logs")
    state_dir: Path = field(default_factory=lambda: ROOT / "state")
    variants_log: Path = field(default_factory=lambda: ROOT / "state" / "variants.jsonl")
    holdout_log: Path = field(default_factory=lambda: ROOT / "state" / "holdout_log.jsonl")
    frozen_dir: Path = field(default_factory=lambda: ROOT / "state" / "frozen")


class SpecNotReadyError(RuntimeError):
    pass


def load_instrument_spec(path: Path | None = None) -> InstrumentSpec:
    path = path or Paths().spec_json
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    required = [
        "symbol",
        "digits",
        "point",
        "tick_size",
        "tick_value",
        "trade_contract_size",
        "volume_min",
        "volume_step",
        "volume_max",
        "stops_level",
        "commission_per_lot_per_side_usd",
        "server_timezone",
    ]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"instrument spec {path} missing keys: {missing}")
    return InstrumentSpec(
        symbol=str(raw["symbol"]),
        symbol_suffix=str(raw.get("symbol_suffix", "")),
        broker_name=str(raw.get("broker_name", "")),
        server_name=str(raw.get("server_name", "")),
        server_timezone=str(raw["server_timezone"]),
        server_dst_rule=str(raw.get("server_dst_rule", "")),
        digits=int(raw["digits"]),
        point=float(raw["point"]),
        tick_size=float(raw["tick_size"]),
        tick_value=float(raw["tick_value"]),
        trade_contract_size=float(raw["trade_contract_size"]),
        volume_min=float(raw["volume_min"]),
        volume_step=float(raw["volume_step"]),
        volume_max=float(raw["volume_max"]),
        stops_level=float(raw["stops_level"]),
        commission_per_lot_per_side_usd=float(raw["commission_per_lot_per_side_usd"]),
        notes=str(raw.get("notes", "")),
    )


def assert_spec_ready(path: Path | None = None) -> InstrumentSpec:
    """Refuse research while broker/server placeholders remain."""
    path = path or Paths().spec_json
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("broker_name", "server_name"):
        val = str(raw.get(key, ""))
        if not val or any(m in val for m in PLACEHOLDER_MARKERS):
            raise SpecNotReadyError(
                f"instrument spec {path} still has placeholder {key}={val!r}. "
                "Run `xauusd fill-spec` on the Windows MT5 machine first."
            )
    return load_instrument_spec(path)
