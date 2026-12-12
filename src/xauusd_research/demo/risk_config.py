"""Explicit gold risk limits. Missing or placeholder values are rejected."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xauusd_research.demo.constants import PLACEHOLDER_MARKERS, SHARED_MAX_NEW_ENTRIES_PER_DAY
from xauusd_research.demo.errors import RiskConfigError

REQUIRED_FIELDS = (
    "risk_per_trade_pct",
    "max_concurrent_exposure_lots",
    "max_daily_loss_usd",
    "max_trades_per_day",
)

SCHEMA = {
    "type": "object",
    "required": list(REQUIRED_FIELDS),
    "additionalProperties": False,
    "properties": {
        "risk_per_trade_pct": {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": "Percent of account balance risked on one gold trade.",
        },
        "max_concurrent_exposure_lots": {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": "Maximum combined open XAUUSD lots owned by this runner.",
        },
        "max_daily_loss_usd": {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": "Maximum realized gold loss in USD for the Israel day. Requires a USD account.",
        },
        "max_trades_per_day": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
            "description": "Maximum gold entries for the Israel day. Shared across both setups and capped at 5.",
        },
    },
}


@dataclass(frozen=True)
class GoldRiskConfig:
    risk_per_trade_pct: float
    max_concurrent_exposure_lots: float
    max_daily_loss_usd: float
    max_trades_per_day: int


def _is_placeholder(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return True
        upper = text.upper()
        return any(marker in upper for marker in PLACEHOLDER_MARKERS)
    return False


def _positive_number(name: str, value: Any) -> float:
    if _is_placeholder(value):
        raise RiskConfigError(f"{name} is missing or still a placeholder")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RiskConfigError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise RiskConfigError(f"{name} must be a positive finite number")
    return number


def parse_risk_config(raw: dict[str, Any] | None) -> GoldRiskConfig:
    if not raw:
        raise RiskConfigError("gold risk config is missing")
    missing = [name for name in REQUIRED_FIELDS if name not in raw]
    if missing:
        raise RiskConfigError(f"gold risk config missing fields: {missing}")
    extra = [name for name in raw if name not in REQUIRED_FIELDS]
    if extra:
        raise RiskConfigError(f"gold risk config has unexpected fields: {extra}")
    risk = _positive_number("risk_per_trade_pct", raw["risk_per_trade_pct"])
    exposure = _positive_number("max_concurrent_exposure_lots", raw["max_concurrent_exposure_lots"])
    daily = _positive_number("max_daily_loss_usd", raw["max_daily_loss_usd"])
    trades_raw = raw["max_trades_per_day"]
    if _is_placeholder(trades_raw):
        raise RiskConfigError("max_trades_per_day is missing or still a placeholder")
    if isinstance(trades_raw, bool) or not isinstance(trades_raw, int):
        raise RiskConfigError("max_trades_per_day must be an integer")
    if trades_raw < 1:
        raise RiskConfigError("max_trades_per_day must be at least 1")
    if trades_raw > SHARED_MAX_NEW_ENTRIES_PER_DAY:
        raise RiskConfigError("max_trades_per_day must not exceed 5")
    return GoldRiskConfig(
        risk_per_trade_pct=risk,
        max_concurrent_exposure_lots=exposure,
        max_daily_loss_usd=daily,
        max_trades_per_day=trades_raw,
    )


def load_risk_config(path: Path | None) -> GoldRiskConfig:
    if path is None:
        raise RiskConfigError("gold risk config path is required before enabling orders")
    if not path.is_file():
        raise RiskConfigError(f"gold risk config not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RiskConfigError(f"gold risk config unreadable: {exc}") from exc
    if not isinstance(raw, dict):
        raise RiskConfigError("gold risk config must be a JSON object")
    return parse_risk_config(raw)


def ensure_risk_config(path: Path, *, defaults_path: Path, force: bool = False) -> GoldRiskConfig:
    """Create ``path`` from tracked defaults when missing (or always if ``force``)."""
    target = Path(path)
    source = Path(defaults_path)
    if not source.is_file():
        raise RiskConfigError(f"gold risk defaults not found: {source}")
    if force or not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return load_risk_config(target)
