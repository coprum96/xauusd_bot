"""Persisted gold demo-run state."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from xauusd_research.demo.errors import DemoError


class StateError(DemoError):
    """State file is unreadable or malformed."""


@dataclass
class GoldDemoState:
    day: str = ""
    trades: int = 0
    realized_loss_usd: float = 0.0
    attempted_signals: list[str] = field(default_factory=list)
    reconciled: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending: dict[str, Any] | None = None
    blocked_reason: str = ""
    booked_close_tickets: list[str] = field(default_factory=list)
    awaiting_pnl: dict[str, dict[str, Any]] = field(default_factory=dict)
    notified_entry_tickets: list[str] = field(default_factory=list)
    notified_close_tickets: list[str] = field(default_factory=list)
    realized_r: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_state(path: Path) -> GoldDemoState:
    if not path.is_file():
        return GoldDemoState()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StateError(f"gold demo state is unreadable: {path}") from exc
    if not isinstance(payload, dict):
        raise StateError(f"gold demo state is malformed: {path}")
    known = GoldDemoState.__dataclass_fields__
    filtered = {key: payload[key] for key in known if key in payload}
    try:
        state = GoldDemoState(**filtered)
    except TypeError as exc:
        raise StateError(f"gold demo state is malformed: {path}") from exc
    if not isinstance(state.attempted_signals, list):
        raise StateError("gold demo state attempted_signals is malformed")
    if not isinstance(state.reconciled, dict):
        raise StateError("gold demo state reconciled is malformed")
    if state.pending is not None and not isinstance(state.pending, dict):
        raise StateError("gold demo state pending is malformed")
    reconciled: dict[str, dict[str, Any]] = {}
    for key, value in state.reconciled.items():
        if not isinstance(value, dict):
            raise StateError("gold demo state reconciled ticket is malformed")
        reconciled[str(key)] = dict(value)
    state.attempted_signals = list(state.attempted_signals)
    state.reconciled = reconciled
    state.booked_close_tickets = [str(item) for item in list(state.booked_close_tickets or [])]
    awaiting = state.awaiting_pnl or {}
    if not isinstance(awaiting, dict):
        raise StateError("gold demo state awaiting_pnl is malformed")
    state.awaiting_pnl = {str(key): dict(value) for key, value in awaiting.items() if isinstance(value, dict)}
    state.notified_entry_tickets = [str(item) for item in list(state.notified_entry_tickets or [])]
    state.notified_close_tickets = [str(item) for item in list(state.notified_close_tickets or [])]
    state.realized_r = float(state.realized_r or 0.0)
    return state


def save_state(path: Path, state: GoldDemoState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
