"""Account, server, symbol, and ownership guards used before every mutation."""

from __future__ import annotations

from typing import Any

from xauusd_research.demo.constants import (
    ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
    ACCOUNT_TRADE_MODE_DEMO,
    GOLD_MAGIC,
    GOLD_SYMBOL,
    REQUIRED_SERVER,
    RESERVED_MAGICS,
)
from xauusd_research.demo.errors import GuardError, OwnershipError


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def assert_magic_available(magic: int = GOLD_MAGIC) -> None:
    if int(magic) in RESERVED_MAGICS:
        raise GuardError(f"gold magic {magic} collides with a reserved magic number")
    if int(magic) <= 0:
        raise GuardError("gold magic must be a positive integer")


def assert_demo_account(account: Any) -> None:
    if account is None:
        raise GuardError("account_info is missing")
    mode = _attr(account, "trade_mode")
    if mode is None:
        raise GuardError("account trade_mode is missing")
    if int(mode) != ACCOUNT_TRADE_MODE_DEMO:
        raise GuardError("attached account is not DEMO")
    server = str(_attr(account, "server") or "")
    if server != REQUIRED_SERVER:
        raise GuardError(f"attached server is {server!r}, not {REQUIRED_SERVER}")


def assert_exact_symbol(symbol: str, info: Any = False) -> None:
    if symbol != GOLD_SYMBOL:
        raise GuardError(f"request symbol {symbol!r} is not exact unsuffixed XAUUSD")
    if info is False:
        return
    if info is None:
        raise GuardError("symbol_info is missing for XAUUSD")
    name = str(_attr(info, "name") or "")
    if name != GOLD_SYMBOL:
        raise GuardError(f"symbol_info name {name!r} is not exact unsuffixed XAUUSD")


def assert_request_symbol(request: dict[str, Any]) -> None:
    symbol = request.get("symbol")
    if symbol is None and "position" in request:
        symbol = request.get("symbol")
    if str(request.get("symbol", "")) != GOLD_SYMBOL:
        raise GuardError("mutation request is not for exact unsuffixed XAUUSD")


def position_symbol(position: Any) -> str:
    return str(_attr(position, "symbol") or "")


def position_magic(position: Any) -> int:
    return int(_attr(position, "magic") or 0)


def position_ticket(position: Any) -> int:
    return int(_attr(position, "ticket") or 0)


def is_netting(account: Any) -> bool:
    mode = _attr(account, "margin_mode")
    if mode is None:
        raise GuardError("account margin_mode is missing")
    return int(mode) == ACCOUNT_MARGIN_MODE_RETAIL_NETTING


def owned_positions(
    positions: list[Any],
    *,
    account: Any,
    reconciled: dict[str, dict[str, Any]],
    pending: dict[str, Any] | None = None,
) -> list[Any]:
    """Return positions this runner may manage. Ambiguous ownership fails closed."""
    assert_magic_available()
    rows = list(positions or [])
    gold_magic_elsewhere = [
        pos
        for pos in rows
        if position_magic(pos) == GOLD_MAGIC and position_symbol(pos) != GOLD_SYMBOL
    ]
    if gold_magic_elsewhere:
        raise OwnershipError("gold magic is present on a symbol other than XAUUSD")

    candidates = [
        pos
        for pos in rows
        if position_symbol(pos) == GOLD_SYMBOL and position_magic(pos) == GOLD_MAGIC
    ]
    xau_positions = [pos for pos in rows if position_symbol(pos) == GOLD_SYMBOL]

    if is_netting(account):
        if len(xau_positions) > 1:
            raise OwnershipError("netted XAUUSD positions cannot be safely attributed")
        if xau_positions and (
            position_magic(xau_positions[0]) != GOLD_MAGIC or position_symbol(xau_positions[0]) != GOLD_SYMBOL
        ):
            raise OwnershipError("netted XAUUSD position is not uniquely attributable to gold magic")
        if xau_positions and len(xau_positions) == 1 and position_magic(xau_positions[0]) == GOLD_MAGIC:
            ticket = str(position_ticket(xau_positions[0]))
            record = reconciled.get(ticket)
            pending_ok = pending is not None and str(pending.get("expected_ticket") or "") in {"", ticket}
            if record is None and not pending_ok:
                raise OwnershipError("netted XAUUSD position ticket is not reconciled")
            if record is not None:
                recorded_volume = float(record.get("volume", 0.0))
                live_volume = float(_attr(xau_positions[0], "volume") or 0.0)
                if abs(recorded_volume - live_volume) > 1e-9:
                    raise OwnershipError("netted XAUUSD volume does not match the reconciled ticket")
            return list(xau_positions)

    owned: list[Any] = []
    for pos in candidates:
        ticket = str(position_ticket(pos))
        if ticket in reconciled:
            record = reconciled[ticket]
            if str(record.get("symbol", GOLD_SYMBOL)) != GOLD_SYMBOL:
                raise OwnershipError("reconciled ticket symbol mismatch")
            if int(record.get("magic", GOLD_MAGIC)) != GOLD_MAGIC:
                raise OwnershipError("reconciled ticket magic mismatch")
            owned.append(pos)
            continue
        if pending is not None:
            owned.append(pos)
            continue
        raise OwnershipError(f"XAUUSD ticket {ticket} has gold magic but is not reconciled")
    return owned


def assert_manageable(position: Any, reconciled: dict[str, dict[str, Any]]) -> None:
    if position_symbol(position) != GOLD_SYMBOL:
        raise OwnershipError("refusing to manage a position that is not exact XAUUSD")
    if position_magic(position) != GOLD_MAGIC:
        raise OwnershipError("refusing to manage a position with a different magic")
    ticket = str(position_ticket(position))
    if ticket not in reconciled:
        raise OwnershipError("refusing to manage an unreconciled ticket")
