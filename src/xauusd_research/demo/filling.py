"""Fill policy from current MT5 symbol capabilities and execution mode."""

from __future__ import annotations

from typing import Any

from xauusd_research.demo.errors import PreflightError
from xauusd_research.demo.preflight import LiveSymbolSpec

ORDER_FILLING_FOK = 0
ORDER_FILLING_IOC = 1
ORDER_FILLING_RETURN = 2
SYMBOL_FILLING_FOK = 1
SYMBOL_FILLING_IOC = 2
SYMBOL_TRADE_EXECUTION_MARKET = 2
SYMBOL_TRADE_EXECUTION_EXCHANGE = 3


def allowed_filling(spec: LiveSymbolSpec) -> int:
    """Choose one allowed fill mode. Missing capabilities fail closed."""
    if spec.filling_mode is None or spec.trade_exemode is None:
        raise PreflightError("symbol filling mode or execution mode is missing")
    mode = int(spec.filling_mode)
    exe = int(spec.trade_exemode)
    if exe == SYMBOL_TRADE_EXECUTION_EXCHANGE:
        return ORDER_FILLING_RETURN
    if mode & SYMBOL_FILLING_FOK:
        return ORDER_FILLING_FOK
    if mode & SYMBOL_FILLING_IOC:
        return ORDER_FILLING_IOC
    if exe == SYMBOL_TRADE_EXECUTION_MARKET:
        raise PreflightError("no allowed fill policy for current symbol capabilities")
    raise PreflightError("no allowed fill policy for current symbol capabilities")


def snap_price(price: float, tick_size: float, digits: int) -> float:
    if tick_size <= 0:
        raise PreflightError("tick size is missing")
    steps = round(float(price) / float(tick_size))
    return round(steps * float(tick_size), int(digits))


def check_request(terminal: Any, request: dict[str, Any]) -> None:
    checker = getattr(terminal, "order_check", None)
    if checker is None:
        return
    result = checker(request)
    if result is None:
        raise PreflightError("order_check returned no result")
    if getattr(result, "unsupported", False):
        return
    retcode = int(getattr(result, "retcode", -1))
    if retcode not in {0, 10009}:
        raise PreflightError(f"order_check rejected the request: {retcode}")
