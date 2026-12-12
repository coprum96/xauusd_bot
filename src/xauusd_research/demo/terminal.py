"""MT5 terminal adapter. Attaches to the already logged-in session only."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, Protocol

from xauusd_research.demo.constants import GOLD_SYMBOL
from xauusd_research.demo.errors import PreflightError


class Terminal(Protocol):
    def account_info(self) -> Any: ...
    def symbol_info(self, symbol: str) -> Any: ...
    def symbol_info_tick(self, symbol: str) -> Any: ...
    def copy_rates_from_pos(self, symbol: str, timeframe: int, start: int, count: int) -> Any: ...
    def positions_get(self, symbol: str | None = None) -> Any: ...
    def orders_get(self, symbol: str | None = None) -> Any: ...
    def history_deals_get(self, *args: Any, **kwargs: Any) -> Any: ...
    def order_send(self, request: dict[str, Any]) -> Any: ...
    def shutdown(self) -> None: ...


class Mt5Terminal:
    """Lazy Windows attach. Never logs in, switches accounts, or changes settings."""

    TIMEFRAME_M1 = 1

    def __init__(self, mt5_module: Any | None = None) -> None:
        self._mt5 = mt5_module
        self.login_calls = 0
        self.settings_changes = 0

    @property
    def mt5(self) -> Any:
        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5  # type: ignore
            except ImportError as exc:
                raise PreflightError("MetaTrader5 is available only on the Windows MT5 machine") from exc
            self._mt5 = mt5
        return self._mt5

    def attach(self) -> None:
        """Attach to the terminal that is already open and logged in."""
        kwargs: dict[str, Any] = {}
        terminal = os.getenv("MT5_TERMINAL_PATH") or None
        if terminal:
            kwargs["path"] = terminal
        # Do not pass login, password, or server: that can switch the attached account.
        if not self.mt5.initialize(**kwargs):
            raise PreflightError(f"MT5 attach failed: {self.mt5.last_error()}")

    def account_info(self) -> Any:
        return self.mt5.account_info()

    def symbol_info(self, symbol: str) -> Any:
        return self.mt5.symbol_info(symbol)

    def symbol_info_tick(self, symbol: str) -> Any:
        return self.mt5.symbol_info_tick(symbol)

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start: int, count: int) -> Any:
        return self.mt5.copy_rates_from_pos(symbol, timeframe, start, count)

    def positions_get(self, symbol: str | None = None, ticket: int | None = None) -> Any:
        if ticket is not None:
            return self.mt5.positions_get(ticket=int(ticket))
        if symbol is None:
            return self.mt5.positions_get()
        return self.mt5.positions_get(symbol=symbol)

    def orders_get(self, symbol: str | None = None) -> Any:
        if symbol is None:
            return self.mt5.orders_get()
        return self.mt5.orders_get(symbol=symbol)

    def history_orders_get(self, *args: Any, **kwargs: Any) -> Any:
        getter = getattr(self.mt5, "history_orders_get", None)
        if not callable(getter):
            return None
        return getter(*args, **kwargs)

    def history_deals_get(self, *args: Any, **kwargs: Any) -> Any:
        return self.mt5.history_deals_get(*args, **kwargs)

    def order_check(self, request: dict[str, Any]) -> Any:
        checker = getattr(self.mt5, "order_check", None)
        if not callable(checker):
            return SimpleNamespace(retcode=0, unsupported=True)
        payload = {key: value for key, value in request.items() if key != "action_name"}
        return checker(payload)

    def order_send(self, request: dict[str, Any]) -> Any:
        if str(request.get("symbol", "")) != GOLD_SYMBOL:
            raise PreflightError("refusing to send a request that is not exact XAUUSD")
        payload = {key: value for key, value in request.items() if key != "action_name"}
        return self.mt5.order_send(payload)

    def shutdown(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()
