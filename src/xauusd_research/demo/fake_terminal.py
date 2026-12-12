"""In-memory MT5 stand-in for synthetic guard and reconciliation tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from xauusd_research.demo.constants import (
    ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
    ACCOUNT_TRADE_MODE_DEMO,
    GOLD_MAGIC,
    GOLD_SYMBOL,
    REQUIRED_SERVER,
    TRADE_RETCODE_DONE,
)


def _ns(**kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


class FakeTerminal:
    TIMEFRAME_M1 = 1

    def __init__(self) -> None:
        self.account = _ns(
            login=1001,
            trade_mode=ACCOUNT_TRADE_MODE_DEMO,
            server=REQUIRED_SERVER,
            balance=10000.0,
            equity=10000.0,
            margin_mode=ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
            company="Pepperstone",
            currency="USD",
        )
        self.symbol = _ns(
            name=GOLD_SYMBOL,
            digits=2,
            point=0.01,
            trade_tick_size=0.01,
            trade_tick_value=1.0,
            trade_contract_size=100.0,
            volume_min=0.01,
            volume_step=0.01,
            volume_max=50.0,
            trade_stops_level=0.0,
            filling_mode=1,
            trade_exemode=1,
        )
        self.tick = _ns(bid=2000.0, ask=2000.30, time=0, last=2000.0)
        self.rates: list[dict[str, Any]] = []
        self.positions: list[SimpleNamespace] = []
        self.orders: list[SimpleNamespace] = []
        self.deals: list[SimpleNamespace] = []
        self.mutations: list[dict[str, Any]] = []
        self.login_calls = 0
        self.settings_changes = 0
        self.next_ticket = 5000
        self.send_mode = "success"
        self.send_result: Any = None
        self.initialized = False
        self.checks: list[dict[str, Any]] = []
        self.check_mode = "ok"
        self.connected = True
        self.attach_calls = 0
        self.partial_fraction = 0.5
        self.partial_slip = 0.0

    def initialize(self, **kwargs: Any) -> bool:
        if "login" in kwargs or "password" in kwargs or "server" in kwargs:
            self.login_calls += 1
        self.initialized = True
        return True

    def login(self, *args: Any, **kwargs: Any) -> bool:
        self.login_calls += 1
        return True

    def attach(self) -> None:
        self.attach_calls += 1
        self.connected = True
        self.initialized = True

    def account_info(self) -> Any:
        if not self.connected:
            return None
        return self.account

    def symbol_info(self, symbol: str) -> Any:
        if symbol != self.symbol.name and symbol != GOLD_SYMBOL:
            return None
        if symbol != GOLD_SYMBOL:
            return None
        return self.symbol

    def symbol_info_tick(self, symbol: str) -> Any:
        if symbol != GOLD_SYMBOL:
            return None
        return self.tick

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start: int, count: int) -> Any:
        if symbol != GOLD_SYMBOL:
            return None
        return list(self.rates[-count:])

    def positions_get(self, symbol: str | None = None, ticket: int | None = None) -> Any:
        rows = list(self.positions)
        if ticket is not None:
            rows = [pos for pos in rows if int(pos.ticket) == int(ticket)]
        if symbol is None:
            return rows
        return [pos for pos in rows if pos.symbol == symbol]

    def orders_get(self, symbol: str | None = None) -> Any:
        if symbol is None:
            return list(self.orders)
        return [order for order in self.orders if order.symbol == symbol]

    def history_orders_get(self, *args: Any, **kwargs: Any) -> Any:
        if not args and not kwargs:
            return None
        rows = list(self.orders)
        if "ticket" in kwargs:
            want = int(kwargs["ticket"])
            rows = [order for order in rows if int(getattr(order, "ticket", 0) or 0) == want]
        if "position" in kwargs:
            want = int(kwargs["position"])
            rows = [
                order
                for order in rows
                if int(getattr(order, "position_id", getattr(order, "position", 0)) or 0) == want
            ]
        return rows

    def history_deals_get(self, *args: Any, **kwargs: Any) -> Any:
        if not args and not kwargs:
            return None
        rows = list(self.deals)
        if "position" in kwargs:
            want = int(kwargs["position"])
            rows = [
                deal
                for deal in rows
                if int(getattr(deal, "position_id", getattr(deal, "position", 0)) or 0) == want
            ]
        if "ticket" in kwargs:
            want = int(kwargs["ticket"])
            rows = [deal for deal in rows if int(getattr(deal, "ticket", 0) or 0) == want]
        return rows

    def order_check(self, request: dict[str, Any]) -> Any:
        self.checks.append(dict(request))
        if self.check_mode == "fail":
            return _ns(retcode=10016, comment="invalid request")
        return _ns(retcode=0, comment="done")

    def order_send(self, request: dict[str, Any]) -> Any:
        self.mutations.append(dict(request))
        if self.send_mode == "none":
            return None
        if self.send_mode == "reject":
            return _ns(retcode=10006, comment="rejected", order=0, price=0.0, deal=0)
        if self.send_mode == "unknown":
            return _ns(retcode=10012, comment="timeout", order=0, price=0.0, deal=0)
        if self.send_mode == "placed":
            return _ns(retcode=10008, comment="placed", order=0, price=0.0, deal=0)
        if self.send_mode == "placed_partial" and "position" in request:
            ticket = int(request["position"])
            order_ticket = self.next_ticket
            self.next_ticket += 1
            filled = 0.04
            for pos in self.positions:
                if int(pos.ticket) == ticket:
                    pos.volume = round(float(pos.volume) - filled, 8)
            self.deals.append(
                _ns(
                    ticket=order_ticket,
                    order=order_ticket,
                    position_id=ticket,
                    magic=GOLD_MAGIC,
                    symbol=GOLD_SYMBOL,
                    profit=0.0,
                    commission=0.0,
                    swap=0.0,
                    fee=0.0,
                    time=int(self.tick.time or 0),
                    entry=1,
                    volume=filled,
                )
            )
            self.orders.append(
                _ns(
                    ticket=order_ticket,
                    position_id=ticket,
                    position=ticket,
                    symbol=GOLD_SYMBOL,
                    magic=GOLD_MAGIC,
                    comment="xau_v2_flat",
                    state=3,
                    volume_initial=float(request.get("volume", 0.0)),
                    volume_current=0.06,
                    time_setup=int(self.tick.time or 0),
                    time=int(self.tick.time or 0),
                )
            )
            return _ns(retcode=10008, comment="placed", order=order_ticket, price=float(request.get("price", 0.0)), deal=order_ticket, volume=filled)
        if self.send_mode == "exception":
            raise TimeoutError("order_send timed out")
        if self.send_mode == "partial" and "position" not in request:
            ticket = self.next_ticket
            self.next_ticket += 1
            filled = float(request.get("volume", 0.0)) * float(self.partial_fraction)
            self.positions.append(
                _ns(
                    ticket=ticket,
                    symbol=str(request.get("symbol")),
                    magic=int(request.get("magic", GOLD_MAGIC)),
                    volume=filled,
                    price_open=float(request.get("price", 0.0)) + float(self.partial_slip),
                    sl=float(request.get("sl", 0.0)),
                    tp=float(request.get("tp", 0.0)),
                    type=0 if int(request.get("type", 0)) == 0 else 1,
                    comment=str(request.get("comment", "")),
                    time=int(self.tick.time or 0),
                )
            )
            return _ns(retcode=10010, comment="partial", order=ticket, price=float(request.get("price", 0.0)) + float(self.partial_slip), deal=ticket, volume=filled)
        action = int(request.get("action", 0))
        if action == 6:
            ticket = int(request["position"])
            for pos in self.positions:
                if int(pos.ticket) == ticket:
                    pos.sl = float(request.get("sl", pos.sl))
                    pos.tp = float(request.get("tp", pos.tp))
            return _ns(retcode=TRADE_RETCODE_DONE, comment="done", order=ticket, price=0.0, deal=0)
        if action == 1 or "type" in request:
            if "position" in request and request.get("type") is not None and request.get("volume"):
                ticket = int(request["position"])
                self.positions = [pos for pos in self.positions if int(pos.ticket) != ticket]
                return _ns(retcode=TRADE_RETCODE_DONE, comment="done", order=ticket, price=request.get("price", 0.0), deal=ticket)
        ticket = self.next_ticket
        self.next_ticket += 1
        direction_buy = int(request.get("type", 0)) == 0
        self.positions.append(
            _ns(
                ticket=ticket,
                symbol=str(request.get("symbol")),
                magic=int(request.get("magic", GOLD_MAGIC)),
                volume=float(request.get("volume", 0.0)),
                price_open=float(request.get("price", 0.0)),
                sl=float(request.get("sl", 0.0)),
                tp=float(request.get("tp", 0.0)),
                type=0 if direction_buy else 1,
                comment=str(request.get("comment", "")),
                time=int(self.tick.time or 0),
            )
        )
        return _ns(
            retcode=TRADE_RETCODE_DONE,
            comment="done",
            order=ticket,
            price=float(request.get("price", 0.0)),
            deal=ticket,
        )

    def shutdown(self) -> None:
        self.initialized = False
