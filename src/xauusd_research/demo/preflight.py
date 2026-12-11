"""Read-only MT5 checks used before demo-run evaluation or orders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from xauusd_research.demo.clock import require_aware_utc, server_epoch_to_utc
from xauusd_research.demo.constants import GOLD_SYMBOL, SERVER_DST_RULE
from xauusd_research.demo.errors import ClockError, PreflightError, QuoteError
from xauusd_research.demo.guards import assert_demo_account, assert_exact_symbol, assert_magic_available


SPEC_FIELDS = (
    "digits",
    "point",
    "trade_tick_size",
    "trade_tick_value",
    "trade_contract_size",
    "volume_min",
    "volume_step",
    "volume_max",
    "trade_stops_level",
)


@dataclass(frozen=True)
class LiveSymbolSpec:
    name: str
    digits: int
    point: float
    tick_size: float
    tick_value: float
    contract_size: float
    volume_min: float
    volume_step: float
    volume_max: float
    stops_level: float
    filling_mode: int | None = None
    trade_exemode: int | None = None
    tick_value_loss: float | None = None


@dataclass(frozen=True)
class FreshQuote:
    bid: float
    ask: float
    time_utc: pd.Timestamp
    age_seconds: float


@dataclass(frozen=True)
class PreflightReport:
    login: int
    server: str
    trade_mode: int
    symbol: str
    spec: LiveSymbolSpec
    quote: FreshQuote
    balance: float


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def read_live_spec(terminal: Any, symbol: str = GOLD_SYMBOL) -> LiveSymbolSpec:
    assert_exact_symbol(symbol)
    info = terminal.symbol_info(symbol)
    if info is None:
        raise PreflightError("symbol_info is missing for XAUUSD")
    assert_exact_symbol(symbol, info)
    values: dict[str, float] = {}
    for field in SPEC_FIELDS:
        raw = _get(info, field)
        if raw is None:
            raise PreflightError(f"symbol spec missing {field}")
        values[field] = float(raw)
    if values["trade_tick_size"] <= 0 or values["trade_contract_size"] <= 0:
        raise PreflightError("symbol spec tick size or contract size is missing")
    if values["volume_min"] <= 0 or values["volume_step"] <= 0:
        raise PreflightError("symbol spec volume limits are missing")
    if values["trade_tick_value"] <= 0 or values["trade_tick_value"] != values["trade_tick_value"]:
        raise PreflightError("broker tick value is missing")
    loss_raw = _get(info, "trade_tick_value_loss")
    tick_value_loss = None
    if loss_raw is not None:
        tick_value_loss = float(loss_raw)
        if tick_value_loss <= 0 or tick_value_loss != tick_value_loss or tick_value_loss == float("inf"):
            raise PreflightError("broker loss tick value is missing or invalid")
    return LiveSymbolSpec(
        name=str(_get(info, "name")),
        digits=int(values["digits"]),
        point=values["point"],
        tick_size=values["trade_tick_size"],
        tick_value=values["trade_tick_value"],
        contract_size=values["trade_contract_size"],
        volume_min=values["volume_min"],
        volume_step=values["volume_step"],
        volume_max=values["volume_max"],
        stops_level=values["trade_stops_level"],
        filling_mode=None if _get(info, "filling_mode") is None else int(_get(info, "filling_mode")),
        trade_exemode=None if _get(info, "trade_exemode") is None else int(_get(info, "trade_exemode")),
        tick_value_loss=tick_value_loss,
    )


def read_fresh_quote(
    terminal: Any,
    *,
    now: pd.Timestamp,
    max_quote_age_seconds: float | None,
    symbol: str = GOLD_SYMBOL,
) -> FreshQuote:
    assert_exact_symbol(symbol)
    if max_quote_age_seconds is None:
        raise QuoteError("max quote age is missing")
    if float(max_quote_age_seconds) <= 0:
        raise QuoteError("max quote age must be positive")
    tick = terminal.symbol_info_tick(symbol)
    if tick is None:
        raise QuoteError("quote is missing")
    bid = _get(tick, "bid")
    ask = _get(tick, "ask")
    if bid is None or ask is None:
        raise QuoteError("quote bid or ask is missing")
    bid_f = float(bid)
    ask_f = float(ask)
    if bid_f <= 0 or ask_f <= 0 or ask_f < bid_f:
        raise QuoteError("quote bid or ask is invalid")
    try:
        quote_utc = server_epoch_to_utc(_get(tick, "time"), dst_rule=SERVER_DST_RULE)
    except ClockError as exc:
        raise PreflightError(str(exc)) from exc
    now_utc = require_aware_utc(now)
    age = (now_utc - quote_utc).total_seconds()
    if age < -2.0:
        raise ClockError("quote time is ahead of the current clock")
    if age > float(max_quote_age_seconds):
        raise QuoteError("quote is stale")
    return FreshQuote(bid=bid_f, ask=ask_f, time_utc=quote_utc, age_seconds=age)


def run_preflight(
    terminal: Any,
    *,
    now: pd.Timestamp,
    max_quote_age_seconds: float | None,
    symbol: str = GOLD_SYMBOL,
) -> PreflightReport:
    """Read-only account, server, symbol, spec, clock, and quote checks."""
    assert_magic_available()
    assert_exact_symbol(symbol)
    account = terminal.account_info()
    assert_demo_account(account)
    spec = read_live_spec(terminal, symbol)
    quote = read_fresh_quote(
        terminal,
        now=now,
        max_quote_age_seconds=max_quote_age_seconds,
        symbol=symbol,
    )
    login = _get(account, "login")
    if login is None:
        raise PreflightError("account login is missing")
    balance = _get(account, "balance")
    if balance is None or float(balance) <= 0:
        raise PreflightError("account balance is missing")
    return PreflightReport(
        login=int(login),
        server=str(_get(account, "server")),
        trade_mode=int(_get(account, "trade_mode")),
        symbol=symbol,
        spec=spec,
        quote=quote,
        balance=float(balance),
    )
