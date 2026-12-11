"""Gold demo-run: preflight, unchanged v2 rules, guarded demo mutations."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from xauusd_research.config import COST_SCENARIOS, ResearchDefaults
from xauusd_research.costs import expanding_typical_spread, typical_spread_at
from xauusd_research.demo.clock import require_aware_utc
from xauusd_research.demo.constants import (
    GOLD_COMMENT,
    GOLD_MAGIC,
    GOLD_SYMBOL,
    KILL_SWITCH_RELATIVE,
    LOCK_RELATIVE,
    LOG_RELATIVE,
    PRIMARY_PRESETS,
    STATE_RELATIVE,
    SUCCESS_RETCODES,
    UNKNOWN_RETCODES,
)
from xauusd_research.demo.errors import (
    DemoError,
    GuardError,
    OwnershipError,
    PreflightError,
    QuoteError,
    RiskConfigError,
)
from xauusd_research.demo.guards import (
    assert_demo_account,
    assert_exact_symbol,
    assert_magic_available,
    assert_manageable,
    assert_request_symbol,
    owned_positions,
    position_ticket,
)
from xauusd_research.demo.lock import GoldProcessLock
from xauusd_research.demo.preflight import LiveSymbolSpec, read_fresh_quote, run_preflight
from xauusd_research.demo.risk_config import GoldRiskConfig, load_risk_config
from xauusd_research.demo.sizing_live import lots_for_risk
from xauusd_research.demo.state import GoldDemoState, load_state, save_state
from xauusd_research.news import NewsCalendar
from xauusd_research.research_v2.bars import complete_closed_m5
from xauusd_research.research_v2.signals import PRIMARY_PRESETS as V2_PRESETS
from xauusd_research.research_v2.signals import V2Setup, generate_setups
from xauusd_research.sessions import is_friday_late_israel
from xauusd_research.timeutils import utc_to_israel

TRADE_ACTION_DEAL = 1
TRADE_ACTION_SLTP = 6
ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1


@dataclass
class CycleResult:
    preflight_ok: bool
    sent: int
    closed: int
    modified: int
    skipped: list[str]
    notes: list[str]


class GoldDemoRunner:
    def __init__(
        self,
        terminal: Any,
        *,
        root: Path,
        now: pd.Timestamp,
        max_quote_age_seconds: float | None,
        preset: str | None = None,
        enable_demo_orders: bool = False,
        risk_config_path: Path | None = None,
        news: NewsCalendar | None = None,
        m1: pd.DataFrame | None = None,
    ) -> None:
        self.terminal = terminal
        self.root = Path(root)
        self.now = require_aware_utc(now)
        self.max_quote_age_seconds = max_quote_age_seconds
        self.preset = preset
        self.enable_demo_orders = bool(enable_demo_orders)
        self.risk_config_path = risk_config_path
        self.news = news
        self.login_at_start: int | None = None
        self.m1_override = m1
        self.lock = GoldProcessLock(self.root / LOCK_RELATIVE)
        self.state_path = self.root / STATE_RELATIVE
        self.log_path = self.root / LOG_RELATIVE
        self.kill_path = self.root / KILL_SWITCH_RELATIVE
        self.state = GoldDemoState()
        self.risk: GoldRiskConfig | None = None
        self.defaults = ResearchDefaults()

    def run_once(self, *, acquire_lock: bool = True) -> CycleResult:
        if acquire_lock:
            self.lock.acquire()
        try:
            return self._cycle()
        finally:
            if acquire_lock:
                self.lock.release()

    def _cycle(self) -> CycleResult:
        assert_magic_available(GOLD_MAGIC)
        report = run_preflight(
            self.terminal,
            now=self.now,
            max_quote_age_seconds=self.max_quote_age_seconds,
        )
        self.login_at_start = report.login
        if self.news is None or self.news.coverage_warning:
            raise PreflightError("news calendar is missing or does not cover the session")
        self.state = load_state(self.state_path)
        self._roll_day()
        notes: list[str] = []
        skipped: list[str] = []
        sent = closed = modified = 0

        if self.enable_demo_orders:
            self.risk = load_risk_config(self.risk_config_path)
        elif self.risk_config_path is not None:
            try:
                self.risk = load_risk_config(self.risk_config_path)
            except RiskConfigError:
                self.risk = None

        self.reconcile()
        closed += self._flatten_due(report.spec)
        modified += self._ensure_stops(report.spec)

        m1 = self.m1_override
        if m1 is None:
            from xauusd_research.demo.bars_live import rates_to_m1

            rates = self.terminal.copy_rates_from_pos(GOLD_SYMBOL, 1, 1, 3000)
            m1 = rates_to_m1(rates, point=report.spec.point)
        if m1 is None or m1.empty:
            raise PreflightError("completed M1 bars are missing")

        presets = [item for item in V2_PRESETS if self.preset in (None, item.name)]
        if self.preset is not None and self.preset not in PRIMARY_PRESETS:
            raise PreflightError(f"unknown gold preset {self.preset}")
        m5 = complete_closed_m5(m1)
        for preset in presets:
            built = generate_setups(m5, preset)
            for setup in built.setups:
                decision = self._consider_setup(setup, m1, report.spec, report.balance, report.quote.bid, report.quote.ask)
                if decision == "sent":
                    sent += 1
                elif decision:
                    skipped.append(decision)
                    self._log(setup, "skip", decision)
        save_state(self.state_path, self.state)
        return CycleResult(True, sent, closed, modified, skipped, notes)

    def _roll_day(self) -> None:
        day = str(utc_to_israel(self.now).date())
        if self.state.day != day:
            self.state.day = day
            self.state.trades = 0
            self.state.realized_loss_usd = 0.0
            self.state.blocked_reason = ""

    def _log(self, setup: V2Setup | None, event: str, reason: str) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.log_path.is_file()
        with self.log_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(["time_utc", "event", "preset", "reason"])
            writer.writerow(
                [
                    self.now.isoformat(),
                    event,
                    setup.preset if setup is not None else "",
                    reason,
                ]
            )

    def _positions(self) -> list[Any]:
        raw = self.terminal.positions_get()
        if raw is None:
            raise PreflightError("positions are missing")
        return list(raw)

    def reconcile(self) -> None:
        account = self.terminal.account_info()
        assert_demo_account(account)
        positions = self._positions()
        pending = self.state.pending
        if pending is not None:
            self._resolve_pending(positions, pending)
            pending = self.state.pending
        owned_positions(positions, account=account, reconciled=self.state.reconciled, pending=pending)
        live_tickets = {str(position_ticket(pos)) for pos in positions}
        for ticket in list(self.state.reconciled):
            if ticket not in live_tickets:
                self._book_closed_ticket(ticket)
                self.state.reconciled.pop(ticket, None)

    def _book_closed_ticket(self, ticket: str) -> None:
        deals = self.terminal.history_deals_get()
        if deals is None:
            raise PreflightError("deal history is missing while booking a closed gold ticket")
        pnl = 0.0
        found = False
        for deal in deals:
            position_id = str(getattr(deal, "position_id", getattr(deal, "position", "")))
            if position_id != str(ticket):
                continue
            if int(getattr(deal, "magic", GOLD_MAGIC)) != GOLD_MAGIC:
                continue
            if str(getattr(deal, "symbol", GOLD_SYMBOL)) != GOLD_SYMBOL:
                continue
            found = True
            pnl += float(getattr(deal, "profit", 0.0) or 0.0)
            pnl += float(getattr(deal, "commission", 0.0) or 0.0)
            pnl += float(getattr(deal, "swap", 0.0) or 0.0)
        if not found:
            # Closed without history is treated as a loss of the recorded risk if present.
            record = self.state.reconciled.get(ticket) or {}
            pnl = -abs(float(record.get("risk_usd", 0.0) or 0.0))
        if pnl < 0:
            self.state.realized_loss_usd += abs(pnl)

    def _resolve_pending(self, positions: list[Any], pending: dict[str, Any]) -> None:
        matches = []
        for pos in positions:
            ticket = str(position_ticket(pos))
            if ticket in self.state.reconciled:
                continue
            if str(getattr(pos, "symbol", "")) != GOLD_SYMBOL:
                continue
            if int(getattr(pos, "magic", 0)) != GOLD_MAGIC:
                continue
            if str(getattr(pos, "comment", "")) not in {"", GOLD_COMMENT, pending.get("comment", GOLD_COMMENT)}:
                continue
            direction = "long" if int(getattr(pos, "type", 0)) == 0 else "short"
            if direction != pending.get("direction"):
                continue
            if abs(float(getattr(pos, "volume", 0.0)) - float(pending.get("volume", 0.0))) > 1e-9:
                continue
            matches.append(pos)
        if len(matches) > 1:
            raise OwnershipError("pending submission matches more than one position")
        if len(matches) == 1:
            pos = matches[0]
            ticket = str(position_ticket(pos))
            self.state.reconciled[ticket] = {
                "symbol": GOLD_SYMBOL,
                "magic": GOLD_MAGIC,
                "volume": float(pos.volume),
                "direction": pending.get("direction"),
                "sl": float(pending.get("sl", 0.0)),
                "tp": float(pending.get("tp", 0.0)),
                "preset": pending.get("preset", ""),
                "flatten_utc": pending.get("flatten_utc", ""),
                "signal_key": pending.get("signal_key", ""),
            }
            self.state.pending = None
            self.state.trades += 1
            self._log(None, "reconcile", f"adopted ticket {ticket}")
            return
        status = str(pending.get("status", "unknown"))
        if status == "rejected":
            self.state.pending = None
            self._log(None, "reconcile", "rejected submission left no position")
            return
        deals = self.terminal.history_deals_get()
        if deals is None:
            raise PreflightError("deal history is missing while reconciling an uncertain submission")
        closed_matches = []
        for deal in deals:
            if int(getattr(deal, "magic", 0)) != GOLD_MAGIC:
                continue
            if str(getattr(deal, "symbol", "")) != GOLD_SYMBOL:
                continue
            if int(getattr(deal, "entry", 0)) != 0:
                continue
            volume = float(getattr(deal, "volume", 0.0) or 0.0)
            if abs(volume - float(pending.get("volume", 0.0))) > 1e-9:
                continue
            closed_matches.append(deal)
        if len(closed_matches) == 1:
            self.state.pending = None
            self.state.trades += 1
            self._log(None, "reconcile", "uncertain submission found in deal history; not resent")
            return
        if len(closed_matches) > 1:
            raise OwnershipError("uncertain submission matches more than one deal")
        # Unknown outcome: keep the pending record and do not resend.
        pending["status"] = "unknown"
        self.state.pending = pending
        self._log(None, "reconcile", "unknown submission not retried")

    def _guard_mutation(self, request: dict[str, Any], *, position: Any | None = None) -> None:
        account = self.terminal.account_info()
        assert_demo_account(account)
        login = getattr(account, "login", None) if not isinstance(account, dict) else account.get("login")
        if self.login_at_start is not None and int(login) != int(self.login_at_start):
            raise GuardError("attached account changed before mutation")
        assert_request_symbol(request)
        info = self.terminal.symbol_info(GOLD_SYMBOL)
        assert_exact_symbol(str(request.get("symbol")), info)
        if position is not None:
            assert_manageable(position, self.state.reconciled)
        if not self.enable_demo_orders:
            raise GuardError("demo orders are not enabled")

    def _send(self, request: dict[str, Any], *, position: Any | None = None) -> Any:
        self._guard_mutation(request, position=position)
        if not self.enable_demo_orders:
            return None
        return self.terminal.order_send(request)

    def _consider_setup(
        self,
        setup: V2Setup,
        m1: pd.DataFrame,
        spec: LiveSymbolSpec,
        balance: float,
        bid: float,
        ask: float,
    ) -> str:
        key = f"{setup.preset}:{setup.local_date}:{setup.confirm_close.isoformat()}"
        if self.now < setup.confirm_close or self.now >= setup.confirm_close + pd.Timedelta(minutes=1):
            return ""
        if key in self.state.attempted_signals:
            return "already_attempted"
        if self.state.pending is not None:
            return "pending_submission"
        if self.kill_path.exists():
            return "kill_switch"
        if self.defaults.avoid_friday_late and (
            is_friday_late_israel(setup.confirm_close) or is_friday_late_israel(self.now)
        ):
            self.state.attempted_signals.append(key)
            return "friday_late"
        if self.news is None or self.news.coverage_warning:
            raise PreflightError("news calendar is missing or does not cover the session")
        if self.news.blackout(setup.confirm_close) or self.news.blackout(self.now):
            self.state.attempted_signals.append(key)
            return "news_blackout"
        fill_local = setup.confirm_close.tz_convert(setup.timezone)
        if fill_local.date() != setup.signal_time.tz_convert(setup.timezone).date():
            self.state.attempted_signals.append(key)
            return "next_day_fill"
        if setup.confirm_close >= setup.cutoff_utc or self.now >= setup.cutoff_utc:
            self.state.attempted_signals.append(key)
            return "entry_cutoff"
        if self.now >= setup.flatten_utc:
            self.state.attempted_signals.append(key)
            return "flatten_reached"

        entry = ask if setup.direction == "long" else bid
        sl = float(setup.sl)
        if setup.direction == "long":
            if entry <= sl:
                self.state.attempted_signals.append(key)
                return "fill_wrong_side_of_stop"
            stop_dist = entry - sl
        else:
            if entry >= sl:
                self.state.attempted_signals.append(key)
                return "fill_wrong_side_of_stop"
            stop_dist = sl - entry
        if stop_dist > setup.max_stop_atr * setup.atr:
            self.state.attempted_signals.append(key)
            return "stop_distance_gt_2atr"
        if setup.target_mode == "absolute":
            tp = float(setup.tp)
            reward = (tp - entry) if setup.direction == "long" else (entry - tp)
            if setup.direction == "long" and entry >= tp:
                self.state.attempted_signals.append(key)
                return "fill_wrong_side_of_target"
            if setup.direction == "short" and entry <= tp:
                self.state.attempted_signals.append(key)
                return "fill_wrong_side_of_target"
            if setup.min_rr is not None and stop_dist > 0 and (reward / stop_dist) < setup.min_rr:
                self.state.attempted_signals.append(key)
                return "reward_risk_below_min"
        else:
            tp = entry + setup.target_r * stop_dist if setup.direction == "long" else entry - setup.target_r * stop_dist

        spread = max(0.0, ask - bid)
        typical_series = expanding_typical_spread(m1)
        typical = typical_spread_at(typical_series, m1.index[-1], fallback=spread)
        if spread > self.defaults.spread_fraction_of_stop * stop_dist:
            self.state.attempted_signals.append(key)
            return "spread_gt_fraction_of_stop"
        if stop_dist < self.defaults.min_stop_vs_typical_spread * max(typical, 1e-12):
            self.state.attempted_signals.append(key)
            return "stop_too_small_vs_spread"
        stops_distance = spec.stops_level * spec.point
        if stop_dist + 1e-12 < stops_distance:
            self.state.attempted_signals.append(key)
            return "stops_level"

        if not self.enable_demo_orders:
            self._log(setup, "dry_signal", "orders_disabled")
            return "orders_disabled"

        if self.risk is None:
            raise RiskConfigError("gold risk config is required before enabling orders")
        if self.state.trades >= self.risk.max_trades_per_day:
            return "max_trades"
        if self.state.realized_loss_usd >= self.risk.max_daily_loss_usd:
            return "max_daily_loss"

        ok, lots, risk_usd, reason = lots_for_risk(
            stop_distance=stop_dist,
            balance=balance,
            risk_pct=self.risk.risk_per_trade_pct,
            spec=spec,
        )
        if not ok:
            self.state.attempted_signals.append(key)
            return reason

        account = self.terminal.account_info()
        positions_now = self._positions()
        owned = owned_positions(
            positions_now,
            account=account,
            reconciled=self.state.reconciled,
            pending=self.state.pending,
        )
        if owned:
            return "one_position_at_a_time"
        from xauusd_research.demo.guards import is_netting

        if is_netting(account) and any(str(getattr(pos, "symbol", "")) == GOLD_SYMBOL for pos in positions_now):
            raise OwnershipError("netting account already has an XAUUSD position")
        exposure = sum(float(pos.volume) for pos in owned) + lots
        if exposure - 1e-12 > self.risk.max_concurrent_exposure_lots:
            return "max_concurrent_exposure"

        quote = read_fresh_quote(
            self.terminal,
            now=self.now,
            max_quote_age_seconds=self.max_quote_age_seconds,
        )
        entry = quote.ask if setup.direction == "long" else quote.bid
        if setup.target_mode != "absolute":
            if setup.direction == "long":
                stop_dist = entry - sl
                tp = entry + setup.target_r * stop_dist
            else:
                stop_dist = sl - entry
                tp = entry - setup.target_r * stop_dist
        digits = int(spec.digits)
        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": GOLD_SYMBOL,
            "volume": float(lots),
            "type": ORDER_TYPE_BUY if setup.direction == "long" else ORDER_TYPE_SELL,
            "price": round(float(entry), digits),
            "sl": round(float(sl), digits),
            "tp": round(float(tp), digits),
            "deviation": 20,
            "magic": GOLD_MAGIC,
            "comment": GOLD_COMMENT,
            "type_time": 0,
            "type_filling": 1,
        }
        self.state.attempted_signals.append(key)
        self.state.pending = {
            "status": "submitted",
            "signal_key": key,
            "direction": setup.direction,
            "volume": float(lots),
            "sl": float(sl),
            "tp": float(tp),
            "preset": setup.preset,
            "flatten_utc": setup.flatten_utc.isoformat(),
            "comment": GOLD_COMMENT,
            "risk_usd": float(risk_usd),
            "submitted_utc": self.now.isoformat(),
        }
        save_state(self.state_path, self.state)
        self._guard_mutation(request)
        try:
            result = self.terminal.order_send(request) if self.enable_demo_orders else None
        except Exception:
            self.state.pending["status"] = "unknown"
            save_state(self.state_path, self.state)
            self.reconcile()
            return "unknown_submission"
        if result is None:
            self.state.pending["status"] = "unknown"
            save_state(self.state_path, self.state)
            self.reconcile()
            return "unknown_submission"
        retcode = int(getattr(result, "retcode", -1))
        if retcode in UNKNOWN_RETCODES or retcode in {10008, 10010}:
            self.state.pending["status"] = "unknown"
            save_state(self.state_path, self.state)
            self.reconcile()
            if self.state.pending is None:
                return "sent"
            return "unknown_submission"
        if retcode not in SUCCESS_RETCODES:
            self.state.pending["status"] = "rejected"
            save_state(self.state_path, self.state)
            self.reconcile()
            self._log(setup, "rejected", f"retcode {retcode}")
            return "rejected"
        ticket = int(getattr(result, "order", 0) or 0)
        if ticket <= 0:
            self.state.pending["status"] = "unknown"
            save_state(self.state_path, self.state)
            self.reconcile()
            return "unknown_submission"
        self.state.reconciled[str(ticket)] = {
            "symbol": GOLD_SYMBOL,
            "magic": GOLD_MAGIC,
            "volume": float(lots),
            "direction": setup.direction,
            "sl": float(sl),
            "tp": float(tp),
            "preset": setup.preset,
                "flatten_utc": setup.flatten_utc.isoformat(),
                "signal_key": key,
                "risk_usd": float(risk_usd),
            }
        self.state.pending = None
        self.state.trades += 1
        self._log(setup, "sent", f"ticket {ticket}")
        save_state(self.state_path, self.state)
        _ = COST_SCENARIOS
        return "sent"

    def _flatten_due(self, spec: LiveSymbolSpec) -> int:
        closed = 0
        account = self.terminal.account_info()
        owned = owned_positions(
            self._positions(),
            account=account,
            reconciled=self.state.reconciled,
            pending=self.state.pending,
        )
        for pos in owned:
            ticket = str(position_ticket(pos))
            record = self.state.reconciled.get(ticket)
            if record is None:
                continue
            flatten_raw = record.get("flatten_utc") or ""
            if not flatten_raw:
                continue
            flatten_at = pd.Timestamp(flatten_raw)
            if flatten_at.tzinfo is None:
                flatten_at = flatten_at.tz_localize("UTC")
            if self.now < flatten_at:
                continue
            if not self.enable_demo_orders:
                self._log(None, "flatten_skipped", "orders_disabled")
                continue
            quote = read_fresh_quote(
                self.terminal,
                now=self.now,
                max_quote_age_seconds=self.max_quote_age_seconds,
            )
            direction_long = int(pos.type) == 0
            request = {
                "action": TRADE_ACTION_DEAL,
                "symbol": GOLD_SYMBOL,
                "volume": float(pos.volume),
                "type": ORDER_TYPE_SELL if direction_long else ORDER_TYPE_BUY,
                "position": int(pos.ticket),
                "price": float(quote.bid if direction_long else quote.ask),
                "magic": GOLD_MAGIC,
                "comment": "xau_v2_flat",
            }
            result = self._send(request, position=pos)
            if result is not None and int(getattr(result, "retcode", -1)) in SUCCESS_RETCODES:
                self.state.reconciled.pop(ticket, None)
                closed += 1
                self._log(None, "flatten", f"ticket {ticket}")
        _ = spec
        return closed

    def _ensure_stops(self, spec: LiveSymbolSpec) -> int:
        modified = 0
        account = self.terminal.account_info()
        owned = owned_positions(
            self._positions(),
            account=account,
            reconciled=self.state.reconciled,
            pending=self.state.pending,
        )
        for pos in owned:
            ticket = str(position_ticket(pos))
            record = self.state.reconciled.get(ticket)
            if record is None:
                continue
            want_sl = float(record.get("sl", 0.0))
            want_tp = float(record.get("tp", 0.0))
            if abs(float(pos.sl) - want_sl) <= spec.point and abs(float(pos.tp) - want_tp) <= spec.point:
                continue
            if not self.enable_demo_orders:
                continue
            read_fresh_quote(
                self.terminal,
                now=self.now,
                max_quote_age_seconds=self.max_quote_age_seconds,
            )
            request = {
                "action": TRADE_ACTION_SLTP,
                "symbol": GOLD_SYMBOL,
                "position": int(pos.ticket),
                "sl": want_sl,
                "tp": want_tp,
            }
            result = self._send(request, position=pos)
            if result is not None and int(getattr(result, "retcode", -1)) in SUCCESS_RETCODES:
                modified += 1
        return modified


def kill_switch_active(root: Path) -> bool:
    return (Path(root) / KILL_SWITCH_RELATIVE).exists()
