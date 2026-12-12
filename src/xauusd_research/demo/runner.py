"""Gold demo-run: preflight, unchanged v2 rules, guarded demo mutations."""

from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

logger = logging.getLogger("xauusd_research.demo")

from xauusd_research.config import ResearchDefaults
from xauusd_research.costs import expanding_typical_spread, typical_spread_at
from xauusd_research.demo.clock import require_aware_utc, server_epoch_to_utc
from xauusd_research.demo.constants import (
    GOLD_COMMENT,
    GOLD_MAGIC,
    GOLD_SYMBOL,
    KILL_SWITCH_RELATIVE,
    LOCK_RELATIVE,
    LOG_RELATIVE,
    PRIMARY_PRESETS,
    SERVER_DST_RULE,
    SHARED_MAX_NEW_ENTRIES_PER_DAY,
    STATE_RELATIVE,
    DEFINITIVE_REJECT_RETCODES,
    ORDER_FINAL_STATES,
    ORDER_STATE_CANCELED,
    ORDER_STATE_EXPIRED,
    ORDER_STATE_FILLED,
    ORDER_STATE_REJECTED,
    SUCCESS_RETCODES,
    TRADE_RETCODE_DONE,
    TRADE_RETCODE_DONE_PARTIAL,
    UNKNOWN_RETCODES,
)
from xauusd_research.demo.errors import (
    ClockError,
    GuardError,
    OwnershipError,
    PreflightError,
    QuoteError,
    RiskConfigError,
)
from xauusd_research.demo.filling import allowed_filling, check_request, snap_price
from xauusd_research.demo.guards import (
    assert_demo_account,
    assert_exact_symbol,
    assert_magic_available,
    assert_manageable,
    assert_request_symbol,
    is_netting,
    owned_positions,
    position_ticket,
)
from xauusd_research.demo.lock import GoldProcessLock
from xauusd_research.demo.preflight import LiveSymbolSpec, read_fresh_quote, read_live_spec, run_preflight
from xauusd_research.demo.risk_config import GoldRiskConfig, load_risk_config
from xauusd_research.demo.sizing_live import lots_for_risk, open_risk_usd
from xauusd_research.demo.live_news import (
    LiveNewsSnapshot,
    live_news_blocks_entry,
    live_news_covers_entry,
    load_live_news,
)
from xauusd_research.demo.state import GoldDemoState, load_state, save_state
from xauusd_research.demo.telegram import (
    TelegramNotifier,
    duration_label,
    infer_close_reason,
    load_telegram_config,
    msg_close,
    msg_entry,
)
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
POLL_INTERVAL_SECONDS = 1.0
STATUS_EVERY_SECONDS = 60.0


@dataclass
class CycleResult:
    preflight_ok: bool
    sent: int
    closed: int
    modified: int
    skipped: list[str]
    notes: list[str] = field(default_factory=list)


def news_covers_entry(news: NewsCalendar | None, now: pd.Timestamp) -> bool:
    if news is None or news.coverage_warning or not news.events:
        return False
    defaults = ResearchDefaults()
    first = news.events[0].time_utc
    last = news.events[-1].time_utc
    stamp = pd.Timestamp(now).tz_convert("UTC")
    start = stamp - pd.Timedelta(minutes=defaults.news_blackout_before_min)
    end = stamp + pd.Timedelta(minutes=defaults.news_blackout_after_min)
    return bool(first <= start and last >= end)


def select_presets(selection: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if selection is None:
        raise PreflightError("preset selection is required")
    if isinstance(selection, str):
        names = [selection]
    else:
        names = list(selection)
    if not names:
        raise PreflightError("preset selection is required")
    if "both" in names:
        names = list(PRIMARY_PRESETS)
    unknown = [name for name in names if name not in PRIMARY_PRESETS]
    if unknown:
        raise PreflightError(f"unknown gold preset {unknown[0]}")
    chosen = set(names)
    return [name for name in PRIMARY_PRESETS if name in chosen]


class GoldDemoRunner:
    def __init__(
        self,
        terminal: Any,
        *,
        root: Path,
        now: pd.Timestamp,
        max_quote_age_seconds: float | None,
        preset: str | list[str] | tuple[str, ...] | None = None,
        enable_demo_orders: bool = False,
        risk_config_path: Path | None = None,
        news: NewsCalendar | None = None,
        live_news_path: Path | None = None,
        m1: pd.DataFrame | None = None,
        now_fn: Callable[[], pd.Timestamp] | None = None,
        sleeper: Callable[[float], None] | None = None,
        notifier: Any | None = None,
    ) -> None:
        self.terminal = terminal
        self.root = Path(root)
        self.now = require_aware_utc(now)
        self.now_fn = now_fn
        self.sleeper = sleeper or time.sleep
        self.max_quote_age_seconds = max_quote_age_seconds
        self.preset = preset
        self.enable_demo_orders = bool(enable_demo_orders)
        self.risk_config_path = risk_config_path
        self.news = news
        self.live_news_path = Path(live_news_path) if live_news_path is not None else None
        self.live_news: LiveNewsSnapshot | None = None
        self.login_at_start: int | None = None
        self.m1_override = m1
        self.lock = GoldProcessLock(self.root / LOCK_RELATIVE)
        self.state_path = self.root / STATE_RELATIVE
        self.log_path = self.root / LOG_RELATIVE
        self.kill_path = self.root / KILL_SWITCH_RELATIVE
        self.state = GoldDemoState()
        self.risk: GoldRiskConfig | None = None
        self.defaults = ResearchDefaults()
        self._stop = False
        self.cycles_run = 0
        self._risk_blocked = False
        self._risk_loaded = False
        self._last_status_monotonic = 0.0
        self._tg = notifier if notifier is not None else TelegramNotifier(load_telegram_config())

    def request_stop(self) -> None:
        self._stop = True

    def _status(self, result: CycleResult, *, force: bool = False) -> None:
        now_mono = time.monotonic()
        interesting = bool(result.sent or result.closed or result.modified or result.skipped or result.notes)
        due = (now_mono - self._last_status_monotonic) >= STATUS_EVERY_SECONDS
        if not force and not interesting and not due:
            return
        self._last_status_monotonic = now_mono
        open_n = len(self.state.reconciled)
        risk = self.risk
        logger.info(
            "alive utc=%s israel=%s orders=%s open=%d day_trades=%d/%s day_R=%+.2f "
            "sent=%d closed=%d modified=%d skipped=%s",
            self.now.isoformat(),
            utc_to_israel(self.now).strftime("%Y-%m-%d %H:%M"),
            "ON" if self.enable_demo_orders else "OFF",
            open_n,
            int(self.state.trades),
            risk.max_trades_per_day if risk is not None else "?",
            float(self.state.realized_r or 0.0),
            result.sent,
            result.closed,
            result.modified,
            ",".join(result.skipped[:6]) if result.skipped else "-",
        )

    def run_once(self, *, acquire_lock: bool = True) -> CycleResult:
        if acquire_lock:
            self.lock.acquire()
        try:
            return self._cycle()
        finally:
            if acquire_lock:
                self.lock.release()

    def run(
        self,
        *,
        once: bool = False,
        max_cycles: int | None = None,
        acquire_lock: bool = True,
    ) -> CycleResult:
        """Continuous unless once is true. The gold lock is held for the whole process."""
        if acquire_lock:
            self.lock.acquire()
        last = CycleResult(True, 0, 0, 0, [])
        logger.info(
            "demo-run start presets=%s orders=%s news=%s risk=%s",
            select_presets(self.preset),
            "ON" if self.enable_demo_orders else "OFF",
            self.live_news_path,
            self.risk_config_path,
        )
        try:
            try:
                while not self._stop:
                    if self.now_fn is not None:
                        self.now = require_aware_utc(self.now_fn())
                    try:
                        last = self._cycle()
                        self._status(last, force=self.cycles_run == 0)
                    except (QuoteError, ClockError) as exc:
                        self._log(None, "quote", str(exc))
                        last = CycleResult(False, 0, 0, 0, [], [str(exc)])
                        logger.warning("quote/clock: %s", exc)
                    except RiskConfigError as exc:
                        self._log(None, "risk_config", str(exc))
                        last = CycleResult(False, 0, 0, 0, [], [str(exc)])
                        logger.warning("risk_config: %s", exc)
                    except PreflightError as exc:
                        if self._reconnect(exc):
                            last = CycleResult(False, 0, 0, 0, [], [str(exc)])
                            logger.warning("preflight reconnect: %s", exc)
                        else:
                            raise
                    self.cycles_run += 1
                    if once or (max_cycles is not None and self.cycles_run >= max_cycles):
                        break
                    self.sleeper(POLL_INTERVAL_SECONDS)
            except KeyboardInterrupt:
                self._stop = True
            except Exception:
                self._shutdown_manage()
                raise
            self._shutdown_manage()
            return last
        finally:
            if acquire_lock:
                self.lock.release()

    def _reconnect(self, exc: Exception) -> bool:
        attach = getattr(self.terminal, "attach", None)
        if attach is None:
            return False
        try:
            if self.terminal.account_info() is not None:
                return False
        except Exception:
            pass
        try:
            attach()
        except Exception:
            return False
        self._log(None, "reconnect", str(exc))
        return True

    def _shutdown_manage(self) -> None:
        """On shutdown, manage owned exits once more, then leave remaining positions at the broker."""
        try:
            if self.now_fn is not None:
                self.now = require_aware_utc(self.now_fn())
            spec = read_live_spec(self.terminal, GOLD_SYMBOL)
            self.state = load_state(self.state_path)
            self._roll_day()
            self.reconcile()
            self._flatten_due(spec)
            self._ensure_stops(spec)
            save_state(self.state_path, self.state)
            self._log(None, "shutdown", "managed owned exits; open positions stay at the broker with SL/TP")
        except Exception as exc:  # noqa: BLE001 - shutdown must still release the lock
            self._log(None, "shutdown", f"exit management incomplete: {exc}")

    def _quote(self):
        if self.now_fn is not None:
            self.now = require_aware_utc(self.now_fn())
        return read_fresh_quote(
            self.terminal,
            now=self.now,
            max_quote_age_seconds=self.max_quote_age_seconds,
        )

    def _refresh_account(self) -> Any:
        account = self.terminal.account_info()
        if account is None:
            raise PreflightError("account_info is missing")
        assert_demo_account(account)
        login = getattr(account, "login", None) if not isinstance(account, dict) else account.get("login")
        if login is None:
            raise GuardError("account login is missing")
        if self.login_at_start is None:
            self.login_at_start = int(login)
        elif int(login) != int(self.login_at_start):
            raise GuardError("attached account changed")
        return account

    def _cycle(self) -> CycleResult:
        assert_magic_available(GOLD_MAGIC)
        if self.now_fn is not None:
            self.now = require_aware_utc(self.now_fn())
        account = self._refresh_account()
        report = run_preflight(
            self.terminal,
            now=self.now,
            max_quote_age_seconds=self.max_quote_age_seconds,
        )
        if self.login_at_start is None:
            self.login_at_start = report.login
        elif int(report.login) != int(self.login_at_start):
            raise GuardError("attached account changed")
        self.state = load_state(self.state_path)
        self._roll_day()
        self._reload_live_news()
        notes: list[str] = []
        skipped: list[str] = []
        sent = closed = modified = 0

        if self.enable_demo_orders:
            try:
                self.risk = load_risk_config(self.risk_config_path)
            except RiskConfigError:
                if not self._risk_loaded:
                    raise
                self._log(None, "risk_config", "risk config unreadable; new entries blocked")
                self.risk = None
                self._risk_blocked = True
            else:
                self._risk_blocked = False
                self._risk_loaded = True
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

        self.reconcile()
        selected = select_presets(self.preset)
        presets = [item for item in V2_PRESETS if item.name in selected]
        m5 = complete_closed_m5(m1)
        balance = float(getattr(account, "balance", report.balance))
        for preset in presets:
            built = generate_setups(m5, preset)
            for setup in built.setups:
                decision = self._consider_setup(setup, m1, report.spec, balance, report.quote.bid, report.quote.ask)
                if decision == "sent":
                    sent += 1
                    logger.info("ENTRY sent preset=%s direction=%s", setup.preset, setup.direction)
                elif decision:
                    skipped.append(decision)
                    self._log(setup, "skip", decision)
                    logger.info("skip preset=%s reason=%s", setup.preset, decision)
        if closed:
            logger.info("managed closes=%d", closed)
        if modified:
            logger.info("stop/TP modifies=%d", modified)
        save_state(self.state_path, self.state)
        return CycleResult(True, sent, closed, modified, skipped, notes)

    def _reload_live_news(self) -> None:
        if self.live_news_path is None:
            self.live_news = None
            return
        self.live_news = load_live_news(self.live_news_path)
        self.news = self.live_news.calendar

    def _news_allows_entry(self, confirm: pd.Timestamp | None = None) -> bool:
        if self.live_news_path is not None:
            if self.live_news is None:
                return False
            return live_news_covers_entry(self.live_news, self.now, confirm)
        return news_covers_entry(self.news, self.now)

    def _unknown_open_risk(self, spec: LiveSymbolSpec) -> str:
        if not self.state.reconciled:
            return ""
        positions = {str(position_ticket(pos)): pos for pos in self._positions()}
        for ticket, record in self.state.reconciled.items():
            pos = positions.get(ticket)
            if pos is None:
                return "unknown_open_risk"
            ok, measured, reason = open_risk_usd(
                fill_price=getattr(pos, "price_open", None),
                volume=getattr(pos, "volume", None),
                stop=getattr(pos, "sl", None),
                verified_stop=record.get("sl"),
                spec=spec,
            )
            if not ok:
                return reason
            record["open_risk_usd"] = measured
        return ""

    def _unaccounted_blocks_entry(self) -> str:
        if self.state.pending is not None:
            return "pending_submission"
        if self.state.awaiting_pnl:
            return "unaccounted_close"
        return ""

    def _entry_slots_used(self) -> int:
        reserved = 0
        pending = self.state.pending
        if pending is not None and pending.get("kind") in {None, "", "entry"}:
            reserved = 1
        return int(self.state.trades) + reserved

    def _entry_cap(self) -> int:
        if self.risk is None:
            return 0
        return min(int(self.risk.max_trades_per_day), SHARED_MAX_NEW_ENTRIES_PER_DAY)

    def _roll_day(self) -> None:
        day = str(utc_to_israel(self.now).date())
        if self.state.day != day:
            self.state.day = day
            self.state.trades = 0
            self.state.realized_loss_usd = 0.0
            self.state.realized_r = 0.0
            self.state.blocked_reason = ""

    def _notify(self, text: str) -> None:
        try:
            self._tg.notify(text)
        except Exception:  # noqa: BLE001 - notifications must never break trading
            pass

    def _notify_entry(self, ticket: str, record: dict[str, Any], *, rr: float) -> None:
        try:
            if ticket in self.state.notified_entry_tickets:
                return
            price = float(record.get("price_open", 0.0) or 0.0)
            sl = float(record.get("sl", 0.0) or 0.0)
            tp = float(record.get("tp", 0.0) or 0.0)
            risk = float(record.get("open_risk_usd", record.get("risk_usd", 0.0)) or 0.0)
            text = msg_entry(
                direction=str(record.get("direction", "")),
                symbol=GOLD_SYMBOL,
                price=price,
                sl=sl,
                tp=tp,
                lot=float(record.get("volume", 0.0) or 0.0),
                risk_usd=risk,
                risk_r=1.0,
                rr=float(rr),
                when=self.now.to_pydatetime(),
            )
            self.state.notified_entry_tickets.append(ticket)
            try:
                save_state(self.state_path, self.state)
            except Exception:  # noqa: BLE001 - a failed marker must not resend later from memory only
                self.state.notified_entry_tickets.remove(ticket)
                return
            self._notify(text)
        except Exception:  # noqa: BLE001 - notifications must never break trading
            pass

    def _notify_close(
        self,
        ticket: str,
        record: dict[str, Any],
        *,
        pnl: float,
        exit_price: float,
        close_time: Any,
        close_day: str = "",
    ) -> None:
        try:
            if ticket in self.state.notified_close_tickets:
                return
            entry = float(record.get("price_open", 0.0) or 0.0)
            risk = float(record.get("open_risk_usd", record.get("risk_usd", 0.0)) or 0.0)
            r_mult = (float(pnl) / risk) if risk > 0 else 0.0
            if not close_day or close_day == self.state.day:
                self.state.realized_r += r_mult
            opened_raw = record.get("opened_utc") or ""
            duration = "0м"
            if opened_raw:
                start = pd.Timestamp(opened_raw)
                end = pd.Timestamp(close_time) if close_time is not None else self.now
                if start.tzinfo is None:
                    start = start.tz_localize("UTC")
                if getattr(end, "tzinfo", None) is None:
                    end = pd.Timestamp(end).tz_localize("UTC")
                duration = duration_label(start.to_pydatetime(), pd.Timestamp(end).to_pydatetime())
            max_trades = self._entry_cap() or 5
            reason = infer_close_reason(record, float(exit_price))
            text = msg_close(
                win=float(pnl) > 0,
                r_mult=r_mult,
                pnl_usd=float(pnl),
                entry=entry,
                exit_price=float(exit_price),
                duration=duration,
                day_r=float(self.state.realized_r),
                trades_today=int(self.state.trades),
                max_trades=max_trades,
                reason=reason,
                when=self.now.to_pydatetime(),
            )
            self.state.notified_close_tickets.append(ticket)
            try:
                save_state(self.state_path, self.state)
            except Exception:  # noqa: BLE001
                self.state.notified_close_tickets.remove(ticket)
                return
            self._notify(text)
        except Exception:  # noqa: BLE001 - notifications must never break trading
            pass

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
        scoped = self.terminal.positions_get(symbol=GOLD_SYMBOL)
        if scoped is None:
            raise PreflightError("positions are missing")
        rows = list(scoped)
        known = set(self.state.reconciled) | set(self.state.awaiting_pnl)
        seen = {str(position_ticket(pos)) for pos in rows}
        for ticket in known:
            if ticket in seen:
                continue
            found = self.terminal.positions_get(ticket=int(ticket))
            if found is None:
                raise PreflightError("positions are missing")
            for pos in found:
                rows.append(pos)
                if int(getattr(pos, "magic", 0) or 0) == GOLD_MAGIC and str(getattr(pos, "symbol", "")) != GOLD_SYMBOL:
                    raise OwnershipError("gold magic is present on a symbol other than XAUUSD")
        return rows

    def reconcile(self) -> None:
        account = self._refresh_account()
        positions = self._positions()
        pending = self.state.pending
        if pending is not None and pending.get("kind") == "close":
            self._resolve_pending_close(positions, pending)
            pending = self.state.pending
        elif pending is not None and pending.get("kind") == "modify":
            self._resolve_pending_modify(positions, pending)
            pending = self.state.pending
        elif pending is not None:
            self._resolve_pending(positions, pending)
            pending = self.state.pending
        owned_positions(positions, account=account, reconciled=self.state.reconciled, pending=pending)
        live_tickets = {str(position_ticket(pos)) for pos in positions}
        for ticket in list(self.state.reconciled):
            if ticket not in live_tickets:
                self.state.awaiting_pnl[ticket] = dict(self.state.reconciled[ticket])
                self.state.reconciled.pop(ticket, None)
        self._book_awaiting()

    def _book_awaiting(self) -> None:
        for ticket in list(self.state.awaiting_pnl):
            if ticket in self.state.booked_close_tickets:
                self.state.awaiting_pnl.pop(ticket, None)
                continue
            deals = self.terminal.history_deals_get(position=int(ticket))
            if deals is None:
                raise PreflightError("deal history is missing while booking a closed gold ticket")
            matched = []
            for deal in deals:
                position_id = str(getattr(deal, "position_id", getattr(deal, "position", "")))
                if position_id != str(ticket):
                    continue
                magic = int(getattr(deal, "magic", 0) or 0)
                if magic not in {0, GOLD_MAGIC}:
                    continue
                if str(getattr(deal, "symbol", GOLD_SYMBOL)) != GOLD_SYMBOL:
                    continue
                matched.append(deal)
            if not matched:
                continue
            if any(not getattr(deal, "time", None) for deal in matched):
                continue
            entry_volume = 0.0
            exit_volume = 0.0
            latest_exit = None
            for deal in matched:
                entry_kind = int(getattr(deal, "entry", 0) or 0)
                volume = float(getattr(deal, "volume", 0.0) or 0.0)
                if entry_kind == 0:
                    entry_volume += volume
                elif entry_kind in {1, 3}:
                    exit_volume += volume
                    if latest_exit is None or int(deal.time) >= int(latest_exit):
                        latest_exit = deal.time
            if entry_volume <= 0 or exit_volume + 1e-9 < entry_volume or latest_exit is None:
                continue
            pnl = 0.0
            for deal in matched:
                pnl += float(getattr(deal, "profit", 0.0) or 0.0)
                pnl += float(getattr(deal, "commission", 0.0) or 0.0)
                pnl += float(getattr(deal, "swap", 0.0) or 0.0)
                pnl += float(getattr(deal, "fee", 0.0) or 0.0)
            close_day = str(utc_to_israel(server_epoch_to_utc(latest_exit, dst_rule=SERVER_DST_RULE)).date())
            if pnl < 0 and close_day == self.state.day:
                self.state.realized_loss_usd += abs(pnl)
            self.state.booked_close_tickets.append(ticket)
            record = dict(self.state.awaiting_pnl.get(ticket) or {})
            self.state.awaiting_pnl.pop(ticket, None)
            exit_price = float(record.get("close_price", 0.0) or 0.0)
            weighted = 0.0
            weight = 0.0
            for deal in matched:
                if int(getattr(deal, "entry", 0) or 0) in {1, 3} and getattr(deal, "price", None) is not None:
                    volume = float(getattr(deal, "volume", 0.0) or 0.0)
                    if volume <= 0:
                        volume = 1.0
                    weighted += float(deal.price) * volume
                    weight += volume
            if weight > 0:
                exit_price = weighted / weight
            close_utc = server_epoch_to_utc(latest_exit, dst_rule=SERVER_DST_RULE)
            self._notify_close(
                ticket,
                record,
                pnl=pnl,
                exit_price=exit_price,
                close_time=close_utc,
                close_day=close_day,
            )
            self._log(None, "booked_close", f"ticket {ticket} pnl {pnl:.2f}")

    def _resolve_pending_close(self, positions: list[Any], pending: dict[str, Any]) -> None:
        ticket = str(pending.get("ticket") or "")
        live = [pos for pos in positions if str(position_ticket(pos)) == ticket]
        if len(live) > 1:
            raise OwnershipError("close ticket matches more than one position")
        if not live:
            order = self._exact_close_order(ticket, pending)
            if order is not None and int(getattr(order, "state", -1)) not in ORDER_FINAL_STATES:
                self.state.pending = pending
                self._log(None, "reconcile", "close order is not final; not retried")
                return
            if order is not None and not self._close_fills_reconciled(ticket, pending, live_volume=0.0):
                self.state.pending = pending
                self._log(None, "reconcile", "close fills are not reconciled; not retried")
                return
            record = self.state.reconciled.get(ticket) or self.state.awaiting_pnl.get(ticket) or {
                "symbol": GOLD_SYMBOL,
                "magic": GOLD_MAGIC,
            }
            if str(record.get("symbol", GOLD_SYMBOL)) != GOLD_SYMBOL or int(record.get("magic", GOLD_MAGIC)) != GOLD_MAGIC:
                raise OwnershipError("closed ticket ownership does not match gold")
            if ticket not in self.state.booked_close_tickets:
                self.state.awaiting_pnl[ticket] = dict(record)
            self.state.reconciled.pop(ticket, None)
            self.state.pending = None
            self._book_awaiting()
            self._log(None, "reconcile", f"close ticket {ticket} confirmed absent")
            return
        fresh = live[0]
        if int(getattr(fresh, "magic", 0)) != GOLD_MAGIC or str(getattr(fresh, "symbol", "")) != GOLD_SYMBOL:
            raise OwnershipError("pending close ticket ownership changed")
        live_volume = float(getattr(fresh, "volume", 0.0))
        requested = float(pending.get("volume", 0.0))
        order = self._exact_close_order(ticket, pending)
        if order is None or int(getattr(order, "state", -1)) not in ORDER_FINAL_STATES:
            if str(pending.get("status")) != "rejected":
                pending["status"] = "unknown"
            self.state.pending = pending
            self._log(None, "reconcile", "unsettled close not retried")
            return
        if not self._close_fills_reconciled(ticket, pending, live_volume=live_volume):
            self.state.pending = pending
            self._log(None, "reconcile", "close fills are not reconciled; not retried")
            return
        state = int(getattr(order, "state", -1))
        if state == ORDER_STATE_FILLED and live_volume <= 1e-9:
            record = self.state.reconciled.pop(ticket, None) or {
                "symbol": GOLD_SYMBOL,
                "magic": GOLD_MAGIC,
            }
            self.state.awaiting_pnl[ticket] = dict(record)
            self.state.pending = None
            self._book_awaiting()
            return
        if state in {ORDER_STATE_CANCELED, ORDER_STATE_EXPIRED, ORDER_STATE_REJECTED} and live_volume > 1e-9:
            if ticket in self.state.reconciled:
                self.state.reconciled[ticket]["volume"] = live_volume
            self.state.pending = None
            self._log(None, "reconcile", f"close remainder canceled for ticket {ticket}; one follow-up allowed")
            return
        if state == ORDER_STATE_FILLED and live_volume + 1e-9 < requested and ticket in self.state.reconciled:
            self.state.reconciled[ticket]["volume"] = live_volume
            self.state.pending = None
            self._log(None, "reconcile", f"close order filled for ticket {ticket}")
            return
        if state == ORDER_STATE_REJECTED and abs(live_volume - requested) <= 1e-9:
            self.state.pending = None
            self._log(None, "reconcile", f"close ticket {ticket} rejection confirmed by order history")
            return
        self.state.pending = pending
        self._log(None, "reconcile", "unsettled close not retried")

    def _exact_close_order(self, ticket: str, pending: dict[str, Any]) -> Any | None:
        wanted = pending.get("order")
        candidates: list[Any] = []
        live_orders = self.terminal.orders_get(symbol=GOLD_SYMBOL)
        if live_orders is None:
            return None
        candidates.extend(list(live_orders))
        getter = getattr(self.terminal, "history_orders_get", None)
        if callable(getter):
            history = getter(position=int(ticket))
            if history is None:
                return None
            candidates.extend(list(history))
        submitted_raw = pending.get("submitted_utc")
        submitted = None
        if submitted_raw:
            submitted = pd.Timestamp(submitted_raw)
            if submitted.tzinfo is None:
                submitted = submitted.tz_localize("UTC")
        matches = []
        seen: set[int] = set()
        for order in candidates:
            order_ticket = int(getattr(order, "ticket", 0) or 0)
            if order_ticket in seen:
                continue
            seen.add(order_ticket)
            if wanted not in {None, "", 0, "0"} and order_ticket != int(wanted):
                continue
            if str(getattr(order, "symbol", "")) != GOLD_SYMBOL:
                continue
            magic = int(getattr(order, "magic", 0) or 0)
            if magic not in {0, GOLD_MAGIC}:
                continue
            if str(getattr(order, "comment", "")) not in {"", "xau_v2_flat"}:
                continue
            position_id = str(getattr(order, "position_id", getattr(order, "position", ticket)))
            if position_id not in {ticket, "0", ""}:
                continue
            raw_time = getattr(order, "time_setup", getattr(order, "time", None))
            if submitted is not None and raw_time:
                order_utc = server_epoch_to_utc(raw_time, dst_rule=SERVER_DST_RULE)
                if order_utc + pd.Timedelta(seconds=2) < submitted:
                    continue
            matches.append(order)
        if len(matches) != 1:
            return None
        return matches[0]

    def _close_fills_reconciled(self, ticket: str, pending: dict[str, Any], *, live_volume: float) -> bool:
        deals = self.terminal.history_deals_get(position=int(ticket))
        if deals is None:
            raise PreflightError("deal history is missing while reconciling a close")
        submitted_raw = pending.get("submitted_utc")
        submitted = pd.Timestamp(submitted_raw) if submitted_raw else None
        if submitted is not None and submitted.tzinfo is None:
            submitted = submitted.tz_localize("UTC")
        order_ticket = pending.get("order")
        filled = 0.0
        for deal in deals:
            if str(getattr(deal, "position_id", getattr(deal, "position", ""))) != ticket:
                continue
            if str(getattr(deal, "symbol", GOLD_SYMBOL)) != GOLD_SYMBOL:
                continue
            if int(getattr(deal, "entry", 0) or 0) not in {1, 3}:
                continue
            deal_order = getattr(deal, "order", None)
            if order_ticket not in {None, "", 0, "0"} and deal_order not in {None, "", 0} and int(deal_order) != int(order_ticket):
                continue
            raw_time = getattr(deal, "time", None)
            if submitted is not None and raw_time:
                deal_utc = server_epoch_to_utc(raw_time, dst_rule=SERVER_DST_RULE)
                if deal_utc + pd.Timedelta(seconds=2) < submitted:
                    continue
            filled += float(getattr(deal, "volume", 0.0) or 0.0)
        expected = float(pending.get("volume", 0.0)) - float(live_volume)
        if expected < -1e-9:
            return False
        return abs(filled - expected) <= 1e-9

    def _entry_rejected_by_history(self, pending: dict[str, Any]) -> bool:
        getter = getattr(self.terminal, "history_orders_get", None)
        if not callable(getter):
            return False
        submitted_raw = pending.get("submitted_utc")
        if not submitted_raw:
            return False
        submitted = pd.Timestamp(submitted_raw)
        if submitted.tzinfo is None:
            submitted = submitted.tz_localize("UTC")
        orders = getter(submitted.to_pydatetime(), self.now.to_pydatetime())
        if orders is None:
            return False
        matches = []
        for order in orders:
            if str(getattr(order, "symbol", "")) != GOLD_SYMBOL:
                continue
            if int(getattr(order, "magic", 0) or 0) != GOLD_MAGIC:
                continue
            if str(getattr(order, "comment", "")) not in {"", GOLD_COMMENT}:
                continue
            raw_time = getattr(order, "time_setup", getattr(order, "time", None))
            if raw_time:
                order_utc = server_epoch_to_utc(raw_time, dst_rule=SERVER_DST_RULE)
                if order_utc + pd.Timedelta(seconds=2) < submitted:
                    continue
            matches.append(order)
        if len(matches) != 1:
            return False
        return int(getattr(matches[0], "state", -1)) in {
            ORDER_STATE_CANCELED,
            ORDER_STATE_REJECTED,
            ORDER_STATE_EXPIRED,
        }

    def _close_rejected_by_history(self, ticket: str, pending: dict[str, Any]) -> bool:
        getter = getattr(self.terminal, "history_orders_get", None)
        if not callable(getter):
            return False
        orders = getter(position=int(ticket))
        if orders is None:
            return False
        submitted_raw = pending.get("submitted_utc")
        submitted = None
        if submitted_raw:
            submitted = pd.Timestamp(submitted_raw)
            if submitted.tzinfo is None:
                submitted = submitted.tz_localize("UTC")
        matches = []
        for order in orders:
            if str(getattr(order, "symbol", "")) != GOLD_SYMBOL:
                continue
            magic = int(getattr(order, "magic", 0) or 0)
            if magic not in {0, GOLD_MAGIC}:
                continue
            if str(getattr(order, "comment", "")) not in {"", "xau_v2_flat", str(pending.get("comment", "xau_v2_flat"))}:
                continue
            position_id = str(getattr(order, "position_id", getattr(order, "position", ticket)))
            if position_id not in {ticket, "0", ""}:
                continue
            raw_time = getattr(order, "time_setup", getattr(order, "time", None))
            if submitted is not None and raw_time:
                order_utc = server_epoch_to_utc(raw_time, dst_rule=SERVER_DST_RULE)
                if order_utc + pd.Timedelta(seconds=2) < submitted:
                    continue
            matches.append(order)
        if len(matches) != 1:
            return False
        state = int(getattr(matches[0], "state", -1))
        return state in {ORDER_STATE_CANCELED, ORDER_STATE_REJECTED, ORDER_STATE_EXPIRED}

    def _resolve_pending_modify(self, positions: list[Any], pending: dict[str, Any]) -> None:
        ticket = str(pending.get("ticket") or "")
        live = [pos for pos in positions if str(position_ticket(pos)) == ticket]
        if len(live) > 1:
            raise OwnershipError("modify ticket matches more than one position")
        if not live:
            self.state.pending = None
            self._log(None, "reconcile", f"modify ticket {ticket} is no longer open")
            return
        fresh = live[0]
        if int(getattr(fresh, "magic", 0)) != GOLD_MAGIC or str(getattr(fresh, "symbol", "")) != GOLD_SYMBOL:
            raise OwnershipError("pending modify ticket ownership changed")
        want_sl = float(pending.get("sl", 0.0))
        want_tp = float(pending.get("tp", 0.0))
        point = float(pending.get("point", 0.01) or 0.01)
        if abs(float(fresh.sl) - want_sl) <= point and abs(float(fresh.tp) - want_tp) <= point:
            self.state.pending = None
            self._log(None, "reconcile", f"modify ticket {ticket} confirmed on the position")
            return
        prior_sl = float(pending.get("prior_sl", 0.0))
        prior_tp = float(pending.get("prior_tp", 0.0))
        if (
            str(pending.get("status")) == "rejected"
            and abs(float(fresh.sl) - prior_sl) <= point
            and abs(float(fresh.tp) - prior_tp) <= point
        ):
            self.state.pending = None
            self._log(None, "reconcile", f"modify ticket {ticket} rejection confirmed")
            return
        self.state.pending = pending
        self._log(None, "reconcile", "unsettled modify not retried")

    def _resolve_pending(self, positions: list[Any], pending: dict[str, Any]) -> None:
        matches = []
        for pos in positions:
            ticket = str(position_ticket(pos))
            if ticket in self.state.reconciled or ticket in self.state.awaiting_pnl:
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
            volume = float(getattr(pos, "volume", 0.0))
            requested = float(pending.get("volume", 0.0))
            if volume - 1e-9 > requested or volume <= 0:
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
                "price_open": float(getattr(pos, "price_open", 0.0) or 0.0),
                "direction": pending.get("direction"),
                "sl": float(pending.get("sl", 0.0)),
                "tp": float(pending.get("tp", 0.0)),
                "preset": pending.get("preset", ""),
                "flatten_utc": pending.get("flatten_utc", ""),
                "signal_key": pending.get("signal_key", ""),
                "risk_usd": float(pending.get("risk_usd", 0.0) or 0.0),
                "opened_utc": self.now.isoformat(),
            }
            adopted = self.state.reconciled[ticket]
            entry_px = float(adopted.get("price_open", 0.0) or 0.0)
            sl_px = float(adopted.get("sl", 0.0) or 0.0)
            tp_px = float(adopted.get("tp", 0.0) or 0.0)
            stop_dist = abs(entry_px - sl_px)
            adopted_rr = (abs(tp_px - entry_px) / stop_dist) if stop_dist > 0 else 0.0
            self.state.pending = None
            self.state.trades += 1
            self._notify_entry(ticket, adopted, rr=adopted_rr)
            self._log(None, "reconcile", f"adopted ticket {ticket} volume {float(pos.volume)}")
            return
        status = str(pending.get("status", "unknown"))
        if status == "rejected" and self._entry_rejected_by_history(pending):
            self.state.pending = None
            self._log(None, "reconcile", "rejected submission confirmed by order history")
            return
        if status == "rejected":
            self.state.pending = pending
            self._log(None, "reconcile", "rejected submission not yet confirmed; not retried")
            return
        submitted_raw = pending.get("submitted_utc")
        if not submitted_raw:
            pending["status"] = "unknown"
            self.state.pending = pending
            self._log(None, "reconcile", "unknown submission missing submit time; not retried")
            return
        submitted = pd.Timestamp(submitted_raw)
        if submitted.tzinfo is None:
            submitted = submitted.tz_localize("UTC")
        deals = self.terminal.history_deals_get(
            submitted.to_pydatetime(),
            self.now.to_pydatetime(),
        )
        if deals is None:
            raise PreflightError("deal history is missing while reconciling an uncertain submission")
        known = set(self.state.reconciled) | set(self.state.awaiting_pnl) | set(self.state.booked_close_tickets)
        closed_matches = []
        for deal in deals:
            if int(getattr(deal, "magic", 0)) != GOLD_MAGIC:
                continue
            if str(getattr(deal, "symbol", "")) != GOLD_SYMBOL:
                continue
            if int(getattr(deal, "entry", 0)) != 0:
                continue
            ticket = str(getattr(deal, "position_id", getattr(deal, "position", "")) or "")
            if not ticket or ticket in known:
                continue
            raw_time = getattr(deal, "time", None)
            if not raw_time:
                continue
            deal_utc = server_epoch_to_utc(raw_time, dst_rule=SERVER_DST_RULE)
            if deal_utc + pd.Timedelta(seconds=2) < submitted:
                continue
            volume = float(getattr(deal, "volume", 0.0) or 0.0)
            requested = float(pending.get("volume", 0.0))
            if volume <= 0 or volume - 1e-9 > requested:
                continue
            closed_matches.append(deal)
        if len(closed_matches) == 1:
            deal = closed_matches[0]
            ticket = str(getattr(deal, "position_id", getattr(deal, "position", "")) or "")
            if ticket and ticket not in self.state.booked_close_tickets:
                deal_utc = server_epoch_to_utc(getattr(deal, "time", 0), dst_rule=SERVER_DST_RULE)
                recovered = {
                    "symbol": GOLD_SYMBOL,
                    "magic": GOLD_MAGIC,
                    "volume": float(getattr(deal, "volume", 0.0) or 0.0),
                    "price_open": float(getattr(deal, "price", 0.0) or 0.0),
                    "direction": pending.get("direction"),
                    "sl": float(pending.get("sl", 0.0) or 0.0),
                    "tp": float(pending.get("tp", 0.0) or 0.0),
                    "preset": pending.get("preset", ""),
                    "flatten_utc": pending.get("flatten_utc", ""),
                    "signal_key": pending.get("signal_key", ""),
                    "risk_usd": float(pending.get("risk_usd", 0.0) or 0.0),
                    "opened_utc": deal_utc.isoformat(),
                }
                self.state.awaiting_pnl[ticket] = recovered
                entry_px = float(recovered["price_open"])
                sl_px = float(recovered["sl"])
                tp_px = float(recovered["tp"])
                stop_dist = abs(entry_px - sl_px)
                recovered_rr = (abs(tp_px - entry_px) / stop_dist) if stop_dist > 0 else 0.0
                self._notify_entry(ticket, recovered, rr=recovered_rr)
            self.state.pending = None
            self.state.trades += 1
            self._book_awaiting()
            self._log(None, "reconcile", "uncertain submission found in deal history; not resent")
            return
        if len(closed_matches) > 1:
            raise OwnershipError("uncertain submission matches more than one deal")
        pending["status"] = "unknown"
        self.state.pending = pending
        self._log(None, "reconcile", "unknown submission not retried")

    def _guard_mutation(self, request: dict[str, Any], *, position: Any | None = None) -> None:
        account = self._refresh_account()
        assert_demo_account(account)
        assert_request_symbol(request)
        info = self.terminal.symbol_info(GOLD_SYMBOL)
        assert_exact_symbol(str(request.get("symbol")), info)
        if position is not None:
            fresh = self._refetch_position(int(position.ticket), int(position.magic))
            assert_manageable(fresh, self.state.reconciled)
        if not self.enable_demo_orders:
            raise GuardError("demo orders are not enabled")

    def _refetch_position(self, ticket: int, magic: int) -> Any:
        rows = self.terminal.positions_get(ticket=int(ticket))
        if rows is None:
            raise OwnershipError("positions are missing while confirming ticket")
        matches = [pos for pos in rows if int(getattr(pos, "ticket", 0)) == int(ticket)]
        if len(matches) != 1:
            raise OwnershipError("position ticket could not be confirmed")
        fresh = matches[0]
        if int(getattr(fresh, "magic", 0)) != int(magic) or int(magic) != GOLD_MAGIC:
            raise OwnershipError("position magic does not match the gold ticket")
        if str(getattr(fresh, "symbol", "")) != GOLD_SYMBOL:
            raise OwnershipError("position symbol is not exact XAUUSD")
        return fresh

    def _send(self, request: dict[str, Any], *, position: Any | None = None) -> Any:
        self._guard_mutation(request, position=position)
        if not self.enable_demo_orders:
            return None
        check_request(self.terminal, request)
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
        self.reconcile()
        key = f"{setup.preset}:{setup.local_date}:{setup.confirm_close.isoformat()}"
        if self.now < setup.confirm_close:
            return ""
        if self.now >= setup.confirm_close + pd.Timedelta(minutes=1):
            if key not in self.state.attempted_signals:
                self.state.attempted_signals.append(key)
                return "missed_signal"
            return ""
        if key in self.state.attempted_signals:
            return "already_attempted"
        if self.enable_demo_orders:
            unknown = self._unknown_open_risk(spec)
            if unknown:
                return unknown
        blocked = self._unaccounted_blocks_entry()
        if blocked:
            return blocked
        if self.kill_path.exists():
            return "kill_switch"
        if not self._news_allows_entry(setup.confirm_close):
            return "stale_news"
        if (
            self.live_news_path is not None
            and self.live_news is not None
            and live_news_blocks_entry(self.live_news, self.now, setup.confirm_close)
        ):
            self.state.attempted_signals.append(key)
            return "news_blackout"
        if self.defaults.avoid_friday_late and (
            is_friday_late_israel(setup.confirm_close) or is_friday_late_israel(self.now)
        ):
            self.state.attempted_signals.append(key)
            return "friday_late"
        if self.news is not None and (self.news.blackout(setup.confirm_close) or self.news.blackout(self.now)):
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

        quote = self._quote()
        bid = quote.bid
        ask = quote.ask
        entry = ask if setup.direction == "long" else bid
        sl = float(setup.sl)
        digits = int(spec.digits)
        entry = snap_price(entry, spec.tick_size, digits)
        sl = snap_price(sl, spec.tick_size, digits)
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
            tp = snap_price(float(setup.tp), spec.tick_size, digits)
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
            raw_tp = entry + setup.target_r * stop_dist if setup.direction == "long" else entry - setup.target_r * stop_dist
            tp = snap_price(raw_tp, spec.tick_size, digits)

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

        if self.risk is None or self._risk_blocked:
            return "risk_config_unavailable"
        unknown = self._unknown_open_risk(spec)
        if unknown:
            return unknown
        currency = str(getattr(self._refresh_account(), "currency", "") or "")
        if currency != "USD":
            return "non_usd_account"
        if self._entry_slots_used() >= self._entry_cap():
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
        if self.state.realized_loss_usd + float(risk_usd) > self.risk.max_daily_loss_usd + 1e-9:
            return "max_daily_loss"

        account = self._refresh_account()
        positions_now = self._positions()
        owned = owned_positions(
            positions_now,
            account=account,
            reconciled=self.state.reconciled,
            pending=self.state.pending,
        )
        if owned:
            return "one_position_at_a_time"
        if is_netting(account) and any(str(getattr(pos, "symbol", "")) == GOLD_SYMBOL for pos in positions_now):
            raise OwnershipError("netting account already has an XAUUSD position")
        exposure = sum(float(pos.volume) for pos in owned) + lots
        if exposure - 1e-12 > self.risk.max_concurrent_exposure_lots:
            return "max_concurrent_exposure"

        later = self._quote()
        if abs(later.bid - bid) > spec.tick_size + 1e-12 or abs(later.ask - ask) > spec.tick_size + 1e-12:
            return "quote_changed"

        entry_px = entry
        sl_px = sl
        tp_px = tp
        if setup.direction == "long" and not (sl_px < entry_px < tp_px):
            self.state.attempted_signals.append(key)
            return "fill_wrong_side_of_stop"
        if setup.direction == "short" and not (tp_px < entry_px < sl_px):
            self.state.attempted_signals.append(key)
            return "fill_wrong_side_of_stop"
        filling = allowed_filling(spec)
        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": GOLD_SYMBOL,
            "volume": float(lots),
            "type": ORDER_TYPE_BUY if setup.direction == "long" else ORDER_TYPE_SELL,
            "price": entry_px,
            "sl": sl_px,
            "tp": tp_px,
            "deviation": 20,
            "magic": GOLD_MAGIC,
            "comment": GOLD_COMMENT,
            "type_time": 0,
            "type_filling": filling,
        }
        self._guard_mutation(request)
        try:
            check_request(self.terminal, request)
        except PreflightError as exc:
            self.state.attempted_signals.append(key)
            save_state(self.state_path, self.state)
            self._log(setup, "order_check_rejected", str(exc))
            return "order_check_rejected"
        self.state.attempted_signals.append(key)
        self.state.pending = {
            "status": "submitted",
            "signal_key": key,
            "direction": setup.direction,
            "volume": float(lots),
            "sl": float(sl_px),
            "tp": float(tp_px),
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
        if retcode in UNKNOWN_RETCODES or retcode == 10008:
            self.state.pending["status"] = "unknown"
            save_state(self.state_path, self.state)
            self.reconcile()
            if self.state.pending is None:
                return "sent"
            return "unknown_submission"
        if retcode in DEFINITIVE_REJECT_RETCODES:
            self.state.pending["status"] = "rejected"
            save_state(self.state_path, self.state)
            self.reconcile()
            self._log(setup, "rejected", f"retcode {retcode}")
            return "rejected"
        if retcode not in SUCCESS_RETCODES and retcode != TRADE_RETCODE_DONE_PARTIAL:
            self.state.pending["status"] = "unknown"
            save_state(self.state_path, self.state)
            self.reconcile()
            return "unknown_submission"
        ticket = int(getattr(result, "order", 0) or 0)
        if ticket <= 0:
            self.state.pending["status"] = "unknown"
            save_state(self.state_path, self.state)
            self.reconcile()
            return "unknown_submission"
        actual = self._filled_position(ticket, setup.direction, lots)
        if actual is None:
            self.state.pending["status"] = "unknown"
            save_state(self.state_path, self.state)
            self.reconcile()
            return "unknown_submission" if self.state.pending is not None else "sent"
        self.state.reconciled[str(actual.ticket)] = {
            "symbol": GOLD_SYMBOL,
            "magic": GOLD_MAGIC,
            "volume": float(actual.volume),
            "price_open": float(getattr(actual, "price_open", 0.0) or 0.0),
            "direction": setup.direction,
            "sl": float(sl_px),
            "tp": float(tp_px),
            "preset": setup.preset,
            "flatten_utc": setup.flatten_utc.isoformat(),
            "signal_key": key,
            "risk_usd": float(risk_usd),
            "opened_utc": self.now.isoformat(),
        }
        ok_risk, measured, _reason = open_risk_usd(
            fill_price=getattr(actual, "price_open", None),
            volume=getattr(actual, "volume", None),
            stop=getattr(actual, "sl", None),
            verified_stop=float(sl_px),
            spec=spec,
        )
        if ok_risk:
            self.state.reconciled[str(actual.ticket)]["open_risk_usd"] = measured
            self.state.reconciled[str(actual.ticket)]["risk_usd"] = measured
        filled = self.state.reconciled[str(actual.ticket)]
        fill_px = float(filled.get("price_open", 0.0) or 0.0)
        stop_dist = abs(fill_px - float(sl_px))
        filled_rr = (abs(float(tp_px) - fill_px) / stop_dist) if stop_dist > 0 else 0.0
        self._notify_entry(str(actual.ticket), filled, rr=filled_rr)
        self.state.pending = None
        self.state.trades += 1
        self._log(setup, "sent", f"ticket {actual.ticket} volume {float(actual.volume)}")
        save_state(self.state_path, self.state)
        _ = TRADE_RETCODE_DONE
        return "sent"

    def _filled_position(self, ticket: int, direction: str, requested: float) -> Any | None:
        rows = self.terminal.positions_get(symbol=GOLD_SYMBOL)
        if rows is None:
            raise PreflightError("positions are missing after fill")
        by_ticket = [pos for pos in rows if int(getattr(pos, "ticket", 0)) == int(ticket)]
        if len(by_ticket) == 1:
            pos = by_ticket[0]
            if int(getattr(pos, "magic", 0)) != GOLD_MAGIC:
                raise OwnershipError("filled ticket magic mismatch")
            return pos
        matches = []
        for pos in rows:
            if int(getattr(pos, "magic", 0)) != GOLD_MAGIC:
                continue
            if str(position_ticket(pos)) in self.state.reconciled:
                continue
            side = "long" if int(getattr(pos, "type", 0)) == 0 else "short"
            if side != direction:
                continue
            if float(getattr(pos, "volume", 0.0)) - 1e-9 > float(requested):
                continue
            matches.append(pos)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise OwnershipError("fill matches more than one position")
        return None

    def _flatten_due(self, spec: LiveSymbolSpec) -> int:
        closed = 0
        account = self._refresh_account()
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
            pending = self.state.pending
            if pending is not None and not (
                pending.get("kind") == "modify" and str(pending.get("ticket")) == ticket
            ):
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
            fresh = self._refetch_position(int(pos.ticket), int(pos.magic))
            quote = self._quote()
            direction_long = int(fresh.type) == 0
            price = quote.bid if direction_long else quote.ask
            record["close_price"] = float(price)
            record["close_reason"] = "flatten"
            self.state.reconciled[ticket] = record
            request = {
                "action": TRADE_ACTION_DEAL,
                "symbol": GOLD_SYMBOL,
                "volume": float(fresh.volume),
                "type": ORDER_TYPE_SELL if direction_long else ORDER_TYPE_BUY,
                "position": int(fresh.ticket),
                "price": snap_price(price, spec.tick_size, spec.digits),
                "magic": GOLD_MAGIC,
                "comment": "xau_v2_flat",
                "type_time": 0,
                "type_filling": allowed_filling(spec),
            }
            self.state.pending = {
                "status": "submitted",
                "kind": "close",
                "ticket": ticket,
                "symbol": GOLD_SYMBOL,
                "magic": GOLD_MAGIC,
                "volume": float(fresh.volume),
                "direction": "short" if direction_long else "long",
                "price": float(request["price"]),
                "submitted_utc": self.now.isoformat(),
                "comment": "xau_v2_flat",
            }
            save_state(self.state_path, self.state)
            try:
                result = self._send(request, position=fresh)
            except PreflightError as exc:
                self.state.pending = None
                save_state(self.state_path, self.state)
                self._log(None, "order_check_rejected", str(exc))
                continue
            except (GuardError, OwnershipError, QuoteError, ClockError):
                self.state.pending = None
                save_state(self.state_path, self.state)
                raise
            except Exception:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            if result is None:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            retcode = int(getattr(result, "retcode", -1))
            order_ticket = int(getattr(result, "order", 0) or 0)
            if order_ticket > 0 and self.state.pending is not None:
                self.state.pending["order"] = order_ticket
            if retcode in UNKNOWN_RETCODES or retcode == 10008:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            if retcode in DEFINITIVE_REJECT_RETCODES:
                self.state.pending["status"] = "rejected"
                save_state(self.state_path, self.state)
                self.reconcile()
                self._log(None, "close_rejected", f"retcode {retcode}")
                continue
            if retcode not in SUCCESS_RETCODES and retcode != TRADE_RETCODE_DONE_PARTIAL:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            remaining = self.terminal.positions_get(ticket=int(fresh.ticket))
            if remaining is None:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            still = [
                item
                for item in remaining
                if int(getattr(item, "ticket", 0)) == int(fresh.ticket)
            ]
            if still:
                live = still[0]
                if int(getattr(live, "magic", 0)) != GOLD_MAGIC or str(getattr(live, "symbol", "")) != GOLD_SYMBOL:
                    raise OwnershipError("close ticket ownership changed after send")
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                self.reconcile()
                if self.state.pending is None and ticket in self.state.reconciled:
                    closed += 1
                    self._log(None, "flatten", f"ticket {ticket} partial")
                continue
            self.state.pending = None
            self.state.awaiting_pnl[ticket] = dict(record)
            self.state.reconciled.pop(ticket, None)
            self._book_awaiting()
            closed += 1
            self._log(None, "flatten", f"ticket {ticket}")
        return closed

    def _ensure_stops(self, spec: LiveSymbolSpec) -> int:
        modified = 0
        account = self._refresh_account()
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
            if self.state.pending is not None:
                continue
            want_sl = snap_price(float(record.get("sl", 0.0)), spec.tick_size, spec.digits)
            want_tp = snap_price(float(record.get("tp", 0.0)), spec.tick_size, spec.digits)
            if abs(float(pos.sl) - want_sl) <= spec.point and abs(float(pos.tp) - want_tp) <= spec.point:
                continue
            if not self.enable_demo_orders:
                continue
            fresh = self._refetch_position(int(pos.ticket), int(pos.magic))
            self._quote()
            request = {
                "action": TRADE_ACTION_SLTP,
                "symbol": GOLD_SYMBOL,
                "position": int(fresh.ticket),
                "sl": want_sl,
                "tp": want_tp,
            }
            self.state.pending = {
                "status": "submitted",
                "kind": "modify",
                "ticket": ticket,
                "symbol": GOLD_SYMBOL,
                "magic": GOLD_MAGIC,
                "sl": float(want_sl),
                "tp": float(want_tp),
                "prior_sl": float(fresh.sl),
                "prior_tp": float(fresh.tp),
                "point": float(spec.point),
                "submitted_utc": self.now.isoformat(),
            }
            save_state(self.state_path, self.state)
            try:
                result = self._send(request, position=fresh)
            except PreflightError as exc:
                self.state.pending = None
                save_state(self.state_path, self.state)
                self._log(None, "order_check_rejected", str(exc))
                continue
            except (GuardError, OwnershipError, QuoteError, ClockError):
                self.state.pending = None
                save_state(self.state_path, self.state)
                raise
            except Exception:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            if result is None:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            retcode = int(getattr(result, "retcode", -1))
            if retcode in UNKNOWN_RETCODES or retcode == 10008:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            if retcode in DEFINITIVE_REJECT_RETCODES:
                self.state.pending["status"] = "rejected"
                save_state(self.state_path, self.state)
                self.reconcile()
                continue
            if retcode not in SUCCESS_RETCODES:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            remaining = self.terminal.positions_get(ticket=int(fresh.ticket))
            if remaining is None or len(remaining) != 1:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
                continue
            live = remaining[0]
            if int(getattr(live, "magic", 0)) != GOLD_MAGIC or str(getattr(live, "symbol", "")) != GOLD_SYMBOL:
                raise OwnershipError("modify ticket ownership changed after send")
            if abs(float(live.sl) - float(want_sl)) <= spec.point and abs(float(live.tp) - float(want_tp)) <= spec.point:
                self.state.pending = None
                modified += 1
            else:
                self.state.pending["status"] = "unknown"
                save_state(self.state_path, self.state)
        return modified


def kill_switch_active(root: Path) -> bool:
    return (Path(root) / KILL_SWITCH_RELATIVE).exists()
