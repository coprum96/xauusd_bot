"""CLI for gold demo preflight and demo-run. Default is no-send."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from xauusd_research.config import Paths
from xauusd_research.demo.constants import (
    LIVE_NEWS_RELATIVE,
    RISK_DEFAULTS_RELATIVE,
    RISK_RELATIVE,
)
from xauusd_research.demo.errors import DemoError, RiskConfigError
from xauusd_research.demo.live_news import prepare_live_news
from xauusd_research.demo.preflight import run_preflight
from xauusd_research.demo.risk_config import SCHEMA, ensure_risk_config
from xauusd_research.demo.runner import GoldDemoRunner
from xauusd_research.demo.telegram import (
    maybe_load_dotenv,
    require_telegram_alerts_ready,
    run_notify_test,
)
from xauusd_research.demo.terminal import Mt5Terminal


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xauusd-demo", description="XAUUSD demo preflight and demo-run")
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("preflight", help="Read-only DEMO account, symbol, spec, and quote checks")
    pre.add_argument("--symbol", default="XAUUSD")
    pre.add_argument("--max-quote-age-seconds", type=float, required=True)

    run = sub.add_parser("demo-run", help="Evaluate gold presets. Orders stay off unless opted in.")
    run.add_argument(
        "--preset",
        action="append",
        choices=[
            "asia_tokyo_orb_retest",
            "london_sweep_reclaim",
            "ny_compressed_orb_retest",
            "both",
        ],
        required=True,
        help="Select one preset, repeat, or pass both (= all three sessions).",
    )
    run.add_argument("--max-quote-age-seconds", type=float, required=True)
    run.add_argument("--enable-demo-orders", action="store_true", help="Explicit opt-in for DEMO orders")
    run.add_argument("--risk-config", type=Path, default=None)
    run.add_argument(
        "--live-news",
        type=Path,
        default=None,
        help="Live USD high-impact calendar with explicit coverage. Defaults to config/demo/xauusd_live_news.json.",
    )
    run.add_argument("--once", action="store_true", help="Run a single evaluation cycle")
    run.add_argument("--print-schema", action="store_true")

    sub.add_parser(
        "notify-test",
        help="One-shot Telegram connectivity check using XAUUSD_TELEGRAM_* from .env (no MT5)",
    )

    check_tg = sub.add_parser(
        "check-telegram",
        help="Require XAUUSD_TELEGRAM_BOT_TOKEN + CHAT_ID and verify the private chat",
    )
    check_tg.add_argument("--unused", action="store_true", help=argparse.SUPPRESS)

    prep = sub.add_parser(
        "prepare-live-news",
        help="Write config/demo/xauusd_live_news.json with verified coverage for the next week",
    )
    prep.add_argument("--path", type=Path, default=None)
    prep.add_argument("--days", type=int, default=7)
    prep.add_argument(
        "--allow-empty",
        action="store_true",
        help="Allow zero events only after manual confirmation that the week has no USD high-impact releases",
    )

    ensure = sub.add_parser(
        "ensure-risk",
        help="Create config/demo/xauusd_risk.json from defaults when missing, then validate",
    )
    ensure.add_argument("--path", type=Path, default=None)
    ensure.add_argument("--defaults", type=Path, default=None)
    ensure.add_argument(
        "--force",
        action="store_true",
        help="Overwrite local risk.json from tracked defaults",
    )

    schema = sub.add_parser("risk-schema", help="Print the gold risk config schema")
    schema.add_argument("--unused", action="store_true", help=argparse.SUPPRESS)
    return parser


def preflight_payload(report) -> dict:
    return {
        "server": report.server,
        "trade_mode": report.trade_mode,
        "symbol": report.symbol,
        "digits": report.spec.digits,
        "point": report.spec.point,
        "tick_size": report.spec.tick_size,
        "contract_size": report.spec.contract_size,
        "bid": report.quote.bid,
        "ask": report.quote.ask,
        "quote_age_seconds": report.quote.age_seconds,
        "orders_sent": 0,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "risk-schema":
        print(json.dumps(SCHEMA, indent=2))
        return 0
    root = Paths().root
    if args.command == "notify-test":
        return run_notify_test(root=root)
    if args.command == "check-telegram":
        from xauusd_research.demo.telegram import telegram_env_debug, verify_telegram_target

        maybe_load_dotenv(root)
        print(telegram_env_debug(root=root))
        try:
            cfg = require_telegram_alerts_ready()
        except ValueError as exc:
            print(f"error: Telegram not ready for start_demo: {exc}", file=sys.stderr)
            return 2
        verified, detail = verify_telegram_target(cfg, require_expected_bot=False, allow_live=True)
        if not verified.target_verified:
            print(f"error: Telegram target verification failed: {detail}", file=sys.stderr)
            return 2
        print(
            f"telegram ready: @{verified.verified_bot_username} "
            f"chat={verified.verified_chat_name or verified.chat_id}"
        )
        return 0
    if args.command == "prepare-live-news":
        path = args.path if args.path is not None else root / LIVE_NEWS_RELATIVE
        try:
            payload = prepare_live_news(
                path,
                coverage_days=int(args.days),
                allow_empty=bool(args.allow_empty),
            )
        except (OSError, ValueError) as exc:
            print(f"error: prepare-live-news failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"path": str(path), **payload}, indent=2))
        return 0
    if args.command == "ensure-risk":
        path = args.path if args.path is not None else root / RISK_RELATIVE
        defaults = args.defaults if args.defaults is not None else root / RISK_DEFAULTS_RELATIVE
        try:
            risk = ensure_risk_config(path, defaults_path=defaults, force=bool(args.force))
        except RiskConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "path": str(path),
                    "risk_per_trade_pct": risk.risk_per_trade_pct,
                    "max_concurrent_exposure_lots": risk.max_concurrent_exposure_lots,
                    "max_daily_loss_usd": risk.max_daily_loss_usd,
                    "max_trades_per_day": risk.max_trades_per_day,
                },
                indent=2,
            )
        )
        return 0

    terminal = Mt5Terminal()
    runner: GoldDemoRunner | None = None
    try:
        terminal.attach()
        now = pd.Timestamp.now(tz="UTC")
        if args.command == "preflight":
            report = run_preflight(
                terminal,
                now=now,
                max_quote_age_seconds=args.max_quote_age_seconds,
                symbol=args.symbol,
            )
            print(json.dumps(preflight_payload(report), indent=2))
            return 0
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
            force=True,
        )
        maybe_load_dotenv(root)
        live_news = args.live_news if args.live_news is not None else root / LIVE_NEWS_RELATIVE
        risk_path = args.risk_config
        if risk_path is None and bool(args.enable_demo_orders):
            risk_path = root / RISK_RELATIVE
        runner = GoldDemoRunner(
            terminal,
            root=root,
            now=now,
            max_quote_age_seconds=args.max_quote_age_seconds,
            preset=args.preset,
            enable_demo_orders=bool(args.enable_demo_orders),
            risk_config_path=risk_path,
            live_news_path=live_news,
            now_fn=lambda: pd.Timestamp.now(tz="UTC"),
        )
        try:
            result = runner.run(once=bool(args.once))
        except KeyboardInterrupt:
            runner.request_stop()
            raise
        print(
            json.dumps(
                {
                    "sent": result.sent,
                    "closed": result.closed,
                    "modified": result.modified,
                    "skipped": result.skipped,
                    "enable_demo_orders": bool(args.enable_demo_orders),
                    "once": bool(args.once),
                },
                indent=2,
            )
        )
        return 0
    except DemoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if runner is not None:
            runner.request_stop()
        if runner is not None:
            close = getattr(getattr(runner, "_tg", None), "close", None)
            if callable(close):
                close()
        terminal.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
