"""CLI for gold demo preflight and demo-run. Default is no-send."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from xauusd_research.config import Paths
from xauusd_research.demo.errors import DemoError
from xauusd_research.demo.preflight import run_preflight
from xauusd_research.demo.risk_config import SCHEMA
from xauusd_research.demo.constants import LIVE_NEWS_RELATIVE
from xauusd_research.demo.runner import GoldDemoRunner
from xauusd_research.demo.telegram import maybe_load_dotenv, run_notify_test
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
        choices=["london_sweep_reclaim", "ny_compressed_orb_retest", "both"],
        required=True,
        help="Select one preset, repeat for both, or pass both.",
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
        maybe_load_dotenv(root)
        live_news = args.live_news if args.live_news is not None else root / LIVE_NEWS_RELATIVE
        runner = GoldDemoRunner(
            terminal,
            root=root,
            now=now,
            max_quote_age_seconds=args.max_quote_age_seconds,
            preset=args.preset,
            enable_demo_orders=bool(args.enable_demo_orders),
            risk_config_path=args.risk_config,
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
