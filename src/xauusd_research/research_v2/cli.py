"""Opt-in research-v2 command. Does not change the original CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from xauusd_research.config import Paths, SpecNotReadyError, assert_spec_ready, load_instrument_spec
from xauusd_research.data.loader import SyntheticDataError
from xauusd_research.research.splits import SplitBoundsError
from xauusd_research.research_v2.evaluate import run_research_v2
from xauusd_research.research_v2.loader import ScopedInputError, diagnose_scoped_gaps, load_scoped_m1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xauusd-research-v2",
        description="Exploratory offline research-v2 on a pre-scoped M1 file",
    )
    parser.add_argument("--csv", type=Path, required=True, help="Independently pre-scoped M1 file")
    parser.add_argument("--spec", type=Path, default=None)
    parser.add_argument("--bounds", type=Path, default=None)
    parser.add_argument("--news", type=Path, default=None)
    parser.add_argument("--reports", type=Path, default=None)
    parser.add_argument("--state", type=Path, default=None)
    parser.add_argument("--allow-synthetic", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--diagnose-gaps",
        action="store_true",
        help="Read-only gap diagnostic for an independently pre-scoped M1 file",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = Paths()
    spec_path = args.spec or paths.spec_json
    bounds_path = args.bounds or paths.split_bounds_json
    news_path = args.news or paths.news_csv
    reports = args.reports or (paths.reports_dir / "research_v2")
    state = args.state or (paths.state_dir / "research_v2")
    try:
        assert_spec_ready(spec_path)
        if args.diagnose_gaps:
            rows = diagnose_scoped_gaps(
                args.csv,
                bounds_path=bounds_path,
                spec_path=spec_path,
                allow_synthetic=bool(args.allow_synthetic),
            )
            if any(row["coverage"] != "covered" for row in rows):
                print("error: uncovered gaps are not valid", file=sys.stderr)
                return 2
            return 0
        scoped = load_scoped_m1(
            args.csv,
            bounds_path=bounds_path,
            spec_path=spec_path,
            allow_synthetic=bool(args.allow_synthetic),
        )
        spec = load_instrument_spec(spec_path)
        result = run_research_v2(
            scoped,
            spec=spec,
            news_path=news_path,
            reports_dir=reports,
            state_dir=state,
        )
    except (ScopedInputError, SplitBoundsError, SyntheticDataError, SpecNotReadyError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"verdicts": result["verdicts"], "summary_path": result["summary_path"], "checksum": result["checksum"]}, indent=2))
    print("Hold-out was NOT run.")
    print("Both presets are exploratory. No automatic promotion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
