"""Append every evaluated variant (accepted or rejected) to logs/variants.jsonl."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from xauusd_research.config import Paths


def append_variant(record: dict[str, Any], path: Path | None = None) -> None:
    paths = Paths()
    path = path or paths.variants_log
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(record)
    payload.setdefault("timestamp_utc", pd.Timestamp.now(tz="UTC").isoformat())
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, default=str) + "\n")


def count_variants(path: Path | None = None) -> int:
    paths = Paths()
    path = path or paths.variants_log
    if not path.is_file():
        return 0
    return sum(1 for _ in path.open(encoding="utf-8") if _.strip())
