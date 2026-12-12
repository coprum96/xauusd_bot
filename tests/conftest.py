from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from xauusd_research.config import Paths
from xauusd_research.data.loader import _read_raw_m1
from xauusd_research.research.splits import three_way_boundaries, write_frozen_split_bounds
from xauusd_research.sample_data import write_synthetic_csv
from xauusd_research.strategies.base import write_default_presets


def _ready_spec(src: Path) -> dict:
    raw = json.loads(src.read_text(encoding="utf-8"))
    raw["broker_name"] = "TestBroker"
    raw["server_name"] = "TestServer-Demo"
    raw["notes"] = "test fixture — not live"
    return raw


def _covering_news(first: pd.Timestamp, last: pd.Timestamp) -> str:
    rows = [
        "event_time_utc,currency,impact,event_name,notes",
        f"{(first - pd.Timedelta(days=1)).strftime('%Y-%m-%dT12:00:00Z')},USD,high,NFP,coverage start",
        f"{(last + pd.Timedelta(days=1)).strftime('%Y-%m-%dT12:00:00Z')},USD,high,CPI,coverage end",
    ]
    return "\n".join(rows) + "\n"


@pytest.fixture(autouse=True)
def _isolate_telegram(monkeypatch: pytest.MonkeyPatch):
    """Never load .env Telegram secrets or hit api.telegram.org during pytest."""
    import xauusd_research.demo.telegram as tg

    monkeypatch.setenv(tg.TESTING_ENV, "1")
    monkeypatch.delenv(tg.ENV_TOKEN, raising=False)
    monkeypatch.delenv(tg.ENV_CHAT, raising=False)
    monkeypatch.delenv(tg.ENV_EXPECTED_BOT, raising=False)
    monkeypatch.delenv(tg.ENV_ALERTS, raising=False)

    real_urlopen = urllib.request.urlopen

    def _guarded_urlopen(req, *args, **kwargs):
        url = getattr(req, "full_url", None) or getattr(req, "get_full_url", lambda: str(req))()
        if "api.telegram.org" in str(url):
            raise AssertionError("real HTTP call to api.telegram.org is forbidden in tests")
        return real_urlopen(req, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", _guarded_urlopen)
    monkeypatch.setattr(tg.urllib.request, "urlopen", _guarded_urlopen)
    yield


@pytest.fixture()
def repo_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Paths:
    data = tmp_path / "data"
    logs = tmp_path / "logs"
    state = tmp_path / "state"
    reports = tmp_path / "reports"
    config = tmp_path / "config"
    presets = config / "presets"
    frozen = state / "frozen"
    for d in (data, logs, state, reports, presets, frozen):
        d.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    spec_dst = config / "xauusd_spec.json"
    news_dst = config / "news_calendar.csv"
    split_dst = config / "split_bounds.json"
    spec_dst.write_text(json.dumps(_ready_spec(root / "config" / "xauusd_spec.json"), indent=2), encoding="utf-8")

    paths = Paths(
        root=tmp_path,
        data_csv=data / "XAUUSD_M1.csv",
        spec_json=spec_dst,
        news_csv=news_dst,
        split_bounds_json=split_dst,
        presets_dir=presets,
        reports_dir=reports,
        logs_dir=logs,
        state_dir=state,
        variants_log=state / "variants.jsonl",
        holdout_log=state / "holdout_log.jsonl",
        frozen_dir=frozen,
    )
    paths.variants_log.write_text("", encoding="utf-8")
    paths.holdout_log.write_text("", encoding="utf-8")

    import xauusd_research.cli as cli
    import xauusd_research.config as cfg
    import xauusd_research.data.loader as loader
    import xauusd_research.research.holdout as holdout
    import xauusd_research.research.splits as splits
    import xauusd_research.research.variants as variants
    import xauusd_research.strategies.base as base

    monkeypatch.setattr(cfg, "Paths", lambda: paths)
    monkeypatch.setattr(loader, "Paths", lambda: paths)
    monkeypatch.setattr(holdout, "Paths", lambda: paths)
    monkeypatch.setattr(variants, "Paths", lambda: paths)
    monkeypatch.setattr(base, "Paths", lambda: paths)
    monkeypatch.setattr(cli, "Paths", lambda: paths)
    monkeypatch.setattr(splits, "Paths", lambda: paths)

    write_synthetic_csv(paths.data_csv, days=150)
    write_default_presets(paths.presets_dir)

    # Freeze split once for this fixture dataset
    full = _read_raw_m1(paths.data_csv)
    bounds = three_way_boundaries(full)
    # Ensure write allowed (file starts absent / unfrozen)
    split_dst.write_text(json.dumps({"status": "UNFROZEN"}), encoding="utf-8")
    write_frozen_split_bounds(bounds, split_dst)

    news_dst.write_text(_covering_news(bounds.first, bounds.last), encoding="utf-8")
    return paths
