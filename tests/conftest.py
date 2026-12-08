from __future__ import annotations

from pathlib import Path

import pytest

from xauusd_research.config import Paths
from xauusd_research.sample_data import write_synthetic_csv
from xauusd_research.strategies.base import write_default_presets


@pytest.fixture()
def repo_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Paths:
    """Isolate data/logs/reports/presets under tmp_path."""
    data = tmp_path / "data"
    logs = tmp_path / "logs"
    reports = tmp_path / "reports"
    config = tmp_path / "config"
    presets = config / "presets"
    for d in (data, logs, reports, presets):
        d.mkdir(parents=True, exist_ok=True)

    # Copy instrument spec + news calendar from repo
    root = Path(__file__).resolve().parents[1]
    spec_src = root / "config" / "xauusd_spec.json"
    news_src = root / "config" / "news_calendar.csv"
    spec_dst = config / "xauusd_spec.json"
    news_dst = config / "news_calendar.csv"
    spec_dst.write_text(spec_src.read_text(encoding="utf-8"), encoding="utf-8")
    news_dst.write_text(news_src.read_text(encoding="utf-8"), encoding="utf-8")

    paths = Paths(
        root=tmp_path,
        data_csv=data / "XAUUSD_M1.csv",
        spec_json=spec_dst,
        news_csv=news_dst,
        presets_dir=presets,
        reports_dir=reports,
        logs_dir=logs,
        variants_log=logs / "variants.jsonl",
        holdout_log=logs / "holdout_log.jsonl",
        frozen_dir=logs / "frozen",
    )

    monkeypatch.setattr("xauusd_research.config.Paths", lambda: paths)
    # Also patch modules that already imported Paths() defaults via function-level construction —
    # they call Paths() fresh each time, so patching the class constructor return works if we
    # replace Paths with a lambda. But Paths is a dataclass used as Paths() — replace the symbol.
    import xauusd_research.config as cfg
    import xauusd_research.data.loader as loader
    import xauusd_research.research.holdout as holdout
    import xauusd_research.research.variants as variants
    import xauusd_research.strategies.base as base
    import xauusd_research.cli as cli

    def _paths() -> Paths:
        return paths

    monkeypatch.setattr(cfg, "Paths", lambda: paths)
    monkeypatch.setattr(loader, "Paths", lambda: paths)
    monkeypatch.setattr(holdout, "Paths", lambda: paths)
    monkeypatch.setattr(variants, "Paths", lambda: paths)
    monkeypatch.setattr(base, "Paths", lambda: paths)
    monkeypatch.setattr(cli, "Paths", lambda: paths)

    # ~150 weekdays ≈ 5 months — enough for 60/20/20 and fast tests
    write_synthetic_csv(paths.data_csv, days=150)
    write_default_presets(paths.presets_dir)
    return paths
