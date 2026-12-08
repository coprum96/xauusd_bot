from __future__ import annotations

import pytest

from xauusd_research.data.loader import (
    HoldoutAccessError,
    SyntheticDataError,
    load_m1,
    refuse_holdout_in_research,
)
from xauusd_research.research.holdout import (
    HoldoutLockError,
    assert_can_run_holdout,
    freeze_preset,
    write_holdout_log_entry,
)
from xauusd_research.strategies.base import load_presets


def test_holdout_refuses_second_run(repo_paths):
    presets = load_presets()
    p = presets[0]
    report = repo_paths.reports_dir / p.name / "report.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("# Preset\n\n## Verdict: **PASS**\n", encoding="utf-8")
    freeze_preset(p)
    assert_can_run_holdout(p.name)
    write_holdout_log_entry(preset=p, extra={"status": "started"})
    with pytest.raises(HoldoutLockError):
        assert_can_run_holdout(p.name)


def test_freeze_requires_pass_verdict(repo_paths):
    p = load_presets()[0]
    with pytest.raises(HoldoutLockError, match="PASS"):
        freeze_preset(p)


def test_research_frame_cannot_include_holdout(repo_paths):
    full, bounds = load_m1(mode="holdout_full", allow_synthetic=True)
    with pytest.raises(HoldoutAccessError):
        refuse_holdout_in_research(full, bounds)


def test_research_refuses_synthetic_by_default(repo_paths):
    with pytest.raises(SyntheticDataError):
        load_m1(mode="research", allow_synthetic=False)
