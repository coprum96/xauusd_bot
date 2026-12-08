from __future__ import annotations

import pytest

from xauusd_research.data.loader import HoldoutAccessError, load_m1, refuse_holdout_in_research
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
    freeze_preset(p)
    assert_can_run_holdout(p.name)
    write_holdout_log_entry(preset=p, extra={"status": "started"})
    with pytest.raises(HoldoutLockError):
        assert_can_run_holdout(p.name)


def test_research_frame_cannot_include_holdout(repo_paths):
    full, bounds = load_m1(mode="holdout_full")
    with pytest.raises(HoldoutAccessError):
        refuse_holdout_in_research(full, bounds)
