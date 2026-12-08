from __future__ import annotations

import json

import pytest

from xauusd_research.data.loader import load_m1
from xauusd_research.research.splits import (
    SplitBoundsError,
    assert_data_matches_frozen,
    assert_no_overlap,
    load_frozen_split_bounds,
    split_frames,
    three_way_boundaries,
    write_frozen_split_bounds,
)


def test_split_boundaries_no_overlap(repo_paths):
    m1, bounds = load_m1(mode="holdout_full", allow_synthetic=True)
    train, val, hold = split_frames(m1, bounds)
    assert_no_overlap(train, val, hold)
    assert train.index[-1] < bounds.train_end <= val.index[0]
    assert val.index[-1] < bounds.validation_end <= hold.index[0]


def test_research_load_excludes_holdout(repo_paths):
    research, bounds = load_m1(mode="research", allow_synthetic=True)
    assert research.index.max() < bounds.holdout_start


def test_loader_reads_frozen_bounds_never_overwrites(repo_paths):
    before = repo_paths.split_bounds_json.read_text(encoding="utf-8")
    load_m1(mode="research", allow_synthetic=True)
    after = repo_paths.split_bounds_json.read_text(encoding="utf-8")
    assert before == after
    frozen = load_frozen_split_bounds()
    assert frozen.train_end is not None


def test_fail_if_new_data_would_move_boundary(repo_paths):
    m1, bounds = load_m1(mode="holdout_full", allow_synthetic=True)
    # Truncate data so a recompute would move cuts
    short = m1.iloc[: len(m1) // 2]
    with pytest.raises(SplitBoundsError):
        assert_data_matches_frozen(short, bounds)


def test_freeze_split_refuses_second_write(repo_paths):
    m1, _ = load_m1(mode="holdout_full", allow_synthetic=True)
    with pytest.raises(SplitBoundsError):
        write_frozen_split_bounds(three_way_boundaries(m1))
