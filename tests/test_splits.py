from __future__ import annotations

from xauusd_research.data.loader import load_m1, refuse_holdout_in_research
from xauusd_research.research.splits import assert_no_overlap, split_frames, three_way_boundaries


def test_split_boundaries_no_overlap(repo_paths):
    m1, bounds = load_m1(mode="holdout_full")
    train, val, hold = split_frames(m1, bounds)
    assert_no_overlap(train, val, hold)
    assert train.index[-1] < bounds.train_end <= val.index[0]
    assert val.index[-1] < bounds.validation_end <= hold.index[0]
    assert bounds.holdout_start == bounds.validation_end


def test_research_load_excludes_holdout(repo_paths):
    research, bounds = load_m1(mode="research")
    refuse_holdout_in_research(research, bounds)
    assert research.index.max() < bounds.holdout_start
