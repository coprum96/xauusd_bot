from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xauusd_research.data.resample import resample_ohlcv
from xauusd_research.engine.backtest import generate_signals
from xauusd_research.models import empty_candles
from xauusd_research.research.splits import SplitBounds
from xauusd_research.signal_diagnostic import (
    AmbiguousTimestampError,
    OutOfScopeError,
    convert_scoped_frame,
    diagnose_presets,
    diagnose_segment,
    format_markdown,
    main,
    split_train_validation,
)
from xauusd_research.strategies.base import Preset


def _bounds(index: pd.DatetimeIndex) -> SplitBounds:
    first = index[0]
    last = index[-1]
    train_end = first + (last - first) * 0.6
    validation_end = last + pd.Timedelta(minutes=1)
    return SplitBounds(train_end=train_end, validation_end=validation_end, first=first, last=last)


def _frame(start: str = "2024-01-02 00:00:00", days: int = 12, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=days * 24 * 60, freq="min", tz="UTC")
    idx = idx[idx.day_of_week < 5]
    n = len(idx)
    close = 2000 + np.cumsum(rng.normal(0, 0.2, size=n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + 0.3
    low = np.minimum(open_, close) - 0.3
    frame = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": np.full(n, 10.0),
            "spread": np.full(n, 0.12),
        },
        index=idx,
    )
    frame.index.name = "time"
    return frame


def _presets() -> list[Preset]:
    return [
        Preset(name="rb_london_1_5r", family="range_breakout", session="london", target_r=1.5),
        Preset(
            name="mom_ny_0_9atr",
            family="momentum",
            session="newyork",
            momentum_stop_atr=0.9,
            target_r=1.5,
        ),
    ]


def test_empty_frame_counts_are_zero():
    preset = _presets()[0]
    row = diagnose_segment(empty_candles(), preset, "train")
    assert row.m1_count == 0
    assert row.production_signals == 0
    assert row.diagnostic_signals == 0
    assert row.first_zero_stage == "m1_bars"
    assert row.mismatch is False


def test_nonempty_agrees_with_production_generator():
    frame = _frame()
    bounds = _bounds(frame.index)
    results = diagnose_presets(frame, bounds, _presets())
    assert len(results) == 4
    for row in results:
        assert row.m1_count > 0
        assert row.mismatch is False
        assert row.diagnostic_signals == row.production_signals
        segment = frame.loc[frame.index < bounds.train_end] if row.split == "train" else frame.loc[
            (frame.index >= bounds.train_end) & (frame.index < bounds.validation_end)
        ]
        preset = [p for p in _presets() if p.name == row.preset][0]
        m5 = resample_ohlcv(segment, "M5")
        m15 = resample_ohlcv(segment, "M15")
        h1 = resample_ohlcv(segment, "H1")
        assert row.production_signals == len(generate_signals(preset, m5, m15, h1))
        assert row.m5_count == len(m5)
        assert "bars_with_m5_atr" in row.stage_map()


def test_split_boundaries_assign_cutoff_bar_to_validation():
    frame = _frame(days=6)
    bounds = _bounds(frame.index)
    # Place exact cutoff timestamps on existing bars.
    train_end = frame.index[len(frame) // 2]
    validation_end = frame.index[-1] + pd.Timedelta(minutes=1)
    bounds = SplitBounds(
        train_end=train_end,
        validation_end=validation_end,
        first=frame.index[0],
        last=frame.index[-1],
    )
    train, validation = split_train_validation(frame, bounds)
    assert train.index.max() < train_end
    assert validation.index.min() == train_end
    assert train_end not in train.index
    assert frame.index[len(frame) // 2 - 1] in train.index
    assert validation.index.max() < validation_end
    assert validation.index.max() == frame.index[-1]
    assert len(train) + len(validation) == len(frame)
    assert list(train.index) == list(frame.index[frame.index < train_end])
    assert list(validation.index) == list(
        frame.index[(frame.index >= train_end) & (frame.index < validation_end)]
    )


def test_out_of_scope_rows_are_rejected():
    frame = _frame(days=4)
    bounds = SplitBounds(
        train_end=frame.index[10],
        validation_end=frame.index[20],
        first=frame.index[0],
        last=frame.index[19],
    )
    with pytest.raises(OutOfScopeError, match="validation_end"):
        split_train_validation(frame, bounds)

    exact = frame.iloc[:20].copy()
    exact_bounds = SplitBounds(
        train_end=frame.index[10],
        validation_end=frame.index[19],
        first=frame.index[0],
        last=frame.index[18],
    )
    kept = exact.loc[exact.index < exact_bounds.validation_end]
    train, validation = split_train_validation(kept, exact_bounds)
    assert validation.index.max() < exact_bounds.validation_end
    assert exact_bounds.validation_end not in validation.index
    with pytest.raises(OutOfScopeError, match="validation_end"):
        split_train_validation(exact, exact_bounds)

    early = frame.copy()
    early_bounds = SplitBounds(
        train_end=frame.index[10],
        validation_end=frame.index[-1] + pd.Timedelta(minutes=1),
        first=frame.index[5],
        last=frame.index[-1],
    )
    with pytest.raises(OutOfScopeError, match="frozen data start"):
        split_train_validation(early, early_bounds)


def test_markdown_has_both_presets_and_splits():
    frame = _frame(days=8)
    results = diagnose_presets(frame, _bounds(frame.index), _presets())
    text = format_markdown(results)
    assert "rb_london_1_5r" in text
    assert "mom_ny_0_9atr" in text
    assert "train" in text
    assert "validation" in text


def test_cli_reports_not_run_without_scoped_input(capsys):
    code = main([])
    captured = capsys.readouterr()
    assert code == 2
    assert "NOT RUN" in captured.out
    assert "scoped input" in captured.out


def test_naive_utc_datetime_is_rejected():
    from xauusd_research.signal_diagnostic import convert_scoped_frame

    frame = pd.DataFrame(
        {
            "datetime": ["2024-01-02 00:00:00"],
            "open": [2000.0],
            "high": [2001.0],
            "low": [1999.0],
            "close": [2000.5],
            "tick_volume": [10.0],
            "spread": [0.12],
        }
    )
    with pytest.raises(ValueError, match="explicit offset"):
        convert_scoped_frame(frame)


def test_duplicate_timestamps_are_rejected():
    frame = _frame(days=2)
    frame = pd.concat([frame, frame.iloc[[0]]]).sort_index()
    bounds = _bounds(frame.index.unique())
    with pytest.raises(AmbiguousTimestampError, match="duplicate"):
        split_train_validation(frame, bounds)

    raw = pd.DataFrame(
        {
            "date": ["2024.01.02", "2024.01.02"],
            "time": ["10:00:00", "10:00:00"],
            "open": [2000.0, 2001.0],
            "high": [2001.0, 2002.0],
            "low": [1999.0, 2000.0],
            "close": [2000.5, 2001.5],
            "tickvol": [10, 11],
            "spread": [12, 12],
        }
    )
    with pytest.raises(AmbiguousTimestampError, match="duplicate"):
        convert_scoped_frame(raw)


def test_mixed_timestamp_offsets_are_rejected():
    frame = pd.DataFrame(
        {
            "datetime": ["2024-01-02T00:00:00+00:00", "2024-01-02T01:00:00+02:00"],
            "open": [2000.0, 2000.0],
            "high": [2001.0, 2001.0],
            "low": [1999.0, 1999.0],
            "close": [2000.5, 2000.5],
            "tick_volume": [10.0, 10.0],
            "spread": [0.12, 0.12],
        }
    )
    with pytest.raises(AmbiguousTimestampError, match="mixed"):
        convert_scoped_frame(frame)


def test_unique_server_times_that_collide_after_conversion_are_rejected():
    raw = pd.DataFrame(
        {
            "date": ["2024.03.09", "2024.03.10"],
            "time": ["23:30:00", "00:30:00"],
            "open": [2000.0, 2001.0],
            "high": [2001.0, 2002.0],
            "low": [1999.0, 2000.0],
            "close": [2000.5, 2001.5],
            "tickvol": [10, 11],
            "spread": [12, 12],
        }
    )
    with pytest.raises(AmbiguousTimestampError, match="collide"):
        convert_scoped_frame(raw)


def test_cli_reports_not_run_for_incomplete_provenance(tmp_path, capsys):
    scoped = tmp_path / "scoped.csv"
    scoped.write_text("datetime,open,high,low,close,tick_volume,spread\n", encoding="utf-8")
    provenance = tmp_path / "provenance.json"
    provenance.write_text("{}", encoding="utf-8")
    code = main(["--scoped-input", str(scoped), "--provenance", str(provenance)])
    captured = capsys.readouterr()
    assert code == 2
    assert "NOT RUN" in captured.out
    assert "identity is missing" in captured.out

    provenance.write_text("{", encoding="utf-8")
    code = main(["--scoped-input", str(scoped), "--provenance", str(provenance)])
    captured = capsys.readouterr()
    assert code == 2
    assert "NOT RUN" in captured.out
    assert "could not be read" in captured.out


def test_cli_reports_not_run_without_provenance(tmp_path, capsys):
    scoped = tmp_path / "scoped.csv"
    scoped.write_text("datetime,open,high,low,close,tick_volume,spread\n", encoding="utf-8")
    code = main(["--scoped-input", str(scoped)])
    captured = capsys.readouterr()
    assert code == 2
    assert "NOT RUN" in captured.out
    assert "provenance" in captured.out


def test_named_presets_agree_with_production_generator():
    from pathlib import Path

    from xauusd_research.strategies.base import load_presets

    presets = load_presets(Path(__file__).resolve().parents[1] / "config" / "presets")
    frame = _frame(days=10, seed=11)
    results = diagnose_presets(frame, _bounds(frame.index), presets)
    names = {(row.preset, row.split) for row in results}
    assert names == {
        ("rb_london_1_5r", "train"),
        ("rb_london_1_5r", "validation"),
        ("mom_ny_0_9atr", "train"),
        ("mom_ny_0_9atr", "validation"),
    }
    for row in results:
        assert row.mismatch is False
        assert row.diagnostic_signals == row.production_signals
        assert row.production_signals > 0


def test_provenance_reports_missing_identity(tmp_path):
    from xauusd_research.signal_diagnostic import verify_provenance

    problems = verify_provenance(tmp_path, {}, revision="abc", dirty_paths=[])
    assert "original run code revision is not recorded" in problems
    assert "verified train+validation input identity is missing" in problems
    assert any("preset values" in item for item in problems)
