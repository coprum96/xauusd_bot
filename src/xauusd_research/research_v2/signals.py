"""Exploratory v2 setups. Bid OHLC, complete M5, one attempt per venue local date."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from xauusd_research.research_v2.bars import bar_at, contiguous, wilder_atr
from xauusd_research.timeutils import get_zoneinfo

LONDON_ENTRY_CUTOFF = "10:00"
LONDON_FLATTEN = "11:00"
LONDON_ENTRY_CUTOFF_STRICTLY_BEFORE = True


@dataclass(frozen=True)
class V2Preset:
    name: str
    timezone: str
    kind: str
    sweep_atr: float = 0.20
    range_cap_atr: float = 2.50
    stop_buffer_atr: float = 0.10
    breakout_atr: float = 0.10
    min_reward_risk: float = 1.2
    target_r: float = 1.5
    max_stop_atr: float = 2.0
    role: str = "primary"
    exploratory: bool = True

    def params_hash(self) -> str:
        import hashlib
        import json
        from dataclasses import asdict

        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class V2Setup:
    preset: str
    session: str
    direction: str
    signal_time: pd.Timestamp
    confirm_close: pd.Timestamp
    sl: float
    tp: float | None
    atr: float
    local_date: str
    flatten_utc: pd.Timestamp
    cutoff_utc: pd.Timestamp
    target_mode: str
    target_r: float
    min_rr: float | None
    timezone: str
    max_stop_atr: float = 2.0


@dataclass
class SignalBuild:
    setups: list[V2Setup] = field(default_factory=list)
    skips: list[tuple[str, pd.Timestamp, str]] = field(default_factory=list)


PRIMARY_PRESETS: tuple[V2Preset, ...] = (
    V2Preset(name="london_sweep_reclaim", timezone="Europe/London", kind="london_sweep"),
    V2Preset(name="ny_compressed_orb_retest", timezone="America/New_York", kind="ny_orb"),
    V2Preset(name="asia_tokyo_orb_retest", timezone="Asia/Tokyo", kind="asia_orb"),
)


def sensitivity_presets() -> list[V2Preset]:
    return [
        V2Preset(
            name="london_sweep_reclaim",
            timezone="Europe/London",
            kind="london_sweep",
            sweep_atr=0.16,
            role="sensitivity",
        ),
        V2Preset(
            name="london_sweep_reclaim",
            timezone="Europe/London",
            kind="london_sweep",
            sweep_atr=0.24,
            role="sensitivity",
        ),
        V2Preset(
            name="ny_compressed_orb_retest",
            timezone="America/New_York",
            kind="ny_orb",
            range_cap_atr=2.00,
            role="sensitivity",
        ),
        V2Preset(
            name="ny_compressed_orb_retest",
            timezone="America/New_York",
            kind="ny_orb",
            range_cap_atr=3.00,
            role="sensitivity",
        ),
        V2Preset(
            name="asia_tokyo_orb_retest",
            timezone="Asia/Tokyo",
            kind="asia_orb",
            range_cap_atr=2.00,
            role="sensitivity",
        ),
        V2Preset(
            name="asia_tokyo_orb_retest",
            timezone="Asia/Tokyo",
            kind="asia_orb",
            range_cap_atr=3.00,
            role="sensitivity",
        ),
    ]


def _local_stamp(day: pd.Timestamp, hour: int, minute: int, tz) -> pd.Timestamp:
    local = pd.Timestamp(
        year=int(day.year),
        month=int(day.month),
        day=int(day.day),
        hour=hour,
        minute=minute,
        tz=tz,
    )
    return local.tz_convert("UTC")


def _weekdays(m5: pd.DataFrame, tz_name: str) -> list[pd.Timestamp]:
    if m5.empty:
        return []
    local = m5.index.tz_convert(tz_name)
    days = []
    seen = set()
    for stamp in local:
        if stamp.weekday() >= 5:
            continue
        key = (stamp.year, stamp.month, stamp.day)
        if key in seen:
            continue
        seen.add(key)
        days.append(pd.Timestamp(year=stamp.year, month=stamp.month, day=stamp.day))
    return days


def _expected_opens(day: pd.Timestamp, start_hm: tuple[int, int], end_hm: tuple[int, int], tz) -> list[pd.Timestamp]:
    start = _local_stamp(day, start_hm[0], start_hm[1], tz)
    end = _local_stamp(day, end_hm[0], end_hm[1], tz)
    opens = []
    cursor = start
    while cursor < end:
        opens.append(cursor)
        cursor = cursor + pd.Timedelta(minutes=5)
    return opens


def _collect_range(m5: pd.DataFrame, opens: list[pd.Timestamp]) -> pd.DataFrame | None:
    rows = []
    prev = None
    for ts in opens:
        row = bar_at(m5, ts)
        if row is None:
            return None
        if prev is not None and not contiguous(prev, ts):
            return None
        rows.append(row)
        prev = ts
    if not rows:
        return None
    return pd.DataFrame(rows)


def _spans_split(times: list[pd.Timestamp], train_end: pd.Timestamp | None) -> bool:
    if train_end is None or not times:
        return False
    before = any(ts < train_end for ts in times)
    after = any(ts >= train_end for ts in times)
    return before and after


def _atr_before(m5: pd.DataFrame, atr: pd.Series, start: pd.Timestamp) -> float | None:
    prev = start - pd.Timedelta(minutes=5)
    row = bar_at(m5, prev)
    if row is None or not contiguous(prev, start):
        return None
    if prev not in atr.index:
        return None
    value = atr.loc[prev]
    if pd.isna(value) or float(value) <= 0:
        return None
    return float(value)


def generate_setups(
    m5: pd.DataFrame,
    preset: V2Preset,
    *,
    train_end: pd.Timestamp | None = None,
) -> SignalBuild:
    if preset.kind == "london_sweep":
        return _london_sweep(m5, preset, train_end=train_end)
    if preset.kind == "ny_orb":
        return _orb_retest(
            m5,
            preset,
            train_end=train_end,
            range_start=(9, 30),
            range_end=(9, 45),
            scan_start=(9, 45),
            cutoff=(11, 0),
            flatten=(12, 0),
        )
    if preset.kind == "asia_orb":
        # Tokyo open 15m box → breakout/retest; third gold session after Asia/London/NY ask.
        return _orb_retest(
            m5,
            preset,
            train_end=train_end,
            range_start=(9, 0),
            range_end=(9, 15),
            scan_start=(9, 15),
            cutoff=(11, 0),
            flatten=(12, 0),
        )
    raise ValueError(f"unknown v2 kind {preset.kind}")


def _london_sweep(m5: pd.DataFrame, preset: V2Preset, *, train_end: pd.Timestamp | None) -> SignalBuild:
    built = SignalBuild()
    tz = get_zoneinfo(preset.timezone)
    atr = wilder_atr(m5.loc[m5["complete"]], 14) if len(m5) else pd.Series(dtype="float64")
    # ATR is defined on the complete closed series, then looked up by timestamp.
    complete = m5.loc[m5["complete"]].copy() if len(m5) else m5
    atr = wilder_atr(complete, 14) if len(complete) else pd.Series(dtype="float64")

    for day in _weekdays(m5, preset.timezone):
        range_opens = _expected_opens(day, (0, 0), (8, 0), tz)
        sweep_opens = _expected_opens(day, (8, 0), (10, 0), tz)
        marker = range_opens[0] if range_opens else _local_stamp(day, 0, 0, tz)
        ranged = _collect_range(m5, range_opens)
        if ranged is None:
            built.skips.append((preset.name, marker, "incomplete_reference_range"))
            continue
        if _spans_split(range_opens, train_end):
            built.skips.append((preset.name, marker, "split_boundary"))
            continue
        high = float(ranged["high"].max())
        low = float(ranged["low"].min())
        flatten_h, flatten_m = (int(part) for part in LONDON_FLATTEN.split(":"))
        cutoff_h, cutoff_m = (int(part) for part in LONDON_ENTRY_CUTOFF.split(":"))
        flatten = _local_stamp(day, flatten_h, flatten_m, tz)
        cutoff = _local_stamp(day, cutoff_h, cutoff_m, tz)

        def _two_sided(parts: list[tuple[pd.Timestamp, pd.Series]]) -> bool:
            saw_low = any(float(item[1]["low"]) < low for item in parts)
            saw_high = any(float(item[1]["high"]) > high for item in parts)
            return saw_low and saw_high

        formed = None
        gap_before = False
        prev_expected = range_opens[-1]
        index = 0
        saw_sweep = False
        while index < len(sweep_opens):
            ts = sweep_opens[index]
            row = bar_at(m5, ts)
            if row is None or not contiguous(prev_expected, ts):
                gap_before = True
                break
            prev_expected = ts
            a_val = _atr_before(m5, atr, ts)
            if a_val is None:
                index += 1
                continue
            long_sweep = float(row["low"]) <= low - preset.sweep_atr * a_val
            short_sweep = float(row["high"]) >= high + preset.sweep_atr * a_val
            if not (long_sweep or short_sweep):
                index += 1
                continue
            saw_sweep = True
            setup_times = list(range_opens) + [ts]
            if _spans_split(setup_times, train_end):
                built.skips.append((preset.name, ts, "split_boundary"))
                formed = "stop"
                break
            bars = [(ts, row)]
            if long_sweep and short_sweep or _two_sided(bars):
                built.skips.append((preset.name, ts, "two_sided_sweep"))
                formed = "stop"
                break
            direction = "long" if long_sweep else "short"
            confirmed = None
            close = float(row["close"])
            expired = False
            if low < close < high:
                confirmed = (ts, row)
            else:
                nxt = ts + pd.Timedelta(minutes=5)
                nxt_row = bar_at(m5, nxt)
                if nxt_row is None or not contiguous(ts, nxt):
                    built.skips.append((preset.name, ts, "reclaim_expired"))
                    expired = True
                else:
                    bars.append((nxt, nxt_row))
                    setup_times.append(nxt)
                    if _spans_split(setup_times, train_end):
                        built.skips.append((preset.name, ts, "split_boundary"))
                        formed = "stop"
                        break
                    nxt_close = float(nxt_row["close"])
                    if low < nxt_close < high:
                        confirmed = (nxt, nxt_row)
                    else:
                        built.skips.append((preset.name, ts, "reclaim_expired"))
                        expired = True
                    if nxt in sweep_opens:
                        prev_expected = nxt
            if formed == "stop":
                break
            if _two_sided(bars):
                built.skips.append((preset.name, ts, "two_sided_sweep"))
                formed = "stop"
                break
            if expired or confirmed is None:
                # The failed reclaim bar may itself be a fresh sweep.
                if len(bars) > 1 and bars[-1][0] in sweep_opens:
                    index = sweep_opens.index(bars[-1][0])
                    prev_expected = bars[-1][0] - pd.Timedelta(minutes=5)
                else:
                    index += 1
                continue

            confirm_ts, confirm_row = confirmed
            confirm_close = confirm_ts + pd.Timedelta(minutes=5)
            if direction == "long":
                extreme = min(float(item[1]["low"]) for item in bars)
                sl = extreme - preset.stop_buffer_atr * a_val
            else:
                extreme = max(float(item[1]["high"]) for item in bars)
                sl = extreme + preset.stop_buffer_atr * a_val
            tp = (high + low) / 2.0
            local_date = str(confirm_ts.tz_convert(tz).date())
            formed = V2Setup(
                preset=preset.name,
                session=preset.name,
                direction=direction,
                signal_time=confirm_ts,
                confirm_close=confirm_close,
                sl=sl,
                tp=tp,
                atr=a_val,
                local_date=local_date,
                flatten_utc=flatten,
                cutoff_utc=cutoff,
                target_mode="absolute",
                target_r=preset.target_r,
                min_rr=preset.min_reward_risk,
                timezone=preset.timezone,
                max_stop_atr=preset.max_stop_atr,
            )
            _ = confirm_row
            break

        if isinstance(formed, V2Setup):
            built.setups.append(formed)
            continue
        if formed == "stop":
            continue
        if gap_before:
            built.skips.append((preset.name, marker, "bar_gap"))
            continue
        if not saw_sweep:
            built.skips.append((preset.name, marker, "no_signal"))
    return built


def _orb_retest(
    m5: pd.DataFrame,
    preset: V2Preset,
    *,
    train_end: pd.Timestamp | None,
    range_start: tuple[int, int],
    range_end: tuple[int, int],
    scan_start: tuple[int, int],
    cutoff: tuple[int, int],
    flatten: tuple[int, int],
) -> SignalBuild:
    """Shared compressed ORB + retest used by NY and Asia Tokyo presets."""
    built = SignalBuild()
    tz = get_zoneinfo(preset.timezone)
    complete = m5.loc[m5["complete"]].copy() if len(m5) else m5
    atr = wilder_atr(complete, 14) if len(complete) else pd.Series(dtype="float64")

    for day in _weekdays(m5, preset.timezone):
        range_opens = _expected_opens(day, range_start, range_end, tz)
        marker = range_opens[0] if range_opens else _local_stamp(day, range_start[0], range_start[1], tz)
        ranged = _collect_range(m5, range_opens)
        if ranged is None:
            built.skips.append((preset.name, marker, "incomplete_reference_range"))
            continue
        if _spans_split(range_opens, train_end):
            built.skips.append((preset.name, marker, "split_boundary"))
            continue

        atr_bar = range_opens[-1]
        if atr_bar not in atr.index or pd.isna(atr.loc[atr_bar]) or float(atr.loc[atr_bar]) <= 0:
            built.skips.append((preset.name, marker, "atr_unavailable"))
            continue
        if bar_at(m5, atr_bar) is None:
            built.skips.append((preset.name, marker, "incomplete_reference_range"))
            continue
        range_atr = float(atr.loc[atr_bar])
        high = float(ranged["high"].max())
        low = float(ranged["low"].min())
        if (high - low) > preset.range_cap_atr * range_atr:
            built.skips.append((preset.name, marker, "range_too_wide"))
            continue

        flatten_ts = _local_stamp(day, flatten[0], flatten[1], tz)
        cutoff_ts = _local_stamp(day, cutoff[0], cutoff[1], tz)
        scan_from = _local_stamp(day, scan_start[0], scan_start[1], tz)
        scan_end = cutoff_ts

        first = None
        prev = atr_bar
        cursor = scan_from
        gap = False
        while cursor < scan_end:
            row = bar_at(m5, cursor)
            if row is None or not contiguous(prev, cursor):
                gap = True
                break
            prev = cursor
            a_val = _atr_before(m5, atr, cursor)
            if a_val is None:
                cursor = cursor + pd.Timedelta(minutes=5)
                continue
            close = float(row["close"])
            long_bo = close > high + preset.breakout_atr * a_val
            short_bo = close < low - preset.breakout_atr * a_val
            if long_bo or short_bo:
                first = (cursor, row, a_val, long_bo, short_bo)
                break
            cursor = cursor + pd.Timedelta(minutes=5)

        if gap and first is None:
            built.skips.append((preset.name, marker, "bar_gap"))
            continue
        if first is None:
            built.skips.append((preset.name, marker, "no_signal"))
            continue

        bo_ts, bo_row, a_val, long_bo, short_bo = first
        if long_bo and short_bo:
            built.skips.append((preset.name, bo_ts, "ambiguous_breakout"))
            continue
        direction = "long" if long_bo else "short"
        setup_times = list(range_opens) + [bo_ts]
        if _spans_split(setup_times, train_end):
            built.skips.append((preset.name, bo_ts, "split_boundary"))
            continue

        confirmed = None
        cancelled = None
        prev = bo_ts
        for _step in range(3):
            nxt = prev + pd.Timedelta(minutes=5)
            nxt_row = bar_at(m5, nxt)
            if nxt_row is None or not contiguous(prev, nxt):
                cancelled = "bar_gap"
                break
            setup_times.append(nxt)
            if _spans_split(setup_times, train_end):
                cancelled = "split_boundary"
                break
            close = float(nxt_row["close"])
            if direction == "long" and close <= high:
                cancelled = "close_through_broken_edge"
                break
            if direction == "short" and close >= low:
                cancelled = "close_through_broken_edge"
                break
            if direction == "long" and float(nxt_row["low"]) <= high and close > high:
                confirmed = (nxt, nxt_row)
                break
            if direction == "short" and float(nxt_row["high"]) >= low and close < low:
                confirmed = (nxt, nxt_row)
                break
            prev = nxt

        if cancelled:
            built.skips.append((preset.name, bo_ts, cancelled))
            continue
        if confirmed is None:
            built.skips.append((preset.name, bo_ts, "retest_expired"))
            continue

        confirm_ts, confirm_row = confirmed
        confirm_close = confirm_ts + pd.Timedelta(minutes=5)
        if confirm_close >= cutoff_ts:
            built.skips.append((preset.name, confirm_ts, "entry_cutoff"))
            continue
        if direction == "long":
            sl = float(confirm_row["low"]) - preset.stop_buffer_atr * a_val
        else:
            sl = float(confirm_row["high"]) + preset.stop_buffer_atr * a_val
        local_date = str(confirm_ts.tz_convert(tz).date())
        built.setups.append(
            V2Setup(
                preset=preset.name,
                session=preset.name,
                direction=direction,
                signal_time=confirm_ts,
                confirm_close=confirm_close,
                sl=sl,
                tp=None,
                atr=a_val,
                local_date=local_date,
                flatten_utc=flatten_ts,
                cutoff_utc=cutoff_ts,
                target_mode="r_from_fill",
                target_r=preset.target_r,
                min_rr=None,
                timezone=preset.timezone,
                max_stop_atr=preset.max_stop_atr,
            )
        )
        _ = bo_row
    return built
