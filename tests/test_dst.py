from __future__ import annotations

from datetime import time

import pandas as pd

from xauusd_research.sessions import SESSIONS, session_windows_utc
from xauusd_research.timeutils import (
    get_zoneinfo,
    israel_wall_to_utc,
    localize_mt5_server_index,
    localize_naive_to_utc,
    mt5_server_offset_hours,
    round_trip_mt5_server_index,
)


def test_server_utc_across_us_and_israel_dst():
    """US DST and Israel DST change on different dates — conversion must handle both."""
    # Fixed offsets approximating MT5 GMT+2 / GMT+3
    winter_server = get_zoneinfo("Etc/GMT-2")  # UTC+2
    summer_server = get_zoneinfo("Etc/GMT-3")  # UTC+3

    winter = localize_naive_to_utc(pd.DatetimeIndex(["2024-02-15 10:00:00"]), winter_server)
    summer = localize_naive_to_utc(pd.DatetimeIndex(["2024-07-15 10:00:00"]), summer_server)
    assert winter[0] == pd.Timestamp("2024-02-15 08:00:00", tz="UTC")
    assert summer[0] == pd.Timestamp("2024-07-15 07:00:00", tz="UTC")

    # Israel spring-forward 2024-03-29. US already on DST after 2024-03-10.
    before_il = israel_wall_to_utc("2024-03-20", time(10, 0))  # Israel still winter UTC+2
    after_il = israel_wall_to_utc("2024-04-05", time(10, 0))  # Israel summer UTC+3
    assert before_il == pd.Timestamp("2024-03-20 08:00:00", tz="UTC")
    assert after_il == pd.Timestamp("2024-04-05 07:00:00", tz="UTC")
    assert before_il.tz_convert("Asia/Jerusalem").hour == 10
    assert after_il.tz_convert("Asia/Jerusalem").hour == 10


def test_us_server_dst_rule_gmt2_gmt3():
    winter = pd.Timestamp("2024-02-15 10:00:00")
    summer = pd.Timestamp("2024-07-15 10:00:00")
    assert mt5_server_offset_hours(winter, "US") == 2
    assert mt5_server_offset_hours(summer, "US") == 3
    idx = pd.DatetimeIndex(["2024-02-15 10:00:00", "2024-07-15 10:00:00"])
    utc = localize_mt5_server_index(idx, server_timezone="Etc/GMT-2", server_dst_rule="US")
    assert utc[0] == pd.Timestamp("2024-02-15 08:00:00", tz="UTC")
    assert utc[1] == pd.Timestamp("2024-07-15 07:00:00", tz="UTC")


def test_server_timestamp_round_trip_keeps_summer_and_winter():
    walls = pd.DatetimeIndex(["2024-02-15 10:00:00", "2024-07-15 10:00:00"])
    back = round_trip_mt5_server_index(
        walls, server_timezone="Etc/GMT-2", server_dst_rule="US"
    )
    assert back[0] == pd.Timestamp("2024-02-15 10:00:00")
    assert back[1] == pd.Timestamp("2024-07-15 10:00:00")


def test_session_utc_shifts_on_mismatched_dst_weeks():
    london = SESSIONS["london"]
    # Week when US already DST but Israel not yet (2024-03-11..2024-03-28)
    mid = session_windows_utc(pd.Timestamp("2024-03-15"), london)
    late = session_windows_utc(pd.Timestamp("2024-04-05"), london)
    assert mid[2].tz_convert("Asia/Jerusalem").hour == 10
    assert late[2].tz_convert("Asia/Jerusalem").hour == 10
    # Same Israel wall time → different UTC hours across Israel DST
    assert mid[2].hour != late[2].hour
