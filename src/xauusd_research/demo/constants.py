"""Gold demo-run constants. Magic is distinct from the GBPJPY reference runner."""

from __future__ import annotations

GOLD_SYMBOL = "XAUUSD"
REQUIRED_SERVER = "Pepperstone-Demo"
ACCOUNT_TRADE_MODE_DEMO = 0
ACCOUNT_MARGIN_MODE_RETAIL_NETTING = 0
ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2

# Collision-checked against GBPJPY magics 770031 and 20260606.
GOLD_MAGIC = 26121101
RESERVED_MAGICS = frozenset({770031, 20260606})
GOLD_COMMENT = "xau_v2_demo"

LOCK_RELATIVE = "logs/xauusd_demo/demo_run.lock"
STATE_RELATIVE = "state/xauusd_demo/demo_run_state.json"
LOG_RELATIVE = "logs/xauusd_demo/demo_trades.csv"
KILL_SWITCH_RELATIVE = "state/xauusd_demo/STOP"

SERVER_TIMEZONE = "Etc/GMT-2"
SERVER_DST_RULE = "US"

TRADE_RETCODE_PLACED = 10008
TRADE_RETCODE_DONE = 10009
TRADE_RETCODE_DONE_PARTIAL = 10010
TRADE_RETCODE_TIMEOUT = 10012
SUCCESS_RETCODES = frozenset({TRADE_RETCODE_PLACED, TRADE_RETCODE_DONE, TRADE_RETCODE_DONE_PARTIAL})
UNKNOWN_RETCODES = frozenset({TRADE_RETCODE_TIMEOUT, 10031})  # timeout / connection
DEFINITIVE_REJECT_RETCODES = frozenset(
    {
        10004,
        10006,
        10007,
        10013,
        10014,
        10015,
        10016,
        10017,
        10018,
        10019,
        10020,
        10021,
        10022,
        10026,
        10030,
        10033,
        10034,
        10035,
        10038,
        10040,
        10044,
        10045,
        10046,
    }
)
ORDER_STATE_STARTED = 0
ORDER_STATE_PLACED = 1
ORDER_STATE_CANCELED = 2
ORDER_STATE_PARTIAL = 3
ORDER_STATE_FILLED = 4
ORDER_STATE_REJECTED = 5
ORDER_STATE_EXPIRED = 6
ORDER_FINAL_STATES = frozenset(
    {ORDER_STATE_CANCELED, ORDER_STATE_FILLED, ORDER_STATE_REJECTED, ORDER_STATE_EXPIRED}
)
# Weekend start → Monday London: keep verified coverage usable across the gap.
LIVE_NEWS_MAX_AGE_HOURS = 72

PRIMARY_PRESETS = (
    "asia_tokyo_orb_retest",
    "london_sweep_reclaim",
    "ny_compressed_orb_retest",
)
SHARED_MAX_NEW_ENTRIES_PER_DAY = 5
LIVE_NEWS_RELATIVE = "config/demo/xauusd_live_news.json"
RISK_RELATIVE = "config/demo/xauusd_risk.json"
RISK_DEFAULTS_RELATIVE = "config/demo/xauusd_risk.defaults.json"

PLACEHOLDER_MARKERS = (
    "FILL",
    "TODO",
    "CHANGEME",
    "PLACEHOLDER",
    "TBD",
    "REPLACE",
)
