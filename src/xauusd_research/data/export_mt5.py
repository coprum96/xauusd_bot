"""Read-only MT5 M1 export for XAUUSD. Windows only. No order-sending."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from xauusd_research.config import Paths, load_instrument_spec


def _mt5_connect():
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise RuntimeError(
            "MetaTrader5 package not available. Run on the Windows machine with MT5."
        ) from exc

    from dotenv import load_dotenv

    load_dotenv()
    login = os.getenv("MT5_LOGIN")
    password = os.getenv("MT5_PASSWORD")
    server = os.getenv("MT5_SERVER")
    terminal = os.getenv("MT5_TERMINAL_PATH") or None
    init_kwargs = {}
    if terminal:
        init_kwargs["path"] = terminal
    if login and password and server:
        init_kwargs.update({"login": int(login), "password": password, "server": server})
    if not mt5.initialize(**init_kwargs):
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    return mt5, server


def fill_spec_from_mt5(*, symbol: str | None = None) -> Path:
    """Fill config/xauusd_spec.json from MT5 symbol_info (read-only)."""
    mt5, server = _mt5_connect()
    paths = Paths()
    try:
        spec = load_instrument_spec()
        symbol = symbol or spec.full_symbol
        info = mt5.symbol_info(symbol)
        if info is None:
            if not mt5.symbol_select(symbol, True):
                raise RuntimeError(f"symbol {symbol} not found")
            info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"symbol_info failed for {symbol}")

        account = mt5.account_info()
        broker = os.getenv("MT5_BROKER_NAME") or (account.company if account else None) or "UNKNOWN_BROKER"
        live = {
            "symbol": symbol.replace(spec.symbol_suffix, "") if spec.symbol_suffix else symbol,
            "symbol_suffix": spec.symbol_suffix,
            "broker_name": broker,
            "server_name": server or (account.server if account else "") or "UNKNOWN_SERVER",
            "server_timezone": os.getenv("MT5_SERVER_TIMEZONE", spec.server_timezone),
            "server_dst_rule": os.getenv("MT5_SERVER_DST_RULE", spec.server_dst_rule or "US"),
            "digits": int(info.digits),
            "point": float(info.point),
            "tick_size": float(info.trade_tick_size),
            "tick_value": float(info.trade_tick_value),
            "trade_contract_size": float(info.trade_contract_size),
            "volume_min": float(info.volume_min),
            "volume_step": float(info.volume_step),
            "volume_max": float(info.volume_max),
            "stops_level": float(info.trade_stops_level),
            "commission_per_lot_per_side_usd": float(
                os.getenv("MT5_COMMISSION_PER_LOT_SIDE", spec.commission_per_lot_per_side_usd)
            ),
            "notes": "Filled from MT5 by `xauusd fill-spec`. Confirm commission for your account type.",
        }
        paths.spec_json.write_text(json.dumps(live, indent=2) + "\n", encoding="utf-8")
        return paths.spec_json
    finally:
        mt5.shutdown()


def export_m1(
    *,
    years: float = 2.0,
    out_csv: Path | None = None,
    symbol: str | None = None,
) -> Path:
    """Export XAUUSD M1 via MetaTrader5.copy_rates_range (read-only).

    Requires Windows + MT5 terminal. Credentials from environment / .env only.
    """
    # Keep spec in sync when exporting
    fill_spec_from_mt5(symbol=symbol)
    mt5, server = _mt5_connect()
    paths = Paths()
    out_csv = out_csv or paths.data_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    try:
        spec = load_instrument_spec()
        symbol = symbol or spec.full_symbol
        utc_to = datetime.utcnow()
        utc_from = utc_to - timedelta(days=int(years * 365))
        rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M1, utc_from, utc_to)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"copy_rates_range returned no data: {mt5.last_error()}")

        import pandas as pd

        frame = pd.DataFrame(rates)
        frame["datetime"] = pd.to_datetime(frame["time"], unit="s", utc=True)
        from xauusd_research.timeutils import utc_index_to_mt5_server_naive

        server_tz = spec.server_timezone
        local = pd.Series(
            utc_index_to_mt5_server_naive(
                pd.DatetimeIndex(frame["datetime"]),
                server_timezone=server_tz,
                server_dst_rule=spec.server_dst_rule,
            ),
            index=frame.index,
        )
        out = pd.DataFrame(
            {
                "DATE": local.dt.strftime("%Y.%m.%d"),
                "TIME": local.dt.strftime("%H:%M:%S"),
                "OPEN": frame["open"],
                "HIGH": frame["high"],
                "LOW": frame["low"],
                "CLOSE": frame["close"],
                "TICKVOL": frame["tick_volume"],
                "VOL": frame.get("real_volume", 0),
                "SPREAD": frame["spread"],
            }
        )
        out.to_csv(out_csv, sep="\t", index=False)
        # Remove synthetic marker if present
        syn = out_csv.with_suffix(out_csv.suffix + ".synthetic")
        if syn.is_file():
            syn.unlink()

        meta = {
            "exported_at_utc": datetime.utcnow().isoformat() + "Z",
            "symbol": symbol,
            "bars": len(out),
            "server": server,
            "server_timezone": server_tz,
            "path": str(out_csv),
        }
        (out_csv.parent / "XAUUSD_M1.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        return out_csv
    finally:
        mt5.shutdown()
