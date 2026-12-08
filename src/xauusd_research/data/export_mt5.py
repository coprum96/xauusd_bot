"""Read-only MT5 M1 export for XAUUSD. Windows only. No order-sending."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from xauusd_research.config import Paths, load_instrument_spec


def export_m1(
    *,
    years: float = 2.0,
    out_csv: Path | None = None,
    symbol: str | None = None,
) -> Path:
    """Export XAUUSD M1 via MetaTrader5.copy_rates_range (read-only).

    Requires Windows + MT5 terminal. Credentials from environment / .env only.
    """
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise RuntimeError(
            "MetaTrader5 package not available. Run export-data on the Windows machine with MT5."
        ) from exc

    from dotenv import load_dotenv

    load_dotenv()
    paths = Paths()
    out_csv = out_csv or paths.data_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)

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

        # Persist live spec fields (never hard-code guesses in strategy code)
        live = {
            "symbol": symbol.replace(spec.symbol_suffix, "") if spec.symbol_suffix else symbol,
            "symbol_suffix": spec.symbol_suffix,
            "broker_name": os.getenv("MT5_BROKER_NAME", spec.broker_name),
            "server_name": server or spec.server_name,
            "server_timezone": os.getenv("MT5_SERVER_TIMEZONE", spec.server_timezone),
            "server_dst_rule": spec.server_dst_rule,
            "digits": int(info.digits),
            "point": float(info.point),
            "tick_size": float(info.trade_tick_size),
            "tick_value": float(info.trade_tick_value),
            "trade_contract_size": float(info.trade_contract_size),
            "volume_min": float(info.volume_min),
            "volume_step": float(info.volume_step),
            "volume_max": float(info.volume_max),
            "stops_level": float(info.trade_stops_level),
            "commission_per_lot_per_side_usd": spec.commission_per_lot_per_side_usd,
            "notes": "Auto-filled from MT5 symbol_info by export-data. Confirm server timezone/DST.",
        }
        paths.spec_json.write_text(json.dumps(live, indent=2) + "\n", encoding="utf-8")

        utc_to = datetime.utcnow()
        utc_from = utc_to - timedelta(days=int(years * 365))
        rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M1, utc_from, utc_to)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"copy_rates_range returned no data: {mt5.last_error()}")

        import pandas as pd

        frame = pd.DataFrame(rates)
        # MT5 time is seconds since epoch in server time interpretation for export;
        # we write DATE TIME as server wall clock for the loader to convert.
        # Prefer writing ISO UTC to avoid ambiguity when possible.
        frame["datetime"] = pd.to_datetime(frame["time"], unit="s", utc=True)
        # Convert to configured server timezone for DATE/TIME columns (loader expects server wall clock)
        server_tz = live["server_timezone"]
        local = frame["datetime"].dt.tz_convert(server_tz)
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
