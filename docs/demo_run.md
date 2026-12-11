# XAUUSD demo-run

Read-only preflight checks run before evaluation: DEMO trade mode, server `Pepperstone-Demo`, exact unsuffixed `XAUUSD`, current symbol specs, unambiguous broker clock, and a fresh quote. Preflight does not send, modify, or close orders, and it does not switch accounts or change terminal settings. Shareable preflight output omits the account login number.

`demo-run` defaults to no-send. Demo orders require `--enable-demo-orders` and a filled gold risk config.

`demo-run` stays continuous unless `--once` is supplied. The gold lock is held for the whole process. Each cycle refreshes time, the attached account, and quotes. A disconnected terminal is attached again without logging in or switching accounts. Owned exits continue to be managed while the process runs.

One process can take `--preset london_sweep_reclaim`, `--preset ny_compressed_orb_retest`, both flags, or `--preset both`. London is evaluated before New York. Both presets share the same gold risk limits, exposure, daily loss, and trade count. Existing session rules stay in force, and a signal whose entry minute has already passed is not acted on.

## Shutdown

On stop, including Ctrl+C, the process manages ownership-verified exits once more: due flattens and missing protective stops. Positions that are not due to flatten stay at the broker with their current SL and TP. The gold lock is then released. Shutdown does not open a new entry.

The kill switch and a stale or uncovered news calendar block new entries. They do not block an ownership-verified protective exit.

## Risk config schema

Required fields, all explicit and finite. Missing values and placeholders are rejected. Defaults are not inferred. GBPJPY risk numbers are not used. The USD daily loss cap requires a USD account. Sizing uses the broker loss tick value when the terminal provides one, otherwise the verified positive tick value.

| Field | Type | Rule |
| --- | --- | --- |
| `risk_per_trade_pct` | number | greater than 0 and finite |
| `max_concurrent_exposure_lots` | number | greater than 0 and finite |
| `max_daily_loss_usd` | number | greater than 0 and finite |
| `max_trades_per_day` | integer | at least 1 |

The example file `config/demo/xauusd_risk.example.json` contains placeholders and cannot enable orders.

## PowerShell (review only, no orders)

Run these on the Windows machine after MT5 is already open and logged into the Pepperstone-Demo account. Do not launch MT5 from this command. This review task does not connect. These commands do not pass `--enable-demo-orders`, so they stay no-send.

```powershell
cd C:\path\to\xauusd
.\.venv\Scripts\Activate.ps1
python -m xauusd_research.demo risk-schema
python -m xauusd_research.demo preflight --symbol XAUUSD --max-quote-age-seconds 15
python -m xauusd_research.demo demo-run --preset both --max-quote-age-seconds 15 --once
```

`config\demo\xauusd_risk.json` must be created from reviewed gold limits before any later opt-in. The placeholder example is rejected.

Gold runtime paths:

- lock: `logs/xauusd_demo/demo_run.lock`
- state: `state/xauusd_demo/demo_run_state.json`
- log: `logs/xauusd_demo/demo_trades.csv`
- kill switch: `state/xauusd_demo/STOP`
- magic: `26121101`
