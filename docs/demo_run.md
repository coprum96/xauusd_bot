# XAUUSD demo-run

Read-only preflight checks run before evaluation: DEMO trade mode, server `Pepperstone-Demo`, exact unsuffixed `XAUUSD`, current symbol specs, unambiguous broker clock, and a fresh quote. Preflight does not send, modify, or close orders, and it does not switch accounts or change terminal settings.

`demo-run` defaults to no-send. Demo orders require `--enable-demo-orders` and a filled gold risk config.

## Risk config schema

Required fields, all explicit. Missing values and placeholders are rejected. GBPJPY risk numbers are not used.

| Field | Type | Rule |
| --- | --- | --- |
| `risk_per_trade_pct` | number | greater than 0 |
| `max_concurrent_exposure_lots` | number | greater than 0 |
| `max_daily_loss_usd` | number | greater than 0 |
| `max_trades_per_day` | integer | at least 1 |

The example file `config/demo/xauusd_risk.example.json` contains placeholders and cannot enable orders.

## PowerShell (review only)

Run these on the Windows machine after MT5 is already open and logged into the Pepperstone-Demo account. Do not launch MT5 from this command. This review task does not connect.

```powershell
cd C:\path\to\xauusd
.\.venv\Scripts\Activate.ps1
python -m xauusd_research.demo risk-schema
python -m xauusd_research.demo preflight --symbol XAUUSD --max-quote-age-seconds 15
python -m xauusd_research.demo demo-run --preset london_sweep_reclaim --max-quote-age-seconds 15 --once
python -m xauusd_research.demo demo-run --preset ny_compressed_orb_retest --max-quote-age-seconds 15 --once
python -m xauusd_research.demo demo-run --preset london_sweep_reclaim --max-quote-age-seconds 15 --enable-demo-orders --risk-config config\demo\xauusd_risk.json --once
```

`config\demo\xauusd_risk.json` must be created from reviewed gold limits. The placeholder example is rejected.

Gold runtime paths:

- lock: `logs/xauusd_demo/demo_run.lock`
- state: `state/xauusd_demo/demo_run_state.json`
- log: `logs/xauusd_demo/demo_trades.csv`
- kill switch: `state/xauusd_demo/STOP`
- magic: `26121101`
