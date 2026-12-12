# XAUUSD demo-run

Read-only preflight checks run before evaluation: DEMO trade mode, server `Pepperstone-Demo`, exact unsuffixed `XAUUSD`, current symbol specs, unambiguous broker clock, and a fresh quote. Preflight does not send, modify, or close orders, and it does not switch accounts or change terminal settings. Shareable preflight output omits the account login number.

`demo-run` defaults to no-send. Demo orders require `--enable-demo-orders` and a filled gold risk config.

`demo-run` stays continuous unless `--once` is supplied. The gold lock is held for the whole process. Each cycle refreshes time, the attached account, and quotes. A disconnected terminal is attached again without logging in or switching accounts. Owned exits continue to be managed while the process runs.

One process can take `--preset london_sweep_reclaim`, `--preset ny_compressed_orb_retest`, both flags, or `--preset both`. London is evaluated before New York. Both presets share the same gold risk limits, exposure, daily loss, and trade count. Existing session rules stay in force, and a signal whose entry minute has already passed is not acted on.

## Shutdown

On stop, including Ctrl+C, the process manages ownership-verified exits once more: due flattens and missing protective stops. Positions that are not due to flatten stay at the broker with their current SL and TP. The gold lock is then released. Shutdown does not open a new entry.

The kill switch and a stale or uncovered news calendar block new entries. They do not block an ownership-verified protective exit.

## Live news calendar

Demo entries use a separate live calendar, not the historical research file `config/news_calendar.csv`. Supply verified coverage in `config/demo/xauusd_live_news.json`, or pass `--live-news` with that file's path. The schema is `config/demo/xauusd_live_news.schema.json`. The example file contains placeholders and is not valid coverage.

Required fields:

- `coverage_start_utc` and `coverage_end_utc`: the verified window, each with an explicit timezone.
- `verified_at_utc`: when that coverage was checked, with an explicit timezone. It must not be later than the current time, and it must be no more than 24 hours old. Coverage may be verified before the window starts.
- `events`: USD high-impact events inside the window. Each event must use currency `USD` and impact `high`. Use an empty list when the covered days have no such events. Do not invent events.

The runner reloads and validates this file on every cycle. Coverage must include 15 minutes before through 30 minutes after both the confirmation time and the entry time. Missing, invalid, or stale coverage blocks new entries. A USD high-impact event inside that window also blocks the entry. It does not block an ownership-verified protective exit.

## Entry accounting

A shared maximum of five new gold entries applies per Israel day across both setups. A lower configured `max_trades_per_day` is respected, and a configured limit above five is rejected. An uncertain entry reserves one slot until it is settled. Partial fills count once. Closes do not count as entries. New risk stays blocked while a fill or close is still unaccounted for, including a closed ticket whose deal history is incomplete.

Close and SL/TP modification intents are saved before sending. PLACED, timeout, disconnect, and missing replies stay pending across cycles, shutdown, and restart. Unchanged volume or stops do not prove rejection. The earlier request is not retried until broker evidence settles it for the exact gold ticket.

Shutdown stays no-send unless demo orders were explicitly enabled. Even then, shutdown does not open a new entry.

## Telegram alerts

Entry and exit alerts use short Russian messages labeled `XAUUSD DEMO`, including the close reason. Breakeven and zero-USD closes are kept. They go only to the owner-confirmed XAUUSD bot and a verified private chat.

Set `XAUUSD_TELEGRAM_BOT_TOKEN` and `XAUUSD_TELEGRAM_CHAT_ID` in the project-root `.env`. After `notify-test`, set `XAUUSD_TELEGRAM_EXPECTED_BOT_USERNAME` to the confirmed public bot username (without `@`). Recurring alerts stay disabled until `XAUUSD_TELEGRAM_ALERTS=1`. The target is verified with Telegram `getMe` / `getChat` and fails closed if the bot identity or private chat cannot be confirmed. GBPJPY `TELEGRAM_*` credentials are never used. Missing or invalid settings disable alerts and do not stop the runner. There is no offline preview command.

One-shot connectivity check (no MT5, no runner):

```powershell
python -m xauusd_research notify-test
# or: xauusd-demo notify-test
```

## Risk config schema

Required fields, all explicit and finite. Missing values and placeholders are rejected. Defaults are not inferred. GBPJPY risk numbers are not used. The USD daily loss cap requires a USD account. Sizing uses the broker loss tick value when the terminal provides one, otherwise the verified positive tick value.

| Field | Type | Rule |
| --- | --- | --- |
| `risk_per_trade_pct` | number | greater than 0 and finite |
| `max_concurrent_exposure_lots` | number | greater than 0 and finite |
| `max_daily_loss_usd` | number | greater than 0 and finite |
| `max_trades_per_day` | integer | at least 1 and at most 5 |

The example file `config/demo/xauusd_risk.example.json` contains placeholders and cannot enable orders.

## PowerShell (review only, no orders)

Run these on the Windows machine after MT5 is already open and logged into the Pepperstone-Demo account. Do not launch MT5 from this command. This review task does not connect. These commands do not pass `--enable-demo-orders`, so they stay no-send.

```powershell
cd C:\path\to\xauusd
.\.venv\Scripts\Activate.ps1
python -m xauusd_research.demo risk-schema
python -m xauusd_research.demo preflight --symbol XAUUSD --max-quote-age-seconds 15
python -m xauusd_research.demo demo-run --preset both --max-quote-age-seconds 15 --live-news config\demo\xauusd_live_news.json --once
```

`config\demo\xauusd_risk.json` must be created from reviewed gold limits before any later opt-in. The placeholder example is rejected. `config\demo\xauusd_live_news.json` must contain verified live coverage before entries can proceed.

Gold runtime paths:

- lock: `logs/xauusd_demo/demo_run.lock`
- state: `state/xauusd_demo/demo_run_state.json`
- log: `logs/xauusd_demo/demo_trades.csv`
- kill switch: `state/xauusd_demo/STOP`
- magic: `26121101`
