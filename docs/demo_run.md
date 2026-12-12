# XAUUSD demo-run

Exploratory **Pepperstone DEMO** runner for three gold-only research_v2 setups. Operator UX mirrors the GBPJPY `demo-run` one-command style. **Research PASS / freeze / hold-out are not claimed** for these presets.

## Strategies (not GBPJPY)

| Preset | Idea |
| --- | --- |
| `asia_tokyo_orb_retest` | Tokyo 09:00–09:15 ORB → breakout → retest → 1.5R; flatten 12:00 Tokyo |
| `london_sweep_reclaim` | Asia range → London sweep → reclaim → mid-range target; flatten 11:00 London |
| `ny_compressed_orb_retest` | NY 09:30–09:45 ORB → breakout → retest → 1.5R; flatten 12:00 NY |

Do **not** port GBPJPY `trend_m15_ema50` onto gold. V1 gold range/momentum/pullback presets already **FAIL**ed research. All three are exploratory.

`--preset both` runs **all three** (Asia → London → NY). Default for `scripts/start_demo.bat`.

## One command (Windows)

MT5 must already be open and logged into **Pepperstone-Demo**. Algo Trading on. This script does not launch MT5.

```powershell
cd C:\path\to\xauusd_bot
python -m xauusd_research notify-test
scripts\start_demo.bat
```

If `.ps1` is blocked by Windows execution policy, use the `.bat` above (or `powershell -ExecutionPolicy Bypass -File .\scripts\start_demo.ps1`).

`start_demo.ps1` will:

1. Check Telegram token + chat (`check-telegram`)
2. Create `config/demo/xauusd_risk.json` from tracked defaults when missing (`ensure-risk`)
3. Write fresh `config/demo/xauusd_live_news.json` (`prepare-live-news`)
4. Run continuous `demo-run --preset both --enable-demo-orders`

Optional: `.\scripts\start_demo.ps1 -Once` for a single cycle.

Equivalent raw command:

```powershell
python -m xauusd_research.demo demo-run --preset both --max-quote-age-seconds 15 --enable-demo-orders --risk-config config\demo\xauusd_risk.json --live-news config\demo\xauusd_live_news.json
```

## Preflight

Read-only checks run before evaluation: DEMO trade mode, server `Pepperstone-Demo`, exact unsuffixed `XAUUSD`, current symbol specs, unambiguous broker clock, and a fresh quote. Preflight does not send, modify, or close orders, and it does not switch accounts or change terminal settings. Shareable preflight output omits the account login number.

```powershell
python -m xauusd_research.demo preflight --symbol XAUUSD --max-quote-age-seconds 15
```

`demo-run` defaults to no-send. Demo orders require `--enable-demo-orders` and a filled gold risk config.

`demo-run` stays continuous unless `--once` is supplied. The gold lock is held for the whole process. Each cycle refreshes time, the attached account, and quotes. A disconnected terminal is attached again without logging in or switching accounts. Owned exits continue to be managed while the process runs.

## Shutdown

On stop, including Ctrl+C, the process manages ownership-verified exits once more: due flattens and missing protective stops. Positions that are not due to flatten stay at the broker with their current SL and TP. The gold lock is then released. Shutdown does not open a new entry.

The kill switch and a stale or uncovered news calendar block new entries. They do not block an ownership-verified protective exit. Create `state/xauusd_demo/STOP` to block new entries without killing the process.

## Live news calendar

Demo entries use a separate live calendar, not the historical research file `config/news_calendar.csv` (that CSV currently ends 2026-12-09 and is not sufficient for live week coverage).

```powershell
python -m xauusd_research.demo prepare-live-news
```

Writes `config/demo/xauusd_live_news.json` (git-ignored) with:

- `coverage_start_utc` / `coverage_end_utc` for the next 7 days
- `verified_at_utc` stamped at prepare time
- known USD high-impact events that fall inside that window (week of 2026-12-14: PPI, Retail Sales, S&P Global PMIs)

If no known events fall in the window, prepare **fails closed** (does not write an empty verified week). Extend `KNOWN_USD_HIGH_EVENTS` in `demo/live_news.py`, or only then use `--allow-empty` after manual confirmation.

Schema: `config/demo/xauusd_live_news.schema.json`. Placeholder example is not valid coverage.

`verified_at` may be up to **72 hours** old so a Saturday prepare still covers Monday London. Re-run `prepare-live-news` (or `start_demo.ps1`) if coverage ages out. The runner reloads the file every cycle. Missing, invalid, or stale coverage blocks new entries. A USD high-impact event inside the blackout window also blocks the entry. Protective exits are not blocked.

## Telegram alerts

Entry and exit alerts use short Russian messages labeled `XAUUSD DEMO`.

In `.env` only two fields:

```
XAUUSD_TELEGRAM_BOT_TOKEN=...
XAUUSD_TELEGRAM_CHAT_ID=...   # private numeric chat id
```

Do not reuse GBPJPY `TELEGRAM_*` keys.

```powershell
python -m xauusd_research notify-test
python -m xauusd_research.demo check-telegram
```

## Risk config

Tracked defaults: `config/demo/xauusd_risk.defaults.json`

| Field | Default |
| --- | --- |
| `risk_per_trade_pct` | 1.0 |
| `max_concurrent_exposure_lots` | 0.5 |
| `max_daily_loss_usd` | 1500 |
| `max_trades_per_day` | 5 |

`start_demo` runs `ensure-risk --force`, so local `xauusd_risk.json` is refreshed from these defaults on each start.

`ensure-risk` copies defaults into git-ignored `config/demo/xauusd_risk.json` when missing, then validates. Placeholder example cannot enable orders. Edit the local risk file if you need different DEMO limits. The USD daily loss cap requires a USD account.

## Entry accounting

A shared maximum of five new gold entries applies per Israel day across both setups. A lower configured `max_trades_per_day` is respected. An uncertain entry reserves one slot until it is settled. Partial fills count once. Closes do not count as entries. New risk stays blocked while a fill or close is still unaccounted for.

Close and SL/TP modification intents are saved before sending. PLACED, timeout, disconnect, and missing replies stay pending across cycles, shutdown, and restart.

## Gold runtime paths

- lock: `logs/xauusd_demo/demo_run.lock`
- state: `state/xauusd_demo/demo_run_state.json`
- log: `logs/xauusd_demo/demo_trades.csv`
- kill switch: `state/xauusd_demo/STOP`
- magic: `26121101`
