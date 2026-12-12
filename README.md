# xauusd_bot — XAUUSD (gold) research + exploratory DEMO

Research toolkit to test whether a **simple gold intraday strategy** has an edge after realistic costs, with strict overfitting control. **"No edge found" is a valid result.**

- **Python 3.11+**, pandas, numpy, pytest
- Research paths never send orders
- Exploratory **Pepperstone DEMO** runner is included on this branch (no real-money mode). Research **PASS is not claimed** for the live presets

Discipline reused from an earlier GBPJPY research project (chronological split, cost model, one-shot hold-out lock, report format). **No GBPJPY strategy parameters were copied onto gold.**

## Setup

```bash
cd xauusd
python3.11 -m venv .venv   # 3.11 or newer (3.14 ok)
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env       # fill only on the Windows MT5 machine
pytest -q
```

Never commit `.env`, `data/*.csv`, or large report artifacts. Tracked research state lives in `state/` (`variants.jsonl`, `holdout_log.jsonl`, `frozen/`).

## Instrument spec

`config/xauusd_spec.json` is loaded at runtime — **never hard-code** sizes in strategy code.

```bash
xauusd fill-spec            # Windows + MT5: broker, server, digits, contract, volumes, commission
```

Research **refuses to run** while `FILL_FROM_MT5` placeholders remain.

## Commands

```bash
xauusd export-data [--years 2]     # Windows MT5 read-only M1 → data/XAUUSD_M1.csv (+ fill-spec)
xauusd fill-spec                   # fill config/xauusd_spec.json from MT5
xauusd freeze-split                # freeze 60/20/20 dates once → config/split_bounds.json
xauusd quality-report
xauusd research                    # train+validation only; hold-out never loaded
xauusd walk-forward [--preset NAME]
xauusd robustness [--preset NAME]
xauusd report
xauusd freeze --preset NAME        # requires PASS verdict in reports/
xau-holdout --preset NAME          # one-shot; refuses second run
```

Synthetic/sample CSVs are marked and **rejected** by research commands.

### Split freeze

Boundaries are explicit dates in committed `config/split_bounds.json`. The loader **reads** them and **never recomputes**. Extending/replacing data in a way that would move the cuts fails loudly. Run `freeze-split` once after the research export.

### Hold-out policy

- Chronological **60% / 20% / 20%** (Israel-midnight snapped) — frozen once.
- Research loads **train+validation only**.
- `xau-holdout` requires a frozen **PASS** preset under `state/frozen/`, appends `state/holdout_log.jsonl`, refuses a second run for the same preset/params hash.
- **Do not run hold-out** until at least one preset PASSes. Stage 2 stays out until then.

## News calendar

See `config/news_calendar.md`. CSV columns (UTC): `event_time_utc,currency,impact,event_name[,notes]`.

If the calendar does not cover the full data span, every preset verdict is **INCONCLUSIVE**.

## Sessions (Israel time → UTC per date)

| Session | Range window | Entries |
|---------|--------------|---------|
| London  | 08:00–10:00  | 10:00–14:00 |
| New York| 14:00–15:30  | 15:30–19:00 |

Force-close at session end. Breakout: **first valid signal per range per direction**; re-entry after a stop is only if `allow_breakout_reentry_after_stop=true` (logged).

## Costs

Candles are bid OHLC + spread. Longs enter ask / exit bid; shorts enter bid / exit ask (SL/TP for shorts checked on ask). Typical spread is an **expanding median of past bars only**.

Multiple-testing note in reports is a **crude Sharpe/√N estimate**, not the Bailey/López de Prado DSR.

## DEMO run (Windows, Pepperstone-Demo)

Operator flow mirrors GBPJPY `demo-run`, but the strategies are gold-only:

- `london_sweep_reclaim`
- `ny_compressed_orb_retest`

```powershell
cp .env.example .env   # fill MT5_* and XAUUSD_TELEGRAM_*
python -m xauusd_research notify-test
# then set XAUUSD_TELEGRAM_EXPECTED_BOT_USERNAME and XAUUSD_TELEGRAM_ALERTS=1
.\scripts\start_demo.ps1
```

Full detail: [`docs/demo_run.md`](docs/demo_run.md). Kill switch: `state/xauusd_demo/STOP`.

## Tests

```bash
pytest -q
```
