# xauusd_bot — XAUUSD (gold) short-term research

Research-only toolkit to test whether a **simple gold intraday strategy** has an edge after realistic costs, with strict overfitting control. **"No edge found" is a valid result.**

- Python 3.11+, pandas, numpy, pytest
- No live trading, no order sending, no broker credentials in code
- Stage 2 (demo-run) is intentionally **not** included until a preset gets PASS and is frozen

Discipline reused from an earlier GBPJPY research project (chronological split, cost model, one-shot hold-out lock, report format). **No GBPJPY parameters, pip logic, session times, or filters were copied.** Sessions, stops, and buffers here are gold-specific (ATR-based).

## Setup

```bash
cd xauusd
python3.11 -m venv .venv   # or python3.14+
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env       # fill only on the Windows MT5 machine for export-data
pytest -q
```

Never commit `.env`, `data/*.csv`, or large report artifacts (see `.gitignore`).

## Instrument spec

`config/xauusd_spec.json` is loaded at runtime — **never hard-code** contract size / digits / volumes in strategy code. Fill it from MT5 (`export-data` updates numeric fields from `symbol_info`). Confirm broker/server name, server timezone and DST rule (MT5 often GMT+2/+3 with US DST), symbol suffix, digits (2 or 3), point.

## Commands

```bash
xauusd export-data [--years 2]          # Windows + MT5, read-only copy_rates_range → data/XAUUSD_M1.csv
xauusd quality-report                   # reports/data_quality.md
xauusd research                         # train+validation only; hold-out never loaded
xauusd walk-forward [--preset NAME]
xauusd robustness [--preset NAME]
xauusd report                           # print reports/summary.md
xauusd freeze --preset NAME             # required before hold-out
xau-holdout --preset NAME               # one-shot; refuses a second run for same preset/params hash
```

Equivalent module form: `python -m xauusd_research <command>`.

### Hold-out policy

- Chronological **60% / 20% / 20%** train / validation / hold-out (date-snapped to Asia/Jerusalem midnight).
- Research commands load **train+validation only** (enforced in the data loader).
- `xau-holdout` requires a frozen preset (`logs/frozen/<name>.json`), writes `logs/holdout_log.jsonl`, and **refuses** a second run for the same preset name or params hash.
- **Do not run hold-out** until at least one preset gets PASS on train/validation + robustness. Stage 1 stops before hold-out.

## Sessions (Israel time → UTC per date)

| Session | Range window | Entries |
|---------|--------------|---------|
| London  | 08:00–10:00  | 10:00–14:00 |
| New York| 14:00–15:30  | 15:30–19:00 |

Force-close at session end. No overnight. At most one pre-declared alternative window per session (logged). News blackouts key off `config/news_calendar.csv` (UTC), not the clock — important on US/Israel DST mismatch weeks.

## Candidates (max 6 presets)

Under `config/presets/`:

1. Range breakout (London 1.5R)
2. Range breakout (London 2R + M15 EMA50 slope filter)
3. Range breakout (New York 1.5R)
4. Trend pullback (London + slope filter)
5. Momentum short ATR stop (New York)
6. Momentum (London + slope filter)

Every evaluated variant (including rejects) is appended to `logs/variants.jsonl`.

## Selection gates (train + validation only)

A preset **PASS**es only if all hold: positive avg/total R on train and validation; positive under 2× spread stress; ≥200 trades train+val and ≥60 in validation; validation stress profit factor > 1.15; max DD ≤ 15R; positive in ≥3 walk-forward steps; parameter stability ±20%; bootstrap 5th percentile total R ≥ 0.

## Stage 2 (not in this repo yet)

Only after a PASS + freeze: demo-run against an MT5 **DEMO** account with hard demo check, 1% risk, daily stops, kill switch, `--dry-run`. No real-money mode.

## Tests

```bash
pytest -q
```

Covers split boundaries, hold-out lock, look-ahead / resample closed bars, cost model, sizing, SL-first and gap fills, DST (US + Israel), news blackout.
