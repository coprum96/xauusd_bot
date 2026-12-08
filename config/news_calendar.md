# News calendar format

File: `config/news_calendar.csv` (UTC times only).

## Columns

| Column | Required | Description |
|--------|----------|-------------|
| `event_time_utc` | yes | ISO-8601 UTC, e.g. `2024-01-05T13:30:00Z` |
| `currency` | yes | Use `USD` for gold USD-news blackouts |
| `impact` | yes | `high` / `medium` / `low` — only `high` triggers blackout |
| `event_name` | yes | e.g. `NFP`, `CPI`, `FOMC`, `Fed Chair Speech` |
| `notes` | no | Free text |

## Coverage rule

The calendar **must cover the full M1 data span** (first event ≤ data start + 7d, last event ≥ data end − 7d). If it does not, research verdicts are forced to **INCONCLUSIVE**.

## Loader

```bash
# Validates columns and prints coverage vs data (after freeze-split + export)
python -c "from xauusd_research.news import load_news_calendar, assert_calendar_covers; ..."
```

Or replace the CSV wholesale with a full export from your calendar provider (same columns, UTC).

Blackout window (defaults): **30 minutes before** and **15 minutes after** each high-impact USD event.
