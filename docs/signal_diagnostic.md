# Signal funnel diagnostic

Opt-in check for zero signals. It counts signal-generation stages on train and validation. It does not run the backtest, walk-forward, or hold-out, and it does not change presets, split bounds, or reports.

Use a verified train+validation file only. Do not pass the full M1 export. The command refuses rows at or after `validation_end`, and it does not recompute the split.

```bash
python -m xauusd_research.signal_diagnostic --scoped-input <train-validation.csv> --provenance <original-run-provenance.json>
```

The provenance record must name the original code revision, any local changes that affect results, the scoped input path and SHA-256, broker timestamp settings, preset hashes, and the frozen `train_end` and `validation_end`. If that record or the scoped file is missing, the command prints `NOT RUN` and the missing input.

Each segment is resampled on its own, matching research, which warms train and validation separately. The production signal generator is the authoritative final count. A mismatch is flagged when the diagnostic count differs.

The scoped CSV may use the raw `DATE`/`TIME` columns, which are broker server time, or a UTC `datetime` column that includes an explicit offset. Columns are `open`, `high`, `low`, `close`, `tick_volume`, and `spread`. Raw spread is in points. A UTC file stores spread in price units.

The production count is the number of signals before execution filters. A nonzero signal count with zero trades would point to those later filters, which this diagnostic does not score.
