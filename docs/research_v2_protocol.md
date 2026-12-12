# Research v2 protocol (exploratory)

This protocol is frozen before any real-data run. Settings live in `config/research_v2/protocol.json`.

The study is offline research only. It places no orders, uses no MT5 connection, and reads no credentials. It does not change `main`, the original six presets, their parameter hashes, or their CLI behavior.

## Namespace

The default preset registry remains capped at six. V2 uses a separate opt-in namespace:

- config: `config/research_v2/`
- reports: `reports/research_v2/`
- state: `state/research_v2/`
- command: `xauusd-research-v2`

Both presets are labeled exploratory. Sensitivity checks are not candidates to rank. A neighboring setting is not selected. Validation already viewed in earlier research is not confirmatory. If either preset survives the gates, there is no automatic promotion and no second experiment.

## Input scope

The command accepts an independently pre-scoped M1 file that ends strictly before the frozen `validation_end = 2026-07-15T21:00:00Z`. It reads the existing frozen split bounds and does not recompute or write them. It does not open the full export, and it does not run freeze or hold-out commands.

A row at or after `validation_end` is rejected. It is not dropped. The loader verifies broker-timezone conversion, the scoped range, that the first converted bar equals frozen `data_first`, and that train and validation are both nonempty and clean. The validation segment must reach the expected end: the last scoped bar must lie within one trading-day gap of the frozen `validation_end`, and that tolerance is no more than the normal weekend gap. Only the scoped input checksum is recorded. News coverage is checked over the scoped test range using USD high-impact events, the same events used by the blackout. Incomplete relevant coverage, including gaps inside the range, is `INCONCLUSIVE`.

### Internal gaps

Between adjacent UTC bar opens, every missing minute from the previous open plus one minute up to, and excluding, the next open must be covered by documented closed sessions for the configured broker, platform and symbol.

The scoped loader accepts native MT5 tab-delimited angle-bracket column headers. Headers are normalized the same way in the timestamp-only preflight and in OHLC/spread validation: angle brackets are removed, names are lowercased, and `<DATE>` plus `<TIME>` form the timestamp. Missing spread is rejected. Duplicate canonical names are rejected. A row at or after the frozen cutoff fails before its prices are parsed.

The v2 schedule records recurring daily and weekend breaks in the documented broker timezone, with DST handled by the server clock rule. For the explicitly matched Pepperstone-Demo MT5 server, the exact unsuffixed XAUUSD symbol, and the configured broker clock and DST, recurring sessions are half-open: open at 01:01 inclusive; close at 23:59 Monday–Thursday and at 23:55 Friday, exclusive. The last open minute is therefore 23:58 Monday–Thursday and 23:54 Friday. Saturday and Sunday are closed. Server time is GMT+2 in US standard time and GMT+3 in US daylight time. The daily break runs from the exclusive close until 01:01 on the next open day. Friday’s close joins the weekend closure through Monday 01:01.

The half-open reading follows MetaQuotes session semantics, where a session includes its open and excludes its close. The current public Pepperstone schedule lists Monday–Thursday 01:01–23:59 and Friday 01:01–23:55, and that public schedule does not establish every historical quote session. No dated closure and no generic grace minute are added. A missing 23:58, a missing Friday 23:54, a missing next scheduled 01:01, and an unexplained intraday gap remain uncovered. A schedule whose identity does not match the configured server, platform, symbol, clock or DST is rejected, including an injected schedule.

A read-only all-gap diagnostic is available for an independently pre-scoped file. It applies the timestamp-only scope preflight before any gap output. It uses the strict loader’s closure predicate and reports every gap with UTC and server timestamps, the missing-minute count, coverage, and the first uncovered minute. It does not run the evaluator, write state, or produce backtest input. An uncovered gap is reported as uncovered and is not treated as valid.

Dated exceptions are UTC intervals with a reason and a source. Each interval is half-open: the start is inclusive and the end is exclusive. Adjacent or overlapping closed intervals may combine. An uncovered minute is never bridged by intervals on either side.

A gap longer than four days is rejected. Rejection reports the gap endpoints and the first uncovered UTC minute. An accepted exceptional gap is logged with its endpoints, duration and source.

Historical closures are not inferred from CSV endpoints, from another broker, or from another year. Pepperstone MT5 XAUUSD Christmas 2024 hours could not be verified from a Pepperstone source for that year. The December 2026 Pepperstone holiday table and other brokers’ 2024 schedules are not used as evidence for 2024. The Christmas 2024 exception is unset. Other dated holidays in the scoped range are also unset until Pepperstone hours for that broker, platform, symbol and year are verified.

## Shared rules

Sessions run Monday–Friday in each preset's IANA venue timezone, with DST. Windows are half-open. Fills do not move to the next day. Signals use bid OHLC and complete closed M5 bars.

Wilder ATR(14) is taken from the last closed M5 strictly before the start of the initial sweep or breakout bar, and that value stays fixed for the setup. NY range-width eligibility uses the ATR known at 09:45, through the 09:40 bar, before any breakout bar.

A setup is rejected across a bar gap, an incomplete reference range, or a split boundary. Each local date allows only the first fully formed setup and one entry attempt. A skip stands the day down.

The fill is the M1 open whose timestamp equals the M5 confirmation close. The attempt is skipped if that bar is absent, if the fill is at or after the entry cutoff, or if the modeled fill is on the wrong side of the stop or target. Levels, R, and lot size use the actual modeled fill, with bid/ask, spread, commission, slippage, gap handling, and stop-first on ambiguous bars. Other existing risk rules stay in force. Stops and targets are actual price levels and are not recentered on fill, except that B's target is 1.5R from the modeled fill while its stop stays absolute.

The USD high-impact blackout (−30/+15 minutes) applies at signal confirmation and at fill. The existing Friday-late rule and spread guards apply. For v2 the spread guard uses the effective spread of each scenario and the actual stop distance. Positions force-close at the cutoff under the existing execution convention and never carry across a split. A stop distance greater than 2A is skipped. There is no trailing stop and no partial exit.

## A — `london_sweep_reclaim`

Timezone: `Europe/London`.

L/H freeze from 00:00–08:00. In 08:00–10:00, a long sweep is an M5 low `<= L - 0.20A`; a short sweep is an M5 high `>= H + 0.20A`. A two-sided sweep is rejected when the setup excursions beyond both edges. Reclaim is a strict close inside `(L, H)` on the sweep bar or the immediately next M5; otherwise the setup expires.

The long stop is the sweep-to-confirmation low minus `0.10A`. The short stop is the sweep-to-confirmation high plus `0.10A`. The target is `(H+L)/2`. The attempt is skipped if the target is on the wrong side of the fill or reward/risk is below 1.2. Entry fills must be strictly before 10:00 London. The position flattens at 11:00.

If a sweep expires without a valid reclaim, scanning continues. The failed reclaim bar may start a new sweep when it qualifies. After the first fully formed reclaim setup, the day stands down.

Sensitivity only: sweep multiple 0.16 and 0.24.

## B — `ny_compressed_orb_retest`

Timezone: `America/New_York`.

L/H freeze from 09:30–09:45. The day is skipped if `H - L > 2.50 * ATR` known at 09:45. Starting at 09:45, a long breakout is a closed M5 beyond `H + 0.10A`; a short breakout is a closed M5 below `L - 0.10A`. In the next three complete M5 bars, a long retest has low `<= H` and close `> H`; a short retest has high `>= L` and close `< L`. A close at or back through the broken edge before confirmation cancels the setup. Only the first breakout attempt of the day is used. Confirmation and fill must occur before 11:00.

The long stop is the retest low minus `0.10A`. The short stop is the retest high plus `0.10A`. The target is 1.5R from the modeled fill. The position flattens at 12:00.

Sensitivity only: range cap 2.00 and 3.00.

## C — `asia_tokyo_orb_retest`

Timezone: `Asia/Tokyo`.

Same compressed-ORB + retest mechanics as B, shifted to the Tokyo cash open: L/H freeze 09:00–09:15, breakout from 09:15, confirmation and fill before 11:00, flatten 12:00. Range-cap sensitivity 2.00 / 3.00.

## Evaluation

Both fixed presets are reported, including failures, trade counts, skips, and the standard cost scenarios. Two primary trials and four sensitivity checks are logged. They are not ranked.

Gates:

- positive net average R and total R on normal train and validation, and on 2x-spread validation
- stress validation profit factor strictly greater than 1.15
- normal validation drawdown at most 15R
- at least 3 positive walk-forward steps
- parameter stability using only the declared neighbors and the existing stability verdict logic
- at least 200 train+validation trades and at least 60 validation trades
- existing bootstrap calculation, with the 5th percentile of total R strictly greater than 0

Insufficient sample or coverage is `INCONCLUSIVE`, never `PASS`.

## Later review command

Prepare the scoped file separately. Do not pass the full export.

```bash
xauusd-research-v2 --csv data/XAUUSD_M1_scoped_before_20260715T210000Z.csv --spec config/xauusd_spec.json --bounds config/split_bounds.json --news config/news_calendar.csv --reports reports/research_v2 --state state/research_v2
```

This task runs synthetic fixtures only and makes no performance claim.

## Changelog

- 2026-12-11: Amendment. London entry cutoff is 10:00, strictly before. Flatten stays 11:00. Reason: the protocol JSON had recorded the London entry cutoff as 11:00, which is the flatten time, while fills must occur strictly before 10:00 Europe/London.
- 2026-12-11: Amendment. Scoped M1 internal gaps require documented closure coverage for every missing minute. The empty-day rule and the blanket two-hour tolerance are replaced. The four-day hard cap stays. Christmas 2024 remains unset because Pepperstone MT5 XAUUSD hours for that date could not be verified. Reason: holiday gaps must match documented closed sessions rather than an empty-calendar-day heuristic.
- 2026-12-11: Amendment. Native MT5 angle-bracket headers are accepted. Pepperstone-Demo MT5 XAUUSD recurring sessions are half-open. A read-only all-gap diagnostic reports every gap without running a strategy. Reason: native exports use angle-bracket headers, MetaQuotes sessions exclude the listed close, and gap review must not treat uncovered minutes as valid.
