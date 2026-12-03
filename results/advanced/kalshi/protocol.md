# Phase 10 football evaluation protocol

## Primary prediction comparison

Models are fitted on released 2021/22–2024/25 bookmaker closing data. One fitted
transform and parameter set per model forecasts both historical seasons with
bookmaker probabilities and with Kalshi probabilities. This is bookmaker-to-
Kalshi transfer. The bookmaker-only early and closing Phase 08 evaluation has
its own approval and keeps its original cohorts and runner.

The transfer starts from feature-eligible bookmaker closing fixtures in
2025/26 and 2026/27 through the existing study cutoff. Use only Kalshi H/D/A
kickoff midpoints, normalized by their sum. Each price must be finite and
strictly positive, at most one dollar, with maximum spread in [0, $0.05] and
maximum candle age in [0, 2 hours]. Repeat at maximum age 15 minutes. The
prediction cutoff is the earlier of the matched and Kalshi kickoffs. The
upstream hourly export takes the latest candle closing at or before that cutoff
for each side. The processed file exposes the oldest candle age, without
individual candle timestamps. Source publication must strictly precede the
cutoff under Phase 08's date-only convention.

The adapter checks unique article IDs and event tickers, football season and
league, and date alignment using the matching pipeline's three-day tolerance.
The processed export omits raw team names and individual candles. The adapter
rechecks oriented team names and kickoff against the local raw market metadata
when supplied. Without the raw data, identity relies on the existing linker's
oriented team and time checks. Linkage also retrospectively requires
agreement with the realized outcome. This can affect sample selection.
Bookmaker closing capture is unverified and uses its own kickoff proxy.
Identical IDs do not imply simultaneous quote observations.

Retain the original eligible matched cohort. For the A+B+C sensitivity, transfer
Phase 09C content adjudication and timestamp verification. Recalculate B
using the corroborated dateModified strictly after the minimum kickoff,
excluding site-wide resaves. C includes absent, unverifiable or conflicting
timestamp evidence. If an eligible case is confirmed or unresolved, stop
for an amended policy. The 15-minute screen is reported both with and without
A+B+C. Earlier article-version availability, contemporaneous picks and
bylines, and exact outcome-release times remain unverified.

Fit F0–F3 with the exact Phase 08 closing settings. F0 is the market, F1 is
the 0.1 L2 market residual, F2 adds the existing picks with L2 1.0, and F3 adds
the frozen side TF-IDF block with numerical and text L2 1.0 each. Weights,
scalers, vocabulary, IDF, and any SVD are fitted on development only.
Training releases must strictly precede the earliest applicable historical
prediction, allowing for the full Phase 08 closing test boundary as well.
Reuse the outcome proxy and verify test/check ordering. Shift the market
offset and every log-market or raw-market predictor block consistently.
Only kickoff predictions enter this experiment. Post-publication movements,
volume and settlement fields are excluded from all predictor inputs.

## Extended prediction comparisons

Reapply selected Phase 03–07 closing settings. Global and side text use the
audited primary sections. Keep the pinned local MiniLM representations and
existing train-only side TF-IDF SVD. Reuse historical Elo, form, venue and rest
features and shrunk author accuracy. At inference, anchor team and author
state to released development results and query at the common minimum
cutoff. No historical evaluation outcomes update these states. This makes form
and rest stale in later seasons. Missing historical raw files may be
replaced by the matched-only history only if its fingerprint matches Phase 07.
CatBoost uses the selected candidate for each feature family and its selected
blend weight. Show unblended models as exploratory.

Replay Denis's unpenalized regression architecture with market-only and
market-plus-pick inputs. The extended text regression uses the same feature
families with a timing-safe recipe. Use fixed fixture names and role cues in
the audited primary sections. Use the existing Harvard IV adaptation if the
local dictionary is available. Fit Naive Bayes vocabulary and weights on
prior released development seasons for each training season, with neutral
odds for the first season, then fit on all eligible training rows for
inference. The exported full-corpus alias and nonchronological NB features
are used for coverage verification only. Show the no-tone variant separately.
Select only the new classical residual block penalty, using pooled log loss on
the existing expanding development folds. Track unavailable models explicitly.

## Scoring and authorization

Score separately by season. Use the same observed H/D/A targets for every model
and market in a given cohort. Report per-season coverage, log loss, Brier,
accuracy, precision, recall, F1, confusion matrices, conditional class loss
and one-vs-rest calibration. Primary contrast is Kalshi F3 minus F2. Fixed
secondary contrasts include F1 minus F0, F2 minus F1, F3 minus F0 in each market
and Kalshi minus bookmaker for each frozen model. Compare extended models with
their predeclared references. Use 3,000 paired UTC fixture-date block
resamples with seed 60108, seven-day blocks and fourteen-day robustness.
Nominal 95% intervals are descriptive for secondary and sensitivity contrasts.
Apply Holm adjustment to approximate two-sided block-bootstrap normal p-values
across exploratory contrasts in each season's original seven-day analysis.
The seasons are retrospective and preliminary aggregate results were known.
They must never determine model, thresholds, or deployment selection.

Require separate written researcher approval for Phase 08 and the Phase 10
transfer. Bind Phase 10 approval to the protocol, configuration, reviewed
audit, input and cohort fingerprints. Validate again before joining outcomes.
The original market-reaction, placebo and market calibration analyses are
separate and require explicit confirmation that the group agreed to its
existing rules. This authorization is independent of historical scoring.
Keep aggregate artifacts local while Kalshi data-use permission is unresolved.

## Local reproducibility

Use the repository's existing virtual environment. The default output is
`results/advanced/kalshi/`. For a fresh replay alongside existing runs, append
`--output` with a new directory to both development and planning commands.

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.final_evaluation --verify-development --integrity-audit data/final_integrity/review/article_audit.csv
.\.venv\Scripts\python.exe -m pvb.advanced.kalshi_experiments --development
.\.venv\Scripts\python.exe -m pvb.advanced.kalshi_experiments --plan
.\.venv\Scripts\python.exe -m pytest -q
```

The proposed JSON files contain the exact hash bindings. Save any explicitly
authorized configurations separately under `data/final_integrity/`. Record the
researcher identity and aware ISO 8601 approval time. The group configuration
also requires an affirmative statement that the group agreed to the original
plan. The Phase 08 command retains its default frozen result destination.
The Phase 10 and original Kalshi commands write distinct new local directories.

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.final_evaluation --execute-holdouts --integrity-audit data/final_integrity/review/article_audit.csv --integrity-approval data/final_integrity/approval.json
.\.venv\Scripts\python.exe -m pvb.advanced.kalshi_experiments --execute-transfer --transfer-approval data/final_integrity/kalshi_transfer_approval.json
.\.venv\Scripts\python.exe -m pvb.advanced.kalshi_experiments --execute-original-kalshi --group-approval data/final_integrity/kalshi_group_approval.json
```
