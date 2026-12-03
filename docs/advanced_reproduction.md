# Advanced research reproduction

## Environment and private inputs

Use Python 3.11 and the project virtual environment. Base packages are in
`requirements.txt`. For exact Phase 08 verification, use the versions recorded in
`results/advanced/final/frozen_models.json`, including NumPy, pandas, SciPy,
scikit-learn, threadpoolctl and tzdata. Optional Phase 05–07 replays use
`requirements-contextual.txt` and `requirements-nonlinear.txt`. Contextual
replays need the pinned MiniLM checkpoint in the local cache.

Obtain the historical `data/interim/previews.csv` through the research group and
use the matching `data/processed/matched_football.csv`. Obtain the original
Sports Mole ZIP and extracted tree through the same private channel. Read
`data/README_raw_pages.txt` inside the archive. Keep it separate from the
repository's data directories. The archive audit accepts the extracted path and
writes its regenerated CSV separately. For exact Phase 06B/07 history replay,
use the same local football-data files recorded in the phase manifests. The
matched-export fallback may change historical features.

## Phase 09 and frozen verification

From the repository root in PowerShell, with the extracted archive in
`sportsmole_archive/`, run the following commands.

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.integrity_audit harvest --archive sportsmole_archive --zip sportsmole_raw_pages.zip --workers 12
.\.venv\Scripts\python.exe -m pvb.advanced.integrity_audit summarize
.\.venv\Scripts\python.exe -m pvb.advanced.final_evaluation --verify-development --integrity-audit data/final_integrity/article_audit.csv
.\.venv\Scripts\python.exe -m pytest -q
```

Use `--archive` to point at an extracted tree elsewhere. Supply `--zip` when
available to verify the given checksum prefix and the extracted members against
the ZIP inventory. Rerunning `summarize` reuses the private page diagnostics.
The Phase 09 outputs are `results/advanced/integrity/{report.md,summary.json}`.
The regenerated CSV, page diagnostics, market audit and draft policy live under
the ignored `data/final_integrity/` directory. The development verifier checks
fingerprints without fitting. See the [evaluation protocol](../results/advanced/final/evaluation_protocol.md)
for approval and scoring requirements.

## Development experiment replay

The modules below replay earlier development experiments. Use a separate
research checkout with the private inputs and caches for commands that write to
fixed result paths. For market-specific commands, run both markets.

| Phase | Module and arguments | Results under `results/advanced/` |
| --- | --- | --- |
| 03 | `pvb.advanced.experiments --market early` or `closing` | `early/`, `closing/` |
| 04 | `pvb.advanced.nlp_experiments --market early` or `closing` | `nlp/` |
| 05 | `pvb.advanced.contextual_experiments --market both --offline` | `contextual/` |
| 06A | `pvb.advanced.diagnostics` after Phase 05 | `diagnostics/` |
| 06B | `pvb.advanced.team_historical` with the local checkpoint and Phase 06A review | `team_historical/` |
| 07 | `pvb.advanced.nonlinear_experiments` with Phase 06B inputs and caches | `nonlinear/` |

Prefix each module with `.\.venv\Scripts\python.exe -m`.

## Manual integrity and attribution review

Use the [Phase 09 review guide](advanced_human_review.md) to reproduce the
archive-backed outcome of the contamination review. Obtain the private
Phase 09C adjudication file through the research group. The optional
attribution spot-check draws 24 sentences from the original 192. The
workflow keeps decisions outside the source CSVs and prepares a separate,
hash-bound audit for the researcher's review.

Earlier article versions, exact odds capture and result-release times, and
human verification of team attribution remain outstanding. The November 2026
download verifies the supplied snapshot and its recorded metadata.
