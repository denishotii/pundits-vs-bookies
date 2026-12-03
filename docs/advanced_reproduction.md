# Advanced research reproduction

## Environment and private inputs

Use CPython 3.11.9 and follow the [README environment setup](../README.md#getting-started)
to install `requirements.txt` with `constraints-research.txt`. The Phase 08
verifier checks the exact package versions, settings and freeze fingerprint.
Optional Phase 05–07 replays use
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

## Artifact availability

GitHub contains the source and protocols for all phases, the Phase 08 freeze,
aggregate bookmaker-only development results and the Phase 09 integrity report.
Bookmaker-only aggregate tables and summaries can be reviewed for separate
publication when they contain only cohort-level results. The Phase 08 historical
manifest in `results/advanced/final/evaluation/` combines bookmaker evaluation
with approval details and stays local.

The following artifacts stay local while the research group confirms Kalshi
redistribution permission:

- Executed notebook and standalone HTML in `notebooks/advanced_ml_research.ipynb`
  and `notebooks/advanced_ml_research.html`.
- Curated aggregate snapshot in `results/advanced/hybrid/notebook_aggregates.json`.
- Phase 10 comparative report and historical tables in
  `results/advanced/kalshi/comparative_report.md` and `results/advanced/kalshi/evaluation/`.
- Phase 11 hybrid report and historical tables in `results/advanced/hybrid/report.md`
  and `results/advanced/hybrid/evaluation/`.

Authorized group members and examiners can ask the research group for the
appropriate files through its existing private handover channel. Scoring
approval and redistribution permission are separate. Raw articles, raw HTML,
row-level research outputs, and approvals remain private.

## Phase 11 hybrid benchmarks and notebook

The walkthrough runs entirely from the curated local aggregate
`results/advanced/hybrid/notebook_aggregates.json`. Alongside the notebook,
this is the only research result file needed to execute the narrative cells
in a fresh checkout. Use the environment above. A Jupyter Python kernel can
run the cells interactively.
The following repository command executes every Python cell and writes
the Jupyter outputs and standalone HTML without needing a Jupyter install.

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.research_notebook
.\.venv\Scripts\python.exe -m pytest -q
```

With the earlier aggregate reports available locally, refresh the snapshot
after a new approved result with
`.\.venv\Scripts\python.exe -m pvb.advanced.research_notebook --refresh-aggregates`.
The report links to repository-relative implementations and result files.

Use a new directory when replaying Phase 11 alongside saved results. The
existing freeze, original feature export, archived previews and existing
historical outputs are read-only inputs. The output folder below is only
an example.

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.hybrid_experiments --verify-dictionary
.\.venv\Scripts\python.exe -m pvb.advanced.hybrid_experiments --development --output results/advanced/hybrid_replay
.\.venv\Scripts\python.exe -m pvb.advanced.hybrid_experiments --plan --output results/advanced/hybrid_replay
```

Place the official Harvard General Inquirer original tab-delimited file
under `data/raw/dictionaries/inqtabs.txt`. Verification reports the SHA-256,
expected 11,788 entries, required `Entry`, `Positiv` and `Negativ` fields,
and adapted lexicon counts. When present, run
`.\.venv\Scripts\python.exe -m pvb.advanced.hybrid_experiments --reproduce-original`
to rebuild the original feature export and dictionary review in
`results/advanced/hybrid/private/original_features/`. A newly available
dictionary changes the development specification and historical hashes.
Use a fresh output directory and seek approval for the new exact draft.

The approved no-tone Phase 11 replay uses
`data/final_integrity/phase11_historical_approval.json`. It matches the
draft in `results/advanced/hybrid/historical_approval.proposed.json` and
has the recorded researcher approval and timestamp. The runner validates
the exact binding before joining historical outcomes, then writes
coverage, metrics, calibration and paired bootstrap tables in
`results/advanced/hybrid/evaluation/`. To reproduce the scores without
overwriting them, prepare a replay directory with the original
byte-identical `development/metadata.json` and supply it with `--output`.
A freshly fitted development manifest has its own binding.

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.hybrid_experiments --execute-historical --historical-approval data/final_integrity/phase11_historical_approval.json
.\.venv\Scripts\python.exe -m pvb.advanced.research_notebook --refresh-aggregates
```

The original group Kalshi protocol remains pending separate group approval.
Its execution instructions are in the [Phase 10 protocol](advanced_kalshi_protocol.md).

See the [protocol](advanced_hybrid_protocol.md) and the local hybrid report
for cohort and inference details.
