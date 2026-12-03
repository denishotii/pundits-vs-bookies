# Phase 09 contextual integrity review

## Phase 09C disposition

The archive-backed follow-up cleared the 20 eligible cases that remained
after Phase 09B. All 17 development and three historical test passages
referred to past fixtures or historical records. The review found no
confirmed contamination and no unresolved eligible cases. Four passages
remain ambiguous in diagnostic-only sections. Human attribution review
remains optional.

The ignored `data/final_integrity/review/phase09c_adjudications.json` holds
the case reasoning, verified HTML hashes, and hashes and coordinates for
the matching passages and context. The preparation command validates it
against the frozen inputs and Phase 09B queue. The original automated
assessments and human annotations remain separate. Obtain this private
file through the research group for a reproduction of the Phase 09C draft.

## Review workflow

If a later audit reopens an eligible case, run the review directly in local
PowerShell. The default queue contains unresolved passages relevant to
frozen inputs.

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.human_review contamination
```

The screen shows fixture teams, source publication and kickoff timestamps, and the
unresolved paragraph with nearby context. Press `c` for the full extracted
article. The display uses the historical experiment CSV. It leaves
scoreboards, realized outcome columns, odds, model predictions, performance,
and automated assessments out of the review display.

Choose **no evidence**, **confirmed current-match outcome contamination**, or
**uncertain**. Confirm only when the prose states a result as a fact about
the current fixture. For a confirmation, select its strongest source
paragraph and optionally leave a note. Each submission saves privately in
`data/final_integrity/review/annotations.sqlite3`. Press `s` to skip or `q`
to stop. Rerun to resume and add `--revisit-uncertain` for follow-up. Use
`--include-diagnostics` to see the four additional uncertain cases confined
to sections outside the frozen inputs.

## Deterministic review and limits

`human_review triage` scans the extracted paragraphs of all 128 flagged
matched articles and all 12 original controls. It reuses the Phase 09 text,
fixture metadata, section boundaries and review heuristic. A case is
contextually explained only when each detected candidate has a rationale.
Rules check for prior fixtures, recurring head-to-head results, different
fixture dates or opponents, pre-match setup and predictions or conditionals.
They check sentence and adjacent paragraph context for a linked historical
account. An explicit outcome claim tied to the fixture or an outcome
correction remains uncertain without conclusive context. An automated
finding never becomes a human label or a confirmation.

The rules explained **104 of 128** flagged articles. Reasons include explicit
prior fixtures (43), recurring head-to-head results (31), a different fixture
day (16), a past result in pre-match setup (6), a different opponent (4),
linked historical context (2), and explicit predictions (2). Reason counts
can overlap. Both actual outcome metadata and model predictions were outside the
automated inputs. No signal was detected in the 12 controls. This small check
cannot rule out missed cases, and the content analysis cannot establish
what article version existed at the odds cutoff.

The ignored `automated_assessments.json` and `prioritized_content_queue.json`
under `data/final_integrity/review/` contain the provenance and coordinates.
Neither contains article excerpts. The private human database and original
review records are separate from these automated files.

## Optional attribution spot-check

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.human_review attribution
```

All 192 original sentences were recovered in their frozen articles. The
proposal and its flags reproduced on all 192. Additional consistency checks
found 31 unresolved references, including 22 with a named team
in neighboring sentences, and three conflicts between explicit names and
home/away role cues. These are consistency diagnostics using the frozen alias
and attribution rules. Human validation remains optional.

The human spot-check is **24 sentences**, six per proposed class, covering
each available proposal-by-season stratum. It uses deterministic ranking
with some priority for ambiguous and conflicting cases. The terminal shows
the fixture teams and surrounding sentences. Choose **home**, **away**,
**both**, **neither**, or **uncertain**. The frozen proposal appears only
after a definitive label is saved, and existing human labels are preserved.
Even a complete spot-check may have small or empty human-label classes. Its
agreement, precision, recall, F1 and confusion matrix describe the
adjudicated subset and cannot establish accuracy across the corpus.

## Refresh the draft after contamination review

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.human_review summarize
.\.venv\Scripts\python.exe -m pvb.advanced.human_review prepare
.\.venv\Scripts\python.exe -m pvb.advanced.final_evaluation --verify-development --integrity-audit data/final_integrity/review/article_audit.csv
```

The reviewed audit binds separate automated and human review digests, and
the private evidence snapshot retains both and includes the archive-backed
dispositions. Contextually explained flags
record the automated reason in their own audit columns. Unresolved
frozen-input cases remain unknown. A saved human decision takes
precedence over a contextual assessment, with previously confirmed evidence
preserved. The Phase 09 baseline and original source CSVs are retained.

The draft is `review_pending` while an eligible frozen-input case is
unresolved or has a pending human uncertainty. Completing the optional
attribution spot-check does not gate approval. If uncertainty persists,
document the evidence and obtain a documented methodological disposition
before approval. The draft is `blocked` if confirmed contamination enters
eligible frozen inputs or evidence in a title or expert verdict heading
still requires tracing into a side or pick input.

Phase 09C produced a `proposed` draft. The researcher’s explicit approval
of the exact hashes and policy is a separate step before scoring.

The original eligible cohort remains primary subject to confirmed
contamination. The proposed sensitivity is A+B+C in both markets.
A covers confirmed contamination, B covers corroborated non-resave
post-cutoff modification markers and C covers missing, unverifiable or
conflicting timestamps. Site-wide resaves remain a separate uncertainty
category. These timestamp rules do not establish historical article
versions.

- **Confirmed holdout contamination.** Amend the primary evaluation to
  remove affected IDs consistently for F0–F3 before scoring. Apply B and C
  to that corrected primary cohort. Retain original and corrected
  fingerprints. The current runner does not perform this conditional
  correction.
- **Confirmed development contamination.** Document a separate clean-training
  replay. Verify the original inputs and release purge, remove affected
  training rows, and refit the frozen settings and preprocessing. Keep F0
  and the corresponding evaluation IDs fixed. Record the new training
  fingerprints and require separate approval.
- **Researcher approval.** After accepting the reviewed evidence, prepare
  the approval configuration described in the
  [evaluation protocol](../results/advanced/final/evaluation_protocol.md).
  It must bind the approved A+B+C rules and the exact freeze, input and
  reviewed audit hashes. A changed review requires a fresh plan.

The reviewer can validate a separately prepared approval configuration in
planning mode:

```powershell
.\.venv\Scripts\python.exe -m pvb.advanced.final_evaluation --integrity-audit data/final_integrity/review/article_audit.csv --integrity-approval data/final_integrity/approval.json
```

## Verified Phase 09 discrepancies

For raw matched test season 2526, `dateModified` strictly preceded recorded
UTC kickoff for **1,537 / 2,271 (67.679%)**. The denominator includes 392
post-kickoff resaves. Excluding them yields **1,537 / 1,879 (81.799%)**.
The check season has **536 / 676 (79.290%)**, and the combined raw matched
holdouts have **2,073 / 2,947 (70.343%)**. The separate early-eligible test
cohort has **920 / 1,784 (51.570%)** corroborated non-resave markers before
the estimated early odds cutoff. Neither the denominators nor the cutoffs
explain the reported approximately 55% under the stated kickoff definition.
Denis's original query remains unavailable.

The only matched parser discrepancy was a 2223 article with empty derived
pick fields in the historical preview CSV. The current parser recovers
those fields from the identical verdict, and they match the pick already
used by the frozen matched export. Phase 08 verified the original
development and attribution fingerprints.
