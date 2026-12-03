# Phase 09 offline data integrity audit

## Archive and reproduction

The extracted archive was used directly at `sportsmole_archive/data/` inside the
checkout. The separate ZIP was `sportsmole_raw_pages.zip`. The private inventory
records full source paths, fingerprints, and the hash of the ordered HTML ID and
file hash list. All 44,948 pages parsed, comprising 43,974 football and 974
tennis previews. Each of the three sidecars had the same 44,948 unique IDs as the
HTML. Filenames, manifest and sitemap URLs, and HTML canonical IDs and URLs
agreed. There were zero missing pages, duplicate IDs, or byte-identical HTML
files. Manifest statuses were 44,943 `saved` and five `200`. All timestamps
were valid and offset-aware, from 16 November 2026 20:26:00 UTC to 22 November
2026 03:25:28 UTC.

All 44,948 extracted HTML files matched their ZIP directory CRC and size, and
the four archive sidecars matched the ZIP bytes. The computed ZIP SHA-256 is
`6ce2639254afbfd575a390464cbee1e7bc35ed48591487e926cec2b0537c1f36`. Only the
supplied eight-character prefix could be independently compared.

The historical CSV and independently regenerated CSV matched exactly in every
parsed field for 44,852 rows (43,947 football and 905 tennis). Every title,
author, publication timestamp, sport, text section, verdict and normalized text
fingerprint matched exactly across all 44,948 rows. There were zero
whitespace-only or substantive text changes. The 96 row discrepancies were in
derived fields despite identical titles and URLs or identical verdicts. Side
fields differed for 14 football and 62 tennis rows. Parsed pick fields differed
for 13 football and seven tennis rows. The archive alone cannot date or
attribute earlier differences in these derived fields.

The only discrepancy among 12,303 matched football rows is a development
article in 2223 whose unchanged verdict now yields a parsed score and pick.
The matched export already carries that same pick. The frozen models use the
matched picks, and the primary sections and source team orientation match
throughout the matched cohort. Both holdout seasons match exactly across all
parsed fields. The historical CSV, matched export, pilot archive and frozen
model specs were preserved. Phase 08 development and team-attribution
fingerprints verified.

## Content and scoreboard isolation

The audit checked the current-match panel, explicit full-time state, numeric
score fields, half-time marker and incident icons separately. The recognized
panel appeared on 43,385 football pages (12,269 of 12,303 matched), including 42,405 with an explicit
terminal state and two numeric scores, 42,975 with a half-time marker, and
40,130 with goal incident icons. The panel appeared on 33 tennis pages. The
claim that every raw page carries these elements did not reproduce. A targeted
structural check of pages without the recognized panel found no alternative
scoreboard selector in the sample. Whole-page extraction would expose results
where those panels occur.

None of the identified panels intersected the parser's title, article
paragraphs or section headings. Regression fixtures verify that the parser
retains intro, main preview, team news, head-to-head, verdict and other prose
while isolating the external scoreboard. Embedded historical form lists can
supply paragraph text to the extractor. Past fixtures, predictions and
hypothetical results are legitimate prose. Current-result language and article
updates generate review candidates, with structural evidence required for
automatic confirmation. The audit did not consult realized fixture outcomes.

| Football cohort | No evidence detected | Suspicious | Confirmed | Unverifiable content |
| --- | ---: | ---: | ---: | ---: |
| All archived football | 43,643 | 331 | 0 | 0 |
| Matched 2122 | 2,340 | 36 | 0 | 0 |
| Matched 2223 | 2,350 | 27 | 0 | 0 |
| Matched 2324 | 2,284 | 19 | 0 | 0 |
| Matched 2425 | 2,283 | 17 | 0 | 0 |
| Historical test 2526 | 2,247 | 24 | 0 | 0 |
| Historical check 2627 | 671 | 5 | 0 | 0 |

Historical and archive text produced the same flags. The private review queue
lists article IDs, flagged sections and evidence pointers. A reviewer can use
the saved article sections and fixture-team identities while hiding the
scoreboard, realized outcomes and odds. Read the flagged paragraph in context
and document why it describes a historical fixture, prediction, current
result or indeterminate event. Confirm contamination only when evidence ties
a known result to the current fixture and identifies the frozen input that
contains it. Zero confirmations is the result of the automated audit. The
prose candidates await review.

## Timestamp and article-version evidence

Original HTML and `page_dates.csv` agree at their recorded precision for all
44,948 publication and modification timestamps. Fetch times followed both.
Seven modification timestamps precede publication, including one eligible
2526 fixture in both markets. These have conflicting chronology even though
HTML and CSV agree. The archive reproduces 32,356 flags on 4 June 2025 and
3,620 on 25 November 2025 UTC. All 9,356 matched development rows carry
site-wide resave markers. A marker records a site claim about modification
time. Whether the prose changed, and which version was available at either
cutoff, remain unresolved.

The raw matched 2526 and 2627 sample totals 2,947 fixtures. Using the sidecar
timestamp and exact UTC kickoff, 874 markers follow kickoff, of which 392 are
flagged resaves. Excluding flagged markers reproduces Denis's 482 (342 test,
140 check). The test season has 1,537 of 2,271 markers before kickoff (67.7%),
so the reported approximately 55% did not reproduce for this denominator.
The check has 536 of 676 (79.3%). Early eligibility retains 1,784 and 548
because it requires publication before the Tuesday/Friday 15:00 Europe/London
odds proxy and the proxy before kickoff. Closing eligibility uses kickoff and
retains all 2,271 and 676. Across all six seasons, the single missing matched
pick excludes one otherwise available closing row. Early exclusions also
include a missing odds row and overlap across rules.

The table uses frozen **feature-eligible** IDs. Counts are mutually exclusive.
“Before cutoff” and “after” columns use corroborated non-resave markers.
“Boundary or conflict” includes one marker exactly at the early test cutoff
and the test chronology conflict. There were zero eligible publications at
or after their applicable cutoff.

| Market | Season | Eligible | Before cutoff | After early and before kickoff | After kickoff | Resave | Boundary or conflict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | 2122 | 1,880 | 0 | 0 | 0 | 1,880 | 0 |
| Early | 2223 | 1,868 | 0 | 0 | 0 | 1,868 | 0 |
| Early | 2324 | 1,792 | 0 | 0 | 0 | 1,792 | 0 |
| Early | 2425 | 1,824 | 0 | 0 | 0 | 1,824 | 0 |
| Early | 2526 | 1,784 | 920 | 279 | 262 | 321 | 2 |
| Early | 2627 | 548 | 375 | 61 | 112 | 0 | 0 |
| Closing | 2122 | 2,376 | 0 | — | 0 | 2,376 | 0 |
| Closing | 2223 | 2,376 | 0 | — | 0 | 2,376 | 0 |
| Closing | 2324 | 2,303 | 0 | — | 0 | 2,303 | 0 |
| Closing | 2425 | 2,300 | 0 | — | 0 | 2,300 | 0 |
| Closing | 2526 | 2,271 | 1,536 | — | 342 | 392 | 1 |
| Closing | 2627 | 676 | 536 | — | 140 | 0 | 0 |

## Proposed cohorts and frozen validation

Preserve the primary eligible sample. A screens confirmed contamination. A+B
screens A and corroborated non-resave post-cutoff markers. A+C screens A and
missing, unverifiable or conflicting metadata. A+B+C combines those rules.
Resaves remain a distinct uncertainty stratum. A, B, C and the resave stratum
have zero overlap in the eligible sample. All 7,364 early and 9,355 closing
development rows remain under each proposed screen. Automated review flagged
76 of those early and 99 closing development rows for prose review. A separate
clean-training procedure is specified in the evaluation protocol if review
later confirms a development issue. Test-cohort screening uses the originally
fitted training sample.

| Market and season | Original / A | A+B remaining | A+C remaining | A+B+C remaining |
| --- | ---: | ---: | ---: | ---: |
| Early 2526 | 1,784 | 1,243 | 1,783 | 1,242 |
| Early 2627 | 548 | 375 | 548 | 375 |
| Closing 2526 | 2,271 | 1,929 | 2,270 | 1,928 |
| Closing 2627 | 676 | 536 | 676 | 536 |

The runner accepted all 24,606 market/article records. There were zero missing
audit rows among the 9,696 early and 12,302 closing feature-eligible IDs. Among
eligible rows, the potential-modification flag is unknown for early
development/test/check counts of 7,364/323/0 and closing counts of
9,355/393/0. The confirmed-contamination flag is unknown for 66/17/2 early
and 87/22/3 closing rows with unresolved relevant prose flags. The
timestamp-conflict flag has no unknowns and is affirmative for one test fixture
in each market. Across the full audit table, including ineligible rows,
potential modification is unknown for 9,772 early and 9,749 closing records
and contamination for 112 per market.

The original 192-sentence attribution sample exists and all IDs match the
private Phase 06A source records. It contains zero human labels. The
reproduction guide describes blinded annotation and reporting classwise
precision, recall, F1 and a confusion matrix within the stratified sample.

The final archive pass took 223.2 seconds with 12 workers. Audit-table
generation and frozen planning together took about 16 seconds. All 264 tests
passed. Phase 08 reports an unapproved integrity policy and unevaluated
holdout outcomes.

## Phase 09C disposition and proposed cohorts

Review traced all 20 outstanding eligible passages to historical fixtures
or records. It found no evidence of outcome contamination in those
17 development and three test articles. There were zero confirmed cases
and zero unresolved eligible cases. The strongest apparent current-result
claim referred to a completed reverse fixture, with its date corroborated
by prior fixture metadata. Four earlier flags confined to diagnostic
sections remain ambiguous outside the frozen inputs. The optional
24-sentence attribution spot-check stays separate from approval readiness.

All 20 archive hashes and canonical article identities matched the baseline
audit. Reparsing each page matched the historical flagged section exactly.
The parser at the reviewed commit and the current parser returned identical
records on each page. The audit used prior fixture dates and opponents
as corroboration for seven cases. It did not use realized holdout results.
Decision evidence remains local and separate from human annotations.

| Market | Development original / A+B+C | Test original / A+B+C | Check original / A+B+C |
| --- | ---: | ---: | ---: |
| Early | 7,364 / 7,364 | 1,784 / 1,242 | 548 / 375 |
| Closing | 9,355 / 9,355 | 2,271 / 1,928 | 676 / 536 |

No confirmed contamination activates a primary-cohort correction or a
clean-training replay. A+B+C remains the proposed sensitivity, with
site-wide resaves tracked separately. The [aggregate JSON](summary.json)
records original and screened cohort fingerprints per market and season
alongside the reviewed audit hash. The existing runner verified the
development and attribution fingerprints and accepted the reviewed schema.
All 284 tests passed. No holdout was scored.

The draft is `proposed`. Before scoring, the researcher must separately
approve the exact freeze, inputs, audit hash, and rules. See the
[evaluation protocol](../final/evaluation_protocol.md) and
[review guide](../../../docs/advanced_human_review.md).
