# Historical bookmaker and Kalshi comparative evaluation

**Advanced ML did not show a reliable reduction in log loss beyond market probabilities.** Adding team-aware TF-IDF to expert picks produced changes of only a few millionths. Raw Kalshi had lower log loss than closing bookmaker odds on the 2026/27 common sample. The advantage was less certain when restricting to fresh quotes and fourteen-day blocks.

Phase 08 scored F0–F3 and refit the three residual models separately for each bookmaker market. Phase 10 fit each learned model once on 9,355 bookmaker closing development fixtures and substituted Kalshi probabilities only at inference. Both phases use retrospective historical seasons. The 2026/27 common sample ends on 8 November 2026 UTC.

## Phase 08 bookmaker results

Each cell gives log loss / multiclass Brier score / accuracy. Each market uses its own original cohort.

| Market | Model | 2025/26 | 2026/27 |
| --- | --- | ---: | ---: |
| Early | F0 | 0.984984 / 0.587733 / 52.63% | 0.989172 / 0.589778 / 52.19% |
| Early | F1 | 0.984611 / 0.587575 / 52.52% | 0.988843 / 0.589588 / 52.37% |
| Early | F2 | 0.984943 / 0.587732 / 52.30% | 0.988905 / 0.589620 / 52.55% |
| Early | F3 | 0.984947 / 0.587734 / 52.30% | 0.988897 / 0.589616 / 52.55% |
| Closing | F0 | 0.994610 / 0.594462 / 51.56% | 0.968693 / 0.575381 / 54.88% |
| Closing | F1 | 0.994096 / 0.594343 / 51.48% | 0.967583 / 0.574770 / 54.73% |
| Closing | F2 | 0.994344 / 0.594404 / 51.61% | 0.968289 / 0.575202 / 54.88% |
| Closing | F3 | 0.994343 / 0.594403 / 51.61% | 0.968284 / 0.575198 / 54.88% |

Early original cohorts were 1,784 and 548, with A+B+C retaining 1,242 and 375. Closing original cohorts were 2,271 and 676, with A+B+C retaining 1,928 and 536. All original-cohort F3 minus F2 intervals cover zero at both block lengths. The Phase 08 manifest records the full eligibility and exclusion counts. [Phase 08 manifest](../final/evaluation/metadata.json)

## Phase 10 scores on common fixtures

Each cell gives log loss / multiclass Brier score / accuracy. All available variants use the exact same 2,130 fixtures in 2025/26 and 676 in 2026/27, for both market inputs.

| Model | 2025/26 bookmaker | 2025/26 Kalshi | 2026/27 bookmaker | 2026/27 Kalshi |
| --- | ---: | ---: | ---: | ---: |
| F0 raw market | 0.988215 / 0.589920 / 52.39% | 0.987410 / 0.589542 / 52.35% | 0.968693 / 0.575381 / 54.88% | 0.965504 / 0.573700 / 54.73% |
| F1 market residual | 0.987594 / 0.589730 / 52.30% | 0.987538 / 0.589775 / 52.58% | 0.967583 / 0.574770 / 54.73% | 0.965043 / 0.573497 / 54.44% |
| F2 + expert picks | 0.987916 / 0.589847 / 52.44% | 0.987420 / 0.589646 / 52.49% | 0.968289 / 0.575202 / 54.88% | 0.965365 / 0.573694 / 54.73% |
| F3 + side TF-IDF | 0.987915 / 0.589846 / 52.44% | 0.987419 / 0.589645 / 52.49% | 0.968284 / 0.575198 / 54.88% | 0.965360 / 0.573691 / 54.73% |
| Denis market logit | 0.987619 / 0.589786 / 52.25% | 0.987820 / 0.589953 / 52.72% | 0.967820 / 0.574972 / 54.59% | 0.965256 / 0.573674 / 54.59% |
| Denis market + picks | 0.987409 / 0.589556 / 52.25% | 0.987639 / 0.589737 / 52.49% | 0.968773 / 0.575539 / 54.59% | 0.965988 / 0.574119 / 54.59% |
| Denis-style chronology-safe text, without tone | 0.987057 / 0.589395 / 52.44% | 0.987303 / 0.589600 / 52.58% | 0.968329 / 0.575223 / 54.29% | 0.965627 / 0.573853 / 54.14% |

In 2025/26, the partial Denis-style text variant scored below F3 on both markets. In 2026/27, F3 scored below that variant on both markets, while Denis's market-only logit also scored below Kalshi F3. The predeclared Denis text-minus-picks contrasts are reported below. The full output includes 31 scored variants per market. [Full model comparison](evaluation/report.md)

## Paired comparisons and robustness

Entries are mean paired log-loss difference [95% interval] using 3,000 seven-day fixture-date block replicates. A negative value favors the first model. The two TF-IDF rows are expressed in millionths of log loss.

| Original cohort comparison | 2025/26 | 2026/27 |
| --- | ---: | ---: |
| Kalshi F3 minus F2 (×10⁻⁶) | -1.27 [-7.25, +4.98] | -5.22 [-12.83, +3.40] |
| Bookmaker F3 minus F2 (×10⁻⁶) | -1.59 [-7.58, +4.63] | -5.40 [-12.94, +3.00] |
| Raw Kalshi minus raw bookmaker | -0.000805 [-0.002089, +0.000562] | -0.003189 [-0.005249, -0.001233] |
| Bookmaker residual minus raw | -0.000620 [-0.001938, +0.000697] | -0.001110 [-0.002396, +0.000238] |
| Kalshi residual minus raw | +0.000128 [-0.001274, +0.001517] | -0.000461 [-0.001826, +0.001018] |
| Bookmaker increment from picks | +0.000322 [-0.000342, +0.000986] | +0.000706 [-0.000173, +0.001457] |
| Kalshi increment from picks | -0.000118 [-0.000833, +0.000601] | +0.000322 [-0.000619, +0.001133] |
| Bookmaker partial Denis text minus picks | -0.000352 [-0.001222, +0.000434] | -0.000444 [-0.001672, +0.000527] |
| Kalshi partial Denis text minus picks | -0.000336 [-0.001217, +0.000459] | -0.000360 [-0.001545, +0.000598] |

The 2025/26 Kalshi TF-IDF contrast had one sensitivity interval narrowly below zero on the jointly screened 976-fixture sample with fourteen-day blocks. The corresponding seven-day interval includes zero. For 2026/27 raw Kalshi minus bookmaker, the full and A+B+C intervals exclude zero at both block lengths, while both 15-minute variants include zero with fourteen-day blocks. The 2025/26 raw-market intervals include zero under all screens. [All robustness estimates](evaluation/robustness.csv)

| Season | Original | A+B+C | Quotes within 15 min | Both screens | Excluded from common cohort |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25/26 | 2130 | 1804 | 1181 | 976 | 141 |
| 26/27 | 676 | 536 | 345 | 245 | 0 |

## Extended models and calibration

- No exploratory comparison passed the prespecified Holm correction at 5% in either season. Team and author histories, classical features, global and team-aware TF-IDF, and frozen MiniLM produced small changes with mixed or uncertain incremental value. All unblended CatBoost models had higher log loss than raw market probabilities on both markets and in both seasons. The frozen blend weights were zero, so the five blends reproduced the raw forecasts.
- The weighted absolute gap across occupied home, draw and away calibration bins decreased for F3 relative to F0 in 2025/26, from 1.30 to 1.09 percentage points for bookmaker estimates and from 1.14 to 0.90 for Kalshi. In 2026/27 it increased from 2.35 to 2.40 points for bookmaker estimates and from 2.31 to 2.56 for Kalshi. These bin summaries are descriptive. [Reliability diagrams](evaluation/calibration.pdf) [Calibration bins](evaluation/calibration.csv)
- Retrospective outcome agreement in market linkage can affect sample selection. Exact bookmaker capture times, individual Kalshi candle timestamps, and historical article versions remain unverified. Team and author state used development outcomes only, so historical form can be stale. The original group-gated Kalshi reaction analyses remain pending separate group agreement.

## Restoring Harvard IV

The local search covered the project, adjacent copies, user folders, and relevant ZIP inventories. The project expects the original tab-delimited General Inquirer file at `data/raw/dictionaries/inqtabs.txt`. Save the exact file from the [project-pinned Harvard source](https://inquirer.sites.fas.harvard.edu/inqtabs.txt) or obtain the original research copy and record its SHA-256. The parser needs the `Entry`, `Positiv`, and `Negativ` columns.

```powershell
New-Item -ItemType Directory -Force data/raw/dictionaries
Get-FileHash data/raw/dictionaries/inqtabs.txt -Algorithm SHA256
.\.venv\Scripts\python.exe -c "from pvb.sentiment import word_lists; p,n=word_lists(); print(len(p),len(n)); assert p and n"
```

Changing the dictionary would change the approved input fingerprint. Any follow-on historical run requires a new hash-bound protocol. Even with the dictionary, the chronology-safe text specification differs from Denis's original whole-corpus aliases and season-excluding Naive Bayes.

Raw market probabilities remain the simplest reference supported by both seasons. The retrospective comparisons do not support replacing them with a more complex deployment model.
