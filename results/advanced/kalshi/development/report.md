# Phase 10 development replay and historical coverage

The figures below use three expanding bookmaker-closing validation folds in seasons 2022/23–2024/25. The same 6,979 validation fixtures enter every completed comparison. These development results include the selection of the classical NLP penalty. Historical outcomes are pending separate approval.

## Pooled validation log loss

| Model | Fixtures | Log loss |
| --- | ---: | ---: |
| Denis_market | 6979 | 0.97956212 |
| Denis_picks | 6979 | 0.98036463 |
| Denis_text_without_tone | 6979 | 0.98144601 |
| F0 | 6979 | 0.97944798 |
| F1 | 6979 | 0.97934801 |
| F2 | 6979 | 0.97946718 |
| F3 | 6979 | 0.97946817 |
| M1 | 6979 | 0.97954012 |
| M4 | 6979 | 0.97934834 |
| M4_phase04 | 6979 | 0.97934886 |
| M5 | 6979 | 0.97946751 |
| M5_phase04 | 6979 | 0.97956378 |
| M6 | 6979 | 0.97933970 |
| M7 | 6979 | 0.97945655 |
| blend_A | 6979 | 0.97944798 |
| blend_B | 6979 | 0.97944798 |
| blend_C | 6979 | 0.97944798 |
| blend_D | 6979 | 0.97944798 |
| blend_E | 6979 | 0.97944798 |
| cat_A | 6979 | 0.98211413 |
| cat_B | 6979 | 0.98211158 |
| cat_C | 6979 | 0.98483788 |
| cat_D | 6979 | 0.98629964 |
| cat_E | 6979 | 0.98531268 |
| classical_0.01 | 6979 | 0.98039552 |
| classical_0.1 | 6979 | 0.98008933 |
| classical_1.0 | 6979 | 0.97959808 |
| classical_10.0 | 6979 | 0.97948096 |
| linear_history_picks_author | 6979 | 0.97965510 |
| linear_picks_author | 6979 | 0.97949511 |
| market_history | 6979 | 0.97951366 |
| market_history_picks | 6979 | 0.97963724 |
| market_history_picks_team_text | 6979 | 0.97963815 |
| market_picks_team_minilm | 6979 | 0.97947196 |

F1 minus F0 was -0.00009996. F2 minus F1 was +0.00011917. F3 minus F2 was +0.00000099.
The selected classical block penalty was 10. The resulting residual's change relative to F2 was +0.00001378. All five selected CatBoost blends reproduce raw bookmaker probabilities because their frozen weights are zero. The unblended models all had higher loss than F0 on these folds.

The full Denis text model requires the missing local Harvard IV dictionary. The listed partial model uses audited sections, fixed fixture names, absence and hedging terms, and chronological Naive Bayes. The processed export was used for feature coverage and pick alignment. Its whole-corpus aliases and season-excluding cross-fit scores were excluded from prediction.

## Historical pre-outcome coverage

| Season | Matched bookmaker fixtures | Original common cohort | A+B+C | Quotes within 15 min | Both screens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025/26 | 2271 | 2130 | 1804 | 1181 | 976 |
| 2026/27 | 676 | 676 | 536 | 345 | 245 |

The minimum kickoff rule moved the cutoff earlier for 13 eligible 2025/26 fixtures. It produced no extra A+B+C exclusions in this cohort. In 2025/26, 139 fixtures lacked a Kalshi link and two failed the bid–ask spread cap. Retrospective outcome agreement in the original linkage may affect sample selection. Individual Kalshi candles, bookmaker capture times, and contemporaneous article versions remain unverified.

Use the separately prepared, hash-bound approval drafts and the commands in the local protocol to execute the historical comparisons after approval.
