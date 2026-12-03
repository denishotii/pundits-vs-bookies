# Historical bookmaker-to-Kalshi transfer

All variants use the same scored fixtures within each season. The models were fitted to 2021/22–2024/25 bookmaker closing inputs, then transferred to Kalshi at inference. Both evaluation seasons are retrospective.

## Model comparison

| Season | Market | Model | Matches | Log loss | Brier | Accuracy |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 2025/26 | bookmaker | F0 | 2130 | 0.988215 | 0.589920 | 52.394% |
| 2025/26 | bookmaker | M1 | 2130 | 0.987625 | 0.589770 | 52.254% |
| 2025/26 | bookmaker | F1 | 2130 | 0.987594 | 0.589730 | 52.300% |
| 2025/26 | bookmaker | F2 | 2130 | 0.987916 | 0.589847 | 52.441% |
| 2025/26 | bookmaker | F3 | 2130 | 0.987915 | 0.589846 | 52.441% |
| 2025/26 | bookmaker | M4_phase04 | 2130 | 0.987586 | 0.589725 | 52.300% |
| 2025/26 | bookmaker | M5_phase04 | 2130 | 0.987522 | 0.589675 | 52.535% |
| 2025/26 | bookmaker | M4 | 2130 | 0.987591 | 0.589728 | 52.300% |
| 2025/26 | bookmaker | M5 | 2130 | 0.987913 | 0.589845 | 52.441% |
| 2025/26 | bookmaker | M6 | 2130 | 0.987650 | 0.589762 | 52.347% |
| 2025/26 | bookmaker | M7 | 2130 | 0.987965 | 0.589876 | 52.441% |
| 2025/26 | bookmaker | market_picks_team_minilm | 2130 | 0.987913 | 0.589843 | 52.488% |
| 2025/26 | bookmaker | market_history | 2130 | 0.987497 | 0.589662 | 52.394% |
| 2025/26 | bookmaker | market_history_picks | 2130 | 0.987799 | 0.589752 | 52.394% |
| 2025/26 | bookmaker | market_history_picks_team_text | 2130 | 0.987798 | 0.589751 | 52.394% |
| 2025/26 | bookmaker | linear_picks_author | 2130 | 0.987870 | 0.589812 | 52.488% |
| 2025/26 | bookmaker | linear_history_picks_author | 2130 | 0.987751 | 0.589715 | 52.394% |
| 2025/26 | bookmaker | classical_nlp | 2130 | 0.987897 | 0.589837 | 52.441% |
| 2025/26 | bookmaker | Denis_market | 2130 | 0.987619 | 0.589786 | 52.254% |
| 2025/26 | bookmaker | Denis_picks | 2130 | 0.987409 | 0.589556 | 52.254% |
| 2025/26 | bookmaker | Denis_text_without_tone | 2130 | 0.987057 | 0.589395 | 52.441% |
| 2025/26 | bookmaker | cat_A | 2130 | 0.989091 | 0.590449 | 52.488% |
| 2025/26 | bookmaker | blend_A | 2130 | 0.988215 | 0.589920 | 52.394% |
| 2025/26 | bookmaker | cat_B | 2130 | 0.989170 | 0.590477 | 52.441% |
| 2025/26 | bookmaker | blend_B | 2130 | 0.988215 | 0.589920 | 52.394% |
| 2025/26 | bookmaker | cat_C | 2130 | 0.989410 | 0.590348 | 52.488% |
| 2025/26 | bookmaker | blend_C | 2130 | 0.988215 | 0.589920 | 52.394% |
| 2025/26 | bookmaker | cat_D | 2130 | 0.989456 | 0.590269 | 52.441% |
| 2025/26 | bookmaker | blend_D | 2130 | 0.988215 | 0.589920 | 52.394% |
| 2025/26 | bookmaker | cat_E | 2130 | 0.990225 | 0.590624 | 52.254% |
| 2025/26 | bookmaker | blend_E | 2130 | 0.988215 | 0.589920 | 52.394% |
| 2025/26 | kalshi | F0 | 2130 | 0.987410 | 0.589542 | 52.347% |
| 2025/26 | kalshi | M1 | 2130 | 0.987780 | 0.589916 | 52.582% |
| 2025/26 | kalshi | F1 | 2130 | 0.987538 | 0.589775 | 52.582% |
| 2025/26 | kalshi | F2 | 2130 | 0.987420 | 0.589646 | 52.488% |
| 2025/26 | kalshi | F3 | 2130 | 0.987419 | 0.589645 | 52.488% |
| 2025/26 | kalshi | M4_phase04 | 2130 | 0.987530 | 0.589770 | 52.582% |
| 2025/26 | kalshi | M5_phase04 | 2130 | 0.987450 | 0.589707 | 52.582% |
| 2025/26 | kalshi | M4 | 2130 | 0.987535 | 0.589773 | 52.582% |
| 2025/26 | kalshi | M5 | 2130 | 0.987417 | 0.589644 | 52.488% |
| 2025/26 | kalshi | M6 | 2130 | 0.987604 | 0.589815 | 52.629% |
| 2025/26 | kalshi | M7 | 2130 | 0.987479 | 0.589682 | 52.582% |
| 2025/26 | kalshi | market_picks_team_minilm | 2130 | 0.987418 | 0.589643 | 52.488% |
| 2025/26 | kalshi | market_history | 2130 | 0.987487 | 0.589740 | 52.723% |
| 2025/26 | kalshi | market_history_picks | 2130 | 0.987351 | 0.589584 | 52.582% |
| 2025/26 | kalshi | market_history_picks_team_text | 2130 | 0.987350 | 0.589583 | 52.582% |
| 2025/26 | kalshi | linear_picks_author | 2130 | 0.987373 | 0.589613 | 52.488% |
| 2025/26 | kalshi | linear_history_picks_author | 2130 | 0.987302 | 0.589549 | 52.582% |
| 2025/26 | kalshi | classical_nlp | 2130 | 0.987403 | 0.589637 | 52.488% |
| 2025/26 | kalshi | Denis_market | 2130 | 0.987820 | 0.589953 | 52.723% |
| 2025/26 | kalshi | Denis_picks | 2130 | 0.987639 | 0.589737 | 52.488% |
| 2025/26 | kalshi | Denis_text_without_tone | 2130 | 0.987303 | 0.589600 | 52.582% |
| 2025/26 | kalshi | cat_A | 2130 | 0.989089 | 0.590483 | 52.441% |
| 2025/26 | kalshi | blend_A | 2130 | 0.987410 | 0.589542 | 52.347% |
| 2025/26 | kalshi | cat_B | 2130 | 0.988892 | 0.590397 | 52.535% |
| 2025/26 | kalshi | blend_B | 2130 | 0.987410 | 0.589542 | 52.347% |
| 2025/26 | kalshi | cat_C | 2130 | 0.989220 | 0.590255 | 52.254% |
| 2025/26 | kalshi | blend_C | 2130 | 0.987410 | 0.589542 | 52.347% |
| 2025/26 | kalshi | cat_D | 2130 | 0.989155 | 0.590147 | 52.300% |
| 2025/26 | kalshi | blend_D | 2130 | 0.987410 | 0.589542 | 52.347% |
| 2025/26 | kalshi | cat_E | 2130 | 0.989866 | 0.590479 | 52.254% |
| 2025/26 | kalshi | blend_E | 2130 | 0.987410 | 0.589542 | 52.347% |
| 2026/27 | bookmaker | F0 | 676 | 0.968693 | 0.575381 | 54.882% |
| 2026/27 | bookmaker | M1 | 676 | 0.967798 | 0.574934 | 54.586% |
| 2026/27 | bookmaker | F1 | 676 | 0.967583 | 0.574770 | 54.734% |
| 2026/27 | bookmaker | F2 | 676 | 0.968289 | 0.575202 | 54.882% |
| 2026/27 | bookmaker | F3 | 676 | 0.968284 | 0.575198 | 54.882% |
| 2026/27 | bookmaker | M4_phase04 | 676 | 0.967592 | 0.574777 | 54.734% |
| 2026/27 | bookmaker | M5_phase04 | 676 | 0.968123 | 0.575134 | 54.438% |
| 2026/27 | bookmaker | M4 | 676 | 0.967587 | 0.574773 | 54.734% |
| 2026/27 | bookmaker | M5 | 676 | 0.968293 | 0.575205 | 54.882% |
| 2026/27 | bookmaker | M6 | 676 | 0.967764 | 0.574894 | 54.734% |
| 2026/27 | bookmaker | M7 | 676 | 0.968472 | 0.575328 | 54.734% |
| 2026/27 | bookmaker | market_picks_team_minilm | 676 | 0.968288 | 0.575201 | 54.882% |
| 2026/27 | bookmaker | market_history | 676 | 0.967340 | 0.574634 | 55.030% |
| 2026/27 | bookmaker | market_history_picks | 676 | 0.967911 | 0.574966 | 54.734% |
| 2026/27 | bookmaker | market_history_picks_team_text | 676 | 0.967906 | 0.574963 | 54.734% |
| 2026/27 | bookmaker | linear_picks_author | 676 | 0.968355 | 0.575247 | 54.882% |
| 2026/27 | bookmaker | linear_history_picks_author | 676 | 0.967975 | 0.575010 | 54.734% |
| 2026/27 | bookmaker | classical_nlp | 676 | 0.968266 | 0.575185 | 54.882% |
| 2026/27 | bookmaker | Denis_market | 676 | 0.967820 | 0.574972 | 54.586% |
| 2026/27 | bookmaker | Denis_picks | 676 | 0.968773 | 0.575539 | 54.586% |
| 2026/27 | bookmaker | Denis_text_without_tone | 676 | 0.968329 | 0.575223 | 54.290% |
| 2026/27 | bookmaker | cat_A | 676 | 0.969171 | 0.575058 | 54.586% |
| 2026/27 | bookmaker | blend_A | 676 | 0.968693 | 0.575381 | 54.882% |
| 2026/27 | bookmaker | cat_B | 676 | 0.969340 | 0.575143 | 54.734% |
| 2026/27 | bookmaker | blend_B | 676 | 0.968693 | 0.575381 | 54.882% |
| 2026/27 | bookmaker | cat_C | 676 | 0.970814 | 0.575741 | 54.734% |
| 2026/27 | bookmaker | blend_C | 676 | 0.968693 | 0.575381 | 54.882% |
| 2026/27 | bookmaker | cat_D | 676 | 0.970969 | 0.575949 | 54.586% |
| 2026/27 | bookmaker | blend_D | 676 | 0.968693 | 0.575381 | 54.882% |
| 2026/27 | bookmaker | cat_E | 676 | 0.973211 | 0.577345 | 54.438% |
| 2026/27 | bookmaker | blend_E | 676 | 0.968693 | 0.575381 | 54.882% |
| 2026/27 | kalshi | F0 | 676 | 0.965504 | 0.573700 | 54.734% |
| 2026/27 | kalshi | M1 | 676 | 0.965219 | 0.573627 | 54.438% |
| 2026/27 | kalshi | F1 | 676 | 0.965043 | 0.573497 | 54.438% |
| 2026/27 | kalshi | F2 | 676 | 0.965365 | 0.573694 | 54.734% |
| 2026/27 | kalshi | F3 | 676 | 0.965360 | 0.573691 | 54.734% |
| 2026/27 | kalshi | M4_phase04 | 676 | 0.965053 | 0.573504 | 54.438% |
| 2026/27 | kalshi | M5_phase04 | 676 | 0.965502 | 0.573815 | 54.290% |
| 2026/27 | kalshi | M4 | 676 | 0.965047 | 0.573500 | 54.438% |
| 2026/27 | kalshi | M5 | 676 | 0.965369 | 0.573697 | 54.734% |
| 2026/27 | kalshi | M6 | 676 | 0.965231 | 0.573621 | 54.438% |
| 2026/27 | kalshi | M7 | 676 | 0.965555 | 0.573821 | 54.734% |
| 2026/27 | kalshi | market_picks_team_minilm | 676 | 0.965365 | 0.573694 | 54.734% |
| 2026/27 | kalshi | market_history | 676 | 0.964859 | 0.573412 | 54.734% |
| 2026/27 | kalshi | market_history_picks | 676 | 0.965047 | 0.573512 | 54.734% |
| 2026/27 | kalshi | market_history_picks_team_text | 676 | 0.965042 | 0.573509 | 54.734% |
| 2026/27 | kalshi | linear_picks_author | 676 | 0.965427 | 0.573740 | 54.734% |
| 2026/27 | kalshi | linear_history_picks_author | 676 | 0.965108 | 0.573557 | 54.734% |
| 2026/27 | kalshi | classical_nlp | 676 | 0.965345 | 0.573680 | 54.734% |
| 2026/27 | kalshi | Denis_market | 676 | 0.965256 | 0.573674 | 54.586% |
| 2026/27 | kalshi | Denis_picks | 676 | 0.965988 | 0.574119 | 54.586% |
| 2026/27 | kalshi | Denis_text_without_tone | 676 | 0.965627 | 0.573853 | 54.142% |
| 2026/27 | kalshi | cat_A | 676 | 0.966796 | 0.573535 | 54.734% |
| 2026/27 | kalshi | blend_A | 676 | 0.965504 | 0.573700 | 54.734% |
| 2026/27 | kalshi | cat_B | 676 | 0.966823 | 0.573655 | 54.586% |
| 2026/27 | kalshi | blend_B | 676 | 0.965504 | 0.573700 | 54.734% |
| 2026/27 | kalshi | cat_C | 676 | 0.968601 | 0.574372 | 54.882% |
| 2026/27 | kalshi | blend_C | 676 | 0.965504 | 0.573700 | 54.734% |
| 2026/27 | kalshi | cat_D | 676 | 0.968509 | 0.574328 | 54.586% |
| 2026/27 | kalshi | blend_D | 676 | 0.965504 | 0.573700 | 54.734% |
| 2026/27 | kalshi | cat_E | 676 | 0.970853 | 0.575814 | 54.438% |
| 2026/27 | kalshi | blend_E | 676 | 0.965504 | 0.573700 | 54.734% |

## Planned contrasts

Negative differences favor the first model. A primary 95% interval spanning zero is inconclusive. Other contrasts should be read with their multiplicity and prespecified robustness analyses in mind.

| Season | Contrast | Difference | 95% block interval |
| --- | --- | ---: | ---: |
| 2526 | bookmaker/F3 - bookmaker/F2 | -0.000002 | [-0.000008, +0.000005] |
| 2526 | bookmaker/F2 - bookmaker/F1 | +0.000322 | [-0.000342, +0.000986] |
| 2526 | bookmaker/F1 - bookmaker/F0 | -0.000620 | [-0.001938, +0.000697] |
| 2526 | bookmaker/F3 - bookmaker/F0 | -0.000300 | [-0.000994, +0.000400] |
| 2526 | kalshi/F3 - kalshi/F2 | -0.000001 | [-0.000007, +0.000005] |
| 2526 | kalshi/F2 - kalshi/F1 | -0.000118 | [-0.000833, +0.000601] |
| 2526 | kalshi/F1 - kalshi/F0 | +0.000128 | [-0.001274, +0.001517] |
| 2526 | kalshi/F3 - kalshi/F0 | +0.000009 | [-0.000710, +0.000722] |
| 2526 | kalshi/F0 - bookmaker/F0 | -0.000805 | [-0.002089, +0.000562] |
| 2526 | kalshi/F1 - bookmaker/F1 | -0.000056 | [-0.001444, +0.001447] |
| 2526 | kalshi/F2 - bookmaker/F2 | -0.000496 | [-0.001812, +0.000917] |
| 2526 | kalshi/F3 - bookmaker/F3 | -0.000495 | [-0.001812, +0.000918] |
| 2627 | bookmaker/F3 - bookmaker/F2 | -0.000005 | [-0.000013, +0.000003] |
| 2627 | bookmaker/F2 - bookmaker/F1 | +0.000706 | [-0.000173, +0.001457] |
| 2627 | bookmaker/F1 - bookmaker/F0 | -0.001110 | [-0.002396, +0.000238] |
| 2627 | bookmaker/F3 - bookmaker/F0 | -0.000409 | [-0.001047, +0.000228] |
| 2627 | kalshi/F3 - kalshi/F2 | -0.000005 | [-0.000013, +0.000003] |
| 2627 | kalshi/F2 - kalshi/F1 | +0.000322 | [-0.000619, +0.001133] |
| 2627 | kalshi/F1 - kalshi/F0 | -0.000461 | [-0.001826, +0.001018] |
| 2627 | kalshi/F3 - kalshi/F0 | -0.000144 | [-0.000801, +0.000525] |
| 2627 | kalshi/F0 - bookmaker/F0 | -0.003189 | [-0.005249, -0.001233] |
| 2627 | kalshi/F1 - bookmaker/F1 | -0.002540 | [-0.004719, -0.000451] |
| 2627 | kalshi/F2 - bookmaker/F2 | -0.002924 | [-0.005023, -0.000925] |
| 2627 | kalshi/F3 - bookmaker/F3 | -0.002924 | [-0.005023, -0.000924] |

## Primary hypothesis and robustness

- 2526, integrity_screened, F3 minus F2 -0.000002. Seven-day interval [-0.000009, +0.000004]. Fourteen-day interval [-0.000008, +0.000004]. Both block lengths do not establish a common directional result.
- 2526, ko_15m, F3 minus F2 -0.000006. Seven-day interval [-0.000014, +0.000002]. Fourteen-day interval [-0.000015, +0.000002]. Both block lengths do not establish a common directional result.
- 2526, ko_15m_integrity_screened, F3 minus F2 -0.000009. Seven-day interval [-0.000017, +0.000000]. Fourteen-day interval [-0.000016, -0.000000]. Both block lengths do not establish a common directional result.
- 2526, original, F3 minus F2 -0.000001. Seven-day interval [-0.000007, +0.000005]. Fourteen-day interval [-0.000007, +0.000005]. Both block lengths do not establish a common directional result.
- 2627, integrity_screened, F3 minus F2 -0.000006. Seven-day interval [-0.000017, +0.000004]. Fourteen-day interval [-0.000016, +0.000003]. Both block lengths do not establish a common directional result.
- 2627, ko_15m, F3 minus F2 -0.000000. Seven-day interval [-0.000015, +0.000015]. Fourteen-day interval [-0.000010, +0.000017]. Both block lengths do not establish a common directional result.
- 2627, ko_15m_integrity_screened, F3 minus F2 -0.000002. Seven-day interval [-0.000022, +0.000016]. Fourteen-day interval [-0.000015, +0.000020]. Both block lengths do not establish a common directional result.
- 2627, original, F3 minus F2 -0.000005. Seven-day interval [-0.000013, +0.000003]. Fourteen-day interval [-0.000010, +0.000002]. Both block lengths do not establish a common directional result.

## Extended models

The Holm-adjusted results below are exploratory. Each family uses its prespecified reference.

| Season | Contrast | Difference | Approximate Holm p |
| --- | --- | ---: | ---: |
| 2526 | bookmaker/M1 - bookmaker/F0 | -0.000590 | 1.0000 |
| 2526 | bookmaker/M4_phase04 - bookmaker/F1 | -0.000009 | 1.0000 |
| 2526 | bookmaker/M5_phase04 - bookmaker/F2 | -0.000394 | 1.0000 |
| 2526 | bookmaker/M4 - bookmaker/F1 | -0.000003 | 1.0000 |
| 2526 | bookmaker/M5 - bookmaker/F2 | -0.000004 | 1.0000 |
| 2526 | bookmaker/M6 - bookmaker/F1 | +0.000055 | 1.0000 |
| 2526 | bookmaker/M7 - bookmaker/F2 | +0.000049 | 1.0000 |
| 2526 | bookmaker/market_picks_team_minilm - bookmaker/F2 | -0.000003 | 1.0000 |
| 2526 | bookmaker/market_history - bookmaker/F1 | -0.000097 | 1.0000 |
| 2526 | bookmaker/market_history_picks - bookmaker/F2 | -0.000117 | 1.0000 |
| 2526 | bookmaker/market_history_picks_team_text - bookmaker/market_history_picks | -0.000001 | 1.0000 |
| 2526 | bookmaker/linear_picks_author - bookmaker/F2 | -0.000046 | 1.0000 |
| 2526 | bookmaker/linear_history_picks_author - bookmaker/market_history_picks | -0.000049 | 1.0000 |
| 2526 | bookmaker/classical_nlp - bookmaker/F2 | -0.000019 | 1.0000 |
| 2526 | bookmaker/Denis_market - bookmaker/F0 | -0.000596 | 1.0000 |
| 2526 | bookmaker/Denis_picks - bookmaker/Denis_market | -0.000210 | 1.0000 |
| 2526 | bookmaker/Denis_text_without_tone - bookmaker/Denis_picks | -0.000352 | 1.0000 |
| 2526 | bookmaker/cat_A - bookmaker/F0 | +0.000876 | 1.0000 |
| 2526 | bookmaker/cat_B - bookmaker/F0 | +0.000955 | 1.0000 |
| 2526 | bookmaker/cat_C - bookmaker/F0 | +0.001195 | 1.0000 |
| 2526 | bookmaker/cat_D - bookmaker/F0 | +0.001242 | 1.0000 |
| 2526 | bookmaker/cat_E - bookmaker/F0 | +0.002010 | 1.0000 |
| 2526 | bookmaker/blend_A - bookmaker/F0 | +0.000000 | — |
| 2526 | bookmaker/blend_B - bookmaker/F0 | +0.000000 | — |
| 2526 | bookmaker/blend_C - bookmaker/F0 | +0.000000 | — |
| 2526 | bookmaker/blend_D - bookmaker/F0 | +0.000000 | — |
| 2526 | bookmaker/blend_E - bookmaker/F0 | +0.000000 | — |
| 2526 | kalshi/M1 - kalshi/F0 | +0.000370 | 1.0000 |
| 2526 | kalshi/M4_phase04 - kalshi/F1 | -0.000008 | 1.0000 |
| 2526 | kalshi/M5_phase04 - kalshi/F2 | +0.000030 | 1.0000 |
| 2526 | kalshi/M4 - kalshi/F1 | -0.000003 | 1.0000 |
| 2526 | kalshi/M5 - kalshi/F2 | -0.000003 | 1.0000 |
| 2526 | kalshi/M6 - kalshi/F1 | +0.000066 | 1.0000 |
| 2526 | kalshi/M7 - kalshi/F2 | +0.000058 | 1.0000 |
| 2526 | kalshi/market_picks_team_minilm - kalshi/F2 | -0.000003 | 1.0000 |
| 2526 | kalshi/market_history - kalshi/F1 | -0.000051 | 1.0000 |
| 2526 | kalshi/market_history_picks - kalshi/F2 | -0.000069 | 1.0000 |
| 2526 | kalshi/market_history_picks_team_text - kalshi/market_history_picks | -0.000001 | 1.0000 |
| 2526 | kalshi/linear_picks_author - kalshi/F2 | -0.000047 | 1.0000 |
| 2526 | kalshi/linear_history_picks_author - kalshi/market_history_picks | -0.000049 | 1.0000 |
| 2526 | kalshi/classical_nlp - kalshi/F2 | -0.000017 | 1.0000 |
| 2526 | kalshi/Denis_market - kalshi/F0 | +0.000410 | 1.0000 |
| 2526 | kalshi/Denis_picks - kalshi/Denis_market | -0.000181 | 1.0000 |
| 2526 | kalshi/Denis_text_without_tone - kalshi/Denis_picks | -0.000336 | 1.0000 |
| 2526 | kalshi/cat_A - kalshi/F0 | +0.001679 | 1.0000 |
| 2526 | kalshi/cat_B - kalshi/F0 | +0.001482 | 1.0000 |
| 2526 | kalshi/cat_C - kalshi/F0 | +0.001810 | 1.0000 |
| 2526 | kalshi/cat_D - kalshi/F0 | +0.001745 | 1.0000 |
| 2526 | kalshi/cat_E - kalshi/F0 | +0.002456 | 1.0000 |
| 2526 | kalshi/blend_A - kalshi/F0 | +0.000000 | — |
| 2526 | kalshi/blend_B - kalshi/F0 | +0.000000 | — |
| 2526 | kalshi/blend_C - kalshi/F0 | +0.000000 | — |
| 2526 | kalshi/blend_D - kalshi/F0 | +0.000000 | — |
| 2526 | kalshi/blend_E - kalshi/F0 | +0.000000 | — |
| 2627 | bookmaker/M1 - bookmaker/F0 | -0.000895 | 1.0000 |
| 2627 | bookmaker/M4_phase04 - bookmaker/F1 | +0.000009 | 1.0000 |
| 2627 | bookmaker/M5_phase04 - bookmaker/F2 | -0.000166 | 1.0000 |
| 2627 | bookmaker/M4 - bookmaker/F1 | +0.000004 | 1.0000 |
| 2627 | bookmaker/M5 - bookmaker/F2 | +0.000004 | 1.0000 |
| 2627 | bookmaker/M6 - bookmaker/F1 | +0.000180 | 1.0000 |
| 2627 | bookmaker/M7 - bookmaker/F2 | +0.000183 | 1.0000 |
| 2627 | bookmaker/market_picks_team_minilm - bookmaker/F2 | -0.000001 | 1.0000 |
| 2627 | bookmaker/market_history - bookmaker/F1 | -0.000243 | 1.0000 |
| 2627 | bookmaker/market_history_picks - bookmaker/F2 | -0.000378 | 1.0000 |
| 2627 | bookmaker/market_history_picks_team_text - bookmaker/market_history_picks | -0.000005 | 1.0000 |
| 2627 | bookmaker/linear_picks_author - bookmaker/F2 | +0.000066 | 1.0000 |
| 2627 | bookmaker/linear_history_picks_author - bookmaker/market_history_picks | +0.000063 | 1.0000 |
| 2627 | bookmaker/classical_nlp - bookmaker/F2 | -0.000023 | 1.0000 |
| 2627 | bookmaker/Denis_market - bookmaker/F0 | -0.000873 | 1.0000 |
| 2627 | bookmaker/Denis_picks - bookmaker/Denis_market | +0.000953 | 1.0000 |
| 2627 | bookmaker/Denis_text_without_tone - bookmaker/Denis_picks | -0.000444 | 1.0000 |
| 2627 | bookmaker/cat_A - bookmaker/F0 | +0.000479 | 1.0000 |
| 2627 | bookmaker/cat_B - bookmaker/F0 | +0.000647 | 1.0000 |
| 2627 | bookmaker/cat_C - bookmaker/F0 | +0.002121 | 1.0000 |
| 2627 | bookmaker/cat_D - bookmaker/F0 | +0.002276 | 1.0000 |
| 2627 | bookmaker/cat_E - bookmaker/F0 | +0.004518 | 1.0000 |
| 2627 | bookmaker/blend_A - bookmaker/F0 | +0.000000 | — |
| 2627 | bookmaker/blend_B - bookmaker/F0 | +0.000000 | — |
| 2627 | bookmaker/blend_C - bookmaker/F0 | +0.000000 | — |
| 2627 | bookmaker/blend_D - bookmaker/F0 | +0.000000 | — |
| 2627 | bookmaker/blend_E - bookmaker/F0 | +0.000000 | — |
| 2627 | kalshi/M1 - kalshi/F0 | -0.000284 | 1.0000 |
| 2627 | kalshi/M4_phase04 - kalshi/F1 | +0.000010 | 1.0000 |
| 2627 | kalshi/M5_phase04 - kalshi/F2 | +0.000137 | 1.0000 |
| 2627 | kalshi/M4 - kalshi/F1 | +0.000004 | 1.0000 |
| 2627 | kalshi/M5 - kalshi/F2 | +0.000004 | 1.0000 |
| 2627 | kalshi/M6 - kalshi/F1 | +0.000188 | 1.0000 |
| 2627 | kalshi/M7 - kalshi/F2 | +0.000189 | 1.0000 |
| 2627 | kalshi/market_picks_team_minilm - kalshi/F2 | -0.000001 | 1.0000 |
| 2627 | kalshi/market_history - kalshi/F1 | -0.000184 | 1.0000 |
| 2627 | kalshi/market_history_picks - kalshi/F2 | -0.000318 | 1.0000 |
| 2627 | kalshi/market_history_picks_team_text - kalshi/market_history_picks | -0.000005 | 1.0000 |
| 2627 | kalshi/linear_picks_author - kalshi/F2 | +0.000062 | 1.0000 |
| 2627 | kalshi/linear_history_picks_author - kalshi/market_history_picks | +0.000060 | 1.0000 |
| 2627 | kalshi/classical_nlp - kalshi/F2 | -0.000020 | 1.0000 |
| 2627 | kalshi/Denis_market - kalshi/F0 | -0.000248 | 1.0000 |
| 2627 | kalshi/Denis_picks - kalshi/Denis_market | +0.000732 | 1.0000 |
| 2627 | kalshi/Denis_text_without_tone - kalshi/Denis_picks | -0.000360 | 1.0000 |
| 2627 | kalshi/cat_A - kalshi/F0 | +0.001292 | 1.0000 |
| 2627 | kalshi/cat_B - kalshi/F0 | +0.001320 | 1.0000 |
| 2627 | kalshi/cat_C - kalshi/F0 | +0.003097 | 1.0000 |
| 2627 | kalshi/cat_D - kalshi/F0 | +0.003006 | 1.0000 |
| 2627 | kalshi/cat_E - kalshi/F0 | +0.005349 | 1.0000 |
| 2627 | kalshi/blend_A - kalshi/F0 | +0.000000 | — |
| 2627 | kalshi/blend_B - kalshi/F0 | +0.000000 | — |
| 2627 | kalshi/blend_C - kalshi/F0 | +0.000000 | — |
| 2627 | kalshi/blend_D - kalshi/F0 | +0.000000 | — |
| 2627 | kalshi/blend_E - kalshi/F0 | +0.000000 | — |

## Coverage and limitations

- 2526 scored 2130 of 2271 matched fixtures. 141 were excluded from direct comparisons.
- 2627 scored 676 of 676 matched fixtures. 0 were excluded from direct comparisons.

The upstream event linkage uses retrospective outcome agreement. Bookmaker capture times and historical article versions, bylines and picks remain unverified. Team and author state freezes at the end of development. Quote age is measured against each fixture's Kalshi prediction cutoff. See the protocol and the robustness tables for the screened and 15-minute cohorts.
Denis's market and pick regressions use the original estimator. The text variant reuses its feature families with chronological Naive Bayes and audited sections. The separately approved original Kalshi reaction and placebo analysis addresses price movement around publication.

## Unavailable or failed models

- Denis_text. The local Harvard IV dictionary is missing

F0 is the simplest reference. Holdout scores are descriptive evidence about increments and do not select a deployment model.
