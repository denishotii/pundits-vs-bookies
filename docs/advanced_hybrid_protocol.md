# Phase 11 exploratory hybrid protocol

Use the unchanged Phase 08 freeze. The development folds train on 2021/22, then expand through 2023/24 to validate through 2024/25. Fit on released development observations only. Keep the early and closing bookmaker cohorts separate. The 2025/26 retrospective test and 2026/27 check were seen in earlier phases. All Phase 11 historical comparisons are exploratory.

## Features and model contrasts

H1 adds classical tone, absence, hedging and Naive Bayes to F2. H2 adds side TF-IDF. H3 adds home/away difference and mean MiniLM. H4 adds Elo, form, venue and rest to H2. H5 combines these blocks and adds shrunk author history. Compare each step with its predecessor, and H5 against fixed omissions of author, history, MiniLM, TF-IDF and classical features. H7 compares the same feature families with H5 using the frozen Phase 07 E CatBoost settings and 32 training-only side-term SVD components. H7 is unblended and uses raw and log market inputs. H5 uses the fixed market offset. Leave previous zero-weight blends in Phase 07/10.

Numerical and side-text penalties come from the Phase 08 freeze. History and team MiniLM penalties come from Phase 06B, author from Phase 07, and the classical penalty from the Phase 10 development replay. No new parameter search. The classical penalty was selected without tone and is kept fixed if tone becomes available. The no-tone hybrids are explicitly suffixed, and there is no substitution under the full specification's name. All regression scaling, vocabularies, weights and SVD are train-only.

The chronology-controlled Denis logit uses primary sections, fixture names and static role cues. Its Naive Bayes training features use earlier released seasons only, with neutral scores in the first fold's training season. It fits the inference transform on released training rows. Denis's original archive features use season-local aliases derived from the season's source articles and leave-one-season-out Naive Bayes across development, which can use later development seasons for earlier rows. His published aggregate scores and exact feature reconstruction have separate provenance. The original implementation is excluded from new strictly chronological comparisons. Use the reviewed Harvard file if available. The original reconstruction writes to a private new output and does not replace processed inputs.

## Markets and eligible cohorts

Preserve the Phase 08 bookmaker original and A+B+C cohorts, and Phase 10 original common cohort plus its A+B+C, 15-minute and jointly screened variants. Closing transfer is trained once on bookmaker data and substitutes Kalshi at inference. To pool markets, also require the Phase 10 minimum kickoff to equal the bookmaker kickoff proxy. This avoids using a bookmaker closing quote with a proxy later than the Kalshi prediction cutoff. Actual bookmaker capture times and individual Kalshi candle timestamps remain unknown. The transfer results retain the existing common cohort as a separate analysis. Raw-market linkage can depend on settled-outcome agreement.

H6 compares both raw anchors, fixed 50/50 arithmetic and normalized geometric pooling, then F1 and F3 transferred to each pool. Forecasts use the same normalized anchor for the offset and corresponding numerical inputs. There is no Kalshi development history or weight selection. The Phase 10 positive H/D/A quote and spread at most five cents and age at most two hours requirements apply. Repeat with age at most fifteen minutes. All models in each comparison use identical fixtures.

## Scoring and gates

Report count, multiclass log loss and Brier, accuracy, one-vs-rest calibration, paired mean log loss and relative improvement against the comparison reference. Resample paired UTC fixture-date blocks within season using 3,000 draws and seed 60108 with seven- and fourteen-day blocks. Use nominal percentile 95% intervals. Apply Holm at 5% to two-sided normal-approximation p-values using seven-day bootstrap standard errors, within each market family's original cohort and season. Development families are separate by bookmaker timing. Robustness intervals are descriptive. No tuning uses historical results.

Create a new researcher approval for the exact protocol, inputs, runtime, configuration and fixture cohorts before joining held outcomes. The original group-gated reaction, movement, placebo and market calibration remain separately authorized under Phase 10's original group draft. Local aggregate reporting does not grant permission to distribute Kalshi results.
