# Phase 11 exploratory hybrid report

Both fixed-weight pools improved on raw bookmaker log loss in the 2026/27 check season after Holm correction. Raw Kalshi had lower log loss and Brier score than either raw pool in both seasons. The historical evaluation provides no robust evidence that the pools add predictive information beyond Kalshi. The no-tone Denis feature increments tended to improve the historical point estimates by small amounts, with no Holm-significant improvement.

## Historical market pooling

All 2,117 eligible common fixtures scored in 2025/26 and all 676 in 2026/27. Pooling requires the Phase 10 cutoff to equal the bookmaker kickoff proxy. The matched transfer retains 2,130 and 676 fixtures respectively and is reported as a separate family. Each comparison uses identical scored fixtures. The bookmaker closing capture timestamp remains unverified.

| Anchor | 2025/26 F0 | 2025/26 F1 | 2025/26 F3 | 2026/27 F0 | 2026/27 F1 | 2026/27 F3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bookmaker | 0.988221 | 0.987606 | 0.987926 | 0.968693 | 0.967583 | 0.968284 |
| Kalshi | 0.987430 | 0.987566 | 0.987446 | 0.965504 | 0.965043 | 0.965360 |
| Arithmetic 50/50 | 0.987657 | 0.987393 | 0.987508 | 0.966951 | 0.966142 | 0.966666 |
| Geometric 50/50 | 0.987653 | 0.987397 | 0.987507 | 0.966908 | 0.966105 | 0.966626 |

F0 is the uncorrected anchor. F1 adds the frozen market residual, and F3 adds the frozen residual using picks and side TF-IDF. All values are log loss.

| Season | F0 contrast | Paired Δ log loss | 7-day 95% CI | 14-day 95% CI | Holm p |
| --- | --- | ---: | --- | --- | ---: |
| 2025/26 | Arithmetic − bookmaker | −0.000564 | [−0.001197, +0.000101] | [−0.001160, +0.000084] | 1.000 |
| 2025/26 | Geometric − bookmaker | −0.000568 | [−0.001209, +0.000112] | [−0.001177, +0.000097] | 1.000 |
| 2025/26 | Arithmetic − Kalshi | +0.000227 | [−0.000487, +0.000888] | [−0.000461, +0.000855] | 1.000 |
| 2025/26 | Geometric − Kalshi | +0.000222 | [−0.000469, +0.000872] | [−0.000453, +0.000834] | 1.000 |
| 2026/27 | Arithmetic − bookmaker | −0.001741 | [−0.002778, −0.000758] | [−0.002872, −0.000684] | 0.015 |
| 2026/27 | Geometric − bookmaker | −0.001785 | [−0.002833, −0.000797] | [−0.002926, −0.000716] | 0.013 |
| 2026/27 | Arithmetic − Kalshi | +0.001448 | [+0.000472, +0.002475] | [+0.000390, +0.002592] | 0.084 |
| 2026/27 | Geometric − Kalshi | +0.001404 | [+0.000436, +0.002425] | [+0.000363, +0.002530] | 0.090 |

The raw pools gained 0.180% and 0.184% in relative log loss versus bookmaker F0 in 2026/27. The integrity screen preserved the nominal advantage at both block lengths. With the 15-minute gate alone, the fourteen-day intervals crossed zero. With both screens, those intervals narrowly excluded zero (245 fixtures). No F1 or F3 correction significantly improved its own pooled F0 under the prespecified tests. Arithmetic and geometric F1 had the lowest original-cohort point estimates in 2025/26, narrowly ahead of raw Kalshi. Both F1 intervals versus the corresponding Kalshi F1 spanned zero. In 2026/27, standalone Kalshi F1 had the lowest log loss across the pooling comparison.

The four pooling cohorts scored 2,117/676 original, 1,791/536 integrity-screened, 1,171/345 within 15 minutes, and 966/245 under both screens. Bootstrap inference uses 3,000 seven-day and fourteen-day paired date-block replicates with seed 60108. Holm applies to the seven-day original-cohort family within each season. The sensitivity intervals are nominal.

## Historical no-tone hybrids

| Original cohort and input | Scored 2025/26 / 2026/27 | Raw F0 log loss | H4 log loss | H5 log loss | H7 log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bookmaker early | 1,784 / 548 | 0.984984 / 0.989172 | 0.984773 / 0.988433 | 0.984763 / 0.988468 | 0.988725 / 0.999289 |
| Bookmaker closing | 2,271 / 676 | 0.994610 / 0.968693 | 0.994208 / 0.967885 | 0.994160 / 0.967947 | 0.996974 / 0.977347 |
| Matched transfer, bookmaker | 2,130 / 676 | 0.988215 / 0.968693 | 0.987779 / 0.967885 | 0.987727 / 0.967947 | 0.990420 / 0.977347 |
| Matched transfer, Kalshi | 2,130 / 676 | 0.987410 / 0.965504 | 0.987333 / 0.965025 | 0.987281 / 0.965084 | 0.990739 / 0.975213 |

H1 versus F2 and H5 versus H5 without the Denis block each reduced original-cohort historical log loss across bookmaker timing and transferred market inputs. The paired changes were about −0.000016 to −0.000048. All original-cohort seven-day and fourteen-day intervals spanned zero. In the 2026/27 matched 15-minute-only sensitivity, the nominal intervals for these two contrasts were below zero for both market inputs at both block lengths. The intervals crossed zero with the added integrity screen. This is a small, cohort-sensitive signal from the available classical features. The full sentiment contribution remains open.

H7 had higher log loss than H5 in every original cohort reported above. The early 2026/27 contrast of +0.010822 passed Holm (p = 0.0022). The 7-day interval was [+0.005418, +0.016486] and the 14-day interval was [+0.003864, +0.016230]. No other historical hybrid contrast passed 5% Holm. Team-aware text, embeddings, team history and author reliability produced no reliable historical gain under the frozen comparisons.

[Scored coverage](evaluation/coverage.csv) · [Log loss, Brier and accuracy](evaluation/metrics.csv) · [Paired contrasts, relative changes and intervals](evaluation/bootstrap.csv) · [Calibration](evaluation/calibration.csv)

## Development benchmark

Scores use the same expanding out-of-time folds and fixture IDs within each bookmaker timing. The early cohort has 5,484 validation fixtures and the closing cohort has 6,979. Every reported fit completed. Harvard IV was unavailable, so the hybrid names in the CSVs explicitly carry the `_without_tone` suffix. H6 requires historical common-market fixtures and has no Kalshi development replay.

| Model | Early log loss | Closing log loss |
| --- | ---: | ---: |
| F0 raw bookmaker | 0.980928 | 0.979448 |
| F1 market residual | 0.981171 | **0.979348** |
| F2 residual + expert picks | 0.981222 | 0.979467 |
| F3 F2 + side TF-IDF | 0.981223 | 0.979468 |
| H1 F2 + classical | 0.981217 | 0.979481 |
| H2 H1 + side TF-IDF | 0.981219 | 0.979482 |
| H3 H2 + team MiniLM | 0.981221 | 0.979487 |
| H4 H2 + team history | 0.983311 | 0.979654 |
| H5 H3 + team history and author reliability | 0.983355 | 0.979675 |
| H7 tree model on H5 feature families | 0.989107 | 0.986574 |
| Denis chronology-controlled unpenalized text logit, without tone | 0.983379 | 0.981446 |

All hybrids trailed raw odds in both timings. H1 gave the lowest hybrid loss in each timing, with Brier 0.585152 early and 0.583784 closing, and accuracy 52.99% and 53.15%. Its incremental difference against F2 was −0.0000043 early and +0.0000138 closing. Seven-day intervals were [−0.000033, +0.000024] and [−0.000005, +0.000033]. Fourteen-day intervals also span zero. Removing the classical block from H5 gave similarly small, mixed changes. This leaves the complementarity of full Denis features, including sentiment, unresolved.

Adding fixed development history to H2 and to H5 worsened early log loss after Holm adjustment, with both block lengths above zero. The same negative direction in closing was uncertain. Team and author state at validation remained frozen to results released before each fold boundary, so form and rest can go stale. H7 worsened log loss against H5 by +0.005752 early and +0.006900 closing. Both effects survived Holm and held using fourteen-day blocks. The standalone no-tone Denis logit also scored worse than the pick-only Denis logit in closing after Holm. No favorable contrast passed Holm at 5%.

The [development metrics](development/metrics.csv) include Brier and accuracy. See [calibration](development/calibration.csv), [paired block intervals and Holm](development/bootstrap.csv), [folds](development/chronology.csv) and [fit manifest](development/metadata.json).

## Provenance and pending work

The historical run used the exact approved Phase 11 scope and preserved the frozen development configurations, cohort gates and pool weights. Its [evaluation manifest](evaluation/metadata.json) records the approval, verified binding and fit statuses. All available variants completed. The full-tone Denis variant is unavailable in all three fit families.

Denis’s original aggregate results use the original processed features. His exact feature builder learns season-local aliases using the full source season and fits each development season’s Naive Bayes scores on other development seasons, including later ones. Phase 11 uses fixed fixture names, primary sections, earlier released seasons for training scores and a training-only fit for inference. The original Harvard IV dictionary is still required for the exact rebuild and for full-tone development evaluation under a new binding.

The separately gated original Kalshi reaction, movement, placebo and calibration protocol remains pending research-group confirmation. The Phase 11 calibration tables describe the approved kickoff forecasts. Exact bookmaker capture times, article versions and result-release timing remain limited, and linked-market selection can depend on agreement with the settled outcome. This was an exploratory historical analysis of previously examined seasons. Keep the notebook, HTML and Kalshi aggregates local while distribution permission is unresolved.

[Phase 11 protocol](../../../docs/advanced_hybrid_protocol.md) · [Reproduction guide](../../../docs/advanced_reproduction.md)
