# Advanced ML handover

## Phase 1 complete

- `pvb.advanced.dataset.load_football("early" | "closing")` joins unique article IDs,
  validates fixtures and returns aligned `target`, `metadata`, `text`, `numerical`
  and overlapping exclusion `counts`. The allowlist uses market-specific average H/D/A
  odds and three expert-pick features. Targets use H = 0, D = 1, A = 2.
- `season_positions(metadata)` returns development, test and check positions.
  Compute `chronological_folds(metadata)` on development only for search and refit.
  Training outcomes must precede the first validation prediction. Fold 3 uses `2324`.

Both markets start with 12,303 matches. Closing excludes one missing pick. Early
exclusions overlap, including 2,528 without established pre-snapshot availability
and 78 with snapshots at or after kickoff.

Early development/test/check counts are 7,364/1,784/548 and closing counts
are 9,355/2,271/676. No outcomes were purged at development fold boundaries.

## Phase 2 complete — pilot HTML integrity audit

- The 100-page private pilot reproduced text, picks and publication times. It flagged timing uncertainty and found no post-match text.

## Phase 3 complete

- `market_probabilities(numerical, market)` proportionally normalizes inverse decimal
  odds for one named market. Models are `RawMarket` (M0), `MarketLogistic(l2)` (M1)
  and `MarketResidual(l2)` (M2). M1 fits L2 multinomial logistic regression on log
  market probabilities. M2 adds a linear correction with sum-to-zero classes to
  the log market offset. M2 accepts optional dense or CSR correction features in
  `fit` and `predict_proba`, defaulting to log market probabilities. Scaling is fit
  inside each fold. Penalized models expose `convergence_`.
- `evaluate_predictions(target, predictions)` aligns by match ID. It reports log
  loss with a 1e-15 floor, multiclass Brier, accuracy, class metrics, calibration
  and paired log-loss changes versus M0. `experiments.run_experiment(market)`
  selects L2 from 0.0001, 0.001, 0.01 and 0.1 by pooled development log loss.
  Scores, calibration, predictions and manifests are in `results/advanced/{early,closing}/`.

Pooled log loss for M0/M1/M2 was 0.980928/0.981686/0.981282 early and
0.979448/0.979540/0.979348 closing. All 48 fits converged and all 190 tests passed.
The early cohort is conditional on estimated pre-snapshot article availability.

## Phase 4 complete — preliminary classical NLP

- `preprocessing.prepare_documents` normalizes NFC and whitespace. Primary uses
  preview, team news and head-to-head. Full adds title, intro, verdict and other.
  Primary can contain picks. Scoreline and phrase diagnostics are heuristic.
- `fit_tfidf` fits lowercase word unigrams/bigrams per training fold in CSR, with
  sublinear TF, smoothed IDF, L2 normalization, min_df=5, max_df=0.95 and 10,000
  features. It retains single digits and contractions.
- `MarketResidual(l2, standardize=False)` accepts preprocessed features. The runner
  standardizes numerical inputs per fold and weights TF-IDF by 0.5, equivalent to
  a 4× text slope penalty. M3 adds three pick features to M2, M4 adds primary TF-IDF
  to M2, and M5 uses both. `nlp_experiments.run_experiment(market)` uses the Phase 3
  folds and grid with full convergence. The full-article ablation reuses M5's L2.
  Reports are in `results/advanced/nlp/{early,closing}/`.
- With 5,484 early and 6,979 closing validation matches, M5 minus M3 log loss
  was +0.000009784 and +0.000000875 respectively. M3 minus M2 was +0.000537727
  and +0.000214891. M4 minus M2 was +0.000009871 and +0.000000854. Full-article
  M5 also scored slightly worse than M3 in both markets. M2–M5 selected L2=0.1
  for both markets. All 63 optimizer fits per market converged. Each text
  configuration had 10,000 features per fold. All 196 suite tests passed.
- Phase 4 tuned and scored on the same development folds and excluded both holdouts.

## Phase 5 complete — block penalties and contextual NLP

- `MarketResidual(l2, text_l2=..., standardize=False).fit(..., numerical_width=...)`
  penalizes numerical and text slopes separately with the fixed log-market offset.
- `contextual_experiments.run_experiment` freezes selected M2/M3 penalties for text
  comparisons. M4/M5 use primary TF-IDF and M6/M7 use frozen MiniLM, each without/with picks.
- `embeddings.embed_articles` token-chunks primary sections, pools normalized chunk
  vectors by token count and normalizes the article. Empty inputs yield zeros. The
  private SQLite cache keys on ID, normalized content, encoder revision and settings.
- MiniLM was [first uploaded on 2021-08-30](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/commit/acbb28c8aa70f5503c85d6b90e8cd65606993a20).
  Historical availability of the pinned revision and overlap with its pretraining
  corpora are unverified. Global pooling can lose team attribution.
- Reports in `results/advanced/contextual/{early,closing}/` cover 5,484 and
  6,979 development validation matches. The two TF-IDF models chose L2=1 in
  both markets and trailed their numerical references. MiniLM slightly worsened
  early log loss and reduced closing log loss by 0.0000083 without picks and
  0.0000106 with picks. Closing generated 9,355 vectors on CUDA and early
  reused all 7,364 it needed. All selected fits converged and all 200 tests passed.

## Phase 06A complete — signal diagnostics

- Eight gradient checks passed and five seeds recovered planted signal. Picks recovered 62–64% of market KL and global text 1.6–2.4%. MiniLM showed no consistent movement gain.

## Phase 06B complete — team-aware NLP and observed football history

- `team_text` builds fixture-oriented, name-masked side documents. Side TF-IDF led pick recovery
  at 52.33% early and 52.92% closing, and recovered 31.86% and 32.47% of market KL.
- `historical_features.load_history` accepts local football-data files with matched-export fallback.
  The as-of replay carries Elo and form across seasons and the two English divisions.
- Residual `block_penalties` separate numerical, historical and text regularization. History and
  team text gave no consistent incremental gain. All 528 fits and 239 tests passed.

## Phase 07 complete — author reliability and nonlinear models

- `author_features.author_features` replays each market and fold with strict result-release cutoffs,
  shrinking rates by 20 previous population observations excluding the current author.
- `pvb.advanced.nonlinear_experiments` reuses Phase 06B cohorts, the side cache and prior penalties.
  CatBoost uses two fixed-iteration candidates and 32 training-fold SVD components plus two flags.
- Fixed exact validation-cohort checks and overlapping source kickoff validation. The matched
  history reproduces 9,356 fixtures, eight short of a double round robin for the observed teams.
- Author reliability worsened pooled linear loss in both markets. Every CatBoost comparison
  trailed raw odds and selected alpha zero. All 114 candidate fits completed and 251 tests passed.
- See `results/advanced/nonlinear/report.md` and `frozen_models.json` for the freeze inputs.

## Phase 08 complete — final freeze and evaluation preparation

- `results/advanced/final/` contains the frozen F0–F3 specifications, protocol, research summary and verification.
- `pvb.advanced.final_evaluation` plans by default. `--verify-development` matched both Phase 07 data
  fingerprints and the attribution fingerprint. All 257 tests passed, including six new tests.
- The runner refits once per market on released 2122–2425 rows. Scoring 2526 or 2627 requires
  explicit execution and an approved policy. Phase 10 used Herman's hash-bound approval to score both seasons.

## Phase 09 complete — full offline archive audit

- Run `pvb.advanced.integrity_audit harvest --archive sportsmole_archive --zip sportsmole_raw_pages.zip`
  then `pvb.advanced.integrity_audit summarize`. The audit streams HTML through the original extraction
  rules. It saves regenerated rows, evidence and 24,606 market-specific records under `data/final_integrity/`.
- All 44,948 pages matched ZIP checks and normalized text fingerprints. The single reparsed
  development pick agrees with the freeze. Scoreboards had zero parser intersections.
- All eligible fixtures have audit rows. Development markers are all resaves and the raw holdouts
  have 482 non-resave post-kickoff markers. Historical versions and capture times remain unverified.

## Phase 09B–C contextual review complete

- Archive checks cleared all eligible flagged text. Four diagnostic-only articles remain ambiguous. See `docs/advanced_human_review.md`.

## Phase 10 historical evaluation complete

- `kalshi_experiments` binds matched kickoff transfer and Phase 08/10 approvals separately from the original group protocol.
  Original cohorts scored 2,130/676, A+B+C 1,804/536 and fresh quotes 1,181/345.
- Raw Kalshi minus bookmaker log loss was −0.000805/−0.003189. The check-season advantage weakened with fresher quotes.
  F3 minus F2 intervals spanned zero and no extended contrast passed Holm. See `results/advanced/kalshi/comparative_report.md`.

## Phase 11 authorized historical evaluation complete

- `hybrid_experiments` scored the approved no-tone hybrids and fixed-weight pools under the verified Phase 11 binding.
- Both raw pools beat raw bookmaker in 2627 after Holm. Raw Kalshi scored below both raw pools in both original cohorts.
  At 15 minutes the 14-day intervals for the 2627 bookmaker contrast crossed zero. No no-tone Denis increment passed Holm.
- The executed aggregate-only notebook and standalone HTML include the historical metrics, robustness checks and calibration.
  Tests passed 371 with one skipped. See `results/advanced/hybrid/report.md` for the scores and reproduction guide.
- The final presentation adds an executive summary, a method comparison and plain-language statistical guidance.
  Regenerate from the saved snapshot with `python -m pvb.advanced.research_notebook`.
- Harvard IV tone remains pending the original dictionary. The original Kalshi group protocol still needs independent confirmation.
