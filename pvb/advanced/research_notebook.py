# Responsible: Herman Dihtenko
"""Build the executed research notebook and standalone HTML from aggregate results."""

import argparse
import base64
from contextlib import redirect_stdout
from html import escape
from io import BytesIO, StringIO
import json
from pathlib import Path
from pprint import pformat
import re
from textwrap import dedent

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
NOTEBOOK = ROOT / "notebooks/advanced_ml_research.ipynb"
SNAPSHOT = RESULTS / "advanced/hybrid/notebook_aggregates.json"
SCORE = ["model", "matches", "log_loss", "brier", "accuracy"]

METHODS = [
    ("Raw bookmaker (M0 / F0) and expert pick",
     "Set probability and outcome baselines.",
     "Remove the bookmaker margin. Separately predict the analyst’s single choice.",
     "In 2025/26 the bookmaker favourite was correct 51.56% of the time and the expert pick 43.46%.",
     "The market is the main benchmark for probability forecasts."),
    ("Original Denis regression and legacy features",
     "Test the original market, pick and article signals.",
     "Fit a logistic model with odds alone, with the pick, then with tone, absences, uncertainty and Naive Bayes.",
     "The 2025/26 losses were 0.994132, 0.993780 and 0.993872 in that order.",
     "The saved legacy results use the original feature recipe."),
    ("Bookmaker movement and simulated betting",
     "Check closing movement and returns under assumed stakes.",
     "Compare pick-aligned changes to similar odds and simulate fixed betting rules.",
     "The mean excess movement was +0.0931 percentage points. Returns varied by rule and period.",
     "These are historical associations and simulations."),
    ("Market regression and fixed residual (M1 / M2 / F1)",
     "Check whether a calibration step improves market forecasts.",
     "Fit a regularized regression or start at the market probabilities and learn a small correction.",
     "Frozen F1 had slightly lower bookmaker log loss than F0 at both timings in both historical seasons.",
     "The market-only correction is a useful reference for added features."),
    ("Expert picks in the residual (M3 / F2)",
     "Measure the extra outcome signal in the stated pick.",
     "Add the analyst’s predicted-score features to the market residual.",
     "Incremental effects across historical markets and seasons were small and mixed.",
     "Clear signal in the pick can overlap with information already priced."),
    ("Global TF-IDF (M4 / M5 and full-article M5)",
     "Test whether distinctive words improve outcome probabilities.",
     "Weight words by their importance across articles and fit with or without the explicit pick.",
     "Global TF-IDF scarcely changed log loss. The full-article variant showed no reliable gain.",
     "Counts can lose which team a sentence describes."),
    ("Global MiniLM (M6 / M7)",
     "Test whether a semantic encoding helps beyond word counts.",
     "Combine a fixed encoder’s numerical representations of article chunks, with or without the pick.",
     "Log-loss changes were small and varied by market timing.",
     "A whole-article encoding can combine signals about opposing teams."),
    ("Standalone outcome prediction",
     "Measure the match-outcome information in picks and text alone.",
     "Compare training outcome frequencies, explicit picks, global and team encodings, and combined picks and text.",
     "Closing development loss was 1.018244 for explicit picks and 0.979448 for raw market.",
     "Some signals predict outcomes on their own. The market remains a stronger forecast."),
    ("Expert-pick recovery and verdict controls",
     "Measure how well text models identify the analyst’s published pick.",
     "Predict that pick from primary text, from full text or from the explicit verdict as a positive control.",
     "Side TF-IDF recovered 52.33% of early and 52.92% of closing picks.",
     "The label is the expert’s choice, regardless of the match result."),
    ("Market-probability recovery",
     "Quantify information overlap with bookmaker probabilities.",
     "Predict the full odds-implied probability distribution from picks or text.",
     "Explicit picks recovered about 62–64% of market divergence. Side TF-IDF recovered 31.86–32.47%.",
     "Agreement with the market does not establish additional outcome information."),
    ("Closing-odds movement diagnostics",
     "Test whether picks and MiniLM anticipate changes after an early quote.",
     "Compare a no-movement baseline, market calibration, and pick or text models across timing screens.",
     "Before the estimated snapshot, market-only divergence was 0.00186204 and market plus picks and MiniLM 0.00186253.",
     "Text gains were inconsistent, and the post-snapshot check is retrospective."),
    ("Training-size and synthetic controls",
     "Check sensitivity to sample size and validate the optimizer.",
     "Vary the development history, check gradients and recover deliberately injected signal.",
     "All eight gradient checks passed. Larger training windows gave no consistent text gain.",
     "Tiny main effects are plausible even when fitted models can detect a stronger signal."),
    ("Team-aware text (side TF-IDF / team MiniLM / F3)",
     "Retain the direction of text about the two teams.",
     "Attribute sentences to a team, encode each side and compare their representations.",
     "Pick recovery improved. The historical F3 versus F2 intervals spanned zero on the original common cohorts.",
     "Improved text understanding did not establish a reliable forecasting increment."),
    ("Team-history residuals",
     "Add form and strength measures beyond market odds.",
     "Use released results to update ratings, venue records, recent form and elapsed time since the last observed fixture.",
     "Effects were small and mixed. Phase 11's fixed-history block worsened early development scores.",
     "Historical tests with fixed state apply to that design."),
    ("Author-reliability residuals",
     "Test whether an analyst’s track record helps.",
     "Estimate past performance from released fixtures and pull sparse estimates toward the population average.",
     "Adding author features slightly worsened pooled Phase 07 linear loss in both timings.",
     "Reliability estimates depend on how recently each author’s record is updated."),
    ("CatBoost A–E and market blends",
     "Test nonlinear interactions while retaining the market reference.",
     "Grow shallow decision trees with increasingly rich inputs. Combine their probabilities with the market.",
     "Every unblended variant trailed raw market in pooled development. All five blend weights were zero.",
     "The selected blends reproduced the market."),
    ("Archive integrity audit and timing screens",
     "Check for content or timing that could bias the forecasts.",
     "Reparse the archive, compare fingerprints, review flagged articles and repeat scoring on screened cohorts.",
     "The audit inspected 44,948 archived pages and found zero intersections with scoreboard markup.",
     "Archived content checks leave earlier article versions and exact capture times uncertain."),
    ("Raw Kalshi and bookmaker-to-Kalshi transfer",
     "Compare kickoff markets and check model portability.",
     "Normalize Kalshi midpoints and feed them into bookmaker-trained F1, F2 and F3 on aligned fixtures.",
     "Raw Kalshi led bookmaker log loss on both original Phase 10 common cohorts.",
     "Exact quote times and fixture matching constrain interpretation."),
    ("Extended Phase 10 transfer checks",
     "See whether earlier feature families generalize across market inputs.",
     "Reapply global and side text, history, author, chronological Denis regressions, CatBoost A–E and blends.",
     "No extended contrast passed Phase 10 Holm correction. Tree blends retained zero weight.",
     "These checks showed no reliable improvement from adding complexity."),
    ("H1 · Denis classical block, no tone",
     "Test added value beyond the market and pick.",
     "Add absence, uncertainty and chronological Naive Bayes to F2.",
     "The original historical contrasts were slightly favorable and their intervals crossed zero.",
     "The evidence for the available classical block is weak."),
    ("H2 and H3 · side TF-IDF and MiniLM, no tone",
     "Check whether directional text adds to H1.",
     "H2 adds side-specific term weights. H3 adds team-aware numerical text representations.",
     "Neither produced a reliable historical gain after adjustment.",
     "The richer encodings did not establish better probabilities."),
    ("H4 and H5 · history and author, no tone",
     "Test richer forecasts and isolate each feature block.",
     "H4 adds team history to H2. H5 combines the blocks. Omit history, author, MiniLM, TF-IDF or Denis features in turn.",
     "No historical feature omission established a reliable improvement.",
     "These historical comparisons use fixed team and author records."),
    ("H6 · arithmetic and geometric market pools",
     "Test whether bookmaker and Kalshi complement each other.",
     "Average probabilities or take their geometric mean. Normalize, then compare F0 and frozen F1/F3 corrections.",
     "Both raw pools beat bookmaker after Holm in 2026/27. Raw Kalshi had lower log loss in both seasons.",
     "The evidence leaves an advantage over Kalshi unestablished."),
    ("H7 · CatBoost on H5 feature families",
     "Compare nonlinear and linear use of the same feature families.",
     "Fit shallow trees with market, picks, classical text, team encodings, history and author inputs.",
     "H7 trailed H5 in every original historical comparison. Early 2026/27 worsened by 0.010822 after Holm.",
     "The nonlinear configuration added loss under this design."),
    ("Pending · full Harvard IV tone and group Kalshi protocol",
     "Evaluate the complete chronological tone specification and publication effects.",
     "Use the original dictionary for tone. Separately test reaction, movement, placebo and group calibration.",
     "The full-tone chronological experiment and group analyses remain pending.",
     "The dictionary and independent group authorization are the respective prerequisites."),
]


def _records(data, columns):
    return json.loads(data[columns].to_json(orient="records", double_precision=12))


def gather(output):
    """Select published-format aggregates and suppress sparsely occupied calibration bins."""
    data = {}

    def add(key, file, columns, query=None, **labels):
        frame = pd.read_csv(RESULTS / file, dtype={k: str for k in ("season", "scope")})
        frame = frame.query(query) if query else frame
        data.setdefault(key, []).extend(_records(frame.assign(**labels), [*labels, *columns]))

    for file, key, columns, query in (
        ("picks_vs_favourite", "picks", ["season", "games", "pick_right", "favourite_right", "draw_picks", "draws"],
         "sport == 'football' and season in ['all', '2025/26', '2026/27']"),
        ("text_beyond_odds", "original", ["sample", "model", "games", "log_loss", "brier", "accuracy", "change_vs_odds",
                                        "ci_low", "ci_high"], "sport == 'football'"),
        ("text_measures", "tone_nb", ["measure", "games", "corr_odds", "corr_result"], "sport == 'football'"),
        ("odds_movement", "movement", ["games", "n", "pick_move_pp", "excess_pp", "ci_low", "ci_high"], None),
        ("backtest", "backtest", ["sample", "strategy", "bets", "roi", "ci_low", "ci_high"],
         "sport == 'football' and odds == 'average' and long_shots == 'left out'"),
    ):
        add(key, file + ".csv", columns, query)
    for timing in ("early", "closing"):
        for key, file, query in (
            ("market_ml", f"{timing}/metrics.csv", "scope == 'pooled'"),
            ("classical", f"nlp/{timing}/metrics.csv", "scope == 'pooled' and model in ['M2','M3','M4','M5','M5_full']"),
            ("context", f"contextual/{timing}/metrics.csv", "scope == 'pooled' and model in ['M2','M3','M4','M5','M6','M7']"),
            ("standalone", f"team_historical/{timing}_outcome_metrics.csv", "scope == 'pooled'"),
            ("history", f"team_historical/{timing}_residual_metrics.csv",
             "scope == 'pooled' and model in ['market_only','market_history','market_picks','market_history_picks','market_history_picks_team_text']"),
            ("author", f"nonlinear/{timing}_metrics.csv", "scope == 'pooled' and model in ['linear_market','linear_picks','linear_picks_author','linear_history_picks','linear_history_picks_author']"),
            ("catboost", f"nonlinear/{timing}_metrics.csv", "scope == 'pooled' and model in ['M0','cat_A','cat_B','cat_C','cat_D','cat_E','blend_E']"),
        ):
            add(key, "advanced/" + file, SCORE, query, timing=timing)
        add("pick_recovery", f"advanced/team_historical/{timing}_pick_recovery_metrics.csv",
            ["model", "matches", "accuracy", "macro_f1"], "scope == 'pooled'", timing=timing)
        add("market_recovery", f"advanced/team_historical/{timing}_market_recovery_metrics.csv",
            ["model", "matches", "kl", "kl_improvement_fraction"], "scope == 'pooled'", timing=timing)
        for season in ("2526", "2627"):
            for cohort in ("original", "integrity_screened"):
                file = f"advanced/final/evaluation/{timing}/{season}/{cohort}/metrics.csv"
                add("book", file, SCORE, timing=timing, season_label=season, cohort=cohort)
    synthetic = pd.read_csv(RESULTS / "advanced/diagnostics/synthetic_summary.csv")
    data["synthetic"] = _records(synthetic, ["case", "block_l2", "seeds", "converged", "delta_mean"])
    gradients = pd.read_csv(RESULTS / "advanced/diagnostics/gradient_checks.csv")
    data["gradient"] = [{"checks": len(gradients), "passed": int(gradients["passed"].sum()),
                         "max_error": float(gradients["max_abs_error"].max())}]
    audit = json.loads((RESULTS / "advanced/integrity/summary.json").read_text(encoding="utf-8-sig"))
    pages = audit["archive"]
    data["audit"] = [{k: v for k, v in pages.items() if isinstance(v, int) and not isinstance(v, bool)}
                     | {"market_audit_rows": audit["audit_records"]}]
    kalshi = "advanced/kalshi/evaluation/"
    add("kalshi", kalshi + "metrics.csv", ["market", "season", "cohort", *SCORE],
        "model in ['F0','F1','F2','F3','Denis_market','Denis_picks','Denis_text_without_tone']")
    add("coverage", kalshi + "coverage.csv", ["season", "cohort", "scored"])
    add("phase10_intervals", kalshi + "bootstrap.csv",
        ["season", "cohort", "comparison", "block_days", "mean_log_loss_difference", "interval_low", "interval_high"],
        "comparison in ['kalshi/F0 - bookmaker/F0','kalshi/F3 - kalshi/F2','bookmaker/F3 - bookmaker/F2']")
    add("calibration", kalshi + "calibration.csv",
        ["market", "model", "season", "class", "matches", "mean_probability", "observed_frequency"],
        "model in ['F0','F3'] and cohort == 'original' and matches >= 5")
    data["hybrid_status"] = {"historical": "Pending exact Phase 11 researcher approval",
                             "group": "Pending separate agreement to the original group protocol"}
    for phase in ("development", "evaluation"):
        folder = output / phase
        if not (folder / "metadata.json").is_file():
            continue
        manifest = json.loads((folder / "metadata.json").read_text(encoding="utf-8-sig"))
        if phase == "development":
            data["hybrid_status"]["dictionary"] = manifest["dictionary"]["available"]
            data["hybrid_status"]["development"] = "Completed on expanding bookmaker folds"
            data["hybrid_fit_status"] = [
                {"market": market, "season": season, "model": model, "status": state["status"]}
                for market, folds in manifest["fit_status"].items() for season, models in folds.items()
                for model, state in models.items() if state["status"] != "complete"
            ]
        else:
            if manifest.get("holdout_outcomes_evaluated") is not True:
                raise ValueError("Phase 11 historical snapshot requires a completed evaluation")
            data["hybrid_status"]["historical"] = "Completed under Phase 11 hash-bound approval"
        for table in ("metrics", "bootstrap", "calibration", "coverage"):
            if phase == "development" and table == "coverage":
                continue
            frame = pd.read_csv(folder / f"{table}.csv", dtype={"season": str})
            if table == "calibration":
                frame = frame.loc[frame["matches"].ge(5)]
            if table == "coverage":
                frame = frame[["family", "season", "cohort", "eligible", "scored"]]
            data[f"hybrid_{phase}_{table}"] = _records(frame, list(frame.columns))
    if (output / "planned_coverage.csv").is_file():
        frame = pd.read_csv(output / "planned_coverage.csv", dtype={"season": str})
        data["planned"] = _records(frame, ["family", "season", "cohort", "eligible"])
    return data


SETUP = """
from pathlib import Path
import json
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path.cwd()
if root.name == 'notebooks':
    root = root.parent
snapshot_path = root / 'results/advanced/hybrid/notebook_aggregates.json'
data = json.loads(snapshot_path.read_text(encoding='utf-8'))
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.labelcolor': '#173342'})
blue, amber, teal, gray = '#216379', '#a65420', '#3b7963', '#596976'
palette = {'bookmaker': blue, 'kalshi': amber, 'early': teal, 'closing': blue,
           'arithmetic': teal, 'geometric': '#78629c'}
season_names = {'2526': '2025/26', '2627': '2026/27'}
table_labels = {
    'accuracy': 'Accuracy (fraction)', 'anchor': 'Probability source', 'approximate_p_holm': 'Holm-adjusted p-value',
    'bets': 'Bets', 'block_days': 'Block length (days)', 'block_l2': 'Penalty on tested features (L2)',
    'brier': 'Brier score', 'case': 'Synthetic scenario', 'change_vs_odds': 'Log-loss difference vs odds-only model',
    'checks': 'Checks run', 'ci_high': '95% CI upper bound', 'ci_low': '95% CI lower bound',
    'cohort': 'Evaluation group', 'comparison': 'Model minus reference', 'converged': 'Fits converged',
    'corr_odds': 'Correlation with bookmaker probabilities', 'corr_result': 'Correlation with match result',
    'delta_mean': 'Mean log-loss difference', 'draw_picks': 'Draw picks (fraction)', 'draws': 'Actual draws (fraction)',
    'eligible': 'Eligible matches', 'excess_pp': 'Excess movement (percentage points)', 'family': 'Evaluation setting',
    'favourite_right': 'Correct bookmaker favourites (fraction)', 'forecast': 'Forecast', 'games': 'Matches',
    'interval_high': '95% CI upper bound', 'interval_low': '95% CI lower bound', 'kl': 'KL divergence from market',
    'kl_improvement_fraction': 'Share of market divergence recovered', 'log_loss': 'Log loss',
    'macro_f1': 'F1 score averaged across classes', 'market': 'Market', 'matches': 'Matches',
    'max_error': 'Maximum absolute error', 'mean_log_loss_difference': 'Mean log-loss difference',
    'measure': 'Original feature', 'model': 'Model', 'n': 'Matches', 'passed': 'Checks passed',
    'pick_move_pp': 'Movement toward expert pick (percentage points)', 'pick_right': 'Correct expert picks (fraction)',
    'relative_improvement_pct': 'Relative reduction in log loss (%)', 'roi': 'Return on stakes (fraction)',
    'sample': 'Evaluation period', 'scored': 'Matches scored', 'season': 'Season', 'season_label': 'Season',
    'seeds': 'Independent runs', 'strategy': 'Betting rule', 'timing': 'Bookmaker odds timing',
    'html_files': 'Archived HTML pages', 'html_without_urls': 'Pages without URLs',
    'html_without_dates': 'Pages without dates', 'html_without_historical': 'Pages missing historical records',
    'html_missing_from_manifest': 'Pages missing from archive manifest',
    'dates_without_html': 'Date records without pages', 'historical_without_html': 'Historical records without pages',
    'manifest_without_html': 'Manifest entries without pages', 'manifest_unique_urls': 'Distinct manifest URLs',
    'manifest_fetch_invalid_or_without_offset': 'Invalid or missing fetch-time offsets',
    'manifest_sitemap_url_mismatch': 'Manifest URLs differing from sitemap',
    'invalid_manifest_url_id': 'Invalid article IDs in manifest URLs',
    'invalid_sitemap_url_id_or_sport': 'Invalid article IDs or sports in sitemap URLs',
    'matched_without_html': 'Matched fixtures without pages', 'sitemap_unique_urls': 'Distinct sitemap URLs',
    'urls_without_html': 'URLs without pages', 'workers': 'Audit worker processes',
    'market_audit_rows': 'Market-specific audit records',
}
display_values = {
    'season': season_names | {'all': 'All seasons'},
    'season_label': season_names,
    'sample': {'test': 'Historical test', 'check': 'Historical check'},
    'anchor': {'bookmaker': 'Bookmaker', 'kalshi': 'Kalshi', 'arithmetic': 'Arithmetic pool', 'geometric': 'Geometric pool'},
    'market': {'bookmaker': 'Bookmaker', 'kalshi': 'Kalshi', 'early': 'Early bookmaker', 'closing': 'Closing bookmaker'},
    'timing': {'early': 'Early odds', 'closing': 'Closing odds'},
    'cohort': {'original': 'Original cohort', 'integrity_screened': 'Integrity-screened',
               'ko_15m': 'Quotes within 15 minutes', 'ko_15m_integrity_screened': 'Both screens'},
    'family': {'bookmaker_early': 'Early bookmaker', 'bookmaker_closing': 'Closing bookmaker',
               'matched_transfer': 'Matched bookmaker and Kalshi', 'market_pool': 'Market pooling'},
    'measure': {'pick': 'Expert pick', 'tone_diff': 'Difference in team tone',
                'naive_bayes': 'Naive Bayes', 'absence_diff': 'Difference in reported absences'},
}

try:
    from IPython.display import HTML
except ImportError:
    HTML = str

def frame(key):
    return pd.DataFrame(data.get(key, []))

def table(values, columns=None, *, labels=None, prose=False):
    if values.empty:
        print('Pending or unavailable under the current inputs and approvals.')
        return
    view = (values if columns is None else values[columns]).copy()
    for column, names in display_values.items():
        if column in view:
            view[column] = view[column].replace(names)
    if 'model' in view:
        view['model'] = view['model'].str.replace('_without_tone', ' (no tone)', regex=False)
    headers = table_labels | (labels or {})
    view = view.rename(columns={column: headers.get(column, column) for column in view})
    display(HTML(view.reset_index(drop=True).to_html(index=False, float_format=lambda x: f'{x:.7g}',
                                                   na_rep='—', border=0, classes='method-register' if prose else None,
                                                   justify='left')))

def paired_plot(values, title, labels='comparison'):
    if values.empty:
        print('Paired comparisons are pending.')
        return
    fig, ax = plt.subplots(figsize=(9.4, max(2.4, 0.39 * len(values) + 1.15)), layout='constrained')
    y = np.arange(len(values))[::-1]
    series = values['series'] if 'series' in values else ['bookmaker'] * len(values)
    colors = [palette.get(s, blue) for s in series]
    ax.hlines(y, values['interval_low'], values['interval_high'], color=colors, linewidth=1.5)
    ax.scatter(values['mean_log_loss_difference'], y, color=colors, s=22, zorder=3)
    ax.axvline(0, color=gray, linestyle='--', linewidth=1)
    ax.set(yticks=y, yticklabels=values[labels], xlabel='Paired mean log-loss difference', title=title)
    ax.grid(axis='x', color='#e8eef0')
    plt.show()

def strip(title, labels, colors):
    fig, ax = plt.subplots(figsize=(10.5, 1.55), layout='constrained')
    ax.set(xlim=(0, len(labels)), ylim=(0, 1))
    ax.set_title(title, loc='left', fontweight='bold', color='#173342')
    for i, (label, color) in enumerate(zip(labels, colors, strict=True)):
        box = FancyBboxPatch((i+.04, .15), .92, .58, boxstyle='round,pad=0.02,rounding_size=0.045',
                             linewidth=0, facecolor=color)
        ax.add_patch(box)
        ax.text(i+.5, .44, label, ha='center', va='center', color='white', fontsize=9)
    ax.axis('off')
    plt.show()

def paired_bars(values, title, col='log_loss', reference=None, xlabel=None):
    fig, ax = plt.subplots(figsize=(9.4, max(2.5, .44 * len(values['model'].unique()) + 1.35)),
                           layout='constrained')
    wide = values.pivot(index='model', columns='timing', values=col)
    if reference is not None:
        wide = wide.sub(wide.loc[reference])
    wide.plot.barh(ax=ax, color=[palette[t] for t in wide.columns], width=.72)
    ax.set(xlabel=xlabel or (('Log loss minus ' + reference) if reference else col.replace('_',' ').capitalize()),
           ylabel='', title=title)
    ax.axvline(0, color=gray, linewidth=.8)
    ax.invert_yaxis()
    ax.legend(title=None, loc='best', frameon=False)
    plt.show()

def reliability_plot(calibration, anchors, models, title, market_column='anchor'):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.9), sharex=True, sharey=True, layout='constrained')
    for row, season in enumerate(('2526','2627')):
        for col, outcome in enumerate(('home','draw','away')):
            ax = axes[row, col]
            ax.plot([0,1], [0,1], color=gray, linewidth=.8, linestyle=':')
            sub = calibration.loc[calibration['season'].eq(season) & calibration['class'].eq(outcome)]
            for market in anchors:
                for i, model in enumerate(models):
                    points = sub.loc[sub[market_column].eq(market) & sub['model'].eq(model)]
                    if not points.empty:
                        ax.plot(points['mean_probability'], points['observed_frequency'], color=palette[market],
                                linestyle='-' if i == 0 else '--', marker='o', markersize=3,
                                label=market if len(models) == 1 else f'{market} / {model}')
            ax.set(title=f'{season_names[season]} · {outcome}', xlim=(0,1), ylim=(0,1))
    fig.suptitle(title, fontweight='bold', color='#173342')
    fig.supxlabel('Mean forecast probability')
    fig.supylabel('Observed frequency')
    axes[0, 0].legend(frameon=False, fontsize=7, loc='upper left')
    plt.show()
"""


def content():
    """Return the English narrative and aggregate-only computation cells."""
    cells = []

    def cell(kind, source):
        index = len(cells)
        result = {"cell_type": kind, "id": f"phase11-{index:02d}", "metadata": {},
                  "source": dedent(source).strip().splitlines(keepends=True)}
        if kind == "code":
            result.update(execution_count=None, outputs=[])
        cells.append(result)

    def md(source):
        cell("markdown", source)

    def code(source):
        cell("code", source)

    def group(title, objective, method, result, conclusion, source):
        md(f"### {title}\n\n**Objective.** {objective}\n\n**Method.** {method}\n\n**Results.**")
        code(result)
        md(f"**Conclusion.** {conclusion}\n\n**Source.** {source}")

    md("""
    # Can football previews improve market probabilities?

    Pundits vs Bookies · Football home win, draw and away win

    ## Executive summary

    **Question.** Do expert previews add useful information to market probabilities for a home win, draw or away win?

    **Approach.** Start with the original expert-pick and bookmaker baselines. Test whether article text, team history or author track records improve the probabilities. Fit on earlier seasons, then compare fixed forecasts on the same fixtures in the 2025/26 historical test and 2026/27 check. Test bookmaker odds, Kalshi kickoff probabilities and equal-weight combinations.

    **Key findings.** In development, team-aware TF-IDF recovered 52.33% of expert picks at early odds and 52.92% at closing odds, versus about 44% with whole-article TF-IDF. This is accuracy at recognizing the expert’s prediction. The historical tests against actual outcomes found no reliable improvement from the text hybrids under the frozen comparisons. For 676 common fixtures in 2026/27, the arithmetic and geometric pools scored 0.966951 and 0.966908 in log loss, versus 0.968693 for raw bookmaker and 0.965504 for raw Kalshi. Both gains against bookmaker survived Holm correction, with wider intervals under the 15-minute quote gate.

    **Conclusion.** The text models recover a recognizable expert signal. Its incremental forecasting value beyond the market remains uncertain. The pools improved on bookmaker odds in the 2026/27 check, while the evidence leaves an advantage over Kalshi unestablished. Harvard IV tone in the chronological reproduction and the separate group-gated Kalshi analyses remain pending.

    ## Research contributions

    **Original project.** Denis assembled the football dataset and supplied the expert picks, bookmaker comparisons, betting simulations and logistic regression baselines. The legacy feature set included tone, absences, uncertainty and Naive Bayes. The notebook keeps those reported results separate from the chronological no-tone reconstruction.

    **Advanced ML and NLP.** This extension tests whether corrections to market probabilities improve forecasting. It compares word counts, whole-article and team-aware text encodings, team and author histories, and boosted trees. It also checks what the text models recover, audits archive timing, and evaluates the fixed configurations with paired uncertainty estimates.

    **Kalshi integration.** This extension aligns kickoff probabilities with bookmaker fixtures, applies quote-quality and timing screens, and transfers bookmaker-trained models to Kalshi inputs. It then tests two fixed equal-weight pools. The original proposed publication-reaction, movement, placebo and group calibration analyses have their own approval process.

    ## Master table of tested methods

    Related model variants appear together when they test the same idea. The detailed sections retain the numerical results and link to the saved comparisons.
    """)
    code(SETUP)
    code("methods = " + pformat(METHODS, width=106) + """
table(pd.DataFrame(methods, columns=['Method', 'Purpose', 'How it works', 'Finding', 'Interpretation']), prose=True)
""")
    md("""
    [Original results](../results/README.md) · [Development results](../results/advanced/final/research_summary.md) · [Kalshi transfer and its extended comparison](../results/advanced/kalshi/comparative_report.md) · [Hybrid report](../results/advanced/hybrid/report.md)

    ## 1. Research Introduction

    Sports Mole analysts publish a forecast with each match preview. We ask whether those articles contain information that improves the bookmaker or Kalshi probabilities for the same match. Market forecasts aggregate public information and expectations. An added feature is useful if it lowers out-of-sample log loss on identical fixtures, with a paired difference robust to time dependence and data screens.

    The historical forecasts cover home win, draw and away win. The notebook reproduces the tables and charts from saved aggregate results.
    """)
    code("""
    strip('From archive to paired evaluation',
          ['Fixture & text\\navailability', 'Market\\nprobabilities', 'Fold-local\\nfeature fitting',
           'Residual or\\nreference forecast', 'Same-fixture\\nscoring'],
          [gray, blue, teal, blue, gray])
    """)
    md("""
    ## 2. Dataset and Experimental Design

    Sports Mole provided archived football previews and expert picks. Football-data supplied match outcomes and early and closing bookmaker odds. Kalshi contributed kickoff H/D/A candle midpoints for a linked historical subset. Early odds use an estimated Tuesday/Friday 15:00 UK capture. Closing odds use kickoff as a proxy. Of 12,303 matched football fixtures, 7,364 early and 9,355 closing fixtures were eligible for development.

    The expanding validation folds each train on earlier released seasons. Fitting begins in 2021/22. Models are then frozen for the 2025/26 historical test and 2026/27 check through November 2026. Historical performance was already known before Phase 11, so new comparisons are exploratory. Odds, text and picks must meet the relevant prediction cutoff. Vocabulary, IDF, scaling and SVD are train-only. Past match results enter historical and author state after their release proxy.
    """)
    code("""
    strip('Chronological design',
          ['2021/22\\ninitial training', '2022/23\\nvalidation 1', '2023/24\\nvalidation 2',
           '2024/25\\nvalidation 3', '2025/26\\nhistorical test', '2026/27\\nhistorical check'],
          [gray, teal, teal, teal, blue, blue])
    table(frame('book').query("model == 'F0'"), ['timing','season_label','cohort','matches'])
    """)
    md("""
    **Forecast metrics.** Log loss penalizes low probability assigned to the actual result, with a larger penalty for confidently wrong forecasts. The Brier score measures the squared gap between forecast probabilities and the result, summed over the three possible outcomes. Lower values are better for both. Outcome accuracy is the fraction of games in which the most probable outcome occurred.

    ### How to read the statistical results

    **Paired comparison.** Score both forecasts on each match and subtract the reference’s log loss from the model’s log loss. A negative average favors the model. The relative reduction expresses the same average as a percentage of the reference’s loss.

    **Confidence interval.** Nearby matchdays can share conditions. The bootstrap resamples whole seven-day blocks within a season, 3,000 times, to estimate the uncertainty in a paired average. The fourteen-day version tests sensitivity to longer clusters. The middle 95% of the resampled averages forms the reported interval. An interval crossing zero is compatible with improvement, deterioration or a zero average difference under this procedure.

    **Statistical significance and Holm correction.** A p-value summarizes how unusual the observed difference would be under a model with zero average difference. Testing many contrasts increases the chance of at least one false positive. Holm’s procedure adjusts for that by applying stricter thresholds across the set of comparisons. Phase 11 uses a 5% cutoff on the adjusted p-values for the original seven-day analysis of each season and evaluation setting. The confidence intervals are nominal, and the extra screens and fourteen-day runs are descriptive checks. Practical importance also depends on the size and stability of a difference.

    **Calibration.** If the forecast assigns a home win about 60% probability to many matches, about 60% of those matches should end in home wins. The reliability plots repeat this comparison for home wins, draws and away wins. The diagonal is perfect agreement. Estimates from bins with few matches are noisier, and the displayed charts omit bins with fewer than five fixtures. Calibration can be good even when accuracy at selecting the single most likely outcome is modest.

    **Source.** [Chronology](../pvb/advanced/validation.py) · [Frozen protocol](../results/advanced/final/evaluation_protocol.md) · [Timing and coverage](../docs/advanced_kalshi_protocol.md)

    ## 3. Original Project Baselines
    """)
    group(
        "Expert picks, favourite and the original logit",
        "Measure how expert picks and the original text-derived features compare with closing odds.",
        "Normalize inverse decimal odds across H/D/A. Fit Denis’s unpenalized multinomial logit on the log odds, then add predicted scores and engineered text measures. His original tone uses a sports-adapted Harvard IV lexicon and his Naive Bayes uses side-marked tokens.",
        "table(frame('picks'))\ntable(frame('original'))\ntable(frame('tone_nb'))",
        "These scores use Denis’s original pipeline and cohorts. Read the text-minus-odds intervals alongside the raw-market scores. The original alias and leave-one-season-out Naive Bayes methods differ from the chronology-controlled features below.",
        "[Scores](../results/text_beyond_odds.csv) · [Picks](../results/picks_vs_favourite.csv) · [Tone and NB](../pvb/features.py)",
    )
    group(
        "Odds movement and historical betting",
        "Check whether closing odds move toward the pick and how original historical simulations performed.",
        "Compare pick probability changes with outcomes of similar early probability and the same H/D/A role. The simulation stakes one unit per qualifying bet. This table uses average closing odds and the original long-shot screen.",
        "table(frame('movement'), labels={'games': 'Publication timing group'})\ntable(frame('backtest'))",
        "Movement can reflect shared public information, and early quote times are estimated. Historical ROI is sensitive to odds and sample size. The intervals and backtest assumptions constrain any trading interpretation.",
        "[Movement](../results/odds_movement.csv) · [Backtest](../results/backtest.csv) · [Definitions](../results/README.md)",
    )
    md("## 4. Market-Aware Machine Learning")
    group(
        "Calibrating a market versus learning its residual",
        "Test whether regularization and an explicit market offset improve development forecasts.",
        "Regularized multinomial regression estimates all logit coefficients. A residual model fixes the log market probabilities as an offset and learns a correction, softmax(log market probability + feature coefficients). Numerical, historical and text slopes can have different L2 penalties.",
        "table(frame('market_ml'))",
        "The residual stays near the market when feature evidence is weak. Illustrative example: a home logit increase of 0.1 changes probabilities 0.50/0.30/0.20 to about 0.525/0.285/0.190 after normalization. Development scores show little room for a generic correction.",
        "[Market models](../pvb/advanced/models.py) · [Scoring](../pvb/advanced/evaluation.py) · [Development results](../results/advanced/early/metrics.csv)",
    )
    md("## 5. Classical NLP")
    group(
        "Global TF-IDF and expert-pick ablations",
        "Measure the incremental value of primary article sections and explicit expert picks.",
        "TF-IDF gives terms more weight when they appear often in a document and less when common across documents. Illustratively, ‘suspended striker’ can matter more than ‘this week’. M3 adds picks to the residual, M4 adds TF-IDF and M5 adds both. The full-text control adds verdict and other sections.",
        "table(frame('classical'))",
        "Global TF-IDF made very small changes in loss and did not improve on the pick model in either timing cohort. Adding the full article did not establish a gain.",
        "[TF-IDF pipeline](../pvb/advanced/preprocessing.py) · [Ablations](../results/advanced/nlp/closing/paired_log_loss.csv)",
    )
    md("## 6. Transformer-Based NLP")
    group(
        "MiniLM and independent text penalties",
        "Check whether semantic vectors improve on sparse term counts when text has its own regularization.",
        "A frozen MiniLM encoder embeds token chunks of primary sections and pools them by token count into a normalized article vector. Illustratively, ‘ruled out’ and ‘unavailable’ can be nearby even with no shared terms. Global pooling can lose the identity of the affected team. M6 and M7 use MiniLM without and with explicit picks.",
        "table(frame('context'))",
        "MiniLM changes were very small and differed by market timing. The checkpoint is pinned. Its historical revision availability and overlap with pretraining articles remain unverified.",
        "[Encoder and cache](../pvb/advanced/embeddings.py) · [Closing scores](../results/advanced/contextual/closing/metrics.csv)",
    )
    md("## 7. Signal Diagnostics")
    group(
        "What the words recover",
        "Separate weak signal extraction from a possible optimizer failure.",
        "Train separate classifiers with different labels. The outcome model predicts the match result. The pick-recovery model predicts what the analyst wrote, even if the analyst was wrong. A third task predicts bookmaker probabilities and measures the share of the gap to a mean-market forecast recovered. Check the optimizer with numerical gradients and deliberately injected synthetic signal.",
        "table(frame('standalone').query(\"timing == 'closing'\"))\ntable(frame('market_recovery').query(\"timing == 'closing'\"))\ntable(frame('gradient'))\ntable(frame('synthetic'))",
        "Standalone text trailed explicit picks and the market on actual match outcomes. The synthetic and gradient checks show that the implementation can recover a planted signal. Pick recovery and market-probability recovery measure different forms of agreement, and incremental forecasting value is assessed separately against actual results.",
        "[Diagnostic design](../results/advanced/diagnostics/report.md) · [Market recovery](../results/advanced/team_historical/closing_market_recovery_metrics.csv)",
    )
    md("## 8. Team-Aware NLP")
    group(
        "Attribution, masking and side contrasts",
        "Test whether preserving which team the words describe improves directional recovery.",
        "Attribute unambiguous sentences to a team using fixture names and role cues. Replace accepted name mentions with TEAM. Illustratively, ‘Team X will miss its captain’ yields a home-side cue when X is the home team. Encode the sides separately and use their difference and mean, along with missing-side flags.",
        """
        recovery = frame('pick_recovery').query("model in ['global_tfidf','global_minilm','side_tfidf','team_minilm']")
        paired_bars(recovery, 'Expert-pick recovery · expanding development folds', col='accuracy',
                    xlabel='Fraction of published expert picks recovered')
        table(recovery, labels={'accuracy': 'Expert-pick recovery accuracy (fraction)'})
        """,
        "Side TF-IDF recovered 52.33% of expert picks early and 52.92% at closing, versus about 44% for global TF-IDF. These percentages count agreement with the published pick. Actual outcome accuracy and log loss are scored in the standalone outcome and residual comparisons. The attribution rules are heuristic and the review sample lacks human sentence labels.",
        "[Text attribution](../pvb/advanced/team_text.py) · [Diagnostics](../results/advanced/team_historical/report.md)",
    )
    md("## 9. Historical Football Features")
    group(
        "Elo, form, venue and rest",
        "Test whether observed team history adds to market forecasts and picks.",
        "Replay results in release order to update Elo, recent form, venue-specific performance and days since the last observed fixture. An unexpected win increases a team’s Elo more than an expected win. In Phase 06B development, later predictions could use earlier validation results once released. Historical Phase 10 and 11 predictions instead query a snapshot built from released development results.",
        "table(frame('history'))",
        "Team history made mixed and small development changes once bookmaker odds and picks were present. In the fixed historical replay, Elo, form and venue records stay at the development cutoff, while elapsed days since the last recorded match grow. That quantity measures time since the last fixture in the frozen record. The historical comparisons apply to that setup. A complete rolling historical replay would update the records after each released result.",
        "[Replay](../pvb/advanced/historical_features.py) · [Scores](../results/advanced/team_historical/report.md)",
    )
    md("## 10. Author Reliability")
    group(
        "Shrunk author history",
        "Check whether weighting prior reporting performance helps the residual.",
        "Track pick correctness, outcome mix and accuracy against market expectations. Shrink author rates toward a prior from other authors using 20 equivalent observations. For example, an author with one correct pick and a 50% population prior receives 11/21, or about 52%. Phase 07 development could incorporate earlier validation picks after their outcomes were released.",
        "table(frame('author'))",
        "The author block slightly worsened pooled Phase 07 linear log loss in both timings. In the Phase 10 and 11 historical replay, author counts and rates reflect released development games only, so they cannot reflect changes in author form and give new authors limited history. These historical comparisons leave a fully updated rolling author model unevaluated.",
        "[Author features](../pvb/advanced/author_features.py) · [Phase 07 scores](../results/advanced/nonlinear/report.md)",
    )
    md("## 11. Nonlinear Machine Learning")
    group(
        "CatBoost, Truncated SVD and market blending",
        "Look for nonlinear interactions and test whether a small weight on the tree forecast helps.",
        "Fit shallow multiclass trees on market features and increasingly rich blocks. Project the sparse side-term matrix onto 32 training-fold SVD components. A blend is (1 − α) times market probabilities plus α times CatBoost probabilities. Illustratively, α = 0.10 gives one tenth of the forecast to the tree model.",
        "table(frame('catboost'))",
        "All unblended candidates trailed the market in pooled development. All five configurations chose α = 0 in both markets, recovering the raw market exactly.",
        "[Nonlinear runner](../pvb/advanced/nonlinear_experiments.py) · [Selection and blends](../results/advanced/nonlinear/report.md)",
    )

    md("## 12. Data Integrity Audit")
    group(
        "Archive verification and Phase 09C review",
        "Determine whether archived content or match pages could introduce post-outcome information.",
        "Verify 44,948 archive pages against the ZIP inventory and reparse with the original extraction rules. Compare normalized text fingerprints, picks and timestamp metadata. Review flagged text in context and check that scoreboard markup lies outside article sections.",
        "table(frame('audit'))",
        "The parser had zero scoreboard intersections. Phase 09C cleared all remaining eligible content cases and left four diagnostic-only cases ambiguous. Later modifications and a November 2026 resave cannot establish what text, picks or bylines were available at each historical cutoff.",
        "[Archive audit](../results/advanced/integrity/report.md) · [Phase 09C](../docs/advanced_human_review.md)",
    )
    md("## 13. Frozen F0–F3 Evaluation")
    group(
        "Frozen early and closing bookmaker benchmarks",
        "Measure the incremental value of each frozen correction on historical football fixtures.",
        "Freeze F0 raw odds, F1 market residual, F2 plus expert pick features and F3 plus side TF-IDF. Refit on released development data for each market timing. The original and A+B+C integrity-screened historical cohorts are separate.",
        """
        strip('Frozen model progression',
              ['F0\\nraw market', 'F1\\nmarket residual', 'F2\\n+ expert picks', 'F3\\n+ side TF-IDF'],
              [gray, blue, blue, teal])
        table(frame('book').query("cohort == 'original'"))
        """,
        "F1 had slightly lower log loss than F0 in each historical bookmaker timing and season. F3 was close to F2 and paired intervals for the text increment spanned zero at both block lengths.",
        "[Freeze](../results/advanced/final/frozen_models.json) · [Phase 08 results](../results/advanced/kalshi/comparative_report.md)",
    )
    md("## 14. Kalshi Integration")
    group(
        "Kickoff transfer, quote quality and common fixtures",
        "Compare forecast quality on identical linked fixtures and test whether a bookmaker-trained correction transfers.",
        "Normalize the three kickoff midpoints when positive and valid. Require maximum spread at most five cents and maximum age at most two hours, then repeat at fifteen minutes. Cutoff is the earlier kickoff timestamp. Substitute Kalshi probabilities for both the correction input and offset, with all learned transformations frozen from bookmaker development.",
        """
        table(frame('coverage'))
        raw = frame('kalshi').query("cohort == 'original' and model == 'F0'").copy()
        raw['season'] = raw['season'].map(season_names)
        fig, ax = plt.subplots(figsize=(7.8, 2.6), layout='constrained')
        delta = raw.pivot(index='season', columns='market', values='log_loss')
        (delta['kalshi'] - delta['bookmaker']).plot.barh(ax=ax, color=amber)
        ax.axvline(0, color=gray, linewidth=.9)
        ax.set(xlabel='Kalshi minus bookmaker log loss', ylabel='', title='Phase 10 · raw market comparison')
        plt.show()
        """,
        "Kalshi had lower raw log loss on both original common cohorts. The 2026/27 result weakened when both quote freshness and longer blocks were applied. Linkage uses settled-outcome agreement, and exact bookmaker capture times and individual Kalshi candle timestamps are unverified.",
        "[Phase 10 report](../results/advanced/kalshi/comparative_report.md) · [Transfer rules](../docs/advanced_kalshi_protocol.md)",
    )
    md("""
    ### Publication timing, reaction and placebo

    **Objective.** Measure whether the market moves toward the expert pick after publication and whether a similar effect appears beforehand.

    **Method.** The original group protocol compares the next 24 hours, publication to kickoff and the previous 24 hours as a placebo. It also specifies separate market calibration tests.

    **Results.** Pending separate group agreement. The Phase 10 forecast comparisons and calibration shown here were completed under their own protocol.

    **Conclusion.** The completed kickoff evaluations assess forecasts. They leave the event-time publication analysis and the original group calibration analysis open.

    **Source.** [Original group plan](../docs/plan.md) · [Original analysis](../pvb/kalshi_analysis.py)
    """)
    md("## 15. Hybrid Models")
    group(
        "H1–H5 and H7 on development",
        "Assess whether Denis-style features, contextual embeddings, team history and author history complement the market and one another.",
        "H1 adds classical features to F2, H2 adds side TF-IDF, H3 adds team MiniLM, and H4 adds history to H2. H5 combines these blocks and adds author reliability. H7 applies fixed CatBoost settings and train-only side TF-IDF SVD to H5’s feature families. H5 omissions isolate each feature block.",
        """
        print(data['hybrid_status'].get('development', 'Development output unavailable.'))
        if not data['hybrid_status'].get('dictionary', False):
            print('Harvard IV tone: pending the original dictionary.')
        dev = frame('hybrid_development_metrics')
        if not dev.empty:
            selected = dev.loc[~dev['model'].str.startswith(('H5_no_', 'Denis_'))].copy()
            selected['timing'] = selected['market']
            selected['model'] = selected['model'].str.replace('_without_tone', ' (no tone)')
            paired_bars(selected, 'Phase 11 · pooled development estimates', reference='F0')
            table(dev.loc[~dev['model'].str.startswith('H5_no_')], ['market','model','matches','log_loss','brier','accuracy'])
            intervals = frame('hybrid_development_bootstrap')
            ablation = intervals.loc[intervals['comparison'].str.contains('H5_no_') &
                                     intervals['block_days'].eq(7)].copy()
            ablation['series'] = ablation['market']
            ablation['contrast'] = ablation['comparison'].str.split(' - ').str[1].str.replace('bookmaker/H5_no_', '') + ' · ' + ablation['market']
            ablation['contrast'] = ablation['contrast'].str.replace('_without_tone', '')
            paired_plot(ablation, 'H5 feature-group ablations · seven-day 95% intervals', 'contrast')
            pre = intervals.loc[intervals['comparison'].str.contains(r'H[12347](?:_without_tone)? - ', regex=True)]
            table(pre, ['market','comparison','block_days','mean_log_loss_difference','relative_improvement_pct',
                        'interval_low','interval_high','approximate_p_holm'])
            f0 = dev.loc[dev['model'].eq('F0')].set_index('market')['log_loss']
            for timing, rows in selected.loc[selected['model'].str.startswith('H')].groupby('market'):
                best = rows.loc[rows['log_loss'].idxmin()]
                print(f"{timing.capitalize()}: lowest hybrid loss {best['model']} {best['log_loss']:.6f}, "
                      f"raw bookmaker {f0[timing]:.6f}.")
        """,
        "H1 without tone had the lowest hybrid log loss for both timings, and both scores were above raw odds. Its changes against F2 were within 0.000014 of zero and both block lengths spanned zero. Under this fixed-state replay, adding history worsened early forecasts, and H7 worsened both timings after Holm. The full Denis recipe remains a separate experiment that needs the original Harvard dictionary.",
        "[Protocol](../docs/advanced_hybrid_protocol.md) · [Metrics](../results/advanced/hybrid/development/metrics.csv) · [Report](../results/advanced/hybrid/report.md)",
    )
    group(
        "H6 · equal-weight market pools",
        "Test whether bookmaker and Kalshi probabilities carry complementary information.",
        "Use either (p + q)/2 or normalized sqrt(p × q) for equal-weight pooling. Reapply the frozen residual and text correction. The pool requires the common cutoff to equal the bookmaker kickoff proxy. Kalshi was unavailable in the development seasons, so no weight was estimated there.",
        """
        print(data['hybrid_status']['historical'])
        if data['hybrid_status']['historical'].startswith('Pending'):
            print('Coverage below is eligible fixture planning only. No Phase 11 historical outcomes were scored.')
            table(frame('planned'))
        else:
            hist = frame('hybrid_evaluation_metrics')
            pool_metrics = hist.query("family == 'market_pool' and cohort == 'original'").copy()
            pool_metrics['season'] = pool_metrics['season'].map(season_names)
            table(pool_metrics, ['season','anchor','model','matches','log_loss','brier','accuracy'])
            historical_intervals = frame('hybrid_evaluation_bootstrap')
            pool = historical_intervals.query(
                "family == 'market_pool' and cohort == 'original' and block_days == 7")
            pool = pool.loc[pool['comparison'].isin([
                'arithmetic/F0 - bookmaker/F0', 'geometric/F0 - bookmaker/F0',
                'arithmetic/F0 - kalshi/F0', 'geometric/F0 - kalshi/F0'])].copy()
            pool['contrast'] = pool['comparison'] + ' · ' + pool['season'].map(season_names)
            pool['series'] = pool['comparison'].str.split('/').str[0]
            paired_plot(pool, 'Phase 11 · equal-weight pools vs both raw markets', 'contrast')
            pool_f0 = historical_intervals.loc[
                historical_intervals['family'].eq('market_pool') &
                historical_intervals['comparison'].isin(pool['comparison'].unique())
            ].copy()
            pool_f0['season'] = pool_f0['season'].map(season_names)
            pool_f0['95% CI'] = [f'[{lo:+.6f}, {hi:+.6f}]' for lo, hi in
                                 zip(pool_f0['interval_low'], pool_f0['interval_high'], strict=True)]
            paired = pool_f0.pivot(index=['season','cohort','comparison'], columns='block_days', values='95% CI')
            paired = paired.rename(columns={7: '7-day 95% CI', 14: '14-day 95% CI'})
            effects = pool_f0.loc[pool_f0['block_days'].eq(7)].set_index(['season','cohort','comparison'])
            table(effects[['mean_log_loss_difference','relative_improvement_pct','approximate_p_holm']]
                  .join(paired).reset_index())
        """,
        "Both raw pools beat raw bookmaker odds on the 2026/27 original cohort after Holm correction, by 0.001741 and 0.001785 log loss. The fourteen-day intervals crossed zero with the 15-minute gate alone. Raw Kalshi had lower log loss and Brier score than either raw pool in both seasons. The F1 and F3 corrections yielded no Holm-significant gain over their own pooled anchors.",
        "[Scored coverage](../results/advanced/hybrid/evaluation/coverage.csv) · [Paired intervals](../results/advanced/hybrid/evaluation/bootstrap.csv) · [Pooling](../pvb/advanced/hybrid_models.py)",
    )
    group(
        "Frozen no-tone hybrids on historical fixtures",
        "Compare feature increments separately by bookmaker timing, then on a common bookmaker–Kalshi cohort at kickoff.",
        "Apply the stored development-only configurations to 2025/26 and 2026/27. The transfer uses the same fitted closing specifications for both market inputs. Each feature comparison uses the same scored fixtures under its reference. All Phase 11 estimates are exploratory.",
        """
        hist = frame('hybrid_evaluation_metrics')
        uncertainty = frame('hybrid_evaluation_bootstrap')
        if not hist.empty:
            scope = frame('hybrid_evaluation_coverage')
            scope['season'] = scope['season'].map(season_names)
            table(scope, ['family','season','cohort','eligible','scored'])
            summary = hist.query("cohort == 'original' and family != 'market_pool'").copy()
            summary = summary.loc[~summary['model'].str.startswith(('H5_no_', 'Denis_'))]
            summary['forecast'] = summary['anchor'] + ' / ' + summary['model'].str.replace('_without_tone',' (no tone)')
            log_loss = summary.pivot(index='forecast', columns=['family','season'], values='log_loss')
            log_loss.columns = [f"{display_values['family'][family]} · {season_names[season]}"
                                for family, season in log_loss.columns]
            table(log_loss.reset_index())
            features = uncertainty.query("family == 'matched_transfer' and cohort == 'original' and block_days == 7").copy()
            for title, pairs in (
                ('Phase 11 · Denis-feature increments', [('H1_without_tone','F2'), ('H5_without_tone','H5_no_denis')]),
                ('Phase 11 · CatBoost versus H5', [('H7_without_tone','H5_without_tone')]),
            ):
                references = {f'{anchor}/{left} - {anchor}/{right}': (anchor, left, right)
                              for anchor in ('bookmaker','kalshi') for left, right in pairs}
                selected = features.loc[features['comparison'].isin(references)].copy()
                selected['series'] = selected['comparison'].str.split('/').str[0]
                selected['contrast'] = (selected['comparison'].str.replace('_without_tone', '')
                                        .str.replace('H5_no_denis', 'H5 without Denis')
                                        .str.replace(r' - [a-z]+/', ' − ', regex=True)
                                        + ' · ' + selected['season'].map(season_names))
                paired_plot(selected, title, 'contrast')
            screened = uncertainty.query("family == 'matched_transfer' and season == '2627' and block_days == 14")
            screened = screened.loc[screened['cohort'].isin(['ko_15m', 'ko_15m_integrity_screened']) &
                                    screened['comparison'].str.contains(r'/H1_without_tone - [a-z]+/F2$')]
            table(screened, ['cohort','comparison','matches','mean_log_loss_difference','interval_low','interval_high'])
        """,
        "H1 versus F2 and H5 versus its no-Denis ablation gave small negative log-loss differences across the original cohorts, with seven-day and fourteen-day intervals spanning zero. Nominal improvements on the 2026/27 matched 15-minute sample lost that distinction under the additional integrity screen. H7 worsened log loss against H5 in every original cohort, with an adjusted p-value of 0.0022 on early bookmaker odds in 2026/27.",
        "[Historical metrics](../results/advanced/hybrid/evaluation/metrics.csv) · [Paired intervals](../results/advanced/hybrid/evaluation/bootstrap.csv)",
    )
    md("## 16. Final Comparative Results")
    group(
        "Same-fixture evidence, uncertainty and calibration",
        "Summarize directly comparable forecasts and check their reliability.",
        "Use the same H/D/A target for each model and market in a cohort. Resample paired fixture-date blocks within season 3,000 times with seed 60108. Seven-day intervals are primary and fourteen-day intervals check sensitivity. Phase 11 applies Holm within its prespecified families. The calibration display omits bins with fewer than five fixtures.",
        """
        comparison = frame('kalshi').query("cohort == 'original'").copy()
        comparison['forecast'] = comparison['market'] + ' / ' + comparison['model']
        paired_scores = comparison.pivot(index='forecast', columns='season', values='log_loss').rename(columns=season_names)
        table(paired_scores.reset_index())
        differences = frame('phase10_intervals').query("cohort == 'original' and block_days == 7").copy()
        differences['contrast'] = differences['comparison'] + ' · ' + differences['season'].map(season_names)
        differences['series'] = differences['comparison'].str.split('/').str[0]
        paired_plot(differences, 'Phase 10 frozen comparisons · seven-day 95% intervals', 'contrast')
        tight = frame('phase10_intervals').query("cohort != 'original' and comparison == 'kalshi/F0 - bookmaker/F0'")
        table(tight)
        calibration = frame('calibration')
        reliability_plot(calibration, ['bookmaker','kalshi'], ['F0','F3'],
                         'Phase 10 · kickoff transfer reliability', market_column='market')
        historical_calibration = frame('hybrid_evaluation_calibration')
        if not historical_calibration.empty:
            pool_calibration = historical_calibration.query("family == 'market_pool' and cohort == 'original'")
            reliability_plot(pool_calibration, ['bookmaker','kalshi','arithmetic','geometric'], ['F0'],
                             'Phase 11 · raw and equal-weight pool reliability on common fixtures')
            historical_intervals = frame('hybrid_evaluation_bootstrap')
            adjusted = historical_intervals.loc[historical_intervals['approximate_p_holm'].lt(.05)].copy()
            adjusted['season'] = adjusted['season'].map(season_names)
            if adjusted.empty:
                print('No Phase 11 historical contrast met the prespecified 5% Holm cutoff.')
            else:
                table(adjusted, ['season','family','comparison','mean_log_loss_difference',
                                 'interval_low','interval_high','approximate_p_holm'])
        """,
        "Frozen F3 versus F2 intervals in Phase 10 span zero in both original common cohorts. The Phase 11 pooling family showed lower 2026/27 log loss for Kalshi F0, arithmetic F0/F3 and geometric F0/F3 versus their bookmaker counterparts after Holm. The only other adjusted finding was the early H7 deterioration versus H5. Reliability diagrams remain descriptive and omission of sparse bins affects visual coverage.",
        "[Common results](../results/advanced/kalshi/evaluation/metrics.csv) · [Robustness](../results/advanced/kalshi/evaluation/robustness.csv) · [Calibration](../results/advanced/kalshi/evaluation/calibration.csv)",
    )
    md("""
    ## 17. Conclusions

    Team attribution recovered expert picks and market information more accurately. Once market probabilities were available, the authorized historical hybrids showed no reliable forecasting gain. The available Denis features tended to help by a few hundred-thousandths of log loss, with nominal gains on one quote-age sensitivity that did not persist under the combined screen.

    Both equal-weight pools improved on raw bookmaker forecasts in the 2026/27 original cohort after Holm correction. Raw Kalshi scored lower than either raw pool in both seasons. Together with the sensitivity results, this leaves complementarity beyond the better single market unestablished. Phase 11 estimates are exploratory because earlier historical results were already known.

    Remaining limits include historical article versions and capture times, imperfect result-release proxies, retrospective linkage and relatively short check-season coverage. The historical team and author results apply to the frozen development snapshot. A prospective evaluation could use time-stamped articles, aligned market quotes and rolling team and author updates based on newly released results. Full Harvard IV tone and the separate group-gated Kalshi work remain pending.

    [Reproduction guide](../docs/advanced_reproduction.md) · [Research handover](../docs/advanced_ml_progress.md)
    """)
    return cells


def execute(cells):
    """Execute every Python cell and capture standard notebook output MIME types."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from unittest.mock import patch

    namespace = {"__name__": "__main__"}
    for index, cell in enumerate((c for c in cells if c["cell_type"] == "code"), 1):
        output = cell["outputs"]

        def flush(stream):
            value = stream.getvalue()
            if value:
                output.append({"output_type": "stream", "name": "stdout", "text": value.splitlines(keepends=True)})
                stream.seek(0)
                stream.truncate()

        def display(value):
            flush(stdout)
            html = value if isinstance(value, str) else value._repr_html_()
            output.append({"output_type": "display_data", "data": {"text/html": html}, "metadata": {}})

        def show():
            flush(stdout)
            for number in plt.get_fignums():
                with BytesIO() as buffer:
                    plt.figure(number).savefig(buffer, format="png", dpi=150, bbox_inches="tight")
                    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                output.append({"output_type": "display_data", "data": {"image/png": encoded}, "metadata": {}})
            plt.close("all")

        namespace["display"] = display
        with StringIO() as stdout, patch.object(plt, "show", show), redirect_stdout(stdout):
            exec(compile("".join(cell["source"]), f"{NOTEBOOK.name} cell {index}", "exec"), namespace)
            flush(stdout)
        cell["execution_count"] = index


def markdown(source):
    """Render the notebook's simple paragraphs, headings, bold labels and links."""
    rendered = []
    for block in source.split("\n\n"):
        text = escape(block.strip())
        if not text:
            continue
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"\[([^\]]+)\]\((\.\./[^()]+)\)", r'<a href="\2">\1</a>', text)
        heading = re.fullmatch(r"(#{1,3}) (.+)", text)
        if heading:
            level = len(heading[1])
            anchor = re.sub(r"[^a-z0-9]+", "-", heading[2].lower()).strip("-")
            rendered.append(f'<h{level} id="{anchor}">{heading[2]}</h{level}>')
        else:
            rendered.append(f"<p>{text}</p>")
    return "\n".join(rendered)


def standalone(cells):
    body, navigation = [], []
    for cell in cells:
        if cell["cell_type"] == "markdown":
            section = markdown("".join(cell["source"]))
            navigation.extend(re.findall(r'<h2 id="([^"]+)">(.+?)</h2>', section))
            body.append(section)
        for out in cell.get("outputs", []):
            if out["output_type"] == "stream":
                body.append(f"<pre>{escape(''.join(out['text']))}</pre>")
            elif "text/html" in out["data"]:
                body.append(f'<div class="table-wrap">{out["data"]["text/html"]}</div>')
            else:
                body.append(f'<figure><img alt="Research chart" src="data:image/png;base64,{out["data"]["image/png"]}"></figure>')
    nav = "".join(f'<li><a href="#{anchor}">{title}</a></li>' for anchor, title in navigation)
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pundits vs Bookies | Advanced ML Research</title>
<style>
:root {color:#193343; background:#f7fafb; font-family:system-ui,sans-serif; line-height:1.55}
body {max-width:1280px; margin:auto; padding:24px; display:grid; grid-template-columns:230px minmax(0,1fr); gap:28px}
main {background:white; padding:clamp(16px,4vw,48px); border:1px solid #dfe8eb; border-radius:12px}
h1 {font-size:clamp(2rem,4vw,3rem); line-height:1.1; max-width:18ch; margin-top:.15em}
h2 {margin-top:2.5rem; border-top:1px solid #dbe7eb; padding-top:.9rem; line-height:1.25}
h3 {font-size:1.13rem; margin-top:1.4rem}
nav {position:sticky; top:20px; align-self:start; max-height:calc(100vh - 40px); overflow:auto; padding-right:8px}
nav strong {display:block; padding:.45rem 0} nav ul {padding:0; list-style:none; margin:0}
nav li {margin:.3rem 0; font-size:.86rem} a {color:#175972; text-underline-offset:.2em}
.table-wrap {overflow:auto; margin:1rem 0}
table {border-collapse:collapse; text-align:left; font-size:.86rem; font-variant-numeric:tabular-nums}
thead {background:#e8f1f3} th, td {padding:.37rem .55rem; white-space:nowrap; border-bottom:1px solid #dfe8eb}
tbody tr:nth-child(even) {background:#f8fafb}
.method-register {width:100%; min-width:40rem; table-layout:fixed}
.method-register th, .method-register td {white-space:normal; vertical-align:top; line-height:1.4}
.method-register th:nth-child(1) {width:17%}
.method-register th:nth-child(2) {width:16%}
.method-register th:nth-child(3) {width:25%}
.method-register th:nth-child(4) {width:23%}
.method-register td:first-child {font-weight:600}
figure {margin:1rem 0; text-align:center} img {max-width:100%; height:auto}
pre {white-space:pre-wrap; padding:.7rem; background:#f1f6f7; border-radius:5px}
@media (max-width:860px) {body {display:block;padding:12px} nav {position:static;max-height:none;padding:0 12px 12px} nav ul {columns:2}}
@media print {body {display:block;padding:0;background:white} nav {display:none} main {border:0;padding:0} figure, tr {break-inside:avoid}}
</style></head><body>
""" + f'<nav aria-label="Contents"><strong>Research contents</strong><ul>{nav}</ul></nav><main>' + "\n".join(body) + "</main></body></html>\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-aggregates", action="store_true")
    args = parser.parse_args(argv)
    if args.refresh_aggregates:
        data = gather(SNAPSHOT.parent)
        SNAPSHOT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cells = content()
    execute(cells)
    document = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11", "file_extension": ".py", "mimetype": "text/x-python"},
    }, "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOK.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    NOTEBOOK.with_suffix(".html").write_text(standalone(cells), encoding="utf-8")
    print(f"Executed {sum(cell['cell_type'] == 'code' for cell in cells)} cells and exported the notebook and HTML.")


if __name__ == "__main__":
    main()
