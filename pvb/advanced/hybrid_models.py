"""Prespecified Phase 11 hybrids and common-fixture inference."""

from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .author_features import author_features
from .diagnostic_metrics import date_block_bootstrap, paired_summary
from .evaluation import evaluate_predictions
from .final_evaluation import BLOCK_DAYS
from .historical_features import historical_features, historical_fold
from .kalshi_features import CLASSICAL, author_transfer, chronological_nb, historical_transfer, scaled_author
from .kalshi_models import DENIS_BASE, FROZEN_BLOCKS, market_blocks, predict_models
from .kalshi_reporting import holm
from .market import validate_probabilities
from .nonlinear_experiments import CATBOOST, reduce_side_tfidf
from .nlp_experiments import PICK_COLUMNS
from .team_text import side_tfidf

CORE = ("market_and_picks", "classical")
RICH = (*CORE, "side_tfidf", "team_minilm", "history", "author")
ABLATIONS = {
    "H5_no_author": "author", "H5_no_history": "history", "H5_no_minilm": "team_minilm",
    "H5_no_tfidf": "side_tfidf", "H5_no_denis": "classical",
}
REFERENCES = {
    "F1": "F0", "F2": "F1", "F3": "F2",
    "H1": "F2", "H2": "H1", "H3": "H2", "H4": "H2", "H5": "H4", "H7": "H5",
    "Denis_market": "F0", "Denis_picks": "Denis_market", "Denis_text": "Denis_picks",
    "Denis_text_without_tone": "Denis_picks",
}


def configurations(freeze, phase06, phase07, market, classical_l2, has_tone):
    """Reuse selected marginal block penalties and the frozen shallow tree candidate."""
    frozen = freeze["markets"][market]
    models = {"F0": {"kind": "raw"}}
    for model, blocks in FROZEN_BLOCKS.items():
        models[model] = {"kind": "residual", "blocks": dict(zip(blocks, frozen[model]["block_penalties"], strict=True))}
    penalties = {
        **models["F3"]["blocks"],
        "classical": classical_l2,
        "history": phase06["market"][market]["selected_penalties"]["market_history_picks"]["history"],
        "team_minilm": phase06["market"][market]["selected_penalties"]["market_picks_team_minilm"]["team_minilm"],
        "author": phase07["markets"][market]["linear"]["linear_picks_author"]["author"],
    }
    hybrid_blocks = {
        "H1": CORE, "H2": (*CORE, "side_tfidf"), "H3": (*CORE, "side_tfidf", "team_minilm"),
        "H4": (*CORE, "side_tfidf", "history"), "H5": RICH,
        **{name: tuple(block for block in RICH if block != omit) for name, omit in ABLATIONS.items()},
    }
    for model, blocks in hybrid_blocks.items():
        name = f"{model}_without_tone" if "classical" in blocks and not has_tone else model
        models[name] = {"kind": "residual", "blocks": {block: penalties[block] for block in blocks}}
    candidate = phase07["markets"][market]["catboost_and_blend"]["E"]["parameters"]
    models["H7" if has_tone else "H7_without_tone"] = {
        "kind": "catboost", "blocks": ("book", "picks", "classical", "team_text_svd", "team_minilm", "history", "author"),
        "parameters": {**CATBOOST, **candidate},
    }
    models.update({name: {"kind": "denis", "columns": columns, "tol": 1e-10, "max_iter": 10_000}
                   for name, columns in DENIS_BASE.items()})
    return models


def select_inputs(inputs, metadata, numerical):
    """Reuse fixture-local features with market-specific chronology and odds."""
    ids = metadata.index
    rows = inputs.metadata.index.get_indexer(ids)
    if (rows < 0).any() or not numerical.index.equals(ids):
        raise ValueError("Hybrid features must align to the requested market cohort")
    return replace(inputs, metadata=metadata, numerical=numerical,
                   side_text=tuple(part.loc[ids] for part in inputs.side_text),
                   static={name: values[rows] for name, values in inputs.static.items()},
                   legacy=inputs.legacy.loc[ids], nb=inputs.nb.loc[ids], author_keys=inputs.author_keys.loc[ids])


def partition(inputs, market, train, valid, labels, train_book, evaluation_markets):
    metadata = inputs.metadata
    fit, query = metadata.iloc[train], metadata.iloc[valid]
    if (not labels.index.equals(fit.index) or not fit.index.intersection(query.index).empty
            or fit["outcome_available_at"].max() >= query["prediction_at"].min()):
        raise ValueError("Hybrid models require aligned, released training labels and disjoint queries")
    numerical = inputs.numerical
    picks = numerical[list(PICK_COLUMNS)].to_numpy(dtype=float)
    training, held = market_blocks(train_book, picks, train, valid, evaluation_markets)
    _, side_train, side_valid = side_tfidf(inputs.side_text, train, valid)
    shared = {
        "side_tfidf": (side_train, side_valid),
        "team_text_svd": reduce_side_tfidf(side_train, side_valid),
        "picks": (picks[train], picks[valid]),
        **{name: (p[train], p[valid]) for name, p in inputs.static.items() if name == "team_minilm"},
        **{name: (values[train, None], values[valid, None])
           for name, values in zip(PICK_COLUMNS, picks.T, strict=True)},
    }
    keys = inputs.author_keys
    training_numerical = numerical.iloc[train]
    train_author = author_features(market, fit, keys.iloc[train], training_numerical, labels)
    valid_author = author_transfer(keys.iloc[train], keys.iloc[valid], training_numerical, labels, train_book)
    shared["author"] = scaled_author(train_author, valid_author)

    history = inputs.history
    released = history.loc[history["season"].isin(fit["season"])
                           & history["result_available_at"].lt(query["prediction_at"].min())]
    states = pd.concat((historical_features(fit, released), historical_transfer(query, released)), verify_integrity=True)
    shared["history"] = historical_fold(states, np.arange(len(train)), len(train) + np.arange(len(valid)))

    nb = chronological_nb(metadata, inputs.nb, train, valid, labels)
    shared["legacy_partial"] = tuple(np.column_stack((inputs.legacy.iloc[rows][list(CLASSICAL[:-2])], values))
                                     for rows, values in zip((train, valid), nb, strict=True))
    classical = shared["legacy_partial"]
    if "legacy_full" not in inputs.unavailable:
        shared["legacy_full"] = tuple(np.column_stack((inputs.legacy.iloc[rows]["tone_diff"], values))
                                      for rows, values in zip((train, valid), classical, strict=True))
        classical = shared["legacy_full"]
    scaler = StandardScaler().fit(classical[0])
    shared["classical"] = tuple(scaler.transform(part) for part in classical)
    for name, (fit_values, query_values) in shared.items():
        training[name] = fit_values
        for blocks in held.values():
            blocks[name] = query_values
    return training, held


def forecast(inputs, market, configurations, train, valid, labels, training_book, evaluation_markets):
    training, held = partition(inputs, market, train, valid, labels, training_book, evaluation_markets)
    predictions, status = predict_models(
        configurations, training, held, training_book, evaluation_markets, labels, inputs.unavailable,
    )
    ids = inputs.metadata.index[valid]
    return {f"{anchor}/{model}": p.set_axis(ids) for anchor, models in predictions.items()
            for model, p in models.items()}, status


def probability_pools(bookmaker, kalshi):
    book, kal = (validate_probabilities(p, positive=True) for p in (bookmaker, kalshi))
    if book.shape != kal.shape:
        raise ValueError("Pooling requires the same fixtures in both markets")
    geometric = np.sqrt(book * kal)
    return {"arithmetic": (book + kal) / 2, "geometric": geometric / geometric.sum(axis=1, keepdims=True)}


def comparisons(predictions):
    """Expand the fixed contrasts only where both specifications are available."""
    pairs = []
    for model in predictions:
        anchor, name = model.split("/")
        if anchor in {"arithmetic", "geometric"}:
            for reference in (f"{anchor}/F0", f"bookmaker/{name}", f"kalshi/{name}"):
                if reference != model:
                    pairs.append((model, reference))
            if name == "F3":
                pairs.append((model, f"{anchor}/F1"))
            continue
        base = name.removesuffix("_without_tone") if name.startswith("H") else name
        if base in REFERENCES:
            choices = (f"{REFERENCES[base]}_without_tone", REFERENCES[base]) if name != base else (REFERENCES[base],)
            pairs.extend((model, f"{anchor}/{ref}") for ref in choices if f"{anchor}/{ref}" in predictions)
        if base == "H5":
            for removed in ABLATIONS:
                refs = (removed, f"{removed}_without_tone")
                pairs.extend((model, f"{anchor}/{ref}") for ref in refs)
        if name == "Denis_text":
            pairs.extend((model, f"{anchor}/{ref}") for ref in ("Denis_text_without_tone", "F3", "H2"))
        if anchor == "kalshi":
            pairs.append((model, f"bookmaker/{name}"))
    return [(left, right) for left, right in dict.fromkeys(pairs) if left in predictions and right in predictions]


def scores(target, predictions, metadata, *, adjust=True, inference=True):
    """Score common IDs and use nominal block CIs plus a prespecified Holm family."""
    if any(not p.index.equals(target.index) for p in predictions.values()):
        raise ValueError("Every hybrid forecast must have the exact same ordered fixture IDs")
    reference = "bookmaker/F0"
    evaluated = evaluate_predictions(target, {("M0" if key == reference else key): value
                                              for key, value in predictions.items()})
    for table in (evaluated.metrics, evaluated.calibration):
        name = table.pop("model").replace({"M0": reference})
        table[["anchor", "model"]] = name.str.split("/", expand=True)
    if not inference:
        return {"metrics": evaluated.metrics, "calibration": evaluated.calibration}
    losses = evaluated.paired_log_loss.rename(columns={"M0": reference})
    raw_loss = evaluated.metrics.iloc[0]["log_loss"]
    paired_rows, differences = [], {}
    for model, base in comparisons(predictions):
        key = f"{model} - {base}"
        delta = differences[key] = losses[model] - losses[base]
        mean = delta.mean()
        paired_rows.append({"comparison": key, **paired_summary(delta),
                            "relative_improvement_pct": -100 * mean / (raw_loss + losses[base].mean())})
    paired = pd.DataFrame(paired_rows).rename(columns={"mean": "mean_log_loss_difference"})
    if not differences:
        return {"metrics": evaluated.metrics, "calibration": evaluated.calibration}
    intervals = []
    keys = list(differences)
    for days in BLOCK_DAYS:
        for start in range(0, len(keys), 12):
            batch = {key: differences[key] for key in keys[start:start + 12]}
            intervals.append(date_block_bootstrap(pd.DataFrame(batch), metadata, days))
    bootstrap = pd.concat(intervals, ignore_index=True).merge(paired, on="comparison", validate="many_to_one")
    bootstrap["approximate_p_holm"] = np.nan
    if adjust:
        primary = bootstrap["block_days"].eq(7)
        z = bootstrap.loc[primary, "mean_log_loss_difference"].abs().div(
            bootstrap.loc[primary, "bootstrap_se"].replace(0, np.nan))
        bootstrap.loc[primary, "approximate_p_holm"] = holm(z.map(lambda value: 2 * NormalDist().cdf(-value)))
    return {"metrics": evaluated.metrics, "calibration": evaluated.calibration, "bootstrap": bootstrap}
