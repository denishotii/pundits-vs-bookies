"""Refit the existing research configurations once, then substitute the market at inference."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import analysis
from .author_features import author_features, load_author_keys
from .embeddings import CACHE_ROOT, EmbeddingUnavailable, MiniLMEncoder, embed_articles
from .experiments import RESULTS_ROOT
from .historical_features import historical_features, historical_fold
from .kalshi_features import (
    CLASSICAL, author_transfer, chronological_nb, classical_documents, historical_transfer, scaled_author,
)
from .market import CLASS_NAMES, market_probabilities, validate_probabilities
from .models import MarketLogistic, MarketResidual
from .nlp_experiments import PICK_COLUMNS
from .nonlinear_experiments import CAT_BLOCKS, CATBOOST, blend_probabilities, ordered_probabilities, reduce_side_tfidf
from .preprocessing import fit_tfidf, prepare_documents
from .team_text import aligned_articles, side_documents, side_tfidf, team_embeddings

SELECTION_SOURCES = {
    "market_phase03": RESULTS_ROOT / "closing/metadata.json",
    "classical_phase04": RESULTS_ROOT / "nlp/closing/metadata.json",
    "contextual_phase05": RESULTS_ROOT / "contextual/closing/metadata.json",
    "history_phase06": RESULTS_ROOT / "team_historical/metadata.json",
    "nonlinear_phase07": RESULTS_ROOT / "nonlinear/metadata.json",
    "nonlinear_freeze": RESULTS_ROOT / "nonlinear/frozen_models.json",
}
FROZEN_BLOCKS = {"F1": ("market",), "F2": ("market_and_picks",), "F3": ("market_and_picks", "side_tfidf")}
DENIS_BASE = {"Denis_market": (), "Denis_picks": PICK_COLUMNS, "Denis_text": (*PICK_COLUMNS, "legacy_full"),
              "Denis_text_without_tone": (*PICK_COLUMNS, "legacy_partial")}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_configurations(freeze, classical_l2):
    """Read the selected closing settings from their original development manifests."""
    previous = {key: _json(path) for key, path in SELECTION_SOURCES.items()}
    models = {
        "F0": {"kind": "raw"},
        "M1": {"kind": "logistic", "l2": previous["market_phase03"]["selected_l2"]["M1"]},
    }
    for model, blocks in FROZEN_BLOCKS.items():
        penalties = freeze["markets"]["closing"][model]["block_penalties"]
        models[model] = {"kind": "residual", "blocks": dict(zip(blocks, penalties, strict=True))}
    previous_freeze = previous["nonlinear_freeze"]["markets"]["closing"]
    if (models["F1"]["blocks"]["market"] != previous_freeze["market_l2"]
            or models["F2"]["blocks"]["market_and_picks"] != previous_freeze["market_picks_l2"]):
        raise ValueError("Phase 07 and Phase 08 frozen closing penalties disagree")

    old = previous["classical_phase04"]
    for name, numeric in (("M4_phase04", "market"), ("M5_phase04", "market_and_picks")):
        weight = old["text_block_weight"]
        l2 = old["selected_l2"][name[:2]]
        models[name] = {"kind": "residual", "blocks": {numeric: l2, "global_tfidf": l2 / weight ** 2}}
    contextual = previous["contextual_phase05"]["selected_penalties"]
    for name, numeric, text in (("M4", "market", "global_tfidf"), ("M5", "market_and_picks", "global_tfidf"),
                                ("M6", "market", "global_minilm"), ("M7", "market_and_picks", "global_minilm")):
        l2 = contextual[name]
        models[name] = {"kind": "residual", "blocks": {numeric: l2["numerical_l2"], text: l2["text_l2"]}}

    phase06 = previous["history_phase06"]["market"]["closing"]["selected_penalties"]
    phase07 = previous["nonlinear_phase07"]["markets"]["closing"]
    for source, keys in (
        (phase06, ("market_picks_team_minilm", "market_history", "market_history_picks",
                   "market_history_picks_team_text")),
        (phase07["linear"], ("linear_picks_author", "linear_history_picks_author")),
    ):
        for name in keys:
            models[name] = {"kind": "residual", "blocks": source[name]}
    if classical_l2 is not None:
        models["classical_nlp"] = {"kind": "residual", "blocks": {
            **models["F2"]["blocks"], "classical": classical_l2,
        }}
    for name, columns in DENIS_BASE.items():
        models[name] = {"kind": "denis", "columns": columns, "C": "infinite", "tol": 1e-10, "max_iter": 10_000}
    for block, configuration in phase07["catboost_and_blend"].items():
        models[f"cat_{block}"] = {"kind": "catboost", "blocks": CAT_BLOCKS[block],
                                 "parameters": {**CATBOOST, **configuration["parameters"]}}
        models[f"blend_{block}"] = {"kind": "blend", "model": f"cat_{block}", "alpha": configuration["alpha"]}
    return models


def market_blocks(train_book, picks, train, valid, evaluation_markets):
    """Fit numerical scaling on bookmaker training rows and transform each market independently."""
    def raw(probabilities, rows):
        log = np.log(validate_probabilities(probabilities, positive=True))
        return {"market": log, "market_and_picks": np.column_stack((log, picks[rows])),
                "book": np.column_stack((probabilities, log))}

    training = raw(train_book, train)
    held = {name: raw(values, valid) for name, values in evaluation_markets.items()}
    for key in ("market", "market_and_picks"):
        scaler = StandardScaler().fit(training[key])
        training[key] = scaler.transform(training[key])
        for blocks in held.values():
            blocks[key] = scaler.transform(blocks[key])
    return training, held


def matrix(blocks, names):
    parts = [blocks[name] for name in names]
    if len(parts) == 1:
        return parts[0]
    if any(sparse.issparse(part) for part in parts):
        return sparse.hstack(parts, format="csr")
    return np.column_stack(parts)


@dataclass
class FeatureInputs:
    metadata: pd.DataFrame
    numerical: pd.DataFrame
    global_text: pd.Series
    side_text: tuple
    static: dict
    legacy: pd.DataFrame
    nb: pd.Series
    author_keys: pd.Series
    history: pd.DataFrame
    unavailable: dict
    provenance: dict


def prepare_features(metadata, numerical, sections, development_sides, matches_path, previews_path,
                     dictionary, history, work_cache):
    """Prepare fixture-local raw features, with separate caches for held embedding queries."""
    from .final_evaluation import DEVELOPMENT

    dev_ids = metadata.index[metadata["season"].isin(DEVELOPMENT)]
    hold_ids = metadata.index.difference(dev_ids, sort=False)
    articles = aligned_articles(metadata, matches_path, previews_path)
    by_partition = [(dev_ids, development_sides.reindex(dev_ids), CACHE_ROOT)]
    if not hold_ids.empty:
        held = side_documents(articles.loc[hold_ids], sections.loc[hold_ids], work_cache / "side_attribution.json.gz")
        by_partition.append((hold_ids, held, work_cache))
    side_text = tuple(pd.concat([prepare_documents(getattr(sides, name)) for _, sides, _ in by_partition])
                      .loc[metadata.index] for name in ("home", "away"))
    legacy, nb = classical_documents(articles, sections, dictionary)
    static, unavailable = {}, {}
    if not dictionary.is_file():
        unavailable["legacy_full"] = "The local Harvard IV dictionary is missing"
    provenance = {"attribution": [sides.fingerprint for _, sides, _ in by_partition]}
    try:
        encoder = MiniLMEncoder(CACHE_ROOT / "model", local_files_only=True)
    except EmbeddingUnavailable as error:
        unavailable.update({name: str(error) for name in ("global_minilm", "team_minilm")})
    else:
        global_vectors, side_vectors, diagnostics = [], [], []
        for ids, sides, cache in by_partition:
            # Existing development caches are reused. Held inputs write to a new private cache.
            global_result = embed_articles(sections.loc[ids], encoder, cache / "articles.sqlite3")
            side, team_stats = team_embeddings(sides, encoder, cache / "phase06b_team.sqlite3")
            global_vectors.append(global_result.vectors)
            side_vectors.append(pd.DataFrame(side, index=ids))
            diagnostics.append({"global": global_result.statistics, "team": team_stats})
        for name, vectors in (("global_minilm", global_vectors), ("team_minilm", side_vectors)):
            static[name] = pd.concat(vectors, verify_integrity=True).loc[metadata.index].to_numpy(dtype=float)
        provenance.update(encoder=encoder.config, embedding_runtime=encoder.runtime, embedding_partitions=diagnostics)
    return FeatureInputs(metadata, numerical, prepare_documents(sections), side_text, static, legacy, nb,
                         load_author_keys(previews_path, metadata.index), history, unavailable, provenance)


def partition_blocks(inputs, train, valid, labels, train_book, evaluation_markets):
    metadata = inputs.metadata
    training_meta, evaluation_meta = (metadata.iloc[rows] for rows in (train, valid))
    if (not labels.index.equals(training_meta.index) or training_meta.index.isin(evaluation_meta.index).any()
            or training_meta["outcome_available_at"].max() >= evaluation_meta["prediction_at"].min()):
        raise ValueError("Only aligned, released development outcomes may train a prediction partition")
    picks = inputs.numerical[list(PICK_COLUMNS)].to_numpy(dtype=float)
    training, held = market_blocks(train_book, picks, train, valid, evaluation_markets)
    vectors, global_train = fit_tfidf(inputs.global_text.iloc[train])
    _, side_train, side_valid = side_tfidf(inputs.side_text, train, valid)
    shared = {
        "global_tfidf": (global_train, vectors.transform(inputs.global_text.iloc[valid])),
        "side_tfidf": (side_train, side_valid),
        "team_text_svd": tuple(reduce_side_tfidf(side_train, side_valid)),
        "picks": (picks[train], picks[valid]),
        **{name: (p[train], p[valid]) for name, p in inputs.static.items()},
    }
    for name, values in zip(PICK_COLUMNS, picks.T, strict=True):
        shared[name] = (values[train, None], values[valid, None])

    training_numerical = inputs.numerical.iloc[train]
    train_keys, held_keys = (inputs.author_keys.iloc[rows] for rows in (train, valid))
    authors = author_features("closing", training_meta, train_keys, training_numerical, labels)
    held_authors = author_transfer(train_keys, held_keys, training_numerical, labels, train_book)
    shared["author"] = scaled_author(authors, held_authors)

    history = inputs.history.loc[inputs.history["season"].isin(training_meta["season"])]
    released = history.loc[history["result_available_at"].lt(evaluation_meta["prediction_at"].min())]
    train_history = historical_features(training_meta, released)
    valid_history = historical_transfer(evaluation_meta, released)
    history_features = pd.concat((train_history, valid_history), verify_integrity=True)
    shared["history"] = historical_fold(history_features, np.arange(len(train)), len(train) + np.arange(len(valid)))

    nb = chronological_nb(metadata, inputs.nb, train, valid, labels)
    measures = list(CLASSICAL[:-2])
    shared["legacy_partial"] = tuple(np.column_stack((inputs.legacy.iloc[rows][measures], scores))
                                     for rows, scores in zip((train, valid), nb, strict=True))
    classical = shared["legacy_partial"]
    if "legacy_full" not in inputs.unavailable:
        shared["legacy_full"] = tuple(np.column_stack((inputs.legacy.iloc[rows]["tone_diff"], values))
                                      for rows, values in zip((train, valid), classical, strict=True))
        classical = shared["legacy_full"]
    scaler = StandardScaler().fit(classical[0])
    shared["classical"] = tuple(scaler.transform(part) for part in classical)
    for name, (fit, query) in shared.items():
        training[name] = fit
        for blocks in held.values():
            blocks[name] = query
    return training, held


def predict_models(configurations, training, held, train_book, evaluation_markets, labels, unavailable):
    """Fit every model on the same bookmaker training rows and reuse each fit across markets."""
    y = labels.to_numpy()
    forecasts = {market: {} for market in held}
    status = {}
    for name, config in configurations.items():
        start = perf_counter()
        kind = config["kind"]
        names = tuple(config.get("blocks", ()))
        if kind == "denis":
            names = tuple(config["columns"])
        missing = [block for block in names if block not in training]
        if missing:
            status[name] = {"status": "unavailable", "reason": "; ".join(unavailable[block] for block in missing)}
            continue

        details = {"status": "complete"}
        if kind == "raw":
            result = evaluation_markets
        elif kind == "blend":
            base = config["model"]
            alpha = config["alpha"]
            if alpha == 0:
                result = evaluation_markets
            elif status[base]["status"] == "complete":
                result = {key: blend_probabilities(p, forecasts[key][base].to_numpy(), alpha)
                          for key, p in evaluation_markets.items()}
            else:
                status[name] = status[base].copy()
                continue
        elif kind == "logistic":
            model = MarketLogistic(config["l2"]).fit(train_book, y)
            details.update(asdict(model.convergence_))
            result = {key: model.predict_proba(p) for key, p in evaluation_markets.items()}
        elif kind == "residual":
            blocks = tuple((training[block].shape[1], config["blocks"][block]) for block in names)
            model = MarketResidual(1.0, standardize=False).fit(
                train_book, y, matrix(training, names), block_penalties=blocks,
            )
            details.update(asdict(model.convergence_))
            result = {key: model.predict_proba(p, matrix(held[key], names)) for key, p in evaluation_markets.items()}
        elif kind == "denis":
            # Same estimator and unscaled log-market inputs as analysis.fit_and_predict.
            model = make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, tol=config["tol"],
                                                                       max_iter=config["max_iter"]))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(np.column_stack((np.log(train_book), *(training[block] for block in names))), y)
            details.update(converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
                           iterations=int(model[-1].n_iter_[0]))
            result = {key: model.predict_proba(np.column_stack((np.log(p), *(held[key][block] for block in names))))
                      for key, p in evaluation_markets.items()}
        elif kind == "catboost":
            try:
                from catboost import CatBoostClassifier
            except (ImportError, OSError) as error:
                status[name] = {"status": "unavailable", "reason": f"CatBoost could not load: {error}"}
                continue
            model = CatBoostClassifier(**config["parameters"]).fit(matrix(training, names), y)
            details.update(completed_iterations=int(model.tree_count_))
            result = {key: ordered_probabilities(model.classes_, model.predict_proba(matrix(blocks, names)))
                      for key, blocks in held.items()}
        else:
            raise ValueError(f"Unknown model kind {kind!r}")

        if details.get("converged") is False:
            if name in FROZEN_BLOCKS:
                raise RuntimeError(f"Frozen model {name} did not converge: {details}")
            status[name] = {**details, "status": "nonconverged", "seconds": perf_counter() - start}
            continue
        status[name] = {**details, "seconds": perf_counter() - start}
        for key, forecast in result.items():
            forecasts[key][name] = pd.DataFrame(validate_probabilities(forecast), columns=CLASS_NAMES)
    return forecasts, status
