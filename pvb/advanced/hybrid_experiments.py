"""Run Phase 11 development, or validate a new approval before historical scoring."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .. import features as legacy, sentiment
from .embeddings import _fingerprint, CACHE_ROOT
from .final_evaluation import (
    FREEZE_SHA256, HOLDOUTS, _development_inputs, _file_hash, _integrity_cohort, _json_hash, _load_inputs, _read_outcomes,
    _training_rows, load_freeze,
)
from .hybrid_models import configurations, forecast, probability_pools, scores, select_inputs
from .kalshi_dataset import load_transfer
from .kalshi_experiments import (
    OUTPUT as PHASE10, ROOT, Paths, _development_cache_hashes, _development_hashes, _group_proposal, _read_json,
    _reviewed_inputs, _validate_approval, _verified_development, _write_json, integrity_screen, qualified_cohorts,
)
from .kalshi_models import SELECTION_SOURCES, prepare_features
from .market import market_probabilities
from .nlp_experiments import BLAS_THREADS
from .validation import chronological_folds

OUTPUT = PHASE10.parent / "hybrid"
PROTOCOL = ROOT / "docs/advanced_hybrid_protocol.md"
WORK_CACHE = CACHE_ROOT / "phase11_hybrid"


def dictionary_manifest(path):
    if not path.is_file():
        return {"available": False, "reason": "Original Harvard inqtabs.txt is unavailable"}
    required = ("Entry", "Positiv", "Negativ")
    table = pd.read_csv(path, sep="\t", usecols=list(required), dtype=str, keep_default_na=False)
    if len(table) != 11788 or not table["Entry"].str.strip().ne("").all():
        raise ValueError("Expected the original 11,788-entry General Inquirer table")
    counts = {name: int(table[name].eq(name).sum()) for name in required[1:]}
    if any(not count or not table[name].isin(("", name)).all() for name, count in counts.items()):
        raise ValueError("Invalid Harvard General Inquirer polarity columns")
    positive, negative = sentiment.word_lists(path)
    return {"available": True, "sha256": _file_hash(path), "rows": len(table), "columns": list(required),
            "tagged_entries": counts, "adapted_positive": len(positive), "adapted_negative": len(negative)}


def reproduce_original(paths, output):
    """Run Denis's original feature builder to an isolated, private destination."""
    dictionary = dictionary_manifest(paths.dictionary)
    if not dictionary["available"]:
        raise FileNotFoundError(dictionary["reason"])
    destination = output / "private/original_features"
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "original_features"
        stage.mkdir()
        with patch.multiple(legacy, PREVIEWS_CSV=paths.previews, FOOTBALL_CSV=paths.matches,
                            FEATURES_CSV=stage / "features.csv"), patch.object(sentiment, "HARVARD_FILE", paths.dictionary):
            result = legacy.build()
        _write_json(stage / "metadata.json", {"rows": len(result), "dictionary": dictionary,
                     "features_sha256": _file_hash(stage / "features.csv"),
                     "saved_original_features_sha256": _file_hash(paths.features),
                     "features_byte_identical": _file_hash(stage / "features.csv") == _file_hash(paths.features),
                     "specification": "original retrospective feature builder, excluded from chronological benchmarks"})
        stage.rename(destination)


def load_configurations(freeze, has_tone):
    phase06 = _read_json(SELECTION_SOURCES["history_phase06"])
    phase07 = _read_json(SELECTION_SOURCES["nonlinear_phase07"])
    old = _read_json(PHASE10 / "development/metadata.json")
    return {market: configurations(freeze, phase06, phase07, market, old["classical_l2"], has_tone)
            for market in ("early", "closing")}


def binding(paths):
    inherited = _development_hashes(paths)
    inherited.update({
        "phase11_sources": {name: _file_hash(ROOT / f"pvb/advanced/{name}.py")
                            for name in ("hybrid_experiments", "hybrid_models")},
        "phase10_development_manifest": _file_hash(PHASE10 / "development/metadata.json"),
        "development_caches": _development_cache_hashes(),
        "protocol": _file_hash(PROTOCOL),
    })
    return inherited


def _write_tables(destination, tables, manifest):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / destination.name
        stage.mkdir()
        for name, values in tables.items():
            pd.concat(values, ignore_index=True).to_csv(stage / f"{name}.csv", index=False)
        _write_json(stage / "metadata.json", manifest)
        stage.rename(destination)


def _collect(tables, result, **scope):
    for name, table in result.items():
        tables.setdefault(name, []).append(table.assign(**scope))


@threadpool_limits.wrap(limits=BLAS_THREADS, user_api="blas")
def run_development(paths, output):
    destination = output / "development"
    if destination.exists():
        raise FileExistsError(destination)
    freeze = load_freeze()
    dictionary = dictionary_manifest(paths.dictionary)
    configs = load_configurations(freeze, dictionary["available"])
    (metadata, numerical, sections, labels), sides, history, history_hash = _verified_development(paths, freeze)
    raw = prepare_features(metadata, numerical, sections, sides, paths.matches, paths.previews, paths.dictionary,
                           history, WORK_CACHE)
    verified, _ = _development_inputs(freeze, paths.matches, paths.previews)
    source_binding = binding(paths)
    tables, statuses = {}, {}
    for market in configs:
        metadata, numerical, sections, labels = verified[market]
        inputs = select_inputs(raw, metadata, numerical)
        book = market_probabilities(numerical, market)
        folds, chronology = chronological_folds(metadata.reset_index())
        statuses[market] = {}
        all_predictions = []
        for (train, valid), season in zip(folds, chronology["validation_season"], strict=True):
            p, statuses[market][season] = forecast(inputs, market, configs[market], train, valid, labels.iloc[train],
                                                  book[train], {"bookmaker": book[valid]})
            all_predictions.append(p)
            ids = p["bookmaker/F0"].index
            _collect(tables, {"fold_metrics": scores(labels.loc[ids], p, metadata.loc[ids], inference=False)["metrics"]},
                     market=market, season=season)
            print(f"{market}, {season}: {len(train)} training, {len(valid)} validation", flush=True)
        same_models = set.intersection(*(set(p) for p in all_predictions))
        pooled = {name: pd.concat([p[name] for p in all_predictions], verify_integrity=True)
                  for name in all_predictions[0] if name in same_models}
        ids = pooled["bookmaker/F0"].index
        _collect(tables, scores(labels.loc[ids], pooled, metadata.loc[ids]), market=market)
        _collect(tables, {"chronology": chronology}, market=market)
    if binding(paths) != source_binding:
        raise ValueError("Phase 11 development inputs changed during evaluation")
    manifest = {"status": "complete", "holdout_outcomes_evaluated": False, "freeze_sha256": FREEZE_SHA256,
                "binding": source_binding, "dictionary": dictionary, "configuration": configs,
                "historical_input_sha256": history_hash, "feature_provenance": raw.provenance, "fit_status": statuses}
    _write_tables(destination, tables, manifest)


def _history_scope(paths, output):
    frozen, audit, review, dates_hash = _reviewed_inputs(paths)
    development_file = output / "development/metadata.json"
    development = _read_json(development_file)
    current = binding(paths)
    configs = load_configurations(frozen, dictionary_manifest(paths.dictionary)["available"])
    if (development["holdout_outcomes_evaluated"] is not False or development["binding"] != current
            or _json_hash(development["configuration"]) != _json_hash(configs)):
        raise ValueError("The completed Phase 11 development run differs from current inputs or specifications")

    transfer = load_transfer(paths.matches, paths.previews, paths.kalshi, paths.kalshi_markets)
    screened, _ = integrity_screen(transfer.metadata, audit, paths.dates)
    transfer_masks = qualified_cohorts(transfer.metadata, screened)
    compatible = transfer.metadata["prediction_at"].eq(transfer.metadata["kickoff"])
    transfer_screens = {name: mask for name, mask in transfer_masks.items()}
    pool_screens = {name: mask & compatible for name, mask in transfer_masks.items()}
    books, cohorts = {}, {}
    for market in configs:
        books[market] = data = _load_inputs(market, HOLDOUTS, paths.matches, paths.previews)
        ids = data.metadata.index
        screened_ids, _ = _integrity_cohort(audit, market, ids, review["exclude_if_any"][market])
        cohorts[f"bookmaker_{market}"] = (data.metadata, {"original": pd.Series(True, index=ids),
                                                          "integrity_screened": pd.Series(ids.isin(screened_ids), index=ids)})
    cohorts["matched_transfer"] = (transfer.metadata, transfer_screens)
    cohorts["market_pool"] = (transfer.metadata, pool_screens)
    counts = []
    for family, (metadata, masks) in cohorts.items():
        for season in HOLDOUTS:
            for cohort, mask in masks.items():
                ids = metadata.index[metadata["season"].eq(season) & mask]
                counts.append({"family": family, "season": season, "cohort": cohort, "eligible": len(ids),
                               "ids_sha256": _fingerprint(ids.tolist())})
    fingerprints = {**current, "audit_sha256": review["audit_sha256"], "review_sha256": _file_hash(paths.review),
                    "timestamp_sidecar_sha256": dates_hash, "kalshi_sha256": _file_hash(paths.kalshi),
                    "kalshi_market_metadata_sha256": (_file_hash(paths.kalshi_markets)
                                                       if paths.kalshi_markets.is_file() else None),
                    "development_manifest_sha256": _file_hash(development_file), "cohorts": counts}
    draft = {"status": "proposed", "approved_by": None, "approved_at": None, "experiment": "phase11-hybrids-v1",
             "phase08_freeze_sha256": FREEZE_SHA256, "protocol_sha256": current["protocol"],
             "input_sha256": _json_hash(fingerprints), "configuration_sha256": _json_hash(configs)}
    return draft, frozen, configs, books, transfer, cohorts, fingerprints


def plan(paths, output):
    draft, _, configs, _, _, _, fingerprints = _history_scope(paths, output)
    _write_json(output / "historical_approval.proposed.json", draft)
    _write_json(output / "model_configurations.json", configs)
    _write_json(output / "group_approval.proposed.json", {**_group_proposal(paths), "group_agreed": None})
    _write_json(output / "plan.json", {"status": "pending_approval", "holdout_outcomes_evaluated": False,
                                     "binding": fingerprints})
    pd.DataFrame(fingerprints["cohorts"]).drop(columns="ids_sha256").to_csv(output / "planned_coverage.csv", index=False)
    print(f"Phase 11 historical and separate group drafts saved in {output}", flush=True)


def _historical_forecasts(paths, frozen, configs, books, transfer):
    _, _, history, _ = _verified_development(paths, frozen)
    development, sides = _development_inputs(frozen, paths.matches, paths.previews)
    predictions, statuses = {}, {}
    for family, market in (("bookmaker_early", "early"), ("bookmaker_closing", "closing"),
                           ("matched_transfer", "closing")):
        data = books[market]
        metadata, numerical, sections, labels = development[market]
        held = data.metadata.copy()
        matched = family == "matched_transfer"
        if matched:
            held.loc[transfer.metadata.index, "prediction_at"] = transfer.metadata["prediction_at"]
        train_ids, train_manifest = _training_rows(metadata, *(held.loc[held["season"].eq(s)] for s in HOLDOUTS))
        inputs = prepare_features(pd.concat((metadata.loc[train_ids], held), verify_integrity=True),
                                  pd.concat((numerical.loc[train_ids], data.numerical), verify_integrity=True),
                                  pd.concat((sections.loc[train_ids], data.text), verify_integrity=True), sides,
                                  paths.matches, paths.previews, paths.dictionary, history, WORK_CACHE / market)
        book = market_probabilities(data.numerical, market)
        queries = {"bookmaker": book}
        if matched:
            # Other fixtures need valid arrays to share the fitted transformer. Their substituted
            # market forecasts are never scored or included in the matched-market summaries.
            substitute = book.copy()
            positions = held.index.get_indexer(transfer.metadata.index)
            substitute[positions] = transfer.kalshi.to_numpy()
            queries.update({"kalshi": substitute, **probability_pools(book, substitute)})
        p, status = forecast(inputs, market, configs[market], np.arange(len(train_ids)),
                             len(train_ids) + np.arange(len(held)), labels.loc[train_ids],
                             market_probabilities(numerical.loc[train_ids], market), queries)
        statuses[family] = {"training": train_manifest, "models": status, "provenance": inputs.provenance}
        if not matched:
            predictions[family] = p
        else:
            predictions["matched_transfer"] = {key: value for key, value in p.items()
                                               if key.startswith(("bookmaker/", "kalshi/"))}
            predictions["market_pool"] = {key: value for key, value in p.items()
                                          if key.split("/")[1] in {"F0", "F1", "F3"}}
    return predictions, statuses


@threadpool_limits.wrap(limits=BLAS_THREADS, user_api="blas")
def run_historical(paths, output, approval_path):
    if approval_path is None:
        raise ValueError("Phase 11 scoring requires explicit hash-bound historical approval")
    destination = output / "evaluation"
    if destination.exists():
        raise FileExistsError(destination)
    draft, frozen, configs, books, transfer, cohorts, fingerprints = _history_scope(paths, output)
    approval = _validate_approval(approval_path, draft)
    predictions, statuses = _historical_forecasts(paths, frozen, configs, books, transfer)
    if _history_scope(paths, output)[0] != draft:
        raise ValueError("Historical inputs changed before scoring")
    outcomes = _read_outcomes(paths.matches, HOLDOUTS)
    tables = {}
    for family, (metadata, masks) in cohorts.items():
        for season in HOLDOUTS:
            for cohort, mask in masks.items():
                ids = metadata.index[metadata["season"].eq(season) & mask]
                labels = outcomes.reindex(ids).dropna().astype(int)
                scope = {"family": family, "season": season, "cohort": cohort}
                _collect(tables, {"coverage": pd.DataFrame([{"eligible": len(ids), "scored": len(labels),
                                  "scored_ids_sha256": _fingerprint(labels.index.tolist())}])}, **scope)
                if labels.empty:
                    continue
                aligned = {key: p.loc[labels.index] for key, p in predictions[family].items()}
                _collect(tables, scores(labels, aligned, metadata.loc[labels.index], adjust=cohort == "original"),
                         **scope)
    if _history_scope(paths, output)[0] != draft:
        raise ValueError("Historical inputs changed during scoring")
    _write_tables(destination, tables, {"holdout_outcomes_evaluated": True, "approval": approval,
                                        "binding": fingerprints, "fit_status": statuses})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("development", "plan", "execute-historical", "reproduce-original", "verify-dictionary"):
        modes.add_argument(f"--{mode}", action="store_true")
    parser.add_argument("--historical-approval", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    paths = Paths()
    if args.development:
        run_development(paths, args.output)
    elif args.plan:
        plan(paths, args.output)
    elif args.execute_historical:
        run_historical(paths, args.output, args.historical_approval)
    elif args.reproduce_original:
        reproduce_original(paths, args.output)
    else:
        print(dictionary_manifest(paths.dictionary))


if __name__ == "__main__":
    main()
