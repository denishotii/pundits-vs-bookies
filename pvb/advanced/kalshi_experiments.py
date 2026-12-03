"""Plan, verify or run Phase 10 football experiments locally."""

import argparse
import csv
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .. import analysis, kalshi_analysis, kalshi_prices, sentiment
from .dataset import _read_source, _utc
from .embeddings import CACHE_ROOT, MODEL_REVISION, _fingerprint
from .experiments import MATCHES_PATH, PREVIEWS_PATH, RESULTS_ROOT
from .final_evaluation import (
    AUDIT_FLAGS, CONTAMINATION, DEVELOPMENT, FREEZE_SHA256, HOLDOUTS, MODELS,
    _approval, _development_inputs, _file_hash, _input_hashes, _json_hash, _load_inputs,
    _read_outcomes, _training_rows, load_freeze, read_integrity_audit, runtime_versions,
)
from .historical_features import HISTORY_COLUMNS, RAW_ODDS_DIR, load_history
from .kalshi_dataset import MAX_AGE_ROBUST, feature_export, load_transfer
from .kalshi_features import CLASSICAL_L2
from .kalshi_models import SELECTION_SOURCES, model_configurations, partition_blocks, predict_models, prepare_features
from .kalshi_reporting import create_charts, score_cohort, write_report
from .market import market_probabilities
from .nlp_experiments import BLAS_THREADS
from .validation import chronological_folds

OUTPUT = RESULTS_ROOT / "kalshi"
ROOT = RESULTS_ROOT.parents[1]
AUDIT_ROOT = ROOT / "data/final_integrity"
PROTOCOL = ROOT / "docs/advanced_kalshi_protocol.md"
WORK_CACHE = CACHE_ROOT / "phase10_kalshi"
SCREEN = (CONTAMINATION, AUDIT_FLAGS[1], "metadata_missing", "metadata_unverifiable", "timestamp_conflict")
SCHEMA = "phase10-kalshi-transfer-v1"


@dataclass(frozen=True)
class Paths:
    matches: Path = MATCHES_PATH
    previews: Path = PREVIEWS_PATH
    kalshi: Path = kalshi_prices.PRICES_CSV["football"]
    kalshi_markets: Path = kalshi_prices.KALSHI_FILES["football"]["markets"]
    features: Path = analysis.FEATURES_CSV
    audit: Path = AUDIT_ROOT / "review/article_audit.csv"
    review: Path = AUDIT_ROOT / "review/proposed_policy.json"
    dates: Path = ROOT / "sportsmole_archive/data/interim/page_dates.csv"
    inventory: Path = AUDIT_ROOT / "inventory.json"
    dictionary: Path = sentiment.HARVARD_FILE


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _development_hashes(paths):
    """Bind the code, upstream selections, runtime and local feature sources used for development."""
    modules = (
        "analysis", "features", "sentiment", "kalshi_analysis", "kalshi_prices",
        "advanced/author_features", "advanced/dataset", "advanced/diagnostic_metrics", "advanced/embeddings",
        "advanced/evaluation", "advanced/final_evaluation", "advanced/historical_features", "advanced/market",
        "advanced/models", "advanced/nonlinear_experiments", "advanced/preprocessing", "advanced/team_text",
        "advanced/validation", "advanced/kalshi_dataset", "advanced/kalshi_features", "advanced/kalshi_models",
        "advanced/kalshi_experiments", "advanced/kalshi_reporting",
    )
    source_files = {f"pvb/{name}.py": _file_hash(ROOT / f"pvb/{name}.py") for name in modules}
    model = CACHE_ROOT / "model/models--sentence-transformers--all-MiniLM-L6-v2/snapshots" / MODEL_REVISION
    checkpoint = {file.relative_to(model).as_posix(): _file_hash(file)
                  for file in sorted(model.rglob("*")) if file.is_file()}
    return {
        "inputs": {
            **_input_hashes(paths.matches, paths.previews),
            "features": _file_hash(paths.features),
            "dictionary": _file_hash(paths.dictionary) if paths.dictionary.is_file() else None,
            "historical_sources": {p.name: _file_hash(p) for p in sorted(RAW_ODDS_DIR.glob("*.csv"))
                                   if p.name[:4] in DEVELOPMENT},
            "minilm_checkpoint": checkpoint,
        },
        "sources": source_files,
        "selections": {name: _file_hash(path) for name, path in SELECTION_SOURCES.items()},
        "versions": {**runtime_versions(), **{p: _version(p) for p in (
            "catboost", "torch", "sentence-transformers", "transformers", "tokenizers", "huggingface-hub",
            "safetensors", "matplotlib",
        )}},
    }


def _development_cache_hashes():
    filenames = ("articles.sqlite3", "phase06b_team.sqlite3")
    return {name: _file_hash(CACHE_ROOT / name) if (CACHE_ROOT / name).is_file() else None
            for name in filenames}


def _verified_development(paths, frozen):
    development, sides = _development_inputs(frozen, paths.matches, paths.previews)
    with TemporaryDirectory() as temporary, paths.matches.open(encoding="utf-8-sig", newline="") as source:
        development_only = Path(temporary) / "development_history.csv"
        rows = csv.DictReader(source)
        columns = [column for column in rows.fieldnames if column in HISTORY_COLUMNS]
        with development_only.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(row for row in rows if row["season"] in DEVELOPMENT)
        history = load_history(development_only)
    history_hash = _fingerprint(pd.util.hash_pandas_object(history, index=False).tolist())
    if history_hash != _read_json(SELECTION_SOURCES["nonlinear_phase07"])["historical_input_sha256"]:
        raise ValueError("Development football history differs from the Phase 07 input")
    return development["closing"], sides, history, history_hash


@threadpool_limits.wrap(limits=BLAS_THREADS, user_api="blas")
def run_development(paths, output):
    """Select the classical block on development and replay configured models on those folds."""
    start = perf_counter()
    if output.exists():
        raise FileExistsError("Choose a new development output directory")
    binding = _development_hashes(paths)
    frozen = load_freeze()
    (metadata, numerical, sections, labels), sides, history, history_hash = _verified_development(paths, frozen)
    export = feature_export(paths.features, metadata.index, numerical)
    inputs = prepare_features(metadata, numerical, sections, sides, paths.matches, paths.previews,
                              paths.dictionary, history, WORK_CACHE)
    book = market_probabilities(numerical, "closing")
    folds, fold_stats = chronological_folds(metadata.reset_index())
    candidates = {f"classical_{value}": model_configurations(frozen, value)["classical_nlp"] for value in CLASSICAL_L2}
    configuration = model_configurations(frozen, None)
    all_forecasts, all_status = {}, {}
    for (train, valid), season in zip(folds, fold_stats["validation_season"], strict=True):
        markets = {"bookmaker": book[valid]}
        training, held = partition_blocks(inputs, train, valid, labels.iloc[train], book[train], markets)
        predictions, status = predict_models({**configuration, **candidates}, training, held, book[train],
                                            markets, labels.iloc[train], inputs.unavailable)
        all_status[season] = status
        all_forecasts[season] = {name: frame.set_axis(metadata.index[valid])
                                 for name, frame in predictions["bookmaker"].items()}
        print(f"Development fold {season}: {len(train)} training, {len(valid)} validation", flush=True)

    scores = []
    for season, forecasts in all_forecasts.items():
        ids = forecasts["F0"].index
        for model, p in forecasts.items():
            loss = analysis.log_loss(p.to_numpy(), labels.loc[ids].to_numpy())
            scores.append({"season": season, "model": model, "matches": len(loss),
                           "log_loss": loss.mean(), "total_log_loss": loss.sum()})
    scores = pd.DataFrame(scores)
    pooled = scores.groupby("model")[["matches", "total_log_loss"]].sum()
    pooled = pooled.loc[pooled["matches"].eq(fold_stats["validation_rows"].sum())].copy()
    pooled["log_loss"] = pooled["total_log_loss"] / pooled["matches"]
    chosen = min((float(pooled.loc[f"classical_{value}", "log_loss"]), -value) for value in CLASSICAL_L2
                 if f"classical_{value}" in pooled.index)
    selected = -chosen[1]
    if _development_hashes(paths) != binding:
        raise ValueError("Development inputs changed during model preparation")
    metadata_json = {
        "freeze_sha256": FREEZE_SHA256, "binding": binding, "classical_l2": selected,
        "classical_features": "with Harvard IV" if paths.dictionary.is_file() else "absence, hedging and Naive Bayes",
        "selected_development_log_loss": chosen[0], "historical_input_sha256": history_hash,
        "feature_export": export, "models": all_status, "feature_provenance": inputs.provenance,
        "development_cache_sha256": _development_cache_hashes(),
        "elapsed_seconds": perf_counter() - start, "holdout_outcomes_evaluated": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "development"
        stage.mkdir()
        scores.to_csv(stage / "fold_metrics.csv", index=False)
        pooled.to_csv(stage / "pooled_metrics.csv")
        fold_stats.to_csv(stage / "chronology.csv", index=False)
        _write_json(stage / "metadata.json", metadata_json)
        stage.rename(output)
    print(f"Selected classical L2={selected:g}, pooled development log loss {chosen[0]:.6f}", flush=True)
    return metadata_json
 

def _reviewed_inputs(paths):
    freeze = load_freeze()
    audit_sha = _file_hash(paths.audit)
    audit = read_integrity_audit(paths.audit)
    review = _read_json(paths.review)
    source_hashes = _input_hashes(paths.matches, paths.previews)
    if (review.get("status") != "proposed" or review.get("freeze_sha256") != FREEZE_SHA256
            or review.get("audit_sha256") != audit_sha or review.get("input_sha256") != source_hashes
            or review.get("unresolved_eligible_content_articles") != 0
            or any(review.get("confirmed_input_blockers", {}).values())
            or {market: tuple(rules) for market, rules in review.get("exclude_if_any", {}).items()}
            != {"early": SCREEN, "closing": SCREEN}):
        raise ValueError("The reviewed Phase 09C proposal does not match the freeze, audit and data")
    dates_sha = _file_hash(paths.dates)
    inventory = _read_json(paths.inventory)
    if dates_sha != inventory["sidecar_fingerprints"]["page_dates.csv"]["sha256"]:
        raise ValueError("Timestamp sidecar does not match the Phase 09 archive inventory")
    book_proposal = {
        "status": "proposed", "approved_by": None, "approved_at": None,
        "freeze_sha256": FREEZE_SHA256, "audit_sha256": audit_sha, "input_sha256": source_hashes,
        "exclude_if_any": review["exclude_if_any"],
    }
    return freeze, audit, book_proposal, dates_sha


def integrity_screen(metadata, audit, dates_path):
    """Use the verified publication and modification metadata at the earlier cutoff."""
    dates = _read_source(dates_path, ("article_id", "published", "modified", "site_wide_resave")).set_index("article_id")
    index = metadata.index
    flags = audit.xs("closing", level="market").reindex(index)
    if not flags[CONTAMINATION].fillna("unknown").eq("no").all():
        raise ValueError("Phase 09C must clear every eligible transfer article for outcome contamination")
    dates = dates.reindex(index)
    published, modified = (_utc(dates[name]) for name in ("published", "modified"))
    resave = dates["site_wide_resave"].str.casefold()
    verified = flags["metadata_status"].eq("verified").fillna(False)
    conflict = flags[AUDIT_FLAGS[0]].eq("yes").fillna(False) | published.ne(metadata["published"]) | modified.lt(published)
    valid = modified.notna() & published.notna() & resave.isin(("true", "false"))
    expected_closing_b = verified & valid & ~conflict & resave.eq("false").fillna(False) & modified.gt(metadata["kickoff"])
    if not expected_closing_b.eq(flags[AUDIT_FLAGS[1]].eq("yes").fillna(False)).all():
        raise ValueError("Corroborated sidecar does not reproduce Phase 09C closing modification flags")
    potential = verified & valid & ~conflict & resave.eq("false").fillna(False) & modified.gt(metadata["prediction_at"])
    problems = pd.DataFrame({
        "post_cutoff_modification": potential, "timestamp_unverified_or_conflicting": ~verified | ~valid | conflict,
        "additional_vs_closing_B": potential & ~expected_closing_b,
        "site_wide_resave": resave.eq("true").fillna(False),
    }, index=index)
    return ~(problems["post_cutoff_modification"] | problems["timestamp_unverified_or_conflicting"]), problems


def qualified_cohorts(metadata, screened):
    original = pd.Series(True, index=metadata.index)
    age = metadata["ko_age_hours"].le(MAX_AGE_ROBUST)
    return {"original": original, "integrity_screened": screened, "ko_15m": age,
            "ko_15m_integrity_screened": age & screened}


def _scope(paths, output):
    frozen, audit, book_proposal, dates_hash = _reviewed_inputs(paths)
    transfer = load_transfer(paths.matches, paths.previews, paths.kalshi, paths.kalshi_markets)
    screened, reasons = integrity_screen(transfer.metadata, audit, paths.dates)
    coverage = transfer.coverage.copy()
    cohort_masks = qualified_cohorts(transfer.metadata, screened)
    cohorts = {}
    for season in HOLDOUTS:
        held = transfer.metadata["season"].eq(season)
        for name, mask in cohort_masks.items():
            selected = transfer.metadata.index[held & mask]
            cohorts[f"{season}/{name}"] = {"matches": len(selected), "ids_sha256": _fingerprint(selected.tolist())}
            coverage.loc[coverage["season"].eq(season), name] = len(selected)
        for reason in reasons:
            coverage.loc[coverage["season"].eq(season), reason] = int(reasons.loc[held, reason].sum())
    coverage = coverage.astype({name: int for name in (*cohort_masks, *reasons)})
    feature_check = feature_export(paths.features, transfer.metadata.index, transfer.numerical)
    development_file = output / "development/metadata.json"
    development = _read_json(development_file) if development_file.is_file() else None
    binding = _development_hashes(paths)
    configurations = None
    if development is not None:
        if (development["binding"] != binding or development["freeze_sha256"] != FREEZE_SHA256
                or development["holdout_outcomes_evaluated"] is not False
                or development.get("development_cache_sha256") != _development_cache_hashes()
                or development["classical_l2"] not in CLASSICAL_L2):
            raise ValueError("The recorded development run differs from current inputs or code")
        configurations = model_configurations(frozen, development["classical_l2"])
    scoped_inputs = {
        **binding,
        "holdout_inputs": {
            "kalshi": _file_hash(paths.kalshi), "timestamp_sidecar": dates_hash,
            "kalshi_raw_market_metadata": _file_hash(paths.kalshi_markets) if paths.kalshi_markets.is_file() else None,
            "reviewed_proposal": _file_hash(paths.review),
            "development_metadata": _file_hash(development_file) if development else None,
            "development_caches": _development_cache_hashes(),
        },
        "cohorts": cohorts,
        "screen": list(SCREEN),
    }
    transfer_proposal = {
        "status": "proposed", "approved_by": None, "approved_at": None, "experiment": SCHEMA,
        "phase08_freeze_sha256": FREEZE_SHA256,
        "protocol_sha256": _file_hash(PROTOCOL),
        "audit_sha256": book_proposal["audit_sha256"],
        "input_sha256": _json_hash(scoped_inputs),
        "configuration_sha256": _json_hash(configurations) if configurations else None,
    }
    return frozen, transfer, cohort_masks, coverage, feature_check, scoped_inputs, configurations, transfer_proposal, book_proposal


def _validate_approval(path, draft):
    if path is None:
        raise ValueError("Explicit researcher approval is required for this historical experiment")
    approval = _read_json(path)
    timestamp = pd.Timestamp(approval.get("approved_at"))
    expected = {key: value for key, value in draft.items() if key not in {"approved_by", "approved_at", "status"}}
    if (approval.get("status") != "approved" or not str(approval.get("approved_by") or "").strip()
            or not isinstance(approval.get("approved_by"), str)
            or pd.isna(timestamp) or timestamp.tzinfo is None or timestamp > pd.Timestamp.now(tz="UTC")
            or any(value is None or approval.get(key) != value for key, value in expected.items())):
        raise ValueError("Approval must contain the researcher, an aware timestamp and the exact protocol and input hashes")
    return approval


def _group_proposal(paths):
    return {
        "status": "proposed", "approved_by": None, "approved_at": None,
        "experiment": "denis-original-kalshi-group-rules",
        "group_agreed": True,
        "plan_sha256": _file_hash(ROOT / "docs/plan.md"),
        "analysis_sha256": _file_hash(ROOT / "pvb/kalshi_analysis.py"),
        "input_sha256": {name: _file_hash(getattr(paths, name)) for name in ("kalshi", "matches", "features")},
    }


def plan(paths, output, approval_path=None, bookmaker_approval_path=None, group_approval_path=None):
    _, _, _, coverage, legacy, binding, configuration, review, book_review = _scope(paths, output)
    group = _group_proposal(paths)
    if approval_path:
        _validate_approval(approval_path, review)
    if bookmaker_approval_path:
        _validate_approval(bookmaker_approval_path, book_review)
        _approval(bookmaker_approval_path, book_review["audit_sha256"], book_review["input_sha256"])
    if group_approval_path:
        _validate_approval(group_approval_path, group)
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol.md").write_bytes(PROTOCOL.read_bytes())
    coverage.to_csv(output / "coverage.csv", index=False)
    _write_json(output / "bookmaker_approval.proposed.json", book_review)
    _write_json(output / "group_approval.proposed.json", {**group, "group_agreed": None})
    if configuration:
        _write_json(output / "model_configurations.json", configuration)
        _write_json(output / "transfer_approval.proposed.json", review)
    result = {
        "status": "ready_for_review" if configuration else "requires_development_run",
        "holdout_outcomes_evaluated": False,
        "transfer_approval_validated": bool(approval_path), "bookmaker_approval_validated": bool(bookmaker_approval_path),
        "group_approval_validated": bool(group_approval_path),
        "transfer_approval_requirements": review, "feature_export": legacy, "bound_inputs": binding,
    }
    _write_json(output / "plan.json", result)
    print(coverage.to_string(index=False), flush=True)
    print(f"Plan and approval drafts saved to {output}", flush=True)
    return result


def _forecast_transfer(paths, frozen, transfer, configurations):
    (metadata, numerical, text, labels), sides, history, history_hash = _verified_development(paths, frozen)
    held = transfer.metadata
    timing = transfer.closing_metadata.copy()
    timing.loc[held.index, "prediction_at"] = held["prediction_at"]
    train_ids, training_manifest = _training_rows(metadata, *(timing.loc[timing["season"].eq(s)] for s in HOLDOUTS))
    held_index = held.index
    full_metadata = pd.concat((metadata.loc[train_ids], held), verify_integrity=True)
    full_numerical = pd.concat((numerical.loc[train_ids], transfer.numerical), verify_integrity=True)
    full_text = pd.concat((text.loc[train_ids], transfer.text), verify_integrity=True)
    inputs = prepare_features(full_metadata, full_numerical, full_text, sides, paths.matches, paths.previews,
                              paths.dictionary, history, WORK_CACHE)
    train = np.arange(len(train_ids))
    valid = len(train_ids) + np.arange(len(held))
    train_book = market_probabilities(numerical.loc[train_ids], "closing")
    markets = {"bookmaker": transfer.bookmaker.to_numpy(), "kalshi": transfer.kalshi.to_numpy()}
    training, inference = partition_blocks(inputs, train, valid, labels.loc[train_ids], train_book, markets)
    predictions, model_status = predict_models(
        configurations, training, inference, train_book, markets, labels.loc[train_ids], inputs.unavailable,
    )
    forecasts = {market: {model: frame.set_axis(held_index) for model, frame in models.items()}
                 for market, models in predictions.items()}
    for models in forecasts.values():
        if not set(MODELS).issubset(models) or any(not p.index.equals(held_index) for p in models.values()):
            raise ValueError("Frozen models must forecast exactly the approved matched fixture set")
    return forecasts, {
        "training": training_manifest, "models": model_status, "feature_provenance": inputs.provenance,
        "historical_input_sha256": history_hash,
    }


@threadpool_limits.wrap(limits=BLAS_THREADS, user_api="blas")
def run_transfer(paths, output, approval_path):
    """Validate the exact reviewed scope, prepare fixed forecasts, then join outcomes."""
    if approval_path is None:
        raise ValueError("Historical scoring requires --transfer-approval")
    destination = output / "evaluation"
    if destination.exists():
        raise FileExistsError("Choose a new evaluation output directory")
    start = perf_counter()
    frozen, transfer, masks, coverage, legacy, binding, configuration, draft, _ = _scope(paths, output)
    approval = _validate_approval(approval_path, draft)
    forecasts, fit = _forecast_transfer(paths, frozen, transfer, configuration)
    if _scope(paths, output)[5:8] != (binding, configuration, draft):
        raise ValueError("Historical inputs changed before scoring")
    outcomes = _read_outcomes(paths.matches, HOLDOUTS)
    tables, counts = {}, []
    for season in HOLDOUTS:
        held = transfer.metadata["season"].eq(season)
        for cohort, mask in masks.items():
            proposed = transfer.metadata.index[held & mask]
            target = outcomes.reindex(proposed).dropna().astype(int)
            metadata = transfer.metadata.loc[target.index]
            counts.append({
                **coverage.loc[coverage["season"].eq(season)].iloc[0].to_dict(), "cohort": cohort,
                "feature_eligible": len(proposed), "missing_or_invalid_outcomes": len(proposed) - len(target),
                "scored": len(target), "scored_ids_sha256": _fingerprint(target.index.tolist()),
                "first_scored_kickoff": metadata["kickoff"].min(), "last_scored_kickoff": metadata["kickoff"].max(),
            })
            if target.empty:
                if cohort == "original":
                    raise ValueError(f"{season}: no matching valid historical outcomes to score")
                continue
            comparison = {market: {name: values.loc[target.index] for name, values in models.items()}
                          for market, models in forecasts.items()}
            for name, table in score_cohort(target, comparison, metadata, adjust_exploratory=cohort == "original").items():
                tables.setdefault(name, []).append(table.assign(season=season, cohort=cohort))

    aggregated = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    aggregated["coverage"] = pd.DataFrame(counts)
    aggregated["robustness"] = aggregated["bootstrap"].query("family != 'exploratory'").copy()
    manifest = {
        "holdout_outcomes_evaluated": True, "authorized_at": approval["approved_at"],
        "approval": approval, "binding": binding, "feature_export": legacy, **fit,
        "elapsed_seconds": perf_counter() - start,
    }
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / "evaluation"
        stage.mkdir()
        for name, table in aggregated.items():
            table.to_csv(stage / f"{name}.csv", index=False)
        _write_json(stage / "metadata.json", manifest)
        _write_json(stage / "model_configurations.json", configuration)
        write_report(stage, aggregated, manifest)
        create_charts(stage, aggregated)
        if _scope(paths, output)[5:8] != (binding, configuration, draft):
            raise ValueError("Historical inputs changed while scoring")
        stage.rename(destination)
    print(f"Historical transfer evaluation saved to {destination}", flush=True)
    return manifest


def run_original_kalshi(paths, output, approval_path):
    """Run Denis's original reaction, placebo and market calibration after group agreement."""
    draft = _group_proposal(paths)
    approval = _validate_approval(approval_path, draft)
    destination = output / "original_kalshi_analysis"
    if destination.exists():
        raise FileExistsError("Choose a new original Kalshi analysis output directory")
    # Match analysis.load while honoring the approved input paths.
    games = pd.read_csv(paths.matches, dtype={"season": str}, parse_dates=["kickoff", "published"])
    features = pd.read_csv(paths.features, usecols=["article_id", *analysis.TEXT_FEATURES["football"]])
    games = analysis.prepare_football(games.merge(features, on="article_id", how="left", validate="one_to_one"))
    games = games.merge(pd.read_csv(paths.kalshi), on="article_id", how="left", validate="one_to_one")
    tables = {"reaction_and_placebo": kalshi_analysis.reaction(games),
              "market_calibration": kalshi_analysis.calibration(games),
              "raw_market_comparison": kalshi_analysis.kalshi_vs_bookmakers(games)}
    if _group_proposal(paths) != draft:
        raise ValueError("Original Kalshi analysis inputs changed during scoring")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / "original_kalshi_analysis"
        stage.mkdir()
        for key, frame in tables.items():
            frame.to_csv(stage / f"{key}.csv", index=False)
        doc = tables["reaction_and_placebo"]
        analysis.forest_chart(doc["window"], doc["excess_pp"], doc["ci_low"], doc["ci_high"],
                              "Kalshi market reaction to match previews", "Extra change in probability (points)",
                              stage / "reaction_and_placebo.png")
        _write_json(stage / "metadata.json", {"approval": approval, "scope": "original group protocol"})
        stage.rename(destination)
    print(f"Original reaction, placebo and calibration saved to {destination}", flush=True)
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Write outcome-free coverage and unapproved drafts (default)")
    mode.add_argument("--development", action="store_true", help="Replay and select on development folds only")
    mode.add_argument("--execute-transfer", action="store_true", help="Evaluate a separately approved Phase 10 transfer")
    mode.add_argument("--execute-bookmaker", action="store_true", help="Run the approved frozen Phase 08 evaluation")
    mode.add_argument("--execute-original-kalshi", action="store_true", help="Run the existing group-approved tests")
    parser.add_argument("--transfer-approval", type=Path)
    parser.add_argument("--bookmaker-approval", type=Path)
    parser.add_argument("--group-approval", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bookmaker-output", type=Path, default=RESULTS_ROOT / "final/evaluation")
    for name in Paths.__dataclass_fields__:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, default=getattr(Paths(), name))
    args = parser.parse_args(argv)
    paths = Paths(**{name: getattr(args, name) for name in Paths.__dataclass_fields__})

    try:
        if args.development:
            run_development(paths, args.output / "development")
        elif args.execute_transfer:
            run_transfer(paths, args.output, args.transfer_approval)
        elif args.execute_bookmaker:
            from .final_evaluation import run_evaluation

            if args.bookmaker_approval is None:
                raise ValueError("Historical bookmaker scoring requires --bookmaker-approval")
            _, _, draft, _ = _reviewed_inputs(paths)
            _validate_approval(args.bookmaker_approval, draft)
            run_evaluation(execute_holdouts=True, matches_path=paths.matches, previews_path=paths.previews,
                           audit_path=paths.audit, approval_path=args.bookmaker_approval, output=args.bookmaker_output)
            print(f"Historical bookmaker evaluation saved to {args.bookmaker_output}", flush=True)
        elif args.execute_original_kalshi:
            run_original_kalshi(paths, args.output, args.group_approval)
        else:
            plan(paths, args.output, args.transfer_approval, args.bookmaker_approval, args.group_approval)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
