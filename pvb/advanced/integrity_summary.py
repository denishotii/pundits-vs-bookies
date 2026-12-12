# Responsible: Herman Dihtenko
"""Summarize local archive evidence against the frozen, outcome-blind fixture cohorts."""
from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from .. import config
from ..analysis import early_odds_time
from .archive_integrity import content_status, file_hash, fingerprint
from .attribution_review import evaluate_review
from .final_evaluation import AUDIT_COLUMNS, AUDIT_FLAGS, CONTAMINATION, FREEZE_SHA256, MARKETS, read_integrity_audit
from .dataset import load_football
from .html_audit import MATCH_COLUMNS, _read, _write_json
from .html_integrity import COMPARISON_COLUMNS, relation, timestamp
from .preprocessing import PRIMARY_TEXT_COLUMNS

REVIEW = config.ROOT / "results/advanced/team_historical/private/attribution_review.csv"
REVIEW_SOURCE = config.ROOT / "results/advanced/diagnostics/private/attribution_review.csv"
POST_CUTOFF = AUDIT_FLAGS[1]
CONFLICT = AUDIT_FLAGS[0]
FROZEN_REVIEW_FIELDS = {*PRIMARY_TEXT_COLUMNS, "pick_text"}
NORMALIZED_MATCH = {"exact", "whitespace_only", "nfc_or_whitespace"}
POLICIES = {
    "A": (CONTAMINATION,),
    "A_and_B": (CONTAMINATION, POST_CUTOFF),
    "A_and_C": (CONTAMINATION, "metadata_missing", "metadata_unverifiable", CONFLICT),
    "A_and_B_and_C": (CONTAMINATION, POST_CUTOFF, "metadata_missing", "metadata_unverifiable", CONFLICT),
}
DETAIL_COLUMNS = ("season", "prediction_cutoff_raw", "prediction_cutoff_precision", "kickoff_raw",
                  "kickoff_precision", "version_status", "published_vs_cutoff", "modified_vs_cutoff",
                  "modified_vs_kickoff", "site_wide_resave", "historical_content_status")
REVIEW_COLUMNS = ("article_id", "season", "historical_flags", "archive_flags", "evidence_reference")
ASSUMPTIONS = {
    "early_cutoff": "Tuesday or Friday at 15:00 Europe/London using frozen fixture scheduling.",
    "closing_cutoff": "Scheduled kickoff proxy. Date-only match times retain a full-day uncertainty interval.",
    "timestamp_order": "Strict nonoverlapping intervals at recorded resolution. Same or overlapping cutoff is uncertain.",
    "verification": "Resolvable original HTML metadata, explicit offset, agreement with the UTC sidecar and fixture publication "
                    "when present, and a successful manifest fetch. Verification concerns recorded metadata only.",
    "potential_modification": "A verified, unflagged modification marker strictly after the market cutoff is a screening proxy. "
                              "The marker does not demonstrate a substantive edit or establish the historical version.",
    "resaves": "Supplied site-wide markers stay separate. Known UTC resave days are cross-checked with HTML; "
               "indeterminate edit timing stays unknown and resave alone never triggers policy B or C.",
    "content": "Automated observations are outcome-blind. Historical experimental text is assessed separately from the archive. "
               "Only direct result-panel evidence in a historical primary section qualifies for automatic frozen-input confirmation. "
               "Verdict evidence requires tracing into the matched numerical pick. Review flags stay unknown.",
    "coverage": "Feature eligibility reproduces the frozen evaluation input loading without inspecting holdout outcomes. "
                "Any missing or invalid outcome would be handled only in a later authorized evaluation.",
    "availability": "The November 2026 scrape records a later snapshot. Historical article versions and exact odds times are unavailable.",
}


def date_observation(record, fixture=None):
    sidecar = record.get("dates", {})
    stamps = record.get("timestamps", {})
    selected = {name: timestamp((item.get("selected") or {}).get("raw"), name)
                for name, item in stamps.items()}
    expected = {"datePublished": sidecar.get("published"), "dateModified": sidecar.get("modified")}
    checks = {name: relation(selected.get(name), timestamp(raw, "page_dates"))
              for name, raw in expected.items()}
    html_statuses = {name: stamps.get(name, {}).get("status", "missing")
                     for name in ("datePublished", "dateModified", "fetched_at")}
    chronology = {
        "modified_vs_published": relation(selected.get("dateModified"), selected.get("datePublished")),
        "fetched_vs_modified": relation(selected.get("fetched_at"), selected.get("dateModified")),
        "fetched_vs_published": relation(selected.get("fetched_at"), selected.get("datePublished")),
    }
    conflict = ("conflict" in html_statuses.values() or any(value in {"before", "after"} for value in checks.values())
                or "before" in chronology.values())
    resave = sidecar.get("site_wide_resave", "").casefold()
    flagged_sidecar_timestamp = timestamp(sidecar.get("modified"), "page_dates")
    resave_day = (flagged_sidecar_timestamp.earliest.date().isoformat()
                  if flagged_sidecar_timestamp.earliest else None)
    indicator_consistent = ((resave == "true") == (resave_day in {"2025-06-04", "2025-11-25"}))
    conflict |= resave in {"true", "false"} and resave_day is not None and not indicator_consistent
    fixture_check = None
    if fixture is not None:
        fixture_check = relation(selected.get("datePublished"), timestamp(
            fixture["published"], "matched_publication", legacy_utc=True))
        conflict |= fixture_check in {"before", "after"}
    if not stamps or "missing" in html_statuses.values() or not sidecar:
        metadata = "missing"
    elif (conflict or set(html_statuses.values()) != {"resolved"} or not record.get("manifest_saved")
          or record.get("canonical_status") not in {"exact_sidecar_url", "same_id_sport_different_url"}
          or any(item["invalid_candidates"] for item in stamps.values())
          or any(value.timezone_basis != "explicit_offset" for value in selected.values())
          or any(value != "same" for value in checks.values()) or resave not in {"true", "false"}
          or fixture_check not in {None, "same", "overlap"}):
        metadata = "unverifiable"
    else:
        metadata = "verified"
    return metadata, "yes" if conflict else "no" if metadata == "verified" else "unknown", resave, selected, checks, chronology


def version_record(observation, kickoff, cutoff, market):
    metadata, conflict, resave, selected, _, _ = observation
    published = relation(selected.get("datePublished"), cutoff)
    modified = relation(selected.get("dateModified"), cutoff)
    modified_kickoff = relation(selected.get("dateModified"), kickoff)
    eligible_cutoff = market == "closing" or relation(cutoff, kickoff) == "before"
    if not eligible_cutoff:
        status = "invalid_or_uncertain_early_cutoff"
    elif metadata != "verified":
        status = "missing_or_conflicting_metadata"
    elif published == "after":
        status = "publication_after_cutoff"
    elif published != "before":
        status = "publication_at_or_uncertain_at_cutoff"
    elif resave == "true":
        status = "site_wide_resave"
    elif modified == "before":
        status = "reported_modified_before_cutoff"
    elif modified_kickoff == "after":
        status = "reported_modified_after_kickoff"
    elif market == "early" and modified == "after" and modified_kickoff == "before":
        status = "reported_modified_after_early_before_kickoff"
    else:
        status = "modification_at_or_uncertain_at_boundary"
    # Keep the modification flag independent of the publication classification.
    potential = "unknown"
    if eligible_cutoff and metadata == "verified" and resave == "false":
        potential = {"before": "no", "after": "yes"}.get(modified, "unknown")
    return status, potential, published, modified, modified_kickoff


def _increment(bucket, field, value):
    bucket.setdefault(field, Counter())[value] += 1


def _summarize_content(bucket, row):
    bucket.setdefault("coverage", Counter())[row["parse_status"]] += 1
    if row.get("canonical_status"):
        _increment(bucket, "canonical", row["canonical_status"])
    if row.get("timestamps"):
        for field, item in row["timestamps"].items():
            _increment(bucket, f"timestamp_html_status/{field}", item["status"])
            for candidate in item["candidates"]:
                _increment(bucket, f"timestamp_html_candidate_source/{field}", candidate["source"])
            if item["selected"]:
                _increment(bucket, f"timestamp_html_precision/{field}", item["selected"]["precision"])
    if "widgets" in row:
        for name, value in row["widgets"].items():
            bucket.setdefault("widget_pages", Counter())[name] += bool(value)
    parsed = row["parse_status"] == "parsed"
    for version in ("archive", "historical"):
        flags = row.get(f"{version}_flags", {})
        confirmed = row.get(f"{version}_widget_result_fields", [])
        if (version == "archive" and row.get("sport") == "football") or (
                version == "historical" and row.get("historical_present") and row.get("sport") == "football"):
            _increment(bucket, f"{version}_content", content_status(parsed, confirmed, flags))
            bucket.setdefault(f"{version}_review_reasons", Counter()).update(flags.keys())
            bucket.setdefault(f"{version}_review_fields", Counter()).update(
                {field for fields in flags.values() for field in fields}
            )
            bucket.setdefault(f"{version}_structurally_confirmed_fields", Counter()).update(confirmed)
    if "comparison" in row:
        states = row["comparison"]
        for name, state in states.items():
            _increment(bucket, f"reproduction/{name}", state)
        exact = set(states.values()) == {"exact"}
        normalized = set(states.values()).issubset(NORMALIZED_MATCH)
        _increment(bucket, "reproduction_rows", "exact" if exact else "normalized_only" if normalized else "different")
        _increment(bucket, "normalized_text_sha256",
                   "same" if row["archive_normalized_text_sha256"] == row["historical_normalized_text_sha256"] else "different")
        model_fields = (*PRIMARY_TEXT_COLUMNS, "side_a", "side_b")
        _increment(bucket, "primary_sections_and_sides",
                   "same" if all(states[field] in NORMALIZED_MATCH for field in model_fields) else "different")
        missingness = any(states[field] in {"added", "missing"} for field in COMPARISON_COLUMNS)
        substantive = any(states[field] == "changed" for field in COMPARISON_COLUMNS)
        if missingness or substantive:
            _increment(bucket, "text_difference_types",
                       "missing_or_added_text_and_changed_text" if missingness and substantive
                       else "missing_or_added_text" if missingness else "changed_text")
        if any(states[field] != "exact" for field in ("side_a", "side_b")):
            _increment(bucket, "derived_side_discrepancy",
                       "unchanged_title_and_url" if states["title"] == states["url"] == "exact" else "source_changed")
        if any(states[field] != "exact" for field in ("pick_home_goals", "pick_away_goals", "pick_result",
                                                     "pick_winner", "pick_sets")):
            _increment(bucket, "derived_pick_discrepancy",
                       "unchanged_verdict" if states["pick_text"] == "exact" else "verdict_changed")
    if "archive_vs_matched_pick" in row:
        _increment(bucket, "archive_vs_matched_pick", "exact" if all(row["archive_vs_matched_pick"].values()) else "different")


def _prepare_cohorts(matches, previews):
    fixtures = _read(matches, MATCH_COLUMNS).set_index("article_id")
    kickoff = pd.to_datetime(fixtures["kickoff"], utc=True, format="ISO8601", errors="coerce")
    early = early_odds_time(kickoff.dropna())
    fixtures["early"] = early.map(lambda value: value.isoformat())
    fixtures["early"] = fixtures["early"].fillna("")
    full = fixtures.to_dict("index")
    selections = {}
    eligibility = {}
    for market in MARKETS:
        data = load_football(market, seasons=config.FOOTBALL_SEASONS, matches_path=matches, previews_path=previews,
                             include_outcomes=False)
        selections[market] = {season: set(group["article_id"]) for season, group in data.metadata.groupby("season")}
        eligibility[market] = data.counts
    return full, selections, eligibility


def _cohort_summary(rows):
    frame = pd.DataFrame(rows, columns=[*AUDIT_COLUMNS, "version_status", "published_vs_cutoff", "modified_vs_cutoff",
                                        "modified_vs_kickoff", "site_wide_resave", "matched_content"])
    summary = {"fixtures": len(frame)}
    for field in (*AUDIT_FLAGS, "metadata_status", "version_status", "published_vs_cutoff", "modified_vs_cutoff",
                  "modified_vs_kickoff", "site_wide_resave", "matched_content"):
        summary[field] = frame[field].value_counts().to_dict()
    categories = pd.DataFrame({
        "A": frame[CONTAMINATION].eq("yes"),
        "B": frame[POST_CUTOFF].eq("yes"),
        "C": frame["metadata_status"].ne("verified") | frame[CONFLICT].eq("yes"),
        "R": frame["site_wide_resave"].eq("true"),
    })
    summary["categories"] = categories.sum().to_dict()
    summary["category_patterns"] = Counter(
        "+".join(name for name, yes in zip(categories.columns, values, strict=True) if yes) or "none"
        for values in categories.itertuples(index=False, name=None)
    )
    summary["proposed_remaining"] = {
        name: int((~categories[list(name.split("_and_"))].any(axis=1)).sum()) for name in POLICIES
    }
    return summary


def _shareable_inventory(inventory):
    def local_path(fingerprint):
        path = Path(fingerprint["path"])
        label = path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else Path(path.name)
        return fingerprint | {"path": label.as_posix()}

    public = inventory.copy()
    for key in ("historical_previews", "matched_fixtures", "zip"):
        if inventory[key] is not None:
            public[key] = local_path(inventory[key])
    public["sidecar_fingerprints"] = {key: local_path(value) for key, value in inventory["sidecar_fingerprints"].items()}
    html_dir = Path(inventory["html_directory"])
    public["html_directory"] = (html_dir.relative_to(config.ROOT) if html_dir.is_relative_to(config.ROOT)
                                else Path(html_dir.name)).as_posix()
    return public


def summarize(private, results, matches, previews):
    started = time.perf_counter()
    inventory = json.loads((private / "inventory.json").read_text(encoding="utf-8"))
    if (fingerprint(matches) != inventory["matched_fixtures"] or fingerprint(previews) != inventory["historical_previews"]
            or not inventory["historical_inputs_unchanged"]):
        raise ValueError("Current inputs differ from the audited historical files")
    fixtures, eligible, eligibility = _prepare_cohorts(matches, previews)
    totals = defaultdict(dict)
    raw_matched = defaultdict(Counter)
    matched_timing = defaultdict(dict)
    cohorts = defaultdict(list)
    eligible_content = defaultdict(dict)
    seen = set()
    review_rows = []
    audit_path = private / "article_audit.csv"
    partial = audit_path.with_suffix(".part")
    with (private / "pages.jsonl").open(encoding="utf-8") as stream, partial.open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.writer(output)
        writer.writerow((*AUDIT_COLUMNS, *DETAIL_COLUMNS))
        for line_number, line in enumerate(stream, start=1):
            row = json.loads(line)
            key = row["article_id"]
            fixture = fixtures.get(key)
            if key in seen:
                raise ValueError("Duplicate private evidence article ID")
            seen.add(key)
            if row.get("sport"):
                _summarize_content(totals[row["sport"]], row)
            if row.get("historical_flags") or row.get("archive_flags"):
                review_rows.append((key, fixture["season"] if fixture else "",
                                    json.dumps(row.get("historical_flags", {}), sort_keys=True),
                                    json.dumps(row.get("archive_flags", {}), sort_keys=True),
                                    f"pages.jsonl#line={line_number}"))
            observation = date_observation(row, fixture)
            metadata, conflict, resave, _, checks, chronology = observation
            for scope in ["archive_all", f"matched/{fixture['season']}" if fixture else "archive_unmatched"]:
                if scope != "archive_all" or row.get("html_sha256"):
                    _increment(totals[scope], "metadata_status", metadata)
                    for name, value in checks.items():
                        _increment(totals[scope], f"html_vs_page_dates/{name}", value)
                    for name, value in chronology.items():
                        _increment(totals[scope], name, value)
            if not fixture:
                continue
            season = fixture["season"]
            _summarize_content(totals[f"matched/{season}"], row)
            kickoff = timestamp(fixture["kickoff"], "kickoff", legacy_utc=True)
            sidecar_mod = timestamp(row.get("dates", {}).get("modified"), "page_dates")
            sidecar_state = relation(sidecar_mod, kickoff)
            raw_matched[season][f"all_{sidecar_state}"] += 1
            raw_matched[season][f"non_resave_{sidecar_state}"] += resave == "false"
            raw_matched[season]["site_wide_resave"] += resave == "true"
            raw_matched[season]["total"] += 1
            flags = row.get("historical_flags", {})
            historical_result_fields = set(row.get("historical_widget_result_fields", []))
            confirmed = historical_result_fields.intersection(PRIMARY_TEXT_COLUMNS)
            usable = row.get("historical_present") and row["parse_status"] == "parsed"
            content = content_status(usable, historical_result_fields, flags)
            relevant = set().union(*flags.values()) & FROZEN_REVIEW_FIELDS if flags else set()
            untraced = (set(row.get("archive_widget_result_fields", [])) & FROZEN_REVIEW_FIELDS) - confirmed
            contamination = "yes" if confirmed else "unknown" if not usable or relevant or untraced else "no"
            for market in MARKETS:
                cutoff = kickoff if market == "closing" else timestamp(fixture["early"], "early_cutoff")
                version, potential, pub_rel, mod_rel, kickoff_rel = version_record(observation, kickoff, cutoff, market)
                for field, value in {"version_status": version, "modified_vs_cutoff": mod_rel,
                                     "published_vs_cutoff": pub_rel, "modified_vs_kickoff": kickoff_rel}.items():
                    _increment(matched_timing[f"{market}/{season}"], field, value)
                audit = (key, market, metadata, conflict, potential, contamination, f"pages.jsonl#line={line_number}")
                writer.writerow((*audit, season, cutoff.raw, cutoff.precision, kickoff.raw, kickoff.precision,
                                 version, pub_rel, mod_rel, kickoff_rel, resave or "unknown", content))
                if key in eligible[market][season]:
                    cohorts[(market, season)].append([*audit, version, pub_rel, mod_rel, kickoff_rel,
                                                     resave or "unknown", content])
                    _summarize_content(eligible_content[f"{market}/{season}"], row)
        absent = fixtures.keys() - seen
    audit = read_integrity_audit(partial)
    coverage = {}
    for market in MARKETS:
        available = set(audit.loc[market].index)
        for season, keys in eligible[market].items():
            coverage[f"{market}/{season}"] = {
                "eligible": len(keys), "rows_missing_from_table": len(keys - available),
                "eligible_without_processed_evidence": len(keys & absent),
            }
    if absent:
        raise ValueError("Some matched fixtures have no harvested evidence row. Repeat harvest with the same matched export.")
    partial.replace(audit_path)
    queue = private / "content_review_queue.csv"
    queue_partial = queue.with_suffix(".part")
    with queue_partial.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(REVIEW_COLUMNS)
        writer.writerows(review_rows)
    queue_partial.replace(queue)
    proposal = {
        "status": "proposed", "approved_by": None, "approved_at": None, "freeze_sha256": FREEZE_SHA256,
        "audit_sha256": file_hash(audit_path),
        "input_sha256": {"matches": inventory["matched_fixtures"]["sha256"],
                         "previews": inventory["historical_previews"]["sha256"]},
        "exclude_if_any": dict.fromkeys(MARKETS, list(POLICIES["A"])),
        "candidate_sensitivity_rules": {name: dict.fromkeys(MARKETS, list(rules)) for name, rules in POLICIES.items()},
    }
    _write_json(private / "proposed_policy.json", proposal)
    raw_holdouts = sum((raw_matched[season] for season in ("2526", "2627")), Counter())
    summary = {
        "archive": _shareable_inventory(inventory), "audit_sha256": proposal["audit_sha256"], "audit_records": len(audit),
        "private_artifact_sha256": {name: file_hash(private / name) for name in
                                    ("pages.jsonl", "regenerated_previews.csv", "content_review_queue.csv")},
        "content_review_queue_articles": len(review_rows),
        "assumptions": ASSUMPTIONS, "outcomes_loaded_or_evaluated": False,
        "archive_and_matched": totals, "eligible_content_and_reproduction": eligible_content,
        "audit_flag_counts_by_market": {
            market: {field: audit.loc[market, field].value_counts().to_dict()
                     for field in ("metadata_status", *AUDIT_FLAGS)} for market in MARKETS
        },
        "feature_eligibility": eligibility, "eligible_audit_coverage": coverage,
        "cohorts": {f"{market}/{season}": _cohort_summary(rows) for (market, season), rows in cohorts.items()},
        "matched_modification_vs_kickoff": raw_matched, "denis_matched_holdouts": raw_holdouts,
        "matched_timing_by_market_and_season": matched_timing,
        "proposed_policy_rules": POLICIES,
        "attribution_review": evaluate_review(REVIEW, REVIEW_SOURCE),
        "summary_runtime_seconds": round(time.perf_counter() - started, 3),
    }
    _write_json(results / "summary.json", summary)
    return summary
