# Responsible: Herman Dihtenko
"""Save human review decisions and prepare an unapproved integrity policy snapshot."""
from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from . import final_evaluation as final
from .archive_integrity import file_hash
from .contextual_review import automation_summary, content_queue, human_content_attention
from .html_audit import MATCHES, PREVIEWS, _write_json
from .human_review_data import AUDIT_DIR, article_paragraphs, csv_rows, digest
from .integrity_summary import POLICIES
from .preprocessing import PRIMARY_TEXT_COLUMNS
from .team_text import LABELS

CONTENT = "contamination"
ATTRIBUTION = "attribution"
CONTENT_LABELS = ("no_evidence", "confirmed", "uncertain")
ATTRIBUTION_LABELS = (*LABELS, "uncertain")
POLICY = POLICIES["A_and_B_and_C"]
SCOPED_FIELDS = {*PRIMARY_TEXT_COLUMNS, "title", "pick_text"}


def open_decisions(directory, source_hashes):
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "annotations.sqlite3")
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS source (id INTEGER PRIMARY KEY CHECK (id = 1), hash TEXT NOT NULL)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS decision (
                    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, item_id TEXT NOT NULL,
                    label TEXT NOT NULL, section TEXT, paragraph INTEGER, note TEXT NOT NULL,
                    saved_at TEXT NOT NULL
                )
            """)
            source = digest(source_hashes)
            db.execute("INSERT OR IGNORE INTO source VALUES (1, ?)", (source,))
            if db.execute("SELECT hash FROM source").fetchone()[0] != source:
                raise ValueError("Source inputs changed. The existing review database was preserved.")
    except Exception:
        db.close()
        raise
    return db


def save_decision(db, cases, kind, key, label, *, evidence=None, note="", previous=None):
    if kind == CONTENT and key in cases.selected and label in CONTENT_LABELS:
        if label == "confirmed":
            if evidence is None:
                raise ValueError("A confirmation requires a section and paragraph")
            section, paragraph = evidence
            if not 1 <= paragraph <= len(article_paragraphs(cases.articles[key]).get(section, ())):
                raise ValueError("Confirmation points outside the historical article")
        elif evidence is not None:
            raise ValueError("Evidence selection applies to confirmed contamination")
    elif kind == ATTRIBUTION and key in cases.attribution and label in ATTRIBUTION_LABELS and evidence is None:
        if cases.attribution[key]["human_label"].strip():
            raise ValueError("This sentence already has an annotation in the source sample")
    else:
        raise ValueError("Invalid review case or label")

    with db:
        db.execute("BEGIN IMMEDIATE")
        latest = db.execute(
            "SELECT label FROM decision WHERE kind = ? AND item_id = ? ORDER BY id DESC LIMIT 1", (kind, key)
        ).fetchone()
        current = latest["label"] if latest else None
        if current != previous or current not in {None, "uncertain"}:
            raise ValueError("An existing decision was preserved. Reload the review.")
        db.execute(
            """INSERT INTO decision (kind, item_id, label, section, paragraph, note, saved_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (kind, key, label, *(evidence or (None, None)), note, datetime.now(timezone.utc).isoformat()),
        )


def snapshot(db, cases):
    events = [dict(row) for row in db.execute("SELECT * FROM decision ORDER BY id")]
    content, attribution = {}, {}
    for event in events:
        decisions = content if event["kind"] == CONTENT else attribution
        decisions[event["item_id"]] = event
    inherited = {}
    for key, row in cases.attribution.items():
        label = row["human_label"].strip().lower()
        if not label:
            continue
        if label not in ATTRIBUTION_LABELS:
            raise ValueError("The existing attribution sample contains an unrecognized human label")
        if key in attribution and attribution[key]["label"] != label:
            raise ValueError("Source and local annotations conflict. Preserve both and resolve the disagreement first.")
        inherited[key] = label
        attribution.setdefault(key, {"item_id": key, "label": label, "inherited": True})
    payload = {"source_hashes": cases.source_hashes, "decisions": events, "inherited_attribution": inherited}
    return content, attribution, payload


def attribution_summary(cases, decisions, keys=None):
    keys = cases.attribution if keys is None else keys
    known = [(cases.attribution[key]["phase06b_proposal"], decisions[key]["label"] if key in decisions else "")
             for key in keys]
    paired = [(human, proposal) for proposal, human in known if human in LABELS]
    counts = Counter(human for _, human in known)
    result = {
        "total": len(known), "annotated": len(known) - counts[""], "unreviewed": counts[""],
        "uncertain": counts["uncertain"], "adjudicated": len(paired),
        "annotation_coverage": (len(known) - counts[""]) / len(known) if known else 0,
        "coverage_by_proposed_label": {
            label: {"total": sum(proposal == label for proposal, _ in known),
                    "annotated": sum(proposal == label and bool(human) for proposal, human in known),
                    "adjudicated": sum(proposal == label for _, proposal in paired)}
            for label in LABELS
        },
        "agreement_on_adjudicated": None,
        "matrix_labels": list(LABELS),
        "confusion_matrix_human_rows_proposed_columns": None,
        "classwise": None,
        "interpretation": "Descriptive agreement on adjudicated sentences in the proposal-, season-, and "
                          "flag-stratified sample. It does not estimate corpus-wide agreement.",
    }
    if paired:
        human, proposal = zip(*paired)
        matrix = confusion_matrix(human, proposal, labels=LABELS)
        precision, recall, f1, support = precision_recall_fscore_support(
            human, proposal, labels=LABELS, zero_division=np.nan
        )

        def metric(value):
            return None if np.isnan(value) else float(value)

        result.update(
            agreement_on_adjudicated=float(matrix.trace() / len(paired)),
            confusion_matrix_human_rows_proposed_columns=matrix.tolist(),
            classwise={key: {"precision": metric(p), "recall": metric(r), "f1": metric(f), "human_support": int(n)}
                       for key, p, r, f, n in zip(LABELS, precision, recall, f1, support, strict=True)},
        )
    return result


def contamination_summary(cases, decisions):
    summary = {}
    for name, flagged in (("flagged", True), ("negative_controls", False)):
        keys = [key for key, selected_flag in cases.selected.items() if selected_flag == flagged]
        counts = Counter(decisions[key]["label"] for key in keys if key in decisions)
        summary[name] = {"total": len(keys), "reviewed": sum(counts.values()), "unreviewed": len(keys) - sum(counts.values()),
                         **{label: counts[label] for label in CONTENT_LABELS}}
    summary["interpretation"] = "The two controls per season are a small diagnostic sample. Findings cannot rule out missed cases."
    return summary


def reviewed_audit_rows(base_rows, decisions, evidence_sha, automated, human_sha, automated_sha):
    rows = []
    archive_decisions = automated.get("archive_adjudications", {}).get("decisions", {})
    for prior in base_rows:
        row = prior.copy()
        decision = decisions.get(row["article_id"])
        assessment = automated["content"].get(row["article_id"], {})
        archive_decision = archive_decisions.get(row["article_id"], {})
        row.update(human_content_decision="", human_evidence_section="", human_evidence_paragraph="",
                   human_review_snapshot_sha256=human_sha, automated_review_sha256=automated_sha,
                   automated_content_status=assessment.get("status", ""),
                   archive_content_disposition=archive_decision.get("status", ""),
                   automated_context_reasons=";".join(sorted({item["reason"] for item in assessment.get("findings", [])})))
        # These original references were relative to the Phase 09 audit.
        if row["evidence_reference"].startswith("pages.jsonl#"):
            row["evidence_reference"] = "../" + row["evidence_reference"]
        if row[final.CONTAMINATION] != "yes":
            if assessment.get("status") == "context_explained":
                row[final.CONTAMINATION] = "no"
            elif assessment.get("status") == "confirmed":
                row[final.CONTAMINATION] = "yes"
            elif assessment.get("frozen_input_attention"):
                row[final.CONTAMINATION] = "unknown"
        if archive_decision and prior[final.CONTAMINATION] != "yes":
            row["evidence_reference"] = f"evidence/{evidence_sha}.json#archive-{row['article_id']}"
        if decision:
            label, section = decision["label"], decision["section"]
            row.update(human_content_decision=label, human_evidence_section=section or "",
                       human_evidence_paragraph=decision["paragraph"] or "")
            if row[final.CONTAMINATION] != "yes":
                if label == "confirmed":
                    if section in PRIMARY_TEXT_COLUMNS:
                        row[final.CONTAMINATION] = "yes"
                    elif section in SCOPED_FIELDS:
                        row[final.CONTAMINATION] = "unknown"
                else:
                    row[final.CONTAMINATION] = "no" if label == "no_evidence" else "unknown"
                if label == "confirmed" and section in SCOPED_FIELDS:
                    row["evidence_reference"] = f"evidence/{evidence_sha}.json#decision-{decision['id']}"
        rows.append(row)
    return rows


def policy_cohorts(audit, decisions, review_queue, matches=MATCHES, previews=PREVIEWS):
    cohorts = {}
    blockers = Counter()
    scoped = {key for key, row in decisions.items()
              if row["label"] == "confirmed" and row["section"] in SCOPED_FIELDS - set(PRIMARY_TEXT_COLUMNS)}
    pending_cases = {key for key in review_queue
                     if decisions.get(key, {}).get("label") != "no_evidence"
                     and not (decisions.get(key, {}).get("label") == "confirmed"
                              and decisions[key]["section"] in SCOPED_FIELDS)}
    eligible_pending = set()
    for market in final.MARKETS:
        data = final._load_inputs(market, (*final.DEVELOPMENT, *final.HOLDOUTS), matches, previews)
        for season, fixtures in data.metadata.groupby("season"):
            ids = fixtures.index
            screened, counts = final._integrity_cohort(audit, market, ids, POLICY)
            if counts["missing_audit_rows"]:
                raise ValueError("The reviewed audit is missing feature-eligible rows")
            confirmed = counts["flag_counts"][final.CONTAMINATION]["yes"]
            unresolved_scope = len(ids.intersection(scoped))
            pending = ids.intersection(pending_cases)
            eligible_pending.update(pending)
            category = "development" if season in final.DEVELOPMENT else "holdout"
            blockers[f"confirmed_{category}_market_rows"] += confirmed
            blockers[f"scope_pending_{category}_market_rows"] += unresolved_scope
            cohorts[f"{market}/{season}"] = {
                "original": counts["original_matches"], "proposed_screened": counts["screened_matches"],
                "original_ids_sha256": final._fingerprint(ids.tolist()),
                "screened_ids_sha256": final._fingerprint(screened.tolist()),
                "confirmed_contamination": confirmed, "needs_input_scope_review": unresolved_scope,
                "unresolved_content": len(pending),
            }
    return cohorts, dict(blockers), eligible_pending


def prepare_policy(directory, cases, content, attribution, payload, automated):
    base_path = AUDIT_DIR / "article_audit.csv"
    if (file_hash(base_path) != cases.source_hashes["base_audit"]
            or any(file_hash(path) != cases.source_hashes[key] for key, path in (("matches", MATCHES), ("previews", PREVIEWS)))):
        raise ValueError("The audited input files changed during review")
    if final.CONTAMINATION not in POLICY or not set(POLICY).issubset(final.EXCLUSION_RULES):
        raise ValueError("The sensitivity rules are incompatible with the frozen runner")

    human_sha, automated_sha = digest(payload), digest(automated)
    evidence = {"human_review": payload, "automated_review": automated}
    evidence_sha = digest(evidence)
    _write_json(directory / "evidence" / (evidence_sha + ".json"), evidence)
    rows = reviewed_audit_rows(csv_rows(base_path), content, evidence_sha, automated, human_sha, automated_sha)
    audit_path = directory / "article_audit.csv"
    partial = audit_path.with_suffix(".part")
    with partial.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit = final.read_integrity_audit(partial)
    attention = set(content_queue(automated)) | human_content_attention(automated, content)
    cohorts, blockers, pending = policy_cohorts(audit, content, attention, MATCHES, PREVIEWS)
    plan = final.evaluation_plan(final.load_freeze(), MATCHES, PREVIEWS, partial)
    if plan["input_sha256"] != {key: cases.source_hashes[key] for key in ("matches", "previews")}:
        raise ValueError("The frozen inputs changed during policy preparation")
    partial.replace(audit_path)

    counts = {"contamination": contamination_summary(cases, content),
              "attribution_optional_sample": attribution_summary(cases, attribution, automated["attribution_sample"])}
    draft = {
        "status": "blocked" if any(blockers.values()) else "review_pending" if pending else "proposed",
        "approved_by": None, "approved_at": None,
        "freeze_sha256": plan["freeze_sha256"], "audit_sha256": plan["audit_sha256"],
        "input_sha256": plan["input_sha256"], "human_review_snapshot_sha256": human_sha,
        "automated_review_sha256": automated_sha, "review_evidence_sha256": evidence_sha,
        "exclude_if_any": {market: list(POLICY) for market in final.MARKETS},
        "confirmed_input_blockers": blockers, "feature_eligible_cohorts": cohorts,
        "unresolved_eligible_content_articles": len(pending), **counts,
        "automated_assessment": automation_summary(cases, automated),
        "integrity_policy_approved": False, "holdout_outcomes_evaluated": False,
    }
    _write_json(directory / "proposed_policy.json", draft)
    return draft
