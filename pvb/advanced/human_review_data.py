# Responsible: Herman Dihtenko
"""Build blinded review cases from the frozen article and fixture inputs."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass

from .. import config
from ..features import sentences
from .archive_integrity import file_hash
from .attribution_review import evaluate_review
from .html_audit import MATCHES, PREVIEWS, _read
from .html_integrity import COMPARISON_COLUMNS, _review_flags
from .integrity_summary import REVIEW, REVIEW_SOURCE

AUDIT_DIR = config.ROOT / "data" / "final_integrity"
REVIEW_DIR = AUDIT_DIR / "review"
SEASONS = config.FOOTBALL_SEASONS
SALT = "pvb-phase09b-blinded-v1"
FLAGGED_COUNTS = {"2122": 36, "2223": 27, "2324": 19, "2425": 17, "2526": 24, "2627": 5}
CONTROLS_PER_SEASON = 2
SECTION_NAMES = {
    "title": "Title", "text_intro": "Introduction", "text_preview": "Match preview",
    "text_team_news": "Team news", "text_head_to_head": "Head to head", "text_verdict": "Verdict prose",
    "text_other": "Other", "pick_text": "Expert verdict heading",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def choose_cases(fixtures, flagged, control_candidates, *, per_season=CONTROLS_PER_SEASON):
    def rank(purpose, key):
        return digest([SALT, purpose, key])

    selected = {}
    for season in SEASONS:
        targets = [key for key in flagged if fixtures[key]["season"] == season]
        pool = [key for key in control_candidates if key not in flagged and fixtures[key]["season"] == season]
        negative = sorted(pool, key=lambda key: rank("control", key))[:per_season]
        if len(negative) != per_season:
            raise ValueError("Insufficient unflagged matched articles for the locked controls")
        selected.update((key, key in flagged) for key in sorted([*targets, *negative], key=lambda key: rank("order", key)))
    return selected


def load_articles(path, keys):
    columns = ("article_id", "published", "side_a", "side_b", *COMPARISON_COLUMNS)
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError("Historical preview schema is missing review fields")
        for row in reader:
            key = row["article_id"]
            if key in keys:
                if key in records:
                    raise ValueError("Duplicate review article ID")
                records[key] = {column: row[column] for column in columns}
    if records.keys() != keys:
        raise ValueError("A review article is absent from the historical previews")
    return records


def article_paragraphs(article):
    return {field: [line for line in article[field].splitlines() if line.strip()]
            for field in COMPARISON_COLUMNS if article[field].strip()}


def article_excerpt(article, fixture, sections):
    paragraphs = article_paragraphs(article)
    names = article | fixture
    indexes = {}
    for field in sections:
        if field not in paragraphs:
            raise ValueError("A flagged section is absent from the historical article")
        for i, paragraph in enumerate(paragraphs[field]):
            if _review_flags({field: paragraph}, names):
                indexes.setdefault(field, set()).update(range(max(0, i - 1), min(i + 2, len(paragraphs[field]))))
        if field not in indexes:
            raise ValueError("Unable to locate a historical flagged paragraph")
    if not sections:
        field = next(name for name in ("text_preview", "text_team_news", "text_intro", *COMPARISON_COLUMNS)
                     if name in paragraphs)
        length = len(paragraphs[field])
        i = int(digest([SALT, "excerpt", article["article_id"]]), 16) % length
        indexes[field] = set(range(max(0, i - 1), min(i + 2, length)))
    return [(field, i + 1, paragraph) for field, lines in paragraphs.items() for i, paragraph in enumerate(lines)
            if i in indexes.get(field, ())]


def sentence_context(row, article):
    sequence = sentences(article[row["section"]])
    repeated = 0
    for i, sentence in enumerate(sequence):
        if sentence != row["sentence"]:
            continue
        identifier = hashlib.sha256(json.dumps(
            (row["article_id"], row["section"], sentence, repeated), ensure_ascii=False
        ).encode()).hexdigest()
        if identifier == row["review_id"]:
            return sequence[max(0, i - 2):i], sequence[i + 1:i + 3]
        repeated += 1
    raise ValueError("The attribution sentence or occurrence differs from its frozen article")


@dataclass
class ReviewCases:
    fixtures: dict
    articles: dict
    selected: dict
    excerpts: dict
    attribution: dict
    contexts: dict
    source_hashes: dict


def load_cases():
    plan = json.loads((AUDIT_DIR / "phase08_plan.json").read_text(encoding="utf-8-sig"))
    summary = json.loads((config.ROOT / "results/advanced/integrity/summary.json").read_text(encoding="utf-8"))
    base_path = AUDIT_DIR / "article_audit.csv"
    queue_path = AUDIT_DIR / "content_review_queue.csv"
    source_hashes = {key: file_hash(path) for key, path in (
        ("matches", MATCHES), ("previews", PREVIEWS), ("base_audit", base_path), ("review_queue", queue_path),
    )}
    if (source_hashes["base_audit"] != plan["audit_sha256"]
            or source_hashes["review_queue"] != summary["private_artifact_sha256"]["content_review_queue.csv"]
            or any(source_hashes[key] != plan["input_sha256"][key] for key in ("matches", "previews"))):
        raise ValueError("Review inputs differ from the Phase 09 audit and frozen verification plan")

    columns = ("article_id", "season", "home_team", "away_team", "kickoff")
    fixtures = _read(MATCHES, columns).set_index("article_id", verify_integrity=True).to_dict("index")
    flagged = {}
    for row in csv_rows(queue_path):
        key = row["article_id"]
        if not row["season"]:
            continue
        if key in flagged or fixtures.get(key, {}).get("season") != row["season"]:
            raise ValueError("Review queue does not match the audited fixtures")
        flagged[key] = {field for fields in json.loads(row["historical_flags"]).values() for field in fields}
        if not flagged[key]:
            raise ValueError("Matched review queue has no flagged historical section")
    if Counter(fixtures[key]["season"] for key in flagged) != FLAGGED_COUNTS:
        raise ValueError("Matched review queue differs from the locked Phase 09 counts")

    coverage = Counter(row["article_id"] for row in csv_rows(base_path)
                       if row["historical_content_status"] == "no_evidence")
    selected = choose_cases(fixtures, flagged, {key for key, count in coverage.items() if count == 2})
    verified = evaluate_review(REVIEW, REVIEW_SOURCE)
    if not verified.get("expected_192_rows") or not verified["source_identities_verified"]:
        raise ValueError("The 192-sentence attribution sample failed identity verification")
    sample = sorted(csv_rows(REVIEW), key=lambda row: digest([SALT, "attribution_order", row["review_id"]]))
    attribution = {row["review_id"]: row for row in sample}
    article_ids = set(selected) | {row["article_id"] for row in attribution.values()}
    articles = load_articles(PREVIEWS, article_ids)
    excerpts = {key: article_excerpt(articles[key], fixtures[key], flagged.get(key, ())) for key in selected}
    contexts = {key: sentence_context(row, articles[row["article_id"]]) for key, row in attribution.items()}
    source_hashes.update(
        contamination_cases=digest(list(selected.items())),
        attribution_cases=digest({key: {k: v for k, v in row.items() if k != "human_label"}
                                  for key, row in attribution.items()}),
    )
    return ReviewCases(fixtures, articles, selected, excerpts, attribution, contexts, source_hashes)
