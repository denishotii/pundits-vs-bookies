# Responsible: Herman Dihtenko
"""Bind local archive-backed content adjudications to the Phase 09B inputs."""
from __future__ import annotations

import json
import re

from .contextual_review import EXPLAINED, content_queue
from .human_review_data import article_paragraphs, digest
from .preprocessing import PRIMARY_TEXT_COLUMNS

SCHEMA = "phase09c-archive-context-v1"
DISPOSITIONS = {"no_evidence", "confirmed", "uncertain"}


def apply_archive_adjudications(cases, baseline, path):
    if not path.is_file():
        return baseline

    review = json.loads(path.read_text(encoding="utf-8"))
    decisions = review["decisions"]
    if (review["schema"] != SCHEMA or review["source_hashes"] != cases.source_hashes
            or review["phase09b_assessment_sha256"] != digest(baseline)
            or set(decisions) != set(content_queue(baseline))):
        raise ValueError("Archive adjudications do not match the Phase 09B input snapshot and queue")

    content = baseline["content"].copy()
    for key, decision in decisions.items():
        status = decision["status"]
        expected = {(item["field"], item["paragraph"]) for item in content[key]["findings"]
                    if item["reason"] not in EXPLAINED}
        observed = {(item["field"], item["paragraph"]) for item in decision["evidence"] if item["flagged"]}
        if (status not in DISPOSITIONS or not decision["reason"].strip() or not expected or expected != observed
                or decision["fixture_kickoff"] != cases.fixtures[key]["kickoff"]
                or decision["season"] != cases.fixtures[key]["season"]
                or not re.fullmatch(r"[a-f0-9]{64}", decision["archived_html_sha256"])):
            raise ValueError("Archive adjudication is missing a decision or its original evidence")
        paragraphs = article_paragraphs(cases.articles[key])
        for item in decision["evidence"]:
            lines = paragraphs.get(item["field"], ())
            number = item["paragraph"]
            if not 1 <= number <= len(lines) or item["paragraph_sha256"] != digest(lines[number - 1]):
                raise ValueError("An archive adjudication cites a changed or missing paragraph")
        if status == "confirmed" and not any(field in PRIMARY_TEXT_COLUMNS for field, _ in observed):
            raise ValueError("A confirmed archive adjudication must identify a frozen primary text input")
        if status != "uncertain":
            content[key] = content[key] | {
                "status": "context_explained" if status == "no_evidence" else "confirmed",
                "frozen_input_attention": status == "confirmed",
            }
    return baseline | {"content": content, "archive_adjudications": review}
