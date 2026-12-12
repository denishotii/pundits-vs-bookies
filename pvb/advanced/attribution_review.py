# Responsible: Herman Dihtenko
"""Validate and score a locally annotated attribution review sample."""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .archive_integrity import file_hash
from .team_text import LABELS

IDENTITY = ("article_id", "section", "sentence")
FLAGS = ("phase06b_ambiguous", "phase06b_unresolved", "phase06b_conflicting")


def evaluate_review(sample_path, source_path=None):
    if not sample_path.is_file():
        return {"status": "missing_sample", "recognized_human_labels": 0}
    frame = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    required = {*IDENTITY, *FLAGS, "season", "home_team", "away_team", "review_id", "phase06b_proposal", "human_label"}
    if (not required.issubset(frame) or not frame["review_id"].is_unique
            or not frame["review_id"].str.fullmatch(r"[0-9a-f]{64}").all()
            or frame[[*IDENTITY, "season", "home_team", "away_team"]].apply(lambda col: col.str.strip().eq("")).any().any()
            or not frame["phase06b_proposal"].isin(LABELS).all()
            or not frame[list(FLAGS)].isin(("True", "False")).all().all()):
        raise ValueError("Invalid private attribution review structure")
    source_verified = None
    if source_path is not None and source_path.is_file():
        source = pd.read_csv(source_path, usecols=list(IDENTITY), dtype=str, keep_default_na=False)
        occurrence = source.groupby(list(IDENTITY), sort=False).cumcount()
        identity = {
            hashlib.sha256(json.dumps((*values, i), ensure_ascii=False).encode()).hexdigest(): values
            for i, values in zip(occurrence, source.itertuples(index=False, name=None), strict=True)
        }
        source_verified = all(identity.get(row[0]) == row[1:]
                              for row in frame[["review_id", *IDENTITY]].itertuples(index=False, name=None))
        if not source_verified:
            raise ValueError("Attribution review IDs or sentence identities differ from Phase 06A")
    label = frame["human_label"].str.strip().str.lower()
    valid = label.isin(LABELS)
    review = {
        "status": "complete" if valid.all() and len(frame) else "partial" if valid.any() else "unlabeled",
        "sample_rows": len(frame), "source_identities_verified": source_verified,
        "expected_192_rows": len(frame) == 192,
        "sample_sha256": file_hash(sample_path),
        "proposals": Counter(frame["phase06b_proposal"]),
        "recognized_human_labels": int(valid.sum()), "invalid_nonempty_labels": int((label.ne("") & ~valid).sum()),
        "labeled_by_proposed_class": Counter(frame.loc[valid, "phase06b_proposal"]),
        "sampling": "Deterministic stratification by proposal, season and flagged cases from an earlier sample. "
                    "Metrics are conditional on this reviewed subset and do not estimate population agreement.",
    }
    if valid.any():
        human, proposed = label[valid], frame.loc[valid, "phase06b_proposal"]
        matrix = confusion_matrix(human, proposed, labels=LABELS)
        precision, recall, f1, support = precision_recall_fscore_support(
            human, proposed, labels=LABELS, zero_division=float("nan")
        )
        def number(value):
            return None if pd.isna(value) else float(value)

        review.update(
            labeled_subset_agreement=float(human.eq(proposed).mean()),
            matrix_labels=list(LABELS), confusion_matrix_human_rows_proposed_columns=matrix.tolist(),
            classwise={key: {"precision": number(p), "recall": number(r), "f1": number(f), "human_support": int(n)}
                       for key, p, r, f, n in zip(LABELS, precision, recall, f1, support, strict=True)},
        )
    return review
