# Responsible: Herman Dihtenko
import csv
import json
from contextlib import closing
from types import SimpleNamespace

import pandas as pd
import pytest

from pvb.advanced import final_evaluation as final
from pvb.advanced import human_review as ui
from pvb.advanced import review_decisions as review
from pvb.advanced.archive_adjudication import SCHEMA, apply_archive_adjudications
from pvb.advanced.contextual_review import assess_article, content_queue, reduced_attribution_sample
from pvb.advanced.human_review_data import SEASONS, choose_cases, digest, sentence_context
from pvb.advanced.html_integrity import COMPARISON_COLUMNS


@pytest.fixture
def cases():
    return SimpleNamespace(
        fixtures={"fixture": {"home_team": "Alpha", "away_team": "Beta", "season": "2526",
                              "kickoff": "2025-08-02T14:00:00Z"}},
        articles={"fixture": {**dict.fromkeys(COMPARISON_COLUMNS, ""), "title": "Fixture preview",
                              "published": "2025-08-01T10:00:00Z",
                              "text_preview": "One sentence. Alpha have a new manager. Another sentence.",
                              "result": "HIDDEN ACTUAL RESULT", "model_prediction": "HIDDEN PREDICTION"}},
        excerpts={"fixture": [("text_preview", 1, "Alpha have a new manager.")]},
        selected={"fixture": True},
        attribution={"sentence": {"home_team": "Alpha", "away_team": "Beta", "section": "text_preview",
                                   "sentence": "Alpha have a new manager.", "human_label": "",
                                   "phase06b_proposal": "away"}},
        contexts={"sentence": (["One sentence."], ["Another sentence."])},
        source_hashes={"sample": "synthetic"},
    )


def test_control_selection_is_deterministic_disjoint_and_stratified():
    fixtures = {f"{season}-{i}": {"season": season} for season in SEASONS for i in range(6)}
    flagged = {key for key in fixtures if key.endswith("-0")}
    a = choose_cases(fixtures, flagged, list(fixtures))
    b = choose_cases(fixtures, sorted(flagged, reverse=True), list(reversed(fixtures)))
    assert list(a.items()) == list(b.items())
    assert {key for key, is_flagged in a.items() if is_flagged} == flagged
    for season in SEASONS:
        assert sum(key.startswith(season) and not is_flagged for key, is_flagged in a.items()) == 2


def test_sentence_context_uses_review_identity_for_occurrences():
    import hashlib

    identity = ("fixture", "text_preview", "Alpha are ready.", 1)
    row = dict(zip(("article_id", "section", "sentence"), identity[:3]))
    row["review_id"] = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()
    article = {"text_preview": "First. Alpha are ready. Middle. Again. Alpha are ready. Last."}
    assert sentence_context(row, article) == (["Middle.", "Again."], ["Last."])


def test_rendering_hides_results_predictions_and_verdict(cases, capsys):
    ui.show_article(cases, "fixture")
    ui.show_sentence(cases, "sentence")
    shown = capsys.readouterr().out
    assert "2025-08-" in shown and "Alpha" in shown and "Beta" in shown
    assert "Another sentence." in shown and "Match preview" in shown
    assert "HIDDEN" not in shown and "Frozen proposal" not in shown and "flagged" not in shown


def test_interactive_attribution_reveals_proposal_only_after_save(cases, tmp_path, monkeypatch, capsys):
    prompts = iter(("1", "q"))
    with closing(review.open_decisions(tmp_path, cases.source_hashes)) as db:
        def answer(prompt):
            response = next(prompts)
            shown = capsys.readouterr().out
            if response == "1":
                assert "Frozen proposal" not in shown
                assert not review.snapshot(db, cases)[1]
            else:
                assert "Frozen proposal for the submitted sentence: Away team" in shown
                assert review.snapshot(db, cases)[1]["sentence"]["label"] == "home"
            return response

        monkeypatch.setattr("builtins.input", answer)
        ui.run_review(cases, db, review.ATTRIBUTION, {"attribution_sample": ["sentence"]})


def test_autosave_preserves_existing_decisions_and_supports_uncertain_revision(cases, tmp_path):
    with closing(review.open_decisions(tmp_path, cases.source_hashes)) as db:
        review.save_decision(db, cases, review.CONTENT, "fixture", "uncertain", note="synthetic note")
        with pytest.raises(ValueError, match="section and paragraph"):
            review.save_decision(db, cases, review.CONTENT, "fixture", "confirmed")
    with closing(review.open_decisions(tmp_path, cases.source_hashes)) as db:
        review.save_decision(db, cases, review.CONTENT, "fixture", "confirmed", evidence=("text_preview", 1),
                             previous="uncertain")
        with pytest.raises(ValueError, match="preserved"):
            review.save_decision(db, cases, review.CONTENT, "fixture", "no_evidence", previous="confirmed")
        cases.attribution["sentence"]["human_label"] = "neither"
        with pytest.raises(ValueError, match="source sample"):
            review.save_decision(db, cases, review.ATTRIBUTION, "sentence", "away")
        content, attribution, history = review.snapshot(db, cases)
        assert [row["label"] for row in history["decisions"]] == ["uncertain", "confirmed"]
        assert content["fixture"]["label"] == "confirmed"
        assert attribution["sentence"]["label"] == "neither"
    with pytest.raises(ValueError, match="Source inputs changed"):
        review.open_decisions(tmp_path, {"sample": "different"})


def test_attribution_metrics_use_only_adjudicated_and_count_uncertain(cases):
    cases.attribution.update({
        "right": {"phase06b_proposal": "away"},
        "uncertain": {"phase06b_proposal": "both"},
        "missing": {"phase06b_proposal": "neither"},
    })
    stats = review.attribution_summary(cases, {"sentence": {"label": "home"}, "right": {"label": "away"},
                                               "uncertain": {"label": "uncertain"}})
    assert stats["annotated"] == 3 and stats["annotation_coverage"] == 0.75
    assert stats["uncertain"] == stats["unreviewed"] == 1
    assert stats["adjudicated"] == 2 and stats["agreement_on_adjudicated"] == 0.5
    assert stats["confusion_matrix_human_rows_proposed_columns"][0][1] == 1
    assert stats["classwise"]["away"]["precision"] == 0.5
    assert stats["classwise"]["away"]["recall"] == 1
    assert stats["classwise"]["away"]["f1"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(("season", "partition"), [("2223", "development"), ("2526", "holdout")])
@pytest.mark.usefixtures("frozen_versions")
def test_prepare_hashes_bind_review_and_confirmed_input_blocks_draft(cases, tmp_path, monkeypatch, season, partition):
    base = tmp_path / "article_audit.csv"
    with base.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(final.AUDIT_COLUMNS)
        for market in final.MARKETS:
            writer.writerow(("fixture", market, "verified", "no", "yes", "unknown", "pages.jsonl#line=1"))
    matches = tmp_path / "matches.csv"
    previews = tmp_path / "previews.csv"
    for path in (matches, previews):
        path.write_text("Synthetic input without realized outcomes.", encoding="utf-8")
    cases.source_hashes |= {"base_audit": review.file_hash(base), "matches": review.file_hash(matches),
                            "previews": review.file_hash(previews)}
    monkeypatch.setattr(review, "AUDIT_DIR", tmp_path)
    monkeypatch.setattr(review, "MATCHES", matches)
    monkeypatch.setattr(review, "PREVIEWS", previews)
    monkeypatch.setattr(final, "_load_inputs", lambda *args: SimpleNamespace(
        metadata=pd.DataFrame({"season": [season]}, index=pd.Index(["fixture"], name="article_id"))
    ))

    def prohibited(*args, **kwargs):
        raise AssertionError("Preparation must never read outcomes or fit models")

    monkeypatch.setattr(final, "_read_outcomes", prohibited)
    monkeypatch.setattr(final, "_fit_forecasts", prohibited)
    directory = tmp_path / "review"
    auto = {
        "content": {"fixture": {"status": "uncertain", "frozen_input_attention": True, "findings": []}},
        "attribution": {}, "attribution_sample": ["sentence"],
    }
    with closing(review.open_decisions(directory, cases.source_hashes)) as db:
        explained = auto | {"content": {"fixture": {
            "status": "context_explained", "frozen_input_attention": False, "findings": [],
        }}}
        proposed = review.prepare_policy(directory, cases, *review.snapshot(db, cases), explained)
        assert proposed["status"] == "proposed"
        assert proposed["attribution_optional_sample"]["unreviewed"] == 1
        assert final.read_integrity_audit(directory / "article_audit.csv")[final.CONTAMINATION].eq("no").all()
        pending = review.prepare_policy(directory, cases, *review.snapshot(db, cases), auto)
        assert pending["status"] == "review_pending"
        assert pending["feature_eligible_cohorts"][f"early/{season}"]["proposed_screened"] == 0
        assert set(pending["exclude_if_any"]["early"]).issubset(final.EXCLUSION_RULES)
        review.save_decision(db, cases, review.ATTRIBUTION, "sentence", "home")
        changed = review.prepare_policy(directory, cases, *review.snapshot(db, cases), auto)
        assert changed["audit_sha256"] != pending["audit_sha256"]
        review.save_decision(db, cases, review.CONTENT, "fixture", "confirmed", evidence=("text_preview", 1))
        blocked = review.prepare_policy(directory, cases, *review.snapshot(db, cases), auto)
    assert blocked["status"] == "blocked" and blocked["confirmed_input_blockers"][f"confirmed_{partition}_market_rows"] == 2
    assert blocked["audit_sha256"] != changed["audit_sha256"]
    audit = final.read_integrity_audit(directory / "article_audit.csv")
    assert audit[final.CONTAMINATION].eq("yes").all()
    assert audit["evidence_reference"].str.startswith("evidence/").all()
    assert review.file_hash(base) == cases.source_hashes["base_audit"] and not (directory / "approval.json").exists()
    with pytest.raises(ValueError, match="Integrity approval must bind"):
        final.evaluation_plan(final.load_freeze(), matches, previews, directory / "article_audit.csv",
                              directory / "proposed_policy.json")


@pytest.mark.parametrize(("text", "status", "reason"), [
    ("Last weekend Alpha hosted Beta in a fixture that ended 2-1.",
     "context_explained", "explicit_prior_fixture"),
    ("Two of the last three meetings between Alpha and Beta have finished 2-1.",
     "context_explained", "recurring_head_to_head_results"),
    ("If this match ended 2-1, Alpha would stay top.",
     "context_explained", "conditional_result"),
    ("We expect this match will be won by Alpha.", "no_evidence_detected", None),
    ("Last season Alpha won, but this match ended 2-1.",
     "uncertain", "current_fixture_outcome_claim"),
    ("Final score was Alpha 2-1 Beta.", "uncertain", "current_fixture_outcome_claim"),
    ("If Alpha can repeat last season's win they will stay top; this match ended 2-1.",
     "uncertain", "current_fixture_outcome_claim"),
    ("Last season the sides met here.\nAlpha then restored the lead at the final whistle.",
     "context_explained", "linked_historical_context"),
])
def test_contextual_review_separates_result_claims_from_prior_or_speculative_prose(cases, text, status, reason):
    article = cases.articles["fixture"] | {"text_preview": text, "side_a": "Alpha", "side_b": "Beta"}
    result = assess_article(article, cases.fixtures["fixture"], {"Alpha", "Beta", "Gamma"})
    assert result["status"] == status
    if reason is not None:
        assert reason in {finding["reason"] for finding in result["findings"]}
    assert result["frozen_input_attention"] == (status == "uncertain")


def test_reduced_attribution_sample_covers_every_proposal_season_stratum():
    from collections import Counter
    from pvb.advanced.team_text import LABELS

    sample = {f"{label}-{season}-{i}": {"phase06b_proposal": label, "season": season, "human_label": ""}
              for label in LABELS for season in SEASONS[:4] for i in range(4)}
    checks = {key: {"reproduced": True} | dict.fromkeys((
        "shared_name", "unresolved_reference", "name_role_conflict",
        "explicit_proposal_disagreement", "neighbor_only_team_reference",
    ), key.endswith("-1")) for key in sample}
    result = reduced_attribution_sample(sample, checks)
    assert len(result) == 24
    assert set(Counter(sample[key]["phase06b_proposal"] for key in result).values()) == {6}
    assert len({(sample[key]["phase06b_proposal"], sample[key]["season"]) for key in result}) == 16
    assert reduced_attribution_sample(dict(reversed(list(sample.items()))), checks) == result
    assert all(not row["human_label"] for row in sample.values())


@pytest.mark.parametrize("status", ["no_evidence", "uncertain", "confirmed"])
def test_archive_adjudication_binds_original_paragraph_and_keeps_human_records_separate(cases, tmp_path, status):
    baseline = {"content": {"fixture": {
        "status": "uncertain", "frozen_input_attention": True,
        "findings": [{"reason": "current_fixture_outcome_claim", "field": "text_preview", "paragraph": 1}],
    }}}
    path = tmp_path / "phase09c_adjudications.json"
    payload = {
        "schema": SCHEMA, "source_hashes": cases.source_hashes, "phase09b_assessment_sha256": digest(baseline),
        "decisions": {"fixture": {
            "status": status, "reason": "Synthetic archive observation", "season": "2526",
            "fixture_kickoff": cases.fixtures["fixture"]["kickoff"], "archived_html_sha256": "0" * 64,
            "evidence": [{"field": "text_preview", "paragraph": 1, "flagged": True,
                          "paragraph_sha256": digest(cases.articles["fixture"]["text_preview"])}],
        }},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    resolved = apply_archive_adjudications(cases, baseline, path)
    assert content_queue(resolved) == (["fixture"] if status == "uncertain" else [])
    assert content_queue(baseline) == ["fixture"]
    row = {"article_id": "fixture", "evidence_reference": "pages.jsonl#line=1", final.CONTAMINATION: "unknown"}
    extracted = review.reviewed_audit_rows([row], {}, "evidence", resolved, "human", "automatic")[0]
    assert extracted["human_content_decision"] == "" and extracted["archive_content_disposition"] == status
    assert extracted[final.CONTAMINATION] == {"no_evidence": "no", "uncertain": "unknown", "confirmed": "yes"}[status]
    cases.articles["fixture"]["text_preview"] += " Changed."
    with pytest.raises(ValueError, match="changed or missing paragraph"):
        apply_archive_adjudications(cases, baseline, path)
