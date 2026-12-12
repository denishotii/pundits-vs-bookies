# Responsible: Herman Dihtenko
import csv
import json
from zipfile import ZipFile

import pandas as pd
import pytest
from bs4 import BeautifulSoup

from pvb.advanced import final_evaluation, integrity_summary
from pvb.advanced.archive_integrity import SIDECARS, archive_inventory, compare_parse, content_status, harvest, widget_audit
from pvb.advanced.attribution_review import evaluate_review
from pvb.advanced.html_integrity import _review_flags, timestamp
from pvb.parse import parse_preview

URL = "https://www.sportsmole.co.uk/football/example/preview/alpha-vs-beta-prediction_123.html"
PUBLISHED = "2025-08-01T10:00:00+00:00"
MODIFIED = "2025-08-01T18:00:00+00:00"
EARLY = "2025-08-01T14:00:00+00:00"
KICKOFF = "2025-08-02T14:00:00+00:00"
FETCHED = "2026-11-16T20:26:00+00:00"
SCORE = """<div class="eventBlock--big"><div class="result"><p class="value">3</p><p class="value">1</p></div>
<div class="result-mt">HT: 1-0</div><span class="result-state">FT</span>
<div class="shortIncidents"><p>Outcome Player 88'</p><img src="/icons/goal.svg"></div></div>"""


def page(*, embedded=False):
    return f"""<html><head><link rel="canonical" href="{URL}">
      <script type="application/ld+json">{{"@type":"NewsArticle","datePublished":"{PUBLISHED}",
       "dateModified":"{MODIFIED}","author":{{"name":"Example Author"}}}}</script></head>
      <body>{SCORE if not embedded else ''}<h1>Preview: Alpha vs Beta - prediction</h1>
      <div class="sm-article-body"><p>Introduction to the forthcoming match.</p>
      <h2>Match Preview</h2><p>Alpha beat Beta 4-0 last season.</p>{SCORE if embedded else ''}
      <h2>Team News</h2><p>Alpha hope to recover their captain.</p>
      <h2>Head to Head</h2><p>Beta won the last meeting 2-1.</p>
      <h2>We say: Alpha 2-0 Beta</h2><p>If this match finished level, Alpha would remain top.</p>
      <h2>Other</h2><p>Coverage starts in the afternoon.</p>
      </div></body></html>"""


def _write_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "archive"
    readme, manifest, urls, dates = (root / name for name in SIDECARS)
    readme.parent.mkdir(parents=True)
    readme.write_text("Synthetic private archive.", encoding="utf-8")
    _write_csv(manifest, {"article_id": "123", "url": URL, "status": "200", "fetched_at": FETCHED})
    _write_csv(urls, {"article_id": "123", "url": URL, "sport": "football", "sitemap_year": 2025})
    _write_csv(dates, {"article_id": "123", "published": PUBLISHED, "modified": MODIFIED,
                       "site_wide_resave": "False"})
    raw = manifest.with_name("123.html")
    raw.write_text(page(), encoding="utf-8")
    zip_path = tmp_path / "archive.zip"
    with ZipFile(zip_path, "w") as bundle:
        for path in (readme, manifest, urls, dates, raw):
            bundle.write(path, path.relative_to(root).as_posix())
    preview_path = tmp_path / "previews.csv"
    _write_csv(preview_path, parse_preview(page()))
    match_path = tmp_path / "matches.csv"
    odds = {f"{market}_odds_{side}": 3 for market in ("early", "closing") for side in ("home", "draw", "away")}
    _write_csv(match_path, {
        "article_id": "123", "season": "2526", "published": PUBLISHED, "kickoff": KICKOFF, "league": "E0",
        "home_team": "Alpha", "away_team": "Beta", "pick_home_goals": "2.0", "pick_away_goals": "0.0", "pick_result": "H", **odds,
    })  # The outcome column is intentionally absent.
    return root, zip_path, preview_path, match_path


def test_archive_inventory_checks_files_missing_ids_and_manifest_mismatch(inputs):
    root, zip_path, _, _ = inputs
    _, _, _, _, _, summary = archive_inventory(root, zip_path)
    assert summary["manifest"] == {"rows": 1, "unique_ids": 1}
    assert summary["download_status"] == {"200": 1}
    assert all(summary["zip"]["sidecar_byte_matches"].values())
    manifest = root / SIDECARS[1]
    with manifest.open("a", encoding="utf-8") as handle:
        handle.write(f"123,{URL},saved,{FETCHED}\n124,{URL},saved,{FETCHED}\n")
    _, _, _, _, _, summary = archive_inventory(root, zip_path)
    assert summary["manifest"]["duplicate_id_rows"] == 1
    assert summary["manifest_without_html"] == summary["invalid_manifest_url_id"] == 1
    assert not summary["zip"]["sidecar_byte_matches"][SIDECARS[1]]


def test_parser_excludes_external_scoreboard_from_each_section():
    soup = BeautifulSoup(page(), "html.parser")
    article = parse_preview(soup)
    assert article == parse_preview(page())
    assert article["title"] == "Preview: Alpha vs Beta - prediction"
    assert article["text_intro"].startswith("Introduction")
    assert article["text_preview"] == "Alpha beat Beta 4-0 last season."
    assert article["text_team_news"].startswith("Alpha hope")
    assert article["text_head_to_head"] == "Beta won the last meeting 2-1."
    assert article["text_verdict"].startswith("If this match")
    assert article["text_other"].startswith("Coverage")
    assert article["pick_text"] == "We say: Alpha 2-0 Beta"
    assert all("Outcome Player" not in value for value in article.values() if isinstance(value, str))
    assert _review_flags(article, article) == {}
    scores, matched = widget_audit(soup, article)
    assert scores["terminal_and_two_numeric_team_scores"] == scores["goal_incident_icons"] == 1
    assert not matched


def test_prose_flag_is_only_suspicious_but_retained_terminal_scoreboard_confirms():
    article = parse_preview(page()) | {"text_team_news": "The players applauded after this match was won."}
    flags = _review_flags(article, article)
    assert flags == {"completed_current_match_language": ["text_team_news"]}
    assert content_status(True, [], flags) == "suspicious"
    soup = BeautifulSoup(page(embedded=True), "html.parser")
    scores, fields = widget_audit(soup, parse_preview(soup))
    assert scores["widgets_intersecting_parser_nodes"] == 1
    assert fields == ["text_preview"]
    assert content_status(True, fields, {}) == "confirmed"
    assert content_status(False, [], {}) == "unverifiable"


def test_comparison_distinguishes_whitespace_from_substantive_or_missing_content():
    states = compare_parse({"title": "Title  here", "text_preview": "Old preview", "text_other": "Present"},
                           {"title": "Title here", "text_preview": "New preview"})
    assert states["title"] == "whitespace_only"
    assert states["text_preview"] == "changed"
    assert states["text_other"] == "missing"


def test_version_uses_separate_cutoffs_and_resaves_keep_unknown_flags():
    kickoff, early = (timestamp(value, "fixture") for value in (KICKOFF, EARLY))
    selected = {"datePublished": timestamp(PUBLISHED, "html"), "dateModified": timestamp(MODIFIED, "html")}
    observation = ("verified", "no", "false", selected, {}, {})
    assert integrity_summary.version_record(observation, kickoff, early, "early")[:2] == (
        "reported_modified_after_early_before_kickoff", "yes"
    )
    assert integrity_summary.version_record(observation, kickoff, kickoff, "closing")[:2] == (
        "reported_modified_before_cutoff", "no"
    )
    assert integrity_summary.version_record(("verified", "no", "true", selected, {}, {}),
                                            kickoff, early, "early")[:2] == ("site_wide_resave", "unknown")
    after_kick = selected | {"dateModified": timestamp("2025-08-02T15:00:00Z", "html")}
    assert integrity_summary.version_record(("verified", "no", "false", after_kick, {}, {}),
                                            kickoff, kickoff, "closing")[:2] == (
        "reported_modified_after_kickoff", "yes"
    )
    after_early_publication = selected | {"datePublished": timestamp("2025-08-01T17:00:00Z", "html")}
    assert integrity_summary.version_record(("verified", "no", "false", after_early_publication, {}, {}),
                                            kickoff, early, "early")[0] == "publication_after_cutoff"
    assert timestamp("2025-08-01T16:00:00.1+02:00", "html").precision == "fractional_second"
    assert timestamp("2025-08-01T16:00:00+02:00", "html").earliest == early.earliest


@pytest.mark.usefixtures("frozen_versions")
def test_harvest_summarize_and_frozen_plan_do_not_require_holdout_results(inputs, tmp_path, monkeypatch):
    root, zip_path, preview_path, match_path = inputs
    private = tmp_path / "private"
    before = preview_path.read_bytes()

    def unexpected(*args, **kwargs):
        raise AssertionError("Integrity audit may not fit models or load outcomes")

    monkeypatch.setattr(final_evaluation, "_read_outcomes", unexpected)
    monkeypatch.setattr(final_evaluation, "_fit_forecasts", unexpected)
    monkeypatch.setattr(integrity_summary, "REVIEW", tmp_path / "missing.csv")
    inventory = harvest(root, zip_path, preview_path, match_path, private, workers=1)
    assert inventory["streaming_counts"]["zip_crc_and_size_match"] == 1
    assert inventory["historical_inputs_unchanged"]
    summary = integrity_summary.summarize(private, tmp_path / "results", match_path, preview_path)
    audit_path = private / "article_audit.csv"
    audit = final_evaluation.read_integrity_audit(audit_path)
    assert len(audit) == 2
    assert summary["archive_and_matched"]["football"]["reproduction_rows"] == {"exact": 1}
    assert summary["archive_and_matched"]["football"]["archive_vs_matched_pick"] == {"exact": 1}
    assert summary["eligible_audit_coverage"]["early/2526"]["rows_missing_from_table"] == 0
    assert audit.loc[("early", "123"), integrity_summary.POST_CUTOFF] == "yes"
    assert audit.loc[("closing", "123"), integrity_summary.POST_CUTOFF] == "no"
    frozen = final_evaluation.load_freeze()
    plan = final_evaluation.evaluation_plan(frozen, match_path, preview_path, audit_path)
    assert plan["holdout_outcomes_evaluated"] is plan["integrity_policy_approved"] is False
    proposal = private / "proposed_policy.json"
    assert json.loads(proposal.read_text(encoding="utf-8"))["status"] == "proposed"
    assert (private / "content_review_queue.csv").read_text(encoding="utf-8").splitlines() == [
        ",".join(integrity_summary.REVIEW_COLUMNS)
    ]
    with pytest.raises(ValueError, match="Integrity approval must bind"):
        final_evaluation.evaluation_plan(frozen, match_path, preview_path, audit_path, proposal)
    assert preview_path.read_bytes() == before and not (private / "approval.json").exists()


def test_review_reports_no_metrics_until_human_labels_are_supplied(tmp_path):
    sample = tmp_path / "test_only.csv"
    row = {"article_id": "123", "section": "text_preview", "sentence": "Example.", "season": "2324",
           "home_team": "Alpha", "away_team": "Beta", "review_id": "0" * 64, "phase06b_proposal": "home",
           "phase06b_ambiguous": "False", "phase06b_unresolved": "False", "phase06b_conflicting": "False",
           "human_label": ""}
    pd.DataFrame([row]).to_csv(sample, index=False)
    assert evaluate_review(sample)["status"] == "unlabeled"
    assert "classwise" not in evaluate_review(sample)
    _write_csv(sample, row | {"human_label": "away"})
    report = evaluate_review(sample)
    assert report["confusion_matrix_human_rows_proposed_columns"][1][0] == 1
    assert report["classwise"]["away"]["recall"] == 0
