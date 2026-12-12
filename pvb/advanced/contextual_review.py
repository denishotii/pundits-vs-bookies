# Responsible: Herman Dihtenko
"""Deterministic, outcome-blind checks for the private Phase 09B queues."""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime

from ..features import sentences
from ..matching import same_team
from .diagnostic_data import _name_form
from .html_integrity import _review_flags
from .human_review_data import article_paragraphs, digest
from .preprocessing import PRIMARY_TEXT_COLUMNS
from .team_text import LABELS, TeamAttribution

RULESET = "phase09b-context-v1"
FROZEN_FIELDS = {*PRIMARY_TEXT_COLUMNS, "title", "pick_text"}
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")
WEEKDAY = re.compile(r"\b(?:on|last) (" + "|".join(WEEKDAYS) + r")\b|\b(" + "|".join(WEEKDAYS)
                     + r")['’]s\s+(?:[\d–-]+\s+)?(?:win|loss|draw|defeat|victory|match|game)", re.I)
HISTORICAL = re.compile(
    r"\b(?:last (?:time(?: out| they met)?|season|term|year|week(?:end)?|month|meeting|encounter|fixture|game|match|campaign)"
    r"|(?:previous|reverse|most recent|earlier) (?:season|meeting|encounter|fixture|game|match|round|campaign)"
    r"|head[- ]to[- ]head record|back in (?:[a-z]+\s+)?\d{4}|\d+ (?:days?|weeks?|months?|years?) ago"
    r"|earlier (?:this (?:season|week|month|year)|in the (?:season|campaign))|opening (?:day|weekend|round)"
    r"|first[- ]leg (?:win|loss|draw|defeat|victory|result)|(?:in|from) the first leg"
    r"|(?:in|from) their (?:last|previous|first) (?:\w+\s+){0,2}(?:match|fixture|game|meeting)"
    r"|(?:having|after) (?:previously|already) (?:won|lost|drawn|beaten)"
    r"|(?:last|previously) (?:hosted|visited|played|faced|met|took on|clashed)"
    r"|the (?:last|past|previous) (?:\w+ ){0,4}(?:meetings|encounters|matches|games|fixtures|clashes)"
    r"|(?:on|during) (?:that|the previous) occasion"
    r"|(?:their|the|a) (?:recent|previous|prior|earlier|only other) (?:[\w-]+ ){0,4}"
    r"(?:clash|match|meeting|game|encounter|fixture)"
    r"|(?:when|since) (?:they|the (?:two )?sides|the two teams|these clubs) (?:last |previously )"
    r"(?:met|played|clashed|faced)"
    r"|coming off the back of|on the back of (?:a|an|their)\b)", re.I
)
DATE = re.compile(r"\b(?:in|on|back in) (?:(?:[1-3]?\d(?:st|nd|rd|th)? )?"
                  r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
                  r"(?: (?:[1-3]?\d(?:st|nd|rd|th)?|20\d{2}))?|20\d{2})\b", re.I)
CURRENT = r"(?:this|today['’]s|tonight['’]s|the current) (?:match|game|fixture|clash|encounter|meeting|contest)"
CURRENT_CLAIM = re.compile(
    rf"\b(?:{CURRENT} (?:has |had |already |now )?(?:ended|finished|concluded|was won|was decided|resulted)\b"
    rf"|(?:won|lost|drew|clinched|edged) {CURRENT}\b|(?:the match|the game) (?:has|had) (?:ended|finished|concluded))",
    re.I)
CURRENT_PRIMER = re.compile(
    rf"\b(?:(?:in the (?:build[- ]up|lead[- ]up) to|ahead of|prior to|before|(?:go(?:ing)?|head(?:ing)?|"
    rf"com(?:e|ing)) into|prepar(?:e|ing) for|approach(?:ing)?|enter(?:s|ing)?)\s+{CURRENT})\b", re.I
)
CURRENT_MARKER = re.compile(
    r"^(?:post[- ]match (?:report|update|reaction)|(?:final score|full[- ]time(?: result| score)?|match report)\s*[:–-])"
    r"|\b(?:at|after) the final whistle\b", re.I
)
CORRECTION = re.compile(r"^(?:update|correction|editor['’]s note)\s*:.*\b(?:result|final score|full[- ]time)\b", re.I)
PREDICTION = re.compile(r"^(?:we (?:say|predict|expect|anticipate|fancy|can see)|prediction)\b"
                        r"|\b(?:expect(?:ing)?|predict(?:ing)?|tip(?:ping)?)\b.{0,90}\b(?:to|will|would)\b", re.I)
HYPOTHETICAL = re.compile(r"(?:^|[,;])\s*(?:if|unless|assuming|should|were)\b|\b(?:would have|could have|were to)\b", re.I)
ACCT_CONTEXT = re.compile(
    r"^(?:that|the|this) (?:result|defeat|victory|win|draw|loss)|^(?:they|the two sides) "
    r"(?:then|subsequently|also)|^(?:however|thereafter|subsequently|afterwards)\b"
    r"|\b(?:that (?:day|occasion)|in (?:that|the same) (?:game|match|fixture)|in the process"
    r"|(?:opened|doubled|halved) the (?:scoring|lead|deficit)|(?:restored|extended) the lead"
    r"|(?:converted|netted|scored) (?:to|the|an?))\b", re.I
)
SERIES = re.compile(r"\b(?:meetings|encounters|fixtures|games|matches|clashes)\b.{0,60}"
                    r"\b(?:have (?:all |each )?(?:ended|finished)|ended on aggregate)\b"
                    r"|\b(?:in|of) the (?:last|past|previous) (?:\w+ ){0,3}(?:meetings|encounters|clashes)\b", re.I)
REPEATED_SCORE = re.compile(r"\b(?:time that|times that)\b.{0,55}\b(?:has|have) (?:ended|finished)\b", re.I)
SEASON_LABEL = re.compile(r"\b(?:during|in|back in|from) (?:the )?(?P<year>20\d{2})[-/–]\d{2,4}\b", re.I)
RESULT_SEQUENCE = re.compile(
    r"\b(?:followed (?:up|by)|responded to|bounced back from|on the back of|off the back of"
    r"|(?:have|having) since (?:won|lost|drawn|beaten)|since (?:then|their)"
    r"|(?:came|come) into (?:this|the) (?:match|game|fixture|clash)|since (?:they|the sides) last"
    r"|(?:was|were) (?:a|the) (?:first|second|third|fourth|last|penultimate) (?:game|fixture|match) of (?:the|their)"
    r"|(?:have|had) (?:met|clashed|faced off) before)\b", re.I
)
SEPARATE_CLAUSE = re.compile(r";|[,–—]\s*(?:but|however|yet|meanwhile)\b", re.I)
NON_MATCH_ENDING = re.compile(
    r"\b(?:ended|finished) (?:(?:their|a|the|an|its|his|her) )?(?:[\w-]+ ){0,4}"
    r"(?:run|streak|spell|wait|drought|sequence)\b", re.I
)
RESULT_TO_OPPONENT = (
    r"\b(?:against|over|to|at|by|beat|beating|defeated|overcame|drew with)\s+"
    r"(?P<opponent>{})\b"
)
SCORE = r"\d{1,2}\s*[-–—:]\s*\d{1,2}"
SCORED_HEADLINE = re.compile(rf"^(?P<left>[^.!?]+?)\s+{SCORE}\s+(?P<right>[^.!?]+?)\s*[.!]?$")
SCORE_HEADING_PREFIX = re.compile(r"^(?:final score|full[- ]time(?: score| result)?|result)\s*(?::|was\b)\s*", re.I)
FROZEN_PROPOSAL_FLAGS = ("phase06b_ambiguous", "phase06b_unresolved", "phase06b_conflicting")


def _other_teams(fixture, article, names):
    participants = [fixture["home_team"], fixture["away_team"], article["side_a"], article["side_b"]]
    choices = sorted((name for name in names if not any(same_team(name, side) for side in participants if side)),
                     key=lambda name: (-len(name), name))
    return re.compile(RESULT_TO_OPPONENT.format("|".join(map(re.escape, choices))), re.I) if choices else None


def _historical_frame(sentence, fixture):
    kickoff = datetime.fromisoformat(fixture["kickoff"])
    labelled = SEASON_LABEL.search(sentence)
    if labelled and int(labelled["year"]) < kickoff.year - (kickoff.month < 7):
        return "explicit_prior_fixture"
    if SERIES.search(sentence):
        return "recurring_head_to_head_results"
    if HISTORICAL.search(sentence):
        return "explicit_prior_fixture"
    marker = WEEKDAY.search(sentence)
    day = next((group for group in marker.groups() if group), None) if marker else None
    if day and day.casefold() != WEEKDAYS[kickoff.weekday()].casefold():
        return "different_fixture_day"
    dated = DATE.search(sentence)
    if dated:
        value = dated[0].casefold()
        # A year or month can identify an earlier event only if it cannot describe this kickoff.
        year = re.search(r"\b20\d{2}\b", value)
        if year and int(year[0]) < kickoff.year:
            return "different_fixture_day"
        if any(month in value for month in MONTHS) and MONTHS[kickoff.month - 1] not in value:
            return "different_fixture_day"
    return None


def _score_heading(sentence, names):
    match = SCORED_HEADLINE.fullmatch(SCORE_HEADING_PREFIX.sub("", sentence))
    return bool(match and any(side and same_team(match["left"], side) for side in (names["home_team"], names["side_a"]))
                and any(side and same_team(match["right"], side) for side in (names["away_team"], names["side_b"])))


def context_reason(sentence, prior, fixture, opponent, *, current_claim=False):
    if CORRECTION.search(sentence):
        return "outcome_update_or_correction"
    claim = CURRENT_CLAIM.search(sentence) if current_claim else None
    forecast, condition = PREDICTION.search(sentence), HYPOTHETICAL.search(sentence)
    if forecast and (not claim or forecast.start() < claim.start()
                     and not SEPARATE_CLAUSE.search(sentence[forecast.end():claim.start()])):
        return "explicit_prediction"
    if condition and (not claim or condition.start() < claim.start()
                      and not SEPARATE_CLAUSE.search(sentence[condition.end():claim.start()])):
        return "conditional_result"
    preceding_history = any(_historical_frame(unit, fixture) for unit in prior)
    if current_claim:
        if REPEATED_SCORE.search(sentence) and (_historical_frame(sentence, fixture) or preceding_history):
            return "recurring_head_to_head_results"
        return "current_fixture_outcome_claim"
    if CURRENT_PRIMER.search(sentence):
        return "earlier_result_in_pre_match_setup"
    historical = _historical_frame(sentence, fixture)
    if historical:
        return historical
    if opponent and opponent.search(sentence):
        return "different_opponent"
    if RESULT_SEQUENCE.search(sentence):
        return "earlier_result_in_pre_match_setup"
    if ACCT_CONTEXT.search(sentence) and preceding_history and not CURRENT_PRIMER.search(sentence):
        return "linked_historical_context"
    ending = NON_MATCH_ENDING.search(sentence)
    if ending and not CURRENT_MARKER.search(sentence) and not re.search(SCORE, sentence):
        return "non_match_completion"
    return "time_or_fixture_unresolved"


EXPLAINED = {
    "explicit_prediction", "conditional_result", "earlier_result_in_pre_match_setup", "explicit_prior_fixture",
    "different_fixture_day", "different_opponent", "linked_historical_context", "recurring_head_to_head_results",
    "non_match_completion",
}
SUSPECT = {"current_fixture_outcome_claim", "outcome_update_or_correction"}


def assess_article(article, fixture, known_teams):
    findings = []
    names = article | fixture
    opponent = _other_teams(fixture, article, known_teams)
    for field, paragraphs in article_paragraphs(article).items():
        previous = []
        for paragraph_no, paragraph in enumerate(paragraphs, 1):
            units = sentences(paragraph)
            # The original heuristic is sometimes sensitive to paragraph boundaries.
            paragraph_flags = _review_flags({field: paragraph}, names)
            found_original_signal = False
            for index, sentence in enumerate(units, 1):
                original = _review_flags({field: sentence}, names)
                strong = bool(CURRENT_CLAIM.search(sentence) or _score_heading(sentence, names)
                              or "labelled_fixture_result" in original)
                if original or strong or CURRENT_MARKER.search(sentence) or CORRECTION.search(sentence):
                    prior = [*previous[-2:], *units[:index - 1]][-3:]
                    reason = context_reason(sentence, prior, fixture, opponent, current_claim=strong)
                    findings.append({"field": field, "paragraph": paragraph_no, "sentence": index, "reason": reason})
                found_original_signal |= bool(original)
            if paragraph_flags and not found_original_signal:
                findings.append({"field": field, "paragraph": paragraph_no, "sentence": None,
                                 "reason": "time_or_fixture_unresolved"})
            previous = units
    unresolved = [item for item in findings if item["reason"] not in EXPLAINED]
    status = "uncertain" if unresolved else "context_explained" if findings else "no_evidence_detected"
    return {"status": status, "findings": findings,
            "frozen_input_attention": any(item["field"] in FROZEN_FIELDS for item in unresolved)}


def assess_attribution(cases):
    assessments = {}
    for key, row in cases.attribution.items():
        article = cases.articles[row["article_id"]]
        rule = TeamAttribution(row["home_team"], row["away_team"], article["side_a"], article["side_b"])
        proposal, ambiguous, unresolved, conflicting = rule.proposal(row["sentence"])
        flags = ambiguous, unresolved, conflicting
        reproduced = (proposal == row["phase06b_proposal"]
                      and flags == tuple(row[name] == "True" for name in FROZEN_PROPOSAL_FLAGS))
        sides = {side for _, _, side in rule.name_mentions(_name_form(row["sentence"]))}
        explicit = {frozenset(): "none", frozenset({0}): "home", frozenset({1}): "away",
                    frozenset({0, 1}): "both"}[frozenset(sides)]
        before, after = cases.contexts[key]
        nearby = {side for sentence in [*before[-1:], *after[:1]]
                  for _, _, side in rule.name_mentions(_name_form(sentence))}
        contextual_only = not sides and bool(nearby) and unresolved
        assessments[key] = {
            "reproduced": reproduced, "explicit_mentions": explicit,
            "explicit_proposal_disagreement": bool(sides) and explicit != proposal,
            "shared_name": ambiguous, "unresolved_reference": unresolved,
            "name_role_conflict": conflicting, "neighbor_only_team_reference": contextual_only,
            "different_phase06a_proposal": proposal != row["proposed_attribution"],
        }
    return assessments


def reduced_attribution_sample(rows, assessments, *, size=24):
    def rank(key, *, prefer_risk):
        check = assessments[key]
        risk = (not check["reproduced"] or any(check[name] for name in (
            "shared_name", "unresolved_reference", "name_role_conflict",
            "explicit_proposal_disagreement", "neighbor_only_team_reference",
        )))
        return (risk != prefer_risk, digest([RULESET, "attribution sample", key]))

    by_stratum = {}
    for key, row in rows.items():
        by_stratum.setdefault((row["phase06b_proposal"], row["season"]), []).append(key)
    chosen = set()
    for i, (_, keys) in enumerate(sorted(by_stratum.items())):
        if len(chosen) == size:
            break
        chosen.add(min(keys, key=lambda key: rank(key, prefer_risk=i % 2 == 0)))
    while len(chosen) < min(size, len(rows)):
        for label in LABELS:
            candidates = [key for key, row in rows.items() if row["phase06b_proposal"] == label and key not in chosen]
            if candidates and len(chosen) < size:
                chosen.add(min(candidates, key=lambda key: rank(key, prefer_risk=True)))
    return sorted(chosen, key=lambda key: digest([RULESET, "attribution order", key]))


def automated_review(cases):
    names = {row[side] for row in cases.fixtures.values() for side in ("home_team", "away_team")}
    content = {key: assess_article(cases.articles[key], cases.fixtures[key], names) for key in cases.selected}
    attribution = assess_attribution(cases)
    selected = reduced_attribution_sample(cases.attribution, attribution)
    return {"ruleset": RULESET, "content": content, "attribution": attribution, "attribution_sample": selected}


def content_queue(automated, *, include_diagnostics=False):
    def order(key):
        item = automated["content"][key]
        return (not item["frozen_input_attention"], not any(f["reason"] in SUSPECT for f in item["findings"]),
                digest([RULESET, "content order", key]))

    return sorted((key for key, item in automated["content"].items()
                   if item["status"] == "uncertain" and (include_diagnostics or item["frozen_input_attention"])),
                  key=order)


def human_content_attention(automated, decisions):
    return {
        key for key, decision in decisions.items() if decision["label"] == "uncertain"
        and (not (findings := automated["content"].get(key, {}).get("findings"))
             or any(item["field"] in FROZEN_FIELDS for item in findings))
    }


def automation_summary(cases, automated):
    content = {}
    for label, flagged in (("flagged", True), ("negative_controls", False)):
        group = [item for key, item in automated["content"].items() if cases.selected[key] == flagged]
        reasons = Counter(reason for item in group for reason in {finding["reason"] for finding in item["findings"]})
        content[label] = {"status": dict(Counter(item["status"] for item in group)), "overlapping_reasons": dict(reasons),
                          "frozen_input_attention": sum(item["frozen_input_attention"] for item in group)}
    stats = automated["attribution"]
    partition_counts = Counter(
        "historical_test" if cases.fixtures[key]["season"] == "2526"
        else "historical_check" if cases.fixtures[key]["season"] == "2627" else "development"
        for key in content_queue(automated)
    )
    archive_decisions = automated.get("archive_adjudications", {}).get("decisions", {})
    return {
        "ruleset": RULESET, "content": content,
        "frozen_input_queue_by_partition": dict(partition_counts),
        "archive_adjudication": dict(Counter(item["status"] for item in archive_decisions.values())),
        "attribution": {"checked": len(stats), **{key: sum(item[key] for item in stats.values())
                                                 for key, value in next(iter(stats.values()), {}).items()
                                                 if isinstance(value, bool)},
                        "optional_sample": len(automated["attribution_sample"]),
                        "optional_sample_by_proposal": dict(Counter(cases.attribution[key]["phase06b_proposal"]
                                                                   for key in automated["attribution_sample"]))},
    }
