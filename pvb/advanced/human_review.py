# Responsible: Herman Dihtenko
"""Review frozen research inputs privately in a local PowerShell terminal."""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from contextlib import closing
from unicodedata import category

from .archive_adjudication import apply_archive_adjudications
from .contextual_review import EXPLAINED, automated_review, automation_summary, content_queue, human_content_attention
from .html_audit import _write_json
from .human_review_data import REVIEW_DIR, SECTION_NAMES, article_paragraphs, load_cases
from .review_decisions import (
    ATTRIBUTION, ATTRIBUTION_LABELS, CONTENT, CONTENT_LABELS, attribution_summary, contamination_summary,
    open_decisions, prepare_policy, save_decision, snapshot,
)

CONTENT_NAMES = ("No evidence of contamination", "Confirmed current-match outcome contamination",
                 "Uncertain / requires further investigation")
ATTRIBUTION_NAMES = ("Home team", "Away team", "Both teams", "Neither team", "Uncertain")


def _text(value):
    plain = "".join(char if not category(char).startswith("C") else " " for char in value)
    return textwrap.fill(plain, width=94)


def show_article(cases, key, *, full=False, assessment=None):
    article, fixture = cases.articles[key], cases.fixtures[key]
    print()
    print(_text(f"Home: {fixture['home_team']}   Away: {fixture['away_team']}"))
    print(f"Published: {article['published']}   Kickoff: {fixture['kickoff']}")
    paragraphs = article_paragraphs(article)
    entries = ([(field, i + 1, paragraph) for field, lines in paragraphs.items() for i, paragraph in enumerate(lines)]
               if full else cases.excerpts[key])
    if assessment and not full:
        focus = {}
        for item in assessment["findings"]:
            if item["reason"] not in EXPLAINED:
                field, number = item["field"], item["paragraph"]
                focus.setdefault(field, set()).update((number - 1, number, number + 1))
        if focus:
            entries = [(field, i, paragraph) for field, lines in paragraphs.items()
                       for i, paragraph in enumerate(lines, 1) if i in focus.get(field, ())]
    section = None
    for field, number, text in entries:
        if section != field:
            print(f"\n{SECTION_NAMES[field]}")
            section = field
        print(f"[{number}] {_text(text)}")


def show_sentence(cases, key):
    row = cases.attribution[key]
    before, after = cases.contexts[key]
    print()
    print(_text(f"Home: {row['home_team']}   Away: {row['away_team']}"))
    print(SECTION_NAMES[row["section"]])
    if before:
        print("\nBefore\n" + "\n".join(map(_text, before)))
    print("\nSentence to label\n" + _text(row["sentence"]))
    if after:
        print("\nAfter\n" + "\n".join(map(_text, after)))


def _choose_evidence(cases, key):
    sections = article_paragraphs(cases.articles[key])
    numbered = list(sections)
    while True:
        print("Choose the section containing the strongest evidence.")
        for i, field in enumerate(numbered, start=1):
            print(f"{i}. {SECTION_NAMES[field]}")
        choice = input("Section number or enter to return: ").strip()
        if not choice:
            return None
        if choice not in {str(i) for i in range(1, len(numbered) + 1)}:
            print("Choose a listed section.")
            continue
        field = numbered[int(choice) - 1]
        lines = sections[field]
        for i, paragraph in enumerate(lines, start=1):
            print(f"[{i}] {_text(paragraph)}")
        number = input("Evidence paragraph number or enter to return: ").strip()
        if not number:
            return None
        if number in {str(i) for i in range(1, len(lines) + 1)}:
            return field, int(number)
        print("Choose a listed paragraph.")


def run_review(cases, db, kind, automated, *, revisit_uncertain=False, include_diagnostics=False):
    content, attribution, _ = snapshot(db, cases)
    is_content = kind == CONTENT
    decisions, keys = ((content, content_queue(automated, include_diagnostics=include_diagnostics))
                       if is_content else (attribution, automated["attribution_sample"]))
    if is_content and revisit_uncertain:
        keys = list(dict.fromkeys([*keys, *sorted(human_content_attention(automated, content))]))
    labels, names = (CONTENT_LABELS, CONTENT_NAMES) if is_content else (ATTRIBUTION_LABELS, ATTRIBUTION_NAMES)
    todo = [key for key in keys if key not in decisions or (
        revisit_uncertain and decisions[key]["label"] == "uncertain" and not decisions[key].get("inherited")
    )]
    print(f"{sum(key in decisions for key in keys)}/{len(keys)} cases already saved. Entries save after each submission.")
    if is_content:
        print("Use c to inspect the full extracted article when the excerpt cannot establish the context.")
        print("Distinguish current-match facts from predictions and past fixtures.")
    else:
        print("Use neither for sentences about neither team. Use uncertain when the side cannot be established.")
    choices = {str(i): label for i, label in enumerate(labels, start=1)}

    for i, key in enumerate(todo, start=1):
        print(f"\nCase {i}/{len(todo)} this session")
        if is_content:
            show_article(cases, key, assessment=automated["content"][key])
        else:
            show_sentence(cases, key)
        while True:
            print("\n" + "   ".join(f"{n}. {name}" for n, name in enumerate(names, start=1)))
            action = input(("c = full article   " if is_content else "") + "s = skip   q = quit\nLabel: ").strip().lower()
            if action == "q":
                return
            if action == "s":
                break
            if action == "c" and is_content:
                show_article(cases, key, full=True)
                continue
            if action not in choices:
                print("Choose a listed option.")
                continue
            label = choices[action]
            evidence = _choose_evidence(cases, key) if label == "confirmed" else None
            if label == "confirmed" and evidence is None:
                continue
            note = input("Optional note, or enter to save without a note: ") if is_content else ""
            save_decision(db, cases, kind, key, label, evidence=evidence, note=note,
                          previous=decisions.get(key, {}).get("label"))
            print("Saved.")
            if not is_content and label != "uncertain":
                proposal = cases.attribution[key]["phase06b_proposal"]
                print("Frozen proposal for the submitted sentence: " + ATTRIBUTION_NAMES[ATTRIBUTION_LABELS.index(proposal)])
                if input("Enter for next sentence or q to stop: ").strip().lower() == "q":
                    return
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(CONTENT, ATTRIBUTION, "triage", "summarize", "prepare"))
    parser.add_argument("--revisit-uncertain", action="store_true", help="Revisit local uncertain decisions without replacing history")
    parser.add_argument("--include-diagnostics", action="store_true", help="Also review unresolved diagnostic-only passages")
    args = parser.parse_args()
    if args.command in {CONTENT, ATTRIBUTION} and not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("Open the review directly in your local PowerShell terminal.")
    try:
        cases = load_cases()
        automated = apply_archive_adjudications(cases, automated_review(cases), REVIEW_DIR / "phase09c_adjudications.json")
        if args.command == "triage":
            adjudicated = "archive_adjudications" in automated
            _write_json(REVIEW_DIR / ("phase09c_assessments.json" if adjudicated else "automated_assessments.json"), automated)
            _write_json(REVIEW_DIR / ("remaining_content_queue.json" if adjudicated else "prioritized_content_queue.json"), {
                "articles": [{"article_id": key, "season": cases.fixtures[key]["season"],
                              "unresolved_passages": [item for item in automated["content"][key]["findings"]
                                                      if item["reason"] not in EXPLAINED]}
                             for key in content_queue(automated)]
            })
            print(json.dumps(automation_summary(cases, automated), indent=2))
            return
        with closing(open_decisions(REVIEW_DIR, cases.source_hashes)) as db:
            if args.command in {CONTENT, ATTRIBUTION}:
                run_review(cases, db, args.command, automated, revisit_uncertain=args.revisit_uncertain,
                           include_diagnostics=args.include_diagnostics)
                return
            content, attribution, payload = snapshot(db, cases)
            if args.command == "summarize":
                report = {"contamination": contamination_summary(cases, content),
                          "attribution_optional_sample": attribution_summary(cases, attribution,
                                                                            automated["attribution_sample"]),
                          "attribution_all_existing": attribution_summary(cases, attribution),
                          "automated": automation_summary(cases, automated)}
                _write_json(REVIEW_DIR / "annotation_summary.json", report)
                print(json.dumps(report, indent=2))
            else:
                draft = prepare_policy(REVIEW_DIR, cases, content, attribution, payload, automated)
                print(f"Draft status: {draft['status']}")
                print(f"Reviewed audit SHA-256: {draft['audit_sha256']}")
                print("Draft and reviewed audit saved to data/final_integrity/review/")
    except (EOFError, KeyboardInterrupt):
        print("\nReview closed. Submitted decisions were saved.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
