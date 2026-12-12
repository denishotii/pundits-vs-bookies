# Responsible: Herman Dihtenko
"""Stream the supplied archive through the unchanged preview extraction rules."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
from itertools import islice
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

from bs4 import BeautifulSoup

from ..parse import PICK_COLUMNS, TEXT_COLUMNS, parse_preview
from ..sportsmole import classify
from .html_audit import MATCH_COLUMNS, _read, _write_json
from .html_integrity import COMPARISON_COLUMNS, _extract_timestamps, _normalize, _review_flags, timestamp

SIDECARS = ("data/README_raw_pages.txt", "data/raw/sportsmole/manifest.csv",
            "data/interim/preview_urls.csv", "data/interim/page_dates.csv")
PARSE_COLUMNS = ("article_id", "url", "sport", "title", "published", "author", "side_a", "side_b",
                 "pick_text", *PICK_COLUMNS, *TEXT_COLUMNS, "word_count")
WIDGETS = ".eventBlock--big, [data-current-match='true'].scoreboard"
TERMINAL = re.compile(r"^(?:FT|AET|AP|PEN|FULL[- ]TIME|FINISHED)(?:\s|$)", re.I)


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(path):
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": file_hash(path)}


def table(path, columns):
    rows = {}
    counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing expected columns in {path.name}")
        for row in reader:
            counts["rows"] += 1
            key = row["article_id"]
            if not re.fullmatch(r"[1-9][0-9]*", key):
                counts["invalid_id"] += 1
                continue
            if key in rows:
                counts["duplicate_id_rows"] += 1
            else:
                rows[key] = {column: row[column] for column in columns if column != "article_id"}
    return rows, dict(counts, unique_ids=len(rows))


def preview_key(url):
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname in {"www.sportsmole.co.uk", "sportsmole.co.uk"}:
        return classify(url)
    return None


def archive_inventory(root, zip_path=None):
    # Read the supplied instructions before opening archive metadata or HTML.
    readme, manifest_path, urls_path, dates_path = (root / name for name in SIDECARS)
    readme.read_text(encoding="utf-8-sig")
    manifest, manifest_counts = table(manifest_path, ("article_id", "url", "status", "fetched_at"))
    urls, url_counts = table(urls_path, ("article_id", "url", "sport", "sitemap_year"))
    dates, date_counts = table(dates_path, ("article_id", "published", "modified", "site_wide_resave"))
    paths = {path.stem: path for path in manifest_path.parent.glob("*.html") if path.is_file()}
    sources = {Path(name).name: fingerprint(root / name) for name in SIDECARS}
    fetches = [timestamp(row["fetched_at"], "manifest") for row in manifest.values()]
    valid = [value.earliest for value in fetches if value.earliest is not None and value.timezone_basis == "explicit_offset"]
    summary = {
        "sidecar_fingerprints": sources, "manifest": manifest_counts, "preview_urls": url_counts,
        "page_dates": date_counts, "html_directory": str(manifest_path.parent.resolve()), "html_files": len(paths),
        "html_missing_from_manifest": len(paths.keys() - manifest.keys()),
        "manifest_without_html": len(manifest.keys() - paths.keys()),
        "urls_without_html": len(urls.keys() - paths.keys()), "html_without_urls": len(paths.keys() - urls.keys()),
        "dates_without_html": len(dates.keys() - paths.keys()), "html_without_dates": len(paths.keys() - dates.keys()),
        "sport_counts": Counter(row["sport"] for row in urls.values()),
        "download_status": Counter(row["status"] for row in manifest.values()),
        "manifest_unique_urls": len({row["url"] for row in manifest.values()}),
        "sitemap_unique_urls": len({row["url"] for row in urls.values()}),
        "invalid_manifest_url_id": sum(not (key.isdecimal() and (parsed := preview_key(row["url"]))
                                            and parsed[1] == int(key)) for key, row in manifest.items()),
        "invalid_sitemap_url_id_or_sport": sum(preview_key(row["url"]) != (row["sport"], int(key))
                                              for key, row in urls.items()),
        "manifest_sitemap_url_mismatch": sum(manifest[key]["url"] != urls[key]["url"]
                                             for key in manifest.keys() & urls.keys()),
        "manifest_fetch_invalid_or_without_offset": len(fetches) - len(valid),
        "fetch_min_utc": min(valid).isoformat() if valid else None,
        "fetch_max_utc": max(valid).isoformat() if valid else None,
        "resaves_by_utc_day": Counter(row["modified"][:10] for row in dates.values()
                                      if row["site_wide_resave"].lower() == "true"),
        "resave_indicator_values": Counter(row["site_wide_resave"].lower() for row in dates.values()),
        "zip": None,
    }
    zip_entries = {}
    if zip_path is not None:
        summary["zip"] = fingerprint(zip_path)
        with ZipFile(zip_path) as zip_file:
            entries = [entry for entry in zip_file.infolist() if not entry.is_dir()]
            names = {entry.filename for entry in entries}
            prefix = "data/raw/sportsmole/"
            zip_entries = {Path(entry.filename).stem: (entry.file_size, entry.CRC) for entry in entries
                           if entry.filename.startswith(prefix) and entry.filename.endswith(".html")
                           and entry.filename.count("/") == 3}
            summary["zip"].update(
                supplied_sha256_prefix="6ce26392",
                supplied_prefix_matches=summary["zip"]["sha256"].startswith("6ce26392"),
                duplicate_member_names=len(entries) - len(names),
                html_members=len(zip_entries), members_without_extracted_html=len(zip_entries.keys() - paths.keys()),
                extracted_html_without_members=len(paths.keys() - zip_entries.keys()),
                unexpected_members=len(names - set(SIDECARS) - {f"{prefix}{key}.html" for key in zip_entries}),
                sidecar_byte_matches={name: name in names and zip_file.read(name) == (root / name).read_bytes()
                                      for name in SIDECARS},
            )
    return paths, manifest, urls, dates, zip_entries, summary


def _cell(value):
    return "" if value is None else str(value)


def _score_agrees(parsed, recorded):
    if not recorded or parsed is None:
        return not recorded and parsed is None
    try:
        return Decimal(recorded) == parsed
    except InvalidOperation:
        return False


def compare_parse(historical, article):
    fields = {}
    for column in PARSE_COLUMNS:
        old, new = _cell(historical.get(column)), _cell(article.get(column))
        if old == new:
            status = "exact"
        elif column in COMPARISON_COLUMNS and _normalize(old) == _normalize(new):
            status = "whitespace_only" if " ".join(old.split()) == " ".join(new.split()) else "nfc_or_whitespace"
        elif not old or not new:
            status = "added" if new else "missing"
        else:
            status = "changed"
        fields[column] = status
    return fields


def text_hash(record):
    data = [_normalize(_cell(record.get(column))) for column in COMPARISON_COLUMNS]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def widget_audit(soup, article):
    widgets = soup.select(WIDGETS)
    body = soup.select_one("div.sm-article-body")
    title = soup.h1
    stats = Counter()
    intersecting = []
    definite = []
    inputs = body.find_all(["p", "h2"])
    if title is not None:
        inputs.append(title)
    inputs_or_ancestors = {id(node) for element in inputs for node in (element, *element.parents)}
    input_ids = {id(node) for node in inputs}

    def overlaps_input(node):
        return id(node) in inputs_or_ancestors or any(id(parent) in input_ids for parent in node.parents)

    for widget in widgets:
        states = widget.select(".result-state")
        final = any(TERMINAL.match(_normalize(node.get_text(" ", strip=True))) for node in states)
        scores = widget.select(".result > .value")
        score_present = len(scores) == 2 and all(node.get_text(strip=True).isdigit() for node in scores)
        incident_icons = widget.select(".shortIncidents img")
        goal_icons = sum(bool(re.search(r"(?:^|[/_-])(?:goal|penalty)(?:[./_-]|$)",
                                        node.get("src", ""), re.I)) for node in incident_icons)
        stats["current_match_widget"] += 1
        stats["terminal_state"] += final
        stats["two_numeric_team_scores"] += score_present
        stats["terminal_and_two_numeric_team_scores"] += final and score_present
        stats["half_time_marker"] += any(re.search(r"\bHT\b", node.get_text(" ", strip=True))
                                         for node in widget.select(".result-mt, .result-state"))
        stats["incident_icons"] += bool(incident_icons)
        stats["goal_incident_icons"] += bool(goal_icons)
        if overlaps_input(widget):
            intersecting.append(widget)
            if final and score_present and all(overlaps_input(node) for node in scores):
                definite.append(widget)
    stats["historical_form_lists"] = len(body.select("ul.fg_results"))
    stats["historical_form_lists_with_paragraphs"] = sum(
        node.find("p") is not None for node in body.select("ul.fg_results")
    )
    changes = []
    if intersecting:
        # Remove proven result panels first and compare the actual parser outputs.
        # An enclosing panel can invalidate the parse and needs manual inspection.
        for widget in definite:
            if widget.parent:
                widget.decompose()
        try:
            without_result = parse_preview(soup, article["url"])
        except ValueError:
            stats["panel_removal_invalidated_parse"] += 1
        else:
            changes = [column for column in COMPARISON_COLUMNS
                       if _normalize(article.get(column)) != _normalize(without_result.get(column))]
    stats["widgets_intersecting_parser_nodes"] = len(intersecting)
    return dict(stats), changes


def content_status(available, confirmed, suspicious):
    if confirmed:
        return "confirmed"
    if suspicious:
        return "suspicious"
    return "no_evidence" if available else "unverifiable"


def _audit_page(item):
    key, path, manifest, url_record, dates, zip_entry, historical, fixture = item
    record = {"article_id": key, "historical_present": historical is not None, "dates": dates,
              "fixture_season": fixture.get("season"), "sport": url_record.get("sport"),
              "manifest_saved": manifest.get("status") in {"200", "saved"}}
    if path is None:
        return record | {"parse_status": "missing_html"}, None
    try:
        page = path.read_bytes()
    except OSError as exc:
        return record | {"parse_status": "unreadable_html", "error_type": type(exc).__name__}, None
    record.update(html_bytes=len(page), html_sha256=hashlib.sha256(page).hexdigest(),
                  zip_crc_and_size_match=(len(page), zlib.crc32(page)) == zip_entry if zip_entry else None)
    soup = BeautifulSoup(page, "html.parser")
    fallback = url_record.get("url") or manifest.get("url") or (historical or {}).get("url")
    canonical = soup.find("link", rel="canonical", href=True)
    href = canonical["href"] if canonical else None
    identity = preview_key(href) if href else None
    record["canonical_status"] = ("missing" if not href else "id_or_sport_mismatch"
                                  if not identity or str(identity[1]) != key
                                  or record["sport"] and identity[0] != record["sport"]
                                  else "exact_sidecar_url" if href == fallback else "same_id_sport_different_url")
    record["historical_canonical_exact_url"] = historical.get("url") == href if historical is not None else None
    fetched = (manifest["fetched_at"],) if manifest.get("fetched_at") else ()
    fields, invalid_json = _extract_timestamps(soup, fetched)
    record["timestamps"] = {name: field.report() for name, field in fields.items()}
    record["invalid_json_ld_scripts"] = invalid_json
    if historical and historical.get("sport") == "football":
        record["historical_flags"] = _review_flags(historical, historical | fixture)
    try:
        article = parse_preview(soup, href or fallback)
    except (ValueError, AttributeError, TypeError, RecursionError) as exc:
        return record | {"parse_status": "parser_error", "error_type": type(exc).__name__}, None
    record["parse_status"] = "parsed"
    record["sport"] = record["sport"] or article["sport"]
    record["archive_normalized_text_sha256"] = text_hash(article)
    if historical is not None:
        record["historical_normalized_text_sha256"] = text_hash(historical)
        record["comparison"] = compare_parse(historical | {"article_id": key}, article)
    if fixture:
        record["archive_vs_matched_pick"] = {
            field: _score_agrees(article.get(field), fixture[field])
            for field in ("pick_home_goals", "pick_away_goals")
        }
        record["archive_vs_matched_pick"]["pick_result"] = _cell(article.get("pick_result")) == fixture["pick_result"]
    widgets, changed = widget_audit(soup, article)
    record["widgets"] = widgets
    record["archive_widget_result_fields"] = changed
    record["historical_widget_result_fields"] = [
        name for name in changed if historical is not None
        and _normalize(historical.get(name)) == _normalize(article.get(name))
    ]
    if record["sport"] == "football":
        record["archive_flags"] = _review_flags(article, article | fixture)
    return record, article


def _parse_batch(batch):
    return [_audit_page(item) for item in batch]


def _batches(items, size):
    while batch := list(islice(items, size)):
        yield batch


def harvest(root, zip_path, previews, matches, output, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    output = output.resolve()
    if previews.resolve() in {output / name for name in ("regenerated_previews.csv", "pages.jsonl",
                                                           "inventory.json")}:
        raise ValueError("Audit output must preserve the historical input")
    started = time.perf_counter()
    paths, manifest, urls, dates, zip_entries, summary = archive_inventory(root, zip_path)
    summary["historical_previews"] = fingerprint(previews)
    summary["matched_fixtures"] = fingerprint(matches)
    history, summary["historical_inventory"] = table(previews, PARSE_COLUMNS)
    matches_frame = _read(matches, (*MATCH_COLUMNS, "pick_home_goals", "pick_away_goals", "pick_result"))
    if matches_frame["article_id"].duplicated().any():
        raise ValueError("Duplicate matched fixture IDs")
    fixtures = matches_frame.set_index("article_id").to_dict("index")
    summary["matched_without_html"] = len(fixtures.keys() - paths.keys())
    summary["historical_without_html"] = len(history.keys() - paths.keys())
    summary["html_without_historical"] = len(paths.keys() - history.keys())
    keys = sorted(paths.keys() | manifest.keys() | urls.keys() | dates.keys() | history.keys() | fixtures.keys())
    tasks = ((key, paths.get(key), manifest.get(key, {}), urls.get(key, {}), dates.get(key, {}),
              zip_entries.get(key), history.get(key), fixtures.get(key, {})) for key in keys)
    batches = _batches(tasks, 32)
    output.mkdir(parents=True, exist_ok=True)
    file_names = ["pages.jsonl", "regenerated_previews.csv"]
    partials = [output / (name + ".part") for name in file_names]
    digest = hashlib.sha256()
    seen_digests = set()
    counts = Counter()
    with ExitStack() as stack:
        pages, parsed = (stack.enter_context(path.open("w", encoding="utf-8", newline="")) for path in partials)
        writer = csv.DictWriter(parsed, fieldnames=PARSE_COLUMNS)
        writer.writeheader()
        pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers)) if workers > 1 else None
        for group in _batches(batches, workers * 2):
            for batch in pool.map(_parse_batch, group) if pool else map(_parse_batch, group):
                for record, article in batch:
                    pages.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if article is not None:
                        writer.writerow(article)
                    counts[record["parse_status"]] += 1
                    if "html_sha256" in record:
                        sha = record["html_sha256"]
                        digest.update(f"{record['article_id']}:{sha}\n".encode())
                        counts["byte_identical_duplicate_html"] += sha in seen_digests
                        seen_digests.add(sha)
                        counts["html_bytes"] += record["html_bytes"]
                        if record["zip_crc_and_size_match"] is not None:
                            counts["zip_crc_and_size_match" if record["zip_crc_and_size_match"]
                                   else "zip_crc_or_size_mismatch"] += 1
                    counts["processed_rows"] += 1
                    if counts["processed_rows"] % 5000 == 0:
                        print(f"Archived and historical IDs processed: {counts['processed_rows']}/{len(keys)}", flush=True)
    summary["streaming_counts"] = counts
    summary["html_id_and_sha256_tree"] = digest.hexdigest()
    summary["historical_inputs_unchanged"] = (
        summary["historical_previews"] == fingerprint(previews)
        and summary["matched_fixtures"] == fingerprint(matches)
    )
    if not summary["historical_inputs_unchanged"]:
        raise ValueError("Historical inputs changed during the audit")
    for partial, name in zip(partials, file_names, strict=True):
        partial.replace(output / name)
    summary["runtime_seconds"] = round(time.perf_counter() - started, 3)
    summary["workers"] = workers
    _write_json(output / "inventory.json", summary)
    return summary
