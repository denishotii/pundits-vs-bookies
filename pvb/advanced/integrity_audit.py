# Responsible: Herman Dihtenko
"""Run the local Phase 09 integrity audit without historical scoring."""
from __future__ import annotations

import argparse
from pathlib import Path

from .. import config
from .archive_integrity import harvest
from .html_audit import MATCHES, PREVIEWS

PRIVATE = config.ROOT / "data" / "final_integrity"
RESULTS = config.ROOT / "results" / "advanced" / "integrity"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("harvest", help="Stream the extracted HTML and compare the historical parse")
    command.add_argument("--archive", type=Path, required=True, help="Extracted root containing data/README_raw_pages.txt")
    command.add_argument("--zip", type=Path)
    command.add_argument("--workers", type=int, default=8)
    command.add_argument("--private", type=Path, default=PRIVATE)
    command.add_argument("--matches", type=Path, default=MATCHES)
    command.add_argument("--previews", type=Path, default=PREVIEWS)
    summarize = sub.add_parser("summarize", help="Build the market-specific audit table without scoring holdouts")
    summarize.add_argument("--private", type=Path, default=PRIVATE)
    summarize.add_argument("--results", type=Path, default=RESULTS)
    summarize.add_argument("--matches", type=Path, default=MATCHES)
    summarize.add_argument("--previews", type=Path, default=PREVIEWS)
    args = parser.parse_args()
    if args.command == "harvest":
        summary = harvest(args.archive, args.zip, args.previews, args.matches, args.private, args.workers)
        print(f"Harvest complete in {summary['runtime_seconds']:.1f} s")
    else:
        from .integrity_summary import summarize as summarize_audit

        summary = summarize_audit(args.private, args.results, args.matches, args.previews)
        print(f"Validated {summary['audit_records']} market-specific rows in {summary['summary_runtime_seconds']:.1f} s")


if __name__ == "__main__":
    main()
