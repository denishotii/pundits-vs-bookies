# Responsible: Denis Hoti
"""Command line: run each step of the pipeline from the project folder.

    python -m pvb urls --years 2021-2026      # 1. find preview URLs in the sitemaps
    python -m pvb scrape --limit 20           # 2. download raw HTML (resumable)
    python -m pvb parse                       # 3. raw HTML -> data/interim/previews.csv, data/processed/picks.csv
    python -m pvb odds football               # 4. download odds files
    python -m pvb match                       # 5. previews -> games and odds -> data/processed/matched_*.csv
    python -m pvb features                    # 6. text features -> data/processed/features.csv (needs step 5)
    python -m pvb analyse                     # 7. the tests -> tables and charts in results/

    python -m pvb kalshi                      # part 2: download Kalshi history, build the four CSVs in data/raw/kalshi/
    python -m pvb kalshi-prices               # part 2: Kalshi prices per game -> data/processed/kalshi_*.csv
                                              #   (needs step 5 and the Kalshi history in data/raw/kalshi/)
    python -m pvb kalshi-analyse              # part 2: the Kalshi tests -> results/kalshi_* (rules in docs/plan.md)
"""

import argparse
import datetime  
import logging
import re
import sys

import pandas as pd

from . import config


def year_range(text: str) -> list[int]:
    """'2024' -> [2024], '2021-2026' -> [2021, ..., 2026]"""
    match = re.fullmatch(r"\s*(\d{4})\s*(?:[-–]\s*(\d{4}))?\s*", text)  # accepts - and an en dash
    if not match:
        raise argparse.ArgumentTypeError(f"expected a year like 2025 or a range like 2021-2026, got {text!r}")
    first, last = int(match.group(1)), int(match.group(2) or match.group(1))
    if last < first:
        raise argparse.ArgumentTypeError(f"the range {text!r} runs backwards")
    return list(range(first, last + 1))


def season_code(text: str) -> str:
    """football-data season codes: '2526' = 2025/26."""
    if not re.fullmatch(r"\d{2}(\d{2})", text) or int(text[2:]) != (int(text[:2]) + 1) % 100:
        raise argparse.ArgumentTypeError(f"expected a season like 2526 (= 2025/26), got {text!r}")
    return text


def iso_date(text: str) -> str:  
    """'2026-01-01' -> '2026-01-01' (checked)."""
    try:
        datetime.date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a date like 2026-01-01, got {text!r}") from None
    return text


def cmd_urls(args) -> None:
    from .http import PoliteSession
    from .sportsmole import URLS_CSV, collect_preview_urls

    found = collect_preview_urls(PoliteSession(), args.years, args.sports)
    if found.empty:
        sys.exit("No previews found for those years; the URL list was left unchanged.")
    if URLS_CSV.exists():  # add to the list instead of replacing it
        found = pd.concat([pd.read_csv(URLS_CSV), found]).drop_duplicates("article_id", keep="last")
    found = found.sort_values("article_id")
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    found.to_csv(URLS_CSV, index=False)
    print(found.groupby(["sitemap_year", "sport"]).size().unstack(fill_value=0))
    print(f"\n{len(found)} preview URLs in {URLS_CSV}")


def cmd_scrape(args) -> None:
    from .http import PoliteSession
    from .sportsmole import URLS_CSV, download_previews

    if not URLS_CSV.exists():
        sys.exit("No URL list yet. Run `python -m pvb urls` first.")
    urls = pd.read_csv(URLS_CSV)
    if args.sport:
        urls = urls[urls["sport"] == args.sport]
    if args.years:
        urls = urls[urls["sitemap_year"].isin(args.years)]
    saved = download_previews(PoliteSession(), urls, limit=args.limit)
    print(f"saved {saved} pages to {config.SPORTSMOLE_RAW}")


def cmd_parse(args) -> None:
    from .parse import PICKS_CSV, PREVIEWS_CSV, parse_all

    df = parse_all(replace=args.replace)
    if df.empty:
        sys.exit(f"No saved pages in {config.SPORTSMOLE_RAW}. Run `python -m pvb scrape` first.")
    has_pick = df["pick_result"].notna() | df["pick_winner"].notna()
    print(f"{len(df)} previews parsed, {has_pick.sum()} with a readable pick -> {PREVIEWS_CSV}")
    if "picks_kept" in df.attrs:
        print(f"Kept {PICKS_CSV}: it has {df.attrs['picks_kept']:,} previews and this run only {len(df):,}. "
              "Run `python -m pvb parse --replace` to replace it.")
    else:
        print(f"Text-free table -> {PICKS_CSV}")


def cmd_odds(args) -> None:
    from . import odds
    from .http import PoliteSession

    if args.sport == "football":
        if args.years:
            sys.exit("Football uses --seasons (e.g. --seasons 2425 2526), not --years.")
        odds.download_football(PoliteSession(), seasons=args.seasons or config.FOOTBALL_SEASONS, refresh=args.refresh)
    else:
        if args.seasons:
            sys.exit("Tennis uses --years (e.g. --years 2024-2026), not --seasons.")
        odds.download_tennis(PoliteSession(), years=args.years or config.TENNIS_YEARS, refresh=args.refresh)


def cmd_features(args) -> None:
    from .features import FEATURES_CSV, build

    try:
        df = build()
    except FileNotFoundError as exc:  # no matched tables or no dictionary yet
        sys.exit(str(exc))
    print(f"{len(df)} rows -> {FEATURES_CSV}")


def cmd_match(args) -> None:
    from .matching import FOOTBALL_CSV, TENNIS_CSV, build
    from .parse import PICKS_CSV

    if not PICKS_CSV.exists():
        sys.exit(f"No {PICKS_CSV.name} yet. Run `python -m pvb parse` first.")
    sports = [args.sport] if args.sport else list(config.SPORTS)
    try:
        results = build(sports)
    except FileNotFoundError as exc:  # odds not downloaded yet
        sys.exit(str(exc))
    for sport, path in [("football", FOOTBALL_CSV), ("tennis", TENNIS_CSV)]:
        if sport in results:
            print(f"{sport}: {len(results[sport])} previews matched to a game -> {path}")


def cmd_kalshi(args) -> None:  
    from . import kalshi
    from .http import PoliteSession

    steps = [args.step] if args.step else ["download", "build"]
    if "download" in steps:
        session = PoliteSession(delay=args.delay)
        if not session.allowed(config.KALSHI_API + "/markets"):
            sys.exit("robots.txt for the Kalshi API disallows this or could not be read. Ask the team before changing that.")
        errors = kalshi.download(session, args.series, args.limit_events, args.interval)
        print(f"raw files in {kalshi.raw_dir()}; {len(errors)} items could not be fetched" + (f": {errors[:5]}" if errors else ""))
    if "build" in steps:
        if not (kalshi.raw_dir() / "markets").exists():
            sys.exit("No Kalshi downloads yet. Run `python -m pvb kalshi download` first.")
        window = {}
        if args.football_from:
            window["football"] = f"{args.football_from}T00:00:00Z"
        if args.tennis_from:
            window["tennis"] = f"{args.tennis_from}T00:00:00Z"
        report = kalshi.build(window)
        for sport, stats in report["stats"].items():
            print(f"{sport}: {stats['markets_written']} markets, {stats['rows']} hourly rows, "
                  f"{stats['events_excluded']} events left out, {stats['no_candles']} markets without candles")
        print(f"tables -> {report['out_dir']}")
        if report["problems"]:
            sys.exit(f"{report['problems']} problems found (duplicates, crossed quotes, missing candles or roles). See the stats above.")


def cmd_kalshi_prices(args) -> None:
    from .kalshi_prices import PRICES_CSV, build

    sports = [args.sport] if args.sport else list(config.SPORTS)
    try:
        tables = build(sports)
    except FileNotFoundError as exc:  # no Kalshi history or no matched tables yet
        sys.exit(str(exc))
    for sport, table in tables.items():
        print(f"{sport}: {len(table)} previews linked to Kalshi prices -> {PRICES_CSV[sport]}")


def cmd_analyse(args) -> None:
    from .analysis import run

    show_results(run)


def cmd_kalshi_analyse(args) -> None:
    from .kalshi_analysis import run

    show_results(run)


def show_results(run) -> None:
    """Run the tests, print their tables and say where they were saved."""
    from .analysis import RESULTS

    try:
        tables = run()
    except FileNotFoundError as exc:  # no matched tables or Kalshi prices yet
        sys.exit(str(exc))
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 200):
        for name, table in tables.items():
            print(f"\n{name}\n{table.round(3).to_string(index=False)}")
    print(f"\nTables and charts -> {RESULTS}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pvb", description="Can pundits beat the bookies? Data pipeline.")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    # -v also works after the command (`python -m pvb scrape -v`); SUPPRESS keeps it from undoing an earlier -v
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS, help="show debug messages")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("urls", parents=[common], help="find preview URLs in Sports Mole's sitemaps")
    p.add_argument("--years", type=year_range, default=year_range("2021-2026"), help="e.g. 2025 or 2021-2026")
    p.add_argument("--sports", nargs="+", default=list(config.SPORTS), choices=config.SPORTS)
    p.set_defaults(func=cmd_urls)

    p = sub.add_parser("scrape", parents=[common], help="download preview pages (skips pages already saved)")
    p.add_argument("--sport", choices=config.SPORTS)
    p.add_argument("--years", type=year_range, help="only previews from these sitemap years, e.g. 2025")
    p.add_argument("--limit", type=int, help="stop after this many pages (good for testing)")
    p.set_defaults(func=cmd_scrape)

    p = sub.add_parser("parse", parents=[common], help="saved pages -> data/interim/previews.csv and data/processed/picks.csv")
    p.add_argument("--replace", action="store_true", help="replace picks.csv even if it holds more previews than were parsed")
    p.set_defaults(func=cmd_parse)

    p = sub.add_parser("odds", parents=[common], help="download football-data or tennis-data files")
    p.add_argument("sport", choices=config.SPORTS)
    p.add_argument("--seasons", nargs="+", type=season_code, help="football seasons, e.g. 2425 2526")
    p.add_argument("--years", type=year_range, help="tennis years, e.g. 2024-2026")
    p.add_argument("--refresh", action="store_true", help="download again even if saved")
    p.set_defaults(func=cmd_odds)

    p = sub.add_parser("match", parents=[common], help="match previews to games and odds -> data/processed/")
    p.add_argument("--sport", choices=config.SPORTS, help="only this sport (default: both)")
    p.set_defaults(func=cmd_match)

    p = sub.add_parser("features", parents=[common], help="text features -> data/processed/features.csv (run match first)")
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("analyse", parents=[common], help="run the tests -> tables and charts in results/")
    p.set_defaults(func=cmd_analyse)

    p = sub.add_parser("kalshi", parents=[common],  
                       help="Kalshi price history: download raw JSON and build the four CSVs in data/raw/kalshi/")
    p.add_argument("step", nargs="?", choices=["download", "build"], help="only this step (default: both)")
    p.add_argument("--series", nargs="+", choices=config.KALSHI_SERIES, help="download only these series")
    p.add_argument("--limit-events", type=int, help="download at most this many events per tier (good for testing)")
    p.add_argument("--interval", type=int, default=60, choices=[1, 60, 1440], help="candle length in minutes")
    p.add_argument("--delay", type=float, default=config.KALSHI_DELAY, help="seconds between requests")
    p.add_argument("--football-from", type=iso_date, help="first close date to build, default 2025-07-01")
    p.add_argument("--tennis-from", type=iso_date, help="first close date to build, default 2026-01-01")
    p.set_defaults(func=cmd_kalshi)

    p = sub.add_parser("kalshi-prices", parents=[common],
                       help="Kalshi prices at publication and kick-off -> data/processed/kalshi_*.csv (run match first)")
    p.add_argument("--sport", choices=config.SPORTS, help="only this sport (default: both)")
    p.set_defaults(func=cmd_kalshi_prices)

    p = sub.add_parser("kalshi-analyse", parents=[common],
                       help="run the Kalshi tests -> results/kalshi_* (run kalshi-prices first; rules in docs/plan.md)")
    p.set_defaults(func=cmd_kalshi_analyse)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()