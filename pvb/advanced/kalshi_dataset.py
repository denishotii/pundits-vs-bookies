"""Outcome-free fixture and quote adapter for the football transfer study."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import analysis, kalshi_analysis, kalshi_prices
from .dataset import _read_source, _utc
from .final_evaluation import HOLDOUTS, _load_inputs
from .market import CLASS_NAMES, market_probabilities, validate_probabilities
from .nlp_experiments import PICK_COLUMNS

MAX_AGE_ROBUST = 0.25
QUOTE_COLUMNS = tuple(f"ko_{name}" for name in CLASS_NAMES) + ("ko_max_spread", "ko_age_hours")
LINK_COLUMNS = ("article_id", "event_ticker", "kalshi_kickoff")


@dataclass
class TransferDataset:
    metadata: pd.DataFrame
    closing_metadata: pd.DataFrame
    numerical: pd.DataFrame
    text: pd.DataFrame
    bookmaker: pd.DataFrame
    kalshi: pd.DataFrame
    coverage: pd.DataFrame


def quote_failures(quotes, moment="ko", max_age=kalshi_analysis.MAX_AGE_HOURS):
    """Reuse the upstream quality caps and require valid price, spread and age domains."""
    mid = quotes[[f"{moment}_{name}" for name in CLASS_NAMES]].to_numpy(dtype=float)
    spread = quotes[f"{moment}_max_spread"].to_numpy(dtype=float)
    age = quotes[f"{moment}_age_hours"].to_numpy(dtype=float)
    bad_price = ~((mid > 0) & (mid <= 1) & np.isfinite(mid)).all(axis=1)
    bad_spread = ~((spread >= 0) & (spread <= kalshi_analysis.MAX_SPREAD) & np.isfinite(spread))
    bad_age = ~((age >= 0) & (age <= max_age) & np.isfinite(age))
    return pd.DataFrame({
        "invalid_midpoint": bad_price, "invalid_spread": bad_spread, "invalid_age": bad_age,
        "upstream_filter": ~kalshi_analysis.has_prices(quotes, moment),
    }, index=quotes.index)


def normalize_quotes(quotes, moment="ko"):
    if quote_failures(quotes, moment).any().any():
        raise ValueError(f"{moment}: cannot normalize an ineligible Kalshi quote")
    return validate_probabilities(kalshi_analysis.prices(quotes, moment), positive=True)


def validate_links(links, matches):
    """Validate the article/event relation using the identities exposed by the processed export."""
    if not links.index.is_unique or not matches.index.is_unique:
        raise ValueError("Kalshi links require unique matched article IDs")
    ticker = links["event_ticker"].str.strip()
    if ticker.isna().any() or ticker.eq("").any() or not ticker.is_unique:
        raise ValueError("Kalshi links require distinct, nonempty event tickers")
    if not links.index.isin(matches.index).all():
        raise ValueError("Kalshi linked article absent from matched football data")

    fixture = matches.loc[links.index]
    series = ticker.str.split("-").str[0].map(kalshi_prices.SERIES_LEAGUE)
    ticker_date = pd.to_datetime(ticker.str.extract(r"-(\d{2}[A-Z]{3}\d{2})", expand=False),
                                format="%y%b%d", errors="coerce")
    kickoff = _utc(links["kalshi_kickoff"])
    local_day = kickoff.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    match_kickoff = _utc(fixture["kickoff"])
    tolerance = pd.Timedelta(days=kalshi_prices.FOOTBALL_DAYS)
    if (series.isna() | series.ne(fixture["league"]) | ticker_date.isna() | kickoff.isna()
            | match_kickoff.isna() | (ticker_date - local_day).abs().gt(tolerance)
            | (kickoff - match_kickoff).abs().gt(tolerance)).any():
        raise ValueError("Kalshi event league/date or kickoff does not align with the matched fixture")
    if not fixture["season"].isin(HOLDOUTS).all():
        raise ValueError("Expected Kalshi coverage in historical seasons only")
    return kickoff


def prediction_cutoff(matched_kickoff, kalshi_kickoff):
    return matched_kickoff.where(matched_kickoff.le(kalshi_kickoff), kalshi_kickoff)


def verify_raw_orientation(path, links, matched_fixtures, kickoff):
    """Independently verify home and away against raw market metadata when available."""
    columns = ["event_ticker", "outcome_role", "outcome_name", "kickoff_utc"]
    markets = pd.read_csv(path, usecols=columns, dtype="string")
    markets = markets.loc[markets["event_ticker"].isin(links["event_ticker"])]
    if markets.duplicated(["event_ticker", "outcome_role"]).any():
        raise ValueError("Raw Kalshi metadata has repeated outcomes within an event")
    fixture = markets.pivot(index="event_ticker", columns="outcome_role", values="outcome_name")
    if not set(CLASS_NAMES).issubset(fixture.columns):
        raise ValueError("Raw Kalshi metadata must contain home, draw and away contracts")
    times = markets.assign(kickoff_utc=_utc(markets["kickoff_utc"]))
    if times["kickoff_utc"].isna().any() or times.groupby("event_ticker")["kickoff_utc"].nunique().gt(1).any():
        raise ValueError("Raw Kalshi metadata disagrees on the event kickoff")
    times = times.drop_duplicates("event_ticker").set_index("event_ticker")["kickoff_utc"]
    events = links["event_ticker"]
    sides = fixture.reindex(events)[list(CLASS_NAMES)].set_axis(links.index)
    if sides.isna().any().any() or not times.reindex(events).set_axis(links.index).eq(kickoff).all():
        raise ValueError("Raw Kalshi metadata must cover every linked event and agree on kickoff")
    for role in ("home", "away"):
        for market_name, matched_name in zip(sides[role], matched_fixtures.loc[links.index, f"{role}_team"],
                                             strict=True):
            if not kalshi_prices.team_matches(market_name, matched_name):
                raise ValueError("Raw Kalshi team orientation does not match the football fixture")


def publication_before(published, cutoff):
    # Reuse the Phase 08 midnight/date-only convention.
    boundary = cutoff.where(published.ne(published.dt.normalize()), cutoff.dt.normalize())
    return published.lt(boundary)


def feature_export(path, ids, numerical):
    """Verify coverage and H/D/A pick alignment of the precomputed legacy inputs."""
    columns = ("article_id", "sport", "pick_result", "pick_home_goals", "pick_away_goals",
               *analysis.TEXT_FEATURES["football"])
    source = _read_source(path, columns).set_index("article_id").reindex(ids)
    if not source["sport"].fillna("").eq("football").all():
        raise ValueError("Feature export must contain one football row for each eligible article")
    flags = source["pick_result"]
    goal_diff = pd.to_numeric(source["pick_home_goals"]) - pd.to_numeric(source["pick_away_goals"])
    missing = flags.isna()
    aligned = (flags.isin(("H", "D", "A")) & goal_diff.eq(numerical["pick_goal_diff"])
               & flags.eq("H").eq(numerical["pick_home"].eq(1))
               & flags.eq("D").eq(numerical["pick_draw"].eq(1)))
    if (~aligned.fillna(False) & ~missing).any():
        raise ValueError("Feature export and matched expert picks disagree")
    legacy = source[list(analysis.TEXT_FEATURES["football"])].apply(pd.to_numeric, errors="coerce")
    return {"rows": len(source), "missing_export_pick_uses_matched": int(missing.sum()),
            "finite_legacy_feature_rows": int(np.isfinite(legacy.to_numpy(dtype=float, na_value=np.nan)).all(axis=1).sum())}


def load_transfer(matches_path, previews_path, kalshi_path, raw_markets_path=None):
    """Join linked fixtures, enforce the kickoff protocol and expose only predeclared inputs."""
    book = _load_inputs("closing", HOLDOUTS, matches_path, previews_path)
    matches = _read_source(matches_path, ("article_id", "league", "season", "kickoff", "home_team", "away_team"))
    matches = matches.set_index("article_id")
    links = _read_source(kalshi_path, (*LINK_COLUMNS, *QUOTE_COLUMNS)).set_index("article_id")
    event_kickoff = validate_links(links, matches)
    if raw_markets_path is not None and raw_markets_path.is_file():
        verify_raw_orientation(raw_markets_path, links, matches, event_kickoff)
    quotes = links[list(QUOTE_COLUMNS)].apply(pd.to_numeric, errors="coerce").astype(float)
    eligible = book.metadata.join(quotes).join(event_kickoff.rename("kalshi_kickoff"))
    cutoff = prediction_cutoff(eligible["kickoff"], eligible["kalshi_kickoff"])
    failures = quote_failures(eligible).drop(columns="upstream_filter")
    linked = eligible["kalshi_kickoff"].notna()
    failures["no_kalshi_link"] = ~linked
    failures["article_not_before_kalshi_cutoff"] = linked & ~publication_before(eligible["published"], cutoff)
    keep = ~failures.any(axis=1)
    covered = []
    for season in HOLDOUTS:
        held = eligible["season"].eq(season)
        valid = keep & held
        total = int(matches["season"].eq(season).sum())
        covered.append({
            "season": season, "matched_input": total, "closing_eligible": int(held.sum()),
            "closing_excluded": total - int(held.sum()),
            "linked_closing_eligible": int((linked & held).sum()),
            "original": int(valid.sum()), "excluded_from_matched": total - int(valid.sum()),
            "ko_15m": int((valid & eligible["ko_age_hours"].le(MAX_AGE_ROBUST)).sum()),
            "kalshi_cutoff_earlier": int((valid & cutoff.lt(eligible["kickoff"])).sum()),
            **{name: int((flag & held & linked).sum()) if name != "no_kalshi_link" else int((flag & held).sum())
               for name, flag in failures.items()},
        })
    metadata = book.metadata.loc[keep].assign(
        prediction_at=cutoff.loc[keep], kalshi_kickoff=eligible.loc[keep, "kalshi_kickoff"],
        ko_age_hours=eligible.loc[keep, "ko_age_hours"],
    )
    numerical = book.numerical.loc[keep, list(PICK_COLUMNS)]
    index = metadata.index
    return TransferDataset(
        metadata, book.metadata, numerical, book.text.loc[index],
        pd.DataFrame(market_probabilities(book.numerical.loc[index], "closing"), index=index, columns=CLASS_NAMES),
        pd.DataFrame(normalize_quotes(quotes.loc[index]), index=index, columns=CLASS_NAMES),
        pd.DataFrame(covered),
    )
