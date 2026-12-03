"""Classical NLP and released-development state for the transfer models."""

from collections import defaultdict
from itertools import groupby

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler

from .. import features as legacy
from .. import sentiment
from .author_features import (
    AUTHOR_FEATURES, MISSING_FLAGS, NEUTRAL_RATES, PRIOR_STRENGTH, expert_pick_codes,
)
from .historical_features import FIXTURE_KEY, HISTORY_FEATURES, ClubHistory, _club, elo_change, historical_fold
from .preprocessing import PRIMARY_TEXT_COLUMNS

CLASSICAL = ("absence_diff", "uncertainty_per_1000", "nb_home_vs_draw", "nb_away_vs_draw")
CLASSICAL_L2 = (0.01, 0.1, 1.0, 10.0)


def classical_documents(articles, text, dictionary):
    """Reuse Denis's lexicons and side-marked tokens on the audited primary sections."""
    positive, negative = sentiment.word_lists(dictionary) if dictionary.is_file() else (frozenset(), frozenset())
    rows, documents = [], []
    for fixture, fields in zip(articles.itertuples(), text[list(PRIMARY_TEXT_COLUMNS)].itertuples(index=False),
                               strict=True):
        home, away = legacy.side_words(fixture.home_team, fixture.away_team)
        credited = [
            (section, side, sentence)
            for section, paragraph in zip(PRIMARY_TEXT_COLUMNS, fields, strict=True)
            for side, sentence in legacy.credit_sentences(paragraph, home, away, *legacy.ROLE_WORDS.values())
        ]
        features = legacy.side_features(credited, positive, negative)
        body = " ".join(fields)
        features["uncertainty_per_1000"] = legacy.per_1000_words(
            legacy.count_terms(body, legacy.UNCERTAINTY_TERMS), len(body.split()),
        )
        rows.append(features)
        documents.append(legacy.nb_document(credited))
    return pd.DataFrame(rows, index=text.index), pd.Series(documents, index=text.index)


def chronological_nb(metadata, documents, train, valid, labels):
    """Generate out-of-time training scores and a frozen development-only evaluation transform."""
    def predict(fit, query):
        if not len(fit) or set(labels.iloc[fit]) != {0, 1, 2}:
            return np.zeros((len(query), 2))
        vocabulary = CountVectorizer(token_pattern=r"\S+", lowercase=False, min_df=legacy.NB_MIN_PREVIEWS)
        model = MultinomialNB().fit(vocabulary.fit_transform(documents.iloc[train[fit]]), labels.iloc[fit])
        log_p = model.predict_log_proba(vocabulary.transform(documents.iloc[query]))
        return log_p[:, [0, 2]] - log_p[:, [1]]

    development = metadata.iloc[train]
    scores = np.zeros((len(train), 2))
    for season in sorted(development["season"].unique()):
        query = np.flatnonzero(development["season"].eq(season))
        cutoff = development["prediction_at"].iloc[query].min()
        fit = np.flatnonzero(development["season"].lt(season) & development["outcome_available_at"].lt(cutoff))
        scores[query] = predict(fit, train[query])
    if development["outcome_available_at"].max() >= metadata["prediction_at"].iloc[valid].min():
        raise ValueError("Naive Bayes training outcomes must release before the evaluation cutoff")
    return scores, predict(np.arange(len(train)), valid)


def historical_transfer(held, released):
    """Continue querying the Phase 06B state after the final development release."""
    if released["result_available_at"].max() >= held["prediction_at"].min():
        raise ValueError("Historical state contains an unreleased result")
    states = defaultdict(ClubHistory)
    events = released.sort_values(["result_available_at", *FIXTURE_KEY]).itertuples(index=False)
    for _, batch in groupby(events, key=lambda row: row.result_available_at):
        deltas = defaultdict(float)
        for event in batch:
            home = _club(event.league, event.home_team)
            away = _club(event.league, event.away_team)
            change = elo_change(states[home].elo, states[away].elo, event.home_goals, event.away_goals)
            deltas[home] += change
            deltas[away] -= change
            key = (event.season, event.league, event.home_team, event.away_team)
            states[home].record(event.kickoff, key, 0, event.home_goals, event.away_goals)
            states[away].record(event.kickoff, key, 1, event.away_goals, event.home_goals)
        for club, change in deltas.items():
            states[club].elo += change
    rows = []
    for fixture in held.itertuples():
        home = states[_club(fixture.league, fixture.home_team)]
        away = states[_club(fixture.league, fixture.away_team)]
        rows.append([*home.features(fixture.prediction_at, 0), *away.features(fixture.prediction_at, 1),
                     home.elo - away.elo])
    return pd.DataFrame(rows, index=held.index, columns=HISTORY_FEATURES)


def author_transfer(train_keys, held_keys, numerical, labels, book):
    """Read the fixed author/population state constructed from released development observations."""
    if (not train_keys.index.equals(numerical.index) or not labels.index.equals(numerical.index)
            or not held_keys.index.intersection(labels.index).empty):
        raise ValueError("Author transfer requires aligned development observations and disjoint queries")
    picks = expert_pick_codes(numerical)
    correct = labels.to_numpy() == picks
    sole_favourite = (book == book.max(axis=1, keepdims=True)).sum(axis=1) == 1
    agrees = sole_favourite & (picks == book.argmax(axis=1))
    disagrees = sole_favourite & ~agrees
    sums = np.column_stack((correct, np.eye(3)[picks], correct & agrees, correct & disagrees,
                            correct - book[np.arange(len(book)), picks]))
    counts = np.ones_like(sums)
    counts[:, 4:6] = np.column_stack((agrees, disagrees))
    observations = np.stack((sums, counts), axis=1)
    population = observations.sum(axis=0)
    by_author = defaultdict(lambda: np.zeros_like(population))
    for key, observation in zip(train_keys, observations, strict=True):
        if isinstance(key, str):
            by_author[key] += observation
    rows = []
    for key in held_keys:
        missing = not isinstance(key, str)
        own = by_author[None if missing else key]
        totals, n = own
        other_totals, other_n = population - own
        prior = np.divide(other_totals, other_n, out=NEUTRAL_RATES.copy(), where=other_n > 0)
        rates = (totals + PRIOR_STRENGTH * prior) / (n + PRIOR_STRENGTH)
        rows.append([n[0], *rates, missing, n[0] == 0, n[4] == 0, n[5] == 0])
    return pd.DataFrame(rows, index=held_keys.index, columns=AUTHOR_FEATURES)


def scaled_author(training, validation):
    rates = list(AUTHOR_FEATURES[:-len(MISSING_FLAGS)])
    scaler = StandardScaler().fit(training[rates])
    return tuple(np.column_stack((scaler.transform(part[rates]), part[list(MISSING_FLAGS)]))
                 for part in (training, validation))
