# Project plan

**Question: does the text of expert match previews know something the betting odds don't?**

If it does, a bettor could use the text to beat the bookies. If it doesn't, the market already prices in what experts write. Both answers are a valid result. It is the same test Tetlock (2007) ran with news articles and stock prices.

## Scope

- **Football (core):** Premier League, Championship, Bundesliga, La Liga, Serie A, Ligue 1, seasons 2021/22 to 2025/26, plus 2026/27 up to 14 November 2026. About 2,300 league games per season; 99% of them have a matched preview (2,271 of 2,304 in 2025/26, 676 of 680 so far in 2026/27).
- **Tennis (second test):** ATP and WTA previews, 2024 to 2026: 907 previews, 854 matched to a match with odds.
- **Part 2 (Kalshi):** does the price on Kalshi, a prediction market, move towards the pick once a preview is out? The rules are [below](#part-2-the-kalshi-tests). Kalshi replaces the earlier Polymarket idea (a tennis favourite that loses the first set), which nobody had started.
- **Out:** live-score sites (they block scrapers or forbid it), real betting, apps, Reddit or X, cup and international football.

## Data (checked 16 November 2026)

| Source | What we get | How |
| --- | --- | --- |
| Sports Mole | Preview text, the "We say" pick, team news, publish time | Scrape via yearly sitemaps |
| football-data.co.uk | Results, earlier and closing odds | CSV download |
| tennis-data.co.uk | Results, set scores, closing odds | Excel download |
| Kalshi API | Hourly bid and ask prices before the match, from 2025/26 on | Public API |

Sports Mole previews every competition, not just our six leagues: about 45,000 football and tennis previews from 2021 to 2026. Matching keeps 13,157 of them (12,303 football, 854 tennis).

## Text analysis

| Feature | How |
| --- | --- |
| The pick ("We say: Fulham 1-0 Burnley") | Regex (`parse.py`) |
| Tone towards each side | Harvard IV adapted to sport (`sentiment.py`), on the sentences about each side |
| Team news (injured, suspended, without) | Absence words per 100 words of team news about each side |
| Uncertainty ("could", "tight") | Word list |
| Naive Bayes log odds | Words marked with the side they are about; trained on the training seasons only, cross-fitted by season |
| Recycled text (optional) | Jaccard similarity; not done |

Which sentences are about which side: a sentence that names one side is about it, and so are the sentences after it that name neither side. A sentence naming both sides is about neither, and each section starts afresh, so about a quarter of the words (most of the introduction and the verdict) count for neither side. Names include each team's nickname, manager and players, learned per season from the previews (`features.py`). In a first check on a sample of real previews, about 97% of football sentences and 95% of tennis sentences credited to a side were right. A group member still has to repeat that check by hand before we report it. One weakness: the nicknames and players are learned from the whole season, so also from previews published after the game in question. They use no results, but it is future text.

Why adapt the dictionary: Loughran and McDonald (2011) showed that a general dictionary misreads the words of a field. Harvard IV counts "against", "points" and "clash" as negative and "home" as positive, and these words are in nearly every preview. It also lacks "win" and "victory". So, as Loughran and McDonald did for annual reports, we went through every Harvard word in at least 1% of the previews from before the test season, dropped those without tone in sport, and added the sports words Harvard lacks. The review, word by word with the reason, is in `data/processed/dictionary_review.csv`. One person did it; a second person coding the same words independently, and reporting how often the two agree, would make it stronger.

## Strategy

1. **Past data is the main test.** Football: train on 2021/22 to 2024/25, test on 2025/26. Then run the same model on 2026/27 so far (676 games up to 14 November), a second check on games only weeks old. Tennis: train on 2024 and 2025, test once on 2026.
2. **Did the odds react?** Previews come out about 2 days before kick-off (median 50 hours). We compare football-data's early odds with the closing odds, the last odds before kick-off. The early odds are taken on the Friday afternoon (weekend games) or Tuesday afternoon (midweek games), which for most previews is after the preview came out. So the test asks whether the odds keep moving towards the pick after that snapshot. We also report the games where the preview came out after the snapshot (about 2 in 10) separately, because there the move includes the reaction to the preview itself. Football only: tennis-data has closing odds only.
3. **No live check.** We planned to follow about 180 upcoming games for a demo. It would not have changed the evidence, so we dropped it.

## First results (all matched games)

| | Football (12,302 games) | Tennis (853 matches) |
| --- | --- | --- |
| Pick agrees with the bookmaker favourite | 62% | 87% |
| Pick is right | 46% | 72% |
| Backing the favourite is right | 53% | 73% |

Football pundits pick a draw in 31% of previews, but only 25% of games end in one, and the market almost never makes a draw the favourite. The three tests are in [results/](../results/README.md), made by `python -m pvb analyse`.

The text measures are not noise. On the training seasons, the tone towards each side correlates 0.25 with the odds and the Naive Bayes log odds 0.52. Yet adding them to the odds and the pick doesn't predict the 2025/26 results any better (test 1), nor 2026/27 so far, nor tennis 2026. So far, what the previews know, the odds already know. Richer text models give the same answer (see the appendix in the [README](../README.md#appendix-richer-text-models)), and so do Kalshi's prices ([part 2](#part-2-the-kalshi-tests)).

## Part 2: the Kalshi tests

**Written on 2 December 2026, before anyone ran these tests on the real picks.** They run once, with `python -m pvb kalshi-analyse` (code in `pvb/kalshi_analysis.py`), after the group has agreed to the rules. What we had already seen: that Kalshi's prices just before kick-off are about as accurate as the closing odds (test 3 below). We had not seen how prices move relative to the picks.

**Added on 3 December 2026, still before the run.** Herman has meanwhile tested his own models with Kalshi's prices on the same seasons, and compared Kalshi with the bookmakers ([report](../results/advanced/kalshi/comparative_report.md)). So we already know roughly what tests 2 and 3 will show: the text adds nothing to Kalshi's price, and Kalshi is about as good as the closing odds. Test 1, the market's reaction, is the only one whose answer nobody has seen.

**Data.** Football in 2025/26 and 2026/27 up to 14 November 2026. Tennis is left out, because only 158 matches have usable prices at both moments. A price is the midpoint of the best bid and ask in the last hourly candle that closed by then. A game counts if every outcome had a spread of at most 5 cents and a price at most 2 hours old, at each moment a test uses. Prices are scaled to add up to 1.

1. **Does the price move towards the pick?** This is test 2 with Kalshi's prices: the pick's change in probability, compared with outcomes of the same kind and a similar starting price (the same tenth) that were not picked, with standard errors clustered by game.
   - **Main test:** the first 24 hours after publication, or until kick-off if that is sooner (2,525 games). We say the market moved towards the pick if the 95% interval lies above 0.
   - **Second window:** publication to kick-off (2,575 games). It catches slow reactions but also more unrelated news.
   - **Placebo:** the 24 hours before publication (2,233 games). If the price moves towards the pick here too, shared news explains the movement, not the preview.
2. **Does the text say more than Kalshi's price?** The models of test 1, fitted on the same four seasons, read Kalshi's last price before kick-off in place of the closing odds (2,806 games). The text helps if the log loss falls and the whole interval lies below 0.
3. **Is Kalshi as good as the bookmakers?** Log loss and Brier score of Kalshi's last price and of the closing odds on the same games, and how often outcomes happen compared with their price. As a check, also only the games whose Kalshi price is at most 15 minutes old.

**What we can find.** We ran the code 200 times on the real prices with the picks shuffled between games. It raised a false alarm in 4% to 7% of the runs, as a 5% test should. It would find a real effect in 8 of 10 cases if it is at least 0.075 points in the main test and 0.2 points up to kick-off. The movement in the bookmakers' odds (test 2) was 0.09 points. So if the window to kick-off shows nothing, that is no proof that nothing happened.

### Result (run once on 4 December 2026, with the code of commit `b51950f`)

1. **The price moves towards the pick, but it starts before the preview.** In the 24 hours after publication, the pick gains 0.08 points more than comparable outcomes (95% interval 0.02 to 0.14), so the main test finds a movement. But in the 24 hours before publication it gains 0.19 points (0.13 to 0.26). By our rule, shared news explains the movement, not the preview. Pundits may also look at the odds while they write. A small extra effect of the preview can't be ruled out. Up to kick-off the movement is 0.13 points, but too uncertain to tell from zero (−0.04 to 0.30).
2. **The text adds nothing to Kalshi's price.** The log loss changes by −0.0003 (−0.0014 to 0.0008).
3. **Kalshi is at least as good as the closing odds.** Its log loss is 0.0014 lower (the interval just excludes zero). The advantage comes mostly from 2026/27, and it is no longer clear when only prices at most 15 minutes old count.

The tables are in [results/](../results/README.md). This was the last experiment.

## Roles

Five roles, one per person: scraper, odds and matching, text analysis, part 2 (Kalshi), analysis and writing. Who owns which files is in the [README](../README.md#team).

## Timeline

| When | What |
| --- | --- |
| 17 Nov | Agree topic and roles |
| 18–22 Nov | Full scrape finished (about 25 hours of downloading) |
| 23–29 Nov | Matching, text features, analysis |
| 2–4 Dec | Kalshi rules agreed and the tests run once, the last experiment; proposal and slides drafted |
| 5–8 Dec | Full drafts of the proposal and slides |
| 9 Dec | Last code change |
| 10–12 Dec | Review, test on a fresh copy, submit on the 12th |
| **13 Dec, 23:59** | **Deadline: .py files, proposal (PDF and Word), slides (PDF and PPT) by email** |
| 18 Dec | Presentation |

## Risks

- The text may add nothing beyond the odds. We report that; it is a real finding.
- Wrong matches: the same fixture repeats every season, so we match on the publish date too.
- Sports Mole's terms forbid copying or republishing its content. We keep the texts private and publish only numbers. German law (§ 60d UrhG) allows text and data mining for non-commercial research.
