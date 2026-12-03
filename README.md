# Can Pundits Beat the Bookies?

Do expert match previews know something the betting odds don't? We scrape thousands of football and tennis previews from [Sports Mole](https://www.sportsmole.co.uk), turn their text into numbers, and test whether they add anything to what the closing odds (the last odds before kick-off) already say.

MSc seminar project for *Webscraping & Textual Analysis in Python*, KU Eichstätt-Ingolstadt, winter term 2026/27.

## The idea

Every Sports Mole preview ends with a prediction, such as "We say: Brighton & Hove Albion 2-2 Leeds United" or "We say: Medvedev to win in three sets". Betting odds show what the market expects for the same match.

- If the text adds information beyond the odds, the market missed something.
- If it doesn't, the market already knows what the pundits know.

Both answers are a result. Part 2 asks whether the price on Kalshi, a prediction market, moves towards the pick once a preview is out.

The full plan, with scope, strategy and timeline, is in [docs/plan.md](docs/plan.md).

## Advanced football research

The advanced track in `pvb/advanced/` tests whether Sports Mole preview text and explicit picks improve bookmaker-implied probabilities in six football leagues. It compares market-offset logistic models, global and team-aware TF-IDF, frozen MiniLM embeddings, as-of team and author features, and CatBoost. Development used expanding chronological folds through 2024/25, with training-only preprocessing and separate early- and closing-odds cohorts. Comparisons use identical fixtures and report log loss first and Brier score second.

| Phase | Completed work |
| --- | --- |
| 08 | Froze four bookmaker models before the historical evaluation of 2025/26 and the partial 2026/27 check season. F0 is the raw market, F1 calibrates it, F2 adds the expert pick, and F3 adds team-aware TF-IDF. The approved historical evaluation was completed during Phase 10. [Freeze and evaluation protocol](results/advanced/final/evaluation_protocol.md) |
| 09 | Reparsed and fingerprinted 44,948 archived Sports Mole pages, then reviewed flagged eligible text. The archive verifies the saved copies. Earlier article versions, actual odds capture times, and result-release times remain unverified. [Integrity audit](results/advanced/integrity/report.md) |
| 10 | Evaluated bookmaker-trained models at kickoff using either bookmaker or Kalshi probabilities on a common historical cohort, with quote-age and article-integrity sensitivity checks. [Transfer protocol](docs/advanced_kalshi_protocol.md) |
| 11 | Evaluated the approved no-tone hybrid models and fixed equal-weight arithmetic and geometric market pools. Historical comparisons are exploratory because earlier results from those seasons were already known. [Hybrid protocol](docs/advanced_hybrid_protocol.md) |

In bookmaker-only development, team-aware TF-IDF recovered more expert picks than global text representations, but the tested text models showed no reliable incremental log-loss improvement over the corresponding bookmaker-based forecasts. Gains from team history were mixed, author reliability increased pooled loss, and the CatBoost blends selected zero model weight. These findings apply to the tested cohorts and timing assumptions. [Bookmaker development summary](results/advanced/final/research_summary.md)

The full Harvard IV tone experiment still needs the original General Inquirer `inqtabs.txt` and fresh approval for the resulting historical specification. The original group's Kalshi reaction, movement, placebo and calibration tests still need separate group approval.

### Notebook and research artifacts

The branch includes the analysis code, protocols, Phase 08 freeze and verification, aggregate bookmaker development results, and the Phase 09 integrity summary. The executed `notebooks/advanced_ml_research.ipynb`, standalone `notebooks/advanced_ml_research.html`, and `results/advanced/hybrid/notebook_aggregates.json` are local-only pending confirmation of redistribution permission. The Phase 10 comparative report and historical outputs under `results/advanced/kalshi/` and the Phase 11 hybrid report and historical outputs under `results/advanced/hybrid/` have the same restriction. The Phase 08 historical evaluation manifest also stays local because it contains approval metadata alongside the bookmaker results.

Authorized readers can request the notebook, saved aggregate snapshot, HTML and approved reports through the research group's existing private handover channel. With the snapshot in place, run `python -m pvb.advanced.research_notebook` from the repository root to regenerate the executed notebook and HTML without rerunning the historical evaluations. The [advanced reproduction guide](docs/advanced_reproduction.md) lists the private inputs and approval requirements for a full replay.

## Pipeline

| Step | Command | Output | Status |
| --- | --- | --- | --- |
| 1. Find previews in the sitemaps | `python -m pvb urls` | `data/interim/preview_urls.csv` | Working |
| 2. Download the pages | `python -m pvb scrape` | `data/raw/sportsmole/*.html` | Working |
| 3. Parse pick, sections, date | `python -m pvb parse` | `data/interim/previews.csv`, `data/processed/picks.csv` | Working |
| 4. Download odds | `python -m pvb odds football` (or `tennis`) | `data/raw/odds/` | Working |
| 5. Match previews to games | `python -m pvb match` | `data/processed/matched_football.csv`, `matched_tennis.csv` | Working |
| 6. Text features | `python -m pvb features` | `data/processed/features.csv` | Working |
| 7. Analysis: the three tests | `python -m pvb analyse` | `results/` (tables and charts) | Working |
| Part 2: Kalshi price history | `python -m pvb kalshi` | `data/raw/kalshi/` | Working (takes hours) |
| Part 2: Kalshi prices per game | `python -m pvb kalshi-prices` (after step 5) | `data/processed/kalshi_football.csv`, `kalshi_tennis.csv` | Working |
| Part 2: the Kalshi tests | `python -m pvb kalshi-analyse` | `results/kalshi_*` | Ready; run once the group agrees on the rules in [docs/plan.md](docs/plan.md#part-2-the-kalshi-tests) |

## Getting started

Open Anaconda Prompt (Windows) or Terminal (Mac) and get the code:

```bash
git clone https://github.com/denishotii/pundits-vs-bookies.git
cd pundits-vs-bookies
```

No git? Use [GitHub Desktop](https://desktop.github.com): File > Clone repository.

Create the test environment with CPython **3.11.9**. The baseline uses [requirements.txt](requirements.txt), and CI installs those requirements with [constraints-research.txt](constraints-research.txt) to match the Phase 08 freeze. The exact research pins are `numpy==2.4.6`, `pandas==3.1.1`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `threadpoolctl==3.8.0`, and `tzdata==2026.6`.

```bash
conda create -n pvb python=3.11.9
conda activate pvb
python -m pip install -r requirements.txt -c constraints-research.txt numpy pandas scipy scikit-learn threadpoolctl tzdata
python -m pip check
python -c "from pvb.advanced.final_evaluation import load_freeze; load_freeze()"
python -m pytest -q
```

Without Anaconda, use an installed CPython 3.11.9 to run `python -m venv .venv`. Activate it with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell, then run the same install, verification and test commands. Earlier MiniLM and CatBoost experiments use the optional [contextual requirements](requirements-contextual.txt) and [nonlinear requirements](requirements-nonlinear.txt), respectively.

To try the scraper on a small sample, set its `PVB_CONTACT` User-Agent contact first. In Conda, use `conda env config vars set PVB_CONTACT="our-team-email@example.com"` and reactivate `pvb`.

```bash
python -m pvb urls --years 2026
python -m pvb scrape --sport football --limit 20
python -m pvb parse
python -m pvb odds football --seasons 2526
```

Run every command from the project folder. The sample `parse` overwrites `data/processed/picks.csv` with a 20-row table: undo it with `git restore data/processed/` and don't commit it.

**Spyder:** select the `pvb` Python interpreter and add the project folder under Tools > PYTHONPATH manager. Then you can import `from pvb.parse import parse_all`.

**The full scrape:** only the scraper runs it. Sports Mole previews every competition, not just our six leagues, so 2021 to 2026 is about 45,000 pages. At one page every 2 seconds that is about 25 hours. You can stop and restart it at any time; pages already saved are skipped. Start with `--years 2025-2026` so the others can begin. Everyone else copies `data/` from the shared drive.

## Re-running without scraping

The full scrape takes about 25 hours, so the tables the analysis needs are already on GitHub, in `data/processed/`:

| File | One row per | What's in it |
| --- | --- | --- |
| `picks.csv` | preview (44,948) | Date, sport, teams or players, author, the "We say" pick, word count |
| `features.csv` | preview | Numbers measured from the text: tone towards each side, absence words, hedging words, Naive Bayes log odds |
| `dictionary_review.csv` | word | The review behind the tone dictionary: how often each word appears, and why we kept or dropped it |
| `matched_football.csv`, `matched_tennis.csv` | game | The pick, the odds and the result side by side |
| `kalshi_football.csv`, `kalshi_tennis.csv` | game | Kalshi's prices around the time the preview came out and just before kick-off, 2025/26 on (part 2) |

The matched tables already hold the odds, so the analysis (step 7) needs nothing else. To redo the matching (step 6), first download the odds with `python -m pvb odds football` and `python -m pvb odds tennis` (about a minute), then run `python -m pvb match`. The study ends on 14 November 2026 (`STUDY_END` in `pvb/config.py`), the last day in the tennis files we downloaded, so the matching gives the same tables even after tennis-data adds newer matches.

After a new `parse`, run `match`, `features` and `analyse` again, in that order: the text features need the matched results, because Naive Bayes learns from them. A test fails if the tables in `data/processed/` don't agree with each other, or if `results/` doesn't match a fresh run.

The results are in `results/`, on GitHub too. [results/README.md](results/README.md) explains how to read each table.

The article text itself is not on GitHub (see the scraping rules). To re-run the text steps, ask us for `previews_full_text.zip` (66 MB), which we share privately with the team and the examiner. Unzip it into `data/interim/`. The tone measure also needs the Harvard IV dictionary: download [inqtabs.txt](https://inquirer.sites.fas.harvard.edu/inqtabs.txt) by hand into `data/raw/dictionaries/` (our scraper won't fetch it, see `pvb/sentiment.py`). Then run `python -m pvb features`.

## Project structure

```
pundits-vs-bookies/
├── pvb/                  the Python package
│   ├── __main__.py       command line: python -m pvb ...
│   ├── config.py         folders, sources, seasons, scraping settings
│   ├── http.py           polite downloads: delay, retries, robots.txt
│   ├── sportsmole.py     find previews in the sitemaps, save raw HTML
│   ├── parse.py          raw HTML -> one row per preview
│   ├── odds.py           football-data and tennis-data downloads
│   ├── matching.py       previews -> games and odds
│   ├── features.py       text features: tone per side, absences, Naive Bayes
│   ├── sentiment.py      the tone dictionary: Harvard IV adapted to sport
│   ├── kalshi.py         part 2: download Kalshi's hourly prices
│   ├── kalshi_prices.py  part 2: Kalshi prices around publication and kick-off, per game
│   ├── kalshi_analysis.py  part 2: the three Kalshi tests -> results/
│   ├── polymarket.py     an earlier idea for part 2, not used
│   ├── advanced/        market-aware football ML, integrity audit and reporting
│   └── analysis.py       the three tests -> results/
├── tests/                tests, no internet needed
├── results/              tables and charts from `python -m pvb analyse`
├── data/                 only data/processed/ is on GitHub, see data/README.md
├── docs/plan.md          the project plan
└── notebooks/            exploration, as .py files with # %% cells
```

## Scraping rules

- Each scraper waits 2 seconds between pages, and at most two run at once (about one request per second in total). Nothing that robots.txt disallows.
- The scraper names itself in its User-Agent, using `PVB_CONTACT`.
- Each page is downloaded once and saved. Parsing always runs on the saved copy.
- Scraped text never goes on GitHub. Sports Mole's terms forbid republishing its content, so we publish no article text, only facts and numbers taken from it: the tables in `data/processed/`, which a test checks for text. The full text is shared privately, with the team and the examiner only.

## Team

| Role | Owns | Hands over | Person |
| --- | --- | --- | --- |
| Scraper | `sportsmole.py`, `parse.py` | `previews.csv` | |
| Odds and matching | `odds.py`, `matching.py` | `matched_*.csv` | |
| Text analysis | `features.py`, `sentiment.py` | `features.csv` | |
| Part 2 (Kalshi) | `kalshi.py`, `kalshi_prices.py`, `kalshi_analysis.py` | `kalshi_*.csv`, part 2 results | |
| Analysis and writing | `analysis.py`, proposal, slides | Proposal and slides | |

## Working together

- Pull before you start. Work on a branch named after your part, such as `matching/football`, and open a pull request.
- Run `python -m pytest` before you push. GitHub runs the tests on every push too.
- Keep all data files inside `data/`. Git ignores that folder, apart from the text-free tables in `data/processed/`. To use a shared copy of `raw/` and `interim/`, set `PVB_DATA` to its path; `data/processed/` always stays in the repo.
- New to git? GitHub Desktop does all of this with buttons. Don't use GitHub's "Upload files" button: it ignores `.gitignore` and could publish scraped text.

Deadlines: submission on 13 December 2026, presentation on 18 December 2026.

## License

The code is MIT licensed.
