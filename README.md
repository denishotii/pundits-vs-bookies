# Can Pundits Beat the Bookies?

Do expert match previews know something the betting odds don't? We scrape thousands of football and tennis previews from [Sports Mole](https://www.sportsmole.co.uk), turn their text into numbers, and test whether they add anything to what the closing odds (the last odds before kick-off) already say.

MSc seminar project for *Webscraping & Textual Analysis in Python*, KU Eichstätt-Ingolstadt, winter term 2026/27.

## The idea

Every Sports Mole preview ends with a prediction, such as "We say: Brighton & Hove Albion 2-2 Leeds United" or "We say: Medvedev to win in three sets". Betting odds show what the market expects for the same match.

- If the text adds information beyond the odds, the market missed something.
- If it doesn't, the market already knows what the pundits know.

Both answers are a result. Part 2 asks whether the price on Kalshi, a prediction market, moves towards the pick once a preview is out.

The full plan, with scope, strategy and timeline, is in [docs/plan.md](docs/plan.md).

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
| Part 2: the Kalshi tests | `python -m pvb kalshi-analyse` | `results/kalshi_*` | Run once on 4 December 2026, after the group had agreed on the rules in [docs/plan.md](docs/plan.md#part-2-the-kalshi-tests) |

## Getting started

Open Anaconda Prompt (Windows) or Terminal (Mac) and get the code:

```bash
git clone https://github.com/denishotii/pundits-vs-bookies.git
cd pundits-vs-bookies
```

No git? Use [GitHub Desktop](https://desktop.github.com): File > Clone repository.

Create the environment once (Python 3.11 or newer):

```bash
conda create -n pvb python=3.12 spyder
conda activate pvb
pip install -r requirements.txt
```

Without Anaconda: `python3 -m venv .venv`, then `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) and `pip install -r requirements.txt`.

Check that everything works. A few tests are skipped, and `python -m pytest -rs` says why.

```bash
python -m pytest
```

To try the scraper on a small sample, first set the contact it names in its User-Agent: `conda env config vars set PVB_CONTACT="our-team-email@example.com"`, then `conda activate pvb` again.

```bash
python -m pvb urls --years 2026
python -m pvb scrape --sport football --limit 20
python -m pvb parse
python -m pvb odds football --seasons 2526
```

Run every command from the project folder. The sample `parse` writes its 20 previews to `data/interim/previews.csv`, but it keeps the shared `data/processed/picks.csv` with all 44,948 previews, because that table is bigger. To replace it after a full scrape, run `python -m pvb parse --replace`.

**Spyder:** select the `pvb` Python interpreter and add the project folder under Tools > PYTHONPATH manager. Then you can import `from pvb.parse import parse_all`.

**The full scrape:** only the scraper runs it. Sports Mole previews every competition, not just our six leagues, so 2021 to 2026 is about 45,000 pages. At one page every 2 seconds that is about 25 hours. You can stop and restart it at any time; pages already saved are skipped. Start with `--years 2025-2026` so the others can begin. Everyone else copies `data/` from the shared drive.

### Exact versions for the appendix

The models in `pvb/advanced/` were frozen with Python 3.11.9 and the versions in [constraints-research.txt](constraints-research.txt), and they refuse to run with any others. GitHub tests the project with these versions.

```bash
conda create -n pvb-research python=3.11.9
conda activate pvb-research
python -m pip install -r requirements.txt -c constraints-research.txt numpy pandas scipy scikit-learn threadpoolctl tzdata
python -c "from pvb.advanced.final_evaluation import load_freeze; load_freeze()"
```

Earlier experiments also need [requirements-contextual.txt](requirements-contextual.txt) (MiniLM) and [requirements-nonlinear.txt](requirements-nonlinear.txt) (CatBoost).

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

## Appendix: richer text models

`pvb/advanced/` asks the same question as test 1 with stronger models, for football only: word weights by side (TF-IDF), sentence embeddings (MiniLM), team form, author records and boosted trees (CatBoost). The main project doesn't need any of it.

**Result: none of them reliably improves on the odds.** On the two test seasons, adding the best text model to the odds and the pick changes the log loss by a few millionths, with the bookmakers' odds and with Kalshi's prices. Kalshi's own price is about as good as the closing odds in 2025/26 and slightly better in 2026/27. The test seasons had been looked at before, so these comparisons are exploratory.

- Start here: the [notebook](notebooks/advanced_ml_research.ipynb), or the same as a [web page](notebooks/advanced_ml_research.html) to download and open.
- Reports: [bookmakers and Kalshi](results/advanced/kalshi/comparative_report.md), [combined models](results/advanced/hybrid/report.md), [the check of all 44,948 saved pages](results/advanced/integrity/report.md).
- Rules fixed before each run: [models](results/advanced/final/evaluation_protocol.md), [Kalshi](docs/advanced_kalshi_protocol.md), [combinations](docs/advanced_hybrid_protocol.md).
- To repeat it: [docs/advanced_reproduction.md](docs/advanced_reproduction.md). It needs the exact versions under [Getting started](#exact-versions-for-the-appendix).

The saved results are averages and test statistics. They hold no article text and no data on single matches.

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
│   ├── analysis.py       the three tests -> results/
│   └── advanced/         appendix: richer text models, not needed for the main project
├── tests/                tests, no internet needed
├── results/              tables and charts from `python -m pvb analyse`
├── data/                 only data/processed/ is on GitHub, see data/README.md
├── docs/plan.md          the project plan
└── notebooks/            the appendix as a notebook and a web page
```

## Scraping rules

- Each scraper waits 2 seconds between pages, and at most two run at once (about one request per second in total). Nothing that robots.txt disallows.
- The scraper names itself in its User-Agent, using `PVB_CONTACT`.
- Each page is downloaded once and saved. Parsing always runs on the saved copy.
- Scraped text never goes on GitHub. Sports Mole's terms forbid republishing its content, so we publish no article text, only facts and numbers taken from it: the tables in `data/processed/`, which a test checks for text. The full text is shared privately, with the team and the examiner only.

## Team

All four of us took part in the decisions on every part of the project and checked each other's work. The table names the member primarily responsible for each part.

| Part | Files | Primarily responsible |
| --- | --- | --- |
| Research question and related literature | proposal, slides part 1 | Leon Haack |
| Finding and downloading the pages | `http.py`, `sportsmole.py` | Denis Hoti and Leon Haack |
| Reading the saved pages | `parse.py` | Leon Haack |
| Odds and linking previews to games | `odds.py`, `matching.py` | Denis Hoti |
| Text features and the three tests | `features.py`, `sentiment.py`, `analysis.py` | Denis Hoti |
| Command line and settings | `__main__.py`, `config.py` | Denis Hoti |
| Part 2: Kalshi price download | `kalshi.py`, from his repository [kalshi-sports-edge](https://github.com/BemanZayed/kalshi-sports-edge) | Beman Moqbel Maknoota |
| Part 2: Kalshi prices per game and tests | `kalshi_prices.py`, `kalshi_analysis.py` | Beman Moqbel Maknoota |
| Appendix: richer text models | `pvb/advanced/`, `audit_data.py`, `audit_ml.py`, `notebooks/` | Herman Dihtenko |

Beman first built the Kalshi data collection in his own repository, [kalshi-sports-edge](https://github.com/BemanZayed/kalshi-sports-edge): it collects Kalshi's football and tennis markets, builds a research calendar and the historical price tables. `pvb/kalshi.py` brings its historical downloader into this package.

Most `.py` files name their primarily responsible member in their first line (`# Responsible: …`), and tests belong to the member responsible for the module they test. The appendix's recorded runs check the exact bytes of some files by SHA-256 (see `results/advanced/`). Those files are left unchanged so the checks still pass, and this table and `pvb/__init__.py` name who is responsible for them.

## Working together

- Pull before you start. Work on a branch named after your part, such as `matching/football`, and open a pull request.
- Run `python -m pytest` before you push. GitHub runs the tests on every push too.
- Keep all data files inside `data/`. Git ignores that folder, apart from the text-free tables in `data/processed/`. To use a shared copy of `raw/` and `interim/`, set `PVB_DATA` to its path; `data/processed/` always stays in the repo.
- New to git? GitHub Desktop does all of this with buttons. Don't use GitHub's "Upload files" button: it ignores `.gitignore` and could publish scraped text.

Deadlines: submission on 13 December 2026, presentation on 18 December 2026.

## License

The code is MIT licensed.
