"""Can pundits beat the bookies? Scraping and text analysis of match previews.

Who is primarily responsible for which part (group 6, Odyssey). All four of us took part in the
decisions on every part and checked each other's work.

    http.py, sportsmole.py           finding and downloading the pages   Denis Hoti and Leon Haack
    parse.py                         reading the saved pages             Leon Haack
    odds.py, matching.py             odds and linking previews to games  Denis Hoti
    features.py, sentiment.py        text features                       Denis Hoti
    analysis.py                      the three tests                     Denis Hoti
    __main__.py, config.py           command line and settings           Denis Hoti
    kalshi.py                        Kalshi price download               Beman Moqbel Maknoota
    kalshi_prices.py,                Kalshi prices per game and tests    Beman Moqbel Maknoota
    kalshi_analysis.py
    advanced/                        appendix: richer text models        Herman Dihtenko

Leon Haack also did the research question and the related literature (proposal and slides).
Beman Moqbel Maknoota first wrote the Kalshi download in his own repository,
https://github.com/BemanZayed/kalshi-sports-edge.
Most files name their owner in their first line. The files whose exact bytes the appendix's
recorded runs check by SHA-256 (see results/advanced/) are left unchanged, so their owner is
only named here and in the README.
"""

__version__ = "0.1.0"
