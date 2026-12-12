# Responsible: Herman Dihtenko
import re

import pandas as pd

from pvb.advanced.research_notebook import METHODS, SETUP, content


def test_table_formats_labels_without_mutating_results(tmp_path, monkeypatch):
    snapshot = tmp_path / "results/advanced/hybrid/notebook_aggregates.json"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    displayed = []
    namespace = {"display": lambda value: displayed.append(getattr(value, "data", value))}
    exec(SETUP, namespace)

    original = pd.DataFrame({
        "season": ["2627"], "model": ["H1_without_tone"], "log_loss": [0.96534505],
        "approximate_p_holm": [1.0], "cohort": ["ko_15m"],
    })
    expected = original.copy(deep=True)
    namespace["table"](original)
    html = displayed[0]
    headers = re.findall(r"<th>(.*?)</th>", html)
    assert headers == ["Season", "Model", "Log loss", "Holm-adjusted p-value", "Evaluation group"]
    assert "2026/27" in html and "H1 (no tone)" in html and "Quotes within 15 minutes" in html
    assert format(original.at[0, "log_loss"], ".7g") in html
    pd.testing.assert_frame_equal(original, expected)


def test_reader_summary_and_methods_precede_the_experimental_detail():
    cells = content()
    text = "\n".join("".join(cell["source"]) for cell in cells)
    titles = ["## Executive summary", "## Research contributions", "## Master table of tested methods",
              "## 1. Research Introduction", "### How to read the statistical results"]
    assert [text.index(title) for title in titles] == sorted(text.index(title) for title in titles)
    assert all(len(entry) == 5 for entry in METHODS)
    assert any("Pending" in entry[0] and "Harvard IV" in entry[0] for entry in METHODS)
