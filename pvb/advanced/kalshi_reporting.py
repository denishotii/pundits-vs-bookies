"""Common-cohort scores, paired inference and local reporting for Phase 10."""

from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .diagnostic_metrics import date_block_bootstrap, paired_summary
from .evaluation import evaluate_predictions
from .final_evaluation import BLOCK_DAYS, COMPARISONS
from .market import CLASS_NAMES

EXPLORATORY = {
    "M1": "F0", "M4_phase04": "F1", "M5_phase04": "F2", "M4": "F1", "M5": "F2",
    "M6": "F1", "M7": "F2", "market_picks_team_minilm": "F2",
    "market_history": "F1", "market_history_picks": "F2",
    "market_history_picks_team_text": "market_history_picks",
    "linear_picks_author": "F2", "linear_history_picks_author": "market_history_picks",
    "classical_nlp": "F2", "Denis_market": "F0", "Denis_picks": "Denis_market",
    "Denis_text": "Denis_picks", "Denis_text_without_tone": "Denis_picks",
    **{f"cat_{key}": "F0" for key in "ABCDE"},
    **{f"blend_{key}": "F0" for key in "ABCDE"},
}


def holm(p_values):
    ranked = p_values.dropna().sort_values()
    return (ranked * np.arange(len(ranked), 0, -1)).cummax().clip(upper=1).reindex(p_values.index)


def score_cohort(target, forecasts, metadata, *, adjust_exploratory=True):
    """Align the same fixture set for each variant and evaluate the frozen contrasts."""
    if set(forecasts) != {"bookmaker", "kalshi"} or set(forecasts["bookmaker"]) != set(forecasts["kalshi"]):
        raise ValueError("Both markets must contain the same model variants")
    frames = {f"{market}/{model}": frame for market, variants in forecasts.items()
              for model, frame in variants.items()}
    for key, frame in frames.items():
        if not frame.index.equals(target.index):
            raise ValueError(f"{key}: expected the exact common fixture IDs in fixture order")
    reference = "bookmaker/F0"
    evaluated = evaluate_predictions(target, {("M0" if key == reference else key): value
                                              for key, value in frames.items()})
    for table in (evaluated.metrics, evaluated.classwise, evaluated.calibration):
        name = table.pop("model").replace({"M0": reference})
        table[["market", "model"]] = name.str.split("/", expand=True)
    truth, predicted = target.to_numpy(), {key: p.to_numpy().argmax(axis=1) for key, p in frames.items()}
    confusion = pd.DataFrame([
        {"market": key.split("/")[0], "model": key.split("/")[1],
         "actual": CLASS_NAMES[actual], "predicted": CLASS_NAMES[call],
         "matches": int(((truth == actual) & (pred == call)).sum())}
        for key, pred in predicted.items() for actual in range(3) for call in range(3)
    ])
    classwise = evaluated.classwise
    wins = (classwise["recall"] * classwise["actual_count"]).where(classwise["actual_count"].ne(0), 0)
    classwise["f1"] = 2 * wins / (classwise["actual_count"] + classwise["predicted_count"]).replace(0, np.nan)

    losses = evaluated.paired_log_loss.rename(columns={"M0": reference})
    book_loss = evaluated.metrics.loc[evaluated.metrics["market"].eq("bookmaker")
                                      & evaluated.metrics["model"].eq("F0"), "log_loss"].item()
    comparisons = {}
    for market in forecasts:
        for model, base in (*COMPARISONS, *EXPLORATORY.items()):
            left, right = f"{market}/{model}", f"{market}/{base}"
            if left in losses and right in losses:
                comparisons[left, right] = (
                    "primary" if (market, model, base) == ("kalshi", "F3", "F2")
                    else "secondary" if (model, base) in COMPARISONS else "exploratory"
                )
    for model in forecasts["bookmaker"]:
        comparisons[f"kalshi/{model}", f"bookmaker/{model}"] = (
            "secondary" if model in ("F0", "F1", "F2", "F3") else "exploratory"
        )
    differences, rows = {}, []
    for (model, base), family in comparisons.items():
        key = f"{model} - {base}"
        delta = losses[model] - losses[base]
        base_mean = book_loss + losses[base].mean()
        details = paired_summary(delta)
        details["mean_log_loss_difference"] = details.pop("mean")
        rows.append({"comparison": key, "family": family, **details,
                     "relative_log_loss_improvement_pct": -100 * delta.mean() / base_mean})
        differences[key] = delta
    paired = pd.DataFrame(rows)
    intervals = []
    # Keep the bootstrap calculation bounded when many exploratory comparisons are present.
    for days in BLOCK_DAYS:
        for start in range(0, len(differences), 12):
            keys = list(differences)[start:start + 12]
            stats = date_block_bootstrap(pd.DataFrame({key: differences[key] for key in keys}), metadata, days)
            intervals.append(stats)
    result = {
        "metrics": evaluated.metrics.rename(columns={"mean_log_loss_difference_vs_M0": "delta_vs_bookmaker_F0"}),
        "classwise": classwise, "calibration": evaluated.calibration, "confusion": confusion,
        "paired_log_loss": paired,
    }
    if intervals:
        intervals = pd.concat(intervals, ignore_index=True).merge(
            paired[["comparison", "family", "mean_log_loss_difference"]], on="comparison", validate="many_to_one",
        )
        eligible = adjust_exploratory & intervals["family"].eq("exploratory") & intervals["block_days"].eq(7)
        z = intervals.loc[eligible, "mean_log_loss_difference"].abs().div(
            intervals.loc[eligible, "bootstrap_se"].replace(0, np.nan),
        )
        intervals["approximate_p_holm"] = holm(z.map(lambda value: 2 * NormalDist().cdf(-value)))
        result["bootstrap"] = intervals
    return result


def create_charts(directory: Path, tables):
    from matplotlib import pyplot as plt

    margins = tables["bootstrap"].query(
        "cohort == 'original' and block_days == 7 and family in ['primary', 'secondary']"
    )
    fig, axes = plt.subplots(1, len(margins["season"].unique()), figsize=(13, 6), squeeze=False, layout="constrained")
    for ax, (season, data) in zip(axes[0], margins.groupby("season", sort=True), strict=True):
        y = np.arange(len(data))
        ax.hlines(y, data["interval_low"], data["interval_high"], color="#24535e", linewidth=1.5)
        ax.scatter(data["mean_log_loss_difference"], y, color="#24535e", s=18)
        ax.axvline(0, color="0.5", linestyle="--", linewidth=0.8)
        ax.set_yticks(y, data["comparison"], fontsize=8)
        ax.invert_yaxis()
        ax.set(title=f"20{season[:2]}/{season[2:]}", xlabel="Paired mean log-loss difference")
    fig.suptitle("Frozen closing-market transfer | seven-day block intervals")
    fig.savefig(directory / "comparisons.png", dpi=240)
    fig.savefig(directory / "comparisons.pdf")
    plt.close(fig)

    calibration = tables["calibration"].query("cohort == 'original' and model in ['F0', 'F3']")
    seasons = sorted(calibration["season"].unique())
    fig, axes = plt.subplots(len(seasons), 3, figsize=(10, 3.4 * len(seasons)), squeeze=False, layout="constrained")
    palette = {"bookmaker": "#24535e", "kalshi": "#a6522a"}
    for i, season in enumerate(seasons):
        for j, name in enumerate(CLASS_NAMES):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color="0.65", linewidth=0.8, linestyle="--")
            here = calibration.loc[calibration["season"].eq(season) & calibration["class"].eq(name)]
            for (market, model), data in here.groupby(["market", "model"], sort=True):
                ax.plot(data["mean_probability"], data["observed_frequency"], marker="o", markersize=3,
                        color=palette[market], linestyle="-" if model == "F0" else ":", label=f"{market} {model}")
            ax.set(xlim=(0, 1), ylim=(0, 1), title=f"20{season[:2]}/{season[2:]} {name}",
                   xlabel="Mean forecast", ylabel="Observed frequency")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("One-vs-rest reliability | original common cohorts")
    fig.savefig(directory / "calibration.png", dpi=240)
    fig.savefig(directory / "calibration.pdf")
    plt.close(fig)


def write_report(directory, tables, manifest):
    metrics = tables["metrics"].query("cohort == 'original'")
    paired = tables["bootstrap"].query("cohort == 'original' and block_days == 7")
    lines = ["# Historical bookmaker-to-Kalshi transfer", "",
             "All variants use the same scored fixtures within each season. The models were fitted to 2021/22–2024/25 "
             "bookmaker closing inputs, then transferred to Kalshi at inference. Both evaluation seasons are retrospective.", "",
             "## Model comparison", "",
             "| Season | Market | Model | Matches | Log loss | Brier | Accuracy |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in metrics.itertuples():
        lines.append(f"| 20{row.season[:2]}/{row.season[2:]} | {row.market} | {row.model} | {row.matches} | "
                     f"{row.log_loss:.6f} | {row.brier:.6f} | {row.accuracy:.3%} |")
    lines.extend(["", "## Planned contrasts", "",
                  "Negative differences favor the first model. A primary 95% interval spanning zero is inconclusive. "
                  "Other contrasts should be read with their multiplicity and prespecified robustness analyses in mind.", "",
                  "| Season | Contrast | Difference | 95% block interval |",
                  "| --- | --- | ---: | ---: |"])
    for row in paired.query("family != 'exploratory'").itertuples():
        lines.append(f"| {row.season} | {row.comparison} | {row.mean_log_loss_difference:+.6f} | "
                     f"[{row.interval_low:+.6f}, {row.interval_high:+.6f}] |")
    lines.extend(["", "## Primary hypothesis and robustness", ""])
    primary = tables["bootstrap"].query("family == 'primary'")
    for (season, cohort), iterations in primary.groupby(["season", "cohort"], sort=True):
        first = iterations.loc[iterations["block_days"].eq(7)].iloc[0]
        repeat = iterations.loc[iterations["block_days"].eq(14)].iloc[0]
        if first.interval_high < 0 and repeat.interval_high < 0:
            conclusion = "Both intervals favor adding side-aware TF-IDF."
        elif first.interval_low > 0 and repeat.interval_low > 0:
            conclusion = "Both intervals favor the expert-pick model."
        else:
            conclusion = "Both block lengths do not establish a common directional result."
        lines.append(f"- {season}, {cohort}, F3 minus F2 {first.mean_log_loss_difference:+.6f}. "
                     f"Seven-day interval [{first.interval_low:+.6f}, {first.interval_high:+.6f}]. "
                     f"Fourteen-day interval [{repeat.interval_low:+.6f}, {repeat.interval_high:+.6f}]. {conclusion}")

    exploratory = paired.query("family == 'exploratory'")
    lines.extend(["", "## Extended models", "",
                  "The Holm-adjusted results below are exploratory. Each family uses its prespecified reference.", "",
                  "| Season | Contrast | Difference | Approximate Holm p |",
                  "| --- | --- | ---: | ---: |"])
    for row in exploratory.itertuples():
        if row.comparison.startswith("kalshi/") and " - bookmaker/" in row.comparison:
            continue
        p = f"{row.approximate_p_holm:.4f}" if np.isfinite(row.approximate_p_holm) else "—"
        lines.append(f"| {row.season} | {row.comparison} | {row.mean_log_loss_difference:+.6f} | {p} |")
    lines.extend(["", "## Coverage and limitations", ""])
    for row in tables["coverage"].itertuples():
        if row.cohort == "original":
            lines.append(f"- {row.season} scored {row.scored} of {row.matched_input} matched fixtures. "
                         f"{row.matched_input - row.scored} were excluded from direct comparisons.")
    lines.append("")
    lines.append("The upstream event linkage uses retrospective outcome agreement. Bookmaker capture times and "
                 "historical article versions, bylines and picks remain unverified. Team and author state freezes "
                 "at the end of development. Quote age is measured against each fixture's Kalshi prediction cutoff. "
                 "See the protocol and the robustness tables for the screened and 15-minute cohorts.")
    lines.append("Denis's market and pick regressions use the original estimator. The text variant reuses its feature "
                 "families with chronological Naive Bayes and audited sections. The separately approved original "
                 "Kalshi reaction and placebo analysis addresses price movement around publication.")
    lines.extend(["", "## Unavailable or failed models", ""])
    errors = [f"- {model}. {status.get('reason') or status.get('message') or status['status']}"
              for model, status in manifest["models"].items() if status["status"] != "complete"]
    lines.extend(errors or ["All specified model fits completed."])
    lines.extend(["", "F0 is the simplest reference. Holdout scores are descriptive evidence about increments and "
                  "do not select a deployment model.", ""])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
