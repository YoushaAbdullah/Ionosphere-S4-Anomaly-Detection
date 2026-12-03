"""Generate manuscript-ready comparisons from verified numerical exports."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from data import read_json
from evaluation import RULES

FAMILIES = {
    "HET_TOP_10": "OCC top-10",
    "BRF_": "Balanced random forest",
    "Easy_": "EasyEnsemble",
    "XGB_": "Weighted XGBoost",
    "Logistic_": "Logistic regression",
}
FIELDS = ["TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "FPR"]
COLORS = {"with S4": "#285a89", "without S4": "#a75124"}


def comparison(table):
    selected = table.loc[table.Threshold_Method.isin(RULES)].copy()
    names = {
        model: label
        for model in selected.Model.unique()
        for prefix, label in FAMILIES.items()
        if model.startswith(prefix)
    }
    selected["Family_label"] = selected.Model.map(names)
    return selected.dropna(subset=["Family_label"])


def save_page(figure, name, output, pdf):
    figure.savefig(output / f"{name}.png", dpi=250, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def metric_figure(selected, rule):
    fig, plots = plt.subplots(
        1, 2, figsize=(11, 4.6), layout="constrained", sharey=True
    )
    labels = list(FAMILIES.values())
    for ax, year in zip(plots, ("2019", "2023")):
        for i, (regime, color) in enumerate(COLORS.items()):
            rows = selected.loc[
                (selected.Threshold_Method == rule)
                & (selected.Feature_set == regime)
                & (selected.Cohort == year)
            ]
            f1 = rows.set_index("Family_label").F1.reindex(labels)
            ax.barh(
                np.arange(len(labels)) + (i - 0.5) * 0.34,
                f1,
                0.32,
                color=color,
                label=regime,
            )
        ax.set(
            title=year,
            xlabel="F1",
            xlim=(0, 1),
            yticks=np.arange(len(labels)),
            yticklabels=labels,
        )
        ax.grid(axis="x", alpha=0.22)
    plots[0].invert_yaxis()
    plots[-1].legend(loc="lower right")
    fig.suptitle(f"Retrospective Skibotn screening · {rule}")
    return fig


def error_figure(errors, grouping):
    forest = errors.loc[
        (errors.Breakdown == grouping) & errors.Model.str.startswith("BRF_")
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 6), sharex="col", layout="constrained"
    )
    for col, rule in enumerate(RULES):
        panel = forest.loc[forest.Threshold_Method == rule]
        for regime, color in COLORS.items():
            rows = panel.loc[panel.Feature_set == regime]
            positions = np.arange(len(rows))
            axes[0, col].plot(
                positions, rows.FPR, "o-", color=color, label=regime
            )
            axes[1, col].plot(positions, rows.Miss_rate, "o-", color=color)
            axes[1, col].set(xticks=positions, xticklabels=rows.Group)
        axes[0, col].set_title(rule)
        axes[0, col].legend()
        axes[1, col].tick_params(axis="x", labelrotation=40)
        axes[1, col].set_xlabel(
            "Dataset-clock month"
            if grouping == "month"
            else "Signed distance from S4 = 0.20"
        )
    axes[0, 0].set_ylabel("FP / reference negatives")
    axes[1, 0].set_ylabel("FN / reference positives")
    fig.suptitle(
        "2023 Balanced Random Forest error rates by "
        + grouping.replace("_", " ")
    )
    return fig


def confusion_figure(selected):
    """Show actual counts for the leading archived supervised families."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.8), layout="constrained")
    for row, family in enumerate(("Balanced random forest", "EasyEnsemble")):
        columns = [(rule, regime) for rule in RULES for regime in COLORS]
        for ax, (rule, regime) in zip(axes[row], columns):
            item = selected.loc[
                (selected.Cohort == "2023")
                & (selected.Threshold_Method == rule)
                & (selected.Feature_set == regime)
                & (selected.Family_label == family)
            ].iloc[0]
            counts = np.array([[item.TN, item.FP], [item.FN, item.TP]])
            fractions = counts / counts.sum(axis=1, keepdims=True)
            ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
            for i, j in np.ndindex(2, 2):
                color = "white" if fractions[i, j] > 0.55 else "#172733"
                ax.text(
                    j,
                    i,
                    f"{counts[i, j]:,}",
                    ha="center",
                    va="center",
                    color=color,
                )
            ax.set(
                title=f"{family}\n{rule} · {regime}",
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"],
                xlabel="Prediction",
                ylabel="Reference",
            )
    fig.suptitle("2023 confusion matrices at separate frozen operating rules")
    return fig


def build_report(output):
    if read_json(output / "verification.json")["status"] != "passed":
        raise ValueError("The experiment has not passed verification.")
    table = pd.read_csv(output / "all_metrics.csv", dtype={"Cohort": str})
    selected = comparison(table)
    idx = ["Cohort", "Threshold_Method", "Family_label"]
    paired = selected.pivot(
        index=idx,
        columns="Feature_set",
        values=["Model", "threshold", "operator", *FIELDS],
    )
    paired.columns = [
        f"{metric} [{regime}]" for metric, regime in paired.columns
    ]
    paired.to_csv(output / "side_by_side.csv")
    all_pairs = table.loc[table.Threshold_Method.isin(RULES)].pivot(
        index=["Cohort", "Threshold_Method", "Model"],
        columns="Feature_set",
        values=["threshold", "operator", *FIELDS],
    )
    all_pairs.columns = [
        f"{metric} [{regime}]" for metric, regime in all_pairs.columns
    ]
    all_pairs.to_csv(output / "all_model_pairs.csv")
    errors = pd.read_csv(output / "2023_error_breakdowns.csv")
    figures = output / "figures"
    figures.mkdir(exist_ok=False)
    with PdfPages(output / "visual_results.pdf") as pdf:
        save_page(
            confusion_figure(selected), "confusion_matrices", figures, pdf
        )
        for rule in RULES:
            save_page(metric_figure(selected, rule), rule, figures, pdf)
        for grouping in ("month", "signed_s4_distance"):
            save_page(error_figure(errors, grouping), grouping, figures, pdf)
    columns = [*idx, "Feature_set", "Model", *FIELDS]
    for rule in RULES:
        selected.loc[selected.Threshold_Method == rule, columns].to_csv(
            output / f"{rule}_key_results.csv", index=False
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build_report(parser.parse_args().output)
