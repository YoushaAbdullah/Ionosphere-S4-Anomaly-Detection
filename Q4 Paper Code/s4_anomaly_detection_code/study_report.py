"""Write the comparison tables, confusion matrices and verified report ZIP."""

import json
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import sha256  # noqa: E402
from evaluation import RULES  # noqa: E402


def leading_rows(metrics, frozen):
    """Preserve development selection and retrospective ranks as distinct rows."""
    without = metrics.loc[
        metrics["Feature_set"].ne("with S4")
        & metrics["Threshold_Method"].isin(RULES)
    ]
    selected = frozen["primary_selection"]
    primary = without.loc[
        without["Feature_set"].eq(selected["Feature_set"])
        & without["Model"].eq(selected["Model"])
    ].assign(Comparison="Selected on 2017")
    fusion = without.loc[
        without["Feature_set"].eq("score_fusion")
        & without["Model"].eq(frozen["best_fusion_on_development"])
    ].assign(Comparison="Best fusion selected on 2017")
    best = (
        without.sort_values(["F1", "Model"], ascending=[False, True])
        .groupby("Threshold_Method", sort=False).head(1)
        .assign(Comparison="Highest observed on 2023")
    )
    historical = metrics.loc[
        metrics["Feature_set"].eq("with S4")
        & metrics["Model"].str.startswith("BRF_")
        & metrics["Threshold_Method"].isin(RULES)
    ].assign(Comparison="Archived with-S4 forest")
    direct = metrics.loc[
        metrics["Model"].eq("Direct_S4_cutoff")
    ].assign(Comparison="Direct S4 reference check")
    return pd.concat([primary, fusion, best, historical, direct])


def plot_results(summary, output):
    """Show positive-class F1 and missed detections at both frozen cutoffs."""
    plotted = summary.loc[
        summary["Comparison"].isin([
            "Selected on 2017", "Best fusion selected on 2017",
            "Highest observed on 2023",
        ])
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for axis, rule in zip(axes, RULES, strict=True):
        group = plotted.loc[plotted["Threshold_Method"].eq(rule)]
        names = group["Comparison"].tolist()
        y = np.arange(len(names))
        axis.barh(y, group["F1"], color=["#235f8e", "#148372", "#b45309"])
        axis.set_yticks(y, names)
        axis.invert_yaxis()
        axis.set_xlabel("Positive-class F1")
        axis.set_title("Frozen F1 cutoff" if rule == "CV_F1"
                       else "Frozen 0.1% FPR cutoff")
        upper = max(.02, group["F1"].max() * 1.26)
        axis.set_xlim(0, upper)
        axis.bar_label(axis.containers[0], fmt="%.4f", padding=3)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("2023 Skibotn screening with S4-derived predictors excluded",
                 fontsize=15, fontweight="bold")

    group = plotted.loc[
        plotted["Comparison"].eq("Highest observed on 2023")
    ].set_index("Threshold_Method")
    matrix_plot, boxes = plt.subplots(
        1, 2, figsize=(10, 5), layout="constrained",
    )
    for axis, rule in zip(boxes, RULES, strict=True):
        row = group.loc[rule]
        matrix = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(matrix.shape):
            axis.text(j, i, f"{matrix[i, j]:,}\n{rates[i, j]:.2%}",
                      ha="center", va="center", fontsize=12,
                      color="white" if rates[i, j] > .55 else "#172b4d")
        axis.set_xticks([0, 1], ["Normal", "Exceedance"])
        axis.set_yticks([0, 1], ["Normal", "Exceedance"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Reference")
        arm = row["Feature_set"].replace("_", " ")
        model = row["Model"].replace("IFOREST|BASE", "Isolation Forest")
        label = "Frozen F1 cutoff" if rule == "CV_F1" else "Frozen FPR cutoff"
        axis.set_title(f"{label}\n{arm} · {model}")
    matrix_plot.suptitle("Highest observed F1 by operating point",
                        fontweight="bold", fontsize=15)
    with PdfPages(output / "visual_results.pdf") as pdf:
        for figure, name in ((fig, "f1_comparison"),
                             (matrix_plot, "confusion_matrices")):
            pdf.savefig(figure)
            figure.savefig(output / f"{name}.png", dpi=220)
            plt.close(figure)


def package_report(output, frozen, freeze_hash, n_rows):
    metrics = pd.read_csv(output / "assessment_metrics.csv")
    summary = leading_rows(metrics, frozen)
    summary.to_csv(output / "key_results.csv", index=False)
    plot_results(summary, output)
    record = {
        "freeze_sha256": freeze_hash, "assessment_rows": n_rows,
        "frozen_ensemble_metrics_replayed": 2 * len(frozen["thresholds"]),
        "archived_component_metrics": int(
            metrics["Provenance"].eq("archived_model").sum()
        ),
    }
    (output / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
    artifacts = [
        path for path in sorted(output.iterdir())
        if path.suffix in {".csv", ".json", ".pdf", ".png"}
    ]
    manifest = output / "report_checksums.sha256"
    manifest.write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in artifacts),
        encoding="utf-8",
    )
    with ZipFile(output / "results.zip", "w", ZIP_DEFLATED) as archive:
        for path in (*artifacts, manifest):
            archive.write(path, path.name)
    print(f"Verified report saved in {output.resolve()}", flush=True)
