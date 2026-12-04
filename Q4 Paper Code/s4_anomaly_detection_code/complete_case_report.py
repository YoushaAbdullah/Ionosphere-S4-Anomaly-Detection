"""Produce the visual review and paired confusion tables for the complete cases."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from complete_case import ARMS, RULES, SHARED, sha256  # noqa: E402

ARCHIVE = SHARED / "runs/s4-exclusion-01/all_metrics.csv"
NAMES = {
    "BRF_all_features": "Balanced Random Forest",
    "Easy_depth2": "EasyEnsemble",
    "XGB_sqrt_weight": "Weighted XGBoost",
    "Logistic_balanced": "Logistic regression",
    "LOF|BASE": "Local Outlier Factor",
    "OCSVM|BASE": "One-Class SVM",
    "IFOREST|BASE": "Isolation Forest",
    "IFOREST|PCA": "Isolation Forest PCA",
    "IFOREST|GA_K100": "Isolation Forest GA",
    "IFOREST_PCA_GA_pair": "Isolation Forest PCA–GA pair",
    "OCC_base_trio": "One-class base trio",
}
RULE_NAMES = {
    "CV_F1": "Frozen F1 cutoff",
    "CV_FPR_0.1pct": "Frozen 0.1% development FPR cutoff",
}
METRICS = ("TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "FPR",
           "Accuracy", "Average_Precision", "ROC_AUC")
PALETTE = {"without S4": "#0b796d", "with S4": "#315692"}
GRAY = "#a4b1c4"
INK = "#172940"


def plain(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)


def arm_metrics(run):
    metrics = pd.read_csv(run / "assessment_metrics.csv")
    rows = metrics.loc[metrics["Feature_set"].isin(ARMS)].copy()
    keys = ["Cohort", "Threshold_Method", "Model"]
    left = rows.loc[rows["Feature_set"].eq("without S4")]
    right = rows.loc[rows["Feature_set"].eq("with S4")]
    paired = left[keys + list(METRICS)].merge(
        right[keys + list(METRICS)], on=keys, validate="one_to_one",
        suffixes=("_without_S4", "_with_S4"),
    )
    if len(paired) * 2 != len(rows):
        raise ValueError("Every model, cohort and cutoff must pair.")
    for first, second in (("TP", "FN"), ("TN", "FP")):
        np.testing.assert_array_equal(
            paired[f"{first}_without_S4"] + paired[f"{second}_without_S4"],
            paired[f"{first}_with_S4"] + paired[f"{second}_with_S4"],
        )
    paired.to_csv(run / "side_by_side.csv", index=False)
    return metrics, rows, paired


def archive_controls(run, source):
    archived = pd.read_csv(source)
    subset = archived.loc[
        archived["Cohort"].astype(str).eq("2023")
        & archived["Feature_set"].eq("with S4")
        & archived["Model"].isin(["BRF_all_features", "Easy_depth2"])
        & archived["Threshold_Method"].isin(RULES)
    ].copy()
    forest = subset.loc[
        subset["Model"].eq("BRF_all_features")
        & subset["Threshold_Method"].eq("CV_F1")
    ]
    np.testing.assert_array_equal(forest[["TP", "FP", "FN"]], [[924, 11, 0]])
    subset.insert(0, "Population", "2019-trained historical unfiltered 2023 cohort")
    subset.to_csv(run / "archived_2023_controls.csv", index=False)
    return subset


def coverage_page(retention):
    cohorts = ["2017 development", "2023 archive"]
    all_rows = retention.loc[retention.month.eq("All")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    positions = np.arange(len(cohorts))
    for label, axis, title in zip(
        (0, 1), axes, ("Reference negatives", "Reference exceedances"),
        strict=True,
    ):
        table = all_rows.loc[all_rows.reference_label.eq(label)].set_index(
            "cohort"
        ).loc[cohorts]
        data = table["retention"] * 100
        axis.barh(positions, data, color=PALETTE["without S4"])
        axis.barh(positions, 100 - data, left=data, color=GRAY)
        axis.set_xlim(0, 100)
        axis.set_yticks(positions, cohorts)
        axis.invert_yaxis()
        axis.set_xlabel("Share of original eligible observations (%)")
        axis.set_title(title, loc="left", fontweight="bold")
        for y, row in enumerate(table.itertuples()):
            axis.text(
                2, y, f"{row.complete:,} / {row.observations:,} retained",
                va="center", color="white" if row.retention > .55 else INK,
                fontweight="bold", fontsize=10,
            )
        plain(axis)
    fig.suptitle("Which observations had both TEC and 5-minute ROTI?",
                 fontsize=18, fontweight="bold")
    return fig


def comparison_page(rows, cohort):
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 7), sharey=True, layout="constrained",
    )
    locations = np.arange(len(NAMES))
    for rule, axis in zip(RULES, axes, strict=True):
        shown = rows.loc[rows.Cohort.eq(cohort) & rows.Threshold_Method.eq(rule)]
        values = shown.pivot(index="Model", columns="Feature_set", values="F1")
        values = values.loc[list(NAMES)]
        for j, arm in enumerate(ARMS):
            axis.scatter(values[arm], locations + (j - .5) * .26,
                         label=arm, color=PALETTE[arm], s=58)
        axis.set_xscale("symlog", linthresh=.01)
        axis.set_xlim(-.002, 1.06)
        axis.set_xticks([0, .01, .05, .2, .5, 1],
                        ["0", ".01", ".05", ".2", ".5", "1"])
        axis.set_yticks(locations, list(NAMES.values()))
        axis.set_xlabel("F1 (symmetric-log scale)")
        axis.set_title(RULE_NAMES[rule], loc="left", fontweight="bold")
        axis.grid(axis="x", color="#ced8e7", alpha=.75)
        plain(axis)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle(f"{cohort} | Matched model F1", fontsize=18, fontweight="bold")
    return fig


def table_page(paired, cohort, rule, historical):
    display = paired.loc[
        paired.Cohort.eq(cohort) & paired.Threshold_Method.eq(rule)
    ].set_index("Model").loc[list(NAMES)]
    fig, axis = plt.subplots(figsize=(14.5, 8), layout="constrained")
    axis.axis("off")
    fields = ("TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "FPR")
    labels = ["Model"] + [
        name for _ in ARMS
        for name in ("TP", "FP", "FN", "TN", "Prec.", "Recall", "F1", "FPR")
    ]
    records = []
    for model, row in display.iterrows():
        values = [NAMES[model]]
        for arm in ARMS:
            suffix = arm.replace(" ", "_")
            for field in fields:
                value = row[f"{field}_{suffix}"]
                if field in fields[:4]:
                    values.append(f"{int(value):,}")
                elif field == "F1":
                    values.append(f"{value:.4f}")
                elif field == "FPR":
                    values.append(f"{value:.4%}")
                else:
                    values.append(f"{value:.2%}")
        records.append(values)
    table = axis.table(
        cellText=records, colLabels=labels, cellLoc="center",
        colWidths=[.163] + [.0515] * 16, bbox=[.005, .16, .99, .66],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            color = INK if column == 0 else PALETTE[
                "without S4" if column <= 8 else "with S4"
            ]
            cell.set_facecolor(color)
            cell.set_text_props(color="white", weight="bold")
        elif row % 2:
            cell.set_facecolor("#eef3f8")
        if column == 0:
            cell.set_text_props(ha="left")
        if row and column in (7, 15):
            metric = "F1_without_S4" if column == 7 else "F1_with_S4"
            if np.isclose(display.iloc[row - 1][metric], display[metric].max()):
                cell.set_facecolor("#dbece8")
                cell.set_text_props(weight="bold", color=INK)
    axis.text(.01, .95, f"{cohort} | {RULE_NAMES[rule]}",
              fontweight="bold", fontsize=20, color=INK)
    axis.text(.355, .865, "WITHOUT S4", color=PALETTE["without S4"],
              ha="center", weight="bold", fontsize=11)
    axis.text(.763, .865, "WITH S4", color=PALETTE["with S4"],
              ha="center", weight="bold", fontsize=11)
    positives = int(display.iloc[0]["TP_without_S4"]
                    + display.iloc[0]["FN_without_S4"])
    axis.text(.01, .1, f"Both arms have the same {positives:,} positives.",
              color=INK, fontsize=10)
    if cohort == "2023 archive":
        name = "BRF_all_features" if rule == "CV_F1" else "Easy_depth2"
        control = historical.loc[
            historical.Model.eq(name) & historical.Threshold_Method.eq(rule)
        ].iloc[0]
        axis.text(
            .01, .06,
            (f"2019-trained full-archive benchmark with S4: {NAMES[name]} · "
             f"{int(control.TP):,} TP, {int(control.FP):,} FP, "
             f"{int(control.FN):,} FN · F1 {control.F1:.4f}"),
            fontsize=10, color="#405677",
        )
    return fig


def confusion_page(rows, primary):
    """Show the two frozen operating points of each development leader."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9), layout="constrained")
    external = rows.loc[rows.Cohort.eq("2023 archive")]
    for axis_row, (arm, name) in zip(axes, primary.items(), strict=True):
        for axis, rule in zip(axis_row, RULES, strict=True):
            row = external.loc[
                external.Feature_set.eq(arm) & external.Model.eq(name)
                & external.Threshold_Method.eq(rule)
            ].iloc[0]
            matrix = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)
            rates = matrix / matrix.sum(axis=1, keepdims=True)
            axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)
            for i, j in np.ndindex((2, 2)):
                tint = "white" if rates[i, j] > .55 else INK
                axis.text(j, i, f"{matrix[i, j]:,}\n{rates[i, j]:.2%}",
                          ha="center", va="center", color=tint, fontsize=13)
            axis.set_xticks([0, 1], ["Normal", "Exceedance"])
            axis.set_yticks([0, 1], ["Normal", "Exceedance"])
            axis.set_xlabel("Model decision")
            axis.set_ylabel("Reference")
            axis.set_title(f"{arm.title()} · {NAMES[name]}\n{RULE_NAMES[rule]}")
    fig.suptitle("2023 confusion matrices for models selected on 2017",
                 fontsize=17, fontweight="bold")
    return fig


def errors_page(errors, primary, breakdown):
    rows = errors.loc[
        errors.Cohort.eq("2023 archive") & errors.Breakdown.eq(breakdown)
        & errors.Threshold_Method.eq("CV_F1")
    ]
    fig, axes = plt.subplots(
        3, 1, figsize=(12, 8), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": [1, 1, 1.15]},
    )
    matching = {
        arm: rows.loc[rows.Feature_set.eq(arm) & rows.Model.eq(name)]
        for arm, name in primary.items()
    }
    group = matching["without S4"]
    x = np.arange(len(group))
    for panel, field in zip(axes[:2], ("FP", "FN"), strict=True):
        for i, (arm, values) in enumerate(matching.items()):
            np.testing.assert_array_equal(group.Group, values.Group)
            panel.bar(x + (i - .5) * .35, values[field], width=.34,
                      label=f"{arm} · {NAMES[primary[arm]]}",
                      color=PALETTE[arm])
        panel.set_ylabel("False alarms" if field == "FP" else "Misses")
        panel.set_yscale("symlog", linthresh=5)
        plain(panel)
        panel.grid(axis="y", color="#dde4ef")
    axes[0].legend(loc="upper right", frameon=False)
    axes[2].bar(x - .17, group["Observations"], width=.34,
                color=GRAY, label="All retained observations")
    axes[2].bar(x + .17, group["Reference_positives"], width=.34,
                color="#99510e", label="Retained reference positives")
    axes[2].set_yscale("symlog", linthresh=5)
    axes[2].set_ylabel("Group denominators")
    axes[2].set_xticks(x, group["Group"], rotation=28, ha="right", fontsize=9)
    axes[2].legend(loc="upper right", frameon=False)
    plain(axes[2])
    title = "calendar month" if breakdown == "month" else "distance from S4 = 0.20"
    fig.suptitle(f"2023 false alarms and misses by {title}\n"
                 "Models selected on 2017 · frozen F1 cutoff",
                 fontsize=17, fontweight="bold")
    return fig


def run_report(run, historical_path):
    _, rows, paired = arm_metrics(run)
    historical = archive_controls(run, historical_path)
    retention = pd.read_csv(run / "cohort_retention.csv")
    errors = pd.read_csv(run / "error_breakdowns.csv")
    frozen = json.loads((run / "freeze_before_assessment.json").read_text())
    leaders = rows.loc[
        rows.apply(
            lambda row: row.Model == frozen["2017_selected"][row.Feature_set],
            axis=1,
        )
    ]
    leaders.to_csv(run / "development_selected_assessment.csv", index=False)
    images = [("01_retention", coverage_page(retention))]
    development = pd.read_csv(run / "development_metrics.csv")
    images.append(("02_2017_f1", comparison_page(development, "2017 CV")))
    images.append(("03_2023_f1", comparison_page(rows, "2023 archive")))
    for i, rule in enumerate(RULES, 4):
        images.append((
            f"0{i}_2023_table",
            table_page(paired, "2023 archive", rule, historical),
        ))
    images.append(("06_confusion", confusion_page(rows, frozen["2017_selected"])))
    for i, breakdown in enumerate(("month", "signed_s4_distance"), 7):
        images.append((
            f"0{i}_errors", errors_page(errors, frozen["2017_selected"], breakdown),
        ))
    with PdfPages(run / "visual_results.pdf") as pdf:
        for stem, fig in images:
            pdf.savefig(fig)
            fig.savefig(run / f"{stem}.png", dpi=180)
            plt.close(fig)
    files = [
        p for p in sorted(run.iterdir())
        if p.suffix in {".csv", ".json", ".png", ".pdf"}
    ]
    manifest = run / "report_checksums.sha256"
    manifest.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
    with ZipFile(run / "visual_results_and_tables.zip", "w", ZIP_DEFLATED) as package:
        for path in (*files, manifest):
            package.write(path, path.name)
    print(f"Visual results verified and packaged in {run.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--historical-metrics", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    run_report(args.run, args.historical_metrics)
