"""Compare independently calibrated OCC and MCC models on matched 2023 rows."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")

from calibrate_2017 import MCC_NAMES, OCC_NAMES, OLD_F1, sha256, read_json, write_json
from complete_case_report import NAMES, PALETTE, INK, plain
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

GROUPS = {"OCC": OCC_NAMES, "MCC": MCC_NAMES}
ARMS = ("without S4", "with S4")
RULES = ("CV_F1", "CV_FPR_0.1pct")
TITLES = {"CV_F1": "2017 calibration F1 cutoff",
          "CV_FPR_0.1pct": "2017 calibration 0.1% FPR cutoff"}
FIELDS = ("TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "FPR",
          "Accuracy", "Average_Precision", "ROC_AUC", "threshold")


def replay(run, metrics, settings):
    rows = pd.read_csv(run / "observations_2023.csv.gz", usecols=["row_id", "LABEL"])
    y = rows.LABEL.to_numpy()
    replayed = 0
    for arm, models in settings.items():
        source = run / arm.replace(" ", "_") / "assessment_scores.npz"
        with np.load(source, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["row"], rows.row_id)
            for name, score in zip(saved["models"], saved["values"].T, strict=True):
                for rule, policy in models[name].items():
                    called = score >= policy["threshold"]
                    expected = metrics.loc[
                        metrics.Feature_set.eq(arm) & metrics.Model.eq(name)
                        & metrics.Threshold_Method.eq(rule),
                        ["TN", "FP", "FN", "TP"],
                    ].to_numpy().ravel()
                    np.testing.assert_array_equal(
                        np.bincount(2 * y + called, minlength=4), expected,
                    )
                    replayed += 1
    return replayed


def family_tables(metrics, output, selected):
    paired, best = {}, []
    for group, names in GROUPS.items():
        family = metrics.loc[metrics.Model.isin(names)].copy()
        family["Selected_on_2017_F1"] = [
            selected[arm][group] == model
            for arm, model in zip(family.Feature_set, family.Model, strict=True)
        ]
        families = family.pivot(
            index=["Threshold_Method", "Model"], columns="Feature_set",
            values=[*FIELDS, "Selected_on_2017_F1"],
        )
        families.columns = [
            f"{field}_{arm.replace(' ', '_')}" for field, arm in families.columns
        ]
        paired[group] = families
        families.to_csv(output / f"{group}_side_by_side.csv")
        for (arm, rule), rows in family.groupby(
            ["Feature_set", "Threshold_Method"], sort=False
        ):
            if rule not in RULES:
                continue
            chosen = rows.loc[rows.Selected_on_2017_F1].assign(
                Ranking="Selected on 2017 calibration F1"
            )
            leading = rows.sort_values(["F1", "FP", "Model"],
                                       ascending=[False, True, True]).head(1)
            best.extend([chosen.assign(Family=group), leading.assign(
                Family=group, Ranking="Highest observed 2023 F1",
            )])
    pd.concat(best, ignore_index=True).to_csv(output / "top_results.csv", index=False)
    return paired


def paired_page(table, names, group, rule):
    table = table.loc[rule].loc[list(names)]
    fig, axis = plt.subplots(figsize=(13, 5.5), layout="constrained")
    axis.axis("off")
    fields = ["F1", "Precision", "Recall", "FPR", "TP", "FP", "FN", "TN"]
    cells = []
    for name, row in table.iterrows():
        line = [NAMES[name]]
        for arm in ARMS:
            suffix = arm.replace(" ", "_")
            for field in fields:
                value = row[f"{field}_{suffix}"]
                if field == "F1":
                    label = f"{value:.4f}"
                    if row[f"Selected_on_2017_F1_{suffix}"]:
                        label += "*"
                elif field in ("Precision", "Recall", "FPR"):
                    label = f"{value:.2%}" if field != "FPR" else f"{value:.4%}"
                else:
                    label = f"{int(value):,}"
                line.append(label)
        cells.append(line)

    bands = axis.table(cellText=cells, colLabels=["Model", *(fields * 2)],
                       bbox=[.005, .13, .99, .63], cellLoc="center",
                       colWidths=[.16] + [.0525] * 16)
    bands.auto_set_font_size(False)
    bands.set_fontsize(8)
    for (i, j), cell in bands.get_celld().items():
        cell.set_edgecolor("white")
        if i == 0:
            cell.set_facecolor(INK if j == 0 else PALETTE[ARMS[j > 8]])
            cell.set_text_props(color="white", weight="bold")
        elif i % 2:
            cell.set_facecolor("#eef3f8")
        if i and j in (1, 9):
            arm = ARMS[j == 9].replace(" ", "_")
            field = f"F1_{arm}"
            if float(table.iloc[i - 1][field]) == float(table[field].max()):
                cell.set_facecolor("#d4eee9")
                cell.set_text_props(weight="bold")
        if j == 0:
            cell.set_text_props(ha="left")

    axis.text(.01, .94, f"{group} on 2023 · {TITLES[rule]}",
              color=INK, fontsize=18, weight="bold")
    axis.text(.37, .80, "Without S4", ha="center", color=PALETTE["without S4"],
              weight="bold")
    axis.text(.79, .80, "With S4", ha="center", color=PALETTE["with S4"],
              weight="bold")
    axis.text(.01, .06, "Asterisk marks the model selected on 2017 F1. "
              "Shading marks the highest observed 2023 F1.",
              fontsize=10, color=INK)
    return fig


def calibration_effect(metrics):
    working = metrics.loc[metrics.Threshold_Method.isin([OLD_F1, "CV_F1"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True,
                             layout="constrained")
    names = (*OCC_NAMES, *MCC_NAMES)
    y = np.arange(len(names))
    for axis, arm in zip(axes, ARMS, strict=True):
        table = working.loc[working.Feature_set.eq(arm)].pivot(
            index="Model", columns="Threshold_Method", values="F1",
        ).loc[list(names)]
        for i, row in enumerate(table.itertuples(index=False, name=None)):
            axis.plot(row, [y[i], y[i]], color="#a7b6c6", linewidth=1.2)
        axis.scatter(table[OLD_F1], y, label="Earlier pooled cutoff",
                     color="#78899d", marker="x", s=44)
        axis.scatter(table["CV_F1"], y, label="New separate cutoff",
                     color=PALETTE[arm], s=38)
        axis.set_title(arm.title(), weight="bold")
        axis.set_yticks(y, [NAMES[name] for name in names])
        axis.set_xscale("symlog", linthresh=.01)
        axis.set_xlim(-.002, 1.08)
        axis.set_xticks([0, .01, .05, .2, .5, 1], ["0", ".01", ".05", ".2", ".5", "1"])
        axis.set_xlabel("2023 F1 (symmetric-log scale)")
        axis.legend(loc="lower right", frameon=False)
        plain(axis)
    axes[0].invert_yaxis()
    fig.suptitle("Effect of changing only the cutoff on the same fitted model",
                 fontsize=16, weight="bold")
    return fig


def report(run, prior, output):
    output.mkdir(parents=True, exist_ok=False)
    metrics = pd.read_csv(run / "assessment_metrics.csv")
    manifest_path = run / "freeze_before_assessment.json"
    frozen = read_json(manifest_path)
    if sha256(manifest_path) != read_json(run / "verification.json")["freeze_sha256"]:
        raise ValueError("The threshold manifest changed.")
    count = replay(run, metrics, frozen["thresholds"])
    paired = family_tables(metrics, output, frozen["2017_selected"])
    historical = pd.read_csv(prior / "assessment_metrics.csv")
    historical = historical.loc[historical.Threshold_Method.eq("CV_F1")]
    keys = ["Feature_set", "Model"]
    revised = metrics.loc[metrics.Threshold_Method.eq("CV_F1")]
    comparison = revised[keys + list(FIELDS)].merge(
        historical[keys + list(FIELDS)], on=keys, validate="one_to_one",
        suffixes=("_separate_held_out_calibration", "_prior_full_2017_fit"),
    )
    comparison.to_csv(output / "comparison_to_previous_run.csv", index=False)
    same_fit = metrics.loc[metrics.Threshold_Method.eq(OLD_F1)]
    effects = revised[keys + list(FIELDS)].merge(
        same_fit[keys + list(FIELDS)], on=keys, validate="one_to_one",
        suffixes=("_calibrated", "_prior_cutoff_same_fit"),
    )
    effects.to_csv(output / "same_fit_cutoff_comparison.csv", index=False)

    figs = [("01_calibration_effect", calibration_effect(metrics))]
    for group, names in GROUPS.items():
        for rule in RULES:
            figs.append((f"{group}_{rule}", paired_page(
                paired[group], names, group, rule,
            )))
    with PdfPages(output / "visual_results.pdf") as pdf:
        for name, figure in figs:
            pdf.savefig(figure)
            figure.savefig(output / f"{name}.png", dpi=190)
            plt.close(figure)
    for name in ("assessment_metrics.csv", "calibration_metrics.csv",
                 "error_breakdowns.csv", "freeze_before_assessment.json",
                 "original_folds.csv"):
        (output / name).write_bytes((run / name).read_bytes())
    write_json(output / "verification.json", {
        "confusion_matrices_replayed": count,
        "freeze_sha256": sha256(manifest_path),
        "test_rows": 1938690, "test_positives": 924,
        "same_model_cutoff_pairs": len(effects),
    })
    files = sorted(output.iterdir())
    checksums = output / "report_checksums.sha256"
    checksums.write_text("".join(f"{sha256(path)}  {path.name}\n" for path in files))
    with ZipFile(output / "visual_results_and_tables.zip", "w", ZIP_DEFLATED) as archive:
        for path in (*files, checksums):
            archive.write(path, path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report(args.run, args.prior, args.output)
