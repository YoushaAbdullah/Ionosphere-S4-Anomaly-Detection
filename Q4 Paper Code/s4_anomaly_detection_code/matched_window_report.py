"""Tell the within-year and cross-year story from frozen matched-window scores."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from calibration_report import ARMS, GROUPS, INK, NAMES, PALETTE, RULES, TITLES
from calibrate_2017 import read_json, sha256, write_json

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

COHORTS = ("2017 test", "2023 test")
BASE = "#e8eff5"
LIGHT = "#f5f8fb"


def audited_inputs(run):
    manifest = run / "freeze_before_assessment.json"
    frozen = read_json(manifest)
    verification = read_json(run / "verification.json")
    if sha256(manifest) != verification["freeze_sha256"]:
        raise ValueError("Frozen manifest hash differs.")
    metrics = pd.read_csv(run / "assessment_metrics.csv")
    rows = 0
    daily = []
    for cohort in COHORTS:
        year = cohort[:4]
        obs = pd.read_csv(run / f"observations_{year}.csv.gz")
        by_date = obs.groupby("_DATE").LABEL.agg(
            observations="size", exceedances="sum"
        ).reset_index()
        daily.append(by_date.assign(cohort=cohort))
        y = obs.LABEL.to_numpy()
        for arm in ARMS:
            path = run / arm.replace(" ", "_") / f"scores_{year}.npz"
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(obs.row_id, saved["row"])
                for model, score in zip(saved["models"], saved["values"].T,
                                        strict=True):
                    for rule, cutoff in frozen["thresholds"][arm][model].items():
                        called = score >= cutoff["threshold"]
                        counts = np.bincount(2 * y + called, minlength=4)
                        expected = metrics.loc[
                            metrics.Cohort.eq(cohort) & metrics.Feature_set.eq(arm)
                            & metrics.Model.eq(model) & metrics.Threshold_Method.eq(rule),
                            ["TN", "FP", "FN", "TP"],
                        ].to_numpy().ravel()
                        np.testing.assert_array_equal(counts, expected)
                        rows += 1
    return frozen, metrics, pd.concat(daily, ignore_index=True), rows


def summary_rows(metrics, selected):
    entries = []
    for family, names in GROUPS.items():
        for (cohort, arm, rule), group in metrics.loc[
            metrics.Model.isin(names) & metrics.Threshold_Method.isin(RULES)
        ].groupby(["Cohort", "Feature_set", "Threshold_Method"], sort=False):
            chosen = group.loc[group.Model.eq(selected[arm][family])]
            best = group.sort_values(["F1", "FP", "Model"],
                                     ascending=[False, True, True]).head(1)
            entries.extend([
                chosen.assign(Family=family, Rank_basis="Selected on 2017 validation"),
                best.assign(Family=family, Rank_basis="Highest observed test F1"),
            ])
    return pd.concat(entries, ignore_index=True)


def f1_str(value, positives):
    return "—" if not positives or pd.isna(value) else f"{value:.4f}"


def overview(frozen, pop, top):
    fig = plt.figure(figsize=(13, 7.4), facecolor=LIGHT)
    fig.text(.06, .91, "Can a late-2017 S4 detector transfer to 2023?",
             fontsize=24, weight="bold", color=INK)
    fig.text(.06, .855, "Skibotn · calendar-matched test windows · frozen 2017 decisions",
             fontsize=13, color="#49617b")
    for x, (role, title) in zip(
        (.06, .37, .68),
        (("fit", "FIT"), ("calibration", "VALIDATE"), ("2017 test", "TEST")),
        strict=True,
    ):
        value = frozen["populations"][role]
        fig.text(x, .74, f"{value['observed_dates']} dates · {title}",
                 fontsize=13, weight="bold", color=INK)
        fig.text(x, .692, f"{value['start']} to {value['end']}",
                 fontsize=11, color="#365371")
        fig.text(x, .651, f"{value['rows']:,} rows · {value['positives']} exceedances",
                 fontsize=11, color="#365371")
    fig.text(.06, .55, "Test exposure", fontsize=16, weight="bold", color=INK)
    for x, row in zip((.06, .52), pop.itertuples(), strict=True):
        fig.text(x, .49, f"{row.cohort}   {row.positives:,} exceedances",
                 fontsize=15, color=INK, weight="bold")
        fig.text(x, .447, f"{row.rows:,} rows across {row.observed_dates} observed dates",
                 fontsize=11, color="#49617b")
    fig.text(.06, .34, "Without-S4 leaders selected on 2017 validation",
             fontsize=15, weight="bold", color=INK)
    for x, family in zip((.06, .52), GROUPS, strict=True):
        sub = top.loc[
            top.Family.eq(family) & top.Feature_set.eq("without S4")
            & top.Threshold_Method.eq("CV_F1")
            & top.Rank_basis.eq("Selected on 2017 validation")
        ].set_index("Cohort").loc[list(COHORTS)]
        values = [f1_str(row.F1, row.TP + row.FN) for row in sub.itertuples()]
        fig.text(x, .275, f"{family} · {NAMES[sub.Model.iat[0]]}",
                 fontsize=12, weight="bold", color=INK)
        fig.text(x, .218, f"F1   {values[0]}  →  {values[1]}",
                 fontsize=19, color=PALETTE["without S4"])
    fig.text(.06, .08, "Panels show 2017 → 2023 with identical fitted models and cutoffs. "
             "With-S4 results measure agreement with the S4-derived reference.",
             fontsize=11, color="#49617b")
    return fig


def result_page(metrics, frozen, pop, family, rule, *, cohorts=COHORTS,
                selection_key="2017_selected", selection_label="2017",
                titles=TITLES):
    names = GROUPS[family]
    cells = tuple((cohort, arm) for cohort in cohorts for arm in ARMS)
    frame = metrics.loc[metrics.Threshold_Method.eq(rule)]
    grid = frame.set_index(["Cohort", "Feature_set", "Model"]).sort_index()
    figure, axis = plt.subplots(figsize=(13, 6.5), layout="constrained")
    axis.axis("off")
    labels = ["Model", *(f"{cohort}\n{arm.title()}" for cohort, arm in cells)]
    data = []
    for model in names:
        row = [NAMES[model]]
        for cohort, arm in cells:
            result = grid.loc[cohort, arm, model]
            star = "*" if frozen[selection_key][arm][family] == model else ""
            score = f1_str(result.F1, result.TP + result.FN)
            row.append(
                f"F1 {score}{star}\n"
                f"{int(result.TP):,} caught  ·  {int(result.FP):,} false alarms\n"
                f"{int(result.FN):,} missed"
            )
        data.append(row)
    table = axis.table(cellText=data, colLabels=labels, cellLoc="center",
                       colWidths=[.22, .195, .195, .195, .195],
                       bbox=[.005, .19, .99, .66])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_facecolor(INK if c == 0 else PALETTE[cells[c - 1][1]])
            cell.set_text_props(weight="bold", color="white")
        else:
            cell.set_facecolor(LIGHT if r % 2 == 0 else BASE)
            if c:
                cohort, arm = cells[c - 1]
                val = grid.loc[cohort, arm, names[r - 1]]
                maximum = grid.loc[(cohort, arm), :].reindex(names)["F1"].max()
                if val.TP + val.FN and val.F1 == maximum:
                    cell.set_facecolor("#d1e9e5")
                    cell.set_text_props(weight="bold")
        if c == 0:
            cell.set_text_props(ha="left")
    axis.text(.01, .94, f"{family} · {titles[rule]}",
              fontsize=20, weight="bold", color=INK)
    counts = "  ·  ".join(f"{r.cohort}: {r.positives} exceedances" for r in pop.itertuples())
    axis.text(.01, .115, counts + f"   |   * selected on {selection_label} validation F1",
              fontsize=10, color=INK)
    axis.text(.01, .055, "Green cells show the highest observed F1 within each column.",
              fontsize=10, color="#49617b")
    return figure


def alarm_tradeoff(top):
    data = top.loc[top.Rank_basis.eq("Selected on 2017 validation")
                   & top.Threshold_Method.eq("CV_F1")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), layout="constrained")
    for axis, family in zip(axes, GROUPS, strict=True):
        group = data.loc[data.Family.eq(family)]
        for arm in ARMS:
            rows = group.loc[group.Feature_set.eq(arm)].set_index("Cohort")
            rows = rows.loc[list(COHORTS)]
            x, y = rows.FPR.to_numpy() * 1000, rows.Recall.to_numpy() * 100
            axis.plot(x, y, color=PALETTE[arm], alpha=.55, linewidth=1.5)
            for i, (xx, yy) in enumerate(zip(x, y, strict=True)):
                axis.scatter(xx, yy, color=PALETTE[arm],
                             marker=("o", "D")[i], s=85, zorder=3)
            axis.plot([], [], color=PALETTE[arm], label=arm)
        axis.set_xscale("symlog", linthresh=.05)
        axis.set_ylim(-4, 106)
        axis.set_title(family, weight="bold")
        axis.set_xlabel("False alarms per 1,000 reference negatives")
        axis.set_ylabel("Recall (%)")
        axis.grid(alpha=.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    fig.suptitle("What transferred: detections versus alarm burden",
                 fontsize=18, weight="bold", color=INK)
    fig.supxlabel("Circle: 2017   ·   Diamond: 2023   ·   Models selected before either test",
                  fontsize=11)
    return fig


def report(run, output):
    output.mkdir(parents=True, exist_ok=False)
    frozen, metrics, daily, checked = audited_inputs(run)
    pop = pd.read_csv(run / "test_populations.csv")
    top = summary_rows(metrics, frozen["2017_selected"])
    figures = [("01_overview", overview(frozen, pop, top))]
    for i, (group, rule) in enumerate(
        ((g, rule) for rule in RULES for g in GROUPS), start=2,
    ):
        number = i if i < 4 else i + 1
        figures.append((
            f"{number:02d}_{group}_{rule}",
            result_page(metrics, frozen, pop, group, rule),
        ))
        if i == 3:
            figures.append(("04_alarm_tradeoff", alarm_tradeoff(top)))
    with PdfPages(output / "visual_results.pdf") as pdf:
        for name, figure in figures:
            pdf.savefig(figure)
            figure.savefig(output / f"{name}.png", dpi=180)
            plt.close(figure)
    for group, names in GROUPS.items():
        table = metrics.loc[metrics.Model.isin(names)].pivot(
            index=["Threshold_Method", "Model"], columns=["Cohort", "Feature_set"],
            values=["F1", "TP", "FP", "FN", "TN", "Precision", "Recall", "FPR",
                    "Accuracy", "Average_Precision", "ROC_AUC", "threshold"],
        )
        table.columns = ["_".join(column).replace(" ", "_") for column in table.columns]
        table.to_csv(output / f"{group}_side_by_side.csv")
    daily.to_csv(output / "daily_test_coverage.csv", index=False)
    top.to_csv(output / "top_results.csv", index=False)
    for name in ("freeze_before_assessment.json", "test_populations.csv",
                 "assessment_metrics.csv", "calibration_metrics.csv", "error_breakdowns.csv"):
        (output / name).write_bytes((run / name).read_bytes())
    write_json(output / "verification.json", {
        "frozen_model_cutoffs_replayed": checked,
        "freeze_sha256": sha256(run / "freeze_before_assessment.json"),
        "calendar_windows": read_json(run / "verification.json")["2023_requested_window"],
    })
    files = sorted(output.iterdir())
    manifest = output / "report_checksums.sha256"
    manifest.write_text("".join(f"{sha256(file)}  {file.name}\n" for file in files))
    with ZipFile(output / "visual_results_and_tables.zip", "w", ZIP_DEFLATED) as archive:
        for file in (*files, manifest):
            archive.write(file, file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.output)


if __name__ == "__main__":
    main()
