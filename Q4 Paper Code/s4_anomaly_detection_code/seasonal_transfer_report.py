"""Visual comparison and score replay for the frozen Skibotn seasonal run."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from calibration_report import ARMS, FIELDS, GROUPS, INK, NAMES, PALETTE, RULES
from complete_case import read_json, sha256, write_json
from matched_window_report import result_page

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

COHORTS = ("2022 test", "2023 test")
TITLES = {"CV_F1": "Frozen validation F1 cutoff",
          "CV_FPR_0.1pct": "Frozen nominal 0.1% FPR cutoff"}
COUNTS = ["TN", "FP", "FN", "TP"]
KEYS = ["Cohort", "Feature_set", "Model", "Threshold_Method"]
LIGHT = "#f5f8fb"
MUTED = "#49617b"


def audit_scores(run, frozen, metrics, calibration):
    """Replay confusion matrices and keep per-date counts for uncertainty."""
    counts = []
    exposure = []
    checked = 0
    for cohort in ("Validation", *COHORTS):
        period = "validation" if cohort == "Validation" else cohort[:4]
        observations = pd.read_csv(run / f"observations_{period}.csv.gz",
                                   usecols=["row_id", "_DATE", "LABEL"],
                                   parse_dates=["_DATE"])
        dates, calendar = pd.factorize(observations["_DATE"], sort=True)
        y = observations.LABEL.to_numpy(dtype=np.int8)
        exposure.append({
            "cohort": cohort, "rows": len(y), "positives": int(y.sum()),
            "positive_days": int((np.bincount(dates, weights=y) > 0).sum()),
            "observed_days": len(calendar),
        })
        expected = calibration if cohort == "Validation" else metrics
        expected = expected.set_index(KEYS)
        for arm in ARMS:
            filename = "validation_scores.npz" if cohort == "Validation" else f"scores_{period}.npz"
            path = run / arm.replace(" ", "_") / filename
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(observations.row_id, saved["row"])
                for model, score in zip(saved["models"], saved["values"].T, strict=True):
                    for rule, cutoff in frozen["thresholds"][arm][model].items():
                        assert cutoff["operator"] == ">="
                        key = (cohort, arm, model, rule)
                        codes = 2 * y + (score >= cutoff["threshold"])
                        cells = np.bincount(codes, minlength=4)
                        np.testing.assert_array_equal(cells, expected.loc[key, COUNTS])
                        checked += 1
                        if cohort != "Validation":
                            result = np.bincount(
                                4 * dates + codes, minlength=4 * len(calendar),
                            ).reshape(-1, 4)
                            daily = pd.DataFrame(result, columns=COUNTS)
                            for name, value in zip(KEYS, key, strict=True):
                                daily[name] = value
                            counts.append(daily.assign(date=calendar))
    return pd.concat(counts, ignore_index=True), pd.DataFrame(exposure), checked


def date_intervals(daily):
    """Resample observed dates and derive percentile intervals for frozen F1."""
    rng = np.random.default_rng(42)
    intervals = []
    for cohort, year in daily.groupby("Cohort", sort=False):
        dates = pd.Index(year.date.unique()).sort_values()
        weights = rng.multinomial(
            len(dates), np.full(len(dates), 1 / len(dates)), size=2000,
        )
        for key, group in year.groupby(KEYS[1:], sort=False):
            daily_counts = group.set_index("date").loc[dates, COUNTS].to_numpy()
            _, fp, fn, tp = (weights @ daily_counts).T
            denominator = 2 * tp + fn + fp
            f1 = np.divide(2 * tp, denominator, out=np.zeros(len(tp)), where=denominator > 0)
            intervals.append(dict(zip(KEYS, (cohort, *key), strict=True)) | {
                "F1_low": np.quantile(f1, .025), "F1_high": np.quantile(f1, .975),
            })
    return pd.DataFrame(intervals)


def summaries(metrics, frozen):
    results = []
    for family, names in GROUPS.items():
        subset = metrics[metrics.Model.isin(names)]
        for (_, arm, _), group in subset.groupby(
            ["Cohort", "Feature_set", "Threshold_Method"],
        ):
            model = frozen["validation_selected"][arm][family]
            selected = group[group.Model.eq(model)]
            leader = group.sort_values(["F1", "FP", "Model"],
                                       ascending=[False, True, True]).head(1)
            results.extend([
                selected.assign(Family=family, Basis="Validation F1 selection"),
                leader.assign(Family=family, Basis="Highest observed test F1"),
            ])
    return pd.concat(results, ignore_index=True)


def overview(exposure, top, frozen):
    figure = plt.figure(figsize=(13, 7), facecolor=LIGHT)
    figure.text(.055, .94, "SKIBOTN  /  CROSS-YEAR VALIDATION", color="#007b77",
                fontsize=11, weight="bold")
    figure.text(.055, .86, "How much of S4 screening transfers across years?",
                fontsize=24, weight="bold", color=INK)
    figure.text(.055, .805, "September–April · 08:00–24:00 · corrected S4 ≥ 0.20",
                fontsize=12, color=MUTED)
    fit = frozen["population_expectations"]["Fit"]
    roles = [("Fit · 2014–2019", fit[0], fit[1], fit[2])]
    roles.extend((r.cohort if r.cohort != "Validation" else "Validate · 2020–2021",
                  r.rows, r.positives, r.positive_days) for r in exposure.itertuples())
    for x, (label, n, p, days) in zip((.055, .28, .52, .74), roles, strict=True):
        figure.text(x, .69, label, color=INK, weight="bold", fontsize=12)
        figure.text(x, .63, f"{p:,} exceedances", color="#007b77",
                    weight="bold", fontsize=15)
        figure.text(x, .58, f"{n:,} rows · {days} positive days",
                    color=MUTED, fontsize=10)

    summary = top[(top.Basis == "Validation F1 selection")
                  & (top.Threshold_Method == "CV_F1")]
    figure.text(.055, .485, "Models selected on validation F1", fontsize=15,
                color=INK, weight="bold")
    ax = figure.add_axes([.055, .184, .89, .263])
    ax.axis("off")
    table_data = []
    for (family, arm), data in summary.groupby(["Family", "Feature_set"], sort=False):
        data = data.set_index("Cohort").loc[list(COHORTS)]
        table_data.append([family, arm.title(), NAMES[data.Model.iat[0]],
                           *[f"{r.F1:.4f}  ·  {r.TP:,}/{r.TP + r.FN:,} caught"
                             for r in data.itertuples()]])
    table = ax.table(
        cellText=table_data, colLabels=["Group", "Input", "Selected model", *COHORTS],
        cellLoc="left", colLoc="left", bbox=(0, 0, 1, 1),
        colWidths=[.09, .14, .29, .24, .24],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if r == 0 else ("#dce9ef" if r % 2 else "#e9f2f3"))
        if r == 0:
            cell.set_text_props(color="white", weight="bold")
    figure.text(.055, .111, "Corrected S4 defines the reference label. With-S4 scores "
                "measure agreement with that reference.", fontsize=10, color=MUTED)
    figure.text(.055, .069, "The later years were inspected for window support. "
                "The comparison is retrospective.", fontsize=10, color=MUTED)
    return figure


def comparison(top):
    data = top[(top.Basis == "Validation F1 selection")
               & (top.Threshold_Method == "CV_F1")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), layout="constrained")
    for i, family in enumerate(GROUPS):
        f1_axis, alarm_axis = axes[i]
        for arm in ARMS:
            group = data[(data.Family == family) & (data.Feature_set == arm)]
            group = group.set_index("Cohort").loc[list(COHORTS)]
            color = PALETTE[arm]
            offset = -.07 if arm == "without S4" else .07
            x = np.arange(2) + offset
            f1_axis.plot(x, group.F1, "o-", color=color, label=arm, linewidth=1.6)
            f1_axis.vlines(x, group.F1_low, group.F1_high, color=color, linewidth=1.2)
            alarm_axis.plot(group.FPR * 1000, group.Recall * 100,
                            color=color, linewidth=1.4, label=arm)
            for marker, row in zip(("o", "D"), group.itertuples(), strict=True):
                alarm_axis.scatter(row.FPR * 1000, row.Recall * 100,
                                   marker=marker, color=color, s=65, zorder=4)
        f1_axis.set(title=f"{family}  /  F1 by test year", ylabel="F1",
                    xticks=[0, 1], xticklabels=["2022", "2023"], ylim=(-.025, 1.05),
                    xlim=(-.27, 1.27))
        alarm_axis.set_xscale("symlog", linthresh=.05)
        alarm_axis.set(title=f"{family}  /  Detection and alarm burden", ylabel="Recall (%)",
                       xlabel="False alarms per 1,000 reference negatives", ylim=(-3, 105))
        for ax in (f1_axis, alarm_axis):
            ax.grid(alpha=.23)
            ax.spines[["top", "right"]].set_visible(False)
        f1_axis.legend(frameon=False, fontsize=9, loc="center left")
    fig.suptitle("F1, recall and false alarms at the frozen F1 cutoff",
                 fontsize=21, color=INK, weight="bold")
    fig.supxlabel("Bars show 95% intervals from 2,000 resampled dates. "
                  "Circles mark 2022 and diamonds mark 2023 on the alarm plots.",
                  fontsize=10, color=MUTED)
    return fig


def report(run, output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = run / "freeze_before_assessment.json"
    frozen = read_json(manifest)
    verification = read_json(run / "verification.json")
    if sha256(manifest) != verification["frozen_sha256"]:
        raise ValueError("The fit and calibration manifest has changed.")
    metrics = pd.read_csv(run / "assessment_metrics.csv")
    calibration = pd.read_csv(run / "calibration_metrics.csv")
    daily, exposure, checked = audit_scores(run, frozen, metrics, calibration)
    if checked != 132:
        raise ValueError("Expected 132 model confusion matrices across validation and tests.")
    intervals = date_intervals(daily)
    results = metrics.merge(intervals, on=KEYS, how="left", validate="one_to_one")
    top = summaries(results, frozen)
    tests = exposure[exposure.cohort.isin(COHORTS)]

    figures = [("01_overview", overview(exposure, top, frozen)),
               ("02_detection_and_alarms", comparison(top))]
    for family in GROUPS:
        for rule in RULES:
            page = result_page(
                metrics, frozen, tests, family, rule, cohorts=COHORTS,
                selection_key="validation_selected", selection_label="2020–2021",
                titles=TITLES,
            )
            figures.append((f"{len(figures) + 1:02d}_{family}_{rule}", page))
    with PdfPages(output / "visual_report.pdf") as pdf:
        for name, figure in figures:
            pdf.savefig(figure)
            figure.savefig(output / f"{name}.png", dpi=160)
            plt.close(figure)

    chosen_fields = [*FIELDS, "F1_low", "F1_high"]
    for family, names in GROUPS.items():
        paired = results[results.Model.isin(names)].pivot(
            index=["Threshold_Method", "Model"], columns=["Cohort", "Feature_set"],
            values=chosen_fields,
        )
        paired.columns = ["_".join(x).replace(" ", "_") for x in paired.columns]
        paired.to_csv(output / f"{family}_side_by_side.csv")
    results.to_csv(output / "all_test_metrics.csv", index=False)
    top.to_csv(output / "top_results.csv", index=False)
    daily.to_csv(output / "daily_confusion_counts.csv", index=False)
    exposure.to_csv(output / "cohort_support.csv", index=False)
    for path in (manifest, run / "calibration_metrics.csv", run / "error_breakdowns.csv"):
        (output / path.name).write_bytes(path.read_bytes())
    write_json(output / "verification.json", verification | {
        "confusion_matrices_replayed_from_scores": checked,
        "bootstrap_unit": "observed date", "bootstrap_replicates": 2000,
    })
    files = sorted(output.iterdir())
    checksum = output / "SHA256SUMS"
    checksum.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
    with ZipFile(output / "visual_report_and_tables.zip", "w", ZIP_DEFLATED) as archive:
        for path in (*files, checksum):
            archive.write(path, path.name)
    print(f"Visual report complete. Replayed {checked} confusion matrices.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report(args.run, args.output)


if __name__ == "__main__":
    main()
