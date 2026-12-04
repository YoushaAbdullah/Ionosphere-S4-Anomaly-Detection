"""Verify saved assessment outputs and produce figures and paired contrasts."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ARM_LABELS = {
    "no_tec": "No TEC",
    "tec": "Current TEC",
    "tec_roti": "TEC + ROTI",
    "no_tec_phase": "Phase, no TEC",
    "tec_phase": "TEC + phase",
    "tec_phase_roti": "TEC + phase + ROTI",
}
MODEL_LABELS = {
    "Logistic_balanced": "Logistic regression",
    "XGB_sqrt_weight": "Weighted XGBoost",
    "BRF_sqrt_features": "Balanced Random Forest",
    "Easy_depth2": "EasyEnsemble",
    "IFOREST|BASE": "Isolation Forest",
}
COLORS = ["#8b9ab1", "#235f8e", "#148372", "#b45309", "#74488f", "#b03b54"]
CONTRASTS = (
    ("no_tec", "tec"),
    ("tec", "tec_roti"),
    ("no_tec", "no_tec_phase"),
    ("tec", "tec_phase"),
    ("tec_phase", "tec_phase_roti"),
    ("tec_roti", "tec_phase_roti"),
    ("no_tec_phase", "tec_phase"),
)


def f1(counts):
    _, fp, fn, tp = counts.T
    denominator = 2 * tp + fp + fn
    return np.divide(
        2 * tp, denominator, out=np.zeros_like(denominator, dtype=float),
        where=denominator > 0,
    )


def replay(run, frozen, external):
    """Recalculate every confusion matrix and aggregate by seven-day block."""
    rows = pd.read_csv(run / "assessment_rows.csv.gz", parse_dates=["_DATE"])
    days = (rows["_DATE"] - rows["_DATE"].min()).dt.days.to_numpy()
    _, weeks = np.unique(days // 7, return_inverse=True)
    blocks = {}
    for arm, settings in frozen["settings"].items():
        with np.load(run / arm / "assessment_scores.npz") as saved:
            np.testing.assert_array_equal(saved["row_id"], rows["row_id"])
            scores = dict(zip(saved["models"], saved["scores"].T, strict=True))
        for model, rules in settings.items():
            for rule, setting in rules.items():
                if setting["operator"] != ">=":
                    raise ValueError("Unexpected comparison operator.")
                called = scores[model] >= setting["threshold"]
                code = 2 * rows["LABEL"].to_numpy() + called
                by_week = np.bincount(
                    weeks * 4 + code, minlength=4 * (weeks.max() + 1)
                ).reshape(-1, 4)
                mask = (
                    external["Feature_set"].eq(arm)
                    & external["Model"].eq(model)
                    & external["Threshold_Method"].eq(rule)
                )
                np.testing.assert_array_equal(
                    by_week.sum(axis=0),
                    external.loc[mask, ["TN", "FP", "FN", "TP"]].to_numpy()
                    .ravel(),
                )
                blocks[arm, model, rule] = by_week
    return blocks


def contrast_table(blocks, seed):
    """Pair the same calendar blocks across feature arms."""
    n = len(next(iter(blocks.values())))
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=2000)
    results = []
    for before, after in CONTRASTS:
        for model in MODEL_LABELS:
            for rule in ("CV_F1", "CV_FPR_0.1pct"):
                a, b = blocks[before, model, rule], blocks[after, model, rule]
                delta = float(f1(b.sum(axis=0)) - f1(a.sum(axis=0)))
                interval = f1(weights @ b) - f1(weights @ a)
                low, high = np.quantile(interval, [.025, .975])
                results.append({
                    "Baseline": before, "Added_features_arm": after,
                    "Model": model, "Threshold_Method": rule,
                    "Delta_F1": delta, "95pct_block_interval_lower": low,
                    "95pct_block_interval_upper": high, "Nonempty_blocks": n,
                })
    return pd.DataFrame(results)


def format_axes(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dbe3ea", linewidth=.7)


def performance_figure(development, external):
    """Show development and cross-year F1 with consistent series colors."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), layout="constrained")
    x = np.arange(len(MODEL_LABELS))
    width = .13
    panels = (
        (development, "CV_F1", "2017 out-of-fold selection"),
        (external, "CV_F1", "2023 at the frozen F1 cutoff"),
        (external, "CV_FPR_0.1pct", "2023 at the frozen FPR cutoff"),
    )
    for axis, (table, rule, title) in zip(axes, panels, strict=True):
        values = table.loc[table["Threshold_Method"].eq(rule)].pivot(
            index="Model", columns="Feature_set", values="F1"
        )
        for i, (arm, label) in enumerate(ARM_LABELS.items()):
            axis.bar(
                x + (i - 2.5) * width, values.loc[list(MODEL_LABELS), arm],
                width=width, color=COLORS[i], label=label,
            )
        format_axes(axis)
        axis.set_xticks(x, MODEL_LABELS.values(), fontsize=9)
        axis.set_ylabel("Positive-class F1")
        axis.set_title(title, loc="left", fontweight="bold")
    axes[0].legend(ncol=3, frameon=False, loc="best")
    fig.suptitle("Does adding TEC, ROTI or phase improve S4 screening?",
                 fontsize=17, fontweight="bold")
    return fig


def diagnostics_figure(coverage, errors, winner):
    """Show unequal signal availability and monthly error burden."""
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(11, 8.5), layout="constrained"
    )
    names = ["TEC at TOW", "ROTI_5min", "Phase_sigma_valid",
             "Phase_sigma_5min_std"]
    x = np.arange(len(names))
    for i, ((year, label), group) in enumerate(
        coverage.groupby(["Year", "Reference_label"])
    ):
        values = group.set_index("Feature").loc[names, "Coverage"] * 100
        category = "S4 positives" if label else "Normal"
        top.bar(x + .19 * (i - 1.5), values, width=.18,
                label=f"{year} {category}", color=COLORS[i])
    top.set_xticks(x, ["Current TEC", "5-min ROTI", "Current phase σ",
                       "5-min phase variability"])
    top.set_ylabel("Available observations (%)")
    top.set_title("Feature coverage by reference class", loc="left",
                  fontweight="bold")
    top.set_ylim(0, 118)
    top.legend(ncol=4, frameon=False, loc="upper center", fontsize=9)
    format_axes(top)

    month = errors.loc[
        errors["Breakdown"].eq("month")
        & errors["Threshold_Method"].eq("CV_F1")
        & errors["Feature_set"].eq(winner["Feature_set"])
        & errors["Model"].eq(winner["Model"])
    ]
    x = np.arange(len(month))
    for field, label, position, color in (
        ("TP", "Detections", -.24, "#148372"),
        ("FN", "Misses", 0, "#b45309"),
        ("FP", "False positives", .24, "#b03b54"),
    ):
        bottom.bar(x + position, month[field], width=.24,
                   color=color, label=label)
    bottom.set_yscale("symlog", linthresh=10)
    bottom.set_xticks(x, month["Group"], rotation=45, ha="right", fontsize=8)
    bottom.set_ylabel("Observations (symmetric log scale)")
    name = MODEL_LABELS[winner["Model"]]
    arm = ARM_LABELS[winner["Feature_set"]]
    bottom.set_title(
        f"Monthly errors for the 2017-selected model\n{name} · {arm}",
        loc="left", fontweight="bold",
    )
    bottom.legend(ncol=3, frameon=False)
    format_axes(bottom)
    fig.suptitle("Where screening succeeds and fails", fontsize=17,
                 fontweight="bold")
    return fig


def confusion_figure(external, winner):
    """Compare alarm burdens at both frozen operating points."""
    selected = external.loc[
        external["Feature_set"].eq(winner["Feature_set"])
        & external["Model"].eq(winner["Model"])
    ].set_index("Threshold_Method")
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 5.1), layout="constrained",
    )
    titles = {
        "CV_F1": "Development F1 cutoff",
        "CV_FPR_0.1pct": "Development 0.1% FPR cutoff",
    }
    for axis, (rule, title) in zip(axes, titles.items(), strict=True):
        row = selected.loc[rule]
        matrix = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)
        share = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
        axis.set_xticks([0, 1], ["Normal", "Exceedance"])
        axis.set_yticks([0, 1], ["Normal", "Exceedance"])
        axis.set_xlabel("Model decision")
        axis.set_ylabel("Reference class")
        for r, c in np.ndindex(matrix.shape):
            axis.text(
                c, r, f"{matrix[r, c]:,}\n{share[r, c]:.2%}",
                ha="center", va="center", fontsize=13,
                color="white" if share[r, c] > .55 else "#172b4d",
            )
        axis.set_title(title)
    arm = ARM_LABELS[winner["Feature_set"]]
    name = MODEL_LABELS[winner["Model"]]
    fig.suptitle(
        "2023 confusion matrices for the 2017-selected model"
        f"\n{name} · {arm}",
        fontsize=16, fontweight="bold",
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--prior-transfer", type=Path,
        help="Optionally audit the prior 2017-to-2023 current-TEC benchmark.",
    )
    args = parser.parse_args()
    run = args.run
    frozen = json.loads((run / "freeze_before_evaluation.json").read_text())
    external = pd.read_csv(run / "external_metrics.csv")
    development = pd.read_csv(run / "development_metrics.csv")
    errors = pd.read_csv(run / "external_error_breakdowns.csv")
    coverage = pd.concat([
        pd.read_csv(run / f"{stage}_coverage.csv")
        for stage in ("development", "external")
    ], ignore_index=True)
    blocks = replay(run, frozen, external)
    contrast_table(blocks, frozen["config"]["seed"]).to_csv(
        run / "paired_feature_contrasts.csv", index=False
    )
    coverage.to_csv(run / "feature_coverage.csv", index=False)
    verification = {
        "replayed_threshold_results": len(blocks),
        "calendar_block_days": 7, "bootstrap_replicates": 2000,
        "python": platform.python_version(),
        "dependencies": {
            name: version(name) for name in (
                "numpy", "pandas", "scipy", "matplotlib", "scikit-learn",
                "imbalanced-learn", "xgboost-cpu",
            )
        },
    }
    (run / "verification.json").write_text(
        json.dumps(verification, indent=2) + "\n"
    )

    if args.prior_transfer is not None:
        audit_prior_transfer(run, args.prior_transfer, external)

    with PdfPages(run / "visual_results.pdf") as pdf:
        for figure, filename in (
            (performance_figure(development, external), "cross_year_f1.png"),
            (
                diagnostics_figure(
                    coverage, errors, frozen["primary_selection"]
                ),
                "coverage_and_errors.png",
            ),
            (
                confusion_figure(external, frozen["primary_selection"]),
                "confusion_matrices.png",
            ),
        ):
            figure.savefig(run / filename, dpi=220, facecolor="white")
            pdf.savefig(figure)
            plt.close(figure)

    manifest = run / "report_checksums.sha256"
    files = [
        path for path in sorted(run.iterdir())
        if path.suffix in {".csv", ".json", ".pdf", ".png"}
    ]
    with manifest.open("w", encoding="utf-8") as checksums:
        for path in files:
            with path.open("rb") as source:
                digest = file_digest(source, "sha256").hexdigest()
            checksums.write(f"{digest}  {path.name}\n")
    with ZipFile(run / "tec_roti_results.zip", "w", ZIP_DEFLATED) as package:
        for path in (*files, manifest):
            package.write(path, path.name)


def audit_prior_transfer(run, prior, external):
    """Match the earlier cohort and audit the unchanged supervised inputs."""
    previous = prior / "without-s4"
    pd.testing.assert_frame_equal(
        pd.read_csv(run / "assessment_rows.csv.gz"),
        pd.read_csv(previous / "assessment_rows.csv.gz"),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(run / "time_folds.csv"),
        pd.read_csv(previous / "time_folds.csv"),
    )
    models = [name for name in MODEL_LABELS if name != "IFOREST|BASE"]
    fold_columns = ["row_id", "LABEL", *models]
    fresh_oof = pd.read_csv(
        run / "tec/development_scores.csv.gz", usecols=fold_columns,
    )
    previous_oof = pd.read_csv(
        previous / "development_scores.csv.gz", usecols=fold_columns,
    )
    pd.testing.assert_frame_equal(
        fresh_oof[fold_columns], previous_oof[fold_columns], check_exact=True,
    )
    keys = ["Model", "Threshold_Method"]
    counts = ["TP", "FP", "FN", "TN"]
    retained = external.loc[
        external["Feature_set"].eq("tec")
        & ~external["Model"].eq("IFOREST|BASE"), keys + counts,
    ]
    archived = pd.read_csv(previous / "external_metrics.csv")
    matched = retained.merge(
        archived[keys + counts], on=keys, validate="one_to_one",
        suffixes=("_current", "_prior"),
    )
    if len(matched) != len(retained):
        raise ValueError("The prior run is missing a supervised baseline.")
    matched["All_counts_match"] = np.logical_and.reduce([
        matched[f"{key}_current"].eq(matched[f"{key}_prior"])
        for key in counts
    ])
    matched.to_csv(run / "prior_transfer_parity.csv", index=False)


if __name__ == "__main__":
    main()
