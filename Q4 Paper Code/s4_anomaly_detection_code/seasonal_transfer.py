"""Run the audited September–April Skibotn cross-year comparison."""

import argparse
import contextlib
import gc
import importlib.metadata
import io
import sys
import types
from pathlib import Path

from complete_case import (
    BASELINE, COMBINATIONS, Config, NO_TEC_ARMS, OCC_MEMBERS, ROOT,
    candidates, check_reference, decisions, error_audit, load_occ, metadata,
    read_json, sha256, thresholds, write_json,
)
from calibrate_2017 import MCC_NAMES, OCC_NAMES, add_ensembles, predict
from tec_roti_experiment.experiment import fit_supervised_model, predict_supervised

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

NOTEBOOK = (
    ROOT.parent / "OCC_Esemble_Anomaly_Detection"
    / "scintillation_anomaly_detection.ipynb"
)
MONTHS = (9, 10, 11, 12, 1, 2, 3, 4)
FIRST_SECOND = 8 * 3600
POPULATIONS = {
    "Fit": (3_768_948, 2_217, 578),
    "Validation": (2_384_629, 366, 217),
    "2022 test": (863_224, 94, 43),
    "2023 test": (1_277_972, 699, 99),
}


def read_season(archive, year, notebook):
    """Reuse the source quality filters and keep nominal-year seasonal rows."""
    files = types.ModuleType("google.colab.files")
    files.upload = lambda: {archive.name: archive.read_bytes()}
    colab = types.ModuleType("google.colab")
    colab.files = files
    sys.modules.update({"google.colab": colab, "google.colab.files": files})
    environment = {"__name__": "seasonal_preparation", "display": lambda *args: None}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            source = "".join(notebook["cells"][2]["source"])
            exec(compile(source, "source-loading-cell", "exec"), environment)
        except ValueError as error:
            if year != 2014 or str(error) != "Invalid calendar dates detected.":
                raise
            invalid = environment["df"].loc[environment["df"]["_DATE"].isna()]
            if len(invalid) != 11 or not invalid[["YYYY", "MM", "DD"]].eq(-1).all().all():
                raise
            # The recorded 2014 sentinel dates fail the original valid-date mask.
        if environment["failed_files"]:
            raise ValueError(f"Unreadable source files in {archive}.")
        source = "".join(notebook["cells"][5]["source"])
        exec(compile(source, "source-quality-cell", "exec"), environment)
    frame = environment["df_clean"]
    fields = [
        "_DATE", "Second", "PRN", "LABEL", "Azimuth",
        *[name for name in NO_TEC_ARMS["with S4"] if not name.startswith("Azimuth_")],
    ]
    dates = frame["_DATE"].dt
    mask = dates.year.eq(year) & dates.month.isin(MONTHS) & frame.Second.ge(FIRST_SECOND)
    if year == 2014:
        mask &= dates.month.ge(9)
    result = frame.loc[mask, fields].copy()
    angles = np.deg2rad(result.pop("Azimuth"))
    result["Azimuth_sin"], result["Azimuth_cos"] = np.sin(angles), np.cos(angles)
    result = result.sort_values(["_DATE", "Second", "PRN"], kind="stable")
    plt.close("all")
    del environment, frame
    gc.collect()
    return result


def load_period(name, years, archives, notebook, expected):
    """Match the original audit exactly for every observed date and hour."""
    frames = []
    for year in years:
        archive, checksum = archives[year]
        if sha256(archive) != checksum:
            raise ValueError(f"Unverified {year} archive.")
        print(f"Preparing {name}: {year}", flush=True)
        frame = read_season(archive, year, notebook)
        check_reference(frame)
        counts = (
            frame.groupby([frame["_DATE"].rename("date"),
                           (frame.Second // 3600).astype(int).rename("hour")])
            .LABEL.agg(observations="size", exceedances="sum").reset_index()
        )
        pd.testing.assert_frame_equal(
            counts, expected.loc[expected.date.dt.year.eq(year)].reset_index(drop=True)
        )
        if frame.duplicated(["_DATE", "Second", "PRN"]).any():
            raise ValueError(f"Duplicate eligible observation keys in {year}.")
        frames.append(frame)
    period = pd.concat(frames, ignore_index=True)
    count = (len(period), int(period.LABEL.sum()),
             period.loc[period.LABEL.eq(1), "_DATE"].nunique())
    if count != POPULATIONS[name]:
        raise ValueError(f"Changed {name} population: {count}")
    return period


def save_scores(path, scores):
    np.savez(path, row=scores.index.to_numpy(),
             models=scores.columns.to_numpy(str), values=scores.to_numpy())


def evaluate(frame, scores, rules, cohort, arm):
    if not scores.index.equals(frame.index) or set(scores) != set(rules):
        raise ValueError("Score identities differ from the frozen experiment.")
    return decisions(frame, scores, rules, cohort, arm, breakdown=True)


def fit_arm(train, validation, columns, arm, specs, folder):
    folder.mkdir()
    print(f"Fitting and scoring OCC validation, {arm}", flush=True)
    occ = load_occ(train, folder / "occ", include_s4=arm == "with S4",
                   capture_fits=True, holdout_history="Retrospective 2022 and 2023")
    occ["PAPER_FEATURES"] = list(columns)
    scores = occ["fit_score_stage"](
        train, validation, "validation", occ["SEED"] + 6000, None,
        requested=set(OCC_MEMBERS),
    )
    models = {}
    query = validation.loc[:, list(columns)]
    for spec in specs:
        name = spec["name"]
        print(f"Fitting and scoring {name} validation, {arm}", flush=True)
        model = fit_supervised_model(train, spec, Config(), list(columns))
        models[name] = model
        scores[name] = predict_supervised(model, query)
    scores = add_ensembles(scores)
    probe = validation.iloc[::max(1, len(validation) // 53)]
    np.testing.assert_allclose(
        predict(occ, models, probe, columns)[scores.columns],
        scores.loc[probe.index], rtol=1e-9, atol=1e-9,
    )
    save_scores(folder / "validation_scores.npz", scores)
    return (occ, models), scores


def run(audit, output):
    """Verify cohorts, fit and freeze on development, then score both tests."""
    software = {
        package: importlib.metadata.version(package) for package in
        ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost-cpu")
    }
    output.mkdir(parents=True, exist_ok=False)
    daily_path = audit / "date_hour.csv"
    inventory_path = audit / "archive_inventory.csv"
    expected = pd.read_csv(daily_path, parse_dates=["date"])
    expected = expected[expected.date.dt.month.isin(MONTHS) & expected.hour.ge(8)]
    inventory = pd.read_csv(inventory_path)
    archives = {item.year: (ROOT.parent / item.archive, item.sha256)
                for item in inventory.itertuples()}
    notebook = read_json(NOTEBOOK)

    # 1. Load the chronologically disjoint fit and validation populations.
    train = load_period("Fit", range(2014, 2020), archives, notebook, expected)
    validation = load_period("Validation", (2020, 2021), archives, notebook, expected)
    assert train["_DATE"].max() < validation["_DATE"].min()

    # 2. Fit the existing OCC and MCC candidates in both feature arms.
    specs = [s for s in candidates() if s["name"] in MCC_NAMES] + [BASELINE]
    settings, selections, resources, validation_tables = {}, {}, {}, []
    metadata(validation).to_csv(output / "observations_validation.csv.gz",
                               compression={"method": "gzip", "compresslevel": 1})
    for arm, columns in NO_TEC_ARMS.items():
        resources[arm], scores = fit_arm(
            train, validation, columns, arm, specs, output / arm.replace(" ", "_")
        )
        rules = thresholds(validation.LABEL, scores)
        settings[arm] = rules
        table, _ = evaluate(validation, scores, rules, "Validation", arm)
        validation_tables.append(table)
        rank = table[table.Threshold_Method.eq("CV_F1")].sort_values(
            ["F1", "Average_Precision", "Model"], ascending=[False, False, True],
        )
        selections[arm] = {
            family: rank.loc[rank.Model.isin(names), "Model"].iat[0]
            for family, names in (("OCC", OCC_NAMES), ("MCC", MCC_NAMES))
        }
        del scores

    # 3. Save thresholds and model selections before loading either test.
    manifest = output / "freeze_before_assessment.json"
    linked_sources = [Path(__file__), ROOT / "calibrate_2017.py",
                      ROOT / "complete_case.py", NOTEBOOK]
    write_json(manifest, {
        "features": {arm: list(columns) for arm, columns in NO_TEC_ARMS.items()},
        "window": {"months": MONTHS, "clock_seconds": [FIRST_SECOND, 86400]},
        "years": {"fit": list(range(2014, 2020)), "validation": [2020, 2021],
                  "separate_tests": [2022, 2023]},
        "thresholds": settings, "validation_selected": selections,
        "supervised": specs, "occ_members": OCC_MEMBERS, "occ_ensembles": COMBINATIONS,
        "population_expectations": POPULATIONS,
        "archive_sha256": {year: value[1] for year, value in archives.items()},
        "source_sha256": {p.name: sha256(p) for p in linked_sources},
        "audit_sha256": {p.name: sha256(p) for p in (daily_path, inventory_path)},
        "software": software,
        "reference": {"threshold": .20, "operator": ">="},
    })
    digest = sha256(manifest)
    pd.concat(validation_tables, ignore_index=True).to_csv(
        output / "calibration_metrics.csv", index=False,
    )
    print(f"Frozen validation selections: {selections}", flush=True)
    del validation_tables
    validation_end = validation["_DATE"].max()
    del validation
    gc.collect()

    # 4. Score each later year with the original fitted objects and frozen rules.
    tables, breakdowns = [], []
    for year in (2022, 2023):
        cohort = f"{year} test"
        frame = load_period(cohort, (year,), archives, notebook, expected)
        assert validation_end < frame["_DATE"].min()
        metadata(frame).to_csv(output / f"observations_{year}.csv.gz",
                               compression={"method": "gzip", "compresslevel": 1})
        for arm, columns in NO_TEC_ARMS.items():
            print(f"Scoring {cohort}, {arm}", flush=True)
            scores = predict(*resources[arm], frame, columns)
            path = output / arm.replace(" ", "_") / f"scores_{year}.npz"
            save_scores(path, scores)
            del scores
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["row"], frame.index)
                vectors = dict(zip(saved["models"], saved["values"].T, strict=True))
                table, errors = evaluate(
                    frame, pd.DataFrame(vectors, index=frame.index, copy=False),
                    settings[arm], cohort, arm,
                )
            tables.append(table)
            breakdowns.append(errors)
            del vectors
        control, _ = decisions(
            frame, {"Direct_S4_cutoff": frame.Corrected_S4.to_numpy()},
            {"Direct_S4_cutoff": {"Reference": {"threshold": .2, "operator": ">="}}},
            cohort, "reference only",
        )
        if control[["FP", "FN"]].to_numpy().any():
            raise ValueError("Direct reference cutoff failed.")
        tables.append(control)
        del frame

    # 5. Audit the freeze and preserve per-model metrics and error counts.
    metrics = pd.concat(tables, ignore_index=True)
    errors = pd.concat(breakdowns, ignore_index=True)
    error_audit(metrics, errors)
    if sha256(manifest) != digest or len(metrics) != 90:
        raise ValueError("Frozen settings or expected metric rows changed.")
    metrics.to_csv(output / "assessment_metrics.csv", index=False)
    errors.to_csv(output / "error_breakdowns.csv", index=False)
    write_json(output / "verification.json", {
        "frozen_sha256": digest, "metrics_rows": len(metrics),
        "daily_hourly_cohorts_matched_prior_audit": True,
        "test_rows_and_positives_verified": True,
        "month_and_cutoff_distance_counts_verified": True,
    })
    print("Both external assessments finished.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.audit.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
