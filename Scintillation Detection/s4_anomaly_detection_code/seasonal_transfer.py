"""Run the audited September–April Skibotn cross-year comparison."""

import argparse
import gc
import importlib.metadata
from pathlib import Path

from model_scoring import (
    COMBINATIONS, MCC_NAMES, NO_TEC_ARMS, OCC_MEMBERS, OCC_NAMES, ROOT, SHARED,
    add_ensembles, predict, thresholds,
)
from seasonal_inputs import (
    FIRST_SECOND, MONTHS, NOTEBOOK, POPULATIONS, load_audit, load_period,
)
from data import sha256, write_json
from evaluation import decisions, error_audit, metadata
from imbalance_pipeline import Config, candidates
from occ_adapter import load_occ
from tec_roti_experiment.experiment import fit_supervised_model, predict_supervised
from training import BASELINE

import numpy as np
import pandas as pd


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
    archives, notebook, expected, audit_hashes = load_audit(audit)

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
    linked_sources = [
        Path(__file__), ROOT / "seasonal_inputs.py", ROOT / "model_scoring.py",
        SHARED / "occ_adapter.py", SHARED / "tec_roti_experiment/experiment.py",
        SHARED / "evaluation.py", NOTEBOOK,
    ]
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
        "audit_sha256": audit_hashes,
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
