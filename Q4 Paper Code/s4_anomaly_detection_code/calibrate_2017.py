"""Calibrate each fitted 2017 OCC and MCC model before 2023 assessment."""

import argparse
from pathlib import Path

from complete_case import (
    ARCHIVE_2017, ARCHIVE_2023, BASELINE, COMBINATIONS, Config, NO_TEC_ARMS,
    OCC_MEMBERS, SHARED, candidates, check_reference, decisions,
    development_period, error_audit, load_occ, metadata, prepare, read_json,
    sha256, write_json,
)
from complete_case import thresholds as calibrate_thresholds
from tec_roti_experiment.experiment import (
    fit_supervised_model, predict_supervised,
)

import numpy as np
import pandas as pd

OCC_NAMES = (*OCC_MEMBERS, *COMBINATIONS)
MCC_NAMES = ("XGB_sqrt_weight", "BRF_all_features", "Easy_depth2",
             "Logistic_balanced")
OLD_F1 = "Prior_pooled_F1_same_fit"


def add_ensembles(scores):
    for name, members in COMBINATIONS.items():
        scores[name] = scores.loc[:, list(members)].mean(axis=1)
    return scores


def predict(occ, models, frame, columns):
    query = frame.loc[:, list(columns)]
    members = {}
    transformed = None
    for name, fit in occ["CAPTURED_FITS"].items():
        model, algorithm, representation, imputer, scaler, center, scale = fit
        if transformed is None:
            transformed = scaler.transform(imputer.transform(query))
        represented = occ["transform_representation"](transformed, representation)
        scores = occ["score_batches"](model, represented, algorithm)
        members[name] = occ["normalize_scores"](scores, center, scale)
    members.update({name: predict_supervised(model, query)
                    for name, model in models.items()})
    return add_ensembles(pd.DataFrame(members, index=frame.index))


def chronological_split(development):
    """Allocate whole observed dates by largest remainder, then in date order."""
    dates = pd.Index(development["_DATE"].unique()).sort_values()
    raw = len(dates) * np.array([.70, .15, .15])
    sizes = np.floor(raw).astype(int)
    remaining = len(dates) - sizes.sum()
    sizes[np.argsort(-(raw - sizes), kind="stable")[:remaining]] += 1
    return tuple(
        development.loc[development["_DATE"].isin(block)]
        for block in np.split(dates.to_numpy(), np.cumsum(sizes)[:-1])
    )


def run(train_archive, test_archive, prior, output, *, matched_window=False):
    # 1. Reuse the date boundaries, reserving the last two validation blocks.
    if sha256(train_archive) != ARCHIVE_2017 or sha256(test_archive) != ARCHIVE_2023:
        raise ValueError("Unexpected archive bytes.")
    output.mkdir(parents=True, exist_ok=False)
    original, _ = prepare(train_archive)
    development, _, folds, dates = development_period(original, 2017)
    train_ids, first_calibration = folds[-2]
    calibration_ids = first_calibration.append(folds[-1][1])
    train, calibration = development.loc[train_ids], development.loc[calibration_ids]
    heldout = None
    if matched_window:
        train, calibration, heldout = chronological_split(development)
        if (calibration["_DATE"].max() >= heldout["_DATE"].min()
                or sum(map(len, (train, calibration, heldout))) != len(development)):
            raise ValueError("The three observed-date partitions are invalid.")
    check_reference(train)
    check_reference(calibration)
    if not train.index.intersection(calibration.index).empty or (
        train["_DATE"].max() >= calibration["_DATE"].min()
    ):
        raise ValueError("Fit and calibration periods overlap.")
    prior_manifest = read_json(prior / "freeze_before_assessment.json")
    features = {arm: list(cols) for arm, cols in NO_TEC_ARMS.items()}
    if (
        prior_manifest["features"] != features
        or prior_manifest["input_sha256"].get("2017") != ARCHIVE_2017
    ):
        raise ValueError("The prior comparator must match the 2017 predictors and input.")
    specs = [item for item in candidates() if item["name"] in MCC_NAMES]
    specs.append(BASELINE)
    dates.to_csv(output / "original_folds.csv", index=False)
    populations = {}
    parts = [("fit", train), ("calibration", calibration)]
    if heldout is not None:
        parts.append(("2017 test", heldout))
    for name, frame in parts:
        populations[name] = {
            "start": str(frame["_DATE"].min().date()),
            "end": str(frame["_DATE"].max().date()),
            "rows": len(frame), "positives": int(frame.LABEL.sum()),
            "observed_dates": int(frame["_DATE"].nunique()),
        }

    # 2. Fit once per arm and choose thresholds using calibration labels only.
    resources, frozen, cal_tables, selections = {}, {}, [], {}
    for arm, columns in NO_TEC_ARMS.items():
        folder = output / arm.replace(" ", "_")
        folder.mkdir()
        print(f"Fitting and calibrating {arm}", flush=True)
        occ = load_occ(train, folder / "occ", include_s4=arm == "with S4",
                       capture_fits=True)
        occ["PAPER_FEATURES"] = list(columns)
        occ_scores = occ["fit_score_stage"](
            train, calibration, "calibration", occ["SEED"] + 6000, None,
            requested=set(OCC_MEMBERS),
        )
        models = {
            spec["name"]: fit_supervised_model(train, spec, Config(), list(columns))
            for spec in specs
        }
        query = calibration.loc[:, list(columns)]
        scores = add_ensembles(occ_scores.assign(**{
            name: predict_supervised(model, query) for name, model in models.items()
        }))
        # Verify the captured fitted objects give the same scores on a probe.
        probe = calibration.iloc[::max(1, len(calibration) // 53)]
        np.testing.assert_allclose(
            predict(occ, models, probe, columns)[scores.columns],
            scores.loc[probe.index], rtol=1e-9, atol=1e-9,
        )
        frozen[arm] = calibrate_thresholds(calibration.LABEL, scores)
        for name, rules in frozen[arm].items():
            rules[OLD_F1] = prior_manifest["thresholds"][arm][name]["CV_F1"]
        choices = {name: score.to_numpy() for name, score in scores.items()}
        table, _ = decisions(calibration, choices, frozen[arm],
                             "2017 calibration", arm)
        cal_tables.append(table)
        ranking = table.loc[table.Threshold_Method.eq("CV_F1")].sort_values(
            ["F1", "Average_Precision", "Model"], ascending=[False, False, True],
        )
        selections[arm] = {
            group: ranking.loc[ranking.Model.isin(names), "Model"].iat[0]
            for group, names in (("OCC", OCC_NAMES), ("MCC", MCC_NAMES))
        }
        np.savez(folder / "calibration_scores.npz", row=scores.index.to_numpy(),
                 models=scores.columns.to_numpy(str), values=scores.to_numpy())
        resources[arm] = (occ, models)

    manifest = output / "freeze_before_assessment.json"
    write_json(manifest, {
        "features": features, "populations": populations,
        "thresholds": frozen, "2017_selected": selections, "supervised": specs,
        "occ_members": OCC_MEMBERS, "occ_ensembles": COMBINATIONS,
        "train_archive_sha256": ARCHIVE_2017, "test_archive_sha256": ARCHIVE_2023,
        "reference": {"threshold": .20, "operator": ">="},
        "prior_threshold_sha256": sha256(prior / "freeze_before_assessment.json"),
    })
    digest = sha256(manifest)
    pd.concat(cal_tables, ignore_index=True).to_csv(
        output / "calibration_metrics.csv", index=False,
    )

    if matched_window:
        assess_matched(output, resources, heldout, test_archive, manifest, digest)
        return

    # 3. Open the 2023 archive and score using the very same fitted objects.
    print("All models and cutoffs frozen. Opening 2023.", flush=True)
    test, _ = prepare(test_archive)
    check_reference(test)
    if (len(test), int(test.LABEL.sum())) != (1938690, 924):
        raise ValueError("The frozen test cohort changed.")
    metadata(test).to_csv(output / "observations_2023.csv.gz", compression="gzip")
    tables, breakdowns = [], []
    frozen = read_json(manifest)["thresholds"]
    for arm, columns in NO_TEC_ARMS.items():
        print(f"Assessing {arm}", flush=True)
        scores = predict(*resources[arm], test, columns)
        path = output / arm.replace(" ", "_") / "assessment_scores.npz"
        np.savez(path, row=scores.index.to_numpy(), models=scores.columns.to_numpy(str),
                 values=scores.to_numpy())
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["row"], test.index)
            vectors = dict(zip(saved["models"], saved["values"].T, strict=True))
            table, groups = decisions(test, vectors, frozen[arm], "2023 archive",
                                      arm, breakdown=True)
        tables.append(table)
        breakdowns.append(groups)
    direct, _ = decisions(
        test, {"Direct_S4_cutoff": test.Corrected_S4.to_numpy()},
        {"Direct_S4_cutoff": {"Reference": {"threshold": .2, "operator": ">="}}},
        "2023 archive", "reference only",
    )
    if direct[["FP", "FN"]].to_numpy().any() or sha256(manifest) != digest:
        raise ValueError("Reference or frozen settings verification failed.")
    metrics = pd.concat([*tables, direct], ignore_index=True)
    errors = pd.concat(breakdowns, ignore_index=True)
    error_audit(metrics, errors)
    metrics.to_csv(output / "assessment_metrics.csv", index=False)
    errors.to_csv(output / "error_breakdowns.csv", index=False)
    write_json(output / "verification.json", {
        "freeze_sha256": digest, "test_rows": len(test),
        "test_positives": int(test.LABEL.sum()), "models_per_arm": len(OCC_NAMES)
        + len(MCC_NAMES), "same_fits_for_calibration_and_assessment": True,
    })
    print("All calibrated assessments finished.", flush=True)


def assess_matched(output, resources, heldout, archive, manifest, digest):
    """Assess both calendar-matched windows after freezing every setting."""
    print("Cutoffs frozen. Opening the 2023 archive.", flush=True)
    full, _ = prepare(archive)
    if (len(full), int(full.LABEL.sum())) != (1938690, 924):
        raise ValueError("The source 2023 population changed.")
    start = heldout["_DATE"].min().replace(year=2023)
    end = heldout["_DATE"].max().replace(year=2023)
    external = full.loc[full["_DATE"].between(start, end)].copy()
    del full
    if external.empty:
        raise ValueError("The matching 2023 calendar window has no data.")
    frozen = read_json(manifest)["thresholds"]
    cohorts = {"2017 test": heldout, "2023 test": external}
    tables, breakdowns, populations = [], [], []
    for cohort, frame in cohorts.items():
        year = cohort[:4]
        check_reference(frame)
        populations.append({
            "cohort": cohort, "start": str(frame["_DATE"].min().date()),
            "end": str(frame["_DATE"].max().date()),
            "observed_dates": int(frame["_DATE"].nunique()),
            "rows": len(frame), "positives": int(frame.LABEL.sum()),
        })
        metadata(frame).to_csv(output / f"observations_{year}.csv.gz",
                               compression="gzip")
        for arm, columns in NO_TEC_ARMS.items():
            print(f"Scoring {cohort}, {arm}", flush=True)
            scores = predict(*resources[arm], frame, columns)
            path = output / arm.replace(" ", "_") / f"scores_{year}.npz"
            np.savez(path, row=scores.index.to_numpy(),
                     models=scores.columns.to_numpy(str), values=scores.to_numpy())
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["row"], frame.index)
                vectors = dict(zip(saved["models"], saved["values"].T, strict=True))
                table, errors = decisions(frame, vectors, frozen[arm], cohort,
                                          arm, breakdown=True)
            tables.append(table)
            breakdowns.append(errors)
        direct, _ = decisions(
            frame, {"Direct_S4_cutoff": frame.Corrected_S4.to_numpy()},
            {"Direct_S4_cutoff": {"Reference": {"threshold": .2, "operator": ">="}}},
            cohort, "reference only",
        )
        if direct[["FP", "FN"]].to_numpy().any():
            raise ValueError("Direct cutoff reference check failed.")
        tables.append(direct)
    if sha256(manifest) != digest:
        raise ValueError("The frozen threshold manifest changed.")
    metrics = pd.concat(tables, ignore_index=True)
    errors = pd.concat(breakdowns, ignore_index=True)
    error_audit(metrics, errors)
    metrics.to_csv(output / "assessment_metrics.csv", index=False)
    errors.to_csv(output / "error_breakdowns.csv", index=False)
    pd.DataFrame(populations).to_csv(output / "test_populations.csv", index=False)
    write_json(output / "verification.json", {
        "freeze_sha256": digest, "same_fits_for_both_years": True,
        "2023_requested_window": [str(start.date()), str(end.date())],
    })
    print("Matched-window assessments finished.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, default=SHARED / "data/2023.zip")
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matched-window", action="store_true")
    args = parser.parse_args()
    run(args.train, args.test, args.prior, args.output,
        matched_window=args.matched_window)


if __name__ == "__main__":
    main()
