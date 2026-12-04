"""Run matched S4 input comparisons with the specified cohort policy."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "S4_Comparative_Manuscript"
sys.path.insert(0, str(SHARED))
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import ARCHIVE_2019, ARCHIVE_2023, SUP, check_reference, read_json, sha256  # noqa: E402
from data import write_json  # noqa: E402
from evaluation import RULES, decisions, error_audit, metadata  # noqa: E402
from external_validation import prepare  # noqa: E402
from features import WITHOUT_S4  # noqa: E402
from imbalance_pipeline import Config, candidates, operating_points, row_hash  # noqa: E402
from occ_adapter import load_occ  # noqa: E402
from run_2017_transfer import ARCHIVE_2017, forward_folds  # noqa: E402
from tec_roti_experiment.experiment import supervised_scores  # noqa: E402
from tec_roti_experiment.signal_features import (  # noqa: E402
    LOCK, PHASE, ROTI, TEC, add_signal_features,
)
from splits import development_folds  # noqa: E402
from training import BASELINE  # noqa: E402

FIELDS = (*WITHOUT_S4, ROTI)
ARMS = {"without S4": FIELDS, "with S4": (*FIELDS, "Corrected_S4")}
NO_TEC_FIELDS = tuple(name for name in WITHOUT_S4 if name != TEC)
NO_TEC_ARMS = {"without S4": NO_TEC_FIELDS,
               "with S4": (*NO_TEC_FIELDS, "Corrected_S4")}
FULL_COHORT = "all original quality-screened observations; no TEC or ROTI"
OCC_MEMBERS = (
    "LOF|BASE", "OCSVM|BASE", "IFOREST|BASE", "IFOREST|PCA",
    "IFOREST|GA_K100",
)
COMBINATIONS = {
    "IFOREST_PCA_GA_pair": ("IFOREST|PCA", "IFOREST|GA_K100"),
    "OCC_base_trio": ("LOF|BASE", "OCSVM|BASE", "IFOREST|BASE"),
}


def complete_mask(frame):
    tec = frame[TEC].to_numpy()
    return np.isfinite(tec) & (tec >= 0) & np.isfinite(frame[ROTI])


def population_table(frame, cohort, *, full=False):
    """Count retained and excluded observations by label and calendar month."""
    work = pd.DataFrame({
        "month": frame["_DATE"].dt.strftime("%Y-%m"),
        "reference_label": frame["LABEL"],
        "complete": 1 if full else complete_mask(frame),
    })
    work["observations"] = 1
    measures = ["observations", "complete"]
    if not full:
        work["finite_tec"] = np.isfinite(frame[TEC]) & frame[TEC].ge(0)
        measures.insert(1, "finite_tec")
    table = pd.concat([
        work.groupby(["month", "reference_label"])[measures].sum().reset_index(),
        work.groupby("reference_label")[measures].sum().reset_index().assign(
            month="All"
        ),
    ], ignore_index=True)
    table.insert(0, "cohort", cohort)
    table["excluded"] = table["observations"] - table["complete"]
    table["retention"] = table["complete"] / table["observations"]
    return table


def score_arm(train, test, occ, columns, specs, stage, number):
    if train["_DATE"].max() >= test["_DATE"].min():
        raise ValueError("Training must precede scoring.")
    query = test.loc[:, list(columns)]
    model_scores = {
        spec["name"]: supervised_scores(train, query, spec, Config(), columns)
        for spec in specs
    }
    scores = occ["fit_score_stage"](
        train, test, stage, occ["SEED"] + 1000 * number, None,
        requested=set(OCC_MEMBERS),
    ).assign(**model_scores)
    for name, members in COMBINATIONS.items():
        scores[name] = scores.loc[:, list(members)].mean(axis=1)
    if not scores.index.equals(test.index):
        raise ValueError("Model scoring changed the paired row order.")
    return scores


def thresholds(y, scores):
    rules = {}
    for name, values in scores.items():
        cutoffs = operating_points(y, values.to_numpy(), Config())
        rules[name] = {
            rule: {"threshold": cutoffs[rule], "operator": ">="}
            for rule in RULES
        }
    return rules


def development_period(frame, year):
    """Recover the original date folds before applying the coverage filter."""
    if year == 2017:
        development = frame.loc[frame["_DATE"].dt.year.eq(year)]
        if (len(development), int(development["LABEL"].sum())) != (517778, 1007):
            raise ValueError("Unexpected 2017 input population.")
        folds, table = forward_folds(development)
        return development, None, folds, table

    earlier = frame["_DATE"].lt("2019-11-29")
    development, historical = frame.loc[earlier], frame.loc[~earlier]
    archived = read_json(SUP / "results/2019/frozen_selection.json")
    for part, key in ((development, "development"), (historical, "final")):
        if row_hash(part) != archived[f"{key}_identity_sha256"]:
            raise ValueError(f"Archived 2019 {key} observations changed.")
    folds, table = development_folds(development)
    return development, historical, folds, table


def run(archive, archive_2023, output, year=2017, *, no_tec_roti=False):
    arms = NO_TEC_ARMS if no_tec_roti else ARMS
    extras = () if no_tec_roti else (PHASE, LOCK)
    # 1. Verify input bytes and recover the fixed development date folds.
    hashes = {str(year): sha256(archive), "2023": sha256(archive_2023)}
    allowed = {ARCHIVE_2017} if year == 2017 else ARCHIVE_2019
    if hashes[str(year)] not in allowed or hashes["2023"] != ARCHIVE_2023:
        raise ValueError("Archive bytes differ from the verified inputs.")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frame, initial_development = prepare(archive, extra_columns=extras)
    check_reference(frame)
    development, historical, folds, fold_table = development_period(frame, year)
    fold_table.to_csv(output / "archived_date_folds.csv", index=False)

    # 2. Apply the specified cohort policy before fitting either arm.
    original_positives = int(development["LABEL"].sum())
    if not no_tec_roti:
        if historical is None:
            frame = development
        frame = add_signal_features(frame)
        development = frame.loc[development.index]
        if historical is not None:
            historical = frame.loc[historical.index]

    populations = [population_table(
        development, f"{year} development", full=no_tec_roti,
    )]
    populations[0].to_csv(output / f"{year}_coverage.csv", index=False)
    if not no_tec_roti:
        development = development.loc[complete_mask(development)]
    if historical is not None:
        populations.append(population_table(
            historical, "2019 later period", full=no_tec_roti,
        ))
        if not no_tec_roti:
            historical = historical.loc[complete_mask(historical)]
        historical = historical.copy()
        historical.index = -1 - historical.index
    if no_tec_roti and int(development["LABEL"].sum()) != original_positives:
        raise ValueError("The full cohort lost a development exceedance.")
    print(pd.concat(populations).query('month == "All"'), flush=True)
    del frame
    folds = [(a.intersection(development.index),
              b.intersection(development.index)) for a, b in folds]
    fold_counts = []
    for number, (a, b) in enumerate(folds, 1):
        if any(development.loc[ids, "LABEL"].nunique() != 2 for ids in (a, b)):
            raise ValueError(f"Complete-case fold {number} lost a class.")
        fold_counts.append({
            "fold": number, "train_rows": len(a), "validation_rows": len(b),
            "train_positives": int(development.loc[a, "LABEL"].sum()),
            "validation_positives": int(development.loc[b, "LABEL"].sum()),
        })
    pd.DataFrame(fold_counts).to_csv(output / "matched_folds.csv", index=False)

    # 3. Fit both arms on the paired development folds, using the same model settings.
    names = {"BRF_all_features", "Easy_depth2", "XGB_sqrt_weight"}
    specs = [spec for spec in candidates() if spec["name"] in names] + [BASELINE]
    frozen, contexts, dev_metrics = {}, {}, []
    for arm, columns in arms.items():
        folder = output / arm.replace(" ", "_")
        folder.mkdir()
        occ = load_occ(development, folder / "occ", include_s4=arm == "with S4")
        occ["PAPER_FEATURES"] = list(columns)
        contexts[arm] = occ
        parts = []
        for number, (train, val) in enumerate(folds, 1):
            print(f"{year} development: {arm}, fold {number}", flush=True)
            parts.append(score_arm(
                development.loc[train], development.loc[val], occ,
                columns, specs, f"fold{number}", number,
            ))
        oof = pd.concat(parts, verify_integrity=True)
        y = development.loc[oof.index, "LABEL"]
        frozen[arm] = thresholds(y, oof)
        table, _ = decisions(
            development.loc[oof.index],
            {name: values.to_numpy() for name, values in oof.items()},
            frozen[arm], f"{year} CV", arm,
        )
        dev_metrics.append(table)
        oof.assign(LABEL=y).to_csv(
            folder / "development_scores.csv.gz", compression="gzip",
        )

    # 4. Freeze both operating points before scoring 2023.
    path = output / "freeze_before_assessment.json"
    dev_table = pd.concat(dev_metrics, ignore_index=True)
    dev_table.to_csv(output / "development_metrics.csv", index=False)
    leaders = dev_table.loc[dev_table["Threshold_Method"].eq("CV_F1")]
    leaders = leaders.sort_values(
        ["F1", "Average_Precision", "Model"], ascending=[False, False, True],
    ).groupby("Feature_set", sort=False).head(1)
    write_json(path, {
        "features": arms, "thresholds": frozen, "supervised": specs,
        "occ_members": OCC_MEMBERS, "occ_ensembles": COMBINATIONS,
        "input_sha256": hashes, "reference": {"threshold": .20, "operator": ">="},
        f"{year}_selected": dict(zip(leaders["Feature_set"], leaders["Model"])),
        "cohort_policy": (FULL_COHORT if no_tec_roti else
                          "valid current TEC and finite same-satellite 5-minute ROTI"),
    })
    digest = sha256(path)
    frozen = read_json(path)["thresholds"]
    print("Both arms frozen. Opening the 2023 archive.", flush=True)
    external, initial_2023 = prepare(archive_2023, extra_columns=extras)
    check_reference(external)
    if len(external) != 1938690 or external["LABEL"].sum() != 924:
        raise ValueError("Unexpected 2023 input cohort.")
    if not no_tec_roti:
        external = add_signal_features(external)
    populations.append(population_table(
        external, "2023 archive", full=no_tec_roti,
    ))
    if not no_tec_roti:
        external = external.loc[complete_mask(external)]
    pd.concat(populations).to_csv(output / "cohort_retention.csv", index=False)

    # 5. Refit once per arm and verify matched decisions and subgroup totals.
    assess(output, development, external, contexts, specs, frozen, historical, arms)
    if sha256(path) != digest:
        raise ValueError("Frozen settings changed during assessment.")
    write_json(output / "verification.json", {
        f"{year}_archive": initial_development, "2023_archive": initial_2023,
        "freeze_sha256": digest, "fixed_folds": 5,
        "2023_complete": len(external),
        "historical_complete": len(historical) if historical is not None else 0,
        "same_observations_per_arm": True,
    })
    print("Matched numerical evaluation finished.", flush=True)


def assess(output, training, query, contexts, specs, frozen, historical, arms):
    cohorts = [("2023 archive", slice(0, len(query)))]
    if historical is not None:
        cohorts.append(("2019 later period", slice(len(query), None)))
        query = pd.concat([query, historical], verify_integrity=True)
    tables, breakdowns = [], []
    for label, cut in cohorts:
        metadata(query.iloc[cut]).to_csv(
            output / f"observations_{label[:4]}.csv.gz", compression="gzip",
        )
    for arm, columns in arms.items():
        print(f"Final refit and scoring: {arm}", flush=True)
        scores = score_arm(
            training, query, contexts[arm], columns, specs, "final", 6,
        )
        destination = output / arm.replace(" ", "_") / "assessment_scores.npz"
        np.savez(destination, row=scores.index.to_numpy(),
                 models=scores.columns.to_numpy(str), values=scores.to_numpy())
        with np.load(destination, allow_pickle=False) as replay:
            np.testing.assert_array_equal(replay["row"], query.index)
            saved = replay["values"]
            for label, cut in cohorts:
                table, groups = decisions(
                    query.iloc[cut],
                    dict(zip(replay["models"], saved[cut].T, strict=True)),
                    frozen[arm], label, arm, breakdown=True,
                )
                tables.append(table)
                breakdowns.append(groups)
    for label, cut in cohorts:
        part = query.iloc[cut]
        reference, _ = decisions(
            part, {"Direct_S4_cutoff": part["Corrected_S4"].to_numpy()},
            {"Direct_S4_cutoff": {
                "Reference": {"threshold": .20, "operator": ">="}
            }}, label, "reference only",
        )
        if reference[["FP", "FN"]].to_numpy().any():
            raise ValueError("The direct cutoff reference failed.")
        tables.append(reference)
    metrics = pd.concat(tables, ignore_index=True)
    errors = pd.concat(breakdowns, ignore_index=True)
    error_audit(metrics, errors)
    metrics.to_csv(output / "assessment_metrics.csv", index=False)
    errors.to_csv(output / "error_breakdowns.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive-2017", type=Path)
    source.add_argument("--archive-2019", type=Path)
    parser.add_argument("--archive-2023", type=Path, default=SHARED / "data/2023.zip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-tec-roti", action="store_true",
                        help="Exclude TEC and ROTI and keep the full quality-screened cohorts.")
    args = parser.parse_args()
    year = 2017 if args.archive_2017 else 2019
    run(args.archive_2017 or args.archive_2019, args.archive_2023, args.output, year,
        no_tec_roti=args.no_tec_roti,
    )


if __name__ == "__main__":
    main()
