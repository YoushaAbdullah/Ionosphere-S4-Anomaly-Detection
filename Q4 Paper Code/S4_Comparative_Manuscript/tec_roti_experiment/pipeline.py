"""Run the matched Skibotn 2017-to-2023 TEC, ROTI and phase experiment."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import pandas as pd  # noqa: E402

from data import (  # noqa: E402
    ARCHIVE_2023, check_reference, read_json, sha256, write_json,
)
from evaluation import decisions, metadata  # noqa: E402
from external_validation import prepare  # noqa: E402
from run_2017_transfer import ARCHIVE_2017, forward_folds  # noqa: E402
from tec_roti_experiment.experiment import assess, develop  # noqa: E402
from tec_roti_experiment.signal_features import (  # noqa: E402
    LOCK, PHASE, add_signal_features, coverage,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.train, args.test, args.output)


def run(train, test, output):
    output = output.resolve()
    development, population, scorers = fit_development(train, output)
    score_assessment(test, output, development, population, scorers)


def fit_development(train, output):
    """Fit the shared models and persist 2017-only selections."""
    # 1. Verify the archived 2017 input and allocate a fresh run directory.
    if sha256(train) != ARCHIVE_2017:
        raise ValueError("2017 archive checksum differs from the protocol.")
    output.mkdir(parents=True, exist_ok=False)

    # 2. Reuse the original preparation, cutoff and five forward folds.
    original, population_2017 = prepare(
        train, extra_columns=(PHASE, LOCK)
    )
    development = original.loc[original["_DATE"].dt.year.eq(2017)].copy()
    del original
    check_reference(development)
    size = (
        len(development), int(development.LABEL.sum()),
        development["_DATE"].nunique(),
    )
    if size != (517778, 1007, 65):
        raise ValueError(f"Unexpected 2017 observations: {size}.")
    folds, fold_table = forward_folds(development)
    fold_table.to_csv(output / "time_folds.csv", index=False)

    # 3. Build causal TEC and phase features, keeping every original row.
    development = add_signal_features(development)
    coverage(development, 2017).to_csv(
        output / "development_coverage.csv", index=False,
    )

    # 4. Fit with 2017 only, then write and read back both frozen thresholds.
    scorers = develop(development, folds, output)
    return development, population_2017, scorers


def score_assessment(test, output, development, population_2017, scorers):
    """Read the source-model freeze, then assess the 2023 archive."""
    manifest = output / "freeze_before_evaluation.json"
    frozen_hash = sha256(manifest)
    frozen = read_json(manifest)
    print("2017 settings frozen. Opening 2023 archive.", flush=True)

    # 5. Refit on 2017 and score the identical previously evaluated 2023 rows.
    if sha256(test) != ARCHIVE_2023:
        raise ValueError("2023 archive checksum differs from the protocol.")
    external, population_2023 = prepare(
        test, extra_columns=(PHASE, LOCK)
    )
    if (len(external), int(external.LABEL.sum())) != (1938690, 924):
        raise ValueError("The 2023 assessment population has changed.")
    check_reference(external)
    external = add_signal_features(external)
    write_json(output / "populations.json", {
        "2017": population_2017, "2023": population_2023,
        "2017_calendar_rows": len(development),
        "2017_calendar_positives": int(development.LABEL.sum()),
        "freeze_sha256": frozen_hash,
    })
    coverage(external, 2023).to_csv(
        output / "external_coverage.csv", index=False,
    )
    metadata(external).to_csv(
        output / "assessment_rows.csv.gz",
        compression={"method": "gzip", "compresslevel": 1},
    )
    assess(development, external, scorers, frozen, output)

    # 6. Check the S4 reference and collate counts and diagnostic tables.
    reference, _ = decisions(
        external, {"Direct_S4_cutoff": external["Corrected_S4"].to_numpy()},
        {"Direct_S4_cutoff": {"Reference": frozen["reference"]}},
        "2023", "reference_only",
    )
    failed_control = reference[["FP", "FN"]].to_numpy().any()
    if failed_control or sha256(manifest) != frozen_hash:
        raise ValueError("The cutoff check or frozen protocol failed.")
    reference.to_csv(output / "reference_check.csv", index=False)
    for name in ("external_metrics", "external_error_breakdowns"):
        tables = [pd.read_csv(output / arm / f"{name}.csv") for arm in scorers]
        pd.concat(tables, ignore_index=True).to_csv(
            output / f"{name}.csv", index=False,
        )
    print(f"Completed and verified {output}", flush=True)


if __name__ == "__main__":
    main()
