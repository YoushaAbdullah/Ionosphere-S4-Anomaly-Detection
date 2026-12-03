"""Run the Skibotn corrected-S4 exclusion study in chronological order."""

import argparse
import json
import os
from pathlib import Path

# Bound numerical library threading before importing the estimators.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from data import (  # noqa: E402
    OCC,
    ROOT,
    open_external,
    prepare_2019,
    read_json,
    sha256,
    verify_inputs,
    write_json,
)
from features import FEATURE_ORIGINS, model_frame  # noqa: E402
from occ_adapter import load_occ  # noqa: E402
from splits import development_folds  # noqa: E402
from training import freeze_choices, refit_and_score  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-2019", type=Path, default=OCC / "data/2019.zip"
    )
    parser.add_argument(
        "--archive-2023", type=Path, default=ROOT / "data/2023.zip"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--published-2023", type=Path, default=ROOT / "runs/external-2023-01"
    )
    parser.add_argument(
        "--continue-from-freeze",
        action="store_true",
        help="Resume a saved development freeze before assessment begins.",
    )
    args = parser.parse_args()

    # 1. Verify the archive bytes and create a new run directory.
    identities = verify_inputs(args.archive_2019, args.archive_2023)
    out = args.output.resolve()
    resume = args.continue_from_freeze
    manifest = out / "freeze_before_evaluation.json"
    if resume:
        if (out / "populations.json").exists():
            raise ValueError("Assessment already opened. Use a new run.")
        if read_json(out / "input_checksums.json") != identities:
            raise ValueError("Saved development used different archive bytes.")
        frozen = read_json(manifest)
        if frozen["occ"] != read_json(out / "occ/frozen_selection.json"):
            raise ValueError(
                "The combined and OCC development freezes disagree."
            )
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "input_checksums.json", identities)

    # 2. Prepare the inherited S4 reference and recover the archived folds.
    development, historical, population_2019 = prepare_2019(args.archive_2019)
    folds, fold_table = development_folds(development)
    fold_path = out / "time_folds.csv"
    if resume and fold_path.read_text() != fold_table.to_csv(index=False):
        raise ValueError("The saved development folds changed.")
    if not resume:
        fold_table.to_csv(fold_path, index=False)

    # 3. Remove the target-derived amplitude fields before building any model.
    train = model_frame(development)
    del development
    if resume:
        if read_json(out / "feature_lineage.json") != FEATURE_ORIGINS:
            raise ValueError("The feature lineage changed since development.")
    else:
        write_json(out / "feature_lineage.json", FEATURE_ORIGINS)
    occ = load_occ(train, out / ("occ_refit" if resume else "occ"))
    occ["CV_FOLD_RECORDS"].extend(fold_table.to_dict("records"))
    classpath = occ["ensure_j48"]()

    # 4. Score the five forward folds and freeze configurations and thresholds.
    if not resume:
        frozen = freeze_choices(train, folds, occ, classpath, out)
        if json.loads(json.dumps(frozen)) != read_json(manifest):
            raise ValueError("The frozen settings did not round-trip.")
    print("Frozen settings verified before opening evaluation.", flush=True)
    frozen_hash = sha256(manifest)

    # 5. Refit on 2019 development and score the historical and external sets.
    from evaluation import run_evaluation

    external, population_2023 = open_external(args.archive_2023, historical)
    write_json(
        out / "populations.json",
        {"2019": population_2019, "2023": population_2023},
    )
    run_evaluation(
        train,
        historical,
        external,
        occ,
        classpath,
        read_json(manifest),
        frozen_hash,
        args.published_2023,
        out,
        scorer=refit_and_score,
    )

    # 6. Build the tables and figures only from the saved, verified scores.
    from reporting import build_report

    build_report(out)
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
