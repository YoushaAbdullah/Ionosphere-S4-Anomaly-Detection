"""Fit on 2017 only and evaluate one feature arm against the 2023 archive."""

import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

from data import ARCHIVE_2023, ROOT, read_json, sha256, write_json  # noqa: E402
from evaluation import decisions, error_audit, metadata  # noqa: E402
from external_validation import prepare  # noqa: E402
from features import FEATURES, WITHOUT_S4  # noqa: E402
from occ_adapter import load_occ  # noqa: E402
from training import freeze_choices, refit_and_score  # noqa: E402

ARCHIVE_2017 = (
    "86d8ecba1b64b1658b326449abda710a1cb5343e11aff82b0bbb173ddb60ac8a"
)


def forward_folds(frame):
    dates = np.sort(frame["_DATE"].unique())
    folds, records = [], []
    for number, (td, vd) in enumerate(
        TimeSeriesSplit(n_splits=5).split(dates), 1
    ):
        training = frame.loc[frame["_DATE"].isin(dates[td])]
        validation = frame.loc[frame["_DATE"].isin(dates[vd])]
        if (
            training["_DATE"].max() >= validation["_DATE"].min()
            or training.LABEL.nunique() != 2
            or validation.LABEL.nunique() != 2
        ):
            raise ValueError(f"Invalid chronological fold {number}.")
        folds.append((training.index, validation.index))
        records.append(
            {
                "fold": number,
                "train_start": str(training["_DATE"].min()),
                "train_end": str(training["_DATE"].max()),
                "validation_start": str(validation["_DATE"].min()),
                "validation_end": str(validation["_DATE"].max()),
                "training_rows": len(training),
                "training_positives": int(training.LABEL.sum()),
                "normal_training_rows": int(training.LABEL.eq(0).sum()),
                "validation_rows": len(validation),
                "validation_anomalies": int(validation.LABEL.sum()),
            }
        )
    return folds, pd.DataFrame(records)


def settings_for(frozen):
    return frozen["occ"]["thresholds"] | frozen["supervised"]["thresholds"]


def export_assessment(frame, scores, settings, arm, output):
    if not scores.index.equals(frame.index) or set(scores) != set(settings):
        raise ValueError("Evaluation scores have misaligned keys.")
    y = frame.LABEL.to_numpy()
    np.testing.assert_array_equal(y, frame.Corrected_S4.to_numpy() >= 0.20)
    scores = scores.copy()
    scores["Direct_S4_cutoff"] = frame.Corrected_S4
    settings = {
        **settings,
        "Direct_S4_cutoff": {
            "Reference": {"threshold": 0.20, "operator": ">="},
        },
    }
    np.savez(
        output / "assessment_scores.npz",
        row_id=frame.index.to_numpy(),
        models=scores.columns.to_numpy(dtype=str),
        scores=scores.to_numpy(),
    )
    metadata(frame).to_csv(
        output / "assessment_rows.csv.gz",
        compression={"method": "gzip", "compresslevel": 1},
    )
    scored, errors = decisions(
        frame,
        {name: scores[name].to_numpy() for name in scores},
        settings,
        "2023",
        arm,
        breakdown=True,
    )
    scored.insert(0, "Training_year", 2017)
    control = scored.loc[scored.Model.eq("Direct_S4_cutoff")]
    if control.FP.iloc[0] or control.FN.iloc[0]:
        raise ValueError("The direct S4 reference check failed.")
    error_audit(scored, errors)
    scored.to_csv(output / "external_metrics.csv", index=False)
    errors.to_csv(output / "external_error_breakdowns.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, default=ROOT / "data/2023.zip")
    parser.add_argument(
        "--arm", choices=("without-s4", "with-s4"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.train) != ARCHIVE_2017:
        raise ValueError("The 2017 input checksum changed.")
    if sha256(args.test) != ARCHIVE_2023:
        raise ValueError("The 2023 input checksum changed.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    include_s4 = args.arm == "with-s4"
    features = tuple(FEATURES) if include_s4 else WITHOUT_S4
    arm = "with S4" if include_s4 else "without S4"

    # Prepare 2017 and keep the 65 observed dates from its calendar year.
    original, summary = prepare(args.train)
    calendar = original.loc[original["_DATE"].dt.year.eq(2017)]
    development = calendar.loc[:, [*features, "_DATE", "LABEL"]].copy()
    del original, calendar
    size = (
        len(development),
        int(development.LABEL.sum()),
        development["_DATE"].nunique(),
    )
    if size != (517778, 1007, 65):
        raise ValueError(
            f"The 2017 population differs from the audit: {size}."
        )
    folds, fold_table = forward_folds(development)
    fold_table.to_csv(output / "time_folds.csv", index=False)
    occ = load_occ(
        development,
        output / "occ",
        include_s4=include_s4,
        holdout_history=(
            "2017 development and previously evaluated 2023 archive"
        ),
    )
    occ["CV_FOLD_RECORDS"].extend(fold_table.to_dict("records"))
    classpath = occ["ensure_j48"]()

    # Select with 2017 out-of-fold scores, then read back the frozen choices.
    frozen = freeze_choices(
        development,
        folds,
        occ,
        classpath,
        output,
        features=features,
        include_baseline=not include_s4,
    )
    manifest = output / "freeze_before_evaluation.json"
    if json.loads(json.dumps(frozen)) != read_json(manifest):
        raise ValueError("The frozen choices did not round-trip.")
    frozen_hash = sha256(manifest)
    print(
        "2017 choices frozen. Opening archived 2023 observations.", flush=True
    )

    # Evaluate the full, checksum-pinned 2023 archive in both feature arms.
    external, external_summary = prepare(args.test)
    if (len(external), int(external.LABEL.sum())) != (1938690, 924):
        raise ValueError(
            "The 2023 evaluation population differs from the audited archive."
        )
    query = external.loc[:, [*features, "_DATE"]]
    scores = refit_and_score(
        development, query, occ, classpath, read_json(manifest)
    )
    export_assessment(external, scores, settings_for(frozen), arm, output)
    if sha256(manifest) != frozen_hash:
        raise ValueError("Frozen settings changed during external scoring.")
    write_json(
        output / "verification.json",
        {
            "status": "passed",
            "training_archive": summary,
            "training_calendar_rows": size[0],
            "training_positives": size[1],
            "training_dates": size[2],
            "assessment_archive": external_summary,
            "frozen_settings_sha256": frozen_hash,
        },
    )
    print("Completed", arm, output, flush=True)


if __name__ == "__main__":
    main()
