"""Read audited component scores and ensure both cohorts share identities."""

import numpy as np
import pandas as pd

from data import read_json, sha256

def load_development(base, *, verify_archive=True):
    """Verify checksums, five folds, labels and all out-of-fold score IDs."""
    if verify_archive:
        manifest_path = base / "report_checksums.sha256"
        manifest = {
            line.split(maxsplit=1)[1].strip(): line.split(maxsplit=1)[0]
            for line in manifest_path.read_text().splitlines()
        }
        for name in ("freeze_before_evaluation.json", "time_folds.csv",
                     "development_metrics.csv", "populations.json"):
            if sha256(base / name) != manifest[name]:
                raise ValueError(f"Changed source artifact: {name}")
    frozen = read_json(base / "freeze_before_evaluation.json")
    folds = pd.read_csv(base / "time_folds.csv")
    expected = folds.set_index("fold")[
        ["validation_rows", "validation_anomalies"]
    ].to_numpy()
    if folds["fold"].tolist() != list(range(1, 6)) or not (
        pd.to_datetime(folds["train_end"])
        < pd.to_datetime(folds["validation_start"])
    ).all():
        raise ValueError("Chronological fold contract failed.")
    scores = {}
    identity = None
    sources = {}
    for arm in frozen["settings"]:
        path = base / arm / "development_scores.csv.gz"
        table = pd.read_csv(path, index_col="row_id", float_precision="round_trip")
        ids = table[["Fold", "LABEL"]]
        if identity is None:
            identity = ids
        pd.testing.assert_frame_equal(identity, ids)
        np.testing.assert_array_equal(
            ids.groupby("Fold")["LABEL"].agg(["size", "sum"]).to_numpy(),
            expected,
        )
        if not ids.index.is_unique:
            raise ValueError("The development row IDs repeat.")
        for model in frozen["settings"][arm]:
            scores[arm, model] = table[model].to_numpy()
        sources[arm] = sha256(path)
    return identity, scores, frozen, sources


def load_assessment(base, with_s4):
    """Match the complete 2023 observation identities across source runs."""
    file_name = "assessment_rows.csv.gz"
    rows = pd.read_csv(base / file_name, index_col="row_id",
                       parse_dates=["_DATE"], float_precision="round_trip")
    reference = pd.read_csv(with_s4 / file_name, index_col="row_id",
                            parse_dates=["_DATE"], float_precision="round_trip")
    pd.testing.assert_frame_equal(rows, reference, check_exact=True)
    if len(rows) != 1938690 or rows["LABEL"].sum() != 924:
        raise ValueError("2023 archive size or positive count differs.")
    if not rows.index.is_unique:
        raise ValueError("Assessment row IDs repeat.")
    np.testing.assert_array_equal(rows["LABEL"], rows["Corrected_S4"] >= .20)
    return rows


def external_components(base, row_ids, members):
    """Read requested score columns without loading all arms simultaneously."""
    for arm in sorted({arm for arm, _ in members}):
        path = base / arm / "assessment_scores.npz"
        with np.load(path, allow_pickle=False) as source:
            np.testing.assert_array_equal(source["row_id"], row_ids)
            positions = dict(zip(source["models"], source["scores"].T,
                                 strict=True))
            for wanted_arm, model in members:
                if arm == wanted_arm:
                    yield (arm, model), positions[model].copy()
