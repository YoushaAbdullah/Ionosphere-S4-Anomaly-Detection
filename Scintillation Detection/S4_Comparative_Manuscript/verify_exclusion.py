"""Recompute final exclusion decisions after reloading saved score files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from data import read_json, sha256
from evaluation import COUNTS, error_audit
from features import WITHOUT_S4


def verify(output):
    verified = read_json(output / "verification.json")
    manifest = output / "freeze_before_evaluation.json"
    if sha256(manifest) != verified["frozen_settings_sha256"]:
        raise ValueError("The saved freeze checksum changed.")
    frozen = read_json(manifest)
    if tuple(frozen["features"]) != WITHOUT_S4:
        raise ValueError("The saved predictor allowlist was changed.")
    table = pd.read_csv(
        output / "all_metrics.csv",
        dtype={"Cohort": str},
        float_precision="round_trip",
    )
    if len(table) != verified["metric_rows"]:
        raise ValueError("Saved metric row count changed.")
    new = table.loc[table.Feature_set == "without S4"]
    tested = 0
    for cohort, metrics in new.groupby("Cohort"):
        meta = pd.read_csv(
            output / f"observations_{cohort}.csv.gz",
            float_precision="round_trip",
        )
        np.testing.assert_array_equal(meta.LABEL, meta.Corrected_S4 >= 0.20)
        with np.load(
            output / f"without_s4_scores_{cohort}.npz", allow_pickle=False
        ) as file:
            np.testing.assert_array_equal(meta.row_id, file["row_id"])
            scores = file["scores"]
            columns = dict(zip(file["models"], range(scores.shape[1])))
        for row in metrics.itertuples(index=False):
            values = scores[:, columns[row.Model]]
            call = (
                values > row.threshold
                if row.operator == ">"
                else (values >= row.threshold)
            )
            counts = confusion_matrix(meta.LABEL, call, labels=[0, 1]).ravel()
            np.testing.assert_array_equal(
                counts, [getattr(row, k) for k in COUNTS]
            )
            tested += 1
        del scores
    error_audit(
        table,
        pd.read_csv(
            output / "2023_error_breakdowns.csv", dtype={"Cohort": str}
        ),
    )
    print(
        f"Verified {tested} exclusion rows from saved scores "
        "and checked all error totals."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
