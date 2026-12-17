"""Verify raw archive identities, paired test cohorts and frozen-decision replay."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/autumn-equinox-01"
INFO = ["date", "prn", "minute_after_11utc", "s4_proxy", "LABEL"]


def decision(score, setting):
    assert setting["operator"] in (">=", ">")
    threshold = setting["threshold"]
    return score >= threshold if setting["operator"] == ">=" else score > threshold


if __name__ == "__main__":
    sources = pd.read_csv(OUT / "inputs.csv")
    for row in sources.itertuples():
        path = ROOT / "data" / row.file
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == row.sha256
        assert path.stat().st_size == row.bytes
    tables = {arm: pd.read_csv(OUT/f"test_scores_{arm.replace(' ','_')}.csv.gz",
                              float_precision="round_trip")
              for arm in ("summary", "history", "proxy control")}
    settings = json.loads((OUT/"freeze.json").read_text())
    metrics = pd.read_csv(OUT/"test_metrics.csv", float_precision="round_trip")
    errors = pd.read_csv(OUT/"test_errors.csv")
    reference = tables["history"][INFO]
    assert pd.to_datetime(reference.date).dt.year.eq(2024).all()
    assert reference.date.nunique() == 14
    assert reference.minute_after_11utc.between(12, 178).all()
    assert not reference.duplicated(INFO[:3]).any()
    y = reference.LABEL.to_numpy(bool)
    assert (reference.s4_proxy.ge(.20) == y).all()
    for table in tables.values():
        pd.testing.assert_frame_equal(table[INFO], reference)
    for row in metrics.itertuples(index=False):
        if row.Feature_set == "reference":
            predicted = reference.s4_proxy.ge(.20)
        else:
            cut = settings[row.Feature_set]["cutoffs"][row.Model][row.Threshold_Method]
            assert np.isclose(cut["threshold"], row.threshold, rtol=1e-14, atol=0)
            predicted = decision(tables[row.Feature_set][row.Model], cut)
            sliced = errors[errors.arm.eq(row.Feature_set) & errors.model.eq(row.Model)
                            & errors.rule.eq(row.Threshold_Method)]
            for column in ("TP", "FP", "FN", "TN"):
                assert sliced.groupby("kind")[column].sum().eq(getattr(row,column)).all()
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0,1]).ravel()
        assert (tn, fp, fn, tp) == (row.TN, row.FP, row.FN, row.TP)
        np.testing.assert_allclose([row.Precision, row.Recall, row.F1, row.FPR, row.Accuracy],
                                   [tp / max(tp + fp, 1), tp / (tp + fn),
                                    2*tp / (2*tp + fp + fn), fp / (fp + tn),
                                    (tp+tn) / len(y)])
    # Paired date bootstrap for the within-model history ablation.
    _, groups = np.unique(reference.date, return_inverse=True)
    rng = np.random.default_rng(42)
    draws = rng.integers(14, size=(2000,14))
    f1 = {}
    for arm in ("summary", "history"):
        cut = settings[arm]["cutoffs"]["Weighted XGBoost"]["CV_F1"]
        alarm = decision(tables[arm]["Weighted XGBoost"].to_numpy(), cut)
        tp, fp, fn = [np.bincount(groups, flag, minlength=14)[draws].sum(axis=1)
                      for flag in (y & alarm, ~y & alarm, y & ~alarm)]
        den = 2*tp + fp + fn
        f1[arm] = np.divide(2*tp, den, out=np.zeros_like(tp), where=den>0)
    low, high = np.quantile(f1["history"]-f1["summary"], [.025, .975])
    audit = {"verified_downloads": len(sources), "verified_confusion_matrices": len(metrics),
             "test_rows_shared_across_arms": len(y), "test_positive_rows": int(y.sum()),
             "paired_xgb_history_f1_gain_95pct_date_interval": [low,high]}
    (OUT/"verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)
