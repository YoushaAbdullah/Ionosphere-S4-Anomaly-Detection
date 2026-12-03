"""Evaluate both archived and refitted arms and verify exported decisions."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from data import OCC, SUP, check_reference, sha256, write_json
from features import model_frame
from imbalance_pipeline import count_metrics, rank_metrics

RULES = ("CV_F1", "CV_FPR_0.1pct")
COUNTS = ("TN", "FP", "FN", "TP")
DISTANCES = [
    -np.inf,
    -0.10,
    -0.05,
    -0.02,
    -0.01,
    0.0,
    0.01,
    0.02,
    0.05,
    0.10,
    np.inf,
]
DISTANCE_LABELS = (
    "<-0.10",
    "[-0.10,-0.05)",
    "[-0.05,-0.02)",
    "[-0.02,-0.01)",
    "[-0.01,0)",
    "[0,0.01)",
    "[0.01,0.02)",
    "[0.02,0.05)",
    "[0.05,0.10)",
    ">=0.10",
)


def metadata(frame):
    result = frame[["_DATE", "Second", "PRN", "Corrected_S4", "LABEL"]].copy()
    result.index.name = "row_id"
    return result


def counts(y, prediction):
    tn, fp, fn, tp = map(int, np.bincount(2 * y + prediction, minlength=4))
    return count_metrics(tp, fp, fn, tn)


def grouped_errors(frame, y):
    months = frame["_DATE"].dt.to_period("M")
    periods = pd.period_range(months.min(), months.max(), freq="M")
    month_values, month_codes = (
        periods.astype(str),
        periods.get_indexer(months),
    )
    # Rounding removes binary representation noise at declared decimal edges.
    distance = np.round(frame["Corrected_S4"].to_numpy() - 0.20, 12)
    distance[(distance == 0) & (y == 0)] = np.nextafter(0.0, -np.inf)
    codes = pd.cut(distance, DISTANCES, labels=False, right=False)
    if not np.isfinite(codes).all():
        raise ValueError("Every observation must enter a distance group.")
    codes = codes.astype(int)
    np.testing.assert_array_equal(codes >= 5, y == 1)
    return (
        ("month", month_codes, month_values),
        ("signed_s4_distance", codes, DISTANCE_LABELS),
    )


def error_records(groups, y, predicted, identifiers):
    rows = []
    for name, codes, labels in groups:
        values = np.bincount(
            4 * codes + 2 * y + predicted, minlength=4 * len(labels)
        ).reshape(-1, 4)
        for label, (tn, fp, fn, tp) in zip(labels, values):
            normals, positives = tn + fp, tp + fn
            rows.append(
                {
                    **identifiers,
                    "Breakdown": name,
                    "Group": label,
                    "Observations": normals + positives,
                    "Reference_positives": positives,
                    "Reference_negatives": normals,
                    "TN": tn,
                    "FP": fp,
                    "FN": fn,
                    "TP": tp,
                    "FPR": fp / normals if normals else np.nan,
                    "Miss_rate": fn / positives if positives else np.nan,
                }
            )
    return rows


def decisions(frame, columns, settings, cohort, regime, *, breakdown=False):
    y = frame.LABEL.to_numpy(dtype="int8")
    groups = grouped_errors(frame, y) if breakdown else ()
    rows, errors = [], []
    for name, settings_for_model in settings.items():
        score = columns[name]
        if not np.isfinite(score).all():
            raise ValueError(f"Nonfinite scores from {name}.")
        ranking = rank_metrics(y, score)
        for rule, setting in settings_for_model.items():
            cutoff = setting["threshold"]
            if setting["operator"] not in (">", ">="):
                raise ValueError(f"Unsupported threshold operator for {name}.")
            predicted = (
                score > cutoff
                if setting["operator"] == ">"
                else score >= cutoff
            )
            metrics = counts(y, predicted)
            exact = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
            np.testing.assert_array_equal(exact, [metrics[k] for k in COUNTS])
            identifiers = {
                "Cohort": cohort,
                "Feature_set": regime,
                "Model": name,
                "Threshold_Method": rule,
            }
            rows.append({**identifiers, **setting, **metrics, **ranking})
            if rule in RULES:
                errors.extend(error_records(groups, y, predicted, identifiers))
    return pd.DataFrame(rows), pd.DataFrame(errors)


def archived_settings(table):
    result = {}
    for row in table.itertuples(index=False):
        result.setdefault(row.Model, {})[row.Threshold_Method] = {
            "threshold": row.threshold,
            "operator": row.operator,
        }
    return result


def replay_with_s4(external, archive):
    """Replay saved 2023 scores and compare all archived confusion counts."""
    source = archive / "scores"
    table = pd.read_csv(
        archive / "tables/external_2023_metrics_all_models.csv",
        float_precision="round_trip",
    )
    sample = pd.read_csv(
        source / "external_observation_metadata.csv.gz",
        usecols=["Run_Row_Index", "Corrected_S4", "LABEL"],
        float_precision="round_trip",
    )
    np.testing.assert_array_equal(sample.Run_Row_Index, external.index)
    np.testing.assert_array_equal(sample.Corrected_S4, external.Corrected_S4)
    np.testing.assert_array_equal(sample.LABEL, external.LABEL)
    sup = pd.read_csv(
        source / "supervised_2023_scores.csv.gz",
        index_col="Run_Row_Index",
        float_precision="round_trip",
    )
    np.testing.assert_array_equal(sup.index, external.index)
    with np.load(source / "occ_2023_scores.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["row_index"], external.index)
        matrix = saved["scores"]
        columns = {
            str(name): matrix[:, i] for i, name in enumerate(saved["columns"])
        }
    columns.update({name: sup[name].to_numpy() for name in sup})
    settings = archived_settings(table)
    rows, errors = decisions(
        external, columns, settings, "2023", "with S4", breakdown=True
    )
    combined = rows.merge(
        table,
        on=["Model", "Threshold_Method"],
        suffixes=("", "_archived"),
        validate="one_to_one",
    )
    if len(combined) != len(table) or len(rows) != len(table):
        raise ValueError(
            "The with-S4 replay does not cover the archived rows."
        )
    for key in (*COUNTS, "Precision", "Recall", "F1", "FPR"):
        np.testing.assert_allclose(
            combined[key],
            combined[key + "_archived"],
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        )
    forest = rows.loc[
        (rows.Model == "BRF_all_features") & (rows.Threshold_Method == "CV_F1")
    ].iloc[0]
    if (forest.TP, forest.FP, forest.FN) != (924, 11, 0):
        raise ValueError(
            "The archived 2023 forest headline failed verification."
        )
    return rows, errors


def error_audit(table, errors):
    keys = ["Cohort", "Feature_set", "Model", "Threshold_Method"]
    for _, group in errors.groupby("Breakdown"):
        totals = group.groupby(keys)[list(COUNTS)].sum().reset_index()
        audit = totals.merge(
            table[keys + list(COUNTS)],
            on=keys,
            suffixes=("", "_overall"),
            validate="one_to_one",
        )
        if len(audit) != len(totals):
            raise ValueError(
                "Some error breakdowns lack matching overall metrics."
            )
        for key in COUNTS:
            np.testing.assert_array_equal(audit[key], audit[key + "_overall"])


def run_evaluation(
    development,
    historical,
    external,
    occ,
    classpath,
    frozen,
    frozen_hash,
    archive,
    out,
    *,
    scorer,
):
    query = pd.concat([model_frame(historical), model_frame(external)])
    if not query.index.is_unique:
        raise ValueError("Evaluation row IDs collide.")
    scores = scorer(
        development, query.drop(columns="LABEL"), occ, classpath, frozen
    )
    if not scores.index.equals(query.index):
        raise ValueError(
            "Refitted predictions do not align with observations."
        )
    settings = frozen["occ"]["thresholds"] | frozen["supervised"]["thresholds"]
    if set(scores) != set(settings):
        raise ValueError("Missing or unexpected scores in the refitted arm.")
    results, errors = [], []
    for cohort, frame in (("2019", historical), ("2023", external)):
        reference = check_reference(frame)
        part = scores.loc[frame.index]
        # Keep one score vector per model and the frozen operators. These
        # reconstruct every predicted label without duplicating observations.
        if not part.index.equals(frame.index):
            raise ValueError("Score alignment changed.")
        meta = metadata(frame)
        meta.to_csv(
            out / f"observations_{cohort}.csv.gz",
            compression={"method": "gzip", "compresslevel": 1},
        )
        np.savez_compressed(
            out / f"without_s4_scores_{cohort}.npz",
            row_id=part.index.to_numpy(),
            models=part.columns.to_numpy(dtype=str),
            scores=part.to_numpy(),
        )
        rows, breakdown = decisions(
            frame,
            {name: part[name].to_numpy() for name in part},
            settings,
            cohort,
            "without S4",
            breakdown=cohort == "2023",
        )
        control, _ = decisions(
            frame,
            {"Direct_S4_cutoff": frame.Corrected_S4.to_numpy()},
            {
                "Direct_S4_cutoff": {
                    "Reference": {"threshold": 0.20, "operator": ">="}
                }
            },
            cohort,
            "reference check",
        )
        if (
            control.FP.iloc[0]
            or control.FN.iloc[0]
            or reference.sum() != control.TP.iloc[0]
        ):
            raise ValueError("Direct S4 comparison failed.")
        results.extend((rows, control))
        if not breakdown.empty:
            errors.append(breakdown)
    del part, scores, query

    historical_tables = [
        pd.read_csv(
            root / "results/2019/tables/final_test_metrics_all_models.csv"
        )
        for root in (OCC, SUP)
    ]
    results.append(
        pd.concat(historical_tables, ignore_index=True).assign(
            Cohort="2019", Feature_set="with S4"
        )
    )
    archived, breakdown = replay_with_s4(external, archive)
    results.append(archived)
    errors.append(breakdown)
    combined, breakdowns = pd.concat(results), pd.concat(errors)
    if len(combined) != 1098:
        raise ValueError(f"Incomplete result table: {len(combined)} rows.")
    error_models = breakdowns.groupby(
        ["Feature_set", "Model", "Threshold_Method"]
    ).size()
    if len(error_models) != 2 * (68 + 69) or not error_models.eq(23).all():
        raise ValueError("Incomplete 2023 monthly or distance groups.")
    error_audit(combined, breakdowns)
    combined.to_csv(out / "all_metrics.csv", index=False)
    breakdowns.to_csv(out / "2023_error_breakdowns.csv", index=False)
    if sha256(out / "freeze_before_evaluation.json") != frozen_hash:
        raise ValueError("Frozen thresholds changed during evaluation.")
    write_json(
        out / "verification.json",
        {
            "status": "passed",
            "metric_rows": len(combined),
            "without_s4_and_replayed_rows_verified": len(combined) - 272,
            "with_s4_historical_rows_from_github_archive": 272,
            "with_s4_external_replay_rows": len(archived),
            "error_breakdown_rows": len(breakdowns),
            "frozen_settings_sha256": frozen_hash,
        },
    )
