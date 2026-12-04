"""Fit fixed learners, freeze operating points, and score matched cohorts."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import write_json
from evaluation import RULES, decisions, error_audit
from imbalance_pipeline import (
    Config, build_model, candidates, operating_points,
)
from occ_adapter import load_occ
from tec_roti_experiment.signal_features import ARMS
from training import BASELINE

SUPERVISED = [BASELINE] + [
    spec for spec in candidates() if spec["name"] in {
        "XGB_sqrt_weight", "BRF_sqrt_features", "Easy_depth2"
    }
]
OCC_MODEL = "IFOREST|BASE"
BLOCK = 100_000


def fit_supervised_model(training, spec, config, columns):
    """Fit on all labeled training rows."""
    y = training["LABEL"].to_numpy()
    if spec == BASELINE:
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=500, random_state=config.seed
            ),
        )
    else:
        model = build_model(spec, y, config)
    return model.fit(training.loc[:, columns], y)


def predict_supervised(model, query):
    """Predict in batches to keep scoring memory bounded."""
    scores = np.empty(len(query))
    for start in range(0, len(query), BLOCK):
        stop = min(start + BLOCK, len(query))
        scores[start:stop] = model.predict_proba(query.iloc[start:stop])[:, 1]
    return scores


def supervised_scores(training, query, spec, config, columns):
    model = fit_supervised_model(training, spec, config, columns)
    scores = predict_supervised(model, query)
    print(f"  Scored {spec['name']} on {len(query):,} rows", flush=True)
    return scores


def arm_scorer(development, output, columns):
    """Reuse the archived normal-only model with its all-predictor arm."""
    occ = load_occ(development, output / "occ")
    occ["PAPER_FEATURES"] = list(columns)
    config = Config()

    def score(training, evaluation, stage, number):
        if training["_DATE"].max() >= evaluation["_DATE"].min():
            raise ValueError("Training and scoring dates overlap.")
        query = evaluation.loc[:, list(columns)]
        scores = {
            spec["name"]: supervised_scores(
                training, query, spec, config, list(columns)
            )
            for spec in SUPERVISED
        }
        scores[OCC_MODEL] = occ["fit_score_stage"](
            training, evaluation, stage, occ["SEED"] + 1000 * number,
            None, requested={OCC_MODEL},
        )[OCC_MODEL].to_numpy()
        if not all(np.isfinite(values).all() for values in scores.values()):
            raise ValueError("The model returned nonfinite scores.")
        return pd.DataFrame(scores, index=evaluation.index)

    return score


def develop(development, folds, output):
    """Write the out-of-fold results and select by pooled positive F1."""
    score_functions, settings, tables = {}, {}, []
    for arm, columns in ARMS.items():
        print(f"2017 development: {arm}", flush=True)
        folder = output / arm
        folder.mkdir()
        score = arm_scorer(development, folder, columns)
        score_functions[arm] = score
        parts = []
        for number, (train_ids, validation_ids) in enumerate(folds, 1):
            print(f"  Fold {number}", flush=True)
            part = score(
                development.loc[train_ids], development.loc[validation_ids],
                f"fold{number}", number,
            )
            parts.append(part.assign(Fold=number))
        oof = pd.concat(parts, verify_integrity=True)
        frame = development.loc[oof.index]
        y = frame["LABEL"].to_numpy()
        names = oof.columns.drop("Fold")
        oof.assign(LABEL=y).to_csv(
            folder / "development_scores.csv.gz", index_label="row_id",
            compression={"method": "gzip", "compresslevel": 1},
        )
        settings[arm] = {}
        for name in names:
            thresholds = operating_points(y, oof[name].to_numpy(), Config())
            settings[arm][name] = {
                rule: {"threshold": thresholds[rule], "operator": ">="}
                for rule in RULES
            }
        metrics, _ = decisions(
            frame, {name: oof[name].to_numpy() for name in names},
            settings[arm], "2017_OOF", arm,
        )
        tables.append(metrics)
    development_metrics = pd.concat(tables, ignore_index=True)
    development_metrics.to_csv(output / "development_metrics.csv", index=False)
    ranking = development_metrics.loc[
        development_metrics["Threshold_Method"].eq("CV_F1")
    ].sort_values(
        ["F1", "Average_Precision", "FPR", "Feature_set", "Model"],
        ascending=[False, False, True, True, True],
    )
    ranking.to_csv(output / "development_ranking.csv", index=False)
    winner = ranking.iloc[0][["Feature_set", "Model"]].to_dict()
    manifest = {
        "arms": ARMS, "settings": settings, "primary_selection": winner,
        "supervised_specs": SUPERVISED, "config": vars(Config()),
        "one_class": OCC_MODEL, "selection": "2017 pooled out-of-fold F1",
        "reference": {"threshold": .20, "operator": ">="},
    }
    write_json(output / "freeze_before_evaluation.json", manifest)
    return score_functions


def assess(development, external, scorers, frozen, output):
    """Apply both frozen operating points on the same assessment rows."""
    for arm, score in scorers.items():
        print(f"2023 evaluation: {arm}", flush=True)
        scores = score(development, external, "final", 6)
        if not scores.index.equals(external.index):
            raise ValueError(f"Scoring changed observation order for {arm}.")
        folder = output / arm
        np.savez(
            folder / "assessment_scores.npz",
            row_id=scores.index.to_numpy(),
            models=scores.columns.to_numpy(str),
            scores=scores.to_numpy(),
        )
        replay = np.load(folder / "assessment_scores.npz", allow_pickle=False)
        with replay:
            np.testing.assert_array_equal(replay["row_id"], external.index)
            values = dict(
                zip(replay["models"], replay["scores"].T, strict=True)
            )
        metrics, errors = decisions(
            external, values, frozen["settings"][arm], "2023", arm,
            breakdown=True,
        )
        error_audit(metrics, errors)
        metrics.to_csv(folder / "external_metrics.csv", index=False)
        errors.to_csv(folder / "external_error_breakdowns.csv", index=False)
