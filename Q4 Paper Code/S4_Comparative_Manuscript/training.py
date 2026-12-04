"""Fit the development folds and freeze the two learning regimes."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import imbalance_pipeline as supervised
from data import write_json
from features import WITHOUT_S4

BASELINE = {"family": "LogisticRegression", "name": "Logistic_balanced"}


def fit_supervised(training, evaluation, spec, config, features=WITHOUT_S4):
    if training["_DATE"].max() >= evaluation["_DATE"].min():
        raise ValueError("Supervised fit overlaps evaluation dates.")
    y = training.LABEL.to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Supervised fitting requires both classes.")
    if spec == BASELINE:
        estimator = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=500, random_state=config.seed
            ),
        )
    else:
        estimator = supervised.build_model(spec, y, config)
    columns = list(features)
    estimator.fit(training[columns], y)
    scores = estimator.predict_proba(evaluation[columns])[:, 1].astype(
        "float64"
    )
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite supervised scores.")
    print("Scored", spec["name"], len(evaluation), "rows", flush=True)
    return scores


def cross_validate(
    development, folds, occ, classpath, output, features, specs
):
    config = supervised.Config()
    occ_parts, supervised_parts = [], []
    for fold, (train_ids, val_ids) in enumerate(folds, start=1):
        training, validation = (
            development.loc[train_ids],
            development.loc[val_ids],
        )
        print(f"Development fold {fold}", flush=True)
        occ_scores = occ["fit_score_stage"](
            training,
            validation,
            f"fold{fold}",
            occ["SEED"] + 1000 * fold,
            classpath,
        )
        scores = {
            spec["name"]: fit_supervised(
                training, validation, spec, config, features
            )
            for spec in specs
        }
        sup_scores = pd.DataFrame(scores, index=val_ids)
        occ_parts.append(occ_scores)
        supervised_parts.append(sup_scores)
    occ_oof, supervised_oof = pd.concat(occ_parts), pd.concat(supervised_parts)
    if not occ_oof.index.is_unique or not occ_oof.index.equals(
        supervised_oof.index
    ):
        raise ValueError("Out-of-fold IDs differ or repeat.")
    y = development.loc[supervised_oof.index, "LABEL"].to_numpy()
    occ_oof.join(supervised_oof).assign(LABEL=y).to_csv(
        output / "development_scores.csv.gz",
        index_label="row_id",
        compression={"method": "gzip", "compresslevel": 1},
    )
    return occ_oof, supervised_oof, y


def freeze_choices(
    development,
    folds,
    occ,
    classpath,
    output,
    *,
    features=WITHOUT_S4,
    include_baseline=True,
):
    specs = supervised.candidates()
    if include_baseline:
        specs.append(BASELINE)
    occ_oof, sup_oof, y = cross_validate(
        development, folds, occ, classpath, output, features, specs
    )
    frozen_occ, _ = occ["freeze_development"](occ_oof)
    ranking = pd.DataFrame(
        [
            {
                **spec,
                **supervised.rank_metrics(y, sup_oof[spec["name"]].to_numpy()),
            }
            for spec in specs
        ]
    ).sort_values(["Average_Precision", "name"], ascending=[False, True])
    ranking.to_csv(output / "supervised_development_ranking.csv", index=False)
    names = ranking.groupby("family", sort=False).head(1)["name"]
    selected = [
        next(spec for spec in specs if spec["name"] == name) for name in names
    ]
    config = supervised.Config()
    thresholds = {
        spec["name"]: {
            rule: {"threshold": value, "operator": ">="}
            for rule, value in supervised.operating_points(
                y, sup_oof[spec["name"]].to_numpy(), config
            ).items()
        }
        for spec in selected
    }
    frozen = {
        "features": list(features),
        "occ": frozen_occ,
        "supervised": {
            "selected": selected,
            "thresholds": thresholds,
            "config": vars(config),
        },
    }
    write_json(output / "freeze_before_evaluation.json", frozen)
    return frozen


def refit_and_score(development, query, occ, classpath, frozen):
    choices = frozen["occ"]
    raw = occ["fit_score_stage"](
        development,
        query,
        "final",
        occ["SEED"] + 6000,
        classpath,
        requested=set(choices["source_map"].values()),
    )
    selected = pd.DataFrame(
        {alias: raw[name] for alias, name in choices["source_map"].items()}
    )
    scores = occ["combine_scores"](selected, choices["ensembles"])
    config = supervised.Config(**frozen["supervised"]["config"])
    for spec in frozen["supervised"]["selected"]:
        scores[spec["name"]] = fit_supervised(
            development, query, spec, config, frozen["features"]
        )
    return scores
