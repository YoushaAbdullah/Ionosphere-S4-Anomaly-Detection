"""Predictor arms, candidate definitions, and reusable fitted-model scoring."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "S4_Comparative_Manuscript"
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import pandas as pd  # noqa: E402
from evaluation import RULES  # noqa: E402
from features import WITHOUT_S4  # noqa: E402
from imbalance_pipeline import Config, operating_points  # noqa: E402
from tec_roti_experiment.experiment import predict_supervised  # noqa: E402
from tec_roti_experiment.signal_features import TEC  # noqa: E402

NO_TEC_FIELDS = tuple(name for name in WITHOUT_S4 if name != TEC)
NO_TEC_ARMS = {"without S4": NO_TEC_FIELDS,
               "with S4": (*NO_TEC_FIELDS, "Corrected_S4")}
OCC_MEMBERS = (
    "LOF|BASE", "OCSVM|BASE", "IFOREST|BASE", "IFOREST|PCA",
    "IFOREST|GA_K100",
)
COMBINATIONS = {
    "IFOREST_PCA_GA_pair": ("IFOREST|PCA", "IFOREST|GA_K100"),
    "OCC_base_trio": ("LOF|BASE", "OCSVM|BASE", "IFOREST|BASE"),
}
OCC_NAMES = (*OCC_MEMBERS, *COMBINATIONS)
MCC_NAMES = ("XGB_sqrt_weight", "BRF_all_features", "Easy_depth2",
             "Logistic_balanced")


def thresholds(y, scores):
    rules = {}
    for name, values in scores.items():
        cutoffs = operating_points(y, values.to_numpy(), Config())
        rules[name] = {
            rule: {"threshold": cutoffs[rule], "operator": ">="}
            for rule in RULES
        }
    return rules


def add_ensembles(scores):
    for name, members in COMBINATIONS.items():
        scores[name] = scores.loc[:, list(members)].mean(axis=1)
    return scores


def predict(occ, models, frame, columns):
    query = frame.loc[:, list(columns)]
    members = {}
    transformed = None
    for name, fit in occ["CAPTURED_FITS"].items():
        model, algorithm, representation, imputer, scaler, center, scale = fit
        if transformed is None:
            transformed = scaler.transform(imputer.transform(query))
        represented = occ["transform_representation"](transformed, representation)
        scores = occ["score_batches"](model, represented, algorithm)
        members[name] = occ["normalize_scores"](scores, center, scale)
    members.update({name: predict_supervised(model, query)
                    for name, model in models.items()})
    return add_ensembles(pd.DataFrame(members, index=frame.index))
