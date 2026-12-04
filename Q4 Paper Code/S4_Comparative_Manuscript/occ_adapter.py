"""Reuse the archived OCC implementation with an optional S4 constraint."""

import os

import numpy as np
from scipy.spatial.distance import cdist

from data import OCC, sha256
from features import FEATURES, WITHOUT_S4

SOURCE = OCC / "results/2019/study_iii_modelling_source.py"
SOURCE_HASH = (
    "7c141ed0e0e8c0f3c83dbbd5114fe3ad9d0db025bce8c8bc0a74009b76ae5ff2"
)


def replace_exact(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"OCC source does not match adapter anchor: {old}")
    return source.replace(old, new)


def optional_s4(source):
    """Generalize only the selector constraints, keeping the original fits."""
    start = source.index("if MANDATORY_FEATURE not in PAPER_FEATURES")
    end = source.index("# Methodological choices", start)
    source = source[:start] + source[end:]
    source = replace_exact(
        source,
        'MANDATORY_FEATURE = "Corrected_S4"',
        "MANDATORY_FEATURE = None",
    )
    source = replace_exact(
        source,
        "mandatory = PAPER_FEATURES.index(MANDATORY_FEATURE)",
        "mandatory = None",
        count=3,
    )
    source = replace_exact(
        source,
        "forced = mandatory not in selected\n    selected.add(mandatory)",
        "forced = False\n    if not selected:\n"
        "        selected.update(range(X.shape[1]))",
    )
    # A zero-column chromosome is invalid. Repair it deterministically
    # without consulting validation data or requiring any particular variable.
    for line, mask, count in (
        ("mask[mandatory] = 1", "mask", 2),
        ("individual[mandatory] = 1", "individual", 1),
        ("child[mandatory] = 1", "child", 1),
    ):
        source = replace_exact(
            source,
            line,
            f"{mask}[0] = int({mask}[0] or not any({mask}))",
            count=count,
        )
    source = replace_exact(
        source,
        "if mandatory not in columns:",
        "if not columns:",
    )
    source = replace_exact(
        source,
        '"features": "Corrected_S4 + PCA(other predictors)"',
        '"features": "PCA(all allowed predictors)"',
    )
    return replace_exact(
        source,
        '    if "pca" in representation:\n        return np.column_stack',
        '    if "pca" in representation:\n'
        '        if representation["mandatory"] is None:\n'
        '            return representation["pca"].transform(X)\n'
        "        return np.column_stack",
    )


def score_ocsvm(model, values):
    """Evaluate the fitted RBF decision function in bounded batches."""
    scores = np.empty(len(values))
    support = model.support_vectors_
    coefficients = model.dual_coef_.ravel()
    gamma = model.get_params()["gamma"]
    intercept = model.intercept_[0]
    for start in range(0, len(values), 2048):
        query = values[start : start + 2048]
        kernel = cdist(query, support, metric="sqeuclidean")
        kernel *= -gamma
        np.exp(kernel, out=kernel)
        scores[start : start + len(query)] = -(
            kernel @ coefficients + intercept
        )
    check = values[
        np.linspace(0, len(values) - 1, min(len(values), 256), dtype=int)
    ]
    np.testing.assert_allclose(
        scores[np.linspace(0, len(values) - 1, len(check), dtype=int)],
        -model.decision_function(check),
        rtol=1e-9,
        atol=1e-9,
    )
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite OCSVM scores.")
    return scores


def load_occ(development, output, *, include_s4=False, holdout_history=None,
             capture_fits=False):
    if sha256(SOURCE) != SOURCE_HASH:
        raise ValueError("Archived OCC source checksum has changed.")
    source = SOURCE.read_text(encoding="utf-8")
    definitions, marker, _ = source.rpartition(
        "paper_results = run_paper_workflow()"
    )
    if not marker:
        raise ValueError("Missing archived OCC execution boundary.")
    if not include_s4:
        definitions = optional_s4(definitions)
    if capture_fits:
        definitions = replace_exact(
            definitions,
            "            FIT_RECORDS.append({",
            "            CAPTURED_FITS[candidate] = (model, algorithm, representation, "
            "imputer, scaler, center, scale)\n"
            "            FIT_RECORDS.append({",
        )
    output.mkdir(exist_ok=False)
    (output / "adapted_occ_source.py").write_text(
        definitions, encoding="utf-8"
    )
    namespace = {
        "FEATURES": list(FEATURES if include_s4 else WITHOUT_S4),
        "S4_THRESHOLD": 0.20,
        "df_clean": development,
        "display": lambda *args: None,
        "CAPTURED_FITS": {},
    }
    previous = os.environ.get("Q4_PAPER_OUTPUT")
    os.environ["Q4_PAPER_OUTPUT"] = str(output)
    try:
        exec(compile(definitions, str(SOURCE), "exec"), namespace)
    finally:
        if previous is None:
            os.environ.pop("Q4_PAPER_OUTPUT")
        else:
            os.environ["Q4_PAPER_OUTPUT"] = previous

    if not include_s4:
        namespace["RUN_INFO"]["pca_adaptation"] = (
            "80% variance PCA fitted on all eight allowed predictors"
        )
    namespace["RUN_INFO"]["holdout_history"] = (
        holdout_history
        or "Later 2019 and separate 2023 archived evaluation periods"
    )
    original = namespace["score_batches"]

    def score(model, values, algorithm):
        if algorithm == "OCSVM":
            return score_ocsvm(model, values)
        return original(model, values, algorithm)

    namespace["score_batches"] = score
    return namespace
