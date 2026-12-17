"""Pool complementary anomaly rankings using 2017 score distributions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Blend:
    members: tuple[tuple[str, str], ...]
    pooling: str = "mean"


XGB = "XGB_sqrt_weight"
BRF = "BRF_sqrt_features"
EASY = "Easy_depth2"
LOGISTIC = "Logistic_balanced"
ISOLATION = "IFOREST|BASE"

# Prespecified score combinations. Mean log tails give each member a vote.
# Min rewards agreement and max lets either signal trigger a high score.
BLENDS = {
    "XGB_across_signal_sets": Blend((
        ("no_tec", XGB), ("no_tec_phase", XGB), ("tec_phase", XGB),
    )),
    "phase_supervised_consensus": Blend((
        ("no_tec_phase", XGB), ("no_tec_phase", BRF),
        ("no_tec_phase", EASY),
    )),
    "core_supervised_consensus": Blend((
        ("no_tec", XGB), ("no_tec", BRF), ("no_tec", EASY),
    )),
    "isolation_across_signal_sets": Blend((
        ("no_tec", ISOLATION), ("no_tec_phase", ISOLATION),
        ("tec_phase", ISOLATION),
    )),
    "isolation_phase_average": Blend((
        ("no_tec_phase", ISOLATION), ("tec_phase", ISOLATION),
    )),
    "isolation_phase_agreement": Blend((
        ("no_tec_phase", ISOLATION), ("tec_phase", ISOLATION),
    ), "min"),
    "isolation_phase_either": Blend((
        ("no_tec_phase", ISOLATION), ("tec_phase", ISOLATION),
    ), "max"),
    "phase_hybrid_average": Blend((
        ("no_tec_phase", XGB), ("no_tec_phase", ISOLATION),
    )),
    "phase_hybrid_agreement": Blend((
        ("no_tec_phase", XGB), ("no_tec_phase", ISOLATION),
    ), "min"),
    "phase_hybrid_either": Blend((
        ("no_tec_phase", XGB), ("no_tec_phase", ISOLATION),
    ), "max"),
    "cross_signal_hybrid": Blend((
        ("no_tec", XGB), ("tec", LOGISTIC),
        ("no_tec_phase", ISOLATION), ("tec_phase", XGB),
    )),
    "roti_hybrid": Blend((
        ("tec_roti", LOGISTIC), ("tec_phase_roti", XGB),
        ("tec_phase_roti", ISOLATION),
    )),
}


def required_members():
    return sorted({member for recipe in BLENDS.values()
                   for member in recipe.members})


def tail_evidence(values, reference):
    """Use the 2017 upper-tail rank, keeping identical scores tied."""
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite component scores.")
    below = np.searchsorted(reference, values, side="left")
    return np.log((len(reference) + 1) / (len(reference) + 1 - below))


def blend_scores(components):
    reducers = {"mean": np.mean, "min": np.min, "max": np.max}
    for name, blend in BLENDS.items():
        yield name, reducers[blend.pooling](
            [components[member] for member in blend.members], axis=0,
        )
