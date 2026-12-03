"""Explicit model predictors and a fail-closed feature lineage check."""

from imbalance_pipeline import FEATURES

FEATURE_ORIGINS = {
    "L1 CNo": "receiver L1 carrier-to-noise density",
    "L2 CNo": "receiver L2 carrier-to-noise density",
    "Azimuth_sin": "sine of satellite azimuth",
    "Azimuth_cos": "cosine of satellite azimuth",
    "Elevation": "satellite elevation",
    "Average of Carrier divergence": "receiver carrier divergence mean",
    "TEC at TOW": "total electron content",
    "Sigma of Carrier Divergence": "receiver carrier divergence deviation",
}
WITHOUT_S4 = tuple(FEATURE_ORIGINS)


def model_frame(frame):
    """Physically exclude all reference-amplitude fields before fitting."""
    if (
        tuple(name for name in FEATURES if name != "Corrected_S4")
        != WITHOUT_S4
    ):
        raise ValueError("The inherited predictor schema changed.")
    return frame.loc[:, [*WITHOUT_S4, "_DATE", "LABEL"]].copy()
