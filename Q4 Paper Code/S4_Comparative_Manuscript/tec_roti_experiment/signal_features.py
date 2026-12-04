"""Construct past-only signal features on the original observation grid."""

import numpy as np
import pandas as pd

from features import WITHOUT_S4

TEC = "TEC at TOW"
PHASE = "60-second phase sigma"
LOCK = "L1 Lock time"
ROTI = "ROTI_5min"
PHASE_NOW = "Phase_sigma_valid"
PHASE_STD = "Phase_sigma_5min_std"
PHASE_FEATURES = (PHASE_NOW, PHASE_STD)
AVAILABILITY = {name: f"{name}_available" for name in (*PHASE_FEATURES, ROTI)}
NO_TEC = tuple(name for name in WITHOUT_S4 if name != TEC)
ARMS = {
    "no_tec": NO_TEC,
    "tec": WITHOUT_S4,
    "tec_roti": (*WITHOUT_S4, ROTI, AVAILABILITY[ROTI]),
    "no_tec_phase": (*NO_TEC, *PHASE_FEATURES,
                     *(AVAILABILITY[name] for name in PHASE_FEATURES)),
}
ARMS["tec_phase"] = (*WITHOUT_S4, *ARMS["no_tec_phase"][len(NO_TEC):])
ARMS["tec_phase_roti"] = (*ARMS["tec_phase"], ROTI, AVAILABILITY[ROTI])


def rolling_std(values, starts, width):
    """Population deviation when every measurement in the window is valid."""
    rows = np.arange(len(values))
    left = np.maximum(rows - width + 1, starts)
    finite = np.isfinite(values)
    valid_values = np.where(finite, values, 0)
    cumulative = np.r_[0., np.cumsum(valid_values)]
    square = np.r_[0., np.cumsum(valid_values ** 2)]
    number = np.r_[0, np.cumsum(finite)]
    full = number[1:] - number[left] == width
    mean = (cumulative[1:][full] - cumulative[left[full]]) / width
    mean_square = (square[1:][full] - square[left[full]]) / width
    variance = np.maximum(0, mean_square - mean ** 2)
    result = np.full(len(values), np.nan, dtype="float32")
    result[full] = np.sqrt(variance)
    return result


def add_signal_features(frame):
    """Preserve row IDs and break tracks at gaps and ambiguous timestamps."""
    if not frame.index.is_unique:
        raise ValueError("Observation row IDs must be unique.")
    order = frame.sort_values(["PRN", "_DATE", "Second"], kind="stable")
    dates = order["_DATE"].to_numpy(dtype="datetime64[D]").astype("int64")
    seconds = order["Second"].to_numpy(dtype="float64")
    usable_time = np.isfinite(seconds) & (seconds >= 0) & (seconds < 86400)
    timestamp = dates * 86400 + seconds
    satellite = order["PRN"].to_numpy()
    duplicates = order.duplicated(["PRN", "_DATE", "Second"], keep=False)
    usable_time &= ~duplicates.to_numpy() & order["PRN"].notna().to_numpy()
    continuous = np.r_[
        False,
        (satellite[1:] == satellite[:-1])
        & (np.diff(timestamp) == 60)
        & usable_time[1:] & usable_time[:-1],
    ]
    rows = np.arange(len(order))
    starts = np.maximum.accumulate(np.where(continuous, 0, rows))

    tec = pd.to_numeric(order[TEC], errors="coerce").to_numpy(copy=True)
    tec = tec.astype("float64", copy=False)
    tec[~np.isfinite(tec) | (tec < 0)] = np.nan
    rate = np.r_[np.nan, np.diff(tec)]
    rate[~continuous] = np.nan
    phase = pd.to_numeric(order[PHASE], errors="coerce").to_numpy(
        dtype="float64", copy=True
    )
    lock = pd.to_numeric(order[LOCK], errors="coerce").to_numpy()
    phase[~((phase >= 0) & (phase <= 3) & (lock > 240))] = np.nan
    phase_window = phase.copy()
    phase_window[~usable_time] = np.nan

    extra = pd.DataFrame(
        {ROTI: rolling_std(rate, starts, 5),
         PHASE_NOW: phase.astype("float32"),
         PHASE_STD: rolling_std(phase_window, starts, 5)},
        index=order.index,
    )
    for name, flag in AVAILABILITY.items():
        extra[flag] = extra[name].notna().astype("uint8")
    return frame.join(extra, validate="one_to_one")


def coverage(frame, year):
    """Measure availability separately for normal and positive rows."""
    records = []
    for label, group in frame.groupby("LABEL"):
        for name in (TEC, *AVAILABILITY):
            values = group[name].to_numpy(dtype="float64")
            valid = np.isfinite(values)
            if name == TEC:
                valid &= values >= 0
            records.append({
                "Year": year, "Reference_label": int(label), "Feature": name,
                "Observations": len(group), "Available": int(valid.sum()),
                "Coverage": float(valid.mean()),
            })
    return pd.DataFrame(records)
