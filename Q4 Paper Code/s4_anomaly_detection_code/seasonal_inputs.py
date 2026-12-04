"""Load seasonal cohorts and verify the archived date-by-hour populations."""

import contextlib
import gc
import io
import sys
import types

from model_scoring import NO_TEC_ARMS, ROOT
from data import check_reference, read_json, sha256

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

NOTEBOOK = (
    ROOT.parent / "OCC_Esemble_Anomaly_Detection"
    / "scintillation_anomaly_detection.ipynb"
)
MONTHS = (9, 10, 11, 12, 1, 2, 3, 4)
FIRST_SECOND = 8 * 3600
POPULATIONS = {
    "Fit": (3_768_948, 2_217, 578),
    "Validation": (2_384_629, 366, 217),
    "2022 test": (863_224, 94, 43),
    "2023 test": (1_277_972, 699, 99),
}


def read_season(archive, year, notebook):
    """Reuse the source quality filters and keep nominal-year seasonal rows."""
    files = types.ModuleType("google.colab.files")
    files.upload = lambda: {archive.name: archive.read_bytes()}
    colab = types.ModuleType("google.colab")
    colab.files = files
    sys.modules.update({"google.colab": colab, "google.colab.files": files})
    environment = {"__name__": "seasonal_preparation", "display": lambda *args: None}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            source = "".join(notebook["cells"][2]["source"])
            exec(compile(source, "source-loading-cell", "exec"), environment)
        except ValueError as error:
            if year != 2014 or str(error) != "Invalid calendar dates detected.":
                raise
            invalid = environment["df"].loc[environment["df"]["_DATE"].isna()]
            if len(invalid) != 11 or not invalid[["YYYY", "MM", "DD"]].eq(-1).all().all():
                raise
            # The recorded 2014 sentinel dates fail the original valid-date mask.
        if environment["failed_files"]:
            raise ValueError(f"Unreadable source files in {archive}.")
        source = "".join(notebook["cells"][5]["source"])
        exec(compile(source, "source-quality-cell", "exec"), environment)
    frame = environment["df_clean"]
    fields = [
        "_DATE", "Second", "PRN", "LABEL", "Azimuth",
        *[name for name in NO_TEC_ARMS["with S4"] if not name.startswith("Azimuth_")],
    ]
    dates = frame["_DATE"].dt
    mask = dates.year.eq(year) & dates.month.isin(MONTHS) & frame.Second.ge(FIRST_SECOND)
    if year == 2014:
        mask &= dates.month.ge(9)
    result = frame.loc[mask, fields].copy()
    angles = np.deg2rad(result.pop("Azimuth"))
    result["Azimuth_sin"], result["Azimuth_cos"] = np.sin(angles), np.cos(angles)
    result = result.sort_values(["_DATE", "Second", "PRN"], kind="stable")
    plt.close("all")
    del environment, frame
    gc.collect()
    return result


def load_period(name, years, archives, notebook, expected):
    """Match the original audit exactly for every observed date and hour."""
    frames = []
    for year in years:
        archive, checksum = archives[year]
        if sha256(archive) != checksum:
            raise ValueError(f"Unverified {year} archive.")
        print(f"Preparing {name}: {year}", flush=True)
        frame = read_season(archive, year, notebook)
        check_reference(frame)
        counts = (
            frame.groupby([frame["_DATE"].rename("date"),
                           (frame.Second // 3600).astype(int).rename("hour")])
            .LABEL.agg(observations="size", exceedances="sum").reset_index()
        )
        pd.testing.assert_frame_equal(
            counts, expected.loc[expected.date.dt.year.eq(year)].reset_index(drop=True)
        )
        if frame.duplicated(["_DATE", "Second", "PRN"]).any():
            raise ValueError(f"Duplicate eligible observation keys in {year}.")
        frames.append(frame)
    period = pd.concat(frames, ignore_index=True)
    count = (len(period), int(period.LABEL.sum()),
             period.loc[period.LABEL.eq(1), "_DATE"].nunique())
    if count != POPULATIONS[name]:
        raise ValueError(f"Changed {name} population: {count}")
    return period


def load_audit(audit):
    """Read the archive inventory and trim the audit to eligible months and hours."""
    daily_path = audit / "date_hour.csv"
    inventory_path = audit / "archive_inventory.csv"
    expected = pd.read_csv(daily_path, parse_dates=["date"])
    expected = expected[expected.date.dt.month.isin(MONTHS) & expected.hour.ge(8)]
    inventory = pd.read_csv(inventory_path)
    archives = {
        item.year: (ROOT.parent / item.archive, item.sha256)
        for item in inventory.itertuples()
    }
    audit_hashes = {path.name: sha256(path) for path in (daily_path, inventory_path)}
    return archives, read_json(NOTEBOOK), expected, audit_hashes
