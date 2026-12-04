"""Prepare the original archives and verify their provenance."""

from hashlib import file_digest
import json

import numpy as np

from external_validation import OCC as OCC
from external_validation import ROOT as ROOT
from external_validation import SUP as SUP
from external_validation import prepare
from imbalance_pipeline import row_hash

ARCHIVE_2019 = {
    "e7b2e4882ac7c856d438b4e2210993c1a643af52abb6f59ca19c79afe175504e",
    "4f94f7dc1c130e78813324dec3433649ca432820130c68e46bc122f63c6e6d01",
}
ARCHIVE_2023 = (
    "e94111f1168f09e613d42c59544b1563be7f5687e2fb07fdcd8358abdd2df4ee"
)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def verify_inputs(archive_2019, archive_2023):
    identities = {
        "2019": sha256(archive_2019),
        "2023": sha256(archive_2023),
    }
    if identities["2019"] not in ARCHIVE_2019:
        raise ValueError("2019 archive does not match an audited package.")
    if identities["2023"] != ARCHIVE_2023:
        raise ValueError("2023 archive does not match the frozen protocol.")
    return identities


def prepare_2019(archive):
    """Check the complete prepared 2019 evidence against historical IDs."""
    frame, summary = prepare(archive)
    split_mask = frame["_DATE"].lt("2019-11-29")
    development = frame.loc[split_mask].copy()
    historical = frame.loc[~split_mask].copy()
    historical.attrs["index_offset"] = int(frame.index.max()) + 1
    frozen = read_json(SUP / "results/2019/frozen_selection.json")
    for part, key in ((development, "development"), (historical, "final")):
        if row_hash(part) != frozen[f"{key}_identity_sha256"]:
            raise ValueError(f"2019 {key} row/reference identity differs.")
    return development, historical, summary


def open_external(archive, historical):
    """Preserve the external run's original evaluation index convention."""
    frame, summary = prepare(archive)
    if frame["_DATE"].min() <= historical["_DATE"].max():
        raise ValueError("External evaluation overlaps 2019 data.")
    expected = (1938690, 924, 229)
    actual = (len(frame), int(frame.LABEL.sum()), frame["_DATE"].nunique())
    if actual != expected:
        raise ValueError(f"Unexpected 2023 population: {actual}.")
    frame.index = frame.index + int(historical.attrs["index_offset"])
    if not frame.index.is_unique:
        raise ValueError("Nonunique external row identity.")
    return frame, summary


def check_reference(frame):
    """Verify the direct reference independently from any fitted model."""
    called = frame["Corrected_S4"].to_numpy() >= 0.20
    np.testing.assert_array_equal(called, frame["LABEL"].to_numpy())
    return called
