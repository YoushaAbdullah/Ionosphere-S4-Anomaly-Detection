# Skibotn seasonal cross-year comparison

The seasonal comparison applies the same September–April and
08:00–24:00 archive-clock window in every partition. Corrected
S4 ≥ 0.20 defines the reference. All eligible positives and
negatives in the window enter their assigned partition.

| Partition | Calendar years | Eligible rows | Exceedances |
|---|---|---:|---:|
| Fit | 2014–2019 | 3,768,948 | 2,217 |
| Validate and freeze | 2020–2021 | 2,384,629 | 366 |
| Test | 2022 | 863,224 | 94 |
| Test | 2023 | 1,277,972 | 699 |

The two feature arms share seven predictors and identical rows. Corrected
S4 is the single added input in the with-S4 arm. Both arms omit TEC and ROTI.
OCC fits preprocessing and estimators on up to 5,000 training normals and
uses another 2,000 training normals for score normalization. MCC, the
supervised group, fits on both training classes using the whole training pool
before any model-internal balancing. These are two different supervision
and sampling budgets. The reference used for validation and testing is
the same in both groups.

Each model has a validation-F1 cutoff and a separate cutoff aimed at
0.1% validation FPR. The highest validation F1 identifies the highlighted
model within each group and feature arm. Average precision and model name
break ties. Both test years use the same fitted objects and frozen thresholds.
The report distinguishes validation choices from the highest observed test
scores. With-S4 performance measures agreement with the reference derived
from that input. Both test years were previously examined for calendar-window
support, so this is a retrospective transfer comparison.

## Reproduce

Use Linux x86-64 and Python 3.12. Run from this directory and install the
hash-locked environment.

```bash
shared=../S4_Comparative_Manuscript
python3.12 -m venv "$shared/.venv"
"$shared/.venv/bin/python" -m pip install --require-hashes -r "$shared/requirements.txt"
```

Download the annual archives from [DataverseNO](https://doi.org/10.18710/RSBWOH).
Place them in the sibling data directories listed in the [input inventory](results/seasonal-transfer-audit/archive_inventory.csv).
The [file IDs and package checksums](results/seasonal-transfer-audit/dataverse_verification.json)
identify the downloads. The runner checks archive fingerprints and per-date,
per-hour exposure and exceedance counts. It processes the original loading
and quality screens, including the invalid-date sentinel check for 2014.

The recorded run used the original project ZIP for 2019. DataverseNO file
`213435` contains the same 221 usable CSVs with different packaging. To use the
public ZIP, verify its SHA-256 and prepare a local copy of the audited inputs
with that verified fingerprint. Run both blocks in the same shell so the
second command uses the verified public audit.

```bash
public_2019=../OCC_Esemble_Anomaly_Detection/data/2019.zip
public_sha=4f94f7dc1c130e78813324dec3433649ca432820130c68e46bc122f63c6e6d01
if printf '%s  %s\n' "$public_sha" "$public_2019" | sha256sum -c -; then
  mkdir -p runs/seasonal-public-audit
  cp results/seasonal-transfer-audit/date_hour.csv runs/seasonal-public-audit/
  sed "s/e7b2e4882ac7c856d438b4e2210993c1a643af52abb6f59ca19c79afe175504e/$public_sha/" \
    results/seasonal-transfer-audit/archive_inventory.csv \
    > runs/seasonal-public-audit/archive_inventory.csv
  audit=runs/seasonal-public-audit
fi
```

```bash
MPLBACKEND=Agg ../S4_Comparative_Manuscript/.venv/bin/python \
  pipeline.py seasonal-transfer \
  --audit "${audit:-results/seasonal-transfer-audit}" \
  --output runs/seasonal-transfer-reproduction
```

[`seasonal_inputs.py`](seasonal_inputs.py) prepares the audited cohorts.
[`seasonal_transfer.py`](seasonal_transfer.py) runs fitting, validation,
freezing, and test assessment. [`model_scoring.py`](model_scoring.py) holds the
shared configuration and scoring helpers. The runner saves per-observation
scores and metadata under `numerical/`.
[`seasonal_transfer_report.py`](seasonal_transfer_report.py) replays confusion
matrices, computes date-bootstrap F1 intervals, and saves the report and
tables under `report/`. See the [architecture guide](ARCHITECTURE.md) for the
full execution order.
