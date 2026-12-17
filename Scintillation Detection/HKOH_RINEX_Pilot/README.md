# HKOH RINEX autumn scintillation-proxy pilot

This experiment tests whether earlier high-cadence GNSS samples improve the
screening of later RINEX-derived amplitude fluctuations at Obelisk Hill,
Hong Kong (HKOH). The outcome is an S4 proxy constructed from the geodetic
receiver's 1 Hz C/N₀. This experiment and the Skibotn instrument-corrected
S4 benchmark use different receivers, latitudes, class prevalence and labels.

## Reproduce the manuscript analysis

Use the [HKOH manuscript reproduction capsule](reproduction/HKOH_Manuscript_Reproducible_Code.zip),
which contains the exact analysis sources, shared modules, pinned dependencies, input checksums and
reference outputs. Extract it on Linux x86-64 with Python 3.12 and curl,
then run these commands from the extracted folder.

```bash
sha256sum -c SHA256SUMS
bash reproduce.sh
```

The script retrieves and verifies the SatRef inputs, reconstructs the analysis
and compares its numerical outputs with the included reference tables.
The archived presentation audit covers an earlier manuscript layout and uses
its original table numbers. The first-run pilot commands below are for the
earlier 2024-only experiment.

## Station, season and information boundary

- HKOH, daily observations from 16–29 September in each year. This symmetric
  window around the autumn equinox was set before processing this pilot.
  The study targets evenings because published Hong Kong work identifies
  post-sunset activity. GPS broadcast ephemeris and the three nominal GPS
  file-hours 11, 12 and 13 supply the input. The scored UTC minute starts
  are 11:12 through 13:58 (19:12 through 21:58 Hong Kong time). Date, source
  hour and SHA-256 are in the acquisition manifest.
- Fit on 2022, freeze cutoffs on 2023, then assess 2024. The afternoon/evening
  cutoff, observation caps, models and cohort were set independently of the
  labels computed by this pilot. These are historical archive observations.
- Read GPS S1C and S2W from hourly CompactRINEX and use L1C loss-of-lock flags.
  Convert GPS time to UTC using the 18-second offset in these years.
  Calculate midpoint elevation and azimuth using the approximate station
  coordinates and a healthy GPS broadcast solution with reference time at
  most two hours old. Apply the 30° elevation screen.
- Convert S1C from dB-Hz to linear units. For each epoch in a 60-second
  target minute, divide power by the previous 60-second mean power. The
  per-satellite proxy is the standard deviation of those detrended values
  divided by their mean. Require complete track coverage across the
  120-second reference window and retain proxy values ≥0.20 as positives.
  The formulation follows Ji et al. (2026) at the satellite-minute level.
  That paper defines a different, persistence-filtered daily target.
- Require a complete ten-minute GPS L1 history before the first epoch used
  by the proxy. Use the same resulting rows for all arms. The summary arm
  uses elevation and circular azimuth plus mean L1 and L2 C/N₀ over the
  most recent eligible historical minute. The history arm adds L1 and L2
  C/N₀ deviations over 5 and 10 minutes, ending before the proxy's
  detrending window starts. Missing L2 summaries are imputed using the fit
  partition alone. No time-of-day or receiver-ID predictors are used.
- Compare both-class weighted XGBoost, Balanced Random Forest,
  EasyEnsemble, and balanced logistic regression with normal-only
  Isolation Forest, One-Class SVM, and Local Outlier Factor. One-class
  fitting samples up to 5,000 fixed-seed normals. These are the component
  one-class algorithms. The archived Skibotn PCA–GA ensemble is a distinct
  configuration. Supervised models access every 2022 training row before
  any internal sampling. The models use the shared Skibotn supervised
  settings and the pilot's fixed one-class sizes.
- Freeze maximum validation F1 and the separate 0.1% validation FPR
  threshold for each model. Use validation average precision and model
  name for F1 ties when marking one model per family and feature arm.
  Fit a forest with the proxy supplied as a reference-access control and
  calculate the exact proxy cutoff as a label check. Assess uncertainty
  with 2,000 resamples of whole test dates conditional on the fitted models.

## Reproduce

Use Linux x86-64 and Python 3.12. Install the shared hash-locked
[comparative environment](../S4_Comparative_Manuscript/requirements.txt)
in `../S4_Comparative_Manuscript/.venv` and retain that sibling directory.
Run these commands from this pilot folder in a clean checkout. The bundled
CRX decoder is used as an executable, so the other Hatanaka Python package
dependencies are unnecessary.

```bash
mkdir -p data runs/autumn-equinox-01
python3.12 -m pip install --no-deps --target .venv/pilot-deps hatanaka==2.8.1
../S4_Comparative_Manuscript/.venv/bin/python fetch.py
../S4_Comparative_Manuscript/.venv/bin/python prepare.py
../S4_Comparative_Manuscript/.venv/bin/python evaluate.py
../S4_Comparative_Manuscript/.venv/bin/python verify.py
../S4_Comparative_Manuscript/.venv/bin/python sensitivity.py
../S4_Comparative_Manuscript/.venv/bin/python report.py
```

| File | Purpose |
|---|---|
| `fetch.py` | Acquires the preselected observation and navigation files and records checksums |
| `prepare.py` | Decodes CompactRINEX, validates time and tracking, computes geometry, the proxy, historical predictors and attrition |
| `evaluate.py` | Fits on 2022, writes the 2023 freeze and computes 2024 metrics, date intervals and graphics |
| `verify.py` | Rehashes inputs and independently checks frozen-score replay, matching observations and error totals |

| `sensitivity.py` | Refits with the 0.30 proxy or two consecutive positive minutes and independently freezes the validation cutoffs |
| `report.py` | Builds the two-page review PDF from the verified aggregates |

## Results from the first run

The 2024 cohort contains 10,720 eligible rows and 622 proxy-positive minutes
on nine dates. At the frozen validation-F1 rules, earlier C/N₀ history
raised weighted XGBoost F1 from 0.1018 to 0.7773. The paired date-bootstrap
95% interval for the increase was 0.5352–0.7659. Validation selected
logistic regression among the history-based supervised models (2024
F1 0.7611) and Isolation Forest among the history-based one-class models
(2024 F1 0.7342). The 2024 prevalence of 5.80% and the C/N₀-based label
differ substantially from Skibotn. The receiver serial number was constant
in the pilot files, but its recorded firmware version differed by year.

The stricter 0.30 and two-minute persistence analyses each recalibrate
on 2023. The persistence analysis shifts the C/N₀ inputs back an additional
minute and drops rows without a preceding eligible same-satellite minute.
This keeps the predictor history and both label windows disjoint.

Raw files and per-observation scores stay local. The provider's terms cover
personal, non-commercial internal use and require prior written consent for
uses outside the permitted scope. Confirm permission before making this a
published data contribution or distributing the original files.

[SatRef download and terms](https://www.geodetic.gov.hk/en/rinex/DOWNV.ASPX) ·
[SatRef data dictionary](https://www.geodetic.gov.hk/common/data/satref/DataDict_RINEX.pdf) ·
[Ji et al., 2026](https://doi.org/10.3390/atmos17080711)
