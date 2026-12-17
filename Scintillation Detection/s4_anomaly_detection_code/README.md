# Skibotn S4 anomaly screening

## Latest run · Seasonal transfer

The seasonal study tests whether frozen Skibotn screening rules transfer
across later years. Each partition uses September–April, 08:00–24:00 on the
archive clock. Corrected S4 ≥ 0.20 defines the retrospective reference.
The two feature arms share the same rows and seven base predictors. One arm
adds corrected S4. Both omit TEC and ROTI.

| Stage | Calendar years | Eligible observations | Reference exceedances |
| --- | --- | ---: | ---: |
| Fit | 2014–2019 | 3,768,948 | 2,217 |
| Validate and freeze | 2020–2021 | 2,384,629 | 366 |
| Test | 2022 | 863,224 | 94 |
| Test | 2023 | 1,277,972 | 699 |

The run compares seven one-class configurations and four supervised models.
It freezes a separate F1 cutoff and nominal 0.1% false-positive-rate cutoff
for each model and feature arm on the validation period. The report highlights
the validation-selected models and gives complete results for both cutoffs.

Without S4, the selected Isolation Forest PCA–GA pair achieved F1 of 0.0343
in 2022 and 0.0357 in 2023. The selected weighted XGBoost achieved 0.0809
and 0.0100. Balanced Random Forest with S4 reproduced the reference on all
94 and 699 positives with zero false alarms. Its agreement measures the
ability to reproduce a cutoff defined from the supplied S4 measurement.
Both test years were examined during the seasonal coverage audit.

[Reproduce the seasonal run](SEASONAL_TRANSFER.md) ·
[Code architecture](ARCHITECTURE.md) ·
[Visual report](results/seasonal-transfer-02/visual_report.pdf) ·
[Full results and thresholds](results/seasonal-transfer-02/README.md)

From this directory, after preparing the environment and audited inputs:

```bash
MPLBACKEND=Agg ../S4_Comparative_Manuscript/.venv/bin/python \
  pipeline.py seasonal-transfer \
  --audit "${audit:-results/seasonal-transfer-audit}" \
  --output runs/seasonal-transfer-reproduction
```

See the [reproduction guide](SEASONAL_TRANSFER.md#reproduce) for the public
2019 archive fingerprint and the optional `audit` override.

## Earlier 2017-to-2023 score-fusion workflow

The earlier TEC and ROTI complete-case review covers the side-by-side
with-S4 and without-S4 comparison. Its guide (`COMPLETE_CASE.md`) and score-fusion
results (`results/2017-to-2023-f1/`) remain in the original working checkout.

This workflow compares one-class, both-class and combined models under a
shared chronological protocol. It develops on calendar-year 2017 Skibotn
observations and assesses the complete, previously examined 2023 archive.
Corrected S4 ≥ 0.20 defines a reference exceedance. The primary study excludes
corrected S4 and predictors derived from it. The direct cutoff is a reference
check. The matched with-S4 benchmark illustrates how providing the
reference variable itself changes the task.

[Skibotn archive](https://doi.org/10.18710/RSBWOH)

### Files

| File | Purpose |
| --- | --- |
| `pipeline.py` | Numbered entry point. Fits or verifies the 2017 component scores, calibrates score pooling, freezes decisions and reports the shared 2023 evaluation. |
| `archive.py` | Checks archived artifacts, fold labels and row identity before joining scores. |
| `ensembles.py` | Specifies the 12 score combinations and the 2017 empirical upper-tail transformation. |
| `study_report.py` | Builds the comparison table, figures, checksums and report ZIP. |
| `../S4_Comparative_Manuscript/tec_roti_experiment/pipeline.py` | Shared original preparation and base-model fitting, using the inherited notebook without changing its preparation. |
| `../S4_Comparative_Manuscript/tec_roti_experiment/experiment.py` | Four supervised learners plus the normal-only Isolation Forest across six input sets. |
| `../S4_Comparative_Manuscript/evaluation.py` | Confusion counts and complete metrics with errors by month and signed S4 distance. |

### Method and choices

1. Reuse the same five expanding 2017 date folds and archived reference
   labels. Data preparation preserves the original quality filters. The
   six feature sets test current TEC, 5-minute ROTI and same-satellite
   phase measurements on the same rows. Trailing windows stop at the
   current observation. The [signal-feature implementation](../S4_Comparative_Manuscript/tec_roti_experiment/signal_features.py)
   defines the channels and coverage rules.
2. Compare the 30 base configurations and 12 fixed score combinations.
   Both classes enter supervised fitting. Logistic regression is the simple
   supervised baseline. Isolation Forest fits on up to 5,000 class-0 source
   observations per fold, with a separate set of 2,000 class-0 observations
   for normalizing its score. The supervised learners use the full eligible
   folds, with weighting or internal resampling where specified. The
   original with-S4 arm used its original OCC and supervised selection
   criteria. Its results are archived and reported separately.
3. Express each base score used in a blend as empirical upper-tail evidence
   using only its pooled 2017 out-of-fold scores. For a score `s`, let `b`
   be the number of 2017 scores strictly below it and `n` the 2017 reference
   size. The score is `log((n+1)/(n+1-b))`. This monotone transformation
   puts scores with different numerical scales on comparable rarity scales
   without assuming calibrated probabilities. The pseudocount keeps the
   upper tail finite, and identical scores remain tied. The mean rewards
   evidence across members. The minimum rewards agreement. The maximum
   allows either member to flag unusual observations.
4. Choose the primary configuration by pooled positive-class F1 on the five
   2017 folds. Resolve ties by average precision, lower false-positive rate,
   then stable identifiers. Freeze the score references, component lists,
   F1 cutoff and separate 0.1% development FPR cutoff. The pooled 2017
   F1 is a selection estimate because the same scores calibrate and rank
   candidates. There are 98 positives across the five validation blocks.
5. Assess the fixed choices against all 1,938,690 rows in the 2023 archive,
   including 924 reference positives. Report the 2017 selection separately
   from the highest 2023 F1 observed among candidates. Reconcile the confusion
   matrices with month and distance-from-threshold groups. The 2023 results
   describe retrospective screening at Skibotn. Claims about unseen data
   require a separate test period.

### Reproduce the score-fusion workflow

Use Python 3.12 on Linux and the [shared hash-locked requirements](../S4_Comparative_Manuscript/requirements.txt).
Run from this directory. The quickest route reuses the saved component scores
from the executed 2017–2023 experiments.

```bash
comp=../S4_Comparative_Manuscript
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r "$comp/requirements.txt"
.venv/bin/python pipeline.py \
  --base-run "$comp/runs/tec-roti-2017-to-2023-01" \
  --with-s4-run "$comp/runs/transfer-2017-to-2023-02/with-s4" \
  --output runs/review-01
```

To refit the amplitude-free components from source, supply `--train` and
`--test` in place of `--base-run`. The shared runner verifies the archive
hashes and freezes the new ensemble before opening 2023.

```bash
mkdir -p data
curl -fL https://dataverse.no/api/access/datafile/213437 -o data/2017.zip
curl -fL https://dataverse.no/api/access/datafile/213434 -o data/2023.zip
.venv/bin/python pipeline.py --train data/2017.zip --test data/2023.zip \
  --with-s4-run "$comp/runs/transfer-2017-to-2023-02/with-s4" \
  --output runs/refit-01
```

If the archived with-S4 comparison is unavailable, reproduce it first with
the original transfer runner and a full JDK. Use that output as `--with-s4-run`.

```bash
.venv/bin/python "$comp/run_2017_transfer.py" \
  --train data/2017.zip --test data/2023.zip \
  --arm with-s4 --output runs/with-s4-reproduction
```

Use a new output directory each time. The results ZIP carries the exact
thresholds, report checksum manifest, summary figures and full tables. The
per-observation ensemble scores and frozen numerical tail references remain
in the run directory. The archived runs keep the original per-observation
component scores and reference identities.
