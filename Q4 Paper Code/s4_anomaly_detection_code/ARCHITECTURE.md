# Seasonal Skibotn screening architecture

[`pipeline.py seasonal-transfer`](pipeline.py) runs the numerical experiment
followed by report generation. The [seasonal reproduction guide](SEASONAL_TRANSFER.md)
covers archive placement, the Python environment, and the run command.

```mermaid
flowchart TD
    A["Annual ZIPs and audited date-hour counts"] --> B["Verify inputs and prepare 2014–2019 fit and 2020–2021 validation"]
    B --> C["Fit normal-only OCC and both-class supervised models in each input arm"]
    C --> D["Select models and write frozen validation cutoffs"]
    D --> E["Load and score the 2022 and 2023 tests separately"]
    E --> F["Replay confusion counts and build the report"]
```

## Execution order

| Step | Code | Inputs and outputs |
| --- | --- | --- |
| 1. Prepare | [`seasonal_inputs.py`](seasonal_inputs.py) | Verifies ZIP hashes against the timing inventory, reuses the OCC notebook loading and quality-screen cells, applies the seasonal window, and matches audited date-hour totals. |
| 2. Fit | [`seasonal_transfer.py`](seasonal_transfer.py), [`occ_adapter.py`](../S4_Comparative_Manuscript/occ_adapter.py), [supervised fitting helpers](../S4_Comparative_Manuscript/tec_roti_experiment/experiment.py) | Fits the models on 2014–2019 and saves their 2020–2021 validation scores for each feature arm. The shared helpers handle training-only preprocessing and batched scoring. |
| 3. Freeze | [`model_scoring.py`](model_scoring.py), [`seasonal_transfer.py`](seasonal_transfer.py) | Computes each model’s validation-F1 and nominal 0.1% FPR cutoffs. Writes the selected models, thresholds and operators, feature lists, cohort expectations, and input and source hashes to `numerical/freeze_before_assessment.json`. |
| 4. Score | [`model_scoring.py`](model_scoring.py), [`evaluation.py`](../S4_Comparative_Manuscript/evaluation.py) | Reuses the captured fits to score 2022 and 2023 separately. Saves scores and observation keys, verifies the direct S4 cutoff, and reconciles monthly and signed-distance errors with the overall confusion counts. |
| 5. Report | [`seasonal_transfer_report.py`](seasonal_transfer_report.py), [`comparison_tables.py`](comparison_tables.py) | Replays saved validation and test decisions, computes F1 intervals from 2,000 resamples of observed dates, and builds the PDF, figures, tables, verification record, and ZIP under `report/`. |

## Predictors and model design

- **Reference and feature arms.** The original receiver screening and corrected
  S4 calculation establish the label at corrected S4 ≥ 0.20. The without-S4
  arm uses L1 and L2 carrier-to-noise densities, sine and cosine of satellite
  azimuth, elevation, and the mean and standard deviation of carrier divergence.
  The with-S4 arm adds corrected S4. The shared feature lists and model
  configurations are defined in [`model_scoring.py`](model_scoring.py).
- **One-class models.** LOF, One-Class SVM, and base Isolation Forest fit on
  up to 5,000 date-sampled training normals. Isolation Forest also runs on PCA
  and GA-selected representations. A separate sample of up to 2,000 training
  normals supports score normalization. The PCA–GA pair and base trio
  average their members’ normalized scores.
- **Supervised models.** Weighted XGBoost, Balanced Random Forest, EasyEnsemble,
  and class-weighted logistic regression use both reference classes from the
  eligible training pool. Model-specific weighting or resampling occurs during
  fitting. The logistic model supplies a simple supervised baseline.
- **Selection.** The model highlighted for each family and input arm is chosen
  on 2020–2021 F1, with average precision and model name as tie-breakers.
  Each model’s own thresholds and the fitted objects are reused in both tests.
  The CSV identifiers `CV_F1` and `CV_FPR_0.1pct` denote the two seasonal
  validation rules.

## Files to use for review

| Location | What it contains |
| --- | --- |
| [`results/seasonal-transfer-audit/`](results/seasonal-transfer-audit/archive_inventory.csv) | Archive fingerprints and aggregate date-hour counts required by the runner. |
| [`results/seasonal-transfer-02/`](results/seasonal-transfer-02/README.md) | Archived report, tables, frozen decisions, and verification record. |
| `runs/<new-run>/numerical/` | Local scores, observation IDs and reference labels, validation metrics, frozen decisions, and assessment results. |
| `runs/<new-run>/report/` | Local visual report and tables, checksums, and downloadable ZIP. |

The seasonal dispatch calls the seasonal runner and report directly. Shared
helpers provide model scoring and table rendering across workflows. Earlier
experiment runners are separate entry points.
