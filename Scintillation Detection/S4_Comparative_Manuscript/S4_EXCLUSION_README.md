# Reproduce the Skibotn S4 predictor-exclusion study

The experiment measures retrospective agreement with a corrected S4 ≥ 0.20
reference at Skibotn. The new arm removes corrected S4 and every predictor
derived from it. It repeats the two original learning regimes, adds logistic
regression and compares the results with the archived with-S4 arm.

[Original 2019 one-class benchmark](../OCC_Esemble_Anomaly_Detection/README.md)
· [Original 2019 supervised benchmark](../Imbalanced_S4_Classification/README.md)
· [Original separate-year validation protocol](external_validation_plan.json)

## Files and numbered steps

| File | Responsibility |
|---|---|
| `pipeline.py` | Entry point with six numbered, commented steps. |
| `data.py` | Verifies both ZIPs, runs inherited preparation, and checks the exact 2019 row identities and 2023 coverage. |
| `features.py` | Defines the eight permitted predictors and strips reference-amplitude fields. |
| `splits.py` | Reconstructs the five expanding development folds and checks them against both original archives. |
| `training.py` | Fits the development folds, selects settings, calibrates both thresholds, and refits once on development. |
| `occ_adapter.py` | Uses the checksum-pinned Study III source and removes its mandatory S4 selector constraint. |
| `evaluation.py` | Aligns scores, verifies decisions, replays 2023 with-S4 scores, and computes error breakdowns. |
| `reporting.py` | Produces side-by-side comparison tables and the review figures from verified outputs. |
| `verify_exclusion.py` | Independently recomputes the new arm from the saved score files and checks error totals. |
| `revise_submission.py` | Updates an explicit Word source draft with the verified ablation results, figure panels, heading and author order. |
| `package_submission.py` | Packages verified code and tables separately from the large score vectors. |
| `external_validation.py` | Reconstructs the original with-S4 2023 score archive from the frozen 2019 choices if the results are unavailable locally. |
| `verify_external.py` | Verifies the original with-S4 2023 scores and compares their resulting metrics with archived results. |

## Reproduce from source

Use Linux x86-64, Python 3.12 and a full JDK 21. Use the existing lockfiles
and allow enough disk for the two input ZIPs and several GB of score files.
No GPU is required. Run from below `Scintillation Detection/S4_Comparative_Manuscript`.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-writing.txt
mkdir -p data
curl -fL https://dataverse.no/api/access/datafile/213435 -o data/2019.zip
curl -fL https://dataverse.no/api/access/datafile/213434 -o data/2023.zip

# Run once if runs/external-2023-01/ is absent.
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -u external_validation.py
.venv/bin/python -u verify_external.py

# Use a new output path for each exclusion run.
.venv/bin/python -u pipeline.py \
  --archive-2019 data/2019.zip --archive-2023 data/2023.zip \
  --published-2023 runs/external-2023-01 --output runs/s4-exclusion-01

# Optional: supply your equation-bearing source draft at the path below.
.venv/bin/python revise_submission.py \
  --source S4_Reference_Audit_Manuscript.docx \
  --results runs/s4-exclusion-01 \
  --destination runs/s4-exclusion-01/revised_manuscript.docx
```

To reproduce the PDF proof on the reference environment, install Pandoc,
XeLaTeX and the DejaVu Serif and DejaVu Math TeX Gyre fonts. The editable
DOCX retains the journal manuscript styles.

```bash
pandoc runs/s4-exclusion-01/revised_manuscript.docx --standalone \
  --pdf-engine=xelatex -V geometry:margin=.8in -V fontsize=10pt \
  -V mainfont='DejaVu Serif' -V mathfont='DejaVu Math TeX Gyre' \
  -o runs/s4-exclusion-01/revised_manuscript.pdf
.venv/bin/python verify_exclusion.py runs/s4-exclusion-01
.venv/bin/python package_submission.py runs/s4-exclusion-01
```

The original and public 2019 downloads have different ZIP hashes. Both have
the same usable CSV payloads and verified prepared row identities. The
pipeline accepts either audited archive and records its actual checksum.
The historical OCC and supervised runners individually require the original
archive, as documented in their own guides. The commands above run unchanged
in Codex Cloud and in a Colab runtime with the specified Python/JDK versions.

If execution stops after the combined freeze and before either assessment opens,
repeat the command with `--continue-from-freeze`. It checks saved inputs, folds,
feature provenance and the OCC freeze before allowing the deterministic refit.

## Scientific choices and checks

- The fitted and archived arms share the exact five development folds and
  held-out rows. Neither assessment period is a newly collected prospective
  test. The 2023 ZIP contains a 2024-01-01 entry under the provider clock.
- OCC fits use up to 5,000 earlier normal rows and a disjoint normalization
  sample of up to 2,000 normal rows. The supervised candidates use both classes
  and the complete earlier training pool before their own balancing. OCC
  selections use ROC-AUC and supervised family selections use average precision.
- PCA uses all eight supplied predictors in the exclusion arm, retaining 80%
  variance. GA allows any nonempty subset. If its search generates an empty
  mask, a deterministic first-column repair permits fitting. If a J48 stump
  has no splits, use all eight inputs rather than fitting a zero-column
  model. The fitting estimators and seed schedule are reused from the archive.
- The OCSVM score evaluates the fitted RBF decision function with bounded
  vectorized batches for runtime. It checks a deterministic sample against
  libsvm for each fit and rejects discrepancies beyond the recorded tolerance.
  Floating-point summation order can affect exact ties.
- Logistic regression applies fold-local median imputation and scaling before
  class-balanced fitting. It gives a simple linear comparator with the same
  predictor and fold information as the other supervised models.
- The pooled development F1 rule and the 0.1% false-positive-rate rule answer
  separate questions. Both are frozen separately for every fitted configuration
  and can have very different achieved false-positive rates on held-out data.
- Save the exact model identifiers. The top-10 OCC pool is selected separately
  by feature arm, so its members can differ. Supervised family representatives
  can also have different settings after exclusion.
- The direct corrected S4 cutoff checks the reference independently of the
  model predictors. This check agrees perfectly by construction.
- Error groups preserve all observed rows, including spillover into January
  2024 and zero-observation months. Signed distances use half-open bins with
  a cut at zero. The FPR denominator is the number of reference negatives.
  The miss-rate denominator is the number of reference positives.
- The 2019 with-S4 metrics come from the archived GitHub results. The 2023
  with-S4 metrics and error groups are recomputed from the original score
  vectors. No original results are overwritten.

## Output guide

- `all_metrics.csv` contains every configuration and operating rule.
- `side_by_side.csv` places matched families and the logistic baseline beside
  each other. `all_model_pairs.csv` pairs exact model identifiers, with empty
  cells for arm-specific selections. The rule-specific CSVs and report PDF
  give compact views.
- `freeze_before_evaluation.json` contains every without-S4 threshold and
  operator, selected model setting and OCC ensemble member.
- `2023_error_breakdowns.csv` contains all group counts for the two main rules.
- `without_s4_scores_*.npz` and `observations_*.csv.gz` contain the full
  exclusion-arm observation IDs, scores and outcomes. Thresholds and operators
  reconstruct the individual decisions without duplicated prediction tables.
- `development_scores.csv.gz`, `time_folds.csv`, `feature_lineage.json`,
  `input_checksums.json`, selector records and `verification.json` document
  the run provenance and checks.

The completed run is recorded in [results/s4-exclusion-01](results/s4-exclusion-01/README.md).
The curated table has 1,098 metric rows and the 2023 error table has 6,302 rows.
