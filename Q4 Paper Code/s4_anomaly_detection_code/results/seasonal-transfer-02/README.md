# Seasonal Skibotn OCC and supervised cross-year comparison

[Visual report](visual_report.pdf) · [Full test metrics](all_test_metrics.csv)
· [OCC comparison](OCC_side_by_side.csv) · [Supervised comparison](MCC_side_by_side.csv)

The run applied the September–April, 08:00–24:00 archive-clock rule across
fit years 2014–2019, validation years 2020–2021, and separate 2022 and 2023 tests.
Corrected S4 ≥ 0.20 defined the reference. The two input arms use identical
observations and omit TEC and ROTI. The with-S4 arm measures agreement with the
reference derived from corrected S4. The study is retrospective.

[Validation metrics](calibration_metrics.csv) and the [frozen
manifest](freeze_before_assessment.json) document the model choices and
thresholds. [Verification](verification.json) records 132 saved-score confusion
matrix checks. [Cohort support](cohort_support.csv), [daily confusion
counts](daily_confusion_counts.csv), and [error groups](error_breakdowns.csv)
document exposure and errors. The summary distinguishes validation-selected
models from the highest observed test F1.

The [reproduction guide](../../SEASONAL_TRANSFER.md) links the seasonal runner
and timing audit. The full per-observation scores remain in the execution
workspace. The raw inputs are available through the data provider. The
2019-development manuscript benchmark is a separate experiment.
