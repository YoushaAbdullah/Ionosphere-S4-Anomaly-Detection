# Unified Skibotn S4 screening

Use [pipeline.py](pipeline.py) for the active combined experiment and
[README.md](README.md) for reproduction. Keep the historical OCC, supervised
and comparative sources available because the combined pipeline calls their
original implementations and compares their executed evidence.

The latest run uses `pipeline.py seasonal-transfer`. Apply September–April,
08:00–24:00 archive time in each partition. Fit on 2014–2019, freeze on
2020–2021, and score 2022 and 2023 separately. The timing audit fixes the
eligible date-hour counts. See [SEASONAL_TRANSFER.md](SEASONAL_TRANSFER.md)
for reproduction and [ARCHITECTURE.md](ARCHITECTURE.md) for the code and
data flow.

## Earlier workflows

The study measures retrospective Skibotn reference-threshold screening.
Preserve corrected S4 ≥ 0.20 as the reference, exclude all S4-derived inputs
from the primary candidate families, and retain the with-S4 reference benchmark
for context. Use calendar-year 2017 for fitting and five expanding date folds.
Freeze score calibration, candidates and both thresholds before the 2023
assessment. Keep the F1 and 0.1% FPR rules visible in separate rows. The 2023
archive was already examined. Preserve the highest observed 2023 configuration
as an exploratory finding and identify the choice made using 2017 separately.
Keep all results and write new runs to an unused ignored directory.

For the matched TEC and ROTI complete-case review, see
`COMPLETE_CASE.md` in the original working checkout. Calculate five-minute ROTI before
filtering rows, retain only valid TEC and ROTI, then compare matched arms
with and without corrected S4. Freeze both thresholds on the five 2017
folds before the 2023 assessment. Report coverage by reference class and
keep the earlier full-archive 2019-trained benchmark in its historical role.

For the 2017-versus-2019 extension, use the archived folds for each
development year and match the 2023 observation IDs across all four
year and feature combinations. Keep the later 2019 holdout separate.
`compare_complete_case_years.py` audits the frozen decisions and builds
the four-way visual review from the two numerical runs.

The full-cohort extension uses `complete_case.py --no-tec-roti` for each
development year, followed by the same four-way reporting command. It
keeps every observation from the original quality-screened partitions.
Exclude TEC and ROTI from both feature arms and preserve corrected S4
as the reference measurement and the only added predictor in the with-S4 arm.

For the independently calibrated comparison, see
`CALIBRATION.md` in the original working checkout. Fit through the third archived 2017
validation block, calibrate on the last two blocks, then score 2023
with those same fitted objects. Keep the F1 and FPR cutoffs separate.
Report the prior pooled F1 cutoff on the same fitted scores to isolate
the cutoff effect and identify the prior full-2017 fit separately.
