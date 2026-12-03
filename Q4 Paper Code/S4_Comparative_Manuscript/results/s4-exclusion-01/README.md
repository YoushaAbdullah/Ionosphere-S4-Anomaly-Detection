# Skibotn S4 predictor-exclusion results

The 2019 and 2023 outcomes cover all configurations and fixed operating rules.
See the [reproduction guide](../../S4_EXCLUSION_README.md), the
[metrics](all_metrics.csv), the [2023 error groups](2023_error_breakdowns.csv),
and the [figures](visual_results.pdf).

At the frozen 2023 CV-F1 rule, the original Balanced Random Forest with S4
detected all 924 positives with 11 false positives and no misses (F1 0.9941).
The forest trained without S4 caught none of the 924 positives and raised 11
false positives. The best observed no-S4 F1 was 0.0167 for the homogeneous
Isolation Forest BASE/PCA/J48 trio, with 69 detections, 7,277 false positives
and 855 misses. The highest no-S4 F1 in the historical 2019 cohort was 0.4087
for Balanced Random Forest.

At the separate frozen CV-FPR rule, the original EasyEnsemble detected all
924 positives and raised 1,316 false positives, the fewest among the original
supervised models. Thresholds were fixed from 2019 development before scoring
either evaluation cohort. These are retrospective comparisons for this station
and S4-derived reference.
