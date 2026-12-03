# Skibotn S4 exclusion and cross-year validation

The [reproduction guide](S4_EXCLUSION_README.md) documents the numbered
pipeline, archive identities, dependencies, and run instructions.

- [Original 2019 one-class experiment](../OCC_Esemble_Anomaly_Detection/)
- [Original 2019 supervised experiment](../Imbalanced_S4_Classification/)
- [Original with-S4 external protocol and audited results](results/2023/)
- [With-S4 and without-S4 comparative results](results/s4-exclusion-01/)
- [Frozen without-S4 thresholds](results/s4-exclusion-01/freeze_before_evaluation.json)

The public package contains curated numerical evidence and the visual result
report. Raw archives are obtained from the original data provider. The pipeline
recreates per-observation scores in an ignored run directory. The optional
manuscript revision utility expects the author's source DOCX.
