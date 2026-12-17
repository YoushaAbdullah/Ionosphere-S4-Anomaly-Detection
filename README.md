# Ionosphere S4 research

## Obelisk Hill GNSS amplitude-proxy study

The [HKOH pilot and reproduction notes](Scintillation%20Detection/HKOH_RINEX_Pilot/README.md)
identify the executable package for the one-class, supervised and persistence
comparison on the 2024 and 2026 SatRef archives.

## Latest experiment

The [Skibotn seasonal transfer study](Scintillation%20Detection/s4_anomaly_detection_code/README.md)
compares seven one-class configurations and four supervised models with and
without corrected S4. It fits on 2014–2019, freezes thresholds on 2020–2021,
and scores 2022 and 2023 separately. Every partition uses September–April,
08:00–24:00 on the archive clock. Both feature arms omit TEC and ROTI.

[Run instructions](Scintillation%20Detection/s4_anomaly_detection_code/SEASONAL_TRANSFER.md) ·
[Code architecture](Scintillation%20Detection/s4_anomaly_detection_code/ARCHITECTURE.md) ·
[Visual report](Scintillation%20Detection/s4_anomaly_detection_code/results/seasonal-transfer-02/visual_report.pdf) ·
[Results and frozen thresholds](Scintillation%20Detection/s4_anomaly_detection_code/results/seasonal-transfer-02/README.md)

## Earlier experiments

The unified workflow also includes the five-fold 2017 score-fusion analysis
and the 2017-to-2023 calendar-matched comparison. Each uses its own
chronological protocol.

The **[comparative manuscript and frozen 2023 evaluation](https://github.com/YoushaAbdullah/Ionosphere-S4-Anomaly-Detection/blob/624d495058ea17897d62a8c196365f876983ccd3/Q4%20Paper%20Code/S4_Comparative_Manuscript/README.md)**
keeps the cross-year analysis, editable paper draft, five research concepts,
scientific figures and external-validation audit together in a separate directory.
It imports the 2019 choices without changing either original experiment.

A separate **[supervised imbalance-learning experiment](Scintillation%20Detection/Imbalanced_S4_Classification/README.md)**
has been executed: class-weighted XGBoost, Balanced Random Forest and
EasyEnsemble, with the same nine predictors and date protocol as OCC. All three
use both classes for fitting. [Executed notebook, HTML and validation](Scintillation%20Detection/Imbalanced_S4_Classification/results/2019/README.md)
are available; the final period is a historical holdout, not genuinely untouched.
Its code and documentation are kept
in its own directory, and the OCC benchmark below is unchanged.

The **[OCC Ensemble Anomaly Detection benchmark](Scintillation%20Detection/OCC_Esemble_Anomaly_Detection/README.md)**
adapts Study III to compare one-class models and ensembles on the 2019 SKN GNSS data.

The 2019 OCC benchmark keeps its code, dependencies, tests and executed results together.

```text
Scintillation Detection/OCC_Esemble_Anomaly_Detection/
```

- [Project overview and local / Codex Cloud / Colab instructions](Scintillation%20Detection/OCC_Esemble_Anomaly_Detection/README.md)
- [Source notebook](Scintillation%20Detection/OCC_Esemble_Anomaly_Detection/scintillation_anomaly_detection.ipynb)
- [Executed 2019 notebook and results](Scintillation%20Detection/OCC_Esemble_Anomaly_Detection/results/2019/README.md)
- [Dataset and provenance](Scintillation%20Detection/OCC_Esemble_Anomaly_Detection/docs/DATASET.md)
- [Persistent Codex project context](Scintillation%20Detection/OCC_Esemble_Anomaly_Detection/PROJECT_CONTEXT.md)
- [Citation](Scintillation%20Detection/OCC_Esemble_Anomaly_Detection/CITATION.cff)

From the repository root:

```bash
cd "Scintillation Detection/OCC_Esemble_Anomaly_Detection"
python verify_results.py
# After installing requirements.txt and obtaining the original data:
python run_experiment.py --data data/2019.zip --check-only
```

The workflow uses five-fold time-series cross-validation over complete dates. The 2019 final period remains a historical reproduction benchmark; genuinely new data is reserved for a future untouched test. Corrected S4 is both a mandatory predictor and the source of the reference label, so results measure reference agreement rather than independently confirmed physical events.

Codex instructions use the standard plural filename **`AGENTS.md`**. The root [AGENTS.md](AGENTS.md) is the single instruction entry point and routes future sessions to the experiment's `PROJECT_CONTEXT.md` guide. Open this repository/version and reference the experiment path; a chat URL alone does not synchronize chat history into an IDE extension.
