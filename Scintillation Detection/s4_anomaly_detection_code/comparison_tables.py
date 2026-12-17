"""Shared model labels and comparison tables for Skibotn reports."""

import matplotlib

matplotlib.use("Agg")

from model_scoring import MCC_NAMES, OCC_NAMES
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {
    "BRF_all_features": "Balanced Random Forest",
    "Easy_depth2": "EasyEnsemble",
    "XGB_sqrt_weight": "Weighted XGBoost",
    "Logistic_balanced": "Logistic regression",
    "LOF|BASE": "Local Outlier Factor",
    "OCSVM|BASE": "One-Class SVM",
    "IFOREST|BASE": "Isolation Forest",
    "IFOREST|PCA": "Isolation Forest PCA",
    "IFOREST|GA_K100": "Isolation Forest GA",
    "IFOREST_PCA_GA_pair": "Isolation Forest PCA–GA pair",
    "OCC_base_trio": "One-class base trio",
}
PALETTE = {"without S4": "#0b796d", "with S4": "#315692"}
INK = "#172940"
GROUPS = {"OCC": OCC_NAMES, "MCC": MCC_NAMES}
ARMS = ("without S4", "with S4")
FIELDS = ("TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "FPR",
          "Accuracy", "Average_Precision", "ROC_AUC", "threshold")
BASE = "#e8eff5"
LIGHT = "#f5f8fb"


def f1_str(value, positives):
    return "—" if not positives or pd.isna(value) else f"{value:.4f}"


def result_page(metrics, frozen, pop, family, rule, *, cohorts,
                selection_key, selection_label, titles):
    names = GROUPS[family]
    cells = tuple((cohort, arm) for cohort in cohorts for arm in ARMS)
    frame = metrics.loc[metrics.Threshold_Method.eq(rule)]
    grid = frame.set_index(["Cohort", "Feature_set", "Model"]).sort_index()
    figure, axis = plt.subplots(figsize=(13, 6.5), layout="constrained")
    axis.axis("off")
    labels = ["Model", *(f"{cohort}\n{arm.title()}" for cohort, arm in cells)]
    data = []
    for model in names:
        row = [NAMES[model]]
        for cohort, arm in cells:
            result = grid.loc[cohort, arm, model]
            star = "*" if frozen[selection_key][arm][family] == model else ""
            score = f1_str(result.F1, result.TP + result.FN)
            row.append(
                f"F1 {score}{star}\n"
                f"{int(result.TP):,} caught  ·  {int(result.FP):,} false alarms\n"
                f"{int(result.FN):,} missed"
            )
        data.append(row)
    table = axis.table(cellText=data, colLabels=labels, cellLoc="center",
                       colWidths=[.22, .195, .195, .195, .195],
                       bbox=[.005, .19, .99, .66])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_facecolor(INK if c == 0 else PALETTE[cells[c - 1][1]])
            cell.set_text_props(weight="bold", color="white")
        else:
            cell.set_facecolor(LIGHT if r % 2 == 0 else BASE)
            if c:
                cohort, arm = cells[c - 1]
                val = grid.loc[cohort, arm, names[r - 1]]
                maximum = grid.loc[(cohort, arm), :].reindex(names)["F1"].max()
                if val.TP + val.FN and val.F1 == maximum:
                    cell.set_facecolor("#d1e9e5")
                    cell.set_text_props(weight="bold")
        if c == 0:
            cell.set_text_props(ha="left")
    axis.text(.01, .94, f"{family} · {titles[rule]}",
              fontsize=20, weight="bold", color=INK)
    counts = "  ·  ".join(f"{r.cohort}: {r.positives} exceedances" for r in pop.itertuples())
    axis.text(.01, .115, counts + f"   |   * selected on {selection_label} validation F1",
              fontsize=10, color=INK)
    axis.text(.01, .055, "Green cells show the highest observed F1 within each column.",
              fontsize=10, color="#49617b")
    return figure
