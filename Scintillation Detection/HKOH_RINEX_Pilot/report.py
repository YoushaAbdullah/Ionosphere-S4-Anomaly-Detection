"""Make an aggregate visual report for the HKOH pilot."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent / "runs/autumn-equinox-01"


def main():
    results = pd.read_csv(OUT/"test_metrics.csv")
    alternate = pd.read_csv(OUT/"alternate_test_metrics.csv")
    support = pd.read_csv(OUT/"support.csv")
    errors = pd.read_csv(OUT/"test_errors.csv")
    verification = json.loads((OUT/"verification.json").read_text())
    low, high = verification["paired_xgb_history_f1_gain_95pct_date_interval"]
    colors = ["#6b7d91", "#127a69"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.spines.top":False,
                         "axes.spines.right":False, "font.size":10})
    with PdfPages(OUT/"HKOH_Pilot_Results.pdf") as pdf:
        fig, axs = plt.subplots(2, 1, figsize=(9,8.2), height_ratios=[2.1,1])
        fig.subplots_adjust(top=.84, bottom=.11, hspace=.62, left=.27, right=.94)
        fig.text(.09,.94,"Earlier signal history improves HKOH proxy screening",fontsize=17,weight="bold")
        fig.text(.09,.90,"HKOH · 16–29 September · fit 2022 · threshold selection 2023 · test 2024",
                 fontsize=10,color="#42566a")
        data = results[results.Threshold_Method.eq("CV_F1") &
                       results.Feature_set.isin(["summary","history"])]
        models = data[data.Feature_set.eq("history")].sort_values("F1").Model
        for idx, arm in enumerate(("summary","history")):
            r = data[data.Feature_set.eq(arm)].set_index("Model").loc[models]
            y = np.arange(len(r)) + (idx-.5)*.35
            axs[0].barh(y,r.F1,height=.31,color=colors[idx],label=("Earlier C/N₀ summaries" if not idx else "Plus 5/10-min variability"))
            axs[0].errorbar(r.F1,y,xerr=[r.F1-r.F1_low,r.F1_high-r.F1],fmt="none",ecolor="#24394c",capsize=2)
        axs[0].set(yticks=np.arange(len(models)), yticklabels=models,xlim=(0,1),xlabel="2024 F1 at frozen validation-F1 cutoff")
        axs[0].legend(loc="lower right",frameon=False)
        s = 100*support.positives/support.observations
        bars = axs[1].bar(["2022 fit","2023 validation","2024 test"],s,color=["#9bb7b1","#9bb7b1",colors[1]])
        axs[1].bar_label(bars,labels=[f"{x:,}/{n:,} ({pct:.2f}%)" for x,n,pct in zip(support.positives,support.observations,s)],padding=3)
        axs[1].set(ylabel="Proxy positives (%)",ylim=(0,7.5))
        fig.text(.09,.034,f"Whole-date 95% intervals. Paired boosting F1 gain interval {low:.3f}–{high:.3f}.\n"
                 "The proxy is derived from 1 Hz GPS L1 C/N₀. The reference differs from Skibotn instrument-corrected S4.",
                 fontsize=9,color="#42566a")
        pdf.savefig(fig); plt.close(fig)
        fig, axs = plt.subplots(2,1,figsize=(9,8.2))
        fig.subplots_adjust(top=.85,bottom=.10,hspace=.58,left=.14,right=.94)
        fig.text(.08,.94,"The improvement persists under alternate targets",fontsize=17,weight="bold")
        fig.text(.08,.90,"Weighted XGBoost and the chronology used in the primary pilot",fontsize=10,color="#42566a")
        a = alternate[alternate.Model.eq("Weighted XGBoost") & alternate.Threshold_Method.eq("CV_F1")]
        b = data[data.Model.eq("Weighted XGBoost")].assign(Target="0.20 proxy")
        combo = pd.concat([b,a]).pivot(index="Target",columns="Feature_set",values="F1")
        combo = combo.loc[["0.20 proxy","0.30 proxy","two consecutive 0.20 minutes"]]
        combo.index = ["S4 proxy ≥0.20","S4 proxy ≥0.30","Two consecutive ≥0.20"]
        combo[["summary","history"]].plot.bar(ax=axs[0],color=colors,rot=0)
        axs[0].set(ylim=(0,1),xlabel="",ylabel="2024 F1")
        axs[0].legend(["Earlier C/N₀ summaries","Plus 5/10-min variability"],frameon=False)
        by_day = errors[errors.arm.eq("history") & errors.model.eq("Weighted XGBoost") &
                        errors.rule.eq("CV_F1") & errors.kind.eq("date")]
        xt = np.arange(len(by_day))
        axs[1].bar(xt,by_day.TP,color=colors[1],label="Detected positives")
        axs[1].bar(xt,by_day.FN,bottom=by_day.TP,color="#becbcc",label="Misses")
        axs[1].plot(xt,by_day.FP,color="#a35129",marker="o",markersize=3,label="False positives")
        axs[1].set(xticks=xt,xticklabels=by_day.group.str[-2:],xlabel="September 2024 date",ylabel="Satellite-minutes")
        axs[1].legend(frameon=False)
        fig.text(.08,.037,"Each target has its own frozen 2023 cutoff. The persistence analysis shifts the feature window back\n"
                 "by one minute to prevent overlap. A small number of test days carry most positive minutes.",
                 fontsize=9,color="#42566a")
        pdf.savefig(fig); plt.close(fig)


if __name__ == "__main__":
    main()
