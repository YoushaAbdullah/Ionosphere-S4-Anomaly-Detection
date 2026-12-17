"""Fit separate model families and freeze both operating points on 2023."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "s4_anomaly_detection_code"))
from model_scoring import thresholds  # noqa: E402
from evaluation import decisions  # noqa: E402
from imbalance_pipeline import Config, candidates  # noqa: E402
from tec_roti_experiment.experiment import fit_supervised_model  # noqa: E402
from training import BASELINE  # noqa: E402

OUT = ROOT / "runs/autumn-equinox-01"
ARMS = {
    "summary": ["elevation", "az_sin", "az_cos", "l1_previous_mean", "l2_previous_mean"],
    "history": ["elevation", "az_sin", "az_cos", "l1_previous_mean", "l2_previous_mean",
                "l1_sd5", "l1_sd10", "l2_sd5", "l2_sd10"],
    "proxy control": ["elevation", "az_sin", "az_cos", "l1_previous_mean", "l2_previous_mean",
                      "s4_proxy"],
}
OCC = {
    "Isolation Forest": lambda: IsolationForest(
        n_estimators=100, max_samples=256, random_state=42, n_jobs=2),
    "One-Class SVM": lambda: OneClassSVM(nu=.5, gamma="auto"),
    "Local Outlier Factor": lambda: LocalOutlierFactor(n_neighbors=25, novelty=True, n_jobs=2),
}
SPECS = {s["name"]: s for s in [*candidates(), BASELINE]}
SUP = {
    "Weighted XGBoost": "XGB_sqrt_weight",
    "Balanced Random Forest": "BRF_all_features",
    "EasyEnsemble": "Easy_depth2",
    "Logistic regression": BASELINE["name"],
}


def fit(arm, frame):
    cols = ARMS[arm]
    normals = frame[frame.LABEL.eq(0)]
    normals = normals.loc[sorted(normals.sample(n=min(len(normals), 5000), random_state=42).index)]
    fitted = {}
    candidate = SUP if arm != "proxy control" else {"Balanced Random Forest": SUP["Balanced Random Forest"]}
    for name, spec in candidate.items():
        fitted[name] = ("supervised", fit_supervised_model(
            frame, SPECS[spec], replace(Config(), threads=2), cols))
    if arm != "proxy control":
        for name, cls in OCC.items():
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler(), cls())
            fitted[name] = ("one-class", model.fit(normals[cols]))
    return fitted, len(normals)


def scores(arm, fit_models, rows):
    columns = rows[ARMS[arm]]
    return pd.DataFrame({
        name: (-model.decision_function(columns) if family == "one-class"
               else model.predict_proba(columns)[:, 1])
        for name, (family, model) in fit_models.items()
    }, index=rows.index)


def date_ci(frame, test_scores, settings):
    days, group = np.unique(frame.date, return_inverse=True)
    y = frame.LABEL.to_numpy(bool)
    rng = np.random.default_rng(42)
    draws = rng.integers(len(days), size=(2000, len(days)))
    out = []
    for model, item in settings.items():
        for rule, v in item.items():
            sc = test_scores[model].to_numpy()
            alarms = sc >= v["threshold"] if v["operator"] == ">=" else sc > v["threshold"]
            tp, fp, fn, tn = [np.bincount(group, mask, minlength=len(days))[draws].sum(axis=1)
                              for mask in (y & alarms, ~y & alarms, y & ~alarms, ~y & ~alarms)]
            den = 2 * tp + fp + fn
            f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
            out.append((model, rule, *np.quantile(f1, [.025, .975])))
    return pd.DataFrame(out, columns=["Model", "Threshold_Method", "F1_low", "F1_high"])


def main():
    rows = pd.read_csv(OUT / "screening_rows.csv")
    assert not rows.duplicated(["date", "minute_after_11utc", "prn"]).any()
    rows["LABEL"] = rows.s4_proxy.ge(.20).astype("int8")
    rows["year"] = rows.date.str[:4].astype(int)
    support = rows.groupby("year").LABEL.agg(["size", "sum"]).rename(
        columns={"size":"observations", "sum":"positives"})
    support["observed_dates"] = rows.groupby("year").date.nunique()
    support["positive_dates"] = rows[rows.LABEL.eq(1)].groupby("year").date.nunique()
    support["positives_at_0_30"] = rows.s4_proxy.ge(.30).groupby(rows.year).sum()
    support.to_csv(OUT / "support.csv")
    train, val = (rows[rows.year.eq(y)] for y in (2022, 2023))
    assert train.LABEL.nunique() == val.LABEL.nunique() == 2
    snapshots, fitted, validations = {}, {}, []
    for arm in ARMS:
        models, n = fit(arm, train)
        v = scores(arm, models, val)
        cutoffs = thresholds(val.LABEL, v)
        report, _ = decisions(val, v, cutoffs, "2023 validation", arm)
        report["Family"] = report.Model.map({name: f for name, (f, _) in models.items()})
        best = (report[report.Threshold_Method.eq("CV_F1")]
                .sort_values(["F1", "Average_Precision", "Model"], ascending=[False, False, True])
                .groupby("Family").Model.first().to_dict())
        snapshots[arm] = {"cutoffs": cutoffs, "validation_choices": best,
                          "normal_fit_rows": n if arm != "proxy control" else 0}
        fitted[arm] = models
        validations.append(report)
    (OUT / "freeze.json").write_text(json.dumps(snapshots, indent=2) + "\n")
    pd.concat(validations).to_csv(OUT / "validation_metrics.csv", index=False)
    test = rows[rows.year.eq(2024)]
    assessments, breakdowns = [], []
    for arm, models in fitted.items():
        score = scores(arm, models, test)
        cutoffs = snapshots[arm]["cutoffs"]
        report, _ = decisions(test, score, cutoffs, "2024 test", arm)
        report["Family"] = report.Model.map({name: f for name, (f, _) in models.items()})
        report["Validation_selected"] = report.Model.isin(
            snapshots[arm]["validation_choices"].values())
        report = report.merge(date_ci(test, score, cutoffs), on=["Model", "Threshold_Method"])
        assessments.append(report)
        frame = test[["date", "prn", "minute_after_11utc", "s4_proxy", "LABEL"]].join(score)
        frame.to_csv(OUT / f"test_scores_{arm.replace(' ', '_')}.csv.gz", index=False)
        for model, rules in cutoffs.items():
            for rule, info in rules.items():
                predicted = score[model].ge(info["threshold"]) if info["operator"] == ">=" else score[model].gt(info["threshold"])
                audit = test[["date", "LABEL"]].assign(
                    distance=pd.cut(test.s4_proxy-.20, [-np.inf,-.10,-.05,-.02,0,.02,.05,.10,np.inf], right=False),
                    tp=predicted & test.LABEL.eq(1), fp=predicted & test.LABEL.eq(0),
                    fn=~predicted & test.LABEL.eq(1), tn=~predicted & test.LABEL.eq(0),
                )
                for group in ("date", "distance"):
                    tally = audit.groupby(group, observed=True).agg(
                        observations=("LABEL","size"), positives=("LABEL","sum"),
                        TP=("tp","sum"), FP=("fp","sum"), FN=("fn","sum"), TN=("tn","sum")
                    ).rename_axis("group").reset_index()
                    breakdowns.append(tally.assign(arm=arm, model=model, rule=rule, kind=group))
    direct_scores = pd.DataFrame({"Direct proxy cutoff": test.s4_proxy}, index=test.index)
    direct, _ = decisions(test, direct_scores,
                          {"Direct proxy cutoff":{"Reference":{"threshold":.20,"operator":">="}}},
                          "2024 test","reference")
    results = pd.concat([*assessments, direct], ignore_index=True)
    results.to_csv(OUT / "test_metrics.csv", index=False)
    pd.concat(breakdowns).to_csv(OUT / "test_errors.csv", index=False)
    plot(results, support)


def plot(results, support):
    p = results[results.Threshold_Method.eq("CV_F1") & results.Feature_set.isin(["summary", "history"])]
    table = p.pivot(index="Model", columns="Feature_set", values="F1")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    table[["summary", "history"]].plot.barh(ax=axes[0], color=["#66859e", "#d38737"])
    axes[0].set(title="2024 frozen-F1 results", xlabel="F1", ylabel="")
    axes[0].legend(["Earlier summaries", "Plus C/N₀ history"], frameon=False)
    ratio = 100 * support.positives / support.observations
    bars = axes[1].bar(support.index.astype(str), ratio, color="#66859e")
    axes[1].bar_label(bars, labels=[f"{p:,} / {n:,}" for p, n in zip(support.positives, support.observations)], padding=4)
    axes[1].set_ylim(0, max(ratio)*1.22)
    axes[1].set(title="Reference-positive support", ylabel="Proxy positives, %")
    fig.suptitle("HKOH autumn pilot · GPS L1 proxy derived from 1 Hz C/N₀")
    fig.savefig(OUT / "HKOH_Pilot_Visual_Report.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
