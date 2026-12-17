"""Compare one-class, supervised, and combined Skibotn screening in one run."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
COMPARATIVE = ROOT.parent / "S4_Comparative_Manuscript"
sys.path.insert(0, str(COMPARATIVE))
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import read_json, sha256, write_json  # noqa: E402
from evaluation import COUNTS, RULES, decisions, error_audit  # noqa: E402
from imbalance_pipeline import Config, operating_points  # noqa: E402


def main():
    if sys.argv[1:2] == ["seasonal-transfer"]:
        from seasonal_transfer import run as run_seasonal
        from seasonal_transfer_report import report

        parser = argparse.ArgumentParser(
            prog="pipeline.py seasonal-transfer",
            description="Fit and evaluate the audited Skibotn seasonal cohorts.",
        )
        parser.add_argument("--audit", required=True, type=Path)
        parser.add_argument("--output", required=True, type=Path)
        args = parser.parse_args(sys.argv[2:])
        numerical = args.output.resolve() / "numerical"
        run_seasonal(args.audit.resolve(), numerical)
        report(numerical, args.output.resolve() / "report")
        return

    if sys.argv[1:2] == ["calendar-matched"]:
        from calibrate_2017 import run as run_calibration
        from matched_window_report import report

        parser = argparse.ArgumentParser(
            prog="pipeline.py calendar-matched",
            description="Fit, validate and test on calendar-matched windows.",
        )
        parser.add_argument("--train", required=True, type=Path)
        parser.add_argument("--test", type=Path, default=COMPARATIVE / "data/2023.zip")
        parser.add_argument("--prior", required=True, type=Path)
        parser.add_argument("--output", required=True, type=Path)
        args = parser.parse_args(sys.argv[2:])
        run_dir = args.output / "numerical"
        run_calibration(
            args.train, args.test, args.prior, run_dir, matched_window=True,
        )
        report(run_dir, args.output / "report")
        return

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-run", type=Path)
    source.add_argument("--train", type=Path, help="Fit from the 2017 ZIP.")
    parser.add_argument("--test", type=Path, help="Assess the 2023 ZIP.")
    parser.add_argument("--with-s4-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.train is None) != (args.test is None):
        parser.error("--train and --test must be supplied together.")
    run(args.base_run, args.with_s4_run, args.output, args.train, args.test)


def run(base, with_s4, output, train=None, test=None):
    from archive import external_components, load_assessment, load_development
    from ensembles import blend_scores, required_members, tail_evidence

    # 1. Fit or verify the shared component models on the five 2017 folds.
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if train is not None:
        from tec_roti_experiment.pipeline import fit_development

        base = output / "component_run"
        fit = fit_development(train, base)
    identity, source_scores, source_settings, hashes = load_development(
        base, verify_archive=train is None,
    )
    identity.groupby("Fold")["LABEL"].agg(["size", "sum"]).to_csv(
        output / "development_fold_counts.csv"
    )
    (output / "time_folds.csv").write_bytes((base / "time_folds.csv").read_bytes())

    # 2. Put 2017 component scores on a common upper-tail scale and pool them.
    members = required_members()
    reference = {member: np.sort(source_scores[member]) for member in members}
    components = {
        member: tail_evidence(source_scores[member], reference[member])
        for member in members
    }
    pooled = dict(blend_scores(components))
    write_development_scores(output, identity, pooled)

    # 3. Rank candidates by 2017 F1 and freeze both operating points.
    tail_path = output / "development_tail_reference.npy"
    np.save(tail_path, np.column_stack([reference[m] for m in members]))
    frozen = freeze(base, output, identity, pooled, source_settings, hashes)
    manifest = output / "freeze_before_evaluation.json"
    freeze_hash = sha256(manifest)
    print(f"2017 selections frozen: {frozen['primary_selection']}", flush=True)

    # 4. Verify the 2023 row identity and score all frozen candidates.
    if train is not None:
        from tec_roti_experiment.pipeline import score_assessment

        score_assessment(test, base, *fit)
    rows = load_assessment(base, with_s4)
    frozen = read_json(manifest)
    if sha256(tail_path) != frozen["tail_reference_sha256"]:
        raise ValueError("The frozen tail calibration changed.")
    reference = dict(zip(members, np.load(tail_path).T, strict=True))
    calibrated = {
        member: tail_evidence(scores, reference[member])
        for member, scores in external_components(base, rows.index, members)
    }
    metrics, errors = evaluate_blends(output, rows, calibrated, frozen)

    # 5. Replay the direct S4 rule and consolidate the matched reference arms.
    consolidate(base, with_s4, output, rows, metrics, errors, frozen)

    # 6. Verify the freeze and write the reproducible report package.
    if sha256(manifest) != freeze_hash:
        raise ValueError("The frozen protocol changed during assessment.")
    from study_report import package_report

    package_report(output, frozen, freeze_hash, len(rows))


def write_development_scores(output, identity, pooled):
    pd.DataFrame(pooled, index=identity.index).join(identity).to_csv(
        output / "development_ensemble_scores.csv.gz",
        compression={"method": "gzip", "compresslevel": 1},
    )


def freeze(base, output, identity, pooled, source_settings, hashes):
    from ensembles import BLENDS, required_members

    y = identity["LABEL"].to_numpy()
    settings = {}
    for model, score in pooled.items():
        points = operating_points(y, score, Config())
        settings[model] = {
            rule: {"threshold": points[rule], "operator": ">="}
            for rule in RULES
        }
    development, _ = decisions(
        identity, pooled, settings, "2017_OOF", "score_fusion",
    )
    archived = pd.read_csv(base / "development_metrics.csv")
    combined = pd.concat([archived, development], ignore_index=True)
    combined.to_csv(output / "development_metrics.csv", index=False)
    ranking = combined.loc[combined["Threshold_Method"].eq("CV_F1")]
    ranking = ranking.sort_values(
        ["F1", "Average_Precision", "FPR", "Feature_set", "Model"],
        ascending=[False, False, True, True, True],
    )
    ranking.to_csv(output / "development_ranking.csv", index=False)
    winner = ranking.iloc[0][["Feature_set", "Model"]].to_dict()
    blend_winner = ranking.loc[ranking["Feature_set"].eq("score_fusion")].iloc[0]
    frozen = {
        "primary_selection": winner,
        "best_fusion_on_development": blend_winner["Model"],
        "selection": "2017 pooled out-of-fold positive-class F1",
        "training_observations": 517778,
        "training_positives": 1007,
        "development_oof_rows": len(identity),
        "development_oof_positives": int(y.sum()),
        "reference": {"threshold": .20, "operator": ">="},
        "base_freeze_sha256": sha256(base / "freeze_before_evaluation.json"),
        "development_source_sha256": hashes,
        "base_settings": source_settings["settings"],
        "base_features": source_settings["arms"],
        "tiebreak": ["average precision", "FPR", "feature set", "model"],
        "blends": {name: asdict(blend) for name, blend in BLENDS.items()},
        "tail_reference_members": required_members(),
        "tail_reference_sha256": sha256(
            output / "development_tail_reference.npy"
        ),
        "thresholds": settings,
    }
    write_json(output / "freeze_before_evaluation.json", frozen)
    return frozen


def evaluate_blends(output, rows, components, frozen):
    from ensembles import blend_scores

    metrics, errors = [], []
    scores = output / "ensemble_scores"
    scores.mkdir()
    np.save(scores / "row_id.npy", rows.index.to_numpy())
    for name, values in blend_scores(components):
        path = scores / f"{name}.npy"
        np.save(path, values)
        table, groups = decisions(
            rows, {name: np.load(path, mmap_mode="r")},
            {name: frozen["thresholds"][name]},
            "2023", "score_fusion", breakdown=True,
        )
        metrics.append(table)
        errors.append(groups)
        print(f"Replayed frozen decisions for {name}", flush=True)
    table, groups = pd.concat(metrics), pd.concat(errors)
    error_audit(table, groups)
    return table, groups


def consolidate(base, with_s4, output, rows, metrics, errors, frozen):
    left_folds = pd.read_csv(base / "time_folds.csv")
    right_folds = pd.read_csv(with_s4 / "time_folds.csv")
    pd.testing.assert_frame_equal(left_folds, right_folds)

    reference, _ = decisions(
        rows, {"Direct_S4_cutoff": rows["Corrected_S4"].to_numpy()},
        {"Direct_S4_cutoff": {"Reference": frozen["reference"]}},
        "2023", "reference_only",
    )
    if reference[["FP", "FN"]].to_numpy().any():
        raise ValueError("Direct S4 threshold does not match the reference.")
    archived = [pd.read_csv(run / "external_metrics.csv").assign(
        Provenance="archived_model")
        for run in (base, with_s4)]
    for table in archived:
        np.testing.assert_array_equal(table[["TP", "FN"]].sum(axis=1), 924)
        np.testing.assert_array_equal(table[list(COUNTS)].sum(axis=1), len(rows))
    archived[1] = archived[1].loc[
        ~archived[1]["Model"].eq("Direct_S4_cutoff")
    ]
    combined = pd.concat(
        [*archived, metrics.assign(Provenance="executed_fusion"),
         reference.assign(Provenance="replayed_reference")],
        ignore_index=True,
    )
    combined.to_csv(output / "assessment_metrics.csv", index=False)
    breakdowns = [pd.read_csv(run / "external_error_breakdowns.csv")
                  for run in (base, with_s4)]
    errors = pd.concat([*breakdowns, errors], ignore_index=True)
    error_audit(combined, errors)
    errors.to_csv(output / "assessment_error_breakdowns.csv", index=False)
    write_json(output / "assessment_sources.json", {
        "base": str(base.resolve()), "with_s4": str(with_s4.resolve()),
        "with_s4_frozen_sha256": sha256(
            with_s4 / "freeze_before_evaluation.json"
        ),
        "base_assessment_rows_sha256": sha256(base / "assessment_rows.csv.gz"),
        "assessment_rows": len(rows), "assessment_positives": 924,
    })


if __name__ == "__main__":
    main()
