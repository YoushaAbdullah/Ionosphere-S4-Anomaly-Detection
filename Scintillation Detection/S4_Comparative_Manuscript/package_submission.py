"""Package verified paper assets and the complete prediction records."""

import argparse
import importlib.metadata
import io
import platform
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from data import ROOT, read_json, sha256, write_json

BASELINE = "151acafe4bda566d175d831a2e7eac6de723ede8"
PAPER = Path(ROOT.parent.name)
BASELINE_PAPER = Path("Q4 Paper Code")
EXPERIMENT = PAPER / ROOT.name
ORIGINALS = (
    BASELINE_PAPER / "OCC_Esemble_Anomaly_Detection",
    BASELINE_PAPER / "Imbalanced_S4_Classification",
)
SOURCE_FILES = (
    "pipeline.py",
    "data.py",
    "features.py",
    "splits.py",
    "occ_adapter.py",
    "training.py",
    "evaluation.py",
    "reporting.py",
    "verify_exclusion.py",
    "revise_submission.py",
    "package_submission.py",
    "external_validation.py",
    "verify_external.py",
    "external_validation_plan.json",
    "requirements.txt",
    "requirements.in",
    "requirements-writing.txt",
    "requirements-writing.in",
    "README.md",
    "S4_EXCLUSION_README.md",
)
TABLES = (
    "all_metrics.csv",
    "side_by_side.csv",
    "all_model_pairs.csv",
    "CV_F1_key_results.csv",
    "CV_FPR_0.1pct_key_results.csv",
    "2023_error_breakdowns.csv",
    "freeze_before_evaluation.json",
    "time_folds.csv",
    "feature_lineage.json",
    "input_checksums.json",
    "populations.json",
    "supervised_development_ranking.csv",
    "verification.json",
    "visual_results.pdf",
    "environment.json",
)


def export_environment(output):
    packages = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "imbalanced-learn",
        "xgboost-cpu",
        "deap",
        "python-docx",
    )
    java = subprocess.run(
        ["java", "-version"], check=True, capture_output=True, text=True
    ).stderr
    write_json(
        output / "environment.json",
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "java": java.strip(),
            "base_revision": BASELINE,
            "versions": {
                key: importlib.metadata.version(key) for key in packages
            },
            "source_checksums": {
                name: sha256(ROOT / name) for name in SOURCE_FILES
            },
        },
    )


def add_originals(bundle):
    process = subprocess.run(
        ["git", "archive", "--format=tar", BASELINE, *map(str, ORIGINALS)],
        cwd=ROOT.parents[1],
        check=True,
        capture_output=True,
    )
    with tarfile.open(
        fileobj=io.BytesIO(process.stdout), mode="r:"
    ) as archive:
        for member in archive:
            if member.isfile():
                bundle.writestr(
                    str(PAPER / Path(member.name).relative_to(BASELINE_PAPER)),
                    archive.extractfile(member).read(),
                )


def validate_zip(path):
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt result archive: {path}")


def package(output, archive_2023):
    if read_json(output / "verification.json")["status"] != "passed":
        raise ValueError("Cannot package unaudited scientific outputs.")
    export_environment(output)
    small = output / "reviewer_package.zip"
    with ZipFile(small, "x", compression=ZIP_DEFLATED) as bundle:
        add_originals(bundle)
        for name in SOURCE_FILES:
            bundle.write(ROOT / name, EXPERIMENT / name)
        for path in (ROOT / "results/2023").rglob("*"):
            if path.is_file():
                bundle.write(path, EXPERIMENT / path.relative_to(ROOT))
        curated_readme = ROOT / "results/s4-exclusion-01/README.md"
        if curated_readme.is_file():
            bundle.write(
                curated_readme, EXPERIMENT / curated_readme.relative_to(ROOT)
            )
        for name in TABLES:
            bundle.write(
                output / name, EXPERIMENT / "results/s4-exclusion-01" / name
            )
        for name in ("revised_manuscript.docx", "revised_manuscript.pdf"):
            if (output / name).is_file():
                bundle.write(
                    output / name, EXPERIMENT / "results/s4-exclusion-01" / name
                )
        for path in sorted((output / "figures").iterdir()):
            bundle.write(
                path,
                EXPERIMENT / "results/s4-exclusion-01/figures" / path.name,
            )
    full = output / "full_scores_and_audits.zip"
    with ZipFile(full, "x", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(output.iterdir()):
            if path.suffix in {".npz", ".gz"}:
                bundle.write(path, path.name, compress_type=ZIP_STORED)
        for name in TABLES:
            bundle.write(output / name, name)
        for name in (
            "occ_2023_scores.npz",
            "supervised_2023_scores.csv.gz",
            "external_observation_metadata.csv.gz",
        ):
            bundle.write(
                archive_2023 / "scores" / name,
                f"with_s4_2023/{name}",
                compress_type=ZIP_STORED,
            )
        directories = ["source", "occ/selectors", "occ/tables"]
        if (output / "occ_refit").exists():
            directories.extend(["occ_refit/selectors", "occ_refit/tables"])
            bundle.write(
                output / "occ_refit/adapted_occ_source.py",
                "occ_refit/adapted_occ_source.py",
            )
        for directory in directories:
            for path in sorted((output / directory).iterdir()):
                if path.is_file():
                    bundle.write(path, path.relative_to(output))
        bundle.write(
            output / "occ/adapted_occ_source.py", "occ/adapted_occ_source.py"
        )
    for path in (small, full):
        validate_zip(path)
    write_json(
        output / "download_checksums.json",
        {path.name: sha256(path) for path in (small, full)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--archive-2023", type=Path, default=ROOT / "runs/external-2023-01"
    )
    args = parser.parse_args()
    package(args.output, args.archive_2023)
