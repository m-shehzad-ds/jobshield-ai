"""Check the local JobShield release and optionally screen trusted sample ads."""
from __future__ import annotations

import argparse
import hashlib
import math
from importlib import metadata
from pathlib import Path
import struct
import sys
import sysconfig

APP_ROOT = Path(__file__).resolve().parent
APP_FILES = (
    "app.py",
    "analytics_pages.py",
    "jobshield_engine.py",
    "screening_pages.py",
    "safe_model.py",
    "check_jobshield.py",
    "start_jobshield.py",
    ".streamlit/config.toml",
    "assets/style.css",
    "assets/jobshield.svg",
    "requirements.txt",
    "model/model.joblib",
    "artifacts/results.json",
    "artifacts/predictions.csv",
    "artifacts/validation.csv",
    "artifacts/folds.csv",
    "artifacts/split.csv",
    "data/fake_job_postings.csv",
    "data/sample_jobs.csv",
)
MODEL_SHA256 = "1422cc3e980e56253ab3f9522fbcbba070fae3cf74a08596750fe42294d8ab5f"

DATASET_SHA256 = "59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60"


def python_problem() -> str | None:
    if sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        return "Python 3.12 (64-bit) is required. Install the x64 edition and retry."
    if sys.platform == "win32" and sysconfig.get_platform() != "win-amd64":
        return "Windows setup requires the x64 build of Python 3.12."
    return None


def source_problem(root: Path) -> str | None:
    missing = [name for name in APP_FILES if not (root / name).is_file()]
    if missing:
        return "The local release is incomplete. Restore authorized private inputs per README. Missing: " + ", ".join(missing)
    for filename, expected, label in (
        ("model/model.joblib", MODEL_SHA256, "model"),
        ("data/fake_job_postings.csv", DATASET_SHA256, "dataset"),
    ):
        try:
            with (root / filename).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            return f"The authorized local {label} cannot be read. Restore the verified private input per README."
        if digest != expected:
            return f"The authorized local {label} does not match the verified release. Restore the verified original private input; do not substitute artifacts."
    return None


def dependency_problems(path: Path) -> list[str]:
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:
        return ["Dependency tooling is absent. Run Setup_JobShield.bat first."]

    problems = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        value = line.partition("#")[0].strip()
        if not value:
            continue
        try:
            requirement = Requirement(value)
        except InvalidRequirement:
            problems.append(f"Unsupported dependency entry at requirements.txt line {number}.")
            continue
        if requirement.marker and not requirement.marker.evaluate():
            continue
        try:
            installed = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            problems.append(f"{requirement.name} is not installed.")
            continue
        if requirement.specifier and not requirement.specifier.contains(installed, prereleases=True):
            problems.append(f"{requirement.name} {installed} does not match {requirement.specifier}.")
    return problems


def prediction_smoke(root: Path) -> tuple[tuple[str, float], ...]:
    import streamlit  # noqa: F401 - check that the app runtime imports.
    from jobshield_engine import SAMPLES, inspect_many, load_baseline

    samples = tuple(SAMPLES.values())[:2]
    observed = inspect_many(load_baseline(root / "model/model.joblib"), samples)
    expected = (("no_flag", -0.698072), ("flagged", 0.744391))
    verified = []
    if len(observed) != len(expected):
        raise RuntimeError("Unexpected prediction count.")
    for result, (status, score) in zip(observed, expected):
        if result.status != status or result.score is None or not math.isclose(result.score, score, rel_tol=0, abs_tol=1e-6):
            raise RuntimeError("The baseline failed the expected demo prediction.")
        verified.append((result.status, result.score))
    return tuple(verified)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-python", action="store_true")
    modes.add_argument("--check-source", action="store_true")
    modes.add_argument("--predict", action="store_true", help="Also run the actual frozen model on fictional samples.")
    options = parser.parse_args(argv)
    problem = python_problem()
    if problem:
        print(f"[JobShield] {problem}", file=sys.stderr)
        return 2
    if options.check_python:
        return 0
    problem = source_problem(APP_ROOT)
    if problem:
        print(f"[JobShield] {problem}", file=sys.stderr)
        return 3
    if options.check_source:
        print("[JobShield] Release files and dataset/model checksums verified.")
        return 0
    if sys.prefix == sys.base_prefix:
        print("[JobShield] The app must use its own virtual environment. Run setup.", file=sys.stderr)
        return 4
    try:
        errors = dependency_problems(APP_ROOT / "requirements.txt")
    except OSError:
        print("[JobShield] Cannot read requirements.txt. Re-extract the release and retry.", file=sys.stderr)
        return 3
    if errors:
        for error in errors:
            print(f"[JobShield] {error}", file=sys.stderr)
        return 4
    print("[JobShield] Python, release files, dataset/model checksums, and package versions passed.")
    if options.predict:
        try:
            observed = prediction_smoke(APP_ROOT)
        except Exception as error:
            print(f"[JobShield] Prediction smoke test failed: {error}", file=sys.stderr)
            return 5
        for sample, (status, score) in zip(("A", "B"), observed):
            print(f"[JobShield] Sample {sample}: {status.replace('_', ' ')}; raw SVM score {score:+.6f}.")
        print("[JobShield] Verified the trusted model with two predictions. Ready to launch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
