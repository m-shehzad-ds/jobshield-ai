"""Restore four gated files from a lawfully held, exact JobShield V2 archive.

No download, no model deserialization and no unrestricted ZIP extraction.
Run only with an authorized local copy of the original private V2 submission.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "04b25765f9c4e41487750dc6e95766b8fdd50e7032355b388bf46bad817c656a"
PREFIX = "JobShield_FINAL_SUBMISSION_V2/"
EXPECTED = {
    "data/fake_job_postings.csv": (50_061_601, "59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60"),
    "model/model.joblib": (998_284, "1422cc3e980e56253ab3f9522fbcbba070fae3cf74a08596750fe42294d8ab5f"),
    "artifacts/predictions.csv": (91_726, "a7902839d26b14798452b97a6c1aec3969844ff9649f3daf29e2406258ab69a2"),
    "artifacts/split.csv": (177_234, "e208b5f82ec1439e6027bdcc27ac551c72b13f3d65c831a6ada8c5bb3fb2b218"),
}


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def restore(bundle: Path, root: Path = ROOT) -> list[str]:
    bundle = bundle.expanduser().resolve(strict=True)
    if not bundle.is_file() or bundle.stat().st_size != 19_376_915 or digest(bundle) != ARCHIVE_SHA256:
        raise ValueError("Archive does not match the recorded original V2. Obtain an authorized exact copy.")
    for rel, (size, expected) in EXPECTED.items():
        dest = root / rel
        if dest.parent.is_symlink() or dest.is_symlink():
            raise ValueError(f"Unsafe local input path: {rel}")
        if dest.exists() and (not dest.is_file() or dest.stat().st_size != size or digest(dest) != expected):
            raise ValueError(f"Refusing to overwrite a different local file: {rel}")
    with tempfile.TemporaryDirectory(prefix="jobshield-private-") as tmp, ZipFile(bundle) as archive:
        stage = Path(tmp)
        for rel, (size, expected) in EXPECTED.items():
            info = archive.getinfo(PREFIX + rel)
            if info.is_dir() or info.file_size != size:
                raise ValueError(f"Unexpected verified member: {rel}")
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as reader, target.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
            if digest(target) != expected:
                raise ValueError(f"Private member checksum mismatch: {rel}")
        written = []
        for rel in EXPECTED:
            dest = root / rel
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with (stage / rel).open("rb") as reader, dest.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
                written.append(rel)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Exact authorized original private V2 ZIP")
    args = parser.parse_args()
    written = restore(args.archive)
    print(f"Verified all four private inputs; restored {len(written)} missing file(s).")
    print("Keep these files local. Do not commit them or republish the private archive.")


if __name__ == "__main__":
    main()
