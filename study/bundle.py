"""Build a deterministic, local archive from a clean Git checkout.

Author identifiers must be checked separately before submission. This utility
creates a local file only. It never uploads a file or creates an external link.
"""
import argparse
import hashlib
import io
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
TOP = "replication"
SUPPORT_DOCS = {"stress-plan.md", "stress-results.md", "stress-reproduction.md",
                "utility-protocol.md", "utility-diagnostics.md", "utility-results.md", "utility-reproduction.md",
                "scale-protocol.md", "edit-protocol.md", "opportunity-protocol.md",
                "reproduction.md", "portable.md", "next-study.md", "review.md", "compute.md"}
SUFFIXES = {".py", ".csv", ".json", ".jsonl", ".npy", ".md", ".txt", ".tex", ".bib"}
SENSITIVE = re.compile(rb"/(?:Users|home)/[^/\s]+/|github_pat_[A-Za-z0-9_]{12,}|ghp_[A-Za-z0-9]{20,}|"
                       rb"hf_[A-Za-z0-9]{24,}|BEGIN [A-Z ]*PRIVATE KEY")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def members():
    if git("status", "--porcelain", "--untracked-files=no").strip():
        raise ValueError("Archive a clean revision so replay inputs and documentation agree.")
    names = git("ls-files", "-z").decode().split("\0")
    for entry in sorted(filter(None, names)):
        path = Path(entry)
        if entry in {"Makefile", "pilot/SHA256SUMS", "results/SHA256SUMS"} or (
            path.suffix in SUFFIXES and (
                path.parts[0] in ("study", "tests", "pilot", "results", "paper") or
                (path.parts[0] == "docs" and path.name in SUPPORT_DOCS) or
                (len(path.parts) == 1 and entry.startswith("requirements"))
            )
        ):
            if path.is_absolute() or ".." in path.parts or (ROOT / path).is_symlink():
                raise ValueError(f"Unsafe entry {entry}")
            yield entry


def add(archive, name, data, checks):
    if not name.endswith(".npy"):
        if SENSITIVE.search(data) or any(x.encode().lower() in data.lower() for x in checks):
            raise ValueError(f"Possible identifier or secret in {name}")
    info = ZipInfo(f"{TOP}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)


def build(path, checks):
    intro = """# Research replication package

This is a local draft for independent verification. The experimental answers are unverified.
Read docs/reproduction.md and results/README.md. Model downloads are optional.

1. Create a Python 3.11 environment and install requirements.txt.
2. Use make check to test the archived inputs and scalar score reconstruction.
3. Use make replay to regenerate summaries without model calls or network access.

The archive excludes Git metadata, the named repository, raw dataset, weights and local environments.
The included documentation describes AI assistance, known limitations and rights checks still required.
This archive has not been submitted to a conference.
"""
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as z:
        add(z, "README.md", intro.encode(), checks)
        for name in members():
            add(z, name, (ROOT / name).read_bytes(), checks)
    with ZipFile(buffer) as z:
        if z.testzip() is not None:
            raise ValueError("Unexpected CRC error")
        for folder in ("pilot", "results"):
            index = f"{TOP}/{folder}/SHA256SUMS"
            for record in z.read(index).decode().splitlines():
                expected, item = record.split(None, 1)
                actual = hashlib.sha256(z.read(f"{TOP}/{folder}/{item}")).hexdigest()
                if expected != actual:
                    raise ValueError(f"Archived copy failed hash check for {item}")
        print(len(z.namelist()), "files", buffer.getbuffer().nbytes, "bytes")
    with path.open("xb") as f:
        f.write(buffer.getvalue())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--exclude-identifier", action="append", default=[])
    a = p.parse_args()
    build(a.out, a.exclude_identifier)
