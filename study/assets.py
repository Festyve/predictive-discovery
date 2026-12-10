"""Verify local pinned assets. Download missing data only with explicit --fetch."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def check(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Wrong size for {path}")
    h = (hashlib.sha256() if len(digest) == 64
         else hashlib.sha1(b"blob " + str(size).encode() + b"\0"))
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Hash mismatch for {path}")


def verify(folder, fetch=False, torch_assets=False):
    manifest = json.loads(Path(__file__).with_name("torch-assets.json" if torch_assets else "assets.json").read_text())
    for key, entry in manifest.items():
        base = "https://huggingface.co/" + ("datasets/" if key == "pop" else "")
        base += entry["repo"] + "/resolve/" + entry["sha"] + "/"
        directory = folder / key
        for filename, (size, digest) in entry["files"].items():
            if filename != Path(filename).name or Path(filename).suffix not in (".json", ".safetensors", ".tsv"):
                raise ValueError(filename)
            path = directory / filename
            if fetch and not path.exists():
                directory.mkdir(parents=True, exist_ok=True)
                part = directory / (filename + ".part")
                subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "2",
                                "--max-time", "1200", base + filename, "-o", str(part)], check=True)
                check(part, size, digest)
                part.rename(path)
            else:
                check(path, size, digest)
            print("Verified", key, filename, size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--torch", action="store_true", help="Use the separate upstream BF16 artifact manifest.")
    a = p.parse_args()
    verify(a.folder, a.fetch, a.torch)
