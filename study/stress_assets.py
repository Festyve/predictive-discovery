"""Fetch only hash-pinned text-model files from two public Hugging Face revisions."""
import argparse
import json
from pathlib import Path
import subprocess

from .assets import check


def verify(folder, fetch=False):
    manifest = json.loads(Path(__file__).with_name("stress-assets.json").read_text())
    for key, entry in manifest.items():
        prefix = f"https://huggingface.co/{entry['repo']}/resolve/{entry['sha']}/"
        for name, (size, digest) in entry["files"].items():
            if Path(name).name != name or Path(name).suffix not in {".json", ".safetensors"}:
                raise ValueError(name)
            path = folder / key / name
            if fetch and not path.exists():
                path.parent.mkdir(exist_ok=True, parents=True)
                part = path.with_suffix(path.suffix + ".part")
                subprocess.run(["curl", "--proto", "=https", "-fsSL", "--retry", "2",
                                "--max-time", "900", prefix + name, "-o", str(part)], check=True)
                check(part, size, digest)
                part.rename(path)
            else:
                check(path, size, digest)
            print("Verified", key, name, size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    verify(args.folder, args.fetch)
