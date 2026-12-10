"""Record sha256 digests of the result files for subsequent offline checks."""
import hashlib
from .core import ROOT


def write(folder):
    target = folder / "SHA256SUMS"
    files = [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix in
             (".csv", ".json", ".jsonl", ".npy", ".md") and not p.name.startswith(".")]
    text = "".join(hashlib.sha256(p.read_bytes()).hexdigest() + "  " +
                   str(p.relative_to(folder)) + "\n" for p in files)
    target.write_text(text)
    print("Recorded", len(files), "data files")


if __name__ == "__main__":
    write(ROOT / "results")
