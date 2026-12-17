"""Offline checksums and independent reconstruction of saved 7B scores."""
import csv
import hashlib
import itertools
import json
import statistics
from pathlib import Path
from .core import ROOT, PILOT, SCALE, common, rules


def verify_inventory(root):
    file = root / "SHA256SUMS"
    entries = file.read_text().splitlines()
    for row in entries:
        digest, name = row.split(None, 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Integrity check failed for {name}")
    print("Verified", len(entries), "files in", root.name)


def audit_scale():
    from check import slow
    def table(file):
        with (SCALE / file).open(newline="") as f:
            return list(csv.DictReader(f))
    rows = [r for r in table("qwen7_qa_scores.csv") if r["split"] == "test"]
    a = [float(r["probe"]) for r in rows if r["error"] == "1"]
    b = [float(r["probe"]) for r in rows if r["error"] == "0"]
    assert len(rows) == 600 and a and b
    auc = statistics.mean(int(x > y) + .5 * int(x == y) for x in a for y in b)
    qa = json.loads((SCALE / "qa_summary.json").read_text())
    assert abs(qa["all"]["probe"] - auc) < 1e-12
    C = [r for r in table("candidates.csv") if r["bank"] == "standard"]
    B = table("branches.csv")
    policy = {(r["task"], int(r["setting"]), r["method"]): float(r["quality"])
              for r in table("policies.csv")}
    assert len(C) == 2304 and len(B) == 768
    diffs = []
    for i, (task, j) in enumerate(itertools.product(rules.TASKS, range(32))):
        candidates, branches = C[i*36:i*36+36], B[i*12:i*12+12]
        assert len(branches) == 12 and len(candidates) == 36
        def winner(subset):
            pool = [r for r in candidates if int(r["branch"]) in subset]
            assert len(pool) == 9
            return float(max(pool, key=lambda r: float(r["validation"]))["test"])
        high = winner([int(z["branch"]) for z in sorted(branches, key=lambda r: -float(r["risk"]))[:3]])
        chance = statistics.mean(winner(sub) for sub in itertools.combinations(range(12), 3))
        assert abs(high - policy[task, j, "high"]) < 1e-9
        assert abs(chance - policy[task, j, "random"]) < 1e-9
        diffs.append(high - chance)
        design = rules.design(task, j)
        pick = candidates[(11 * j + i) % 36]
        for stream, n, col in [(1, 24, "validation"), (2, 64, "test")]:
            correct = slow(design, pick["formula"], rules.instance(design, stream, n))
            assert abs(correct - float(pick[col])) < 1e-7
    actual = statistics.mean(diffs)
    expected = json.loads((SCALE / "search_summary.json").read_text())["qwen7_all"]["delta"]["high"]["mean"]
    assert abs(actual - expected) < 1e-10
    print("Reconstructed 7B AUC", auc, "and paired effect", actual, "over 64 blocks and 128 formula checks")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    verify_inventory(PILOT)
    if (ROOT / "results/SHA256SUMS").exists():
        verify_inventory(ROOT / "results")
    if (SCALE / "search_summary.json").exists():
        audit_scale()
    if (ROOT / "results/edits/summary.json").exists():
        from .verify_edits import audit
        audit()
    if (ROOT / "results/utility/copy_summary.json").exists():
        from .verify_utility import audit_copy
        audit_copy()
    if (ROOT / "results/utility/hint_summary.json").exists():
        from .verify_utility import audit_hints
        audit_hints()
    if (ROOT / "results/stress/reader_transfer.json").exists():
        from .verify_stress import check_readers
        check_readers()
    if (ROOT / "results/stress/exact_summary.json").exists():
        from .verify_stress import check_exact
        check_exact()
