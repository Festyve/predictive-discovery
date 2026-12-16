"""Analyze saved 7B activations and rule banks with the original pilot code."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .core import SCALE, evaluate, probes, save


def analyze(source, out, qa_only=False):
    out.mkdir(parents=True, exist_ok=True)
    name = "qwen7"
    # The unmodified pilot scripts read and write in the same folder. Redirect
    # both on a temporary copy so neither pilot nor scale inputs can change.
    old = probes.DATA, evaluate.DATA, evaluate.MODELS
    try:
        with tempfile.TemporaryDirectory() as temp:
            local = Path(temp)
            for part in (["qa"] if qa_only else ["qa", "search"]):
                for ext in ("npy", "jsonl"):
                    file = f"{name}_{part}.{ext}"
                    shutil.copyfile(source / file, local / file)
            probes.DATA = evaluate.DATA = local
            evaluate.MODELS = [name]
            qa = probes.describe(name)
            save(out / "qa_summary.json", json.loads(json.dumps(qa).replace("NaN", "null")))
            shutil.copyfile(local / f"{name}_qa_scores.csv", out / f"{name}_qa_scores.csv")
            print("Held-out QA", qa["all"], qa["intervals"], qa["macro_auc"])
            if qa_only:
                return qa
            policies, diag, candidates, branches = evaluate.run(name)
            for key, rows in [("policies", policies), ("diagnostics", diag),
                              ("candidates", candidates), ("branches", branches)]:
                evaluate.writecsv(out / f"{key}.csv", rows)
            summary = evaluate.summary(policies, diag)
            save(out / "search_summary.json", summary)
            for k, v in summary.items():
                print(k, v["delta"]["high"], "vs entropy", v["comparisons"]["high_vs_entropy"]["mean"])
            return qa, summary
    finally:
        probes.DATA, evaluate.DATA, evaluate.MODELS = old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SCALE)
    parser.add_argument("--out", type=Path, default=Path("scratch/scale"))
    parser.add_argument("--qa-only", action="store_true")
    args = parser.parse_args()
    analyze(args.source, args.out, args.qa_only)
