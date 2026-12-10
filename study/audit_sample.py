"""Create a blind adjudication sample locally. Never publish the key with the sheet."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from .core import MODELS, SCALE, common

CATEGORIES = ("supported", "incorrect", "abstention", "ambiguous", "incomplete", "unresolved")


def write(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        for row in rows:
            # Quoting CSV alone does not prevent spreadsheet formulas.
            out.writerow({k: ("'" + s if isinstance(s, str) and s.lstrip().startswith(("=", "+", "-", "@")) else s)
                          for k, s in row.items()})


def draw(models, out, names=MODELS, per_relation=10):
    rng = np.random.default_rng(824130)
    questions = {r["id"]: r for r in common.qa_rows(models / "pop/test.tsv") if r["split"] == "test"}
    rows = []
    for name in names:
        folder = SCALE if name == "qwen7" else common.DATA
        candidates = common.read_jsonl(folder / f"{name}_qa.jsonl")
        for relation in common.REL:
            group = [r for r in candidates if r["split"] == "test" and r["rel"] == relation]
            assert len(group) == 100
            for i in rng.choice(len(group), size=per_relation, replace=False):
                r = group[i]
                q = questions[r["id"]]
                assert r["error"] == common.classify(r["answer"], q["aliases"])
                rows.append((name, r, q))
    rng.shuffle(rows)
    sheet, key = [], []
    for counter, (name, r, q) in enumerate(rows, 1):
        token = f"r{counter:04d}"
        sheet.append(dict(item=token, question=q["text"], answer=r["answer"], adjudication="",
                          evidence_url="", evidence_date="", notes=""))
        key.append(dict(item=token, model=name, question_id=r["id"], relation=r["rel"],
                        miss=r["error"], aliases=json.dumps(q["aliases"])))
    out.mkdir(exist_ok=False, parents=True)
    write(out / "blind.csv", sheet)
    write(out / "private-key.csv", key)
    print(len(rows), "records. Allowed judgments", CATEGORIES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot-only", action="store_true")
    args = p.parse_args()
    draw(args.models, args.out, MODELS[:2] if args.pilot_only else MODELS)
