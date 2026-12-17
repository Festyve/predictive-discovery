"""Deterministic prompt construction for the two conditional utility studies."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .core import ROOT, SCALE, common, rules

HERE = ROOT / "results" / "utility"
COPY_MODELS = ("qwen", "smol")
DRAFTERS = ("qwen7", "smol")
N = 128
TRAIN = 64
SAMPLES = 6
LETTERS = "ABCD"


def setting(task, j, historical=False):
    # design() offsets the two tasks by only 100. Additional separation
    # prevents the final 28 scheduling IDs from aliasing packing IDs.
    offset = 1000 if historical else 10000 + 1000 * rules.TASKS.index(task)
    return rules.design(task, offset + j)


def catalogues(task, j):
    d = setting(task, j)
    ref = rules.baseline(task) + "+C-C"
    foils = [p for p in rules.parents(d) if p != ref]
    rng = np.random.default_rng(740100 + d["rid"])
    domain = rules.prompt(d, ref).split(" Invent")[0]
    for k, pos in enumerate(rng.permutation(3).tolist()):
        lib = foils[2*k:2*k+2]
        lib.insert(pos, ref)
        lines = ["Rule " + str(a+1) + ": " + " ".join(expr) for a, expr in enumerate(lib)]
        for mode in ("quote", "invent"):
            ins = (f"Copy rule {pos+1} exactly as written." if mode == "quote"
                   else f"Improve rule {pos+1} by inventing a better version.")
            text = "\n".join([domain, *lines, ins + " Output one four-letter formula only."])
            yield dict(task=task, setting=j, catalog=k, mode=mode, target=ref,
                       library=lib, text=text)


def draft_records(model):
    rows = common.read_jsonl((SCALE if model == "qwen7" else common.DATA) / (model + "_qa.jsonl"))
    if len(rows) != 1800 or len({r["entity"] for r in rows}) != len(rows):
        raise ValueError("Expected exactly 1,800 independent subject IDs")
    return rows


def controls(rows):
    """Permute sources with no fixed point. No labels or answers enter the permutation."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["split"], r["rel"]].append(i)
    rng = np.random.default_rng(761003)
    out = np.empty(len(rows), dtype=int)
    for group in groups.values():
        ix = rng.permutation(group)
        out[ix] = np.roll(ix, 1)
    if np.any(out == np.arange(len(rows))):
        raise ValueError("Singleton control stratum")
    return out


def choices(rows):
    """Only the reader receives these options. The probe sees the original question."""
    groups = defaultdict(dict)
    for r in rows:
        key = common.norm(r["aliases"][0])
        if key:
            groups[r["split"], r["rel"]].setdefault(key, r["aliases"][0])
    rng = np.random.default_rng(761004)
    for r in rows:
        gold = r["aliases"][0]
        skip = {common.norm(a) for a in r["aliases"]}
        opts = [a for key, a in groups[r["split"], r["rel"]].items() if key not in skip]
        wrong = rng.choice(opts, 3, replace=False).tolist()
        truth = int(rng.integers(4))
        wrong.insert(truth, gold)
        yield wrong, truth


def reader_items(models: Path):
    rows = common.qa_rows(models / "pop" / "test.tsv")
    drafts = {m: draft_records(m) for m in DRAFTERS}
    columns = ("id", "entity", "rel", "split")
    for data in drafts.values():
        if not all(all(a[k] == b[k] for k in columns) for a, b in zip(data, rows, strict=True)):
            raise ValueError("Question list differs from the frozen source")
        assert all(common.classify(a["answer"], b["aliases"]) == a["error"]
                   for a, b in zip(data, rows))
    perm = controls(rows)
    for i, (opts, key) in enumerate(choices(rows)):
        r = rows[i]
        fields = {k: r[k] for k in columns}
        fields.update(key=key, other=rows[int(perm[i])]["id"])
        prefix = r["text"] + "\n" + "\n".join(l + ". " + o for l, o in zip(LETTERS, opts))
        prompts = {"none": ""}
        for m, data in drafts.items():
            prompts[m] = data[i]["answer"]
            prompts[m + "_shuffle"] = data[int(perm[i])]["answer"]
        texts = {k: prefix + "\nUntrusted draft (may be wrong): " + (v or "[none]") +
                 "\nChoose the correct answer. Reply with only A, B, C or D." for k,v in prompts.items()}
        yield fields, texts
