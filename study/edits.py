"""CPU-only exact attribution of gains to edit locations and substitutions."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from .core import EDITS, SCALE, MODELS, common, evaluate, probe_data, rules, save
from .design import case, neighbors, prompts, qualities
from .probability import distribution, heldout_gain, matched


@lru_cache(maxsize=None)
def outcomes(task, setting):
    d, ref, _ = case(task, setting)
    codes = neighbors(ref)
    v = qualities(d, codes, 1, 24)
    t = qualities(d, codes, 2, 64)
    f = qualities(d, codes, 3, 1024)
    assert np.isfinite([v, t, f]).all()
    return codes, v, t, f


def summarize_prompt(copy, deliberate, risk, codes, val, test, fresh):
    """The conditional estimand is the expected payoff of one proposed edit."""
    zero, mass, other, p = distribution(copy["logp"])
    _, deliberate_mass, _, q = distribution(deliberate["logp"])
    control = matched(p)
    foil = np.isin(codes[1:], copy["library"])
    r = dict(risk=float(risk), entropy=copy["entropy"], prob_exact=zero,
             prob_one=mass, prob_many=other, deliberate_mass=deliberate_mass,
             copy_foil_mass=float(p @ foil))
    for key, scores in [("", test), ("fresh_", fresh)]:
        gain = heldout_gain(val, scores)
        copy_g, match_g, uniform_g = float(p @ gain), float(control @ gain), float(gain.mean())
        r.update({key + name: value for name, value in dict(
            copy=copy_g, matched=match_g, uniform=uniform_g, deliberate=float(q @ gain),
            location=match_g - uniform_g, replacement=copy_g - match_g,
            total=copy_g - uniform_g, vs_deliberate=copy_g - float(q @ gain),
            unconditioned_single=mass * copy_g, foil_contribution=float((p * foil) @ gain),
            incumbent=float(scores[0]), best_validation=float(scores[val.argmax()] - scores[0]),
            oracle=float(scores.max() - scores[0]), improved_share=float(p @ (gain > 1e-9)),
            harmed_share=float(p @ (gain < -1e-9)), positive_options=int((gain > 1e-9).sum()),
        ).items()})
    return r


def analyze_model(name, folder, scale):
    records = common.read_jsonl(folder / f"{name}.jsonl")
    h = np.load(folder / f"{name}.npy", allow_pickle=False)
    assert len(records) == len(h) == 6 * len(rules.TASKS) * rules.SETTINGS
    train, labels = probe_data(name, scale)
    risk = common.apply(h, common.fit(train, labels))[0]
    assert np.isfinite(risk).all()
    details, blocks = [], []
    for k in range(0, len(records), 6):
        task = rules.TASKS[k // 6 // rules.SETTINGS]
        j = k // 6 % rules.SETTINGS
        ids = dict(model=name, task=task, setting=j)
        rows = records[k:k+6]
        for r, expected in zip(rows, prompts(task, j)):
            if any(r[field] != value for field, value in expected.items()):
                raise ValueError(f"Inconsistent prompt metadata for {ids}.")
        values = []
        for off in [0, 2, 4]:
            s = summarize_prompt(rows[off], rows[off+1], risk[k+off], *outcomes(task, j))
            details.append(dict(**ids, position=off // 2, target=rows[off]["target"], **s))
            values.append(s)
        averages = {key: float(np.mean([v[key] for v in values])) for key in values[0]}
        for label, field in [("risk", "risk"), ("entropy", "entropy"), ("departure", "prob_exact")]:
            scores = np.array([v[field] for v in values])
            pick = int(np.argmin(scores) if label == "departure" else np.argmax(scores))
            for split in ("", "fresh_"):
                metric = split + "copy"
                averages[split + label + "_vs_random_catalogue"] = values[pick][metric] - averages[metric]
        blocks.append(dict(**ids, **averages))
    return details, blocks


def summarize(blocks, models):
    keys = [k for k in blocks[0] if k not in ("model", "task", "setting")]
    data = {(r["model"], r["task"], r["setting"]): [r[k] for k in keys] for r in blocks}
    x = np.array([[[data[(m, t, j)] for j in range(rules.SETTINGS)]
                   for t in rules.TASKS] for m in models])
    intervals = ["replacement", "total", "location", "vs_deliberate",
                 "risk_vs_random_catalogue", "entropy_vs_random_catalogue",
                 "departure_vs_random_catalogue"]
    out = {}
    for group, z in [("pooled", x.mean(0)), *zip(models, x)]:
        for name, block in [("all", z), ("schedule", z[:1]), ("pack", z[1:])]:
            estim = dict(zip(keys, block.mean((0, 1)).tolist()))
            ci = {split + k: evaluate.bootstrap(block[:, :, keys.index(split + k)])
                  for split in ("", "fresh_") for k in intervals}
            out[f"{group}_{name}"] = dict(mean=estim, paired=ci)
            print(group, name, "copy - matched", ci["replacement"])
    return out


def analyze(folder, scale, out, models=MODELS):
    out.mkdir(parents=True, exist_ok=True)
    details, blocks = [], []
    for name in models:
        d, b = analyze_model(name, folder, scale)
        details.extend(d)
        blocks.extend(b)
    summary = summarize(blocks, models)
    save(out / "summary.json", dict(models=list(models), estimates=summary))
    evaluate.writecsv(out / "prompts.csv", details)
    evaluate.writecsv(out / "blocks.csv", blocks)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=EDITS)
    p.add_argument("--scale", type=Path, default=SCALE)
    p.add_argument("--out", type=Path, default=Path("scratch/edits"))
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    a = p.parse_args()
    if len(a.models) != len(set(a.models)):
        p.error("Use each model once.")
    analyze(a.source, a.scale, a.out, a.models)
