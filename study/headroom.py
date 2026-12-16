"""Model-free ceiling on one-edit gains under the fixed validation policy.

Added after locking the edit design, before measuring its model probabilities.
These diagnostic upper bounds can see test outcomes. They are not baselines.
"""
import argparse
from pathlib import Path

import numpy as np
from .core import evaluate, rules, save
from .edits import outcomes
from .probability import POSITIONS, heldout_gain


def bounds(validation, test):
    gain = heldout_gain(validation, test)
    group_means = np.array([gain[POSITIONS == k].mean() for k in range(7)])
    # For any distribution p over edits the matched control contribution
    # equals sum_i p[i] * group_means[position[i]].
    contrast = gain - group_means[POSITIONS]
    return dict(oracle_with_fallback=float(max(0., gain.max())),
                best_raw=float(test.max() - test[0]),
                best_validation=float(test[validation.argmax()] - test[0]),
                uniform=float(gain.mean()), positive_edits=int((gain > 1e-9).sum()),
                any_positive=int((gain > 1e-9).any()),
                replacement_upper=float(contrast.max()), replacement_lower=float(contrast.min()),
                uniform_upper=float(gain.max() - gain.mean()),
                position_upper=float(group_means.max() - gain.mean()))


def analyze(out):
    out.mkdir(parents=True, exist_ok=True)
    table = []
    for task in rules.TASKS:
        for j in range(rules.SETTINGS):
            codes, v, t, f = outcomes(task, j)
            for split, x in [("test", t), ("fresh", f)]:
                table.append(dict(task=task, setting=j, split=split, incumbent=codes[0],
                                  original=float(x[0]), **bounds(v, x)))
    evaluate.writecsv(out / "headroom.csv", table)
    summary = {}
    for domain in ["all", *rules.TASKS]:
        for split in ["test", "fresh"]:
            block = [r for r in table if r["split"] == split and domain in ("all", r["task"])]
            cols = list(table[0])[4:]
            avg = {key: float(np.mean([r[key] for r in block])) for key in cols}
            avg["settings_with_improvement"] = sum(r["any_positive"] for r in block)
            avg["settings"] = len(block)
            summary[f"{domain}_{split}"] = avg
            print(domain, split, avg["settings_with_improvement"], "out of", len(block),
                  "oracle", round(avg["oracle_with_fallback"], 4),
                  "uniform", round(avg["uniform"], 4),
                  "matched ceiling", round(avg["replacement_upper"], 4), flush=True)
    save(out / "headroom.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("scratch/edits"))
    analyze(p.parse_args().out)
