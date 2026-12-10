"""Sensitivity analysis for a prospective balanced two-domain replication."""
import argparse
import csv
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, variance
from .core import SCALE, common, rules, save


def needed(variances, gain, power=.90, alpha=.05):
    if not (gain > 0 and 0 < power < 1 and 0 < alpha < 1):
        raise ValueError("A positive effect size and valid probabilities are required.")
    # Average the two domain means. Each contains n settings.
    z = NormalDist().inv_cdf(1-alpha/2) + NormalDist().inv_cdf(power)
    return ceil(sum(variances) * z**2 / (len(variances)**2 * gain**2))


def plan(folder, names):
    with (folder / "policies.csv").open(newline="") as f:
        scores = {(r["model"], r["task"], int(r["setting"]), r["method"]): float(r["quality"])
                  for r in csv.DictReader(f)}
    def effect(t, j, base):
        return sum(scores[m, t, j, "high"] - scores[m, t, j, base] for m in names) / len(names)
    out = {}
    for base in ("random", "entropy"):
        var = [variance([effect(t, j, base) for j in range(32)]) for t in rules.TASKS]
        out[base] = {"within_domain_sample_sd": dict(zip(rules.TASKS, map(sqrt, var))),
                     "per_domain_for_90pct": {str(g): needed(var, g) for g in (.25, .5, 1.)}}
    return out


def run(out, scale=SCALE):
    estimates = {"paired_pilot": plan(common.DATA, common.MODELS)}
    if (scale / "policies.csv").exists():
        estimates["qwen7"] = plan(scale, ["qwen7"])
    out.mkdir(exist_ok=True, parents=True)
    save(out / "planning.json", estimates)
    print(estimates)
    return estimates


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("scratch"))
    run(p.parse_args().out)
