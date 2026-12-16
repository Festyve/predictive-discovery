"""Can parent properties predict a useful branch? Internal development split only."""
import argparse
import csv
from pathlib import Path

import numpy as np
from .core import MODELS, SCALE, common, evaluate, rules, save

CHOICES = evaluate.CHOOSE
MEMBERSHIP = (CHOICES[:, :, None] == np.arange(12)).any(1).astype(float)
N = rules.SETTINGS


def feature_fit(x, target, train):
    """Return predictions with no access to held-out labels."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean(1, keepdims=True)
    z = x[train].reshape(-1, x.shape[-1])
    sd = max(1e-12, float(np.sqrt((z**2).sum(1).mean())))
    z /= sd
    y = target[train].reshape(-1)
    weights = z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)), y)
    return x @ weights / sd


def values(validation, test):
    """Subset choices depend only on validation data and the canonical order."""
    bank = evaluate.CAND
    choose = bank[np.arange(len(bank)), np.argmax(validation[bank], 1)]
    v = validation[choose]
    label = ((v - v.mean()) @ MEMBERSHIP) / MEMBERSHIP.sum(0)
    return label, test[choose], float(test[validation.argmax()])


def symbol_features(s):
    return np.eye(9)[[("ABCDE+-*/").index(c) for c in s]].reshape(-1)


def per_model(name, scale):
    base = scale if name == "qwen7" else common.DATA

    def table(file):
        with (base / file).open(newline="") as f:
            return [row for row in csv.DictReader(f) if row["model"] == name]

    branches = table("branches.csv")
    candidates = [r for r in table("candidates.csv") if r["bank"] == "standard"]
    policies = {(r["task"], int(r["setting"]), r["method"]): float(r["quality"])
                for r in table("policies.csv")}
    h = np.load(base / (name + "_search.npy"), allow_pickle=False)
    assert len(branches) == len(h) == 2 * N * 12 and len(candidates) == 2 * N * 36
    order = [(t, j) for t in rules.TASKS for j in range(N)]
    train = np.array([j < 16 for _, j in order])
    target, scores, full = [], [], []
    for k, (task, j) in enumerate(order):
        rows = candidates[36*k:36*(k+1)]
        pars = branches[12*k:12*(k+1)]
        assert all((r["task"], int(r["setting"]), int(r["branch"])) == (task, j, b)
                   for b, r in enumerate(pars))
        assert all((r["task"], int(r["setting"]), int(r["branch"]), int(r["replicate"])) ==
                   (task, j, b//3, b%3) for b, r in enumerate(rows))
        y, s, z = values(*[np.array([float(r[field]) for r in rows]) for field in ("validation", "test")])
        assert abs(y.sum()) < 1e-9 and abs(s.mean() - policies[task, j, "random"]) < 1e-9
        target.append(y)
        scores.append(s)
        full.append(z)
    Y = np.stack(target)
    rep = {
        "trained_hidden": common.unit(h),
        "trained_symbols": np.stack([symbol_features(r["parent"]) for r in branches]),
        "trained_risk": np.array([[float(r["risk"])] for r in branches]),
    }
    fitted = {key: feature_fit(x.reshape(len(order), 12, -1), Y, train) for key, x in rep.items()}
    result = []
    for k, (task, j) in enumerate(order):
        if train[k]:
            continue
        sel = {field: evaluate.LOOKUP[tuple(sorted(np.argsort(-v[k], kind="stable")[:3]))]
               for field, v in fitted.items()}
        result.append(dict(model=name, task=task, setting=j, random=float(scores[k].mean()),
                           high=policies[task, j, "high"], entropy=policies[task, j, "entropy"],
                           **{key: float(scores[k][pick]) for key, pick in sel.items()},
                           full_validation=full[k], subset_oracle=float(scores[k].max())))
    return result


def analyze(scale, out, models=MODELS):
    out.mkdir(parents=True, exist_ok=True)
    bymodel = [per_model(name, scale) for name in models]
    evaluate.writecsv(out / "opportunity.csv", sum(bymodel, []))
    keys = list(bymodel[0][0])[3:]
    X = np.array([[[r[k] for k in keys] for r in group] for group in bymodel])
    summary = {}
    for name, arr in [("pooled", X.mean(0)), *zip(models, X)]:
        effects = {key: evaluate.bootstrap((a - arr[:, 0]).reshape(2, 16))
                   for key, a in zip(keys[1:], arr.T[1:])}
        # Exploratory paired comparisons added after viewing the 7B estimates.
        hidden = arr[:, keys.index("trained_hidden")]
        references = ("high", "entropy", "trained_symbols", "trained_risk")
        contrasts = {k: evaluate.bootstrap((hidden - arr[:, keys.index(k)]).reshape(2, 16))
                     for k in references}
        summary[name] = dict(random=float(arr[:, 0].mean()), vs_random=effects,
                             posthoc_trained_hidden_minus=contrasts)
        print(name, {key: round(x["mean"], 4) for key, x in effects.items()})
    save(out / "opportunity.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", type=Path, default=SCALE)
    p.add_argument("--out", type=Path, default=Path("scratch/opportunity"))
    p.add_argument("--pilot-only", action="store_true")
    args = p.parse_args()
    analyze(args.scale, args.out, MODELS[:2] if args.pilot_only else MODELS)
