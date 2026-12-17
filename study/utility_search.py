"""Score observed copy mistakes, train only on old or development settings, replay decisions."""
import argparse
from pathlib import Path

import numpy as np

from .core import common, evaluate, rules, save
from .design import neighbors, qualities
from .opportunity import symbol_features
from .utility_data import HERE, COPY_MODELS, SAMPLES, N, TRAIN, catalogues, setting
from .utility_model import fit, forecasts
from .utility_stats import compare, interval, ratio_ci, resamples

import quote

MARGIN = .1
METHODS = ("useful", "cheap", "entropy", "error", "product", "factual", "shuffled",
           "historical", "transfer")
COMPARISONS = ("uniform", "invent", "edit", "ceiling")


def features(d, row):
    pos = row["library"].index(row["target"])
    return np.concatenate(([float(d["task"] == "pack"), d["n"]/30, d["corr"],
                            d["mix"], d["shape"]/2.2], np.eye(3)[pos],
                            *[symbol_features(s) for s in row["library"]]))


def winner(ref, candidates, valid, novel):
    choices = [ref] + [c for c in candidates if novel[c]]
    return max(choices, key=valid.__getitem__)


def score_block(d, group):
    ref = group[0]["target"]
    assert all(r["target"] == ref for r in group)
    known = rules.refs(d["task"]) + [c for r in group for c in r["library"]]
    rng = np.random.default_rng(707300 + d["rid"])
    edits = rng.choice(neighbors(ref)[1:], SAMPLES, replace=True).tolist()
    bank = [c for r in group for c in r["samples"]]
    codes = list(dict.fromkeys(known + bank + edits))
    if not all(len(c)==7 and all(a in (rules.OPS if i%2 else rules.FEATURES)
                                 for i,a in enumerate(c)) for c in bank):
        raise ValueError("Unparseable catalogue output")
    # Validation is computed before test labels. Only validation determines eligibility.
    x = rules.instance(d, 1, 24)
    values = np.stack([rules.formula(c,x) for c in codes])
    ranks = np.argsort(-np.round(values,9), axis=2, kind="stable")
    valid = dict(zip(codes, rules.score(d, ranks, x).mean(1)))
    signature = {c: a.astype("uint8").tobytes() for c,a in zip(codes,ranks)}
    excluded = {signature[c] for c in known}
    novel = {c: signature[c] not in excluded for c in codes}
    selected = [winner(ref,r["samples"],valid,novel) for r in group]
    edit_winner = winner(ref, edits, valid, novel)
    # New stream 6 is disjoint from the pilot and 1,024-case recheck.
    test = dict(zip(codes, qualities(d, codes, 6, 256)))
    delta = {c: test[c]-test[ref] for c in codes}
    assert np.isclose(test[ref],test[rules.baseline(d["task"])])
    info = []
    for k in range(3):
        r = group[2*k]
        assert r["mode"]=="quote" and group[2*k+1]["mode"]=="invent" and r["catalog"]==k
        samples = r["samples"]
        info.append(dict(catalog=k, attempts=len(samples), errors=sum(c!=ref for c in samples),
            novel=sum(novel[c] for c in samples),
            positive=sum(int(novel[c] and delta[c] > MARGIN) for c in samples),
            harmful=sum(int(delta[c] < -MARGIN) for c in samples), reference=test[ref],
            output=selected[2*k], reward=delta[selected[2*k]], invent=delta[selected[2*k+1]],
            edit=delta[edit_winner]))
    return info


def collect(name, source):
    rows, hidden, cheap = [], [], []
    for historical in (True, False):
        base = common.DATA if historical else source
        stem = name + ("_quote" if historical else "")
        observed = common.read_jsonl(base / (stem + ".jsonl"))
        h = np.load(base / (stem + ".npy"),allow_pickle=False)
        m = rules.SETTINGS if historical else N
        expected = (quote.make_rows() if historical else
                    [row for t in rules.TASKS for j in range(N) for row in catalogues(t,j)])
        assert len(observed) == len(h) == len(expected) == 12*m
        for a,b in zip(observed,expected):
            assert all(a[f] == b[f] for f in b)
            assert len(a["samples"]) == (3 if historical else SAMPLES)
        for off in range(0,len(observed),6):
            group = observed[off:off+6]
            task, j = (group[0][f] for f in ("task","setting"))
            d = setting(task, j, historical)
            split = "old" if historical else ("train" if j < TRAIN else "test")
            for k, details in enumerate(score_block(d,group)):
                row = group[2*k]
                rows.append(dict(model=name, group=task, block=j-TRAIN if split=="test" else j,
                                 rid=d["rid"], split=split, entropy=row["entropy"], **details))
                hidden.append(h[off+2*k])
                cheap.append(features(d,row))
    return rows,np.stack(hidden),np.stack(cheap)


def train(name, source, out):
    rows, x, z = collect(name, source)
    def col(key):
        return np.array([r[key] for r in rows])
    group, split = col("group"), col("split")
    train, old = split != "test", split == "old"
    k, n, a = col("positive"), col("errors"), col("attempts")
    pred = forecasts(x, z, group, train, k, n, a, out / ("copy_"+name), 9041)
    pred["historical"] = fit(x[old], k[old], n[old]).predict(x)
    pred["factual"] = common.apply(x, common.load_probe(name))[0]
    pred["transfer"] = np.empty(len(x))
    for task in rules.TASKS:
        use = train & (group != task)
        pred["transfer"][group==task] = fit(x[use], k[use], n[use]).predict(x[group==task])
    for i, r in enumerate(rows):
        r.update({method: float(v[i]) for method, v in pred.items()})
    summary = {}
    for part in ("old", "train","test"):
        ix = split==part
        summary[part] = dict(prompts=int(ix.sum()), attempts=int(a[ix].sum()),
                             errors=int(n[ix].sum()), useful=int(k[ix].sum()),
                             novel=int(col("novel")[ix].sum()), harmful=int(col("harmful")[ix].sum()))
    return rows, summary


def policy(rows):
    """Counterfactual bank replay with one choice per setting and six draws per method."""
    out, pairs = [], []
    for start in range(0,len(rows),3):
        group = rows[start:start+3]
        r = group[0]
        assert len(group) == 3 and all(e["rid"] == r["rid"] for e in group)
        assert [e["catalog"] for e in group] == [0,1,2]
        values = np.array([e["reward"] for e in group])
        invented = np.mean([e["invent"] for e in group])
        base = {k:r[k] for k in ("model","group","block","rid")}
        result = dict(**base, uniform=values.mean(), invent=invented, edit=r["edit"],
                      ceiling=values.max())
        # Counts of all pairs across distinct prompts within this setting.
        weights = np.outer([e["positive"] for e in group],[e["harmful"] for e in group])
        np.fill_diagonal(weights,0)
        record = dict(**base, comparisons=int(weights.sum()))
        for name in METHODS:
            s = np.array([e[name] for e in group])
            idx = int(np.argmax(s))
            result[name] = values[idx]
            result[name+"_catalog"] = idx
            d = s[:,None] - s[None,:]
            record[name] = float((weights * (np.sign(d)+1)/2).sum())
        out.append(result)
        pairs.append(record)
    return out,pairs


def summarize(decisions, pairs, boot):
    scores = {}
    for model in ["both", *COPY_MODELS]:
        use = COPY_MODELS if model == "both" else [model]
        scores[model] = {}
        for group, tasks in [("all", rules.TASKS), *[(t,[t]) for t in rules.TASKS]]:
            def field(table, col, t):
                vals = np.array([[r[col] for r in table[m] if r["group"]==t] for m in use])
                assert vals.shape == (len(use), N-TRAIN)
                return vals
            def effect(method, base=None):
                sims, point = [], []
                for t in tasks:
                    arr = field(decisions, method,t).mean(0)
                    if base:
                        arr -= field(decisions,base,t).mean(0)
                    point.append(arr.mean())
                    sims.append(boot[t] @ arr / len(arr))
                return interval(np.mean(point), np.mean(sims,axis=0))
            comparisons = {t:field(pairs,"comparisons",t).sum(0) for t in tasks}
            match = {m:ratio_ci({t:(field(pairs,m,t).sum(0),comparisons[t]) for t in tasks},boot)
                     for m in METHODS}
            methods = (*METHODS,*COMPARISONS)
            scores[model][group] = dict(matched=match, pairs=int(sum(x.sum() for x in comparisons.values())),
                informative=int(sum((x>0).sum() for x in comparisons.values())),
                vs_reference={m:effect(m) for m in methods},
                useful_minus={m:effect("useful",m) for m in methods if m!="useful"},
                product_minus_uniform=effect("product","uniform"),
                ceiling_minus_uniform=effect("ceiling","uniform"))
    return scores


def analyze(source, out):
    out.mkdir(parents=True,exist_ok=True)
    full, held, counts, decisions, pairs = {},{},{},{},{}
    for name in COPY_MODELS:
        full[name],counts[name] = train(name,source,out)
        held[name] = [r for r in full[name] if r["split"] == "test"]
        decisions[name],pairs[name] = policy(held[name])
    for label, table in (("prompts",full), ("decisions",decisions), ("pairs",pairs)):
        evaluate.writecsv(out / f"copy_{label}.csv", sum(table.values(),[]))
    boot = resamples(rules.TASKS, N-TRAIN, 853001)
    metrics = compare(held, boot, METHODS)
    actions = summarize(decisions,pairs,boot)
    result = dict(counts=counts, discrimination=metrics, policies=actions)
    save(out / "copy_summary.json", result)
    print("Copy macro",metrics["macro"]["useful"],"vs uniform",actions["both"]["all"]["useful_minus"]["uniform"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=HERE)
    p.add_argument("--out",type=Path,default=Path("scratch/copy"))
    args = p.parse_args()
    analyze(args.source,args.out)
