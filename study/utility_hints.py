"""Can a draft that misses a factual answer key help a second model?"""
import argparse
from pathlib import Path

import numpy as np

from .core import SCALE, common, evaluate, save
from .utility_data import DRAFTERS, HERE, controls, draft_records
from .utility_model import forecasts
from .utility_stats import compare, interval, ratio_ci, resamples

METHODS = ("useful", "cheap", "entropy", "error", "product", "shuffled")


def labels(draft, obs, model):
    """Outcome table. No model-specific hint or choice features enter the probe."""
    if any(draft[k] != obs[k] for k in ("id","entity","rel","split")):
        raise ValueError("Mismatched draft ID or split")
    if set(obs["logits"]) != {"none","smol","qwen7","smol_shuffle","qwen7_shuffle"}:
        raise ValueError("Missing decision")
    for k, scores in obs["logits"].items():
        assert len(scores)==4 and np.isfinite(scores).all() and obs["picks"][k]==int(np.argmax(scores))
    a,b,c = (int(obs["picks"][k]==obs["key"]) for k in ("none",model,model+"_shuffle"))
    miss = int(draft["error"])
    return dict(errors=miss, positive=miss*int(b>a), harmful=miss*int(a>b),
                baseline=a, actual=b, placebo=c, change=b-a)


def allocate(test, method):
    """Spend exactly 25 draft opportunities per relation. Input contains no target outcomes."""
    scores = np.array([r[method] for r in test])
    groups = np.array([r["group"] for r in test])
    selected = np.zeros(len(test),dtype=int)
    tie = np.random.default_rng(311004).random(len(test))
    for g in common.REL:
        pool = np.flatnonzero(groups==g)
        if len(pool) != 100:
            raise ValueError("Unexpected held-out stratum")
        selected[pool[np.lexsort((tie[pool],-scores[pool]))[:25]]] = 1
    return selected


def train(name, reader, out):
    drafts = draft_records(name)
    perm = controls(drafts)
    folder = SCALE if name=="qwen7" else common.DATA
    x = np.load(folder / f"{name}_qa.npy",allow_pickle=False)
    assert len(drafts) == len(reader) == len(x)
    rows, cheap = [], []
    count = {g:0 for g in common.REL}
    for i,(r,o) in enumerate(zip(drafts,reader)):
        assert o["other"] == drafts[perm[i]]["id"] and o["key"] in range(4)
        g = r["rel"]
        is_test = r["split"]=="test"
        rows.append(dict(model=name,id=r["id"],split=r["split"],group=g,
                         block=count[g] if is_test else -1,entropy=r["entropy"],**labels(r,o,name)))
        count[g] += int(is_test)
        cheap.append(np.r_[np.eye(6)[common.REL.index(g)],r["n_in"]/50., r["entropy"]/3.])
    def col(key):
        return np.array([r[key] for r in rows])
    group, training = col("group"), col("split")=="train"
    k,n = col("positive"), col("errors")
    scores = forecasts(x,cheap,group,training,k,n,np.ones(len(rows)),out/("hint_"+name),9042)
    test = []
    for i,r in enumerate(rows):
        if not training[i]:
            r.update({m:float(v[i]) for m,v in scores.items()})
            test.append(r)
    for method in METHODS:
        for r,flag in zip(test, allocate(test,method)):
            r[method+"_flag"] = int(flag)
    summary = {}
    for ksplit in ("train","test"):
        use = col("split")==ksplit
        summary[ksplit] = {m:int(col(m)[use].sum()) for m in
                           ("errors","positive","harmful","baseline","actual","placebo")}
        summary[ksplit]["n"] = int(use.sum())
    return test, summary


def summarize(held, boot):
    summary = {}
    ids = [[r["id"] for r in held[m]] for m in DRAFTERS]
    assert ids[0] == ids[1]
    for m in ["both", *DRAFTERS]:
        models = DRAFTERS if m=="both" else [m]
        def col(f):
            # Shape M x R x S. Keep data paired across models within a subject.
            return np.array([[[r[f] for r in held[k] if r["group"]==g] for g in common.REL]
                             for k in models],dtype=float)
        def ratio(a, den):
            return ratio_ci({g:(a[:,j].sum(0),den[:,j].sum(0)) for j,g in enumerate(common.REL)},boot)
        err, change = col("errors"), col("change")
        unit = np.ones_like(err)
        masked = {}
        for label,s in (("miss",err),("match",1-err),("all",unit)):
            masked[label] = dict(n=int(s.sum()), fixed=int((s*(change>0)).sum()),
                broken=int((s*(change<0)).sum()),
                vs_none=ratio(s*change,s), vs_placebo=ratio(s*(col("actual")-col("placebo")),s),
                none=ratio(s*col("baseline"),s), actual=ratio(s*col("actual"),s),
                placebo=ratio(s*col("placebo"),s))
        methods = {method:col(method+"_flag") for method in METHODS}
        methods["uniform"] = .25*unit
        net = {method:flag*change for method,flag in methods.items()}
        allocation = {method:dict(vs_none=ratio(v,unit), vs_uniform=ratio(v-net["uniform"],unit),
            errors_only_contribution=ratio(v*err,unit),
            matches_only_contribution=ratio(v*(1-err),unit),
            selected_misses=float((methods[method]*err).sum())) for method,v in net.items()}
        summary[m] = dict(hints=masked, allocation=allocation, useful_minus={
            method:ratio(net["useful"]-v,unit) for method,v in net.items() if method!="useful"})
    return summary


def analyze(source,out):
    out.mkdir(parents=True,exist_ok=True)
    reader = common.read_jsonl(source / "reader.jsonl")
    held,counts = {},{}
    for name in DRAFTERS:
        held[name],counts[name] = train(name,reader,out)
    evaluate.writecsv(out / "hint_test.csv",sum(held.values(),[]))
    boot = resamples(common.REL, 100, 853002)
    metrics = compare(held,boot,METHODS)
    actions = summarize(held,boot)
    result = dict(counts=counts,discrimination=metrics,policies=actions)
    save(out / "hint_summary.json", result)
    print("Hint macro",metrics["macro"]["useful"],"net on misses",actions["both"]["hints"]["miss"]["vs_none"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=HERE)
    p.add_argument("--out",type=Path,default=Path("scratch/hints"))
    args = p.parse_args()
    analyze(args.source,args.out)
