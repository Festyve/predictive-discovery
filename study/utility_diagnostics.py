"""Post-hoc measurement checks, never used to revise the original selections."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .core import SCALE, common, evaluate, rules, save
from .design import qualities
from .utility_data import COPY_MODELS, DRAFTERS, HERE, N, TRAIN, draft_records, setting
from .utility_model import fit
from .utility_search import MARGIN, score_block
from .utility_stats import boot_auc, compare, interval, metrics, resamples


def decompose(train, test):
    g = np.array([r["group"] for r in test])
    rate = {}
    for key in sorted(set(g)):
        base = [r for r in train if r["group"] == key]
        rate[str(key)] = sum(r["positive"] for r in base)/sum(r["errors"] for r in base)
    k,n,s = (np.array([r[a] for r in test]) for a in ("positive","errors","useful"))
    auc = metrics(k,n,s)["auroc"]
    base = metrics(k,n,np.array([rate[str(v)] for v in g]))["auroc"]
    pairs = k.sum()*(n-k).sum()
    total,correct = 0,0.
    for level in rate:
        sel = g==level
        count = k[sel].sum() * (n[sel]-k[sel]).sum()
        if count:
            total += count
            correct += count * metrics(k[sel],n[sel],s[sel])["auroc"]
    return dict(rates=rate, pooled=auc, stratum_only=base, same_fraction=total/pairs,
                same_auc=correct/total, different_auc=(auc*pairs-correct)/(pairs-total))


def sensitivity(test, groups, count):
    rng = np.random.default_rng(920836)
    scores = []
    for g in groups:
        w = rng.exponential(size=(10000,count))
        w *= count/w.sum(axis=1,keepdims=True)
        for records in test.values():
            k,n,s,b = (np.array([r[a] for r in records if r["group"]==g])
                       for a in ("positive","errors","useful","block"))
            if k.sum() and n.sum()>k.sum():
                scores.append(boot_auc(k,n,s,b,w))
    return np.quantile(np.mean(scores,axis=0),[.025,.975]).tolist()


def shuffle(name,rows,source):
    rng = np.random.default_rng(923478 + COPY_MODELS.index(name))
    x = np.concatenate([np.load(folder/file,allow_pickle=False)[::2] for folder,file in
                        [(common.DATA,name+"_quote.npy"),(source,name+".npy")]])
    assert len(x)==len(rows)
    train = np.array([r["split"]!="test" for r in rows])
    g = np.array([r["group"] for r in rows])
    k,n = (np.array([r[v] for r in rows]) for v in ("positive","errors"))
    out = []
    for i in range(200):
        if i==0:
            s = np.array([r["useful"] for r in rows])
        else:
            target = np.zeros(len(x))
            for task in rules.TASKS:
                idx = np.flatnonzero(train & (g==task))
                slots = rng.permutation(np.repeat(idx,n[idx]))
                np.add.at(target,slots[:k[idx].sum()],1.)
            m = fit(x[train],target[train],n[train])
            s = m.predict(x)
        def auc(sel):
            return metrics(k[sel],n[sel],s[sel])["auroc"]
        out.append([auc(~train),np.mean([auc((~train)&(g==t)) for t in rules.TASKS])])
    return np.asarray(out)


def fresh(source, name, held):
    bank = common.read_jsonl(source / (name+".jsonl"))
    records = []
    for t,task in enumerate(rules.TASKS):
        for j in range(TRAIN,N):
            base = 6*(t*N+j)
            group = bank[base:base+6]
            d = setting(task,j)
            actions = [r for r in held if r["rid"]==d["rid"]]
            original = score_block(d,group)
            assert [a["output"] for a in actions]==[r["output"] for r in original]
            assert [a["positive"] for a in actions]==[r["positive"] for r in original]
            ref = group[0]["target"]
            samples = [c for row in group[::2] for c in row["samples"]]
            known = rules.refs(task)+[c for r in group for c in r["library"]]
            codes = list(dict.fromkeys(known+samples))
            sig = evaluate.scores_for(d,codes)[2]
            exclude = {sig[c] for c in known}
            a = dict(zip(codes,qualities(d,codes,6,256)))
            b = dict(zip(codes,qualities(d,codes,7,1024)))
            useful = lambda c, score: sig[c] not in exclude and score[c]-score[ref]>MARGIN
            good = [c for c in samples if useful(c,a)]
            assert len(good)==sum(r["positive"] for r in actions)
            win = max(actions,key=lambda r:r["useful"])["output"]
            records.append(dict(model=name,group=task,block=j-TRAIN,
                positive=len(good), replicated=sum(int(useful(c,b)) for c in good),
                fresh_positive=sum(int(useful(c,b)) for c in samples),
                chosen=b[win]-b[ref],uniform=np.mean([b[r["output"]]-b[ref] for r in actions])))
    return records


def analyze_copy(source,out):
    with (out/"copy_prompts.csv").open(newline="") as f:
        full = [{**r,**{key:int(r[key]) for key in ("positive","errors","block","rid")},
                 "useful":float(r["useful"])} for r in csv.DictReader(f)]
    held = {}
    shifts, series, checks = {}, [], []
    for name in COPY_MODELS:
        rows = [r for r in full if r["model"]==name]
        held[name] = [r for r in rows if r["split"]=="test"]
        shifts[name] = decompose([r for r in rows if r["split"]!="test"],held[name])
        series.append(shuffle(name,rows,source))
        checks.extend(fresh(source,name,held[name]))
    sensitivity_ci = sensitivity(held,rules.TASKS,N-TRAIN)
    evaluate.writecsv(out/"copy_fresh.csv",checks)
    boot = resamples(rules.TASKS,N-TRAIN,853001)
    values = np.array([r["chosen"]-r["uniform"] for r in checks]).reshape(2,2,N-TRAIN).mean(0)
    sims = np.mean([boot[t]@a/(N-TRAIN) for t,a in zip(rules.TASKS,values)],axis=0)
    repeat = {key:sum(r[key] for r in checks) for key in ("positive","replicated","fresh_positive")}
    repeat["vs_uniform"] = interval(values.mean(),sims)
    rank = np.mean(series,axis=0)
    null = {name:dict(observed=x[0], median=float(np.median(x[1:])),
                      limits=np.quantile(x[1:],[.025,.975]).tolist(),upper_tail=float(np.mean(x>=x[0])))
            for name,x in zip(("pooled","macro"),rank.T)}
    np.save(out/"copy_shuffle.npy",np.stack(series))
    report = dict(strata=shifts, exponential=sensitivity_ci, shuffle=null, fresh=repeat)
    save(out/"copy_diagnostics.json",report)
    print("Copy sensitivity",report)
    return report


def stricter_hints(reader, out):
    """Count changes shared with the permuted draft, then refit using exclusive fixes."""
    held,counts = {},{}
    for m in DRAFTERS:
        drafts = draft_records(m)
        x = np.load((SCALE if m=="qwen7" else common.DATA) / (m+"_qa.npy"),allow_pickle=False)
        training = np.array([r["split"]=="train" for r in drafts])
        n = np.array([r["error"] for r in drafts])
        correct = lambda key: np.array([r["picks"][key]==r["key"] for r in reader])
        none,real,sham = (correct(a) for a in ("none",m,m+"_shuffle"))
        k = n * (~none & real & ~sham)
        predictor = fit(x[training],k[training],n[training])
        predictor.dump(out / ("strict_"+m+"_useful.npy"))
        scores = predictor.predict(x)
        seen = {g:0 for g in common.REL}
        held[m] = []
        for i in np.where(~training)[0]:
            group = drafts[i]["rel"]
            held[m].append(dict(group=group,block=seen[group],positive=k[i],
                                errors=n[i],useful=scores[i]))
            seen[group] += 1
        def count(mask):
            return int(np.sum((n>0) & ~training & mask))
        counts[m] = dict(training=int(k[training].sum()), exclusive=count(~none & real & ~sham),
                         placebo_only=count(~none & ~real & sham),shared=count(~none & real & sham),
                         shared_harms=count(none & ~real & ~sham))
    return dict(counts=counts,metrics=compare(held,resamples(common.REL,100,853002),("useful",)))


def analyze_hints(source,out):
    from .utility_hints import labels
    reader = common.read_jsonl(source/"reader.jsonl")
    with (out/"hint_test.csv").open(newline="") as f:
        rows = [{**r,**{key:int(r[key]) for key in ("positive","errors","block")},
                 "useful":float(r["useful"])} for r in csv.DictReader(f)]
    shifts, test = {}, {}
    for m in DRAFTERS:
        drafts = draft_records(m)
        train = [dict(group=r["rel"],**labels(r,o,m)) for r,o in zip(drafts,reader)
                 if r["split"]=="train"]
        test[m] = [r for r in rows if r["model"]==m]
        shifts[m] = decompose(train,test[m])
    report = dict(strata=shifts,exponential=sensitivity(test,common.REL,100),
                  strict=stricter_hints(reader,out))
    save(out/"hint_diagnostics.json",report)
    print("Hint sensitivity",report["strict"]["counts"], report["strict"]["metrics"]["macro"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=HERE)
    p.add_argument("--out",type=Path,default=Path("scratch/reanalysis"))
    p.add_argument("part", choices=["copy","hint"])
    args = p.parse_args()
    (analyze_copy if args.part=="copy" else analyze_hints)(args.source,args.out)
