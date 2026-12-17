"""Primary comparisons using exactly enumerated error and improvement distributions."""
import argparse
from pathlib import Path
import numpy as np

from .core import evaluate, save
from .stress_design import HERE, MODELS, TASKS, N, TRAIN
from .stress_fit import METHODS, records, replay
from .utility_stats import boot_auc, metrics, interval

WIDTH = N-TRAIN
BLOCKS = WIDTH*len(TASKS)


def draws(count=10000):
    rng = np.random.default_rng(190043)
    w = np.zeros((count,BLOCKS))
    for t in range(len(TASKS)):
        for source_tier in range(2):
            idx = np.arange(t*WIDTH+source_tier,(t+1)*WIDTH,2)
            w[:,idx] = rng.multinomial(len(idx),np.ones(len(idx))/len(idx),count)
    return np.vstack((np.ones(BLOCKS),w))


def ci(arr):
    return interval(arr[0],arr[1:])


def quotient(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def exact_auc(k,n,score):
    # Probability masses are fractional. Never turn these into binary labels.
    if k.sum()<=0 or (n-k).sum()<=0:
        return None
    return float(metrics(k,n,score,False)["auroc"])


def auc_draws(k,n,score,ids,weights):
    # Chunk to avoid large temporary matrices for the pooled AUROC.
    return np.concatenate([boot_auc(k,n,score,ids,weights[i:i+400])
                           for i in range(0,len(weights),400)])


def group_ranks(k,n,score,groups,weights):
    blocks = np.repeat(np.arange(BLOCKS),2)
    results = []
    for level in np.unique(groups):
        ix = groups==level
        results.append(auc_draws(k[ix],n[ix],score[ix],blocks[ix],weights))
    return np.mean(results,axis=0)


def means(x,weights):
    return (weights@x)/BLOCKS


def describe_prompts(held):
    def extract(k):
        return np.array([r[k] for r in held])
    e,k = extract("errors"),extract("positive")
    task = np.array([TASKS.index(t) for t in extract("group")])
    combined = 2*task+extract("tier_id")
    report = {}
    for label,ix in [("all",np.ones(len(e),bool))] + [
            (name,task==i) for i,name in enumerate(TASKS)]+[
            (name+("_strong" if flag else "_median"),combined==2*i+flag)
            for i,name in enumerate(TASKS) for flag in (0,1)]:
        w = e[ix]
        report[label]=dict(prompts=int(ix.sum()),error=float(w.mean()),
          useful_mass=float(k[ix].mean()),useful_given_error=float(k[ix].sum()/w.sum()),
          effective_error_prompts=float(w.sum()**2/(w@w)),
          useful_positive_prompts=int((k[ix]>0).sum()),mean_opportunity=float(extract("development")[ix].mean()),
          auc={m:exact_auc(k[ix],w,extract(m)[ix]) for m in METHODS})
    return report


def ranks(held, decisions, weights):
    assert len(held)==2*BLOCKS and len(decisions)==BLOCKS
    assert [(r["group"],r["j"]) for r in decisions]==[(g,j) for g in TASKS for j in range(TRAIN,N)]
    col = lambda table,k:np.array([r[k] for r in table])
    e,k = col(held,"errors"),col(held,"positive")
    task = np.repeat(np.arange(4),WIDTH*2)
    strata = 2*task + col(held,"tier_id")
    total = col(decisions,"pair_weight")
    out = {}
    for m in METHODS:
        score = col(held,m)
        # Confidence intervals for the focal model and main baselines.
        w = weights if m in ("usefulness","prompt","development","task","tier","template") else weights[:1]
        v = dict(pooled=group_ranks(k,e,score,np.zeros_like(task),w),
                 within_task=group_ranks(k,e,score,task,w),
                 within_tier=group_ranks(k,e,score,strata,w))
        wins = col(decisions,m+"_wins")
        by_task=[]
        for i in range(len(TASKS)):
            subset = slice(i*WIDTH,(i+1)*WIDTH)
            by_task.append(quotient(w[:,subset]@wins[subset],w[:,subset]@total[subset]))
        v["matched"]=np.mean(by_task,axis=0)
        v["pooled_minus_within"]=v["pooled"]-v["within_task"]
        v["within_minus_matched"]=v["within_task"]-v["matched"]
        out[m] = v
    for m in ("prompt","development","task","tier","template"):
        for metric in ("pooled","within_task","within_tier","matched"):
            out["usefulness"][metric+"_minus_"+m] = out["usefulness"][metric]-out[m][metric]
    return out


def action_estimates(decisions,weights):
    out = {}
    def col(key):
        return np.array([r[key] for r in decisions])
    for label in ("","conditional_"):
        baselines = ("uniform","best","ceiling",*METHODS)
        keys = [label+b for b in baselines] + ([] if label else ["improve","edit","alternative"])
        for key in keys:
            out[key] = means(col(key),weights)
        for key in keys:
            if key not in (label+"ceiling",label+"usefulness"):
                out[label+"usefulness_minus_"+key]=out[label+"usefulness"]-out[key]
        out[label+"product_minus_uniform"]=out[label+"product"]-out[label+"uniform"]
    out["best_minus_improve"] = out["best"] - out["improve"]
    out["template_minus_uniform"] = out["template"] - out["uniform"]
    out["prompt_minus_uniform"] = out["prompt"] - out["uniform"]
    return out


def by_task(decisions):
    result = {}
    for t in TASKS:
        sub = [r for r in decisions if r["group"]==t]
        def arr(k):
            return np.array([r[k] for r in sub])
        w = arr("pair_weight")
        result[t] = dict(matched={m:float(arr(m+"_wins").sum()/w.sum()) if w.sum()>0 else None
                                 for m in METHODS},
                         informative=int((w>0).sum()),effective_pairs=float(w.sum()**2/(w@w)) if w.sum()>0 else 0.,
                         gain={m:float(arr(m).mean()) for m in ("uniform","usefulness","product","edit",
                                          "alternative","improve","best","ceiling","conditional_ceiling")},
                         delta=float(np.mean(arr("usefulness")-arr("uniform"))))
    return result


def report(xs):
    return {k:(ci(x) if len(x)>1 else dict(mean=float(x[0]) if np.isfinite(x[0]) else None)) for k,x in xs.items()}


def summarize(results):
    keys = list(results[0])
    return {key:np.mean([r[key] for r in results],axis=0) for key in keys}


def analyze(source,out,names=MODELS):
    out.mkdir(exist_ok=True,parents=True)
    w = draws()
    summary, ranks_by_model, actions, prompts, decisions = {},[],[],[],[]
    for name in names:
        data,control = records(name,source,out)
        held = [r for r in data if not r["training"]]
        chosen = replay(held,control)
        signal = ranks(held,chosen,w)
        policy = action_estimates(chosen,w)
        ranks_by_model.append(signal)
        actions.append(policy)
        prompts.extend(data)
        decisions.extend(chosen)
        summary[name] = dict(support=describe_prompts(held), tasks=by_task(chosen),
                      ranks={m:report(vals) for m,vals in signal.items()},policies=report(policy))
        print(name, {k:float(v[0]) for k,v in signal["usefulness"].items() if "minus" not in k},
              "vs uniform",ci(policy["usefulness_minus_uniform"]),flush=True)
    combined = {m:report(summarize([obj[m] for obj in ranks_by_model])) for m in METHODS}
    summary["combined"] = dict(ranks=combined,policies=report(summarize(actions)))
    evaluate.writecsv(out/"exact_prompts.csv",prompts)
    evaluate.writecsv(out/"exact_decisions.csv",decisions)
    save(out/"exact_summary.json",summary)
    return summary


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=HERE)
    p.add_argument("--out",type=Path,default=Path("scratch/stress"))
    a=p.parse_args()
    analyze(a.source,a.out)
