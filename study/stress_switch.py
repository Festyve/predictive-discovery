"""Exploratory switch to an optional copy action, scored again on fresh cases."""
import argparse
import csv
from pathlib import Path
import numpy as np

from .core import common, evaluate, save
from .stress_design import CODES, HERE, N, MODELS, TASKS, TRAIN, design, quality
from .stress_fit import law

SETTINGS = [(t,j) for t in TASKS for j in range(TRAIN,N)]


def cross_switch(delta, group, fold):
    """Choose an action using only outcomes in the complementary fold."""
    assert delta.shape == group.shape == fold.shape
    take = np.zeros(len(delta),bool)
    for g in np.unique(group):
        for f in (0,1):
            use = (group==g)&(fold!=f)
            assert use.any()
            take[(group==g)&(fold==f)] = delta[use].mean()>0
    return take


def fresh(source):
    with (source/"bank.csv").open(newline="") as f:
        refs = {(r["task"],int(r["j"])):r["reference"] for r in csv.DictReader(f)}
    bank = np.load(source/"bank.npy",allow_pickle=False)
    gains = []
    for t,j in SETTINGS:
        src = CODES.index(refs[t,j])
        _,valid,_,known,_,old = bank[TASKS.index(t)*N+j]
        trial,_ = quality(design(t,j),3,1024)
        allow = (~known.astype(bool)) & (valid>valid[src]+1e-9)
        new = np.where(allow,trial-trial[src],0.)
        assert new[src]==0 and np.all(old[~allow]==0)
        gains.append(np.stack([old,new]))
        if j==N-1:
            print("Repeated 1,024 fresh cases for each held-out",t,"setting",flush=True)
    return np.stack(gains)


def run(source,out):
    # Only the two proposed copy prompts and deliberate improvement can be chosen.
    data = fresh(source)
    np.save(out/"repeat_payoff.npy",data[:,1,:])
    with (out/"exact_prompts.csv").open(newline="") as f:
        scores = {(r["model"],r["group"],int(r["j"]),r["arm"]):float(r["usefulness"])
                  for r in csv.DictReader(f) if int(r["training"])==0}
    task = np.array([TASKS.index(t) for t,_ in SETTINGS])
    tier = np.array([j%2 for _,j in SETTINGS])
    fold = np.array([(j//2)%2 for _,j in SETTINGS])
    n = len(task)
    assert n==256
    info, details = {},[]
    for model in MODELS:
        raw = common.read_jsonl(source/(model+"_exact.jsonl"))
        probs = {(r["task"],r["j"],r["arm"]):law(r)[0] for r in raw if r["j"]>=TRAIN}
        def payoff(arm):
            p = np.stack([probs[t,j,arm] for t,j in SETTINGS])
            return np.einsum("ij,ikj->ik",p,data)
        first,last,direct = map(payoff,("first","last","improve"))
        signed = np.array([np.sign(scores[model,t,j,"first"]-scores[model,t,j,"last"])
                           for t,j in SETTINGS])[:,None]
        uniform = (first+last)/2
        utility = uniform+signed*(first-last)/2
        oracle = np.where(first[:,0:1]>=last[:,0:1],first,last)
        optional = np.where(oracle[:,0:1]>direct[:,0:1],oracle,direct)
        delta = (utility-direct)[:,0]
        switches = {"task":cross_switch(delta,task,fold),
                    "tier":cross_switch(delta,2*task+tier,fold)}
        vectors = dict(direct=direct,uniform=uniform,utility=utility,copy_oracle=oracle,
                       utility_over_uniform=utility-uniform,utility_over_direct=utility-direct,
                       oracle_over_direct=oracle-direct,optional_over_direct=optional-direct)
        for key,on in switches.items():
            vectors[key+"_over_direct"] = on[:,None]*(utility-direct)
        assert (vectors["optional_over_direct"][:,0]>=0).all()
        for i,(t,j) in enumerate(SETTINGS):
            row = dict(model=model,task=t,j=j,fold=int(fold[i]),tier=int(tier[i]),
                       best_copy=int(oracle[i,0]>direct[i,0]),
                       **{"use_"+k:int(v[i]) for k,v in switches.items()})
            for run_id,prefix in enumerate(("original","repeat")):
                row.update({prefix+"_"+k:float(v[i,run_id]) for k,v in vectors.items()})
            details.append(row)
        info[model] = {label:{k:float(v[:,i].mean()) for k,v in vectors.items()}
                       for i,label in enumerate(("original","repeat"))}
        info[model]["switches"] = dict(total=n,best_copy=int((oracle[:,0]>direct[:,0]).sum()),
                                      **{k:int(v.sum()) for k,v in switches.items()})
        print(model,info[model],flush=True)
    evaluate.writecsv(out/"switch.csv",details)
    save(out/"switch_summary.json",info)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=HERE)
    parser.add_argument("--out",type=Path,default=Path("scratch/stress"))
    args=parser.parse_args()
    run(args.source,args.out)
