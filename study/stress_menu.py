"""Post-hoc control for the number and order of intentional proposals."""
from pathlib import Path
import argparse
import csv
import numpy as np

from .core import common, evaluate, save
from .stress_analysis import ci, draws, means
from .stress_design import HERE, MODELS, N, TASKS, TRAIN, prompt
from .stress_fit import law
from .stress_switch import SETTINGS


def select(a,b):
    """A tie keeps the original action. Repeat outcomes never determine the choice."""
    return np.where(a[:,0:1]>=b[:,0:1],a,b)


def scores(first,last,direct,reverse,utility):
    copy_both = select(first,last)
    direct_both = select(direct,reverse)
    either = select(direct_both,copy_both)
    mixed = select(direct,last)
    adaptive = select(direct,utility)
    return dict(copy_mix=(first+last)/2,direct_mix=(direct+reverse)/2,
         direct=direct,reverse=reverse,copy_both=copy_both,direct_both=direct_both,
         mixed=mixed,adaptive=adaptive,all_four=either,
         copy_vs_direct_mix=(first+last-direct-reverse)/2,
         copy_vs_direct_best=copy_both-direct_both,
         add_direct=direct_both-direct,add_last=mixed-direct,add_utility=adaptive-direct,
         add_last_vs_direct=mixed-direct_both,add_utility_vs_direct=adaptive-direct_both,
         add_both_to_direct_pair=either-direct_both)


def run(source,out):
    bank = np.load(source/"bank.npy",allow_pickle=False)
    old = np.stack([bank[TASKS.index(t)*N+j,5] for t,j in SETTINGS])
    new = np.load(out/"repeat_payoff.npy",allow_pickle=False)
    gain = np.stack([old,new],axis=1)
    with (out/"switch.csv").open(newline="") as f:
        rows = {(r["model"],r["task"],int(r["j"])):r for r in csv.DictReader(f)}
    results,log,arrays = {},[],[]
    weights = draws()
    for m in MODELS:
        raw = common.read_jsonl(source/(m+"_exact.jsonl"))
        other = common.read_jsonl(source/(m+"_reverse.jsonl"))
        hidden = np.load(source/(m+"_reverse.npy"),allow_pickle=False)
        assert len(other)==len(SETTINGS)==len(hidden) and np.isfinite(hidden).all()
        for (t,j),r in zip(SETTINGS,other,strict=True):
            assert (r["task"],r["j"],r["arm"],r["text"])==(t,j,"reverse",prompt(t,j,"reverse"))
        probs = {(r["task"],r["j"],r["arm"]):law(r)[0] for r in raw+other if r["j"]>=TRAIN}
        assert len(probs)==4*len(SETTINGS)
        def payoff(arm):
            p = np.stack([probs[t,j,arm] for t,j in SETTINGS])
            return np.einsum("ij,ikj->ik",p,gain)
        def field(key):
            return np.array([[float(rows[m,t,j][part+"_"+key]) for part in ("original","repeat")]
                             for t,j in SETTINGS])
        first,last,direct,reverse = map(payoff,("first","last","improve","reverse"))
        report = scores(first,last,direct,reverse,field("utility"))
        for k,v in (("copy_both","copy_oracle"),("copy_mix","uniform"),("direct","direct")):
            np.testing.assert_allclose(report[k],field(v),atol=1e-10)
        for i,(t,j) in enumerate(SETTINGS):
            row = dict(model=m,task=t,j=j)
            for col,part in enumerate(("original","repeat")):
                row.update({part+"_"+k:float(v[i,col]) for k,v in report.items()})
            log.append(row)
        arrays.append(report)
    combined = {k:np.mean([r[k] for r in arrays],axis=0) for k in arrays[0]}
    for m,report in zip((*MODELS,"combined"),arrays+[combined],strict=True):
        results[m] = {part:{k:ci(means(v[:,i],weights)) for k,v in report.items()}
                      for i,part in enumerate(("original","repeat"))}
        print(m,"extra value of both copy prompts vs both direct prompts",
              results[m]["repeat"]["add_both_to_direct_pair"],flush=True)
    evaluate.writecsv(out/"menu.csv",log)
    save(out/"menu_summary.json",results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=HERE)
    p.add_argument("--out",type=Path,default=Path("scratch/stress"))
    args=p.parse_args()
    run(args.source,args.out)
