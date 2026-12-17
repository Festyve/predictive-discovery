"""Out-of-reader transfer. Keep the original draft classifiers and question bank fixed."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .core import common, evaluate, save
from .stress_design import HERE, MODELS
from .utility_data import DRAFTERS, HERE as OLD, draft_records
from .utility_hints import labels
from .utility_stats import compare, resamples, ratio_ci


def recenter(incoming):
    """Subtract no-draft logit means learned from the other half, blind to keys."""
    seen = {g:0 for g in common.REL}
    folds = []
    for r in incoming:
        seen[r["rel"]] += 1
        folds.append(seen[r["rel"]]%2)
    folds = np.array(folds)
    raw = np.array([r["logits"]["none"] for r in incoming])
    offsets = [raw[folds!=j].mean(0) for j in (0,1)]
    result = []
    for fold,r in zip(folds,incoming):
        values = {k:(np.array(v)-offsets[fold]).tolist() for k,v in r["logits"].items()}
        result.append(dict(r,logits=values,picks={k:int(np.argmax(v)) for k,v in values.items()}))
    return result


def align(source, reader, adjust=False):
    with (OLD/"hint_test.csv").open(newline="") as f:
        original = {(r["model"],r["id"]):r for r in csv.DictReader(f)}
    previous = [r for r in common.read_jsonl(OLD/"reader.jsonl") if r["split"]=="test"]
    incoming = previous if reader=="qwen" else common.read_jsonl(source/(reader+"_reader.jsonl"))
    assert len(previous)==len(incoming)==600
    if adjust:
        incoming = recenter(incoming)
    position = {k:np.bincount([r["picks"][k] for r in incoming],minlength=4).tolist()
                for k in incoming[0]["picks"]}
    result = {}
    for m in DRAFTERS:
        result[m] = []
        drafts = [r for r in draft_records(m) if r["split"]=="test"]
        for d,r,o in zip(drafts,incoming,previous,strict=True):
            assert all(r[k]==o[k] for k in ("id","entity","rel","split","key","other"))
            old = original[m,d["id"]]
            lab = labels(d,r,m)
            assert lab["errors"]==int(old["errors"])
            result[m].append(dict(reader=reader,model=m,id=d["id"],group=d["rel"],
                block=int(old["block"]),useful=float(old["useful"]),cheap=float(old["cheap"]),
                entropy=float(old["entropy"]),flag=int(old["useful_flag"]),**lab))
        assert sum(r["flag"] for r in result[m])==150
    return result,position


def assess(table,boot):
    metrics = compare(table,boot,("useful","cheap","entropy"))
    effects = {}
    for key in ("both",*DRAFTERS):
        sources = DRAFTERS if key=="both" else (key,)
        def col(k):
            arr = np.array([[[r[k] for r in table[m] if r["group"]==g] for g in common.REL]
                            for m in sources])
            assert arr.shape==(len(sources),6,100)
            return arr
        def ratio(a,b):
            return ratio_ci({g:(a[:,j].sum(0),b[:,j].sum(0)) for j,g in enumerate(common.REL)},boot)
        n,u,h = (col(k) for k in ("errors","positive","harmful"))
        a,b,c = (col(k) for k in ("baseline","actual","placebo"))
        flag = col("flag")
        effects[key] = dict(misses=int(n.sum()),corrected=int(u.sum()),spoiled=int(h.sum()),
            shared=int((u*c).sum()),only_true=int((u*(1-c)).sum()),only_unrelated=int((n*(1-a)*c*(1-b)).sum()),
            baseline_accuracy=float(a.mean()),vs_none=ratio(n*(b-a),n),vs_sham=ratio(n*(b-c),n),
            fixed_quarter_minus_uniform=ratio((flag-.25)*(b-a),np.ones_like(a)),
            errors_contribution=ratio(n*(flag-.25)*(b-a),np.ones_like(a)))
    return dict(effects=effects,macro=metrics["macro"],undefined=metrics["undefined"],
                cells=metrics["cells"],pooled=metrics["pooled"])


def run(source,out,readers=("qwen",*MODELS)):
    out.mkdir(parents=True,exist_ok=True)
    rows,summary = [],{}
    boot=resamples(common.REL,100,853002)
    for reader in readers:
        table,pos = align(source,reader)
        rows.extend(sum(table.values(),[]))
        summary[reader]=dict(assess(table,boot),positions=pos)
        adjusted,adjpos=align(source,reader,True)
        summary[reader]["recentered"]=dict(assess(adjusted,boot),positions=adjpos)
        a = summary[reader]["effects"]["both"]
        print(reader,summary[reader]["macro"]["useful"],{k:a[k] for k in
              ("corrected","spoiled","shared","vs_none","vs_sham","fixed_quarter_minus_uniform")},flush=True)
    if "qwen" in summary:
        assert abs(summary["qwen"]["macro"]["useful"]["mean"]-.5239339751462904)<1e-9
    evaluate.writecsv(out/"reader_transfer.csv",rows)
    save(out/"reader_transfer.json",summary)
    return summary


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=HERE)
    p.add_argument("--out",type=Path,default=Path("scratch/stress"))
    a = p.parse_args()
    run(a.source,a.out)
