"""Independent checks of path ordering, within-setting bounds and factual transfer."""
import csv
import json
import math

import numpy as np

from .core import common
from .stress_design import HERE, MODELS, TASKS, TRAIN, N, CODES
from .utility_model import Model


def read(name):
    with (HERE/name).open(newline="") as f:
        return list(csv.DictReader(f))


def chance(scores,i):
    return 1./sum(math.exp(z-scores[i]) for z in scores)


def check_exact():
    forecast = read("exact_prompts.csv")
    actions = read("exact_decisions.csv")
    lookup = {(r["model"],r["group"],int(r["j"])):r for r in actions}
    assert len(forecast)==2048 and len(lookup)==len(actions)==512
    bank = np.load(HERE/"bank.npy",allow_pickle=False)
    summary = json.loads((HERE/"exact_summary.json").read_text())
    points, bounds = [],[]
    checked = 0
    for m in MODELS:
        raw = common.read_jsonl(HERE/(m+"_exact.jsonl"))
        states = np.load(HERE/(m+"_exact.npy"),allow_pickle=False)
        probe = Model.load(HERE/(m+"_probe_usefulness.npy"))
        p = probe.predict(states)
        assert len(p)==len(raw)==1280
        pred = [r for r in forecast if r["model"]==m]
        for row in pred:
            task,j = row["group"],int(row["j"])
            ix = int(row["state_ix"])
            r = raw[ix]
            assert (task,j,row["arm"])==(r["task"],r["j"],r["arm"])
            assert abs(p[ix]-float(row["usefulness"]))<1e-8
            if j%16==3:
                dev,valid,test,known,useful,payoff = bank[TASKS.index(task)*N+j]
                ref = CODES.index(row["reference"])
                digits = r["logits"]
                e,k,g = 0.,0.,0.
                for ci,c in enumerate(CODES):
                    if ci==ref:
                        continue
                    a,b,d="ABCDE".index(c[0]),"+-*/".index(c[1]),"ABCDE".index(c[2])
                    pr=chance(digits[0],a)*chance(digits[1][a],b)*chance(digits[2][a][b],d)
                    e+=pr
                    if not known[ci]:
                        k+=pr*float(test[ci]-test[ref]>.1)
                        if valid[ci]>valid[ref]+1e-9:
                            g+=pr*(test[ci]-test[ref])
                assert abs(float(row["errors"])-e)<1e-9
                assert abs(float(row["positive"])-k)<1e-9
                assert abs(float(row["expected"])-g)<1e-9
                checked+=1
        for i in range(0,len(pred),2):
            a,b=pred[i:i+2]
            if int(a["j"])<TRAIN:
                continue
            act=lookup[m,a["group"],int(a["j"])]
            u,v=[float(r["expected"]) for r in (a,b)]
            first,second=[float(r["usefulness"]) for r in (a,b)]
            gain=(u-v)*np.sign(first-second)/2
            ceiling=max(u,v)-(u+v)/2
            assert abs(float(act["ceiling"])-ceiling)<1e-9
            assert abs(float(act["usefulness"])-float(act["uniform"])-gain)<1e-9
            assert abs(gain)<=ceiling+1e-9
            points.append(gain)
            bounds.append(ceiling)
    pol=summary["combined"]["policies"]
    assert abs(np.mean(points)-pol["usefulness_minus_uniform"]["mean"])<1e-9
    assert abs(np.mean(bounds)-pol["ceiling"]["mean"])<1e-9
    print("Verified",len(points),"paired prompt decisions and",checked*100,"scalar path slots")


def check_readers():
    rows=read("reader_transfer.csv")
    stats=json.loads((HERE/"reader_transfer.json").read_text())
    assert len(rows)==3600
    for name in ("qwen",*MODELS):
        selected = [r for r in rows if r["reader"]==name]
        assert len(selected)==1200
        miss = [r for r in selected if int(r["errors"])]
        assert len(miss)==778
        effect = stats[name]["effects"]["both"]
        a = sum(r["actual"]>r["baseline"] for r in miss)
        b = sum(r["actual"]<r["baseline"] for r in miss)
        assert (a,b)==(effect["corrected"],effect["spoiled"])
        assert abs((a-b)/len(miss)-effect["vs_none"]["mean"])<1e-9
        paired = sum(int(r["actual"])-int(r["placebo"]) for r in miss)
        assert abs(paired/len(miss)-effect["vs_sham"]["mean"])<1e-9
    print("Verified all 3,600 transfer decisions and conditional hint gains")
