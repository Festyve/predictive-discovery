"""Independent, scalar checks for archived conditional utility decisions."""
import csv
import json

import numpy as np

from .core import SCALE, common
from .utility_data import COPY_MODELS, DRAFTERS, HERE, N, TRAIN, draft_records
from .utility_model import Model


def table(name):
    with (HERE/name).open(newline="") as f:
        return list(csv.DictReader(f))


def manual_auc(rows):
    cases = [float(r["useful"]) for r in rows for _ in range(int(r["positive"]))]
    others = [float(r["useful"]) for r in rows for _ in range(int(r["errors"])-int(r["positive"]))]
    if not cases or not others:
        return None
    wins = sum((a>b)+.5*(a==b) for a in cases for b in others)
    return wins / (len(cases)*len(others))


def check_auc(data, rows):
    valid = []
    for m,groups in data["discrimination"]["cells"].items():
        for group,report in groups.items():
            subset = [r for r in rows if r["group"]==group and r["model"]==m]
            auc = manual_auc(subset)
            expected = report["useful"]["auroc"]
            if auc is None:
                assert expected is None
            else:
                assert abs(auc-expected)<1e-10
                valid.append(auc)
    assert abs(np.mean(valid)-data["discrimination"]["macro"]["useful"]["mean"])<1e-10


def audit_copy():
    data = json.loads((HERE/"copy_summary.json").read_text())
    rows = [r for r in table("copy_prompts.csv") if r["split"]=="test"]
    decisions = table("copy_decisions.csv")
    check_auc(data,rows)
    differences = []
    for m in COPY_MODELS:
        selected = [r for r in rows if r["model"]==m]
        states = np.load(HERE/(m+".npy"),allow_pickle=False)
        ix = [i for i in range(0,len(states),2) if (i//6)%N>=TRAIN]
        assert len(ix)==len(selected)==(N-TRAIN)*6
        probe = Model.load(HERE/("copy_"+m+"_useful.npy"))
        assert np.allclose(probe.predict(states[ix]),[float(r["useful"]) for r in selected],atol=1e-8)
        for r in decisions:
            if r["model"]!=m:
                continue
            options = [o for o in selected if o["rid"]==r["rid"]]
            assert len(options)==3
            win = max(options,key=lambda o:float(o["useful"]))
            assert win["catalog"]==r["useful_catalog"] and win["reward"]==r["useful"]
            differences.append(float(win["reward"])-sum(float(o["reward"]) for o in options)/3)
    effect = data["policies"]["both"]["all"]["useful_minus"]["uniform"]["mean"]
    assert abs(effect-np.mean(differences))<1e-10
    print("Verified saved copy classifiers, macro AUROC and",len(differences),"choices")


def audit_hints():
    data = json.loads((HERE/"hint_summary.json").read_text())
    rows = table("hint_test.csv")
    check_auc(data,rows)
    reader = {r["id"]:r for r in common.read_jsonl(HERE/"reader.jsonl")}
    for m in DRAFTERS:
        subset = [r for r in rows if r["model"]==m]
        drafts = draft_records(m)
        ix = [i for i,r in enumerate(drafts) if r["split"]=="test"]
        states = np.load((SCALE if m=="qwen7" else common.DATA)/(m+"_qa.npy"),allow_pickle=False)
        probe = Model.load(HERE/("hint_"+m+"_useful.npy"))
        assert np.allclose(probe.predict(states[ix]),[float(r["useful"]) for r in subset],atol=1e-8)
        assert sum(int(r["useful_flag"]) for r in subset)==150
        for i,r in zip(ix,subset,strict=True):
            rec = reader[r["id"]]
            assert drafts[i]["id"]==r["id"]
            def answer(k):
                scores = rec["logits"][k]
                return int(scores.index(max(scores))==rec["key"])
            gain = answer(m)-answer("none")
            assert gain==int(r["change"])
            assert int(r["positive"])==int(gain>0)*drafts[i]["error"]
            assert int(r["harmful"])==int(gain<0)*drafts[i]["error"]
    print("Verified hint probes, macro AUROC, selections and",len(rows),"paired held-out records")
