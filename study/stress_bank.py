"""Independent verifiers for the exact study, shared by both language models."""
from pathlib import Path
import argparse

import numpy as np

from .core import evaluate
from .stress_design import CODES, N, TASKS, evaluate_case


def build(out):
    out.mkdir(exist_ok=True,parents=True)
    data, log = [], []
    for task in TASKS:
        for j in range(N):
            ids, dev, val, test, known, useful, payoff = evaluate_case(task,j)
            data.append(np.stack([dev,val,test,known,useful,payoff]))
            log.append(dict(task=task,j=j,reference=CODES[ids[0]],foil1=CODES[ids[1]],foil2=CODES[ids[2]],
                            tier="strong" if j%2 else "median",dev=dev[ids[0]],test=test[ids[0]],
                            opportunity=int(useful.sum()),unknown=int((~known).sum())))
        print("Scored",task,"with",N,"settings",flush=True)
    bank = np.array(data)
    assert bank.shape==(len(TASKS)*N,6,100)
    np.save(out/"bank.npy",bank)
    evaluate.writecsv(out/"bank.csv",log)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    build(parser.parse_args().out)
