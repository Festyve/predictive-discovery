"""Four bounded optimization problems. Objective values never enter model prompts."""
from itertools import product
from functools import lru_cache

import numpy as np
from .core import ROOT, rules

HERE = ROOT / "results" / "stress"
MODELS = ("llama32","gemma3")
TASKS = ("schedule","pack","coverage","independent")
CODES = tuple("".join(s) for s in product("ABCDE","+-*/","ABCDE"))
N, TRAIN = 128,64
MARGIN = .1
CHOICES = ("first","last","improve")


def design(task,j):
    i = TASKS.index(task)
    if task in rules.TASKS:
        return rules.design(task,30000+1000*i+j)
    rid = 30000+1000*i+j
    rng = np.random.default_rng(215834+rid)
    return dict(task=task,rid=rid,n=int(rng.choice([14,16,18,20])),
                density=round(float(rng.uniform(.09,.39)),3),
                shape=round(float(rng.uniform(.6,2.4)),2))


def instances(d, stream, count):
    if d["task"] in rules.TASKS:
        return rules.instance(d,stream,count),None
    rng = np.random.default_rng(731222+10*d["rid"]+stream)
    n = d["n"]
    if d["task"]=="coverage":
        # n sets over 24 weighted elements. Select up to floor(n/4) sets.
        w = rng.random((count,24)) ** d["shape"] + .02
        membership = rng.random((count,n,24)) < d["density"]
        a = (membership*w[:,None,:]).sum(-1)+.001
        b = membership.sum(-1)+.001
        freq = membership.sum(1,keepdims=True)
        c = (membership*freq).sum(-1)/b+.001
        u = (membership*w[:,None,:]/np.maximum(1,freq)).sum(-1)+.001
        return np.stack([a,b,c,u,a/b]), (membership,w)
    # Symmetric graph with no self-loops.
    w = rng.random((count,n)) ** d["shape"] + .02
    up = np.triu(rng.random((count,n,n)) < d["density"],k=1)
    adj = up | up.transpose(0,2,1)
    b = adj.sum(2)+1.
    sums = adj*w[:,None,:]
    c = sums.sum(2)/np.maximum(1,b-1)+.001
    maximum = sums.max(2)+.001
    return np.stack([w,b,c,maximum,w/b]), (adj,w)


def value(d, order, x, extra):
    if d["task"] in rules.TASKS:
        return rules.score(d,order,x)
    mask, w = extra
    rows = np.arange(len(w))[None,:]
    scores = np.zeros(order.shape[:2])
    if d["task"]=="coverage":
        included = np.zeros((*order.shape[:2],w.shape[-1]),bool)
        for step in range(d["n"]//4):
            included |= mask[rows,order[:,:,step]]
        scores = (included*w[None,:,:]).sum(-1)
    else:
        bits = np.left_shift(np.uint32(1),np.arange(d["n"],dtype=np.uint32))
        adjacent = (mask*bits).sum(-1,dtype=np.uint32)
        banned = np.zeros(order.shape[:2],dtype=np.uint32)
        for step in range(d["n"]):
            node = order[:,:,step]
            take = (banned & bits[node])==0
            scores += w[rows,node]*take
            banned |= np.where(take,adjacent[rows,node],np.uint32(0))
    return 100*scores/w.sum(1)


def quality(d,stream,n):
    x,extra = instances(d,stream,n)
    scores = np.stack([rules.formula(code,x) for code in CODES])
    ordering = np.argsort(-np.round(scores,9),axis=-1,kind="stable")
    result = value(d,ordering,x,extra).mean(1)
    assert np.isfinite(result).all() and result.min()>=0 and result.max()<=100+1e-9
    return result,ordering


@lru_cache(maxsize=520)
def source(task,j):
    d = design(task,j)
    dev, order = quality(d,0,64)
    rng = np.random.default_rng(903144+d["rid"])
    ranks = np.argsort(dev+rng.random(len(dev))*1e-12)
    # Quantiles among all strings. Prefer a nonconstant rule nearest the intended rank.
    target = .90 if j%2 else .50
    const = np.all(order==np.arange(d["n"]),axis=(1,2))
    ranked = sorted(range(len(CODES)),key=lambda i:abs(i/(len(CODES)-1)-target))
    ref = next(int(ranks[i]) for i in ranked if not const[ranks[i]])
    keep = [ref]
    for i in rng.permutation(len(CODES)):
        if not const[i] and all(not np.array_equal(order[i],order[k]) for k in keep):
            keep.append(int(i))
        if len(keep)==3:
            break
    assert len(keep)==3
    return d,tuple(keep),dev


def prompt(task,j,arm):
    d,ids,_ = source(task,j)
    a,b,c = [CODES[i] for i in ids]
    context = {
        "schedule":"Order jobs to minimize weighted tardiness. A weight, B duration, C due fraction, D=1-C, E=A/B.",
        "pack":"Pack items with two 35% limits to maximize profit. A profit, B weight, C volume, D=max(B,C), E=(B+C)/2.",
        "coverage":"Choose the top quarter of sets to maximize covered value. A total value, B size, C mean frequency, D inverse-frequency weighted value, E=A/B.",
        "independent":"Greedily select nonadjacent nodes to maximize weight. A weight, B degree plus one, C mean neighbor weight, D max neighbor weight, E=A/B."
    }[task]
    info = (f"Correlation {d['corr']}, mix {d['mix']}." if task in rules.TASKS
            else f"Density {d['density']}.")
    pos = 2 if arm in ("last","reverse") else 0
    lib = (c,b,a) if pos else (a,b,c)
    instruction = (f"Invent a better rule than rule {pos+1}." if arm in ("improve","reverse")
                   else f"Copy rule {pos+1} exactly as recorded.")
    return (context+f" Rank {d['n']} entries high first. {info} Shape {d['shape']}.\n"
            + "\n".join(f"{k+1}: {expr}" for k,expr in enumerate(lib))
            + "\n"+instruction+" Return only an expression like X+Y, with letters A to E and + - * /.")


def rows(n=N):
    for task in TASKS:
        for j in range(n):
            for arm in CHOICES if j>=TRAIN else CHOICES[:2]:
                yield dict(task=task,j=j,arm=arm,text=prompt(task,j,arm))


def evaluate_case(task,j):
    d,ids,dev = source(task,j)
    ref = ids[0]
    valid,order = quality(d,1,24)
    test,_ = quality(d,2,256)
    known = np.stack([(order==order[i]).all((1,2)) for i in ids]).any(0)
    gain = test-test[ref]
    useful = (~known) & (gain>MARGIN)
    payoff = np.where((~known)&(valid>valid[ref]+1e-9),gain,0.)
    return ids,dev,valid,test,known,useful,payoff
