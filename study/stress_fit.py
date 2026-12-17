"""Fit pre-answer predictors to exact probability masses and recover one-draw payoffs."""
import csv
import numpy as np

from .core import common
from .stress_design import CODES, N, TRAIN, TASKS, MARGIN, rows
from .utility_model import fit

METHODS = ("usefulness","risk","product","entropy","prompt","task","tier","development","old_tasks","template")


def softmax(a):
    u = np.asarray(a, dtype=np.float64)
    v = np.exp(u-u.max(axis=-1,keepdims=True))
    return v/v.sum(axis=-1,keepdims=True)


def law(record):
    first, op, last = map(softmax,record["logits"])
    assert first.shape==(5,) and op.shape==(5,4) and last.shape==(5,4,5)
    prob = (first[:,None,None]*op[:,:,None]*last).reshape(-1)
    assert np.isfinite(prob).all() and prob.min()>=0 and abs(prob.sum()-1)<1e-12
    return prob, float(-np.sum(first*np.log(np.maximum(1e-300,first))))


def distribution(p, target, useful, profit):
    noncopy = np.arange(100)!=target
    assert not useful[target] and profit[target]==0.
    # Summing the small terms avoids subtractive cancellation for reliable copies.
    e = p[noncopy].sum()
    k = p[useful].sum()
    if e<=0 or k>e+1e-12:
        raise ArithmeticError("Invalid masked distribution")
    return dict(errors=float(e),positive=float(min(k,e)),conditional=float(k/e),
                expected=float(p@profit),given_error=float((p@profit)/e))


def encode(task,codes,pos):
    letters = "ABCDE+-*/"
    return np.r_[np.eye(len(TASKS))[TASKS.index(task)],pos,
                 np.eye(9)[[letters.index(c) for code in codes for c in code]].ravel()]


def predict(x,z,task,tier,train,e,k,stem):
    """Every fitted parameter uses only the designated training distributions."""
    def apply(v,y,n,tag,mask=train):
        model = fit(v[mask],6*y[mask],6*n[mask])
        if stem is not None:
            model.dump(stem.with_name(stem.name+"_"+tag+".npy"))
        return model.predict(v)
    def rate(groups):
        result = np.zeros(len(e))
        for group in np.unique(groups):
            subset = train & (groups==group)
            result[groups==group] = k[subset].sum()/e[subset].sum()
        return result
    u = apply(x,k,e,"usefulness")
    r = apply(x,e,np.ones_like(e),"risk")
    old = train & (task<2)
    return dict(usefulness=u,risk=r,product=u*r,prompt=apply(z,k,e,"prompt"),
                task=rate(task),tier=rate(2*task+tier),old_tasks=apply(x,k,e,"old_tasks",old))


def records(name,source,out):
    raw = common.read_jsonl(source/(name+"_exact.jsonl"))
    h = np.load(source/(name+"_exact.npy"),allow_pickle=False)
    bank = np.load(source/"bank.npy",allow_pickle=False)
    with (source/"bank.csv").open(newline="") as f:
        info = list(csv.DictReader(f))
    spec = list(rows())
    assert len(raw)==len(h)==len(spec)==1280 and len(info)==len(bank)==512
    data, indices, cheap, control = [],[],[],{}
    for i,(r,expected) in enumerate(zip(raw,spec,strict=True)):
        assert all(r[k]==v for k,v in expected.items())
        task,j = r["task"],r["j"]
        idx = TASKS.index(task)*N+j
        b = info[idx]
        assert b["task"]==task and int(b["j"])==j
        ids = [b[k] for k in ("reference","foil1","foil2")]
        ref = CODES.index(ids[0])
        dev,val,test,known,useful,payoff = bank[idx]
        assert abs(dev[ref]-float(b["dev"]))<1e-9
        assert known[ref] and not useful[ref]
        p,ent = law(r)
        obs = distribution(p,ref,useful.astype(bool),payoff)
        if r["arm"]=="improve":
            assert j>=TRAIN
            neighbors = np.array([sum(a!=b for a,b in zip(ids[0],s))==1 for s in CODES])
            assert neighbors.sum()==11
            control[task,j]=dict(improve=obs["expected"],edit=float(payoff[neighbors].mean()),
                                 alternative=float(payoff.sum()/99))
            continue
        # The source performance baseline measures opportunities on the development
        # set only. It pays for all 100 development evaluations per problem.
        dev_opp = float(np.sum(dev>dev[ref]+MARGIN)/99)
        pos = int(r["arm"]=="last")
        data.append(dict(model=name,group=task,j=j,arm=r["arm"],reference=ids[0],
                         tier_id=j%2,training=int(j<TRAIN),state_ix=i,entropy=ent,
                         development=dev_opp,**obs))
        indices.append(i)
        cheap.append(encode(task,ids if not pos else ids[::-1],pos))
    def col(key):
        return np.array([r[key] for r in data])
    groups = np.array([TASKS.index(t) for t in col("group")])
    predictions = predict(h[indices],np.stack(cheap),groups,col("tier_id"),col("training").astype(bool),
                          col("errors"),col("positive"),out/(name+"_probe"))
    # Exploratory two-entry lookup per task, specified after Llama.
    template = np.zeros(len(data))
    for task in TASKS:
        for arm in ("first","last"):
            mask = (col("group")==task)&(col("arm")==arm)
            dev = mask & col("training").astype(bool)
            template[mask] = col("positive")[dev].sum()/col("errors")[dev].sum()
    predictions["template"] = template
    for ix,row in enumerate(data):
        row.update({k:float(v[ix]) for k,v in predictions.items()})
    return data,control


def choose(pair,key,target):
    a,b = pair
    if a[key]==b[key]:
        return .5*(a[target]+b[target])
    return (a if a[key]>b[key] else b)[target]


def pair_concordance(pair,method):
    a,b = pair
    first = a["positive"]*(b["errors"]-b["positive"])
    second = b["positive"]*(a["errors"]-a["positive"])
    wins = first if a[method]>b[method] else second if a[method]<b[method] else .5*(first+second)
    return wins,first+second


def replay(held,control):
    decisions = []
    for ix in range(0,len(held),2):
        pair = a,b = held[ix:ix+2]
        assert a["j"]==b["j"] and a["group"]==b["group"] and a["reference"]==b["reference"]
        assert (a["arm"],b["arm"])==("first","last") and a["j"]>=TRAIN
        r = {k:a[k] for k in ("model","group","j","tier_id","reference")}
        r.update(control[a["group"],a["j"]])
        for label,target in [("","expected"),("conditional_","given_error")]:
            r[label+"uniform"] = .5*(a[target]+b[target])
            r[label+"best"] = max(a[target],b[target])
            r[label+"ceiling"] = .5*abs(a[target]-b[target])
            for m in METHODS:
                r[label+m] = choose(pair,m,target)
        for m in METHODS:
            r[m+"_wins"],r["pair_weight"] = pair_concordance(pair,m)
        decisions.append(r)
    assert len(decisions)==256
    return decisions
