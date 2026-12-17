"""Conditional metrics with prompt ties and shared block resampling across models."""
import numpy as np

DRAWS = 10000


def resamples(groups, n, seed):
    rng = np.random.default_rng(seed)
    return {g: rng.multinomial(n, np.ones(n)/n, size=DRAWS).astype(np.float64) for g in groups}


def interval(value, sims):
    ok = np.isfinite(sims)
    lo, hi = np.quantile(sims[ok], [.025, .975]).tolist() if ok.any() else (None, None)
    return dict(mean=float(value) if np.isfinite(value) else None, low=lo, high=hi,
                valid=int(ok.sum()))


def confusion(k, n, pred):
    """Aggregate identical scores before computing AUROC and average precision."""
    _, ids = np.unique(-pred, return_inverse=True)
    a = np.bincount(ids, weights=k)
    b = np.bincount(ids, weights=n-k)
    use = a+b > 0
    return a[use], b[use]


def metrics(k, n, pred, probability=True):
    good, bad = confusion(k, n, pred)
    p, q = good.sum(), bad.sum()
    auc = (bad @ (np.cumsum(good)-.5*good))/(p*q) if p*q else None
    ap = good @ (np.cumsum(good)/np.cumsum(good+bad))/p if p else None
    brier = (k @ ((1-pred)**2) + (n-k) @ (pred**2))/n.sum() if probability and n.sum() else None
    return dict(positive=int(p), errors=int(p+q), prevalence=p/(p+q) if p+q else None,
                auroc=auc, ap=ap, brier=brier)


def boot_auc(k, n, score, block, weights):
    """Weighted concordance. Each setting/subject is resampled as a whole."""
    ix = np.where(n > 0)[0]
    ix = ix[np.argsort(score[ix], kind="stable")]
    if not len(ix):
        return np.full(len(weights), np.nan)
    starts = np.r_[0, np.flatnonzero(np.diff(score[ix]) != 0)+1]
    w = weights[:, block[ix]]
    pos = np.add.reduceat(w*k[ix], starts, axis=1)
    neg = np.add.reduceat(w*(n[ix]-k[ix]), starts, axis=1)
    den = pos.sum(1)*neg.sum(1)
    wins = (pos*(neg.cumsum(1) - .5*neg)).sum(1)
    return np.divide(wins, den, out=np.full(len(wins), np.nan), where=den > 0)


def ratio_ci(blocks, weights):
    """Paired ratio of totals. Each tuple contains a numerator and denominator vector."""
    a, b = map(sum, zip(*[(float(x.sum()), float(y.sum())) for x,y in blocks.values()]))
    u, v = (np.sum([weights[g] @ xy[i] for g, xy in blocks.items()], axis=0) for i in (0,1))
    sims = np.divide(u,v,out=np.full_like(u,np.nan),where=v != 0)
    return interval(a/b if b else np.nan, sims)


def compare(data, weights, names):
    """Rows include all prompt contexts, with 0..n-1 setting IDs within each stratum."""
    details, pooled, arrays, skipped = {}, {}, {}, []
    for model, rows in data.items():
        details[model], pooled[model] = {}, {}
        group = np.array([r["group"] for r in rows])
        block = np.array([r["block"] for r in rows])
        k, n = (np.array([r[f] for r in rows], float) for f in ("positive", "errors"))
        pred = {m: np.array([r[m] for r in rows]) for m in names}
        for name, score in pred.items():
            prob = name not in {"entropy","factual"}
            pooled[model][name] = metrics(k, n, score, prob)
            for g, w in weights.items():
                s = group == g
                point = metrics(k[s], n[s], score[s], prob)
                details[model].setdefault(g, {})[name] = point
                if point["auroc"] is None:
                    if name == "useful":
                        skipped.append([model,g])
                    continue
                boot = boot_auc(k[s], n[s], score[s], block[s], w)
                point["interval"] = interval(point["auroc"], boot)
                arrays.setdefault(name, []).append(np.r_[point["auroc"],boot])
    if not arrays:
        return dict(cells=details, pooled=pooled, undefined=skipped, macro={}, differences={})
    # Never let a bootstrap draw silently change which model/stratum cells count.
    macro = {m: np.mean(v,axis=0) for m,v in arrays.items()}
    diff = {m: macro["useful"] - v for m,v in macro.items() if m != "useful"}
    def pack(xs):
        return {m: interval(x[0], x[1:]) for m,x in xs.items()}
    return dict(cells=details, pooled=pooled, undefined=skipped,
                macro=pack(macro), differences=pack(diff))
