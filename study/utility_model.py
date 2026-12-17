"""Train a binary logistic predictor from pre-answer features only, with NumPy."""
from dataclasses import dataclass

import numpy as np


def unit(x):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


@dataclass
class Model:
    mean: np.ndarray
    scale: float
    weights: np.ndarray
    bias: float

    def predict(self, x):
        return sigmoid((unit(x) - self.mean) @ self.weights / self.scale + self.bias)

    def dump(self, path):
        np.save(path, np.vstack((np.r_[self.mean, self.scale], np.r_[self.weights, self.bias])))

    @classmethod
    def load(cls, path):
        a, b = np.load(path, allow_pickle=False)
        return cls(a[:-1], float(a[-1]), b[:-1], float(b[-1]))


def fit(x, positive, total):
    """One row per prompt, weighted by observed trials, intercept unpenalized.

    Exact binomial log loss. Newton steps in the smaller of the sample
    and feature spaces give the same ridge penalty of one in either case.
    """
    x = np.asarray(x)
    k, n = (np.asarray(v, dtype=float) for v in (positive, total))
    if x.ndim != 2 or k.shape != n.shape or k.shape != (len(x),):
        raise ValueError("Mismatched training shapes")
    if not np.all((k >= 0) & (k <= n)) or not n.sum():
        raise ValueError("Invalid training counts")
    use = n > 0
    x, k, n = unit(x[use]), k[use], n[use]
    center = np.average(x, weights=n, axis=0)
    x -= center
    rms = max(1e-10, np.sqrt(np.average((x*x).sum(1), weights=n)))
    x /= rms
    if k.sum() in (0, n.sum()):
        # No data for estimating a direction, use a smoothed constant.
        return Model(center, rms, np.zeros(x.shape[1]), np.log((k.sum()+.5)/(n.sum()-k.sum()+.5)))
    b = np.log(k.sum() / (n.sum()-k.sum()))
    w = np.zeros(x.shape[1])

    def loss(v, a):
        s = x @ v + a
        return np.sum(n * np.logaddexp(0., s) - k*s) + .5*(v @ v)

    for _ in range(60):
        p = sigmoid(x @ w + b)
        grad = n * p - k
        gw, gb = x.T @ grad + w, grad.sum()
        if max(np.max(np.abs(gw)), abs(gb)) < 1e-7:
            return Model(center, rms, w, float(b))
        # Eliminate the intercept via the Schur complement.
        h = n * p * (1-p)
        mu = h @ x / h.sum()
        a = (x - mu) * np.sqrt(h[:, None])
        rhs = gw - mu*gb
        if len(k) <= x.shape[1]:
            dw = rhs - a.T @ np.linalg.solve(np.eye(len(k)) + a @ a.T, a @ rhs)
        else:
            dw = np.linalg.solve(np.eye(x.shape[1]) + a.T @ a, rhs)
        db = gb / h.sum() - mu @ dw
        step, start = 1., loss(w, b)
        while loss(w - step*dw, b - step*db) > start + 1e-11:
            step *= .5
            if step < 1e-10:
                raise ArithmeticError("Failed logistic line search")
        w -= step * dw
        b -= step * db
    raise ArithmeticError("Logistic fit did not converge")


def forecasts(features, cheap, strata, train, successes, errors, attempts, path, seed):
    """All fitted predictors, including shuffled controls, use training rows only."""
    x, z = np.asarray(features), np.asarray(cheap)
    k, n, total = (np.asarray(v)[train] for v in (successes, errors, attempts))
    hidden = fit(x[train], k, n)
    risk = fit(x[train], n, total)
    if path is not None:
        hidden.dump(path.with_name(path.name + "_useful.npy"))
        risk.dump(path.with_name(path.name + "_error.npy"))
    u, e = hidden.predict(x), risk.predict(x)
    out = dict(useful=u, error=e, product=u*e, cheap=fit(z[train], k, n).predict(z))
    # Shuffle binary labels across observed errors within each stratum.
    rng = np.random.default_rng(seed)
    shuffle_k = np.zeros_like(k)
    for group in np.unique(strata[train]):
        ids = np.flatnonzero(strata[train] == group)
        slots = np.repeat(ids, n[ids].astype(int))
        shuffled = rng.permutation(slots)[:int(k[ids].sum())]
        np.add.at(shuffle_k, shuffled, 1)
    out["shuffled"] = fit(x[train], shuffle_k, n).predict(x)
    return out
