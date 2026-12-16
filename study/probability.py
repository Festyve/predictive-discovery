"""Compute probabilities from teacher-forced logits under a local grammar."""
import numpy as np
from .core import rules
from .design import neighbors

POSITIONS = np.repeat(np.arange(7), [4, 3, 4, 3, 4, 3, 4])


def indices(target):
    return np.array([[(rules.OPS if k % 2 else rules.FEATURES).index(c)
                      for k, c in enumerate(z)] for z in neighbors(target)], dtype=int)


def log_probabilities(target, steps):
    """Accumulate the 26 paths, using one transition table per distinct prefix."""
    ids = indices(target)
    logs = np.zeros(len(ids))
    if len(steps) != 7:
        raise ValueError("Need all seven positions.")
    for k, step in enumerate(steps):
        a = np.asarray(step, dtype=float)
        if a.shape != (26, 4 if k % 2 else 5) or not np.isfinite(a).all():
            raise ValueError("Unexpected constrained logits.")
        # Shared prefixes may accrue small FP differences in a batched GEMM.
        # Always take the first row for a given token history.
        canonical = {}
        rows = [canonical.setdefault(tuple(row[:k]), i) for i, row in enumerate(ids)]
        a = a[rows]
        a -= a.max(axis=1, keepdims=True)
        logs += a[np.arange(26), ids[:, k]] - np.log(np.exp(a).sum(axis=1))
    if np.exp(logs).sum() > 1 + 1e-10:
        raise ValueError("Invalid probability measure")
    return logs


def distribution(logs):
    """Return P(no change), P(one change), P(other), and P(edit | one)."""
    logs = np.asarray(logs, dtype=float)
    if logs.shape != (26,) or not np.isfinite(logs).all() or (logs > 1e-10).any():
        raise ValueError("Invalid log probabilities.")
    prob = np.exp(logs)
    if prob.sum() > 1 + 1e-10:
        raise ValueError("Overlapping or unnormalized paths.")
    cond = np.exp(logs[1:] - logs[1:].max())
    return float(prob[0]), float(prob[1:].sum()), max(0., float(1 - prob.sum())), cond / cond.sum()


def matched(cond):
    """Uniformly replace a symbol after drawing its position from the model."""
    cond = np.asarray(cond)
    if cond.shape != POSITIONS.shape or (cond < 0).any() or not np.isclose(cond.sum(), 1):
        raise ValueError("Expected a probability vector for all 25 neighbors.")
    counts = np.bincount(POSITIONS)
    weights = np.bincount(POSITIONS, weights=cond)
    return (weights / counts)[POSITIONS]


def heldout_gain(validation, test):
    """Use validation to choose between each proposal and the same incumbent."""
    validation, test = np.asarray(validation), np.asarray(test)
    if validation.shape != (26,) or test.shape != (26,):
        raise ValueError("Need one incumbent and 25 alternatives.")
    return np.where(validation[1:] > validation[0] + 1e-9, test[1:] - test[0], 0.)
