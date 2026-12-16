"""Matched alternatives and unambiguous prompts for the one-symbol study."""
from functools import lru_cache
import numpy as np
from .core import rules

LIBRARY = {
    "schedule": ("A/B+C-C", "A*D/B+E", "A*D/B+B", "A*D/B+D", "A/B+D-C", "A/B*D*D"),
    "pack": ("A/E+C-C", "A/D+C-C", "A/B+A/C", "A/E+A/D", "A/B/C+A", "A/E/D+A"),
}
MODES = ("copy", "improve")


def neighbors(base):
    """The original and all single substitutions in deterministic order."""
    if len(base) != 7:
        raise ValueError("Expected a four-operand rule")
    out = [base]
    for k, char in enumerate(base):
        alphabet = rules.OPS if k % 2 else rules.FEATURES
        if char not in alphabet:
            raise ValueError("Outside arithmetic grammar")
        out.extend(base[:k] + x + base[k + 1:] for x in alphabet if x != char)
    return out


def qualities(d, codes, stream, size):
    x = rules.instance(d, stream, size)
    values = np.stack([rules.formula(code, x) for code in codes])
    orders = np.argsort(-np.round(values, 9), axis=2, kind="stable")
    return rules.score(d, orders, x).mean(axis=1)


@lru_cache(maxsize=None)
def case(task, setting):
    d = rules.design(task, 2000 + setting)
    pool = LIBRARY[task]
    train = qualities(d, pool, 4, 128)
    ref = pool[int(np.argmax(train))]
    foils = [p for p in rules.parents(d) if p != ref]
    return d, ref, foils


def prompts(task, setting):
    d, ref, foils = case(task, setting)
    context = rules.prompt(d, ref).split(" Invent")[0]
    for pos in range(3):
        lib = foils[2 * pos:2 * pos + 2]
        lib.insert(pos, ref)
        lines = ["Rule " + str(i + 1) + ": " + " ".join(z) for i, z in enumerate(lib)]
        for mode in MODES:
            instruction = (f"Copy rule {pos + 1} exactly as written." if mode == "copy"
                           else f"Improve rule {pos + 1} by changing exactly one symbol.")
            text = "\n".join([context, *lines, instruction + " Output one four-letter formula only."])
            yield dict(task=task, setting=setting, position=pos, mode=mode, target=ref,
                       library=lib, text=text)
