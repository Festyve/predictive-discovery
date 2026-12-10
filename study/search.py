"""Execute the fixed 7B replication. All outputs are arithmetic strings."""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np

from .core import common, probe_data, rules, save
from .inference import chat, entropy, extend, forward, KVCache, load, mx, symbols

B = rules.BRANCHES
R = rules.DRAWS


def generate_one(model, tokenizer, ids, delta, task, j, diagnostics):
    design = rules.design(task, j)
    parents = rules.parents(design)
    inputs = [tokenizer.encode(chat(rules.prompt(design, p)), add_special_tokens=False).ids
              for p in parents]
    assert len(set(map(len, inputs))) == 1
    n = min(len(inputs[0]) - 15, next(i for i, col in enumerate(zip(*inputs)) if len(set(col)) > 1))
    prefix = [KVCache() for _ in model.layers]
    mx.eval(model.model(mx.array([inputs[0][:n]]), cache=prefix))
    tail = mx.array([seq[n:] for seq in inputs] * 2)
    branches = extend(prefix, mx.zeros((2 * B,), dtype=mx.int32), tail.shape[1])
    flags = mx.repeat(mx.array([0., 1.]), B)
    h, logits = forward(model, tail, branches, flags[:, None] * delta)
    full = entropy(logits[:B])
    legal = entropy(logits[:B, ids[0]])
    mx.eval(h, full, legal)
    if j == 0:
        direct = model(mx.array([inputs[0]]))[0, -1].astype(mx.float32)
        sim = float(common.unit(np.array(direct)) @ common.unit(np.array(logits[0])))
        assert sim > .997 and np.allclose(np.array(h[:B]), np.array(h[B:]), atol=.02, rtol=.02)
        diagnostics[task] = {"prefix_cosine": sim}
    rng = np.random.default_rng(87000 + design["rid"])
    noise = [rng.gumbel(size=(B, R, k)).astype("float32") for k in [5, 4, 5, 4, 5, 4, 5]]
    blocks = []
    for start in range(0, B, 6):
        ii = np.arange(start, start + 6)
        idx = mx.array(np.repeat(np.concatenate([ii, ii, ii + B]), R).astype("int32"))
        temp = mx.repeat(mx.array([1., 1.5, 1.]), 6 * R)
        cache = extend(branches, idx, 6)
        shift = flags[idx, None] * delta
        steps = []
        for k in range(7):
            allowed = ids[0 if not k else 1 if k % 2 else 2]
            if k == 0:
                scores = logits[idx][:, allowed]
            else:
                _, raw = forward(model, token[:, None], cache, shift)
                scores = raw[:, allowed]
            g = mx.tile(mx.array(noise[k][ii].reshape(6 * R, -1)), [3, 1])
            choice = mx.argmax(scores / temp[:, None] + g, axis=-1)
            token = allowed[choice]
            steps.append(choice)
            mx.async_eval(token)
            if j == start == 0 and k == 1:
                sid = ids[0][steps[0][0]].item()
                direct = model(mx.array([inputs[0] + [sid]]))[0, -1, allowed].astype(mx.float32)
                diff = float(mx.max(mx.abs(direct - scores[0])).item())
                diagnostics[task]["max_logit_difference"] = diff
                assert diff < .6, diff
        blocks.append(np.array(mx.stack(steps, axis=-1)).reshape(3, 6, R, 7))
    sampled = np.concatenate(blocks, axis=1)

    def string(a):
        return "".join((rules.OPS if i % 2 else rules.FEATURES)[k] for i, k in enumerate(a))

    rows = []
    for b, (parent, hf, hl) in enumerate(zip(parents, np.array(full), np.array(legal))):
        proposals = {bank: [string(a) for a in sampled[index, b]]
                     for index, bank in enumerate(["standard", "hot", "steer"])}
        rows.append(dict(task=task, setting=j, branch=b, parent=parent, n_in=len(inputs[b]),
                         entropy=float(hf), legal_entropy=float(hl), **proposals,
                         grammar=[rules.grammar(rng) for _ in range(R)]))
    return rows, np.array(h[:B])


def run(models, out):
    if (out / "qwen7_search.jsonl").exists():
        raise FileExistsError("Use a fresh directory for inference.")
    model, tok = load(models, "qwen7")
    ids = symbols(tok)
    h, y = probe_data("qwen7", out)
    h = h.astype(float)
    delta = mx.array((h[y == 1].mean(0) - h[y == 0].mean(0)).astype("float32"))
    records, states, checks = [], [], {}
    start = time.monotonic()
    for task, j in itertools.product(rules.TASKS, range(rules.SETTINGS)):
        rows, features = generate_one(model, tok, ids, delta, task, j, checks)
        records.extend(rows)
        states.append(features)
        if j % 4 == 0:
            print(task, j + 1, "/", rules.SETTINGS, round(time.monotonic() - start, 1),
                  "s. Peak MB", round(mx.get_peak_memory() / 1e6), checks, flush=True)
    elapsed = time.monotonic() - start
    assert len(records) == 768 and np.isfinite(states).all()
    np.save(out / "qwen7_search.npy", np.concatenate(states))
    common.save_jsonl(out / "qwen7_search.jsonl", records)
    save(out / "search_runtime.json", dict(seconds=elapsed, peak_bytes=mx.get_peak_memory(),
                                             audit=checks, model_proposals=len(records) * 3 * R))
    print("Finished discovery", round(elapsed, 2), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.models, args.out)
