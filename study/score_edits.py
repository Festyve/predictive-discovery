"""Enumerate the probability of every one-symbol deviation on a local MLX model."""
import argparse
import time
from pathlib import Path

import numpy as np

from .core import MODELS, common, rules, save
from .design import prompts
from .inference import audit, chat, entropy, extend, forward, KVCache, load, mx, project, symbols
from .probability import indices, log_probabilities


def restricted(model, h, ids):
    """Project only the legal rows of the quantized head, preserving scales."""
    head = model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head
    assert "bias" not in head
    return mx.quantized_matmul(h, head.weight[ids], scales=head.scales[ids],
                               biases=head.biases[ids], transpose=True,
                               group_size=head.group_size, bits=head.bits,
                               mode=head.mode).astype(mx.float32)


def score_case(model, tok, ids, task, j, checks):
    rows = list(prompts(task, j))
    inputs = [tok.encode(chat(r["text"]), add_special_tokens=False).ids for r in rows]
    # Cache the problem description once per setting. No answer token has
    # been observed when the risk features and initial entropy are extracted.
    n = next(i for i, col in enumerate(zip(*inputs)) if len(set(col)) > 1)
    prefix = [KVCache() for _ in model.layers]
    mx.eval(model.model(mx.array([inputs[0][:n]]), cache=prefix))
    target = rows[0]["target"]
    idx = indices(target)
    allowed = [ids[0 if k == 0 else 1 if k % 2 else 2] for k in range(7)]
    sequences = mx.stack([allowed[k][mx.array(idx[:, k])] for k in range(6)], axis=1)
    assert sequences[0].tolist() == tok.encode(" ".join(target[:6]), add_special_tokens=False).ids
    hidden = [None] * len(rows)
    for parity in [0, 1]:
        ii = list(range(parity, 6, 2))
        tails = [inputs[i][n:] for i in ii]
        assert len(set(map(len, tails))) == 1
        cache = extend(prefix, mx.zeros((3,), dtype=mx.int32), len(tails[0]))
        h, logits = forward(model, mx.array(tails), cache)
        uncertainty = np.array(entropy(logits))
        first = np.array(logits[:, allowed[0]])
        features = np.array(h)
        for a, i in enumerate(ii):
            # Score the original and its neighborhood without materializing
            # the full vocabulary for every position. Condition on six tokens.
            repeat = extend(cache, mx.full((26,), a, dtype=mx.int32), 6)
            z = model.model(sequences, cache=repeat)
            partial = [restricted(model, z[:, k - 1], allowed[k]) for k in range(1, 7)]
            mx.eval(*partial)
            steps = [np.tile(first[a], (26, 1))] + [np.array(e) for e in partial]
            if j == 0 and a == 0:
                # Independent full forward on the unedited path with a causal mask.
                seq = inputs[i] + sequences[0].tolist()
                direct = model.model(mx.array([seq]))[0, -7:, :]
                full = project(model, direct).astype(mx.float32)
                err = max(float(np.max(np.abs(np.array(full[k, allowed[k]]) - steps[k][0])))
                          for k in range(7))
                checks[f"{task}_{rows[i]['mode']}"] = err
                assert err < .6, err
            row = rows[i]
            row.update(n_in=len(inputs[i]), entropy=float(uncertainty[a]),
                       logp=log_probabilities(target, steps).tolist())
            hidden[i] = features[a]
            del repeat, z
    return rows, np.stack(hidden)


def run(folder, name, out, count):
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{name}.jsonl").exists():
        raise FileExistsError("Use a new output folder or a different model.")
    model, tok = load(folder, name)
    sims = audit(model, tok)
    ids = symbols(tok)
    start = time.monotonic()
    rows, features, checks = [], [], {}
    for task in rules.TASKS:
        for j in range(count):
            block, h = score_case(model, tok, ids, task, j, checks)
            rows.extend(block)
            features.append(h)
            if j % 4 == 0:
                print(name, task, j + 1, "/", count, round(time.monotonic() - start, 1),
                      "s. Peak MB", round(mx.get_peak_memory() / 1e6), checks, flush=True)
    elapsed = time.monotonic() - start
    assert len(rows) == count * 12 and np.isfinite(features).all()
    np.save(out / f"{name}.npy", np.concatenate(features))
    common.save_jsonl(out / f"{name}.jsonl", rows)
    save(out / f"{name}_runtime.json",
         dict(seconds=elapsed, peak_bytes=mx.get_peak_memory(), forward_cosines=sims,
              max_path_logit_errors=checks, prompts=len(rows), paths=len(rows) * 26))
    print(name, "finished in", round(elapsed, 2), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--smoke", action="store_true", help="Only the first setting of each task.")
    cfg = p.parse_args()
    run(cfg.models, cfg.model, cfg.out, 1 if cfg.smoke else rules.SETTINGS)
