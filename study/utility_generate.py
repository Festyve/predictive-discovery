"""Collect new paired draws and reader decisions using pinned, local MLX weights."""
import argparse
from pathlib import Path
import time

import numpy as np

from .core import common, rules, save
from .inference import audit, batch, batches, chat, entropy, extend, forward, KVCache, load, mx, one_token, symbols
from .score_edits import restricted
from .utility_data import COPY_MODELS, LETTERS, N, SAMPLES, catalogues, reader_items


def copies(model, tok, name, out, smoke):
    rows = [r for task in rules.TASKS for j in range(2 if smoke else N)
            for r in catalogues(task, j)]
    ids = symbols(tok)
    inputs = [tok.encode(chat(r["text"]), add_special_tokens=False).ids for r in rows]
    sizes = sorted(set(map(len, inputs)))
    feats = np.zeros((len(rows), model.args.hidden_size), dtype="float32")
    start = time.monotonic()
    done = 0
    errors = []
    for length in sizes:
        bucket = [i for i, seq in enumerate(inputs) if len(seq) == length]
        for off in range(0, len(bucket), 10):
            ix = bucket[off:off+10]
            cache = [KVCache() for _ in model.layers]
            h, logits = forward(model, mx.array([inputs[i] for i in ix]), cache)
            unc = entropy(logits)
            first = logits[:, ids[0]]
            mx.eval(h, unc, first)
            feats[ix] = np.array(h)
            indices = mx.repeat(mx.arange(len(ix)), SAMPLES)
            copies_cache = extend(cache, indices, 6)
            generators = [np.random.default_rng(780300 + 10000*COPY_MODELS.index(name) + i//2)
                          for i in ix]
            selected = []
            for step in range(7):
                legal = ids[0 if step == 0 else 1 if step % 2 else 2]
                if not step:
                    vals = first[indices]
                else:
                    state = model.model(token[:, None], cache=copies_cache)[:, 0, :]
                    vals = restricted(model, state, legal)
                    if step == 1 and not done:
                        seq = inputs[ix[0]] + [token[0].item()]
                        direct = model(mx.array([seq]))[0, -1, legal].astype(mx.float32)
                        errors.append(float(mx.max(mx.abs(direct - vals[0])).item()))
                        if errors[-1] >= .6:
                            raise ValueError("Cached logits failed verification")
                gumbels = np.concatenate([rng.gumbel(size=(SAMPLES, len(legal))) for rng in generators])
                pick = mx.argmax(vals + mx.array(gumbels.astype("float32")), axis=1)
                token = legal[pick]
                selected.append(pick)
                mx.async_eval(token)
            raw = np.array(mx.stack(selected, axis=-1)).reshape(len(ix), SAMPLES, 7)
            for i, choices, e in zip(ix, raw, np.array(unc)):
                codes = ["".join((rules.OPS if p % 2 else rules.FEATURES)[k]
                                 for p, k in enumerate(seq)) for seq in choices]
                rows[i].update(entropy=float(e), n_in=length, samples=codes)
            del cache, copies_cache
            done += len(ix)
            if done == len(ix) or done % 100 < len(ix) or done == len(rows):
                print(name, done, "/", len(rows), round(time.monotonic()-start, 1), "s", flush=True)
    assert done == len(rows) and np.isfinite(feats).all() and np.all(np.linalg.norm(feats, axis=1))
    np.save(out / (name + ".npy"), feats)
    common.save_jsonl(out / (name + ".jsonl"), rows)
    return dict(prompts=done, input_tokens=sum(map(len,inputs)), output_tokens=done*SAMPLES*7,
                max_step_error=max(errors), samples=done*SAMPLES)


def reader(model, tok, folder, out, smoke):
    items = list(reader_items(folder))
    if smoke:
        items = items[:5]
    choices = mx.array([one_token(tok, t) for t in LETTERS])
    rows = [dict(record, logits={}) for record, _ in items]
    locs, ids = [], []
    for i, (_, prompts) in enumerate(items):
        for key, text in prompts.items():
            locs.append((i, key))
            ids.append(tok.encode(chat(text), add_special_tokens=False).ids)
    start = time.monotonic()
    groups = list(batches(ids, 24))
    checks = []
    for bi, ix in enumerate(groups):
        x, cache = batch(model, [ids[i] for i in ix])
        # Compute only the logits relevant to the multiple-choice decision.
        hidden = model.model(x, cache=cache)[:, -1, :]
        vals = np.array(restricted(model, hidden, choices))
        if bi in (0, len(groups)//2, len(groups)-1):
            direct = np.array(model(mx.array([ids[ix[0]]]))[0, -1, choices].astype(mx.float32))
            checks.append(float(np.max(np.abs(direct - vals[0]))))
            if checks[-1] >= .6:
                raise ValueError("Reader logits failed verification")
        for a, i in enumerate(ix):
            j, name = locs[i]
            rows[j]["logits"][name] = vals[a].tolist()
        del cache
        if bi % 25 == 0 or bi == len(groups)-1:
            print("reader", bi+1, "/", len(groups), round(time.monotonic()-start, 1), "s", flush=True)
    for r in rows:
        assert len(r["logits"]) == 5
        r["picks"] = {k: int(np.argmax(v)) for k, v in r["logits"].items()}
    common.save_jsonl(out / "reader.jsonl", rows)
    return dict(prompts=len(ids), input_tokens=sum(map(len,ids)), output_tokens=len(ids),
                max_step_error=max(checks))


def run(folder, out, name, smoke):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / (name + ext)).exists() for ext in (".jsonl", ".npy", "_runtime.json")):
        raise FileExistsError("Run in a fresh output folder")
    model, tok = load(folder, "qwen" if name == "reader" else name)
    checks = audit(model, tok)
    start = time.monotonic()
    result = (reader(model,tok,folder,out,smoke) if name == "reader"
              else copies(model,tok,name,out,smoke))
    result.update(seconds=time.monotonic()-start, peak_bytes=mx.get_peak_memory(),
                  audit_cosines=checks, smoke=smoke)
    save(out / (name + "_runtime.json"), result)
    print(name, result, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("models", type=Path)
    arg.add_argument("output", type=Path)
    arg.add_argument("job", choices=(*COPY_MODELS, "reader"))
    arg.add_argument("--smoke", action="store_true")
    cfg = arg.parse_args()
    run(cfg.models, cfg.output, cfg.job, cfg.smoke)
