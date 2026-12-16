"""Regenerate the 7B factual features and greedy answers on the fixed split."""
import time
import argparse
from pathlib import Path

import numpy as np
from .core import common, save
from .inference import load, audit, batch, batches, entropy, forward, mx, qa_prompt


def run(models, out):
    out.mkdir(exist_ok=True, parents=True)
    if any((out / ("qwen7_qa." + ext)).exists() for ext in ("npy", "jsonl")):
        raise FileExistsError("Use a fresh output directory.")
    m, t = load(models, "qwen7")
    cosines = audit(m, t)
    rows = common.qa_rows(models / "pop" / "test.tsv")
    ids = [t.encode(qa_prompt(r["text"]), add_special_tokens=False).ids for r in rows]
    features = np.zeros((len(rows), m.args.hidden_size), dtype=np.float32)
    answers = [None] * len(rows)
    start = time.monotonic()
    groups = list(batches(ids, 16))
    for bi, ix in enumerate(groups):
        x, cache = batch(m, [ids[i] for i in ix])
        h, logits = forward(m, x, cache)
        ent = entropy(logits)
        tokens = []
        for j in range(12):
            if j:
                logits = m(tokens[-1][:, None], cache=cache)[:, 0].astype(mx.float32)
            v = mx.argmax(logits, axis=1)
            tokens.append(v)
            mx.async_eval(v)
        array = np.array(mx.stack(tokens, axis=1))
        features[ix] = np.array(h)
        for i, tok, uncertainty in zip(ix, array, np.array(ent)):
            text = t.decode(tok.tolist(), skip_special_tokens=False)
            text = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
            row = rows[i]
            answers[i] = {k: v for k, v in row.items() if k not in ("text", "aliases")}
            answers[i].update(answer=text, error=common.classify(text, row["aliases"]),
                              entropy=float(uncertainty), n_in=len(ids[i]))
        if bi < 5 or bi % 10 == 0:
            print("QA", bi + 1, "/", len(groups), round(time.monotonic() - start, 1), "s",
                  "peak MB", round(mx.get_peak_memory() / 1e6), flush=True)
    elapsed = time.monotonic() - start
    assert np.isfinite(features).all() and len(answers) == 1800
    np.save(out / "qwen7_qa.npy", features)
    common.save_jsonl(out / "qwen7_qa.jsonl", answers)
    save(out / "qa_runtime.json", dict(seconds=elapsed, peak_bytes=mx.get_peak_memory(),
                                        cosines=cosines, batch=16, input_tokens=sum(map(len, ids)),
                                        generated_tokens=len(rows) * 12))
    print("Finished QA", elapsed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.models, args.out)
