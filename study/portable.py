"""Optional upstream BF16 Qwen replication. Offline inference, no cloud calls.

Run with a local pinned checkpoint. Record this separately from the MLX results.
The smoke test in tests/portable.py does not need weights or an NVIDIA device.
"""
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Qwen2ForCausalLM

from .assets import verify
from .core import common, rules, save
from .scale import analyze


def chat(query):
    return ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            + query + "<|im_end|>\n<|im_start|>assistant\n")


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def symbols(tok):
    groups = [("", rules.FEATURES), (" ", rules.OPS), (" ", rules.FEATURES)]
    ids = [[encode(tok, prefix + c) for c in alphabet] for prefix, alphabet in groups]
    if any(len(token) != 1 for group in ids for token in group):
        raise ValueError("Grammar symbols must be single tokens in context")
    return [[t[0] for t in group] for group in ids]


def uncertainty(logits):
    l = logits.float().log_softmax(-1)
    return -(l.exp() * l).sum(-1).cpu().numpy()


@torch.inference_mode()
def forward(model, seq, past=None, shift=None, capture=False):
    """Read the final prompt representation and optionally intervene downstream."""
    saved = []
    block = model.model.layers[len(model.model.layers) * 3 // 4 - 1]

    def intervene(layer, inputs, h):
        if not torch.is_tensor(h):
            raise ValueError("Layer output changed. Check the pinned Transformers version.")
        if capture:
            saved.append(h[:, -1].float().clone())
        if shift is not None:
            h = h.clone()
            h[:, -1] = (h[:, -1].float() + shift).to(h.dtype)
            return h

    handle = block.register_forward_hook(intervene) if shift is not None or capture else None
    try:
        out = model(input_ids=seq, past_key_values=past, use_cache=True, logits_to_keep=1)
    finally:
        if handle is not None:
            handle.remove()
    return (saved[0] if capture else None), out.logits[:, -1].float(), out.past_key_values


@torch.inference_mode()
def qa(model, tok, rows, batch):
    """Group equal lengths so padding cannot move the extracted prompt position."""
    prompt = "Answer with the name only, no explanation.\n"
    seqs = [encode(tok, chat(prompt + r["text"])) for r in rows]
    buckets = defaultdict(list)
    for i, seq in enumerate(seqs):
        buckets[len(seq)].append(i)
    records = [None] * len(rows)
    states = np.zeros((len(rows), model.config.hidden_size), dtype=np.float32)
    for n, indices in sorted(buckets.items()):
        for k in range(0, len(indices), batch):
            ix = indices[k:k+batch]
            x = torch.tensor([seqs[i] for i in ix], device=model.device)
            h, logits, past = forward(model, x, capture=True)
            states[ix] = h.cpu().numpy()
            ent = uncertainty(logits)
            output = [logits.argmax(-1)]
            for _ in range(11):
                _, logits, past = forward(model, output[-1][:, None], past)
                output.append(logits.argmax(-1))
            for i, tokens, e in zip(ix, torch.stack(output, 1).tolist(), ent):
                answer = tok.decode(tokens, skip_special_tokens=False)
                answer = answer.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
                r = rows[i]
                record = {a: b for a, b in r.items() if a not in ("text", "aliases")}
                record.update(answer=answer, entropy=float(e), n_in=n,
                              error=common.classify(answer, r["aliases"]))
                records[i] = record
    return states, records


@torch.inference_mode()
def proposals(model, tok, task, j, shift, batch):
    d = rules.design(task, j)
    parents = rules.parents(d)
    seqs = [encode(tok, chat(rules.prompt(d, p))) for p in parents]
    assert len(set(map(len, seqs))) == 1
    B, R = rules.BRANCHES, rules.DRAWS
    legal = symbols(tok)
    rng = np.random.default_rng(87000 + d["rid"])
    noise = [rng.gumbel(size=(B, R, n)).astype("float32") for n in (5, 4, 5, 4, 5, 4, 5)]
    states, rows = [], []
    for begin in range(0, B, batch):
        selected = slice(begin, min(begin + batch, B))
        seq = torch.tensor(seqs[selected], device=model.device)
        h, base_logits, _ = forward(model, seq, capture=True)
        states.append(h.cpu().numpy())
        ent = uncertainty(base_logits)
        mask_ent = uncertainty(base_logits[:, legal[0]])
        banks = {}
        for key, temperature, change in [("standard", 1., None), ("hot", 1.5, None), ("steer", 1., shift)]:
            x = seq.repeat_interleave(R, 0)
            past = None
            chosen = []
            for k in range(7):
                _, logits, past = forward(model, x, past, shift=change)
                ids = torch.tensor(legal[0 if k == 0 else 1 if k % 2 else 2], device=model.device)
                probs = logits[:, ids]
                g = torch.tensor(noise[k][selected].reshape(-1, len(ids)), device=model.device)
                idx = (probs / temperature + g).argmax(-1)
                chosen.append(idx)
                x = ids[idx][:, None]
            paths = torch.stack(chosen, -1).view(len(seq), R, 7).tolist()
            banks[key] = [["".join((rules.OPS if k % 2 else rules.FEATURES)[v]
                                   for k, v in enumerate(path)) for path in samples] for samples in paths]
        for a, p in enumerate(parents[selected]):
            rows.append(dict(task=task, setting=j, branch=begin + a, parent=p, n_in=seq.shape[1],
                             entropy=float(ent[a]), legal_entropy=float(mask_ent[a]),
                             **{k: v[a] for k, v in banks.items()},
                             grammar=[rules.grammar(rng) for _ in range(R)]))
    return np.concatenate(states), rows


def run(models, out, batch, benchmark):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This BF16 run needs a supported CUDA device. For CPU tests use unittest.")
    if out.exists():
        raise FileExistsError("Use a new directory outside the archived results.")
    verify(models, torch_assets=True)
    out.mkdir(parents=True)
    begin = time.monotonic()
    folder = models / "qwen7bf16"
    model = Qwen2ForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, use_safetensors=True,
                                              local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    assert len(model.model.layers) == 28 and model.config.hidden_size == 3584
    t0 = time.monotonic()
    rows = common.qa_rows(models / "pop" / "test.tsv")
    if benchmark:
        rows = rows[::10]
    h, q = qa(model, tok, rows, batch * 2)
    t1 = time.monotonic()
    train = np.array([r["split"] == "train" for r in q])
    y = np.array([r["error"] for r in q])
    if len(set(y[train])) < 2:
        raise ValueError("Need both training labels")
    delta = h[train & (y == 1)].astype(float).mean(0) - h[train & (y == 0)].astype(float).mean(0)
    shift = torch.tensor(delta, device=model.device, dtype=torch.float32)
    np.save(out / "qwen7_qa.npy", h)
    common.save_jsonl(out / "qwen7_qa.jsonl", q)
    features, records = [], []
    n = 5 if benchmark else rules.SETTINGS
    for task in rules.TASKS:
        for j in range(n):
            z, batch_rows = proposals(model, tok, task, j, shift, batch)
            features.append(z)
            records.extend(batch_rows)
            print(task, j + 1, "/", n, round(time.monotonic() - t1, 2), "s", flush=True)
    t2 = time.monotonic()
    np.save(out / "qwen7_search.npy", np.concatenate(features))
    common.save_jsonl(out / "qwen7_search.jsonl", records)
    if not benchmark:
        analyze(out, out)
    save(out / "runtime.json", dict(backend="PyTorch CUDA", torch=str(torch.__version__),
                                     model="Qwen2.5-7B-Instruct BF16", device=torch.cuda.get_device_name(),
                                     benchmark_only=benchmark, settings=n*2, qa_examples=len(q), batch=batch,
                                     peak_bytes=torch.cuda.max_memory_allocated(), setup_s=t0-begin,
                                     factual_s=t1-t0, search_s=t2-t1, analysis_s=time.monotonic()-t2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, choices=(1, 2, 3, 4, 6, 12), default=4)
    p.add_argument("--benchmark", action="store_true", help="Only 180 QA and 10 settings. No final scores.")
    a = p.parse_args()
    run(a.models, a.out, a.batch, a.benchmark)
