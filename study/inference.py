"""MLX forward pass for the three pinned models. Do not import for CPU replay."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from .core import common, rules
from infer import batch, batches, chat, entropy, qa_prompt, mx, load_model, Tokenizer
from generate_rules import KVCache, one_token, extend, create_attention_mask


def load(folder, name):
    # Process-local MLX setting, below the device limit. Restored on exit.
    mx.set_cache_limit(96 * 1024**2)
    info = mx.device_info()
    if name == "qwen7" and info.get("max_recommended_working_set_size", 0) > 4_360_000_000:
        mx.set_wired_limit(4_360_000_000)
    model, _ = load_model(folder / name)
    tok = Tokenizer.from_file(str(folder / name / "tokenizer.json"))
    assert model.args.model_type in ("qwen2", "llama")
    assert model.args.tie_word_embeddings == (name != "qwen7")
    return model, tok


def symbols(tokenizer):
    groups = ("", rules.FEATURES), (" ", rules.OPS), (" ", rules.FEATURES)
    return [mx.array([one_token(tokenizer, pre + ch) for ch in alphabet])
            for pre, alphabet in groups]


def project(model, h):
    if model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h)


def forward(model, x, cache, shift=None):
    """Extract features before any steering and use the model's real output head."""
    base = model.model
    h = base.embed_tokens(x)
    mask = create_attention_mask(h, cache[0])
    for i, (layer, c) in enumerate(zip(base.layers, cache)):
        h = layer(h, mask, c)
        if i + 1 == len(cache) * 3 // 4:
            feature = h[:, -1, :].astype(mx.float32)
            if shift is not None:
                last = (feature + shift).astype(h.dtype)[:, None, :]
                h = last if h.shape[1] == 1 else mx.concatenate([h[:, :-1], last], 1)
    return feature, project(model, base.norm(h[:, -1])).astype(mx.float32)


def audit(model, tok):
    ids = [tok.encode(qa_prompt(q), add_special_tokens=False).ids for q in (
        "What is the capital of Italy?", "What is the capital city of the country of France?")]
    x, cache = batch(model, ids)
    _, y = forward(model, x, cache)
    sims = []
    for i, seq in enumerate(ids):
        ref = model(mx.array([seq]))[0, -1].astype(mx.float32)
        sims.append(float(common.unit(np.array(y[i])) @ common.unit(np.array(ref))))
        assert mx.argmax(y[i]).item() == mx.argmax(ref).item()
    assert min(sims) > .998
    symbols(tok)
    print("Padded forward cosines", sims, flush=True)
    return sims
