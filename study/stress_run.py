"""Offline native-template inference on local Llama 3.2 and Gemma 3 weights."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from transformers import AutoTokenizer
from .core import common, save
from .inference import KVCache, extend, load_model, mx
from .utility_data import reader_items, LETTERS


def load_native(folder, name):
    mx.set_cache_limit(96*1024**2)
    model, _ = load_model(folder/name)
    assert model.args.model_type in ("llama","gemma3_text")
    tok = AutoTokenizer.from_pretrained(folder/name, local_files_only=True, trust_remote_code=False)
    return model, tok


def tokens(tok, text):
    return tok.apply_chat_template([dict(role="user",content=text)],
            add_generation_prompt=True, tokenize=True, date_string="16 Dec 2026")


def alphabet(tok, chars):
    ids = [tok.encode(c,add_special_tokens=False) for c in chars]
    assert all(len(t)==1 and tok.decode(t)==c for t,c in zip(ids,chars))
    return mx.array([t[0] for t in ids])


def logits(model, h, allowed):
    head = model.lm_head if hasattr(model,"lm_head") else model.model.embed_tokens
    assert "bias" not in head
    return mx.quantized_matmul(h, head.weight[allowed], scales=head.scales[allowed],
                               biases=head.biases[allowed], transpose=True,
                               group_size=head.group_size,bits=head.bits,mode=head.mode).astype(mx.float32)


def reader(model, tok, folder, name, dest, smoke):
    items = [(r,p) for r,p in reader_items(folder) if r["split"]=="test"]
    if smoke:
        items = items[:8]
    choices = alphabet(tok,LETTERS)
    rows = [dict(record,logits={}) for record,_ in items]
    groups = defaultdict(list)
    in_tokens = 0
    for i,(_,prompts) in enumerate(items):
        ids = {k:tokens(tok,t) for k,t in prompts.items()}
        # For each subject share only tokens common to all five conditions.
        n = next(j for j,v in enumerate(zip(*ids.values())) if len(set(v))>1)
        in_tokens += sum(map(len,ids.values()))
        groups[(n//8)*8].append((i,ids))
    start = time.monotonic()
    checked, seen, work = [],0,0
    for prefix, table in sorted(groups.items()):
        assert prefix>0
        table.sort(key=lambda v:max(map(len,v[1].values())))
        for pos in range(0,len(table),6):
            sub = table[pos:pos+6]
            pre = [d["none"][:prefix] for _,d in sub]
            ix = [(i,k,s) for i,d in sub for k,s in d.items()]
            width = max(len(s) for _,_,s in ix)-prefix
            assert width+prefix<512
            tail = [s[prefix:]+[0]*(width+prefix-len(s)) for _,_,s in ix]
            cache = [KVCache() for _ in model.layers]
            mx.eval(model.model(mx.array(pre),cache=cache))
            carry = extend(cache,mx.repeat(mx.arange(len(sub)),5),width)
            h = model.model(mx.array(tail),cache=carry)
            # Only future tokens are padded. Causality isolates the queried position.
            end = mx.array([len(s)-prefix-1 for _,_,s in ix])
            scores = np.array(logits(model,h[mx.arange(len(ix)),end],choices))
            if not seen or seen//200!=(seen+len(sub))//200:
                j = (seen//200)%5
                raw = model.model(mx.array([ix[j][2]]))[0,-1,:]
                head = model.lm_head if hasattr(model,"lm_head") else model.model.embed_tokens.as_linear
                reference = np.array(head(raw[None,:])[0,choices].astype(mx.float32))
                err = float(np.max(np.abs(reference-scores[j])))
                checked.append(dict(subject=ix[j][0],arm=ix[j][1],max_abs=err,
                                    agree=bool(np.argmax(scores[j])==np.argmax(reference))))
                if err>.75:
                    raise ArithmeticError(checked[-1])
            for q,(i,k,_) in enumerate(ix):
                rows[i]["logits"][k] = scores[q].tolist()
            work += prefix*len(sub)+len(tail)*width
            seen += len(sub)
            if seen<=6 or seen%50<len(sub) or seen==len(items):
                print(name,"subjects",seen,"/",len(items),round(time.monotonic()-start,1),
                      "s",checked[-1],flush=True)
            del cache,carry,h
    for r in rows:
        r["picks"] = {k:int(np.argmax(v)) for k,v in r["logits"].items()}
    common.save_jsonl(dest/(name+"_reader.jsonl"),rows)
    return dict(arm_count=5,subjects=len(rows),input_tokens=in_tokens,padded_shared_tokens=work,
                checks=checked)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("name",choices=["llama32","gemma3"])
    p.add_argument("study",choices=["reader","exact","reverse"])
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    stem = a.name+"_"+a.study
    if list(a.out.glob(stem+"*")):
        raise FileExistsError(stem)
    model,tok = load_native(a.models,a.name)
    tic = time.monotonic()
    if a.study=="reader":
        data=reader(model,tok,a.models,a.name,a.out,a.smoke)
    else:
        from .stress_tree import run
        data=run(model,tok,a.name,a.out,a.smoke,a.study)
    data.update(seconds=time.monotonic()-tic,peak_bytes=mx.get_peak_memory(),smoke=a.smoke)
    save(a.out/(stem+"_runtime.json"),data)
    print(stem, data, flush=True)


if __name__=="__main__":
    main()
