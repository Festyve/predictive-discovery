"""Compute a complete masked three-token probability tree on MLX."""
from collections import defaultdict
import time

import numpy as np

from .core import common
from .inference import create_attention_mask, extend, KVCache, mx
from .stress_design import N, TASKS, TRAIN, rows, prompt
from .stress_run import alphabet, logits, tokens


def prefill(model,x,cache):
    base = model.model
    h = base.embed_tokens(x)
    assert h.shape[1]<512
    if model.args.model_type=="gemma3_text":
        h *= mx.array(model.args.hidden_size**.5,mx.bfloat16).astype(h.dtype)
    # All sequences fit the Gemma sliding window, so the full causal mask suffices.
    mask = create_attention_mask(h,cache[0])
    for j,(layer,c) in enumerate(zip(base.layers,cache)):
        h = layer(h,mask,c)
        if j+1==3*len(cache)//4:
            feature = h[:,-1,:].astype(mx.float32)
    return feature,base.norm(h[:,-1,:])


def tree(model, inputs, letters, ops):
    n = len(inputs)
    cache = [KVCache() for _ in model.layers]
    state,z = prefill(model,mx.array(inputs),cache)
    one = logits(model,z,letters)
    mx.eval(one,state)
    c1 = extend(cache,mx.repeat(mx.arange(n),5),1)
    z = model.model(mx.tile(letters,n)[:,None],cache=c1)[:,0,:]
    two = logits(model,z,ops).reshape(n,5,4)
    mx.eval(two)
    del cache
    c2 = extend(c1,mx.repeat(mx.arange(5*n),4),1)
    z = model.model(mx.tile(ops,5*n)[:,None],cache=c2)[:,0,:]
    three = logits(model,z,letters).reshape(n,5,4,5)
    mx.eval(three)
    return [np.array(a) for a in (state,one,two,three)]


def verify(model, seq, letters, ops, raw, offset):
    i,b = offset%5,offset%4
    full_input = seq + [int(letters[i].item()),int(ops[b].item())]
    h = model.model(mx.array([full_input]))[0,-3:,:]
    proj = model.lm_head if hasattr(model,"lm_head") else model.model.embed_tokens.as_linear
    scores = proj(h).astype(mx.float32)
    errors = []
    for j,(ids,batch) in enumerate(zip([letters,ops,letters],
                                        [raw[1][0],raw[2][0,i],raw[3][0,i,b]])):
        ref = np.array(scores[j,ids])
        errors.append(float(np.max(np.abs(batch-ref))))
    if max(errors)>.75:
        raise ArithmeticError(errors)
    return errors


def run(model,tok,name,dest,smoke,study="exact"):
    if study=="reverse":
        table = [dict(task=t,j=j,arm="reverse",text=prompt(t,j,"reverse"))
                 for t in TASKS for j in range(TRAIN,TRAIN+2 if smoke else N)]
    else:
        assert study=="exact"
        table = list(rows(2 if smoke else N))
    seqs = [tokens(tok,r["text"]) for r in table]
    letters, ops = alphabet(tok,"ABCDE"),alphabet(tok,"+-*/")
    groups = defaultdict(list)
    for i,s in enumerate(seqs):
        groups[len(s)].append(i)
    states = np.zeros((len(table),model.args.hidden_size),dtype=np.float32)
    start,seen,checks = time.monotonic(),0,[]
    for size,group in sorted(groups.items()):
        for pos in range(0,len(group),6):
            ix = group[pos:pos+6]
            raw = tree(model,[seqs[i] for i in ix],letters,ops)
            if not seen or seen//200!=(seen+len(ix))//200:
                checks.append(dict(row=ix[0],errors=verify(model,seqs[ix[0]],letters,ops,raw,len(checks))))
            states[ix] = raw[0]
            for k,i in enumerate(ix):
                table[i].update(length=size,logits=[a[k].tolist() for a in raw[1:]])
            seen += len(ix)
            if seen<=6 or seen%100<len(ix) or seen==len(table):
                print(name,"exact",seen,"/",len(table),round(time.monotonic()-start,1),
                      "s",checks[-1],"peak MB",int(mx.get_peak_memory()/1e6),flush=True)
    assert np.isfinite(states).all() and np.min(np.linalg.norm(states,axis=1))>0
    prefix = dest/(name+"_"+study)
    common.save_jsonl(prefix.with_suffix(".jsonl"),table)
    np.save(prefix.with_suffix(".npy"),states)
    return dict(prompts=len(table),input_tokens=sum(map(len,seqs)),paths=100*len(table),
                layer=3*len(model.layers)//4,additional_prefix_tokens=25*len(table),checks=checks)
