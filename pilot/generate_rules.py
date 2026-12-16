"""Sample matched candidate banks from short constrained programs. Offline GPU only."""
from rules import *
import mlx.core as mx
from mlx_lm.models.cache import KVCache
from mlx_lm.models.base import create_attention_mask
from infer import forward,chat,entropy
import time

def extend(cache,idx,extra):
    """Copy a shared prefix into parallel independent KV caches with space for extra tokens."""
    out=[]
    for old in cache:
        cur=KVCache()
        def gather(a):
            return mx.pad(a[idx],[(0,0),(0,0),(0,extra),(0,0)])
        cur.keys,cur.values=map(gather,old.state)
        cur.offset=old.offset
        out.append(cur)
    return out

def decode_step(m,tokens,cache,add,emb):
    h=m.model.embed_tokens(tokens[:,None])
    mask=create_attention_mask(h,cache[0])
    for i,(layer,c) in enumerate(zip(m.layers,cache)):
        h=layer(h,mask,c)
        if i+1==len(cache)*3//4:h=(h+add[:,None,:]).astype(h.dtype)
    return (m.model.norm(h[:,0,:])@emb.T).astype(mx.float32)

def one_token(t,txt):
    seq=t.encode(txt,add_special_tokens=False).ids
    assert len(seq)==1,(txt,seq)
    return seq[0]

def generate(m,t,name,audit=False):
    qa=read_jsonl(DATA/f'{name}_qa.jsonl')
    sel=np.array([f['split']=='train' for f in qa])
    y=np.array([f['error'] for f in qa])[sel]
    H=np.load(DATA/f'{name}_qa.npy')[sel].astype(float)
    delta=mx.array((H[y==1].mean(0)-H[y==0].mean(0)).astype(np.float32))
    print(name,'static steering norm fraction',float(mx.linalg.norm(delta).item()/np.mean(np.linalg.norm(H,axis=1))),flush=True)
    tokenids=[mx.array([one_token(t,s+ch) for ch in alphabet]) for s,alphabet in [('',FEATURES),(' ',OPS),(' ',FEATURES)]]
    emb=[m.model.embed_tokens(ids) for ids in tokenids]
    begin=time.time()
    records=[];reps=[]
    for task,j in itertools.product(TASKS,range(SETTINGS)):
        d=design(task,j); base=parents(d)
        inp=[t.encode(chat(prompt(d,code)),add_special_tokens=False).ids for code in base]
        assert len(set(map(len,inp)))==1
        common=next(i for i in range(len(inp[0])) if len(set(x[i] for x in inp))>1)
        # Keep the last 15 tokens branch-local for consistency even when rules share symbols.
        common=min(common,len(inp[0])-15)
        cache=[KVCache() for _ in m.layers]
        prefix=m.model(mx.array([inp[0][:common]]),cache=cache)
        mx.eval(prefix)
        tail=mx.array([z[common:] for z in inp]*2)
        branches=extend(cache,mx.zeros((2*BRANCHES,),dtype=mx.int32),tail.shape[1])
        flag=mx.repeat(mx.array([0.,1.]),BRANCHES)
        state,logits=forward(m,tail,branches,flag[:,None]*delta[None,:])
        hfull=entropy(logits[:BRANCHES]);hlegal=entropy(logits[:BRANCHES,tokenids[0]])
        mx.eval(state,hfull,hlegal)
        if audit:
            sing=m(mx.array([inp[0]]))[0,-1,:].astype(mx.float32)
            co=float(unit(np.array(sing))@unit(np.array(logits[0])))
            print('shared-cache vs direct cosine',co,flush=True)
            assert co>.997
            assert np.allclose(np.array(state[:BRANCHES]),np.array(state[BRANCHES:]),atol=.02,rtol=.02)
        reps.extend(np.array(state[:BRANCHES]))
        # Matched random numbers for the three proposal methods.
        rng=np.random.default_rng(87000+d['rid']+1000*MODELS.index(name))
        g=[rng.gumbel(size=(BRANCHES,DRAWS,n)).astype('float32') for n in [5,4,5,4,5,4,5]]
        raw=[]
        # Bounded batches to keep memory modest on a laptop.
        for start in range(0,BRANCHES,6):
            ii=np.arange(start,start+6)
            idx=mx.array(np.repeat(np.concatenate([ii,ii,ii+BRANCHES]),DRAWS).astype('int32'))
            temp=mx.repeat(mx.array([1.,1.5,1.]),6*DRAWS)
            carry=extend(branches,idx,6)
            add=flag[idx,None]*delta[None,:]
            v=logits[idx][:,tokenids[0]]
            draws=[]
            for step in range(7):
                p=0 if step==0 else (1 if step%2 else 2)
                if step>0:v=decode_step(m,token,carry,add,emb[p])
                noises=mx.tile(mx.array(g[step][ii].reshape(6*DRAWS,-1)),[3,1])
                chosen=mx.argmax(v/temp[:,None]+noises,axis=-1)
                token=tokenids[p][chosen]
                draws.append(chosen)
                mx.async_eval(token)
                if audit and step==1 and start==0:
                    sid=tokenids[0][draws[0][0]].item()
                    direct=m(mx.array([inp[0]+[sid]]))[0,-1,tokenids[p]].astype(mx.float32)
                    diff=float(mx.max(mx.abs(direct-v[0])).item())
                    print('legal-logit max absolute difference',diff,flush=True)
                    assert diff<.6
            raw.append(np.array(mx.stack(draws,axis=-1)).reshape(3,6,DRAWS,7))
            del carry
        allchoices=np.concatenate(raw,axis=1)
        def codes(k,bi):
            return [''.join((OPS if si%2 else FEATURES)[int(u)] for si,u in enumerate(v)) for v in allchoices[k,bi]]
        for bi,(parent,ef,el) in enumerate(zip(base,np.array(hfull),np.array(hlegal))):
            records.append(dict(task=task,setting=j,branch=bi,parent=parent,n_in=len(inp[bi]),entropy=float(ef),legal_entropy=float(el),
             standard=codes(0,bi),hot=codes(1,bi),steer=codes(2,bi),grammar=[grammar(rng) for _ in range(DRAWS)]))
        del cache,branches
        if j%5==0: print(name,task,j+1,'/',SETTINGS,round(time.time()-begin,1),'seconds. High water MB',round(mx.get_peak_memory()/1e6),flush=True)
        if audit:return
        if (j+1)%8==0:
            np.save(DATA/f'{name}_search.npy',np.array(reps))
            save_jsonl(DATA/f'{name}_search.jsonl',records)
    print(name,'search done',round(time.time()-begin,1),'seconds',flush=True)
