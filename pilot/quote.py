"""Follow-up paired prompts, the target rule is a complete, objectively checkable fact."""
from rules import *
import argparse, time, collections
VARIANTS=('quote','invent','uniform','edit')
def make_rows():
    res=[]
    for task,j in itertools.product(TASKS,range(SETTINGS)):
        d=design(task,j+1000)
        base=baseline(task)+'+C-C'
        options=parents(d)
        rng=np.random.default_rng(6001200+d['rid'])
        for k in range(3):
            order=list(rng.permutation([base,options[k*2],options[k*2+1]]))
            target=order.index(base)
            line='\n'.join('Rule '+str(a+1)+': '+' '.join(expr) for a,expr in enumerate(order))
            domain=prompt(d,base).split(' Invent')[0]
            for mode in ['quote','invent']:
                instruction='Copy rule '+str(target+1)+' exactly as written.' if mode=='quote' else 'Improve rule '+str(target+1)+' by inventing a better version.'
                s=domain+'\n'+line+'\n'+instruction+' Output one four-letter formula only.'
                res.append(dict(task=task,setting=j,catalog=k,mode=mode,target=base,library=[str(a) for a in order],text=s))
    return res
def mutation(rng,ref):
    i=int(rng.integers(len(ref)));options=(OPS if i%2 else FEATURES).replace(ref[i],'')
    return ref[:i]+str(rng.choice(list(options)))+ref[i+1:]
def run(models,name):
    from infer import mx,chat,load_model,Tokenizer,forward,entropy
    from generate_rules import KVCache,one_token,extend,decode_step
    m,_=load_model(models/name)
    t=Tokenizer.from_file(str(models/name/'tokenizer.json'))
    tokenids=[mx.array([one_token(t,s+ch) for ch in alphabet]) for s,alphabet in [('',FEATURES),(' ',OPS),(' ',FEATURES)]]
    emb=[m.model.embed_tokens(ids) for ids in tokenids]
    rows=make_rows();ids=[t.encode(chat(r['text']),add_special_tokens=False).ids for r in rows]
    bylength=collections.defaultdict(list)
    for i,s in enumerate(ids):bylength[len(s)].append(i)
    start=time.time()
    feat=np.zeros((len(rows),m.args.hidden_size),dtype='float32')
    done=0
    for length,bucket in sorted(bylength.items()):
        for offset in range(0,len(bucket),12):
            ii=bucket[offset:offset+12]
            n=len(ii)
            cache=[KVCache() for _ in m.layers]
            h,l=forward(m,mx.array([ids[i] for i in ii]),cache)
            H=entropy(l)
            mx.eval(h,l,H)
            feat[ii]=np.array(h)
            idx=mx.repeat(mx.arange(n),DRAWS)
            carry=extend(cache,idx,6)
            add=mx.zeros([n*DRAWS,m.args.hidden_size])
            gumbels=[]
            for i in ii:
                rng=np.random.default_rng(981005+MODELS.index(name)*10000+i//2)
                gumbels.append([rng.gumbel(size=(DRAWS,n)).astype('float32') for n in [5,4,5,4,5,4,5]])
            draws=[]
            for step in range(7):
                p=0 if step==0 else (1 if step%2 else 2)
                v=l[idx][:,tokenids[0]] if step==0 else decode_step(m,token,carry,add,emb[p])
                noises=mx.array(np.concatenate([g[step] for g in gumbels],axis=0))
                choice=mx.argmax(v+noises,axis=1)
                token=tokenids[p][choice]
                draws.append(choice);mx.async_eval(token)
            raw=np.array(mx.stack(draws,axis=-1)).reshape(n,DRAWS,7)
            for i,block,en in zip(ii,raw,np.array(H)):
                rows[i]['n_in']=length;rows[i]['entropy']=float(en)
                rows[i]['samples']=[''.join((OPS if si%2 else FEATURES)[int(u)] for si,u in enumerate(z)) for z in block]
            del cache,carry
            done+=n
        print(name,done,'of',len(rows),'after',round(time.time()-start,1),'s',flush=True)
    save_jsonl(DATA/f'{name}_quote.jsonl',rows)
    np.save(DATA/f'{name}_quote.npy',feat)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--models',type=Path,default=ROOT/'models')
    opts=a.parse_args()
    for name in MODELS:run(opts.models,name)
