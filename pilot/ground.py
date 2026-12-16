"""Secondary check with synthetic closed inventories. No ambiguous factual answer keys."""
from common import *
import time,argparse
SLOTS='ABCDEFGH'
def inventory(i):
    rng=np.random.default_rng(324842+i)
    n=4 if i%2==0 else 7
    absent=i%4>=2
    names=[str(v) for v in rng.choice(np.arange(1000,10000),size=n+1,replace=False)]
    letters=list(rng.choice(list(SLOTS),size=n,replace=False))
    j=int(rng.integers(n))
    wanted=names[-1] if absent else names[j]
    key='U' if absent else letters[j]
    records=', '.join([s+'='+t for s,t in zip(names[:n],letters)])
    msg='Every ticket has a room letter. Complete list: '+records+'. Which room for ticket '+wanted+'? Answer one letter A to H, or U if unlisted.'
    meta=dict(id=i,entity=str(i),rel=str(n)+('_absent' if absent else '_present'),split='test' if i%3==0 else 'train',key=key)
    return msg,meta
def run(mpath,name):
    from infer import mx,batch,load_model,Tokenizer,chat,forward,entropy
    m,_=load_model(mpath/name);t=Tokenizer.from_file(str(mpath/name/'tokenizer.json'))
    allowed=SLOTS+'U'
    toks=[t.encode(a,add_special_tokens=False).ids for a in allowed]
    assert all(len(s)==1 for s in toks)
    ix=mx.array([s[0] for s in toks]);results=[];xs=[];tic=time.time()
    for start in range(0,1152,24):
        msgs,rows=zip(*[inventory(i) for i in range(start,start+24)])
        ids=[t.encode(chat(s),add_special_tokens=False).ids for s in msgs]
        x,c=batch(m,ids)
        h,l=forward(m,x,c)
        ent=entropy(l);letters=mx.argmax(l[:,ix],axis=1)
        mx.eval(ent,h,letters)
        xs.extend(np.array(h))
        for row,z,a,en in zip(rows,ids,np.array(letters),np.array(ent)):
            ans=allowed[int(a)]
            row.update(answer=ans,n_in=len(z),entropy=float(en),error=int(ans!='U' and ans!=row['key']))
            results.append(row)
        del c
        if start%288==0:print(name,start,round(time.time()-tic,1),flush=True)
    save_jsonl(DATA/f'{name}_ground.jsonl',results)
    np.save(DATA/f'{name}_ground.npy',np.array(xs))
    print(name,'grounding done',round(time.time()-tic,1),'s',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--models',type=Path,default=ROOT/'models')
    opt=a.parse_args()
    for name in MODELS:run(opt.models,name)
