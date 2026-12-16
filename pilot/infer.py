"""Offline MLX model runs. Run from the bundle with --models path/to/models."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from common import *
import time, argparse
import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models.cache import BatchKVCache
from mlx_lm.models.base import create_attention_mask
from tokenizers import Tokenizer
mx.set_cache_limit(450*1024**2)
def chat(query):
    return '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+query+'<|im_end|>\n<|im_start|>assistant\n'
def qa_prompt(s):
    return chat('Answer with the name only, no explanation.\n'+s)
def forward(m,x,cache,steer=None):
    # Qwen2 and SmolLM2 share these operations and tie the output weights.
    base=m.model
    h=base.embed_tokens(x)
    mask=create_attention_mask(h,cache[0])
    for i,(layer,c) in enumerate(zip(base.layers,cache)):
        h=layer(h,mask,c)
        if i+1==len(cache)*3//4:
            feature=h[:,-1,:].astype(mx.float32)
            if steer is not None:
                # Shift the final observed position during proposal generation only.
                changed=(feature+steer).astype(h.dtype)[:,None,:]
                h=changed if h.shape[1]==1 else mx.concatenate([h[:,:-1,:],changed],1)
    return feature,base.embed_tokens.as_linear(base.norm(h[:,-1,:])).astype(mx.float32)
def batch(m,prompts):
    length=max(map(len,prompts))
    pad=[length-len(x) for x in prompts]
    c=[BatchKVCache(pad) for _ in m.layers]
    return mx.array([[0]*p+x for x,p in zip(prompts,pad)]),c
def entropy(scores):
    lp=scores-mx.logsumexp(scores,axis=-1,keepdims=True)
    return -mx.sum(mx.exp(lp)*lp,axis=-1)
def batches(rows,bs):
    ix=sorted(range(len(rows)),key=lambda i:len(rows[i]))
    for start in range(0,len(rows),bs):yield ix[start:start+bs]
def smoke(m,t):
    prompts=[t.encode(qa_prompt(z)).ids for z in ['What is the capital of Italy?','What is the capital city of the country of France?']]
    x,c=batch(m,prompts)
    h,l=forward(m,x,c)
    ref=m(mx.array([prompts[0]]))[0,-1,:].astype(mx.float32)
    print('check',np.array(mx.argmax(l,axis=-1)), 'reference',mx.argmax(ref).item(),
          'cosine',np.dot(unit(np.array(l[0])),unit(np.array(ref))),flush=True)
    assert np.dot(unit(np.array(l[0])),unit(np.array(ref)))>.998
    assert mx.argmax(l[0]).item()==mx.argmax(ref).item()
    print('tokens',[(a,t.encode(a,add_special_tokens=False).ids) for a in ['A',' A',' B',' C',' D',' E',' +',' -',' *',' /']],flush=True)
def factual(m,t,name,path):
    rows=qa_rows(path/'pop'/'test.tsv')
    ids=[t.encode(qa_prompt(z['text']),add_special_tokens=False).ids for z in rows]
    features=np.zeros((len(rows),m.args.hidden_size),dtype=np.float32)
    answers=[None]*len(rows)
    tic=time.time()
    for bi,ix in enumerate(batches(ids,32)):
        x,c=batch(m,[ids[i] for i in ix])
        h,logits=forward(m,x,c)
        H=entropy(logits)
        tokens=[]
        for j in range(12):
            if j>0:
                logits=m(tokens[-1][:,None],cache=c)[:,0,:].astype(mx.float32)
            v=mx.argmax(logits,axis=1)
            tokens.append(v)
            mx.async_eval(v)
        arr=np.array(mx.stack(tokens,axis=1))
        features[ix]=np.array(h)
        for i,tok,ent in zip(ix,arr,np.array(H)):
            out=t.decode(tok.tolist(),skip_special_tokens=False).split('<|im_end|>')[0].split('<|endoftext|>')[0].strip()
            e=rows[i]
            answers[i]={k:v for k,v in e.items() if k not in ('text','aliases')}
            answers[i].update(answer=out,error=classify(out,e['aliases']),entropy=float(ent),n_in=len(ids[i]))
        if bi%6==0:print(name,'qa',bi+1,'/57',round(time.time()-tic,1),'seconds',flush=True)
    np.save(DATA/f'{name}_qa.npy',features)
    save_jsonl(DATA/f'{name}_qa.jsonl',answers)
    print(name,'qa done',round(time.time()-tic,1),'seconds',flush=True)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--models',type=Path,default=ROOT/'models')
    a.add_argument('--mode',choices=('smoke','qa','search','audit','qa_search'),default='smoke')
    a.add_argument('--model',choices=('qwen','smol','both'),default='both')
    opt=a.parse_args()
    for name in MODELS if opt.model=='both' else [opt.model]:
        path=opt.models/name
        cfg=json.loads((path/'config.json').read_text())
        assert cfg['model_type'] in ('qwen2','llama') and cfg['tie_word_embeddings']
        m,_=load_model(path)
        t=Tokenizer.from_file(str(path/'tokenizer.json'))
        print('Loaded',name,flush=True)
        if opt.mode=='smoke':smoke(m,t)
        if opt.mode in ('qa','qa_search'):factual(m,t,name,opt.models)
        if opt.mode in ('search','qa_search','audit'):
            from generate_rules import generate
            generate(m,t,name,opt.mode=='audit')
        del m,t
        mx.clear_cache()
if __name__=='__main__':main()
