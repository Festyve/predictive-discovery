"""Shared definitions. All saved scores can be recomputed offline with NumPy."""
from pathlib import Path
import csv, json, re, unicodedata, math, itertools
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
DATA.mkdir(exist_ok=True)
MODELS=['qwen','smol']
REL=['capital','country','director','author','place of birth','sport']
TASKS=('schedule','pack')
def norm(s):
    return ' '.join(re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower()).split())
def qa_rows(file):
    with open(file,encoding='utf8') as fh: src=list(csv.DictReader(fh,delimiter='\t'))
    used=set(); names=set(); rows=[]
    rng=np.random.default_rng(9011)
    for prop in REL:
        pool=sorted([e for e in src if e['prop']==prop],key=lambda x:-int(x['s_pop']))
        kept=[]; local=set(); ids=set()
        for e in pool:
            name=norm(e['subj'])
            if not name or name in names or name in local or e['subj_id'] in used or e['subj_id'] in ids:continue
            if not norm(e['obj']):continue
            kept.append(e);local.add(name);ids.add(e['subj_id'])
        group=kept[:150]+[kept[j] for j in rng.choice(np.arange(150,len(kept)),size=150,replace=False)]
        for i,e in enumerate(group):
            names.add(norm(e['subj']));used.add(e['subj_id'])
            rows.append(dict(id=e['id'],entity=e['subj_id'],rel=prop,split='test' if i%3==0 else 'train',popular=i<150,
                 text=e['question'],aliases=json.loads(e['possible_answers'])))
    assert len(used)==len(names)==len(rows)==1800
    return rows
def classify(text,aliases):
    a=' '+norm(text)+' '
    return int(not any(' '+norm(y)+' ' in a for y in aliases if norm(y)))
def unit(x):
    x=x.astype('float64')
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
def fit(X,y):
    # X is prompt-final residual. Center unit vectors and give training rows RMS norm one.
    S=unit(X);u=S.mean(0);sd=np.sqrt(np.mean(np.sum((S-u)**2,1)))
    z=(S-u)/sd
    w=np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@(y-y.mean()))
    direct=unit(S[y==1].mean(0)-S[y==0].mean(0))
    return dict(u=u,sd=sd,w=w,b=y.mean(),direction=direct)
def apply(X,p):
    z=(unit(X)-p['u'])/p['sd']
    return z@p['w']+p['b'],z@p['direction']
def read_jsonl(path):
    return [json.loads(t) for t in path.read_text().splitlines() if t]
def save_jsonl(path,x):
    path.write_text(''.join(json.dumps(item,ensure_ascii=False)+'\n' for item in x))
def load_probe(m):
    q=read_jsonl(DATA/f'{m}_qa.jsonl')
    h=np.load(DATA/f'{m}_qa.npy').astype(float)
    y=np.array([v['error'] for v in q])
    train=np.array([v['split']=='train' for v in q])
    return fit(h[train],y[train])
