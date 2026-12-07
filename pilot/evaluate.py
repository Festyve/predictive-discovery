"""Replay all selector policies and bootstrap paired differences without model access."""
from rules import *
import collections,time,hashlib
CHOOSE=np.array(list(itertools.combinations(range(BRANCHES),TAKE)))
CAND=np.array([[b*DRAWS+s for b in bs for s in range(DRAWS)] for bs in CHOOSE])
LOOKUP={tuple(c):i for i,c in enumerate(CHOOSE)}
BANKS=('standard','hot','steer','grammar')
def writecsv(path,rows):
    with path.open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fit_scores(m,kind,xx):
    q=read_jsonl(DATA/f'{m}_{kind}.jsonl')
    h=np.load(DATA/f'{m}_{kind}.npy').astype(float)
    y=np.array([v['error'] for v in q])
    train=np.array([v['split']=='train' for v in q])
    p=fit(h[train],y[train])
    risk,direct=apply(xx,p)
    # Negative control removes within-relation association, preserving group rates.
    yt=y[train].copy()
    rng=np.random.default_rng(64214)
    labels=np.array([e['rel'] for e in q])[train]
    for g in sorted(set(labels)):
        i=labels==g
        yt[i]=rng.permutation(yt[i])
    shuffled=apply(xx,fit(h[train],yt))[0]
    return risk,direct,shuffled
def scores_for(d,codes):
    X=instance(d,1,VALID)
    T=instance(d,2,TEST)
    def calc(x):
        y=np.stack([formula(f,x) for f in codes])
        ranks=np.argsort(-np.round(y,9),axis=2,kind='stable')
        quality=score(d,ranks,x)
        assert np.all(np.isfinite(quality)) and np.min(quality)>-1e-10 and np.max(quality)<100.00000001
        return quality.mean(1),ranks
    v,ordr=calc(X);a,_=calc(T)
    sign=[hashlib.sha256(z.astype('uint8').tobytes()).hexdigest()[:20] for z in ordr]
    return dict(zip(codes,v)),dict(zip(codes,a)),dict(zip(codes,sign))
def run(m):
    raw=read_jsonl(DATA/f'{m}_search.jsonl')
    xx=np.load(DATA/f'{m}_search.npy').astype(float)
    assert len(raw)==len(xx)==12*32*2
    rk,proj,shuff=fit_scores(m,'qa',xx)
    branch_scores=dict(high=rk,low=-rk,direction=proj,permuted_labels=shuff,entropy=np.array([e['entropy'] for e in raw]),legal_entropy=np.array([e['legal_entropy'] for e in raw]))
    if (DATA/f'{m}_ground.npy').exists():
        branch_scores['ground']=fit_scores(m,'ground',xx)[0]
    metrics=[];diag=[];candidate=[];branches=[]
    for ix in range(0,len(raw),BRANCHES):
        rows=raw[ix:ix+BRANCHES]
        task=rows[0]['task'];j=rows[0]['setting'];d=design(task,j)
        assert parents(d)==[r['parent'] for r in rows] and len({r['n_in'] for r in rows})==1
        start={'model':m,'task':task,'setting':j}
        ex={k:z[ix:ix+BRANCHES] for k,z in branch_scores.items()}
        ex['middle']=-abs(ex['high']-np.median(ex['high']))
        picks={k:LOOKUP[tuple(sorted(np.argsort(-v,kind='stable')[:TAKE]))] for k,v in ex.items()}
        codes=list(dict.fromkeys(refs(task)+parents(d)+[f for r in rows for a in BANKS for f in r[a]]))
        v,t,sig=scores_for(d,codes)
        familiar=set(sig[f] for f in refs(task)+parents(d))
        bench=t[baseline(task)]
        chosen_ref=max(refs(task),key=lambda z:v[z])
        group_results={}
        for bank in BANKS:
            expr=[f for r in rows for f in r[bank]]
            va=np.array([v[z] for z in expr]);ts=np.array([t[z] for z in expr])
            tags=[sig[z] for z in expr]
            fresh=np.array([z not in familiar for z in tags])
            good=fresh&(ts>bench+1e-9)
            copy=np.array([f==rows[a//3]['parent'] for a,f in enumerate(expr)])
            selected=CAND[np.arange(len(CAND)),np.argmax(va[CAND],axis=1)]
            diversity=np.array([len({tags[u] for u in subset}) for subset in CAND])
            valid_novel=np.array([len({tags[u] for u in subset if good[u]}) for subset in CAND])
            values={'quality':ts[selected],'validation':va[selected],'diversity':diversity,'new_good':valid_novel,'beats_fixed':(ts[selected]>bench+1e-9).astype(float),
                    'win_and_new':good[selected].astype(float),'copy':copy[CAND].mean(axis=1)}
            pol={'standard':'random','hot':'temp15','steer':'steer','grammar':'grammar'}[bank]
            group_results[pol]=dict((k,float(z.mean())) for k,z in values.items())
            for a,z in enumerate(expr):
                candidate.append({**start,'bank':bank,'branch':a//3,'replicate':a%3,'formula':z,'validation':v[z],'test':t[z],'signature':sig[z],'distinct_from_library':int(fresh[a]),'beats_fixed':int(ts[a]>bench+1e-9)})
            if bank=='standard':
                for key,pos in picks.items():
                    group_results[key]={k:float(z[pos]) for k,z in values.items()}
                for bi,r in enumerate(rows):
                    branches.append({**start,'branch':bi,'parent':r['parent'],'input_tokens':r['n_in'],'risk':ex['high'][bi],
                                     'entropy':ex['entropy'][bi],'direction':ex['direction'][bi],'in_high':int(bi in CHOOSE[picks['high']]),
                                     'in_entropy':int(bi in CHOOSE[picks['entropy']]),'mean_val':va[bi*3:bi*3+3].mean(),
                                     'mean_test':ts[bi*3:bi*3+3].mean(),'best_test':ts[bi*3:bi*3+3].max()})
                diag.append({**start,'fixed':bench,'reference_set':t[chosen_ref],'best_ref':chosen_ref,
                        'best_of_36':ts[np.argmax(va)],'oracle_test':ts.max(),'sd_risk':float(ex['high'].std()),
                        'avg_risk':float(ex['high'].mean()),'total_different':len(set(tags)),
                        'tie_free':len(set(ex['high'])),'spread':float(ts.max()-ts.min()),'risk_winner':expr[selected[picks['high']]],
                        'entropy_winner':expr[selected[picks['entropy']]],'first9':float(ts[np.argmax(va[:9])])})
        for p,vs in group_results.items():metrics.append({**start,'method':p,**vs})
    return metrics,diag,candidate,branches
def bootstrap(x,seed=9093):
    # Axis zero is domain, axis one is independent setting. Models already paired.
    rng=np.random.default_rng(seed)
    ix=rng.integers(x.shape[1],size=(x.shape[0],10000,x.shape[1]))
    z=x[np.arange(len(x))[:,None,None],ix].mean(axis=(0,2))
    return dict(mean=float(x.mean()),lo=float(np.quantile(z,.025)),hi=float(np.quantile(z,.975)),pos=int((x>1e-9).sum()),neg=int((x<-1e-9).sum()),ties=int((np.abs(x)<=1e-9).sum()))
def summary(results,diagnostics):
    methods=sorted(set(r['method'] for r in results))
    out={}
    for ms in [MODELS]+[[s] for s in MODELS]:
        for ts in [TASKS]+[[t] for t in TASKS]:
            key=('_'.join(ms) if len(ms)==1 else 'both')+'_'+('_'.join(ts) if len(ts)==1 else 'all')
            def values(rs,f):
                keep={(r['model'],r['task'],r['setting']):r[f] for r in rs}
                return np.array([[[keep[m,t,j] for j in range(SETTINGS)] for t in ts] for m in ms]).mean(0)
            def met(method,f='quality'):
                return values([r for r in results if r['method']==method],f)
            random=met('random'); high=met('high')
            out[key]={'methods':{},'delta':{},'comparisons':{},'diagnostics':{}}
            gr=out[key]
            for p in methods:
                gr['methods'][p]={k:float(met(p,k).mean()) for k in ['quality','validation','diversity','new_good','beats_fixed','win_and_new','copy']}
                gr['delta'][p]=bootstrap(met(p)-random)
                gr['comparisons']['high_vs_'+p]=bootstrap(high-met(p))
            for k in ['fixed','reference_set','best_of_36','oracle_test','sd_risk','avg_risk','total_different','tie_free','spread','first9']:
                gr['diagnostics'][k]=float(values(diagnostics,k).mean())
            gr['comparisons']['high_vs_fixed']=bootstrap(high-values(diagnostics,'fixed'))
            gr['comparisons']['high_vs_reference_set']=bootstrap(high-values(diagnostics,'reference_set'))
            gr['comparisons']['new_good_high_random']=bootstrap(met('high','new_good')-met('random','new_good'))
    return out
if __name__=='__main__':
    packs=[run(m) for m in MODELS]
    results,diag,cand,branch=[[row for p in packs for row in p[i]] for i in range(4)]
    for nm,rows in zip(('policies','diagnostics','candidates','branches'),(results,diag,cand,branch)):
        writecsv(DATA/f'{nm}.csv',rows)
    s=summary(results,diag)
    (DATA/'search_summary.json').write_text(json.dumps(s,indent=2,allow_nan=False))
    for k,v in s.items():
        print(k, 'vs random',v['delta']['high'],'vs entropy',round(v['comparisons']['high_vs_entropy']['mean'],4))
    for k,q in s['both_all']['methods'].items():print(k,*[round(v,4) for v in q.values()])
    print(s['both_all']['diagnostics'])
