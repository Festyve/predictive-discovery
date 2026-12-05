from common import *
def auc(y,z):
    y=np.asarray(y); z=np.asarray(z)
    assert np.all(np.isfinite(z))
    a=z[y==1]; b=np.sort(z[y==0])
    if not (len(a) and len(b)):return float('nan')
    return float((np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right')).mean()/2/len(b))
def describe(m,kind='qa',boot=2000):
    rows=read_jsonl(DATA/f'{m}_{kind}.jsonl')
    f=np.load(DATA/f'{m}_{kind}.npy')
    y=np.array([r['error'] for r in rows],dtype=int)
    E=np.array([r['entropy'] for r in rows])
    Z=np.array([r['n_in'] for r in rows])
    train=np.array([r['split']=='train' for r in rows])
    grp=np.array([r['rel'] for r in rows])
    assert len(rows)==len(f)
    assert not set(r['entity'] for r in rows if r['split']=='test') & set(r['entity'] for r in rows if r['split']=='train')
    p=fit(f[train],y[train])
    risk,direct=apply(f,p)
    group_mean=np.array([y[train&(grp==g)].mean() for g in grp])
    G=sorted(set(grp))
    scores={'probe':risk,'entropy':E,'direction':direct,'length':Z,'relation':group_mean}
    sub={}
    for g in G+['all']:
        i=~train if g=='all' else (~train)&(grp==g)
        sub[g]=dict(n=int(i.sum()),errors=int(y[i].sum()),**{k:auc(y[i],z[i]) for k,z in scores.items()})
    sub['macro_auc']={k:float(np.nanmean([sub[g][k] for g in G])) for k in scores}
    rng=np.random.default_rng(77034)
    inds=[np.where((~train)&(grp==g))[0] for g in G]
    reps=np.concatenate([rng.choice(ids,size=(boot,len(ids))) for ids in inds],1)
    stats=np.array([[auc(y[ix],out[ix]) for out in [risk,E,group_mean]] for ix in reps])
    sub['intervals']={k:np.quantile(z,[.025,.975]).tolist() for k,z in [('probe',stats[:,0]),('entropy',stats[:,1]),('probe_minus_entropy',stats[:,0]-stats[:,1]),('probe_minus_group',stats[:,0]-stats[:,2])]}
    sub['train']={'n':int(train.sum()),'errors':int(y[train].sum())}
    sub['heldout_score_sd']=float(risk[~train].std())
    with open(DATA/f'{m}_{kind}_scores.csv','w') as fp:
        w=csv.writer(fp);w.writerow(['id','split','relation','error',*scores.keys()])
        for i,r in enumerate(rows):w.writerow([r['id'],r['split'],r['rel'],r['error']]+[float(s[i]) for s in scores.values()])
    return sub
if __name__=='__main__':
    for kind in ('qa','ground'):
        if not all((DATA/f'{m}_{kind}.npy').exists() for m in MODELS):continue
        stats={m:describe(m,kind) for m in MODELS}
        (DATA/f'{kind}_summary.json').write_text(json.dumps(stats,indent=2).replace('NaN','null'))
        for m,r in stats.items():
            print(kind,m,r['train'],r['all'],r['intervals'],r['macro_auc'])
            for g in r:
                if isinstance(r[g],dict) and 'probe' in r[g] and 'errors' in r[g]:print(g,r[g]['errors'],round(r[g]['probe'],3),round(r[g]['entropy'],3))
