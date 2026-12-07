from quote import *
from evaluate import fit_scores,bootstrap,scores_for,writecsv
from probes import auc
def compute():
    out=[];details=[];extra={}
    for m in MODELS:
        z=read_jsonl(DATA/f'{m}_quote.jsonl')
        fixed=make_rows();assert len(z)==384
        for i,r in enumerate(z):assert all(r[s]==a for s,a in fixed[i].items())
        risk=fit_scores(m,'qa',np.load(DATA/f'{m}_quote.npy'))[0]
        er=[];reg=[];unc=[];cs=collections.Counter()
        for i in range(0,len(z),6):
            group=z[i:i+6]
            task=group[0]['task'];j=group[0]['setting'];d=design(task,j+1000)
            ref=group[0]['target']
            rng=np.random.default_rng(238745+3000*MODELS.index(m)+d['rid'])
            scopes={k:[v for r in group if r['mode']==k for v in r['samples']] for k in ('quote','invent')}
            scopes['uniform']=[grammar(rng) for _ in range(9)]
            scopes['edit']=[mutation(rng,ref) for _ in range(9)]
            fam=refs(task)+list(dict.fromkeys(t for r in group for t in r['library']))
            codes=list(dict.fromkeys(fam+sum(list(scopes.values()),[])))
            v,t,sig=scores_for(d,codes)
            assert sig[ref]==sig[baseline(task)] and abs(t[ref]-t[baseline(task)])<1e-8
            known=set(sig[u] for u in fam)
            seen_set=set()
            for a,r in enumerate(group):
                if r['mode']=='quote':
                    er.extend(int(y!=ref) for y in r['samples']);reg.extend([risk[i+a]]*DRAWS);unc.extend([r['entropy']]*DRAWS)
            for mode,bank in scopes.items():
                assert len(bank)==9
                seen=set();new=[]
                for a,c in enumerate(bank):
                    orig=sig[c] not in known and sig[c] not in seen
                    if orig:new.append(c)
                    details.append(dict(model=m,task=task,setting=j,method=mode,attempt=a,rule=c,target=ref,distinct=int(orig),validation=v[c],test=t[c],test_gain=t[c]-t[ref]))
                    seen.add(sig[c])
                winner=max([ref]+new,key=lambda u:v[u])
                out.append(dict(model=m,task=task,setting=j,method=mode,copies=sum(c==ref for c in bank),
                    deviated=sum(c!=ref for c in bank),n_new=len(new),n_good=sum(t[c]>t[ref]+1e-9 for c in new),
                    selected=winner,target=ref,fixed=t[ref],score=t[winner],gain=t[winner]-t[ref],
                    improved=int(t[winner]>t[ref]+1e-9),worse=int(t[winner]<t[ref]-1e-9)))
        extra[m]=dict(n=len(er),err=int(sum(er)),probe=auc(np.array(er),reg),entropy=auc(np.array(er),unc),
                      mean_in_quote=float(np.mean([s['n_in'] for s in z if s['mode']=='quote'])),
                      mean_in_invent=float(np.mean([s['n_in'] for s in z if s['mode']=='invent'])))
    writecsv(DATA/'followup.csv',out); writecsv(DATA/'followup_attempts.csv',details)
    summary={'errors':extra}
    for mm in [MODELS,[MODELS[0]],[MODELS[1]]]:
        for ts in [TASKS,[TASKS[0]],[TASKS[1]]]:
            key=('both' if len(mm)>1 else mm[0])+'_'+('all' if len(ts)>1 else ts[0])
            s={}
            def field(mode,col):
                v={(r['model'],r['task'],r['setting']):r[col] for r in out if r['method']==mode}
                return np.array([[[v[m,k,j] for j in range(SETTINGS)] for k in ts] for m in mm]).mean(0)
            for mode in VARIANTS:
                s[mode]={k:float(field(mode,k).sum()*len(mm)) for k in ('n_good','n_new','deviated','copies','improved','worse')}
                s[mode]['gain']=bootstrap(field(mode,'gain'))
                s[mode]['quote_minus_method']=bootstrap(field('quote','gain')-field(mode,'gain'))
                s[mode]['count_delta']=bootstrap(field('quote','n_good')-field(mode,'n_good'))
            summary[key]=s
    (DATA/'followup_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(extra,indent=2));print(json.dumps(summary['both_all'],indent=1))
if __name__=='__main__':compute()
