"""Exploratory checks added after noticing the large one-edit advantage. No model calls."""
from common import *
from rules import *
from evaluate import scores_for,bootstrap,writecsv
from quote import make_rows,VARIANTS
import collections
def run():
    cases=make_rows()
    trials=list(csv.DictReader((DATA/'followup_attempts.csv').open()))
    selected=list(csv.DictReader((DATA/'followup.csv').open()))
    grouped=collections.defaultdict(list)
    for r in trials:grouped[(r['model'],r['task'],int(r['setting']),r['method'])].append(r['rule'])
    selected={(r['model'],r['task'],int(r['setting']),r['method']):r['selected'] for r in selected}
    results=[];reps=64
    for t,task in enumerate(TASKS):
        for j in range(SETTINGS):
            d=design(task,1000+j)
            src=cases[(t*SETTINGS+j)*6:(t*SETTINGS+j+1)*6]
            fam=refs(task)+[f for r in src for f in r['library']]
            ref=src[0]['target']
            x=instance(d,3,1024)
            for mi,m in enumerate(MODELS):
                rng=np.random.default_rng(d['rid']*40+mi+7166)
                banks={a:grouped[m,task,j,a] for a in VARIANTS}
                def matched(v):
                    return ''.join(x if x==y else rng.choice(list((OPS if i%2 else FEATURES).replace(x,''))) for i,(x,y) in enumerate(zip(ref,v)))
                controls=[[matched(u) for u in banks['quote']] for _ in range(reps)]
                all_real=list(dict.fromkeys(fam+sum(list(banks.values()),[])))
                codes=list(dict.fromkeys(all_real+sum(controls,[])))
                val,test,sig=scores_for(d,codes)
                def rescore(batch):
                    y=np.stack([formula(c,x) for c in batch])
                    order=np.argsort(-np.round(y,9),axis=2,kind='stable')
                    score2=score(d,order,x).mean(1)
                    return dict(zip(batch,score2))
                fresh=rescore(all_real)
                known={sig[f] for f in fam}
                def assess(bank):
                    variants={}
                    for c in bank:
                        if sig[c] not in known:variants.setdefault(sig[c],c)
                    win=max([ref]+list(variants.values()),key=lambda c:val[c])
                    return win,list(variants.values())
                sel=[assess(b) for b in controls]
                fresh.update(rescore(list(dict.fromkeys(z[0] for z in sel))))
                sub=dict(model=m,task=task,setting=j)
                sub['matched']=float(np.mean([test[z[0]]-test[ref] for z in sel]))
                sub['matched_fresh']=float(np.mean([fresh[z[0]]-fresh[ref] for z in sel]))
                sub['matched_useful']=float(np.mean([sum(test[u]>test[ref]+1e-9 for u in a) for _,a in sel]))
                for key in VARIANTS:
                    win,distinct=assess(banks[key])
                    assert win==selected[m,task,j,key]
                    sub[key]=test[win]-test[ref]
                    sub[key+'_fresh']=fresh[win]-fresh[ref]
                    sub[key+'_useful']=sum(test[u]>test[ref]+1e-9 for u in distinct)
                    sub[key+'_useful_fresh']=sum(fresh[u]>fresh[ref]+1e-9 for u in distinct)
                    sub[key+'_both']=sum(test[u]>test[ref]+1e-9 and fresh[u]>fresh[ref]+1e-9 for u in distinct)
                results.append(sub)
        print(task,'complete',flush=True)
    writecsv(DATA/'robustness.csv',results)
    A=lambda f:np.array([r[f] for r in results]).reshape(len(TASKS),SETTINGS,len(MODELS)).mean(2)
    s={'null_draws':reps,'fresh_n':1024,'comparisons':{},'averages':{}}
    for f in list(results[0])[3:]:s['averages'][f]=float(np.mean([r[f] for r in results]))
    for key in ['matched','edit','invent','uniform']:
        for suffix in ('','_fresh','_useful'):
            s['comparisons']['quote_minus_'+key+suffix]=bootstrap(A('quote'+suffix)-A(key+suffix))
    (DATA/'robustness_summary.json').write_text(json.dumps(s,indent=2))
    print(json.dumps(s,indent=1))
if __name__=='__main__':run()
