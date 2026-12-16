"""Validate the saved study independently of the vectorized scorer and search policy code."""
from rules import *
from ground import inventory
import collections,ast,operator,statistics,argparse
def table(name):
    with (DATA/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def val(expr,record):
    if isinstance(expr,ast.Name):return record[expr.id]
    assert isinstance(expr,ast.BinOp)
    return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}[type(expr.op)](val(expr.left,record),val(expr.right,record))
def slow(d,code,x):
    tree=ast.parse(code,mode='eval').body
    scores=[]
    for case in x.transpose(1,2,0):
        records=[dict(zip('ABCDE',map(float,job))) for job in case]
        ordered=sorted(records,key=lambda job:-round(val(tree,job),9))
        reward=sum(r['A'] for r in records)
        total=sum(r['B'] for r in records)
        if d['task']=='schedule':
            now=0;cost=0
            for r in ordered:
                now+=r['B']
                cost+=r['A']*max(0,now-r['C']*total)
            scores.append(100*(1-cost/total/reward))
        else:
            weight=.35*total;volume=.35*sum(r['C'] for r in records)
            value=0
            for r in ordered:
                if r['B']<=weight and r['C']<=volume:
                    weight-=r['B'];volume-=r['C'];value+=r['A']
            scores.append(100*value/reward)
    return statistics.mean(scores)
def audit(models=None):
    k=lambda r:(r['model'],r['task'],int(r['setting']))
    qa_recalc=qa_rows(models/'pop'/'test.tsv') if models is not None else None
    prob={}
    for m in MODELS:
        q=read_jsonl(DATA/f'{m}_qa.jsonl')
        assert len(q)==len(set(r['entity'] for r in q))==1800
        if qa_recalc:
            for a,b in zip(q,qa_recalc):
                assert a['id']==b['id'] and a['error']==classify(a['answer'],b['aliases'])
        gr=read_jsonl(DATA/f'{m}_ground.jsonl')
        assert len(gr)==1152
        for r in gr:
            _,meta=inventory(r['id'])
            assert r['key']==meta['key'] and r['error']==(r['answer'] not in ('U',r['key']))
        for kind in ['qa','ground']:
            yq=table(m+'_'+kind+'_scores')
            t=[z for z in yq if z['split']=='test']
            left=[float(z['probe']) for z in t if int(z['error'])];right=[float(z['probe']) for z in t if not int(z['error'])]
            score=sum(float(aa>bb)+.5*float(aa==bb) for aa in left for bb in right)/(len(left)*len(right))
            assert abs(score-json.loads((DATA/(kind+'_summary.json')).read_text())[m]['all']['probe'])<1e-9
        sd=statistics.mean(statistics.pstdev([float(z['risk']) for z in tabledata]) for _,tabledata in itertools.groupby([r for r in table('branches') if r['model']==m],k))
        rawsd=json.loads((DATA/'qa_summary.json').read_text())[m]['heldout_score_sd']
        prob[m]={'mean_branch_sd':sd,'heldout_qa_sd':rawsd,'ratio':sd/rawsd}
    C=collections.defaultdict(list);R=collections.defaultdict(list)
    for row in table('candidates'):
        if row['bank']=='standard':C[k(row)].append(row)
    for row in table('branches'):R[k(row)].append(row)
    policies={(k(e),e['method']):float(e['quality']) for e in table('policies')}
    assert len(C)==len(R)==128
    effects={};checks=0
    for key,rows in C.items():
        m,task,j=key
        d=design(task,j)
        assert len(rows)==36
        # Standalone scalar evaluation on one independently chosen rule per block.
        pick=rows[(17*j+TASKS.index(task)+5*MODELS.index(m))%36]
        for seg,size,field in [(1,VALID,'validation'),(2,TEST,'test')]:
            chk=slow(d,pick['formula'],instance(d,seg,size));checks+=1
            assert abs(chk-float(pick[field]))<1e-7,(pick,chk)
        def test(ids):
            best=max((row for row in rows if int(row['branch']) in ids),key=lambda r:float(r['validation']))
            return float(best['test'])
        high=test([int(r['branch']) for r in sorted(R[key],key=lambda r:-float(r['risk']))[:3]])
        chance=statistics.mean(test(ss) for ss in itertools.combinations(range(12),3))
        assert abs(high-policies[key,'high'])<1e-9 and abs(chance-policies[key,'random'])<1e-9
        effects[key]=high-chance
    delta=statistics.mean(effects.values())
    assert abs(delta-json.loads((DATA/'search_summary.json').read_text())['both_all']['delta']['high']['mean'])<1e-10
    if (DATA/'followup.csv').exists():
        a=table('followup_attempts')
        assert len(a)==2*64*4*9
        for row in a[::97]:
            d=design(row['task'],int(row['setting'])+1000)
            s=slow(d,row['rule'],instance(d,2,TEST));checks+=1
            assert abs(s-float(row['test']))<1e-7
        source=collections.defaultdict(list)
        for r in a:
            if int(r['distinct']):source[(k(r),r['method'])].append(r)
        for row in table('followup'):
            pool=source[k(row),row['method']]
            assert len(pool)==int(row['n_new'])
            ref=row['target'];d=design(row['task'],int(row['setting'])+1000)
            refv=slow(d,ref,instance(d,1,VALID))
            best=max([(ref,refv)]+[(r['rule'],float(r['validation'])) for r in pool],key=lambda x:x[1])
            assert row['selected']==best[0],(row,best)
    print('PASS. Paired blocks:',len(C),'independent mean difference:',delta,'scalar formula checks:',checks)
    print('Dispersion across branch scores relative to held-out QA scores:',prob)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--models',type=Path);opts=a.parse_args()
    audit(opts.models)
