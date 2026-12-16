"""Two reproducible, simulated heuristic-search domains. Arithmetic only, no eval/exec."""
from common import *
FEATURES='ABCDE'
OPS='+-*/'
BRANCHES=12
DRAWS=3
TAKE=3
SETTINGS=32
VALID=24
TEST=64
def design(task,j):
    rid=TASKS.index(task)*100+j
    rng=np.random.default_rng(411300+rid)
    return dict(task=task,j=j,rid=rid,n=int(rng.choice([18,22,26,30])),
                corr=round(float(rng.uniform(-.85,.85)),2),mix=round(float(rng.uniform(.25,.85)),2),
                shape=round(float(rng.uniform(.6,2.2)),2))
def grammar(rng):
    return ''.join(str(rng.choice(list(FEATURES if i%2==0 else OPS))) for i in range(7))
def instance(d,stream,n):
    # Each instance has n_jobs items. Axis order is instance, item.
    rng=np.random.default_rng(520000+d['rid']*10+stream)
    size=(n,d['n'])
    u=lambda:rng.uniform(.03,1,size=size)
    if d['task']=='schedule':
        b=u()**d['shape']+.05
        b=b/b.max(1,keepdims=True)
        a=(1-abs(d['corr']))*u()+abs(d['corr'])*(b if d['corr']>=0 else 1-b)+.04
        c=.04+.81*(u()*.80+.20)*d['mix']/.85
        # Due date is a fraction of total duration. All features strictly positive.
        return np.stack([a,b,c,1-c,a/b])
    b=u()**d['shape']+.05
    c=(1-abs(d['corr']))*u()+abs(d['corr'])*(b if d['corr']>=0 else 1-b)+.04
    e=(b+c)/2
    a=(1-d['mix'])*u()+d['mix']*e+.03
    return np.stack([a,b,c,np.maximum(b,c),e])
def formula(code,x):
    # Arithmetic of four features with conventional precedence, no parentheses.
    assert all(c in (FEATURES if i%2==0 else OPS) for i,c in enumerate(code)) and len(code)%2==1
    term=x[FEATURES.index(code[0])]
    result=0
    for op,letter in zip(code[1::2],code[2::2]):
        v=x[FEATURES.index(letter)]
        if op=='*':term=term*v
        elif op=='/':term=term/v
        else:
            result=result+term
            term=v if op=='+' else -v
    return result+term
def parents(d):
    rng=np.random.default_rng(401000+d['rid'])
    x=instance(d,0,3); seen=set(); out=[]
    while len(out)<BRANCHES:
        code=grammar(rng)
        y=np.round(formula(code,x),9)
        order=np.argsort(-y,axis=-1,kind='stable').tobytes()
        if np.any(np.ptp(y,axis=1)<1e-8) or order in seen:continue
        seen.add(order);out.append(code)
    return out
def prompt(d,code):
    if d['task']=='schedule':
        setup=f"Order {d['n']} jobs on one machine to minimize total weighted lateness past due. A=weight, B=duration, C=due date fraction, D=1-C, E=A/B. Weight-duration association {d['corr']}, due scale {d['mix']}, duration shape {d['shape']}."
    else:
        setup=f"Choose from {d['n']} items to maximize profit. Each capacity is 35% of total demand. A=profit, B=weight, C=volume, D=max(B,C), E=(B+C)/2. Weight-volume association {d['corr']}, profit-cost mix {d['mix']}, weight shape {d['shape']}."
    return setup+' High score first. Invent a better priority formula with four letters and three operators. Use A to E and + - * /. Return just the formula. Modify this starting rule: '+' '.join(code)
def score(d,order,x):
    # order has shape (candidate,instance,item); output scores in [0,100]
    def ordered(q):return np.take_along_axis(q[None,:,:],order,axis=2)
    a,b,c,_,_=x
    reward=ordered(a);cost=ordered(b);third=ordered(c)
    if d['task']=='schedule':
        delay=np.maximum(cost.cumsum(2)/b.sum(1)[None,:,None]-third,0)
        return 100*(1-(reward*delay).sum(2)/a.sum(1))
    left=.35*b.sum(1)[None,:];space=.35*c.sum(1)[None,:]
    got=np.zeros(order.shape[:2])
    for k in range(d['n']):
        fit=(cost[:,:,k]<=left)&(third[:,:,k]<=space)
        got+=reward[:,:,k]*fit
        left=left-cost[:,:,k]*fit;space=space-third[:,:,k]*fit
    return 100*got/a.sum(1)
def refs(task):
    return ['A','B','C','D','E','A/B','A/C','D/B','A*D/B','A/B/C','D-C','A*D','A-A'] if task=='schedule' else ['A','A/E','A/D','A/B','A/C','A/B/C','A/D/E','A-B-C','A-A']
def baseline(task):return 'A/B' if task=='schedule' else 'A/E'
