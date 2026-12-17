import unittest
from pathlib import Path

import numpy as np

from study.core import common
from study.stress_analysis import draws, WIDTH
from study.stress_design import CODES,N,TASKS,TRAIN,design,instances,source,value
from study.stress_fit import choose, distribution, law, pair_concordance, predict
from study.stress_hints import recenter
from study.stress_switch import cross_switch
from study.stress_menu import scores, select
from study.stress_design import prompt


class StressTest(unittest.TestCase):
    def test_space_and_splits(self):
        self.assertEqual(len(CODES),len(set(CODES)))
        self.assertEqual(len(CODES),100)
        self.assertEqual(len({design(t,j)["rid"] for t in TASKS for j in range(N)}),4*N)
        for task in TASKS:
            for j in (0,1,64,65):
                d,ids,dev=source(task,j)
                self.assertEqual(len(set(ids)),3)
                self.assertEqual(dev.shape,(100,))
                self.assertLessEqual(dev.max(),100+1e-8)
                self.assertGreaterEqual(dev.min(),0.)

    def test_score_both_graph_problems_with_sets(self):
        rng=np.random.default_rng(132)
        for task in ("coverage","independent"):
            for j in (0,88):
                d=design(task,j)
                x,extra=instances(d,2,9)
                mask,w=extra
                order=np.stack([[rng.permutation(d["n"]) for i in range(9)] for _ in range(5)])
                y=value(d,order,x,extra)
                for b in range(5):
                    for i in range(9):
                        chosen=set()
                        total=0.
                        for step,node in enumerate(order[b,i]):
                            if task=="coverage":
                                if step>=d["n"]//4:
                                    break
                                chosen.update(np.flatnonzero(mask[i,node]))
                            elif not any(mask[i,node,k] for k in chosen):
                                chosen.add(node)
                        total=sum(w[i,k] for k in chosen)
                        self.assertAlmostEqual(y[b,i],100*total/sum(w[i]),places=9)

    def test_law_and_legal_tokens(self):
        raw = [np.zeros(s) for s in (5,(5,4),(5,4,5))]
        p,h=law(dict(logits=raw))
        np.testing.assert_allclose(p,.01)
        self.assertAlmostEqual(h,np.log(5))
        raw[0][2]=50
        raw[1][2,1]=50
        raw[2][2,1,3]=50
        p,h=law(dict(logits=raw))
        self.assertEqual(CODES[np.argmax(p)],"C-D")
        self.assertAlmostEqual(p.sum(),1.)
        d=distribution(p,int(np.argmax(p)),np.zeros(100,bool),np.zeros(100))
        self.assertGreater(d["errors"],0)
        self.assertEqual(d["conditional"],0.)

    def test_logistic_weights_training_only(self):
        rng=np.random.default_rng(702)
        task=np.repeat(np.arange(4),16)
        tier=np.tile([0,1],32)
        mask=np.arange(64)%16<8
        x,z=rng.normal(size=(64,80)),rng.normal(size=(64,6))
        e=rng.random(64)
        k=e*rng.random(64)
        def run():
            return predict(x,z,task,tier,mask,e,k,None)
        original=run()
        e[~mask]=.001
        k[~mask]=.001
        for key,val in run().items():
            np.testing.assert_array_equal(original[key],val)
        self.assertEqual(len(set(original["task"])),4)
        self.assertEqual(len(set(original["tier"])),8)

    def test_matched_probability_and_ceiling(self):
        a=dict(errors=.8,positive=.5,score=.2,payoff=.1)
        b=dict(errors=.1,positive=.02,score=.1,payoff=.6)
        wins,den=pair_concordance([a,b],"score")
        self.assertAlmostEqual(wins,.5*.08)
        self.assertAlmostEqual(den,.5*.08+.02*.3)
        self.assertAlmostEqual(choose([a,b],"score","payoff"),.1)
        b["score"]=.2
        self.assertAlmostEqual(choose([a,b],"score","payoff"),.35)
        self.assertAlmostEqual(pair_concordance([a,b],"score")[0],den/2)
        self.assertAlmostEqual(max(a["payoff"],b["payoff"])-.35,abs(a["payoff"]-b["payoff"])/2)

    def test_paired_bootstrap_has_fixed_design(self):
        boot=draws(61)
        self.assertEqual(boot.shape,(62,len(TASKS)*WIDTH))
        self.assertTrue((boot[0]==1).all())
        for sl in boot.reshape(62,len(TASKS),WIDTH).transpose(1,0,2):
            for j in (0,1):
                self.assertTrue((sl[:,j::2].sum(1)==WIDTH//2).all())

    def test_bias_correction_key_blind(self):
        rng=np.random.default_rng(105)
        rows=[dict(rel=g,key=i%4,logits={"none":rng.normal(size=4),"arm":rng.normal(size=4)})
              for g in common.REL for i in range(6)]
        corrected=recenter(rows)
        for r in rows:
            r["key"]=3
        other=recenter(rows)
        self.assertEqual([r["logits"] for r in corrected],[r["logits"] for r in other])
        for j in (0,1):
            mu=np.mean([r["logits"]["none"] for r in rows[1-j::2]],0)
            for r,c in zip(rows[j::2],corrected[j::2]):
                np.testing.assert_allclose(c["logits"]["arm"],r["logits"]["arm"]-mu)

    def test_switch_separates_group_and_fold(self):
        outcome=np.array([1.,2.,-1.,-4.,-1.,-2.,3.,4.])
        fold=np.tile([0,0,1,1],2)
        group=np.repeat([0,1],4)
        frozen=cross_switch(outcome,group,fold)
        self.assertEqual(frozen.tolist(),[False,False,True,True,True,True,False,False])
        for i in range(len(frozen)):
            altered=outcome.copy()
            altered[i]*=-100.
            self.assertEqual(frozen[i],cross_switch(altered,group,fold)[i])

    def test_new_menu_choice_does_not_see_repeat(self):
        a=np.array([[.1,.2],[.5,.7],[.1,1.]])
        b=np.array([[.3,.1],[.5,.9],[.2,.4]])
        np.testing.assert_allclose(select(a,b),[[.3,.1],[.5,.7],[.2,.4]])
        menu=scores(a,b,a,a,a)
        np.testing.assert_allclose(menu["add_both_to_direct_pair"],select(a,b)-a)
        self.assertEqual(prompt("coverage",TRAIN,"last").replace(
            "Copy rule 3 exactly as recorded.","Invent a better rule than rule 3."),
            prompt("coverage",TRAIN,"reverse"))
