import tempfile
from pathlib import Path
import unittest

import numpy as np

from study.core import common, rules
from study.utility_data import N, catalogues, controls, choices, setting
from study.utility_model import Model, fit, forecasts
from study.utility_stats import boot_auc, metrics
from study.utility_hints import labels, allocate
from study.utility_search import winner, policy, METHODS


class ModelTests(unittest.TestCase):
    def test_repeat_trials_and_zero_rows(self):
        x = np.array([[1.,2.],[-1.,1.],[2.,-.2],[200.,300.]])
        k,n = np.array([2,1,0,0]),np.array([4,3,6,0])
        m = fit(x,k,n)
        single = np.concatenate([np.arange(b)<a for a,b in zip(k,n)])
        repeated = fit(np.repeat(x,n,axis=0),single,np.ones(n.sum()))
        np.testing.assert_allclose(m.predict(x),repeated.predict(x),atol=1e-8)
        self.assertAlmostEqual(n @ m.predict(x), k.sum(), places=6)
        with tempfile.TemporaryDirectory() as out:
            path = Path(out)/"probe.npy"
            m.dump(path)
            np.testing.assert_array_equal(m.predict(x),Model.load(path).predict(x))

    def test_test_outcomes_cannot_influence_fits(self):
        rng = np.random.default_rng(9901)
        x = rng.normal(size=(80,100))
        cheap = x[:,:4]
        groups = np.tile([0,1],40)
        train = np.arange(80)<48
        err = rng.binomial(6,.6,len(x))
        k = rng.binomial(err,.15)
        def run():
            return forecasts(x, cheap, groups,train,k,err,np.full(80,6),None,100)
        before = run()
        k[~train],err[~train] = 6,6
        for m,a in run().items():
            np.testing.assert_array_equal(before[m],a)
        # Changing test features does not change the trained predictions elsewhere.
        x[~train] = 1e5
        for m,a in run().items():
            np.testing.assert_array_equal(before[m][train],a[train])

    def test_constant_prior_and_rejected_counts(self):
        x = np.eye(10)
        a = fit(x,np.zeros(10),np.ones(10))
        self.assertTrue(np.all(a.predict(x)==a.predict(x)[0]))
        with self.assertRaises(ValueError):
            fit(x,np.ones(10),np.zeros(10))

    def test_auc_ties_and_block_weights(self):
        k,n = np.array([2,0,2,1]),np.array([2,2,3,4])
        score,block = np.array([.5,.5,.1,.8]),np.array([0,0,1,1])
        aucs = boot_auc(k,n,score,block,np.array([[1,1],[2,0],[0,2],[3,2]]))
        for i,weight in enumerate(([1,1],[2,0],[0,2],[3,2])):
            w = np.array(weight)[block]
            good,bad = np.repeat(score,k*w),np.repeat(score,(n-k)*w)
            diff = good[:,None] - bad[None,:]
            brute = ((diff>0)+.5*(diff==0)).mean()
            self.assertAlmostEqual(aucs[i],brute)
            self.assertAlmostEqual(metrics(k*w,n*w,score)["auroc"],brute)
        self.assertIsNone(metrics(k,k,score)["auroc"])
        self.assertAlmostEqual(metrics(k,n,score*0)["ap"],k.sum()/n.sum())

    def test_independent_prompts(self):
        rid,seen = set(),set()
        for task in rules.TASKS:
            for j in range(N):
                rid.add(setting(task,j)["rid"])
                rows = list(catalogues(task,j))
                self.assertEqual(sorted(r["library"].index(r["target"]) for r in rows[::2]),[0,1,2])
                seen.update(r["text"] for r in rows)
        self.assertEqual(len(rid),2*N)
        self.assertEqual(len(seen),12*N)

    def test_validation_ties_and_known_rules(self):
        val = dict(A=42,B=42,C=90,D=43)
        novel = dict(A=False,B=True,C=False,D=True)
        self.assertEqual(winner("A",["B","C"],val,novel),"A")
        self.assertEqual(winner("A",["A","B","C","D"],val,novel),"D")

    def test_cross_prompt_pairs_and_choice(self):
        rows = [dict(model="fake", group="pack",block=0,rid=0,catalog=i,
                     positive=1 if i==0 else 0,harmful=i+1,reward=-i,invent=1,edit=0,
                     **{m:float(2-i) for m in METHODS}) for i in range(3)]
        choices_, pairs = policy(rows)
        self.assertEqual(pairs[0]["comparisons"],5)
        self.assertEqual(pairs[0]["useful"],5)
        self.assertEqual(choices_[0]["uniform"],-1.)
        self.assertEqual(choices_[0]["useful"],0.)

    def test_qa_source_controls(self):
        rows = [dict(split=s,rel=g,aliases=[f"{s} {g} {j}"]) for s in ("train","test")
                for g in ("a","b") for j in range(9)]
        ids = controls(rows)
        self.assertEqual(len(set(ids)),len(rows))
        for i,(options,truth) in enumerate(choices(rows)):
            r = rows[i]
            self.assertNotEqual(i,ids[i])
            for key in ("rel","split"):
                self.assertEqual(r[key],rows[ids[i]][key])
            self.assertEqual(len(set(options)),4)
            self.assertEqual(options[truth],r["aliases"][0])
            self.assertTrue(all(o.startswith(r["split"]+" "+r["rel"]) for o in options))

    def test_only_errors_can_be_useful(self):
        info = dict(id=1,entity="x",rel="sport",split="test")
        picks = dict(none=0,qwen7=1,smol=0,qwen7_shuffle=0,smol_shuffle=1)
        obs = dict(**info, key=1, picks=picks, logits={m:np.eye(4)[i] for m,i in picks.items()})
        for err in (0,1):
            self.assertEqual(labels(dict(**info,error=err),obs,"qwen7")["positive"],err)
        obs["key"]=0
        self.assertEqual(labels(dict(**info,error=1),obs,"qwen7")["harmful"],1)

    def test_budget_allocation_blind_to_errors(self):
        rows = [dict(group=g, score=i) for g in common.REL for i in range(100)]
        picked = allocate(rows,"score").reshape(6,100)
        self.assertTrue(picked[:,75:].all())
        self.assertFalse(picked[:,:75].any())
