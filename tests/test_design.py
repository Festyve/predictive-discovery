"""Model-free regression and falsification tests. Run with unittest discovery."""
import itertools
import unittest

import numpy as np

from study.core import common, evaluate, probes, rules
from study.design import LIBRARY, case, neighbors, prompts, qualities
from study.edits import summarize_prompt
from study.headroom import bounds
from study.probability import (POSITIONS, distribution, heldout_gain, indices,
                               log_probabilities, matched)


class ProbabilityTests(unittest.TestCase):
    def test_all_single_edits(self):
        for code in itertools.chain.from_iterable(LIBRARY.values()):
            seq = neighbors(code)
            self.assertEqual(len(seq), 26)
            self.assertEqual(len(set(seq)), 26)
            self.assertEqual(seq[0], code)
            for other, pos in zip(seq[1:], POSITIONS):
                self.assertEqual([i for i, (x, y) in enumerate(zip(code, other)) if x != y], [pos])
        for bad in ("", "A+B", "A-B?C*D", "A+B+C+D+E"):
            with self.assertRaises(ValueError):
                neighbors(bad)

    def test_uniform_joint_probabilities(self):
        steps = [np.zeros((26, 4 if k % 2 else 5)) for k in range(7)]
        logs = log_probabilities("A/B+C-C", steps)
        p0, p1, many, cond = distribution(logs)
        self.assertAlmostEqual(p0, 1 / 40000)
        self.assertAlmostEqual(p1, 25 / 40000)
        self.assertAlmostEqual(many, 1 - 26 / 40000)
        np.testing.assert_allclose(matched(cond), cond)

    def test_biased_copy_law(self):
        ids = indices("A/B+C-C")
        steps = []
        for k in range(7):
            n = 4 if k % 2 else 5
            p = np.full((26, n), .10 / (n - 1))
            p[:, ids[0, k]] = .90
            steps.append(np.log(p))
        p0, p1, _, cond = distribution(log_probabilities("A/B+C-C", steps))
        self.assertAlmostEqual(p0, .9 ** 7)
        self.assertAlmostEqual(p1, 7 * .1 * .9 ** 6)
        np.testing.assert_allclose(np.bincount(POSITIONS, cond), np.ones(7)/7)

    def test_invalid_probability_data(self):
        for logs in (np.zeros(26), np.full(26, np.nan), np.full(25, -10)):
            with self.assertRaises(ValueError):
                distribution(logs)
        with self.assertRaises(ValueError):
            matched(np.full(25, .05))

    def test_position_preservation_and_bounds(self):
        rng = np.random.default_rng(2)
        for _ in range(32):
            p = rng.dirichlet(np.ones(25))
            q = matched(p)
            np.testing.assert_allclose(np.bincount(POSITIONS, p), np.bincount(POSITIONS, q))
            v, t = rng.normal(size=(2, 26))
            delta = (p - q) @ heldout_gain(v, t)
            b = bounds(v, t)
            self.assertLessEqual(delta, b["replacement_upper"] + 1e-12)
            self.assertGreaterEqual(delta, b["replacement_lower"] - 1e-12)

    def test_tight_bound(self):
        v = np.array([0.] + [1.] * 25)
        t = np.linspace(-2., 5., 26)
        support = np.eye(25)
        contrasts = [(p - matched(p)) @ heldout_gain(v, t) for p in support]
        self.assertAlmostEqual(max(contrasts), bounds(v, t)["replacement_upper"])


class DesignTests(unittest.TestCase):
    def test_subjects_and_domains_disjoint(self):
        for name in common.MODELS:
            q = common.read_jsonl(common.DATA / (name + "_qa.jsonl"))
            train = {r["entity"] for r in q if r["split"] == "train"}
            test = {r["entity"] for r in q if r["split"] == "test"}
            self.assertEqual((len(train), len(test), len(train & test)), (1200, 600, 0))
        ids = [rules.design(task, j + offset)["rid"] for offset in (0, 1000, 2000)
               for j in range(32) for task in rules.TASKS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_catalogue_and_incumbent(self):
        for task in rules.TASKS:
            for j in (0, 13, 31):
                d, ref, _ = case(task, j)
                scores = qualities(d, LIBRARY[task], 4, 128)
                self.assertEqual(ref, LIBRARY[task][int(scores.argmax())])
                rows = list(prompts(task, j))
                self.assertEqual(len(rows), 6)
                for a, b in zip(rows[::2], rows[1::2]):
                    self.assertEqual(a["library"], b["library"])
                    self.assertEqual(a["library"][a["position"]], ref)
                    self.assertEqual(len(set(a["library"])), 3)

    def test_validation_only_gate(self):
        val = np.array([3, 3, 4, 2] + [3] * 22)
        t = np.array([2, 30, 1, 70] + [2] * 22)
        np.testing.assert_array_equal(heldout_gain(val, t), [0, -1, 0] + [0] * 22)
        self.assertEqual(bounds(val, t)["oracle_with_fallback"], 0.)

    def test_paired_summaries(self):
        rng = np.random.default_rng(11)
        path = rng.dirichlet(np.ones(26)) * .9
        row = dict(logp=np.log(path), library=["A+B+C+D"], entropy=.37)
        scores = rng.uniform(0, 100, (3, 26))
        s = summarize_prompt(row, row, .2, neighbors(row["library"][0]), *scores)
        self.assertAlmostEqual(s["location"] + s["replacement"], s["total"])
        self.assertAlmostEqual(s["fresh_location"] + s["fresh_replacement"], s["fresh_total"])
        self.assertEqual(s["vs_deliberate"], 0.)
        self.assertAlmostEqual(s["unconditioned_single"], s["prob_one"] * s["copy"])

    def test_original_random_comparison(self):
        self.assertEqual(len(evaluate.CHOOSE), 220)
        self.assertEqual(evaluate.CAND.shape, (220, 9))
        self.assertAlmostEqual(probes.auc([0, 1], [.5, .5]), .5)
        self.assertAlmostEqual(probes.auc([0, 1], [.1, .9]), 1.)
        x = evaluate.bootstrap(np.ones((2, 32)))
        self.assertEqual([x["mean"], x["lo"], x["hi"]], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
