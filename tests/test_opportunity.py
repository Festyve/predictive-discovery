import unittest

import numpy as np

from study.opportunity import feature_fit, values


class LeakageTests(unittest.TestCase):
    def test_future_labels_never_enter_training(self):
        rng = np.random.default_rng(312)
        train = np.array([True, True, False, False])
        x = rng.normal(size=(4, 12, 9))
        y = rng.normal(size=(4, 12))
        pred = feature_fit(x, y, train)
        y[~train] = np.nan
        np.testing.assert_allclose(pred, feature_fit(x, y, train))
        np.testing.assert_allclose(pred.mean(1), 0, atol=1e-10)

    def test_test_scores_never_enter_target(self):
        rng = np.random.default_rng(313)
        v, t = rng.normal(size=(2, 36))
        label, selected, _ = values(v, t)
        new, opposite, _ = values(v, -t)
        np.testing.assert_allclose(label, new)
        np.testing.assert_allclose(selected, -opposite)
        self.assertAlmostEqual(label.sum(), 0)
