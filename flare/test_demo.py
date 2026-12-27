import unittest
from copy import deepcopy

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

import demo


class TutorialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)
        cls.d = demo.synthetic(groups=18, size=8)
        cls.tr = cls.d.train
        cls.raw = demo.align(cls.d)
        cls.X = demo.normalize(cls.raw, cls.tr)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_three_grids(self):
        for rule in demo.RULES:
            x = demo.align(self.d, rule)
            self.assertEqual(x.shape, (len(self.tr), 21, 4))
            self.assertTrue(np.isfinite(x).all())
            self.assertTrue((x[:, :, 3] >= 0).all())

    def test_reject_incomplete_coordinate(self):
        data = deepcopy(self.d)
        data.coordinate[0] = 2
        with self.assertRaises(ValueError):
            demo.align(data, "height")

    def test_trim_before_sampling(self):
        data = deepcopy(self.d)
        for channel, rate in zip(data.channels, demo.RATES):
            channel[:, -2*rate:] += 7
        np.testing.assert_allclose(demo.align(data, trim=2), demo.align(self.d, trim=2))
        self.assertFalse(np.allclose(demo.align(data), self.raw))

    def test_training_only(self):
        other = self.raw.copy()
        other[~self.tr] += 50
        Z = demo.normalize(other, self.tr)
        np.testing.assert_allclose(Z[self.tr], self.X[self.tr])
        for method in demo.METHODS:
            f = demo.represent(self.X, self.tr, method)
            alt = demo.represent(Z, self.tr, method)
            np.testing.assert_allclose(f[self.tr], alt[self.tr], atol=1e-9)

    def test_response_not_in_curves(self):
        other = deepcopy(self.d)
        other.outcome *= -1000
        np.testing.assert_allclose(demo.align(other), self.raw)

    def test_projection_invariant_to_center_numbering(self):
        F = demo.represent(self.X, self.tr, "FPCA")
        model = KMeans(2, n_init=5, random_state=4).fit(F[self.tr])
        a, s = demo.signed_score(self.X, F, self.tr, model)
        self.assertTrue(np.array_equal(a, s > 0))
        self.assertAlmostEqual(s[self.tr].std(), 1.)
        self.assertLess(self.X[self.tr & (a==1), 10, 0].mean(),
                        self.X[self.tr & (a==0), 10, 0].mean())
        model.cluster_centers_ = model.cluster_centers_[::-1].copy()
        b, t = demo.signed_score(self.X, F, self.tr, model)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(s, t)

    def test_constant_function_integral(self):
        coef = np.ones(len(demo.GRID)) @ demo.fp_matrix()
        self.assertAlmostEqual(coef @ coef, 1., places=9)

    def test_group_resampling(self):
        days = np.array([2, 2, 2, 4, 6, 6])
        loss = np.array([2., -2., -3., -8., 2., 1.])
        samples = np.random.default_rng(411).multinomial(3, np.ones(3) / 3, size=150)
        grouped = [loss[days == g] for g in np.unique(days)]
        means = [np.concatenate([np.tile(v, k) for v, k in zip(grouped, row)]).mean()
                 for row in samples]
        np.testing.assert_allclose(demo.paired(days, loss, 150), np.percentile(means, [2.5, 97.5]))
        np.testing.assert_allclose(demo.paired(days, -loss), -demo.paired(days, loss)[::-1])

    def test_held_out_response_does_not_change_fit(self):
        base = demo.columns(self.d.entry, self.tr)
        extra = {"curve": demo.columns(self.raw, self.tr)}
        y = self.d.outcome.copy()
        first = demo.errors(base, extra, y, self.tr)["curve"]
        y[~self.tr] += 12.
        second = demo.errors(base, extra, y, self.tr)["curve"]
        np.testing.assert_allclose(second - first, 12.)

    def test_density_handles_noise(self):
        seq = list(demo.density(demo.represent(self.X, self.tr, "FPCA")))
        self.assertEqual(len(seq), 3)
        self.assertTrue(all(k >= 0 and 0 <= share <= 1 for _, _, k, share in seq))


if __name__ == "__main__":
    unittest.main()
