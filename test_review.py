import unittest
import numpy as np
from features import build, windows
from demo import synthetic
from review import allocate, select, evaluate, order


class ReviewTest(unittest.TestCase):
    def test_peak_excludes_cutoff(self):
        from objectives import future_peak

        loads = np.array([[4.0, 8.0, 9.0, 2.0, 1.0]])
        self.assertEqual(future_peak(loads, np.array([1]), 0, 5, hz=2)[0], 2.0)

    def test_unseen_outcomes_do_not_affect_scores(self):
        from objectives import scores

        data, _ = synthetic()
        X, y, m = [data[key] for key in ("X", "y", "month")]
        g = y + np.linspace(0, 0.1, len(y))
        a = scores(X, y, m, g, 2, 20, "q90", seeds=[42])
        g[m >= 2] = np.nan
        y[m >= 2] = 1
        b = scores(X, y, m, g, 2, 20, "q90", seeds=[42])
        np.testing.assert_array_equal(a, b)

    def test_budget_and_permutation(self):
        from objectives import capacity, training_target

        m = np.repeat([1, 2], 50)
        y = np.arange(100) % 7 == 0
        g = np.arange(100)
        p = training_target("mean", y, m, g, 17)
        np.testing.assert_array_equal(p[y], g[y])
        for month in [1, 2]:
            np.testing.assert_array_equal(np.sort(p[m == month]), g[m == month])
        np.testing.assert_array_equal(np.bincount(capacity(g, g)), [95, 2, 3])

    def test_matching_uses_median(self):
        from supplement import matched
        from features import NAMES

        x = np.zeros((6, len(NAMES)))
        x[:, NAMES.index("pitch")] = [4, 0, 1, 2, 3, 29]
        y = np.array([1, 0, 0, 0, 0, 0])
        result = matched(x, y, np.ones(6), 2 * y, np.arange(6))
        self.assertEqual(result["delta"], 2.0)

    def test_mask(self):
        x = np.random.default_rng(0).normal(size=(3, 20, 25))
        x[:, :, :2] = (194 - 10 * np.arange(20))[None, :, None]
        x[0, 0, :2] = 0
        keep, ix, v = build(x)
        self.assertEqual(keep.tolist(), [False, True, True])
        for j, cut in enumerate(ix.T):
            a = x[keep].copy()
            for row, c in zip(a, cut):
                row[c + 1 :] = np.nan
                row[c, [6, 7, 8, 10, 12, 14]] = np.nan
                row[c - 1 : c + 1, 17:] = np.nan
            np.testing.assert_array_equal(v[:, j], windows(a, cut))

    def test_capacity(self):
        p = np.arange(101)
        lag = np.ones(len(p))
        s, _ = allocate(p, p, lag, lag, 5)
        self.assertEqual(np.bincount(s).tolist(), [96, 2, 3])
        self.assertSetEqual(set(np.flatnonzero(s)), set(order(p)[:5]))
        self.assertEqual(select(p).sum(), 6)

    def test_future_month(self):
        data, lag = synthetic()
        first = evaluate(data, lag, algo="lr")
        data["X"][data["month"] == 3] = 0
        second = evaluate(data, None, algo="lr")
        for h in ["100", "50", "30", "20", "10", "two_stage"]:
            self.assertEqual(first["2"][h]["hits"], second["2"][h]["hits"])


if __name__ == "__main__":
    unittest.main()
