"""Small reproducible checks for the continuous-target experiment."""

from unittest import TestCase
import numpy as np
from load_trial import subset, shuffle_normals, demo, run
from upper_tail import target
from evaluate_load import boot_hits, rank


class TrialTests(TestCase):
    def test_nested_subsets(self):
        _, y, m, _ = demo()
        a = subset(m, y, 3, 2, 4)
        b = subset(m, y, 3, 4, 4)
        self.assertTrue(np.all(a <= b))
        self.assertFalse(b[m == 3].any())
        self.assertTrue(b[(m < 3) & (y == 0)].all())
        for month in (1, 2):
            self.assertEqual(int(y[(m == month) & b].sum()), 2)

    def test_monthly_shuffle(self):
        _, y, m, g = demo()
        for grouped in [True, False]:
            t = shuffle_normals(g, m, y, 13, grouped)
            np.testing.assert_array_equal(g[y == 1], t[y == 1])
            for mo in (1, 2, 3):
                ix = (m == mo) & (y == 0)
                np.testing.assert_array_equal(np.sort(g[ix]), np.sort(t[ix]))
                if grouped:
                    th = np.quantile(g[ix], 0.9)
                    np.testing.assert_array_equal(g[ix] >= th, t[ix] >= th)

    def test_matched_group_size(self):
        _, y, m, g = demo()
        g = np.round(g, 2)
        groups = [target(g, m, y, 6, k) for k in ["high", "low", "middle", "random"]]
        for mo in (1, 2, 3):
            ix = (m == mo) & (y == 0)
            n = (g[ix] >= np.quantile(g[ix], 0.9)).sum()
            for alt in groups:
                self.assertTrue(alt[y == 1].all())
                self.assertEqual(alt[ix].sum(), n)
        np.testing.assert_array_equal(
            groups[-1], target(shuffle_normals(g, m, y, 6), m, y, 6, "high")
        )

    def test_no_future_target_input(self):
        X, y, m, g = demo()

        def score():
            return run(
                X, y, m, g, reps=1, workers=1, levels=("4",), stratified="4", seeds=[42]
            )

        before = score()
        g[m == 3] += 100
        y[m == 3] = 1 - y[m == 3]
        after = score()
        for k in before:
            np.testing.assert_array_equal(before[k], after[k])

    def test_resampled_quota(self):
        rng = np.random.default_rng(86)
        gid = rng.integers(0, 8, 106)
        weights = rng.multinomial(8, np.ones(8) / 8, 50)
        ranks = rank(rng.integers(0, 10, (7, len(gid))))
        y = rng.random(len(gid)) < 0.24
        # Brute force enumeration, including copies at the quota boundary.
        reference = []
        for w in weights:
            ix = np.repeat(np.arange(len(gid)), w[gid])
            reference.append(
                np.mean(
                    [
                        y[ix[np.argsort(r[ix])[: (len(ix) + 19) // 20]]].sum()
                        for r in ranks
                    ]
                )
            )
        np.testing.assert_allclose(boot_hits(ranks, y, gid, weights), reference)

    def test_near_boundary_removal(self):
        from margin import retained

        _, y, m, g = demo()
        for mo in (2, 3):
            alltr = subset(m, y, mo, 4, 0)
            fixed = retained(m, y, g, mo, 4, 0, 1.42)
            random = retained(m, y, g, mo, 4, 0, 1.42, True)
            assert not (g[fixed & (y == 0)] >= 1.42).any()
            for t in np.unique(m):
                self.assertEqual((fixed & (m == t)).sum(), (random & (m == t)).sum())
            for mask in (fixed, random):
                self.assertTrue((mask <= alltr).all())
                np.testing.assert_array_equal(mask[y == 1], alltr[y == 1])
                self.assertLess(mask.sum(), alltr.sum())
