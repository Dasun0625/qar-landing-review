"""No network, private records or saved models required."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from wind_study import paired, score, contrast, residual_corr, timing_sensitivity
from wind_inputs import (
    extract_window,
    synthetic,
    weather,
    pair_windows,
    COLUMNS,
    LAGS,
    read_matrix,
)
import numpy as np
import pandas as pd


class WindTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flights, cls.w = synthetic()
        cls.d = pair_windows(cls.flights, cls.w)
        cls.train = cls.d[cls.d.month < 3]
        cls.test = cls.d[cls.d.month == 3]

    def test_last_cluster_and_nonoverlapping_windows(self):
        t = pd.date_range("2000-01-01", periods=151, freq="s")
        mode = np.full(151, "AIR", dtype="<U6")
        mode[[3, 131, 133]] = "GROUND"
        x = np.full(151, np.nan)
        x[::4] = 3
        x[116:128:4] = 7
        a = extract_window(t, x, mode)
        self.assertEqual(a["ts"], t[131].tz_localize("UTC"))
        self.assertEqual(a["w5"], 7)
        self.assertEqual(a["w20"], 3)
        x[120] = np.nan
        self.assertIsNone(extract_window(t, x, mode))

    def test_time_gap(self):
        t = list(pd.date_range("2000-01-01", periods=132, freq="s"))
        t[15] = t[14]
        x = np.full(132, np.nan)
        x[::4] = 8
        self.assertIsNone(extract_window(t, x, ["AIR"] * 131 + ["GROUND"]))

    def test_metar_wind(self):
        r = pd.DataFrame(
            dict(
                station=["XXAA"] * 3,
                valid=pd.date_range("2001-01-01", periods=3, freq="h"),
                metar=[
                    "XXAA 010000Z 25010G19KT",
                    "XXAA 010100Z VRB07MPS",
                    "XXAB 010200Z 07016MPS",
                ],
            )
        )
        np.testing.assert_allclose(weather(r).met, [10 * 1852 / 3600, 7])

    def test_strict_station_and_cutoff(self):
        d = self.d
        self.assertTrue(((d.ts - d.valid) >= pd.Timedelta(minutes=12)).all())
        self.assertTrue(((d.ts - d.valid) <= pd.Timedelta(minutes=92)).all())
        self.assertEqual(len(d.merge(self.w, on=["station", "valid", "met"])), len(d))
        new = self.w.assign(valid=self.w.valid + pd.Timedelta(minutes=58), met=55.0)
        self.assertTrue(
            (pair_windows(self.flights, pd.concat([new, self.w])).met < 55).all()
        )

    def test_heldout_target_and_late_window_excluded(self):
        modified = self.test.assign(w5=45.0, w30=40.0, v30=19.0, last30=11.0)
        p = score(self.train, self.test, 60, rich=True)[0]
        q = score(self.train, modified, 60, rich=True)[0]
        for k in p:
            np.testing.assert_allclose(p[k], q[k])

    def test_date_bootstrap_uses_identical_group_weights(self):
        y = np.zeros(4)
        q = np.array([1.0, 4.0, 5.0, 2.0])
        j = np.array([3.0, 1.0, 2.0, 1.0])
        a = paired(y, {"qar": q, "joint": j}, [1, 1, 1, 2])
        rng = np.random.default_rng(8080)
        dist = []
        for w in rng.multinomial(2, [0.5, 0.5], size=2000):
            weights = [w[0]] * 3 + [w[1]]
            dist.append(np.repeat(q - j, weights).mean())
        np.testing.assert_allclose(a["ci"], np.percentile(dist, [2.5, 97.5]))
        self.assertAlmostEqual(a["skill"], 100 * (q - j).mean() / q.mean())

    def test_all_lags_share_bootstrap_draws(self):
        d = self.d.copy()
        for t in LAGS:
            for p in ["w", "v", "last"]:
                d[p + str(t)] = d[p + "120"]
        result = contrast(d, 3)
        np.testing.assert_allclose(result["ci_pp"], [0, 0], atol=1e-10)

    def test_unclipped_residual_correlation(self):
        a, b = self.train, self.test
        design = pd.concat(
            [
                pd.get_dummies(self.d.idx, dtype=float),
                self.d[["sin", "cos", "w60", "v60", "last60"]],
            ],
            axis=1,
        )
        x = np.column_stack([np.ones(len(design)), design])
        target = self.d[["met", "w5"]].to_numpy()
        beta = np.linalg.lstsq(x[a.index], target[a.index], rcond=None)[0]
        z = target[b.index] - x[b.index] @ beta
        self.assertAlmostEqual(residual_corr(a, b, 60), np.corrcoef(z.T)[0, 1])

    def test_delay_intersection(self):
        v = timing_sensitivity(self.d, self.flights, self.w)["shift"]
        self.assertEqual(len(v), 8)
        self.assertEqual(len({(a["ntrain"], a["ntest"]) for a in v.values()}), 1)
        self.assertEqual(
            len({round(a["mae_by_lag"]["60"]["mae"]["qar"], 8) for a in v.values()}), 1
        )

    def test_matrix_validation(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "example.npz"
            np.savez(p, names=COLUMNS, day=self.d.day, data=self.d[COLUMNS].to_numpy())
            self.assertEqual(len(read_matrix(p)), len(self.d))
            np.savez(
                p,
                names=COLUMNS,
                day=np.zeros(len(self.d)),
                data=self.d[COLUMNS].to_numpy(),
            )
            with self.assertRaises(ValueError):
                read_matrix(p)


if __name__ == "__main__":
    unittest.main()
