"""Follow-up: predict membership of the high-load group, with a matched control."""

import os

for k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
from load_trial import subset, demo
from review import fit, SEEDS
from features import H


def target(g, m, y, r, group):
    # Neither thresholds nor class weights see test months.
    label = y.copy().astype(int)
    rng = np.random.default_rng(85017 + r)
    for month in np.unique(m):
        ix = (m == month) & (y == 0)
        label[ix] = g[ix] >= np.quantile(g[ix], 0.90)
        if group == "random":
            label[ix] = rng.permutation(label[ix])
        elif group in ("low", "middle"):
            count = int(label[ix].sum())
            size = int(ix.sum())
            # Select exactly as many as in the upper group, breaking boundary ties independently.
            ordered = np.lexsort((rng.random(size), g[ix]))
            start = 0 if group == "low" else (size - count) // 2
            a = np.zeros(size, dtype=int)
            a[ordered[start : start + count]] = 1
            label[ix] = a
        elif group != "high":
            raise ValueError(group)
    return label


def experiment(X, y, m, g, n=16, repeats=20, seeds=SEEDS, workers=4):
    def fitone(args):
        mo, h, r = args
        tr = subset(m, y, mo, n, r)
        te = m == mo
        x = X[:, H.index(h), :21].astype(float)
        a, b = x[tr], x[te]
        vals = {}
        for key in ("high", "random", "low", "middle"):
            t = target(g[tr], m[tr], y[tr], r, key)
            vals[key] = np.mean([fit(a, t, b, "xgb", s) for s in seeds], axis=0)
        return mo, h, vals

    tasks = [
        (mo, h, r) for mo in np.unique(m)[1:] for h in (20, 10) for r in range(repeats)
    ]
    arrays = {}
    with ThreadPoolExecutor(workers) as pool:
        for mo, h, result in pool.map(fitone, tasks):
            for tag, x in result.items():
                arrays.setdefault(f"{mo}_{h}_{n}_{tag}", []).append(x)
    return {k: np.stack(v) for k, v in arrays.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features")
    p.add_argument("--peak")
    p.add_argument("--out", default="tail.npz")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if bool(a.features) != bool(a.peak):
        p.error("Specify both features and peak or neither.")
    if a.features:
        with np.load(a.features, allow_pickle=False) as z:
            arrays = experiment(
                z["X"],
                z["y"].astype(int),
                z["month"],
                np.load(a.peak, allow_pickle=False),
                workers=a.workers,
            )
    else:
        arrays = experiment(*demo(), n=4, repeats=2, seeds=[42], workers=a.workers)
    np.savez_compressed(a.out, **arrays)
