"""Exploratory sensitivity to removing near-boundary training normals."""

from load_trial import subset, shuffle_normals, demo, SEEDS, H, predict
from concurrent.futures import ThreadPoolExecutor
import argparse
import numpy as np


def retained(m, y, g, mo, count, rep, edge, random_drop=False):
    keep = subset(m, y, mo, count, rep)
    rng = np.random.default_rng(255072 + rep)
    for t in np.unique(m[keep]):
        ix = np.flatnonzero((m == t) & keep & (y == 0))
        drop = ix[g[ix] >= edge]
        if random_drop:
            drop = rng.choice(ix, len(drop), replace=False)
        keep[drop] = False
    return keep


def experiment(X, y, m, g, edge, n=16, reps=20, seeds=SEEDS, workers=4):
    def one(args):
        mo, r, h = args
        x = X[:, H.index(h), :21].astype(float)
        te = m == mo
        res = {}
        for name in ["omit", "control"]:
            use = retained(m, y, g, mo, n, r, edge, name == "control")
            for permuted in [False, True]:
                label = g[use]
                if permuted:
                    label = shuffle_normals(label, m[use], y[use], r)
                v = [predict(x[use], label, x[te], s, 0.9) for s in seeds]
                res[name + ("perm" if permuted else "")] = np.mean(v, axis=0)
        return mo, h, res

    out = {}
    tasks = [
        (mo, r, h) for mo in np.unique(m)[1:] for r in range(reps) for h in (20, 10)
    ]
    with ThreadPoolExecutor(workers) as pool:
        for mo, h, res in pool.map(one, tasks):
            for name, data in res.items():
                out.setdefault(f"{mo}_{h}_{n}_{name}", []).append(data)
    return {k: np.stack(v) for k, v in out.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features")
    p.add_argument("--peak")
    p.add_argument("--edge", type=float)
    p.add_argument("--out", default="margin.npz")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if bool(a.features) != bool(a.peak):
        p.error("Specify both features and peak or neither.")
    if a.features:
        if a.edge is None:
            p.error("Specify the lower cutoff for near-boundary normals.")
        with np.load(a.features, allow_pickle=False) as z:
            arrays = experiment(
                z["X"],
                z["y"].astype(int),
                z["month"],
                np.load(a.peak, allow_pickle=False),
                a.edge,
                workers=a.workers,
            )
    else:
        arrays = experiment(
            *demo(), edge=1.42, n=4, reps=2, seeds=[42], workers=a.workers
        )
    np.savez_compressed(a.out, **arrays)
