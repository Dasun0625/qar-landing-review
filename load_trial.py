"""Continuous supervision for rare events. No airline identifiers are required."""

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
import argparse, time
from objectives import predict
from review import order, fit, SEEDS
from features import H


def subset(m, y, mo, count, repeat):
    """Keep all preceding normal observations. The positive subsets are nested."""
    months = np.unique(m[m < mo])
    keep = (m < mo) & (y == 0)
    if count == "all":
        return m < mo
    n = int(count)
    if n % len(months):
        raise ValueError("Budget must divide evenly between prior months.")
    for j, t in enumerate(months):
        rng = np.random.default_rng(60310 + 101 * repeat + j)
        pos = rng.permutation(np.flatnonzero((m == t) & (y == 1)))
        if len(pos) < n // len(months):
            raise ValueError("Too few preceding events for requested training size.")
        keep[pos[: n // len(months)]] = True
    return keep


def shuffle_normals(g, m, y, repeat, grouped=False):
    """Permute training outcomes with the monthly histogram and positive pairs intact."""
    target = g.copy()
    rng = np.random.default_rng(85017 + repeat)
    for mo in np.unique(m):
        idx = np.flatnonzero((m == mo) & (y == 0))
        if not len(idx):
            continue
        parts = [idx]
        if grouped:
            high = g[idx] >= np.quantile(g[idx], 0.9)
            parts = [idx[high], idx[~high]]
        for part in parts:
            target[part] = rng.permutation(g[part])
    return target


def run(
    X,
    y,
    m,
    peak,
    reps=20,
    workers=4,
    levels=("0", "8", "16", "24", "all"),
    stratified="16",
    seeds=SEEDS,
):
    months = np.unique(m)
    assert X.shape[:2] == (len(y), 5) and X.shape[2] >= 21
    assert m.shape == peak.shape == y.shape and len(months) == 3 and reps >= 1
    assert np.isfinite(X[:, :, :21]).all() and np.isfinite(peak).all()
    assert set(np.unique(y)) == {0, 1}

    def job(args):
        mo, h, level, rep = args
        tr = subset(m, y, mo, level, rep)
        te = m == mo
        assert m[tr].max() < mo and not np.any(te & tr)
        x = X[:, H.index(h), :21].astype(float)
        a, b = x[tr], x[te]
        result = {}
        target = peak[tr]
        label = y[tr]
        tag = m[tr]
        if level != "0" and (level != "all" or rep == 0):
            result["cls"] = np.mean([fit(a, label, b, "xgb", s) for s in seeds], axis=0)
        if level not in ("all", "0") or rep == 0:
            result["true"] = np.mean(
                [predict(a, target, b, s, 0.90) for s in seeds], axis=0
            )
        for key in (["perm", "band"] if level == stratified else ["perm"]):
            t = shuffle_normals(target, tag, label, rep, grouped=(key == "band"))
            result[key] = np.mean([predict(a, t, b, s, 0.90) for s in seeds], axis=0)
        return (mo, h, level), result

    tasks = [
        (mo, h, l, r)
        for l in levels
        for h in (20, 10)
        for mo in months[1:]
        for r in range(reps)
    ]
    track = {}
    tic = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for i, (key, v) in enumerate(pool.map(job, tasks)):
            for method, a in v.items():
                track.setdefault("_".join(map(str, (*key, method))), []).append(a)
            if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                print(
                    "Completed",
                    i + 1,
                    "of",
                    len(tasks),
                    "seconds",
                    round(time.monotonic() - tic, 1),
                    flush=True,
                )
    return {k: np.stack(v) for k, v in track.items()}


def demo():
    from demo import synthetic

    z, _ = synthetic(n=420)
    m = z["month"]
    X = z["X"]
    # Synthetic, continuous outcome with a known link to one predictor.
    r = np.random.default_rng(22)
    g = 1.3 - 0.00025 * (X[:, 4, 0] + 500) + r.normal(0, 0.10, len(m))
    y = (g > 1.47).astype(int)
    return X, y, m, g


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path)
    p.add_argument("--peak", type=Path)
    p.add_argument("--reps", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("predictions.npz"))
    args = p.parse_args()
    if bool(args.features) != bool(args.peak):
        p.error("Provide both features and target or neither.")
    if args.features:
        with np.load(args.features, allow_pickle=False) as z:
            data = (
                z["X"],
                z["y"].astype(int),
                z["month"],
                np.load(args.peak, allow_pickle=False),
            )
        scores = run(*data, reps=args.reps or 20, workers=args.workers)
    else:
        print("Synthetic example with a smaller number of fits.")
        scores = run(
            *demo(),
            reps=args.reps or 2,
            workers=args.workers,
            levels=("0", "4", "all"),
            stratified="4",
            seeds=[42]
        )
    np.savez_compressed(args.out, **scores)
