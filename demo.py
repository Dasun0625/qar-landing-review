"""Synthetic example. No connected data source or saved weights."""

import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
from features import NAMES, build
from review import evaluate, select


def synthetic(seed=27, n=400):
    rng = np.random.default_rng(seed)
    m = np.repeat([1, 2, 3], n)
    rows = len(m)
    x = rng.normal(size=(rows, 20, 25))
    t = np.arange(20)
    x[:, :, :2] = ((19 - t) * 10 + 4)[None, :, None] + rng.uniform(-1, 1, (rows, 20, 2))
    latent = rng.normal(size=rows)
    x[:, :, 2] = 100 * x[:, :, 2] - 500 - latent[:, None] * 65
    x[:, :, 3:5] = 5 * x[:, :, 3:5] + 135
    x[:, :, 17:] = 1 + 0.03 * x[:, :, 17:]
    y = (latent + rng.normal(size=rows) > 2.15).astype(int)
    keep, ix, X = build(x)
    data = dict(
        X=X,
        y=y[keep],
        block=np.arange(rows)[keep] // 20,
        month=m[keep],
        names=np.array(NAMES),
    )
    lag = 19.75 - ix
    return data, lag


def historical():
    from history import cluster, score, curve

    rng = np.random.default_rng(12)
    t = np.repeat(np.arange(3), 500)
    y = (rng.random(len(t)) < 0.20).astype(int)
    z = rng.integers(0, 3, len(t))
    a = rng.normal(size=(len(t), 8)) + z[:, None] * 3.0
    x = rng.normal(size=(len(t), 28))
    x[:, 0] += y
    groups, _ = cluster(a, y, t)
    scores = score(x, y, t, groups, 2)
    scores["subsample"] = curve(x, y, t, 2, 30, 42)
    scores["weighted"] = curve(x, y, t, 2, "all", 42, True)
    return {k: int(y[t == 2][select(p)].sum()) for k, p in scores.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", help="local NPZ feature file")
    p.add_argument("--lags", help="optional local NPZ with wow_lag")
    p.add_argument("--algo", choices=["xgb", "lr"], default="xgb")
    p.add_argument(
        "--variant",
        choices=["vs", "kin", "ra", "plus", "g_only", "no_ra_plus"],
        default="ra",
    )
    p.add_argument("--early", type=int, choices=[100, 50, 30, 20], default=30)
    p.add_argument("--bootstrap", action="store_true")
    p.add_argument(
        "--history",
        action="store_true",
        help="run a separate synthetic historical example",
    )
    args = p.parse_args()
    if args.input:
        with np.load(args.input, allow_pickle=False) as f:
            data = {name: f[name] for name in ("X", "y", "block", "month", "names")}
        lag = None
        if args.lags:
            with np.load(args.lags, allow_pickle=False) as f:
                lag = f["wow_lag"]
    else:
        if args.lags:
            p.error("--lags requires --input")
        data, lag = synthetic()
    result = evaluate(data, lag, args.algo, args.variant, args.early, args.bootstrap)
    print(json.dumps({"synthetic": not bool(args.input), "months": result}, indent=2))
    if args.history:
        print("Independent synthetic historical hits:", historical())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
