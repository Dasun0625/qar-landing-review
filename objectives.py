"""Compare temporal ranking objectives on the same rows and review capacities."""

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from review import order, fit, SEEDS, select
from features import H


def future_peak(load, last_frame, start, stop, hz=8):
    """Outcome only. start/stop index a half-open interval in the high-rate array."""
    idx = np.arange(start, stop)
    allowed = idx[None, :] > hz * np.asarray(last_frame)[:, None]
    peak = np.where(allowed, load[:, idx], -np.inf).max(axis=1)
    if not np.isfinite(peak).all():
        raise ValueError("Incomplete outcome window")
    return peak


def predict(xtrain, target, xtest, seed, quantile=None):
    lo, hi = np.quantile(xtrain, [0.01, 0.99], axis=0)
    params = (
        dict(objective="reg:squarederror")
        if quantile is None
        else dict(objective="reg:quantileerror", quantile_alpha=quantile)
    )
    model = xgb.XGBRegressor(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        tree_method="hist",
        min_child_weight=2,
        reg_lambda=3,
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=1,
        random_state=seed,
        **params
    )
    model.fit(np.clip(xtrain, lo, hi), target)
    return model.predict(np.clip(xtest, lo, hi)).astype(float)


def training_target(mode, y, m, peak, permutation=None):
    if mode in ("binary", "square"):
        return y.astype(int)
    result = peak.copy()
    if permutation is not None:
        rng = np.random.default_rng(permutation)
        for month in np.unique(m):
            # Preserve hard values, class balance and monthly target histogram.
            mask = (m == month) & (y == 0)
            result[mask] = rng.permutation(result[mask])
    return result


def scores(
    X, y, m, peak, month, height, mode, permutation=None, seeds=SEEDS, eligible=None
):
    """Return per-seed scores in the original test order. No test target is read."""
    if eligible is None:
        eligible = np.ones(len(m), bool)
    train = (m < month) & eligible
    test = (m == month) & eligible
    if not test.any() or len(np.unique(y[train])) != 2:
        raise ValueError("Invalid fold")
    v = X[:, H.index(height), :21].astype(float)
    if mode == "vs":
        return -v[test, 0][None, :]
    if mode not in ("binary", "square", "mean", "q90"):
        raise ValueError(mode)
    z = training_target(mode, y[train], m[train], peak[train], permutation)
    if mode == "binary":
        return np.stack([fit(v[train], z, v[test], "xgb", s) for s in seeds])
    q = 0.90 if mode == "q90" else None
    return np.stack([predict(v[train], z, v[test], s, q) for s in seeds])


def capacity(a, b, fraction=0.5, pct=5):
    """Choose a disjoint early and late list in one batch."""
    if not 0 <= fraction <= 1 or not 0 < pct <= 100:
        raise ValueError("Invalid budget")
    k = int(np.ceil(len(a) * pct / 100))
    h = int(np.floor(fraction * k))
    stage = np.zeros(len(a), int)
    stage[order(a)[:h]] = 1
    p = order(b)
    stage[p[stage[p] == 0][: k - h]] = 2
    assert sum(stage > 0) == k
    return stage


def report(y, p, pct=5):
    mask = select(p, pct)
    hits = int(y[mask].sum())
    return dict(
        hits=hits,
        quota=int(mask.sum()),
        recall=hits / int(y.sum()) if y.sum() else None,
        precision=hits / int(mask.sum()),
        ap=float(average_precision_score(y, p)) if y.sum() else None,
    )


def paired(y, m, day, score_a, score_b, reps=2000, seed=20261215):
    """Each score vector is aligned to the rows of all test months combined."""
    ids, idx = np.unique(day, return_inverse=True)
    n = len(ids)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=reps)
    pos = weights @ np.bincount(idx, weights=y, minlength=n)
    diff = np.zeros(reps)
    for month in np.unique(m):
        mask = m == month
        for sign, p in [(1, score_a), (-1, score_b)]:
            ix = order(p[mask])
            yy = y[mask][ix]
            blocks = idx[mask][ix]
            # Count copies preceding each positive in the re-ranked, resampled list.
            loc = np.flatnonzero(yy)
            pre = np.stack(
                [np.searchsorted(np.flatnonzero(blocks == i), loc) for i in range(n)], 1
            )
            k = np.ceil((weights @ np.bincount(blocks, minlength=n)) / 20)
            diff += sign * np.clip(
                k[:, None] - weights @ pre.T, 0, weights[:, blocks[loc]]
            ).sum(1)
    if np.all(pos == 0):
        raise ValueError("No positive outcomes")
    return np.quantile(100 * diff[pos > 0] / pos[pos > 0], [0.025, 0.975]).tolist()


def main():
    from demo import synthetic
    from threadpoolctl import threadpool_limits

    data, _ = synthetic()
    x, y, m = (data[k] for k in ("X", "y", "month"))
    # Illustrative simulation only. No real-world threshold or recording.
    rng = np.random.default_rng(17)
    peak = np.where(y == 1, 2.0, 1.0) + np.clip(
        -0.0003 * (x[:, -1, 0] + 500) + rng.normal(0, 0.05, len(y)), -0.4, 0.4
    )
    with threadpool_limits(limits=1):
        for mo in np.unique(m)[1:]:
            for mode in ("vs", "binary", "square", "mean", "q90"):
                p = scores(x, y, m, peak, mo, 10, mode).mean(0)
                print("synthetic", mo, mode, report(y[m == mo], p))


if __name__ == "__main__":
    main()
