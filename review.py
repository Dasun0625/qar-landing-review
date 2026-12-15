"""Temporal validation. Only the feature matrix reaches the classifiers."""

import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from features import H, NAMES, VS, KIN, RA, G

PARTS = {
    "vs": VS,
    "kin": VS + KIN,
    "ra": VS + KIN + RA,
    "plus": VS + KIN + RA + G,
    "no_ra_plus": VS + KIN + G,
    "g_only": G,
}

SEEDS = [42, 73, 191, 337, 509]


def order(p):
    # Fixed random tie break independent of labels and row sequence.
    return np.lexsort((np.random.default_rng(42).random(len(p)), -p))


def select(p, pct=5):
    k = (len(p) * pct + 99) // 100
    return order(p).argsort() < k


def fit(train, y, test, algo, seed):
    # Winsorization, scaling and class weights are always fitted on past data only.
    lo, hi = np.quantile(train, [0.01, 0.99], axis=0)
    x = np.clip(train, lo, hi)
    t = np.clip(test, lo, hi)
    if algo == "lr":
        norm = StandardScaler().fit(x)
        x, t = norm.transform(x), norm.transform(t)
        m = LogisticRegression(
            C=0.01, class_weight="balanced", max_iter=1000, random_state=seed
        )
    elif algo == "xgb":
        m = xgb.XGBClassifier(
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
            scale_pos_weight=float(np.sqrt((len(y) - y.sum()) / y.sum())),
        )
    else:
        raise ValueError(algo)
    m.fit(x, y)
    return m.predict_proba(t)[:, 1].astype(float)


def allocate(p1, p2, wow1, wow2, k):
    n1 = k // 2
    early = order(p1)[:n1]
    o = order(p2)
    late = o[~np.isin(o, early)][: k - n1]
    assert len(early) + len(late) == k and not np.intersect1d(early, late).size
    s = np.zeros(len(p1), int)
    s[early] = 1
    s[late] = 2
    lead = np.where(s == 1, wow1, wow2)
    return s, lead


def sim(p1, p2, y, wow1, wow2, ix, w):
    o1 = order(p1)
    o2 = order(p2)
    out = []
    for row in w:
        mult = row[ix].astype(int)
        k = (mult.sum() + 19) // 20
        k1 = k // 2
        a = np.repeat(o1, mult[o1])
        b = np.repeat(o2, mult[o2])
        early = a[:k1]
        rem = mult - np.bincount(early, minlength=len(y))
        late = np.repeat(o2, rem[o2])[: k - k1]
        all_late = b[:k]
        hits = y[early].sum() + y[late].sum()
        ahead = y[early][wow1[early] >= 3].sum() + y[late][wow2[late] >= 3].sum()
        out.append(
            [hits, ahead, y[all_late].sum(), y[all_late][wow2[all_late] >= 3].sum()]
        )
    return np.array(out)


B = 2000


def samples(day, y, seed):
    ids, ix = np.unique(day, return_inverse=True)
    n = len(ids)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B)
    weights = np.vstack([np.ones(n), weights])
    pos = weights @ np.bincount(ix, weights=y, minlength=n)
    assert np.min(pos) > 0
    return ix, weights, pos


def compare(a, b):
    d = (a - b) * 100
    return dict(
        delta_pp=float(d[0]), ci95_pp=np.quantile(d[1:], [0.025, 0.975]).tolist()
    )


def evaluate(data, lag=None, algo="xgb", variant="ra", early=30, bootstrap=False):
    x, y, m, block = [data[k] for k in ("X", "y", "month", "block")]
    if data["names"].tolist() != NAMES or x.shape != (len(y), len(H), len(NAMES)):
        raise ValueError("Check feature order and shape")
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid features or labels")
    if lag is not None and lag.shape != x.shape[:2]:
        raise ValueError("Lag must have one column per cutoff")
    if early not in H[:-1] or len(np.unique(m)) < 2:
        raise ValueError("Need an earlier cutoff and at least two months")
    y = y.astype(int)
    cols = [NAMES.index(k) for k in PARTS[variant]]
    held = m > m.min()
    if bootstrap:
        ix, w, pos = samples(block[held], y[held], 20261214)
        draws = []
    result = {}
    for month in np.unique(m)[1:]:
        train, test = m < month, m == month
        if len(np.unique(y[train])) != 2:
            raise ValueError("Both classes required in training")
        truth = y[test]
        k = (len(truth) + 19) // 20
        lags = lag[test] if lag is not None else np.full((len(truth), len(H)), np.nan)
        scores = {}
        row = {"n": len(truth), "positives": int(truth.sum()), "quota": k}

        def metrics(mask, time):
            hit = mask & (truth == 1)
            return {
                "hits": int(hit.sum()),
                "precision": float(hit.sum() / k),
                "recall": float(hit.sum() / truth.sum()) if truth.sum() else None,
                "gap_ge_3": int((hit & (time >= 3)).sum()) if lag is not None else None,
            }

        for j, h in enumerate(H):
            v = x[:, j, cols].astype(float)
            p = np.mean(
                [
                    fit(v[train], y[train], v[test], algo, s)
                    for s in (SEEDS if algo == "xgb" else [42])
                ],
                axis=0,
            )
            scores[h] = p
            row[str(h)] = metrics(select(p), lags[:, j])
        a, b = lags[:, H.index(early)], lags[:, -1]
        stages, time = allocate(scores[early], scores[10], a, b, k)
        row["two_stage"] = metrics(stages > 0, time)
        row["two_stage"]["first_hits"] = int(truth[stages == 1].sum())
        result[str(month)] = row
        if bootstrap:
            draws.append(
                sim(scores[early], scores[10], truth, a, b, ix[m[held] == month], w)
            )
    if bootstrap:
        stats = np.sum(draws, axis=0) / pos[:, None]
        result["delta_vs_10"] = compare(stats[:, 0], stats[:, 2])
    return result
