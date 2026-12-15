"""Optional historical resampling and retrospective matching on aligned arrays."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import NAMES
from history import tree, select
from review import order

CURVE_SEEDS = (42, 73, 191, 337, 509, 661, 787, 883, 953, 1061)


def comparison(x, y, t, fold, method, size="all", seeds=CURVE_SEEDS):
    """Keep the evaluation fold unchanged. Return hits per fit, None for ties everywhere."""
    held = t == fold
    k = (int(held.sum()) + 19) // 20
    output = []
    for seed in seeds:
        ids = select(y, t, fold, seed, size)
        train, labels, test = x[ids], y[ids], x[held]
        if method == "lr":
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(max_iter=500, class_weight="balanced"),
            )
        elif method in ("plain", "weight"):
            neg, pos = np.bincount(labels.astype(int))
            model = tree(
                seed, scale_pos_weight=float(neg / pos) if method == "weight" else 1.0
            )
        elif method in ("over", "under", "smote"):
            from imblearn.over_sampling import RandomOverSampler, SMOTE
            from imblearn.under_sampling import RandomUnderSampler

            if method == "smote":
                norm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
                train = norm.fit_transform(train)
                test = norm.transform(test)
                sampler = SMOTE(k_neighbors=5, random_state=seed)
            else:
                cls = RandomOverSampler if method == "over" else RandomUnderSampler
                sampler = cls(random_state=seed)
            train, labels = sampler.fit_resample(train, labels)
            model = tree(seed)
        else:
            raise ValueError(method)
        prob = model.fit(train, labels).predict_proba(test)[:, 1]
        output.append(int(y[held][order(prob)[:k]].sum()) if np.ptp(prob) > 0 else None)
    return output


def matched(x, y, month, group, blocks, variable="pitch", dv=16, dh=3):
    """Use held-out rows only, one cutoff at a time. Match five unique controls per case."""
    candidates = {}
    for i in np.flatnonzero((y == 1) & (group == 2)):
        dist = np.abs(x[:, [0, 17]] - x[i, [0, 17]])
        v = np.flatnonzero(
            (month == month[i]) & (y == 0) & (dist[:, 0] <= dv) & (dist[:, 1] <= dh)
        )
        score = (dist[v, 0] / 8) ** 2 + dist[v, 1] ** 2
        candidates[i] = v[np.argsort(score, kind="stable")]
    used = set()
    pairs = []
    for i in sorted(candidates, key=lambda q: len(candidates[q])):
        controls = [k for k in candidates[i] if k not in used][:5]
        if len(controls) == 5:
            used.update(controls)
            pairs.append([i] + controls)
    if not pairs:
        raise ValueError("No complete matches")
    pairs = np.asarray(pairs)
    k, c = pairs[:, 0], pairs[:, 1:]
    ids, inv = np.unique(blocks[k], return_inverse=True)
    w = np.random.default_rng(11402).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=3000
    )[:, inv]
    col = NAMES.index(variable)
    d = x[k, col] - np.median(x[c, col], axis=1)
    values = (w @ d) / w.sum(1)
    return {
        "n": len(k),
        "delta": float(d.mean()),
        "median_diff": float(np.median(d)),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def sensitivity(x, y, m, keep=None, cumulative=False):
    """Apply externally audited eligibility, or concatenate all observed cutoffs to date."""
    from review import SEEDS, fit, select as top

    keep = np.ones(len(y), bool) if keep is None else np.asarray(keep, dtype=bool)
    totals = np.zeros(x.shape[1], dtype=int)
    for mo in np.unique(m)[1:]:
        train, test = (m < mo) & keep, (m == mo) & keep
        for j in range(x.shape[1]):
            v = x[:, : j + 1, :21].reshape(len(y), -1) if cumulative else x[:, j, :21]
            v = v.astype(float)
            p = np.mean(
                [fit(v[train], y[train], v[test], "xgb", s) for s in SEEDS], axis=0
            )
            totals[j] += int(y[test][top(p)].sum())
    return totals.tolist()
