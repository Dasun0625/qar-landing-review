"""Historical learning curve, retrospective clustering and specialist models."""

import numpy as np
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from review import order, SEEDS


def tree(seed, **extra):
    return xgb.XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        tree_method="hist",
        min_child_weight=5,
        reg_lambda=3,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed,
        n_jobs=1,
        **extra
    )


def select(y, t, fold, seed, size):
    pos = np.flatnonzero((t < fold) & (y == 1))
    neg = np.flatnonzero((t < fold) & (y == 0))
    num = len(pos) if size == "all" else int(size)
    assert num <= len(pos)
    ordered = np.random.default_rng(seed + fold * 1010).permutation(pos)
    # Keep the original shuffled row order, even when a nested subset is used.
    ix = np.sort(np.concatenate((neg, ordered[:num])))
    assert len(ix) == num + len(neg) and (t[ix] < fold).all()
    return ix


FIELDS = [
    "vs_before_td",
    "vs_20ft_td_avg",
    "pitch_20ft_td_max",
    "pitch_20ft_td_flucspd",
    "stick_20ft_td_flucspd",
    "stick_push_20ft_td",
    "roll_td_abs_max",
    "roll_rate_td_abs_max",
]


def encode(a, ref):
    low, high = np.quantile(ref, [0.01, 0.99], axis=0)
    w = np.clip(ref, low, high)
    mean = w.mean(0)
    sd = w.std(0)
    assert np.all(sd > 0)
    return (np.clip(a, low, high) - mean) / sd, np.stack([low, high, mean, sd])


def fit(a, k, seed):
    return KMeans(n_clusters=k, random_state=seed, n_init=25, max_iter=500).fit(a)


def combine(model, p):
    if model in ("base", "multi", "fake_multi"):
        return p.sum(-1)
    # Independent specialist versus Normal scores, mapped to a single ranking.
    odds = (p / np.maximum(1 - p, 1e-10)).sum(-1)
    return odds / (1 + odds)


def cluster(a, y, t):
    # Only the earliest positive cohort defines the taxonomy.
    train = (t == t.min()) & (y == 1)
    ref = a[train]
    u, scale = encode(a, ref)
    results = {}
    models = {}
    for k in range(2, 7):
        km = fit(u[train], k, 42)
        labels = km.labels_
        aris = []
        for r in range(40):
            sub = np.random.default_rng(912 + r).choice(
                len(ref), int(len(ref) * 0.8), replace=False
            )
            z, _ = encode(ref, ref[sub])
            temp = fit(z[sub], k, 100 + r)
            aris.append(adjusted_rand_score(labels, temp.predict(z)))
        counts = np.bincount(labels)
        base = dict(
            n=counts.tolist(),
            minimum=float(counts.min() / len(ref)),
            silhouette=float(silhouette_score(u[train], labels)),
            ari=float(np.median(aris)),
            ari10=float(np.quantile(aris, 0.10)),
            ari90=float(np.quantile(aris, 0.90)),
        )
        base["eligible"] = bool(base["minimum"] >= 0.08 and base["ari"] >= 0.70)
        results[k] = base
        models[k] = km

    eligible = [k for k, v in results.items() if v["eligible"]]
    # If none pass, report the most stable solution explicitly as exploratory only.
    k = (
        max(eligible, key=lambda k: results[k]["silhouette"])
        if eligible
        else max(results, key=lambda k: results[k]["ari"])
    )
    model = models[k]
    ranking = np.argsort([np.median(ref[model.labels_ == i, 0]) for i in range(k)])
    centers = model.cluster_centers_[ranking]
    ds = ((u[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    group = ds.argmin(1)
    assert adjusted_rand_score(model.labels_, group[train]) == 1

    return group, results


def score(x, y, t, group, fold):
    # Later type labels describe training targets only. Test types are never read.
    test = t == fold
    past = t < fold
    v = np.where(y[past] == 1, group[past] + 1, 0)
    fits = {}

    def record(name, p):
        fits.setdefault(name, []).append(p)

    for seed in SEEDS:

        def predict(mask, labels):
            return (
                tree(seed)
                .fit(x[past][mask], labels[mask])
                .predict_proba(x[test])[:, 1:]
                .astype(float)
            )

        all_rows = np.ones(len(v), bool)
        record("base", predict(all_rows, y[past])[:, 0])
        record("multi", predict(all_rows, v).sum(1))
        rng = np.random.default_rng(seed + 9281)
        fake = v.copy()
        for period in np.unique(t[past]):
            idx = np.flatnonzero((t[past] == period) & (v > 0))
            fake[idx] = rng.permutation(v[idx])
        for name, z in [("special", v), ("shuffled", fake)]:
            ps = np.column_stack(
                [predict((z == 0) | (z == i), y[past]) for i in range(1, v.max() + 1)]
            )
            record(name + "_components", ps)
            record(name + "_odds", combine("special", ps))
    avg = {key: np.mean(arr, axis=0) for key, arr in fits.items()}
    for key in ("special", "shuffled"):
        parts = avg.pop(key + "_components")
        avg[key + "_rank"] = -np.stack([order(p).argsort() for p in parts.T]).min(
            axis=0
        )
    return avg


def curve(x, y, t, fold, size, seed, weighted=False):
    ids = select(y, t, fold, seed, size)
    neg, pos = np.bincount(y[ids].astype(int))
    model = tree(seed, scale_pos_weight=float(neg / pos) if weighted else 1.0)
    return model.fit(x[ids], y[ids]).predict_proba(x[t == fold])[:, 1]
