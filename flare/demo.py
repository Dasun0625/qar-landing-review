"""Offline clustering tutorial. All samples and outcomes are generated in memory."""
import argparse
import os
from dataclasses import dataclass
from itertools import combinations

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

RULES = ("progress", "time", "height")
METHODS = ("KMeans", "PCA", "FPCA")
GRID = np.linspace(0, 1, 21)
RATES = (4, 2, 1, 2)


@dataclass
class Sample:
    coordinate: np.ndarray
    channels: tuple
    entry: np.ndarray
    day: np.ndarray
    train: np.ndarray
    outcome: np.ndarray


def synthetic(seed=108, groups=45, size=12):
    """Produce dimensionless mathematical signals. There is no true class label."""
    if groups < 6 or size < 3:
        raise ValueError("Use at least 6 blocks with 3 rows per block.")
    rng = np.random.default_rng(seed)
    n = groups * size
    day = np.repeat(np.arange(groups), size)
    train = day < (2 * groups // 3)
    frames = 20
    width = rng.integers(9, 17, size=n)
    shape = rng.normal(size=n)
    entry = rng.normal(size=(n, 6))

    def phase(rate):
        ticks = np.arange(frames * rate)[None, :] / rate
        return (ticks - frames + width[:, None]) / width[:, None]

    # The last coordinate is below the smallest interpolation level.
    h = np.clip(1 - phase(1) + .01, 0, None) ** 1.7
    h[:, -1] = 0
    curves = []
    for j, rate in enumerate(RATES):
        u = phase(rate)
        q = np.tanh(5 * (u - .5) + .42 * shape[:, None])
        signal = [q, -.55 * q + .35 * np.sin(9 * u),
                  .65 * u + .48 * q, .46 * np.cos(8 * u + shape[:, None])][j]
        signal += .17 * entry[:, 2 + j, None]
        signal += rng.normal(scale=.20, size=u.shape)
        curves.append(signal)
    days = rng.normal(0, .13, groups)
    y = (.24 * entry[:, 0] - .12 * entry[:, 1] + .2 * shape
         + .22 * curves[2][:, -1] + days[day] + rng.normal(0, .55, n))
    return Sample(h, tuple(curves), entry, day, train, y)


def align(data, rule="progress", trim=0):
    """Interpolate four signals onto 21 points. Trim whole frames before interpolation."""
    if rule not in RULES or trim not in range(5) or (trim and rule != "progress"):
        raise ValueError("Trimming is defined only for progress, from 0 to 4 frames.")
    n, last = data.coordinate.shape
    out = np.empty((n, len(GRID), 4))
    for i, h in enumerate(data.coordinate):
        cross = np.flatnonzero((h[:-1] > 1) & (h[1:] <= 1)) + 1
        if len(cross) != 1 or cross[0] > last - 8 or h[-1] > .05:
            raise ValueError("Sample does not cover the required window.")
        start = last - 8 if rule == "time" else cross[0]
        if rule == "height":
            levels = np.linspace(1, .05, 20)
            right = (h[None, :] <= levels[:, None]).argmax(axis=1)
            left = right - 1
            if not np.all((left >= 0) & (h[left] > levels) & (h[right] <= levels)):
                raise ValueError("Invalid crossing.")
            where = left + (h[left] - levels) / (h[left] - h[right])
        for c, rate in enumerate(RATES):
            raw = data.channels[c][i]
            if c == 3:
                raw = np.abs(raw)
            if rule == "height":
                row = np.r_[np.interp(where, np.arange(len(raw)) / rate, raw), raw[-1]]
            else:
                chunk = raw[start*rate:(last-trim)*rate]
                row = np.interp(GRID, np.linspace(0, 1, len(chunk)), chunk)
            if c < 2:
                row -= raw[start*rate:(start+1)*rate].mean()
            out[i, :, c] = row
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values in aligned curves.")
    return out


def normalize(X, train):
    """Time-specific training means and one RMS spread per channel."""
    centered = X - X[train].mean(axis=0)
    scale = np.sqrt(np.mean(centered[train]**2, axis=(0, 1)))
    if np.any(scale < 1e-12):
        raise ValueError("A channel has no training variation.")
    return centered / scale


def simulated_design(seed=108):
    data = synthetic(seed)
    return {rule: normalize(align(data, rule), data.train) for rule in RULES}, data.train


def fp_matrix(count=9):
    knots = np.r_[np.zeros(3), np.linspace(0, 1, count-2), np.ones(3)]
    spline = BSpline(knots, np.eye(count), 3)
    nodes, weight = np.polynomial.legendre.leggauss(5)
    gram = np.zeros((count, count))
    edges = np.unique(knots)
    for a, b in zip(edges[:-1], edges[1:]):
        val = spline((nodes + 1) * (b - a) / 2 + a)
        gram += val.T @ (val * weight[:, None]) * (b - a) / 2
    return np.linalg.pinv(spline(GRID)).T @ np.linalg.cholesky(gram)


def represent(X, train, method):
    if method not in METHODS:
        raise ValueError("Unknown method")
    if method == "FPCA":
        X = X.transpose(0, 2, 1) @ fp_matrix()
    X = X.reshape(len(X), -1)
    if method == "KMeans":
        return X
    return PCA(n_components=.90, svd_solver="full").fit(X[train]).transform(X)


def signed_score(X, features, train, estimator):
    """Orient the axis towards the smaller training midpoint of channel one."""
    lab = estimator.predict(features)
    low = int(np.argmin([X[train & (lab == g), 10, 0].mean() for g in (0, 1)]))
    centers = estimator.cluster_centers_
    direction = centers[low] - centers[1-low]
    length = np.linalg.norm(direction)
    if length < 1e-12:
        raise ValueError("Coincident centers")
    score = (features - centers.mean(axis=0)) @ (direction / length)
    score /= score[train].std()
    binary = (lab == low).astype(int)
    if not np.array_equal(binary, (score > 0).astype(int)):
        raise ValueError("Projection tie or inconsistent label.")
    return binary, score


def density(features):
    D = squareform(pdist(features))
    for fraction, neighbors in ((.03, 15), (.01, 5), (.05, 30)):
        labels = HDBSCAN(min_cluster_size=max(2, int(np.ceil(fraction*len(D)))),
                         min_samples=neighbors, metric="precomputed", copy=True,
                         allow_single_cluster=False, n_jobs=1).fit_predict(D)
        keep = labels >= 0
        yield fraction, neighbors, len(np.unique(labels[keep])), keep.mean()


def paired(days, delta, repetitions=2000):
    """Resample entire blocks of precomputed, paired per-row differences."""
    _, code = np.unique(days, return_inverse=True)
    n = code.max() + 1
    draw = np.random.default_rng(411).multinomial(n, np.ones(n) / n, size=repetitions)
    mean = (draw @ np.bincount(code, weights=delta)) / (draw @ np.bincount(code))
    return np.percentile(mean, [2.5, 97.5])


def columns(X, train):
    X = X.reshape(len(X), -1)
    center = X[train].mean(axis=0)
    sd = X[train].std(axis=0)
    return (X-center) / np.where(sd > 1.e-12, sd, 1.)


def errors(base, extras, y, train):
    """Keep the same entry variables, split and regularizer for each comparison."""
    answer = {}
    for name, extra in extras.items():
        Z = np.column_stack([base, extra]) if extra is not None else base
        reg = Ridge(alpha=1.).fit(Z[train], y[train])
        answer[name] = y[~train] - reg.predict(Z[~train])
    return answer


def compare(data, extras):
    train = data.train
    residual = errors(columns(data.entry, train), extras, data.outcome, train)
    loss = {k: abs(v) for k, v in residual.items()}
    base_mae = loss["entry"].mean()
    for k, e in residual.items():
        print(f"  {k:12} MAE={loss[k].mean():.5f} RMSE={np.sqrt(np.mean(e**2)):.5f} "
              f"gain={100*(1-loss[k].mean()/base_mae):.2f}%")
    pairs = [("entry", "label"), ("label", "score"), ("score", "both"),
             ("entry", "full")] + [(f"trim{t}", "full") for t in range(1, 5)]
    for a, b in pairs:
        diff = loss[a] - loss[b]
        lo, hi = paired(data.day[~train], diff)
        print(f"  MAE({a}) - MAE({b}) = {diff.mean():+.5f}  [{lo:+.5f}, {hi:+.5f}]")


def main(seed=108):
    data = synthetic(seed)
    tr = data.train
    labels = {}
    print("Synthetic data only. Numbers are dimensionless and have no operational meaning.")
    print("Alignment | representation | k | ARI | silhouette")
    for rule in RULES:
        raw = align(data, rule)
        X = normalize(raw, tr)
        distance = squareform(pdist(X[~tr].reshape((~tr).sum(), -1)))
        for method in METHODS:
            F = represent(X, tr, method)
            for k in range(2, 7):
                count = 20 if k == 2 else 10
                model = KMeans(k, random_state=87, n_init=count).fit(F[tr])
                lab = model.predict(F[~tr])
                independent = KMeans(k, random_state=71, n_init=count).fit_predict(F[~tr])
                ari = adjusted_rand_score(lab, independent)
                sil = silhouette_score(distance, lab, metric="precomputed") if len(np.unique(lab))>1 else np.nan
                print(f"{rule:9} {method:7} {k} {ari:.4f} {sil:.4f}")
                if k == 2:
                    indicator, score = signed_score(X, F, tr, model)
                    labels[(rule, method)] = indicator[~tr]
                    if rule == "progress" and method == "KMeans":
                        extras = dict(entry=None, label=indicator, score=score,
                                      both=np.column_stack([indicator, score]),
                                      full=columns(raw, tr))
            if method == "FPCA":
                if rule == "progress":
                    extras["fpca"] = columns(F, tr)
                    for j in range(4):
                        extras[f"only{j+1}"] = columns(raw[:, :, j], tr)
                        extras[f"omit{j+1}"] = columns(np.delete(raw, j, axis=2), tr)
                for split, mask in (("train", tr), ("test", ~tr)):
                    for size, neighbors, number, share in density(F[mask]):
                        print(f"  HDBSCAN {split} minfrac={size} min_samples={neighbors}"
                              f" clusters={number} coverage={share:.3f}")
    for method in METHODS:
        for a, b in combinations(RULES, 2):
            index = adjusted_rand_score(labels[a, method], labels[b, method])
            print(f"  K=2 alignment ARI {method} {a}/{b} = {index:.4f}")
    for t in range(1, 5):
        extras[f"trim{t}"] = columns(align(data, trim=t), tr)
    compare(data, extras)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=108)
    with threadpool_limits(limits=1):
        main(parser.parse_args().seed)
