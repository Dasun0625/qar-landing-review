"""Two checks on synthetic data: matched endpoints and a single Gaussian population."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits
from demo import synthetic, align, normalize, represent, METHODS, GRID, RATES


def common_endpoints(data):
    """Use the same coordinate crossings, endpoint values and channel weights."""
    h = data.coordinate
    n = len(h)
    levels = np.linspace(1, .05, len(GRID))
    below = h[:, None, :] <= levels[None, :, None]
    j = below.argmax(axis=2)
    if not below.any(axis=2).all() or (j == 0).any():
        raise ValueError("Missing crossing.")
    row = np.arange(n)[:, None]
    higher, lower = h[row, j-1], h[row, j]
    th = j - 1 + (higher - levels) / (higher - lower)
    tt = th[:, :1] + GRID * (th[:, -1:] - th[:, :1])

    def extract(t):
        result = []
        for c, rate in enumerate(RATES):
            q = t * rate
            i = np.floor(q).astype(int)
            x = data.channels[c]
            if c == 3:
                x = np.abs(x)
            u = x[row, i] * (1 - (q-i)) + x[row, np.minimum(i+1, x.shape[1]-1)] * (q-i)
            if c < 2:
                u = u - u[:, :1]
            result.append(u)
        return np.stack(result, axis=2)

    a, b = extract(tt), extract(th)
    np.testing.assert_allclose(a[:, [0, -1]], b[:, [0, -1]])
    tr = data.train
    a, b = a - a[tr].mean(0), b - b[tr].mean(0)
    scale = np.concatenate([a[tr], b[tr]]).std((0, 1))
    if (scale < 1e-12).any():
        raise ValueError("Degenerate channel.")
    return a / scale, b / scale


def split(x, tr, count=20):
    lab = KMeans(2, n_init=count, random_state=87).fit(x[tr]).predict(x[~tr])
    alt = KMeans(2, n_init=count, random_state=71).fit_predict(x[~tr])
    return lab, adjusted_rand_score(lab, alt)


def matched(data):
    tr = data.train
    a, b = common_endpoints(data)
    for method in METHODS:
        pa, aa = split(represent(a, tr, method), tr)
        pb, ab = split(represent(b, tr, method), tr)
        rate = np.mean(pa != pb)
        print(method, dict(time_ari=aa, height_ari=ab,
                           cross_ari=adjusted_rand_score(pa, pb),
                           min_disagreement=min(rate, 1-rate)))


def gaussian(data, repetitions=25):
    tr = data.train
    x = normalize(align(data), tr).reshape(len(tr), -1)
    eigenvalues, vectors = np.linalg.eigh(np.cov(x[tr], rowvar=False))
    root = np.sqrt(np.maximum(0, eigenvalues))[:, None] * vectors.T
    scores = []
    for i in range(repetitions):
        y = np.random.default_rng(481+i).normal(size=x.shape) @ root
        lab, ari = split(y, tr, count=5)
        scores.append([ari, silhouette_score(y[~tr], lab)])
    print("Single Gaussian median ARI, silhouette", np.median(scores, axis=0))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        example = synthetic()
        matched(example)
        gaussian(example)
