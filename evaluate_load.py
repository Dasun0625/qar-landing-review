"""Paired evaluation by review quota. No original row identifiers in summary outputs."""

from pathlib import Path
import numpy as np
import argparse, json
from sklearn.metrics import average_precision_score


def rank(x):
    tie = np.random.default_rng(42).random(x.shape[1])
    return np.array([np.lexsort((tie, -a)).argsort() + 1 for a in x])


def prepare(scores, mo, h, n):
    prefix = f"{mo}_{h}_{n}_"
    raw = {k[len(prefix) :]: v for k, v in scores.items() if k.startswith(prefix)}
    rankmap = {k: rank(v) for k, v in raw.items()}
    if "cls" in raw:
        for key, alt in [("true", "mix"), ("perm", "sham")]:
            raw[alt] = -(rankmap["cls"] + rankmap[key]) / 2
            rankmap[alt] = rank(raw[alt])
    return raw, rankmap


def boot_hits(ranks, label, gid, weights):
    """Recompute per-month quota in a resampled ordered list, including repeated rows."""
    total = weights @ np.bincount(gid, minlength=weights.shape[1])
    k = (total + 19) // 20
    cases = np.flatnonzero(label)
    copies = weights[:, gid[cases]]
    out = []
    for r in ranks:
        count = np.array(
            [np.bincount(gid[r < r[c]], minlength=weights.shape[1]) for c in cases]
        )
        ahead = weights @ count.T
        out.append(np.minimum(np.maximum(k[:, None] - ahead, 0), copies).sum(1))
    return np.mean(out, axis=0)


def summary(scores, y, m, block, peak, level="16", b=2000):
    testmonths = np.unique(m)[1:]
    ev = m != m.min()
    labels = y[ev].astype(bool)
    pos = labels.sum()
    assert pos and b > 0
    _, ids = np.unique(block[ev], return_inverse=True)
    G = ids.max() + 1
    w = np.random.default_rng(81046).multinomial(G, np.ones(G) / G, size=b)
    W = np.vstack([np.ones((1, G), dtype=int), w])
    denom = W @ np.bincount(ids[labels], minlength=G)
    use = denom > 0
    res = {
        "n": int(ev.sum()),
        "pos": int(pos),
        "groups": int(G),
        "fits": {},
        "tests": {},
        "reps": int(b),
    }
    for h in (20, 10):
        levels = list(
            dict.fromkeys(k.split("_")[2] for k in scores if k.split("_")[1] == str(h))
        )
        for n in levels:
            partial = {}
            mo_hit = []
            boot = {}
            metrics = {}
            for mo in testmonths:
                y0 = y[m == mo].astype(bool)
                raw, ranks = prepare(scores, mo, h, n)
                assert (
                    raw
                    and y0.sum() > 0
                    and all(v.shape[1] == len(y0) for v in raw.values())
                )
                cell = {}
                for k, r in ranks.items():
                    if not np.isfinite(raw[k]).all():
                        raise ValueError("non-finite scores")
                    hits = {
                        pct: (r[:, y0] <= ((len(y0) * pct + 99) // 100)).sum(1)
                        for pct in (1, 2, 5, 10, 15, 20)
                    }
                    q = hits[5]
                    top = r[:, y0] <= (len(y0) + 19) // 20
                    ap = [100 * average_precision_score(y0, v) for v in raw[k]]
                    # For evaluation only. Estimate the upper threshold on past normals.
                    th = np.quantile(peak[(m < mo) & (y == 0)], 0.90)
                    upper = (peak[m == mo] >= th) & ~y0
                    edges = [0] + [
                        (len(y0) * pct + 99) // 100 for pct in (1, 5, 10, 20, 50, 100)
                    ]
                    counts = []
                    for left, right in zip(edges, edges[1:]):
                        section = (r > left) & (r <= right)
                        counts.append(
                            [
                                section.sum() / len(r),
                                section[:, y0].sum() / len(r),
                                section[:, upper].sum() / len(r),
                            ]
                        )
                    cell[k] = dict(
                        hits=hits, ap=ap, mean=q.mean(), bins=np.array(counts)
                    )
                    partial.setdefault(k, []).append(top)
                    if n == level and k not in ("mix", "sham"):
                        boot[k] = boot.get(k, 0) + boot_hits(r, y0, ids[m[ev] == mo], W)
                mo_hit.append(cell)
            for k, masks in partial.items():
                top = np.column_stack(masks)
                tot = top.sum(1)
                band = np.concatenate([peak[(m == mo) & (y == 1)] for mo in testmonths])
                freq = top.mean(0)
                counts = sum(a[k]["bins"] for a in mo_hit)
                metrics[k] = dict(
                    bin_counts=counts,
                    mean=tot.mean(),
                    monthly=[a[k]["mean"] for a in mo_hit],
                    monthly_ap=[np.mean(a[k]["ap"]) for a in mo_hit],
                    values=tot,
                    recall=tot.mean() / pos * 100,
                    volume={
                        pct: sum(a[k]["hits"][pct].mean() for a in mo_hit)
                        for pct in (1, 2, 5, 10, 15, 20)
                    },
                    intensity=[
                        freq[(band >= lo) & (band < hi)].sum()
                        for lo, hi in [(1.60, 1.65), (1.65, 1.70), (1.70, np.inf)]
                    ],
                    event_freq=[
                        int((freq == 0).sum()),
                        int((freq >= 0.5).sum()),
                        int((freq == 1).sum()),
                    ],
                )
            contrasts = {}
            for one, two in [
                ("true", "perm"),
                ("true", "cls"),
                ("band", "perm"),
                ("true", "band"),
                ("mix", "cls"),
                ("mix", "true"),
                ("mix", "sham"),
                ("high", "random"),
                ("high", "cls"),
                ("true", "high"),
                ("high", "middle"),
                ("high", "low"),
                ("omit", "omitperm"),
                ("control", "controlperm"),
                ("omit", "control"),
            ]:
                if one not in partial or two not in partial:
                    continue
                a, c = (np.column_stack(partial[k]) for k in (one, two))
                diff = a.sum(1) - c.sum(1)
                r = dict(
                    mean=diff.mean(),
                    reserve=(a & c).sum(1).mean(),
                    add=(a & ~c).sum(1).mean(),
                    lost=(~a & c).sum(1).mean(),
                    wins=[sum(diff > 0), sum(diff == 0), sum(diff < 0)],
                    min=diff.min(),
                    max=diff.max(),
                    sd=diff.std(ddof=1) if len(diff) > 1 else None,
                )
                if one in boot and two in boot:
                    z = boot[one] - boot[two]
                    assert np.isclose(z[0], r["mean"])
                    rr = 100 * z[use] / denom[use]
                    r.update(gap_pp=rr[0], ci_pp=np.percentile(rr[1:], [2.5, 97.5]))
                contrasts[one + "-" + two] = r
            res["fits"][f"{h}_{n}"] = metrics
            res["tests"][f"{h}_{n}"] = contrasts
    return res


def encode(v):
    return json.dumps(
        v, ensure_ascii=False, indent=2, default=lambda a: a.tolist(), allow_nan=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tail")
    parser.add_argument("--margin")
    parser.add_argument("--scores", default="predictions.npz")
    parser.add_argument("--features")
    parser.add_argument("--peak")
    parser.add_argument("--out", default="summary.json")
    args = parser.parse_args()
    if bool(args.features) != bool(args.peak):
        parser.error("Specify both features and peak or neither.")
    with np.load(args.scores, allow_pickle=False) as f:
        pred = dict(f)
    if args.tail:
        with np.load(args.tail, allow_pickle=False) as z:
            pred.update(dict(z))
    if args.margin:
        with np.load(args.margin, allow_pickle=False) as z:
            pred.update(dict(z))
    if args.features:
        with np.load(args.features, allow_pickle=False) as d:
            y, m, group = d["y"], d["month"], d["block"]
        res = summary(pred, y, m, group, np.load(args.peak, allow_pickle=False))
    else:
        from load_trial import demo

        _, y, m, g = demo()
        res = summary(pred, y, m, np.arange(len(y)) // 20, g, level="4", b=100)
        res["sample"] = "Synthetic demonstration"
    Path(args.out).write_text(encode(res), encoding="utf8")
    print("Evaluation rows:", res["n"], "events:", res["pos"], "groups:", res["groups"])
