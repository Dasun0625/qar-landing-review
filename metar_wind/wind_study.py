"""Evaluate the incremental information of a matched METAR wind speed."""

import os

for v in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[v] = "1"
import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor as Boost
from scipy.stats import spearmanr
from wind_inputs import LAGS, pair_windows, read_matrix, synthetic, weather
import argparse
from scipy.stats import pearsonr


def score(tr, te, t, rich=False, nonlin=False):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(tr[["idx"]])
    cols = ["w" + str(t), "v" + str(t), "last" + str(t)]
    if rich:
        cols += [v + str(k) for k in LAGS if k > t for v in ("w", "v", "last")]
    y = te.w5.to_numpy()
    pred = {}

    def block(df, extra):
        return np.column_stack(
            [enc.transform(df[["idx"]]), df[["sin", "cos"] + extra].to_numpy()]
        )

    for name, extra in [
        ("base", []),
        ("met", ["met"]),
        ("qar", cols),
        ("joint", cols + ["met"]),
    ]:
        model = (
            Boost(
                max_iter=100,
                max_leaf_nodes=7,
                min_samples_leaf=40,
                learning_rate=0.05,
                l2_regularization=3,
                random_state=531,
                early_stopping=False,
            )
            if nonlin
            else LinearRegression()
        )
        model.fit(block(tr, extra), tr.w5)
        pred[name] = np.maximum(0, model.predict(block(te, extra)))
        if name == "joint":
            coeff = float(model.coef_[-1]) if not nonlin else None
    pred["persist"] = te["w" + str(t)].to_numpy()
    return pred, y, coeff


def residual_corr(tr, te, t):
    """Out-of-sample associations of the two untruncated regression residuals."""
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(tr[["idx"]])
    cols = ["sin", "cos", f"w{t}", f"v{t}", f"last{t}"]

    def inputs(d):
        return np.column_stack([enc.transform(d[["idx"]]), d[cols].to_numpy()])

    model = LinearRegression().fit(inputs(tr), tr[["met", "w5"]])
    e = te[["met", "w5"]].to_numpy() - model.predict(inputs(te))
    return float(pearsonr(e[:, 0], e[:, 1]).statistic)


def paired(y, preds, days, seed=8080):
    _, id = np.unique(days, return_inverse=True)
    n = 1 + id.max()
    err = {k: np.abs(v - y) for k, v in preds.items()}
    dif = err["qar"] - err["joint"]
    w = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, size=2000)
    samples = (w @ np.bincount(id, weights=dif)) / (w @ np.bincount(id))
    if not err["qar"].sum():
        raise ValueError("Undefined skill for perfect QAR prediction")
    mae = {k: float(v.mean()) for k, v in err.items()}
    return dict(
        mae=mae,
        delta=dif.mean(),
        skill=100 * dif.mean() / mae["qar"],
        ci=np.percentile(samples, [2.5, 97.5]).tolist(),
        rmse={k: float(np.mean(v**2) ** 0.5) for k, v in err.items()},
        delta_days=int((np.bincount(id, weights=dif) > 0).sum()),
        days=int(n),
    )


def evaluate(df, mo, rich=False, nonlin=False, lags=LAGS):
    train = df[df.month < mo]
    test = df[df.month == mo]
    if train.empty or test.empty or set(train.day) & set(test.day):
        raise ValueError("Invalid train/test split")
    out = {
        "ntrain": len(train),
        "ntest": len(test),
        "nsites": test.idx.nunique(),
        "unseen": int((~test.idx.isin(train.idx)).sum()),
        "observations": (
            test[["idx", "valid"]].drop_duplicates().shape[0]
            if "valid" in test
            else None
        ),
        "mae_by_lag": {},
    }
    for t in lags:
        pred, y, coeff = score(train, test, t, rich, nonlin)
        row = paired(y, pred, test.day)
        row["beta"] = coeff
        if not rich and not nonlin:
            row["residual_corr"] = residual_corr(train, test, t)
            row["rank_corr"] = spearmanr(test["w" + str(t)], y).statistic
            gain = abs(pred["qar"] - y) - abs(pred["joint"] - y)
            row["share_improved"] = np.mean(gain > 0)
            row["gain_percentiles"] = np.percentile(gain, [10, 25, 50, 75, 90]).tolist()
        if t == 60:
            dif = abs(pred["qar"] - y) - abs(pred["joint"] - y)
            g = (
                pd.DataFrame({"station": test.idx, "gain": dif})
                .groupby("station")
                .gain.agg(["mean", "size"])
            )
            row["sites20"] = g[g["size"] >= 20].shape[0]
            row["sites20_gain"] = int((g.loc[g["size"] >= 20, "mean"] > 0).sum())
            row["macro"] = g["mean"].mean()
            row["corr_met"] = spearmanr(test.met, test.w5).statistic
            row["corr_qar"] = spearmanr(test.w60, test.w5).statistic
        out["mae_by_lag"][str(t)] = row
    return out


def shuffle_by_month(df, mo, reps=200):
    rng = np.random.default_rng(4478)
    # Group order matters for the exact seeded random sequence.
    station = "station" if "station" in df else "idx"
    groups = df.groupby(["month", station]).indices
    out = []
    x = df.met.to_numpy()
    for _ in range(reps):
        # Shuffle only the time association within a calendar month and airport.
        perm = x.copy()
        for ix in groups.values():
            perm[ix] = rng.permutation(x[ix])
        d = df.assign(met=perm)
        pred, y, _ = score(d[d.month < mo], d[d.month == mo], 60)
        out.append(np.mean(abs(pred["qar"] - y) - abs(pred["joint"] - y)))
    return [float(np.mean(out)), *np.percentile(out, [2.5, 97.5]).tolist()]


def contrast(d, mo):
    train = d[d.month < mo]
    test = d[d.month == mo]
    _, gr = np.unique(test.day, return_inverse=True)
    u = len(np.unique(gr))
    w = np.random.default_rng(8080).multinomial(u, np.ones(u) / u, size=2000)
    den = w @ np.bincount(gr)
    means = []
    boots = []
    perc = []
    pboots = []
    for t in LAGS:
        pred, y, _ = score(train, test, t)
        e = abs(y - pred["qar"])
        gain = e - abs(y - pred["joint"])
        a = w @ np.bincount(gr, weights=gain)
        b = w @ np.bincount(gr, weights=e)
        means.append(gain.mean())
        boots.append(a / den)
        if np.any(b == 0):
            raise ValueError("Zero baseline error in bootstrap")
        perc.append(100 * gain.mean() / e.mean())
        pboots.append(100 * a / b)
    return dict(
        absdiff=means[0] - means[-1],
        ci=np.percentile(boots[0] - boots[-1], [2.5, 97.5]).tolist(),
        diffpp=perc[0] - perc[-1],
        ci_pp=np.percentile(pboots[0] - pboots[-1], [2.5, 97.5]).tolist(),
        skillci=np.percentile(pboots, [2.5, 97.5], axis=1).T.tolist(),
    )


def leave_one_airport(d, mo):
    a = d[d.month < mo]
    b = d[d.month == mo]
    out = {}
    for t in LAGS:
        runs = []
        for k in b.idx.unique():
            tr = a[a.idx != k]
            if tr.empty:
                return None
            te = b[b.idx == k]
            p, y, _ = score(tr, te, t)
            runs.append(
                pd.DataFrame(
                    {"day": te.day, "qar": p["qar"], "joint": p["joint"], "y": y}
                )
            )
        frame = pd.concat(runs)
        out[str(t)] = paired(
            frame.y.to_numpy(),
            {k: frame[k].to_numpy() for k in ["qar", "joint"]},
            frame.day,
        )
    return out


def design(d, checks=False):
    mo = int(d.month.max())
    r = {"validation": evaluate(d, mo), "contrast": contrast(d, mo)}
    if checks:
        r["previous_month"] = evaluate(d, sorted(d.month.unique())[1])
        r["rich"] = evaluate(d, mo, rich=True)
        r["nonlinear"] = evaluate(d, mo, nonlin=True)
        reduced = d[d.idx != d.idx.value_counts().idxmax()]
        if reduced.month.nunique() == 3:
            r["remove_largest"] = evaluate(reduced, mo)
        r["unseen"] = leave_one_airport(d, mo)
        r["permutation"] = shuffle_by_month(d, mo)
        r["without_clock"] = {
            t: evaluate(d.assign(sin=0.0, cos=0.0), mo, lags=[t])["mae_by_lag"][str(t)][
                "skill"
            ]
            for t in LAGS
        }
    return r


def align_reference(base, new):
    keys = ["ts", "station"]
    q = base[keys + ["valid", "idx"]].merge(
        new, on=keys, validate="1:1", suffixes=["_fixed", ""]
    )
    q["idx"] = q.idx_fixed
    return q


def timing_sensitivity(d, flights, rain):
    mo = int(d.month.max())
    r = {"updated": {}, "shift": {}, "cut_clock": {}}
    for lag in [0, 20]:
        r[f"buffer{lag}"] = evaluate(pair_windows(flights, rain, buffer=lag), mo)
    for t in LAGS:
        q = align_reference(d, pair_windows(flights, rain, cutoff=t))
        x = evaluate(q, mo, lags=[t])
        x["changed"] = int((q.valid != q.valid_fixed).sum())
        r["updated"][str(t)] = x
        cut = d.ts - pd.Timedelta(seconds=t)
        theta = 2 * np.pi * (cut.dt.hour * 60 + cut.dt.minute) / 1440
        r["cut_clock"][str(t)] = evaluate(
            d.assign(sin=np.sin(theta), cos=np.cos(theta)), mo, lags=[t]
        )["mae_by_lag"][str(t)]["skill"]
    gaps = [0, 30, 60, 120, 180, 360, 720, 1440]
    common = d.copy()
    for gap in gaps:
        sub = pair_windows(flights, rain, extra=gap)
        join = sub[["ts", "station", "met", "age"]].rename(
            columns={"met": f"m{gap}", "age": f"a{gap}"}
        )
        common = common.merge(join, on=["station", "ts"], validate="1:1")
    if not np.allclose(common.m0, common.met):
        raise ValueError("Unexpected mismatch at zero shift")
    for gap in gaps:
        x = evaluate(common.assign(met=common[f"m{gap}"]), mo, lags=(120, 60, 20))
        x["median_age"] = common[f"a{gap}"].median()
        r["shift"][str(gap)] = x
    return r


def encode(x):
    if isinstance(x, dict):
        return {str(k): encode(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [encode(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument(
        "--input",
        type=Path,
        help="Matrix file or directory containing designYYYY.npz files",
    )
    opt.add_argument(
        "--flights",
        type=Path,
        help="Single-year CSV with complete windows and UTC times",
    )
    parser.add_argument(
        "--weather", type=Path, help="METAR CSV with station, valid and metar columns"
    )
    parser.add_argument("--out", type=Path, default=Path("wind_results.json"))
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    if bool(args.flights) != bool(args.weather):
        parser.error("Use --flights and --weather together")
    checks = not args.primary_only
    if args.input:
        paths = (
            sorted(args.input.glob("design[0-9][0-9][0-9][0-9].npz"))
            if args.input.is_dir()
            else [args.input]
        )
        if not paths:
            parser.error("No design matrices found")
        result = {"mode": "matrix", "runs": {}}
        for p in paths:
            d = read_matrix(p)
            result["runs"][p.stem] = design(d, checks=checks and p == paths[-1])
    else:
        if args.flights:
            f = pd.read_csv(args.flights)
            rain = weather(pd.read_csv(args.weather))
            mode = "matched"
        else:
            f, rain = synthetic()
            mode = "synthetic"
        d = pair_windows(f, rain)
        result = {"mode": mode, "runs": {"trial": design(d, checks=checks)}}
        if checks:
            result["timing"] = timing_sensitivity(d, f, rain)
    if args.out.suffix.lower() != ".json":
        parser.error("Output must be a .json file")
    args.out.write_text(
        json.dumps(encode(result), indent=2, allow_nan=False), encoding="utf8"
    )
    print(result["mode"], "results written to", args.out)
    for key, run in result["runs"].items():
        val = run["validation"]
        print(
            key,
            "train/test",
            val["ntrain"],
            val["ntest"],
            "skill (%)",
            [round(q["skill"], 3) for q in val["mae_by_lag"].values()],
        )


if __name__ == "__main__":
    main()
