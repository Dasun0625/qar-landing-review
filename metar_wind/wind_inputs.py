"""Window extraction, METAR alignment and anonymous matrix input."""

from pathlib import Path
import numpy as np
import pandas as pd

LAGS = (120, 90, 60, 45, 30, 20)
FEATURES = ["w5"] + [f"{name}{t}" for t in LAGS for name in ("w", "last", "v")]
COLUMNS = FEATURES + ["idx", "sin", "cos", "month", "age", "met"]


def extract_window(seconds, wind, state):
    """Use one row per second. Wind is NaN between samples. Return None for unusable records."""
    time = pd.to_datetime(seconds, utc=True)
    values = np.asarray(wind, dtype=float)
    mode = np.asarray(state)
    if not (len(time) == len(values) == len(mode)):
        raise ValueError("Input lengths differ")
    crossings = np.flatnonzero((mode[1:] == "GROUND") & (mode[:-1] == "AIR")) + 1
    if not len(crossings):
        return None
    at = crossings[np.r_[True, np.diff(crossings) > 60]][-1]
    prefix = time[max(at - 131, 0) : at + 1]
    if prefix.isna().any() or not np.all(np.diff(prefix) == pd.Timedelta(seconds=1)):
        return None
    record = {"ts": time[at]}
    for lag in (*LAGS, 5):
        w = values[max(0, at - lag - 11) : max(0, at - lag + 1)]
        w = w[~np.isnan(w)]
        if len(w) != 3 or not np.all((0 <= w) & (w <= 75)):
            return None
        record[f"w{lag}"] = w.mean()
        if lag != 5:
            record[f"last{lag}"] = w[-1]
            record[f"v{lag}"] = np.ptp(w)
    return record


def weather(raw):
    """Return the first prevailing wind speed, ignoring gusts, normalized to m/s."""
    x = raw[["station", "valid", "metar"]].copy()
    x["valid"] = pd.to_datetime(x.valid, utc=True)
    if x.duplicated(["station", "valid"]).any():
        raise ValueError("Deduplicate station and time first")
    code = x.metar.str.extract(r"\b([A-Z]{4})\s+\d{6}Z\b")[0]
    speed = x.metar.str.extract(r"\b(?:\d{3}|VRB)(\d{2,3})(?:G\d{2,3})?(MPS|KT)\b")
    x["met"] = pd.to_numeric(speed[0]) * speed[1].map({"MPS": 1.0, "KT": 1852 / 3600})
    ok = code.eq(x.station) & x.met.between(0, 60) & x.valid.notna()
    return x.loc[ok, ["valid", "met", "station"]].sort_values("valid")


def valid(df):
    if df.empty:
        raise ValueError("No complete samples")
    if not np.isfinite(df[COLUMNS].to_numpy(dtype=float)).all() or df.day.isna().any():
        raise ValueError("Missing or non-finite data")
    if (
        not (df[["idx", "month", "day"]] % 1 == 0).all().all()
        or not df.month.between(1, 12).all()
    ):
        raise ValueError("Expected integer station, day and month codes")
    if df.groupby("day").month.nunique().max() > 1:
        raise ValueError("Each day must belong to one month")
    if (
        not ((df[FEATURES] >= 0) & (df[FEATURES] <= 75)).all().all()
        or not df.met.between(0, 60).all()
    ):
        raise ValueError("Wind outside study screening limits")
    if df.month.nunique() != 3:
        raise ValueError("Expected three distinct months in a single year")
    return df


def read_matrix(path):
    """Load the aggregate-feature matrix with no pickle deserialization."""
    with np.load(path, allow_pickle=False) as z:
        names = z["names"].tolist()
        if len(set(names)) != len(names) or not set(COLUMNS) <= set(names):
            raise ValueError("Missing or duplicate columns")
        x = pd.DataFrame(z["data"], columns=names)[COLUMNS].copy()
        x["day"] = z["day"]
    if not x.age.between(10, 90).all():
        raise ValueError("Unexpected age in primary design")
    return valid(x)


def pair_windows(flights, reports, cutoff=120, buffer=10, extra=0):
    """reports must have been parsed by weather(). Retain a backward-only 80-min search for shifted data."""
    if not (cutoff in LAGS and 0 <= buffer <= 90 and extra >= 0):
        raise ValueError("Invalid timing")
    x = flights[["station", "ts"] + FEATURES].dropna().copy()
    x["ts"] = pd.to_datetime(x.ts, utc=True)
    if x.ts.dt.year.nunique() != 1:
        raise ValueError("Supply one year per file")
    if x.duplicated(["station", "ts"]).any():
        raise ValueError("Duplicate station and flight time")
    x["until"] = x.ts - pd.Timedelta(seconds=cutoff, minutes=buffer + extra)
    out = pd.merge_asof(
        x.sort_values("until"),
        reports.sort_values("valid"),
        left_on="until",
        right_on="valid",
        by="station",
        direction="backward",
        tolerance=pd.Timedelta(minutes=90 - buffer),
    )
    out = out.dropna(subset=["valid", "met"]).reset_index(drop=True)
    out["age"] = (out.ts - out.valid).dt.total_seconds() / 60 - cutoff / 60
    out["idx"] = pd.factorize(out.station)[0]
    out["day"] = pd.factorize(out.ts.dt.floor("D"))[0]
    out["month"] = out.ts.dt.month
    h = out.ts.dt.hour + out.ts.dt.minute / 60
    out["sin"] = np.sin(2 * np.pi * h / 24)
    out["cos"] = np.cos(2 * np.pi * h / 24)
    return valid(out)


def synthetic(seed=52):
    """Independent toy data only. Not fitted to any observed distribution."""
    rng = np.random.default_rng(seed)
    periods = pd.date_range(
        "2001-01-01", "2001-04-01", freq="h", inclusive="left", tz="UTC"
    )
    sites = ["XAAA", "XBBB", "XCCC", "XDDD"]
    rows = []
    reports = []
    for j, site in enumerate(sites):
        latent = (
            4.0
            + j
            + 1.4 * np.sin(2 * np.pi * periods.hour.to_numpy() / 24)
            + rng.normal(0, 1.7, len(periods))
        )
        latent = np.clip(latent, 0, 15)
        for hour, m in zip(periods, latent):
            reports.append(
                (site, hour, f"{site} {hour:%d%H%M}Z 280{int(round(m)):02d}MPS CAVOK")
            )
        for k in np.arange(0, len(periods), 8):
            ts = periods[k] + pd.Timedelta(minutes=int(rng.integers(15, 60)))
            times = pd.date_range(end=ts, periods=132, freq="s")
            state = ["AIR"] * 131 + ["GROUND"]
            wind = np.full(132, np.nan)
            phase = int(rng.integers(4))
            ids = np.arange(phase, 132, 4)
            z = 1.5 * latent[k] + rng.normal(0, 1.2)
            wind[ids] = np.maximum(0, z + rng.normal(0, 1 + 0.04 * (131 - ids)))
            row = extract_window(times, wind, state)
            row["station"] = site
            rows.append(row)
    return pd.DataFrame(rows), weather(
        pd.DataFrame(reports, columns=["station", "valid", "metar"])
    )
