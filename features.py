"""Prefix features and deterministic cutoff search on a generic 25-channel array."""

import numpy as np

H = (100, 50, 30, 20, 10)

VS = ["vs", "vs_change2", "vs_avg4", "vs_sd4"]

KIN = [
    "cas",
    "cas_change4",
    "gs",
    "pitch",
    "pitch_change2",
    "pitch_tv4",
    "roll_abs",
    "roll_max",
    "stick_abs",
    "stick_change2",
    "stick_tv4",
    "stick_step",
    "stick_to_pitch",
]

RA = ["height", "height_loss2", "height_loss4", "height_change_rate"]

G = ["g_avg", "g_sd", "g_range", "g_last_avg", "stick_to_g", "pitch_to_g"]

NAMES = VS + KIN + RA + G


def cross(r, h):
    valid = (r[:, :20] > 0) & (r[:, :20] <= h)
    return np.where(valid.any(1), valid.argmax(1), -1)


def cov(a, b):
    return ((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).mean(1)


def windows(x, j):
    # Only first samples in the trigger frame. For VRTG leave an extra 1 s gap.
    i = np.arange(len(x))
    a = x[i[:, None], j[:, None] + np.arange(-4, 1)]
    h = np.fmax(a[:, :, 0], a[:, :, 1]).astype(float)
    vs, cas, gs = [a[:, :, k].astype(float) for k in (2, 3, 4)]
    pitch = a[:, :, [5, 7]].reshape(len(a), 10)[:, :9].astype(float)
    roll = a[:, :, [13, 14]].reshape(len(a), 10)[:, :9].astype(float)
    stick = (
        ((a[:, :, [9, 10]] + a[:, :, [11, 12]]) / 2)
        .reshape(len(a), 10)[:, :9]
        .astype(float)
    )
    load = a[:, :3, 17:25].reshape(len(a), 24).astype(float)
    ds = np.diff(stick, axis=1)
    dp = np.diff(pitch, axis=1)
    dd = np.diff(load.reshape(len(a), 6, 4).mean(-1), axis=1)
    mat = np.column_stack(
        [
            vs[:, -1],
            vs[:, -1] - vs[:, -3],
            vs.mean(1),
            vs.std(1),
            cas[:, -1],
            cas[:, -1] - cas[:, 0],
            gs[:, -1],
            pitch[:, -1],
            pitch[:, -1] - pitch[:, -5],
            abs(dp).sum(1),
            abs(roll[:, -1]),
            abs(roll).max(1),
            abs(stick[:, -1]),
            stick[:, -1] - stick[:, -5],
            abs(ds).sum(1),
            abs(ds).max(1),
            cov(ds[:, :-1], dp[:, 1:]),
            h[:, -1],
            h[:, -3] - h[:, -1],
            h[:, 0] - h[:, -1],
            h[:, 0] - 2 * h[:, -3] + h[:, -1],
            load.mean(1),
            load.std(1),
            np.ptp(load, axis=1),
            load[:, -8:].mean(1),
            cov(ds[:, :5], dd),
            cov(dp[:, :5], dd),
        ]
    )
    assert mat.shape == (len(x), len(NAMES)) and np.isfinite(mat).all()
    return mat.astype("float32")


def build(x):
    """Return a shared cohort mask, trigger indices and 27 features per cutoff."""
    if x.ndim != 3 or x.shape[1:] != (20, 25):
        raise ValueError("Expected N x 20 x 25")
    r = np.fmax(x[:, :, 0], x[:, :, 1])
    ix = np.stack([cross(r, h) for h in H], 1)
    bad = ((r <= 0) | (r >= 4095) | ~np.isfinite(r)).cumsum(1)
    keep = ((ix >= 4) & (bad[np.arange(len(x))[:, None], ix] == 0)).all(1)
    if not keep.any():
        raise ValueError("No complete prefix windows")
    return keep, ix[keep], np.stack([windows(x[keep], j) for j in ix[keep].T], 1)
