"""d/s denote the two derivative fits. Numeric suffixes are integrated strides.
si uses 24 integrated lags at unit stride. sw is the slow-observable fit at the coarsest spin interval.
"""

import numpy as np


def summary(k, seed=0):
    with np.load(f"results/{k}_{seed}/summary.npz") as f:
        return {key: f[key] for key in f.files}


seeds = [0, 203, 419, 501, 612, 728, 811, 935, 1010, 1103, 1208]
keys = [
    "d",
    "d1",
    "d2",
    "d5",
    "d10",
    "d20",
    "d50",
    "s",
    "si",
    "s1",
    "s2",
    "s4",
    "s8",
    "sw",
]
dt = [
    0.01,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.5,
    0.0365,
    0.0365,
    0.0365,
    0.073,
    0.146,
    0.292,
    0.584,
]


def drift(c):
    x = np.r_[c, 1]
    return np.sqrt(x @ np.load("drift.npy") @ x)


def row(k):
    a = summary(k)
    i = a["final"]
    f = a["fiterr"][i]
    return f[:, :3] if k[0] == "d" else np.c_[f[:, :2], [drift(c) for c in a["c"][i]]]


def cv(k, seed):
    a = summary(k, seed)
    v = a["outer"].mean(0)
    return 100 * (v / v[0] - 1)


def splits(k):
    return np.array([cv(k, seed) for seed in seeds])
