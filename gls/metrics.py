import csv
from pathlib import Path

import h5py
import numpy as np
from fit import methods
from study import dt, keys, summary

HERE = Path("forward")
data = dict(np.load(HERE.parent / "obs.npz"))
adj = ["ss_x", "nn_x", "ss_z", "nn_z", "Mz", "rho", "bond", "mz2"]
with h5py.File(HERE / "refs.h5") as f:
    lag = f["t"][()]
    S = np.stack([f["spin"][k][()] for k in adj])
window = [10, 10, 300, 300, 400, 10, 10, 20]
scale = S[[0, 0, 2, 2, 4, 5, 6, 7], 0]


def spinerr(c):
    t = np.arange(c.shape[-1]) * 0.03675
    out = []
    for i, b in enumerate(window):
        u = lag <= b
        out.append(
            np.sqrt(np.mean(((np.interp(lag[u], t, c[i]) - S[i, u]) / scale[i]) ** 2))
        )
    return np.r_[np.mean(out[:4]), np.mean(out[:2]), np.mean(out[2:4]), out]


def twoerr(c):
    err = np.sqrt(np.mean((c - data["c"]) ** 2, axis=-1)) / data["s"]
    return np.array(
        [err[:9, :2].mean(), err[:5, 2:5].mean(), err[9:14, :2].mean(), err[14, -1]]
    )


def read(case, i, seed):
    name = case + "_" + str(i)
    filename = name if seed == 2026 else case + str(seed) + "_" + str(i)
    with (
        np.load(HERE / "results" / (filename + ".npz")) as z,
        np.load(HERE / "input.npz") as bundle,
    ):
        assert np.array_equal(z["coef"], bundle[name])
        is2d = case.startswith("d")
        assert int(z["seed"]) == seed and int(z["n"]) == (10000 if is2d else 13606)
        a = z["c"]
        assert (
            a.shape == ((16, 15, 6, 401) if is2d else (12, 8, 10900))
            and np.isfinite(a).all()
        )
        return a


def errors(case, i, seed=2026):
    a = read(case, i, seed)
    err = twoerr if case.startswith("d") else spinerr
    total = a.sum(0)
    return err(total / len(a)), np.array([err((total - r) / (len(a) - 1)) for r in a])


def run():
    with (HERE / "errors.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "sampling_interval",
                "method",
                "metric",
                "error",
                "baseline",
                "difference",
                "paired_MC_SE",
            ]
        )
        for case, interval in zip(keys, dt):
            labels = (
                ["target", "quadratic", "quartic", "radius2"]
                if case.startswith("d")
                else ["target", "transverse", "longitudinal"] + adj
            )
            sel = summary(case)["final"]
            stats = {i: errors(case, i) for i in set(sel)}
            baseline, base_loo = stats[0]
            for method, i in zip(methods, sel):
                vals, loo = stats[i]
                se = (loo - base_loo).std(0) * np.sqrt(len(loo) - 1)
                for j, label in enumerate(labels):
                    w.writerow(
                        [
                            case,
                            interval,
                            method,
                            label,
                            vals[j],
                            baseline[j],
                            vals[j] - baseline[j],
                            se[j],
                        ]
                    )
    with (HERE / "replication.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "seed_or_summary",
                "metric",
                "baseline",
                "tuned",
                "difference",
                "paired_SE_difference",
            ]
        )
        for case, title in [("d", "2D"), ("s", "spin")]:
            sel = summary(case)["final"][[0, 3]]
            labels = (
                ["target", "quadratic", "quartic", "radius2"]
                if case == "d"
                else ["target", "transverse", "longitudinal"] + adj
            )
            samples = np.array(
                [[errors(case, i, seed)[0] for i in sel] for seed in range(2026, 2031)]
            )
            for j, label in enumerate(labels):
                for seed, (b, t) in enumerate(samples[:, :, j], 2026):
                    w.writerow([title, seed, label, b, t, t - b, ""])
                b, t = samples[:, :, j].mean(0)
                delta = samples[:, 1, j] - samples[:, 0, j]
                w.writerow(
                    [
                        title,
                        "mean_error",
                        label,
                        b,
                        t,
                        t - b,
                        delta.std(ddof=1) / np.sqrt(len(delta)),
                    ]
                )


if __name__ == "__main__":
    run()
