"""Paired leave-one-trajectory-out uncertainty with fixed shrinkage."""

import numpy as np
from fit import gram, opts, quadratic, train
from study import summary
from systems import Data, errors, ref


def run(k):
    D = Data(k)
    a = summary(k)
    ix = sorted(set(a["final"]))
    opts2 = [opts[i] for i in ix]
    I = np.arange(D.n)
    _, J, _ = D.train(I)
    # Recompute every covariance and estimate upon deletion, holding model and selected shrinkage fixed.
    C = []
    E = []
    F = []
    for i in range(D.n):
        f = train(D, np.delete(I, i), opts2)
        C.append(f[0])
        E.append([errors(c, f[3]) for c in f[0]])
        # Fixed weights as in Fig. 2f
        B = D.sys(np.delete(D.a, i, axis=0).mean(0), f[3]).reshape(D.nrow, -1)
        F0 = []
        for j, (m, alpha) in zip(ix, opts2):
            U = J @ np.r_[a["c"][j], -1.0]
            v = D.floor(np.sum((J[:, :, -1] if j == 0 else U) ** 2, 0))
            G = gram(B, U, v, m, alpha, D.l)
            F0.append(quadratic(G[:-1, :-1], G[:-1, -1], f[3]))
        F.append(F0)

    def se(F):
        return np.std(F, axis=0) * np.sqrt(D.n - 1)

    ce = se(C)
    fe = se(F)
    err = se(E)
    np.savez("jack_" + k, ix=ix, ce=ce, fe=fe, err=err, C=C, E=E, F=F)
    if D.d:
        print("paper se max discrepancy", abs(fe[0] - ref["cse"]).max())
        np.testing.assert_allclose(fe[0], ref["cse"], atol=1e-11)
        dev = a["c"][ix, :15] - ref["csym"][:15]
        print(
            "outside fixed 1 SE",
            np.sum(abs(dev) > fe[:, :15], 1),
            "refit",
            np.sum(abs(dev) > ce[:, :15], 1),
            "outside 2 SE",
            np.sum(abs(dev) > 2 * ce[:, :15], 1),
        )
        print(
            "improved count",
            np.sum(abs(dev) < abs(dev[0]), 1),
            "worst",
            np.max(abs(dev / fe[:, :15]), 1),
        )
    else:
        print(
            k,
            "errors and jackknife changes (percentage points)",
            np.column_stack([a["fiterr"][ix, -1], err[:, -1]]) * 100,
        )
    print(
        k,
        ix,
        "paired SE for field changes %",
        np.round(100 * se(np.array(E) - np.array(E)[:, 0:1]), 4).tolist(),
    )


if __name__ == "__main__":
    for k in ("d", "s"):
        run(k)
