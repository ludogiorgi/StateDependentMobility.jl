"""Feasible GLS, constrained quadratic solves and nested trajectory validation."""

import os
import sys
import time
from itertools import combinations

import clarabel as cl
import numpy as np
from scipy import sparse
from systems import Data, errors, mineig, support

# alpha is the diagonal fraction. alpha=1 recovers residual-diagonal.
grid = [1.0, 0.99, 0.95, 0.8, 0.5, 0.2, 0.05, 0.01]
opts = [("base", 1.0), ("diag", 1.0)] + [
    (m, f) for m in ("block", "full") for f in grid[1:]
]
methods = ["base", "diag", "block", "full"]
ix = [[0], [1], [1] + list(range(2, 9)), [1] + list(range(9, 16))]


def quadratic(H, g, p, spin_psd=True):
    c = np.linalg.solve(H, g)
    if len(c) == 4 and (not spin_psd or mineig(c, p) >= 0):
        return c
    if len(c) == 20 and mineig(c, p).min() >= 0.001:
        return c
    settings = cl.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 150
    settings.tol_gap_abs = 1e-11
    settings.tol_gap_rel = 1e-11
    settings.tol_feas = 1e-11
    scale = np.median(np.diag(H)) * 0.01
    sol = None
    active = set()
    for i in range(64):
        if len(c) == 4:
            A = -np.array([[1.0, 0, 0, 0], [1, 3, 0, 0], [1, 3, 0, 3]])
            b = np.zeros(3)
            cones = [cl.NonnegativeConeT(3)]
        else:
            eg = mineig(c, p)
            if eg.min() >= 0.001 - 1e-8:
                return c
            active.update(np.argsort(eg)[:16] if i == 0 else np.where(eg < 0.001)[0])
            if i > 6:
                scale *= 2
            h = support[sorted(active)]
            A = np.zeros((len(h), 3, 20))
            A[:, 0, 0:15:3] = A[:, 0, 1:15:3] = -h
            A[:, 1, 0:15:3] = -h
            A[:, 1, 1:15:3] = h
            A[:, 2, 2:15:3] = -2 * h
            A = A.reshape(-1, 20)
            b = np.tile([p[0] + p[3] - 0.002, p[0] - p[3], p[1] + p[2]], len(h))
            cones = [cl.SecondOrderConeT(3) for j in active]
        sol = cl.DefaultSolver(
            sparse.csc_matrix(np.triu(H / scale)),
            -g / scale,
            sparse.csc_matrix(A),
            b,
            cones,
            settings,
        ).solve()
        if str(sol.status) not in ["Solved", "AlmostSolved"]:
            raise RuntimeError(str(sol.status))
        c = np.array(sol.x)
        if len(c) == 4:
            return c
    raise RuntimeError("PSD did not converge")


def gram(Z, U, v, m, alpha, L):
    if alpha == 1:
        return Z.T @ (Z / v[:, None])
    if m == "block":
        r = U.T.reshape(-1, L, len(U))
        M = r @ r.transpose(0, 2, 1)
        M *= 1 - alpha
        M.reshape(-1, L, L)[:, np.arange(L), np.arange(L)] += (
            v - (1 - alpha) * (U * U).sum(0)
        ).reshape(-1, L)
        return Z.T @ np.linalg.solve(M, Z.reshape(-1, L, Z.shape[1])).reshape(Z.shape)
    d = v - (1 - alpha) * (U * U).sum(0)
    r = U * np.sqrt(1 - alpha)
    A = Z / d[:, None]
    z = r @ A
    return Z.T @ A - z.T @ np.linalg.solve(np.eye(len(U)) + (r / d) @ r.T, z)


def train(D, I, choices=opts):
    A, J, p = D.train(I)
    Z = A.reshape(D.nrow, -1)
    vy = D.floor(np.sum(J[:, :, -1] ** 2, 0))

    def solve(G):
        return quadratic(G[:-1, :-1], G[:-1, -1], p, True)

    c0 = solve(Z.T @ (Z / vy[:, None]))
    ret = []
    for m, alpha in choices:
        c = c0
        history = [c]
        tail = []
        if m != "base":
            for step in range(240):
                U = J @ np.r_[c, -1.0]
                v = D.floor(np.sum(U**2, 0))
                G = gram(Z, U, v, m, alpha, D.l)
                new = solve((G + G.T) * 0.5)
                diff = np.linalg.norm(new - c) / np.linalg.norm(c)
                tail.append(diff)
                history.append(new)
                if diff < 1e-7 or (step > 12 and diff < 2e-6):
                    break
                c = new if step < 10 else (new + c) * 0.5
        ret.append(
            (
                history[-1],
                history[min(1, len(history) - 1)],
                len(tail),
                tail[-1] if tail else 0.0,
            )
        )
    return (
        np.stack([f[0] for f in ret]),
        np.stack([f[1] for f in ret]),
        np.array([f[2:] for f in ret]),
        p,
        vy,
    )


def evaluate(D, V, fit):
    cs, _, _, p, vy = fit
    A = D.test(V, p).reshape(D.nrow, -1)
    r = (A[:, :-1] @ cs.T - A[:, [-1]]) ** 2 / vy[:, None]
    sl = slice(D.cut * D.l, None) if D.d else slice(None, D.cut * D.l)
    t = slice(None, D.cut * D.l) if D.d else slice(D.cut * D.l, None)
    return np.stack(
        [r.mean(0), r[sl].mean(0), r[t].mean(0) if D.k != "sw" else r.mean(0)], -1
    )


def select(loss, metric=0):
    return [group[np.argmin(loss[:, group, metric].mean(0))] for group in ix]


def study(k, seed=0):
    # The cyclic partition selects the reported fit. In each outer fold the
    # shrinkage is selected anew, using only the other five groups.
    D = Data(k)
    start = time.time()
    N = D.n
    ids = np.arange(N)
    folds = (
        np.arange(N) % 6
        if seed == 0
        else np.random.default_rng(seed).permutation(N) % 6
    )
    v = [ids[folds == i] for i in range(6)]
    folder = "results/" + k + "_" + str(seed)
    os.makedirs(folder, exist_ok=True)

    def get(leave):
        tag = "".join(map(str, leave)) or "all"
        fn = folder + "/" + tag + ".npz"
        if not os.path.exists(fn):
            fit = train(D, ids[~np.isin(folds, leave)])
            np.savez(fn + ".tmp.npz", *fit)
            os.replace(fn + ".tmp.npz", fn)
        with np.load(fn) as a:
            return [a[key] for key in a.files]

    fit = get([])
    print(
        k,
        "full",
        np.round(np.array([errors(c, fit[3]) for c in fit[0]]) * 100, 4),
        fit[2].max(0),
        round(time.time() - start, 2),
        flush=True,
    )
    trainerr = []
    scores = []
    inner = np.zeros((6, 6, len(opts), 3))
    conv = [fit[2]]
    for i in range(6):
        f = get([i])
        conv.append(f[2])
        scores.append(evaluate(D, v[i], f))
        trainerr.append([errors(c, f[3]) for c in f[0]])
    for i, j in combinations(range(6), 2):
        f = get([i, j])
        conv.append(f[2])
        inner[i, j] = evaluate(D, v[j], f)
        inner[j, i] = evaluate(D, v[i], f)
    sel = np.array([select(np.delete(w, i, axis=0)) for i, w in enumerate(inner)])
    scores = np.array(scores)
    trainerr = np.array(trainerr)
    ids6 = np.arange(6)[:, None]
    final = select(scores)
    outer = scores[ids6, sel]
    ef = trainerr[ids6, sel]
    fiterr = np.array([errors(c, fit[3]) for c in fit[0]])
    print(
        k,
        "selection",
        final,
        sel.tolist(),
        "rel%",
        100 * (outer.mean(0) / outer.mean(0)[0] - 1),
        "cvfield%",
        100 * ef.mean(0),
        "sec",
        time.time() - start,
        "convmax",
        np.max(conv, axis=(0, 1)),
        flush=True,
    )
    np.savez(
        folder + "/summary.npz",
        outer=outer,
        ef=ef,
        sel=sel,
        final=final,
        scores=scores,
        inner=inner,
        trainerr=trainerr,
        fiterr=fiterr,
        c=fit[0],
        p=fit[3],
        one=fit[1],
        conv=conv,
        folds=folds,
    )


if __name__ == "__main__":
    from study import keys, seeds

    for k in sys.argv[1:] or keys:
        for seed in seeds if k in ("d", "s") else [0]:
            study(k, seed)
