#!/usr/bin/env python
"""Data-only integration-by-parts test of a conditional score. For test fields h(x0) e_i and future
observables psi_m, integration by parts in x0 of the pair density gives

    T = < psi_m(x_t) [ q_i h + d_i h ](x_0) > = 0,      q = s + s_{t|0},

and S is the same average with s_{t|0} = 0. Per lag: R = |T| / |S| pooled over psi_m and i, and Z = |T| / se(T)
with standard errors from 20 batch means.

2D: psi = monomials of degree 1-3 of x_t, h = 1, x, y.
Spin: per site i (translation average), psi = m_{i,a}(t), m_{i+1,a}(t), rho_i(t), m_{i,z}(t)^2; h = 1, m_{i,a}(x0)
for the component of the same site.

    python cond_diagnostics.py SYSTEM STAT.h5 COND.h5 REPORT.txt
"""
import sys

if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)
import numpy as np
import mlx.core as mx

import data as D

system, stat_path, cond_path, report = sys.argv[1:5]
stat, _ = D.load_model(stat_path)
cond, cmeta = D.load_model(cond_path)
A, dt = D.load_states(system, 1)
K, T = A.shape[0], A.shape[1]
rng = np.random.default_rng(2)
if system == "2d":
    lags = [l for l in [1, 3, 5, 10, 20, 30, 50, 75, 100, 150] if cmeta["lag_min"] <= l <= cmeta["lag_max"]]
    npairs = 800_000
else:
    lags = [l for l in [1, 2, 4, 7, 10, 14, 19, 24] if cmeta["lag_min"] <= l <= cmeta["lag_max"]]
    npairs = 200_000
nb = 20
sfun = mx.compile(lambda X: stat.evaluate(X, need=1)[1])
cfun = mx.compile(lambda x0, xt, t: cond.evaluate(x0, xt, t, need=1)[1])


def evaluate(x0, xt, t):
    s = np.empty_like(x0); c = np.empty_like(x0)
    for b in range(0, len(x0), 16384):
        X0 = mx.array(x0[b:b + 16384]); XT = mx.array(xt[b:b + 16384]); tt = mx.array(t[b:b + 16384])
        s[b:b + 16384] = np.array(sfun(X0)); c[b:b + 16384] = np.array(cfun(X0, XT, tt))
    return s.astype(np.float64), c.astype(np.float64)


lines = []
pooled = {}; pooled_ref = {}
LAG_REF = 3 if system == "2d" else 7          # pooled evaluation windows (2D: 0.03..1.5; spin: t >= 0.256)
for lag in lags:
    k = rng.integers(0, K, npairs); s0 = rng.integers(0, T - lag, npairs)
    x0 = A[k, s0]; xt = A[k, s0 + lag]; t = np.full(npairs, lag * dt, dtype=np.float32)
    s, c = evaluate(x0, xt, t)
    q = s + c
    X0 = x0.astype(np.float64); XT = xt.astype(np.float64)
    if system == "2d":
        X0 = X0[:, 0, :]; XT = XT[:, 0, :]; q = q[:, 0, :]; s = s[:, 0, :]
        psis = [XT[:, 0] ** a * XT[:, 1] ** b for (a, b) in [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]]
        hs = {"h=1": (np.ones(npairs), [np.zeros(npairs), np.zeros(npairs)]),
              "h=x": (X0[:, 0], [np.ones(npairs), np.zeros(npairs)]),
              "h=y": (X0[:, 1], [np.zeros(npairs), np.ones(npairs)])}
        terms = {}
        for hn, (hv, dh) in hs.items():
            terms[hn] = [(pv * (q[:, i] * hv + dh[i]), pv * (s[:, i] * hv + dh[i])) for pv in psis for i in range(2)]
    else:
        N = X0.shape[1]
        terms = {"h=1": [], "h=m": []}
        for i in range(N):
            ip = (i + 1) % N
            mt = XT[:, i]; mn = XT[:, ip]
            psis = [mt[:, 0], mt[:, 1], mt[:, 2], mn[:, 0], mn[:, 1], mn[:, 2], np.sum(mt * mt, -1), mt[:, 2] ** 2]
            for pv in psis:
                for a in range(3):
                    terms["h=1"].append((pv * q[:, i, a], pv * s[:, i, a]))
                    hv = X0[:, i, a]
                    terms["h=m"].append((pv * (q[:, i, a] * hv + 1.0), pv * (s[:, i, a] * hv + 1.0)))
    row = []
    for hn, lst in terms.items():
        nT = nS = nE = 0.0
        for ft, fs in lst:
            Tm = ft.mean(); Sm = fs.mean()
            bt = ft[: nb * (npairs // nb)].reshape(nb, -1).mean(1)
            nT += Tm ** 2; nS += Sm ** 2; nE += bt.var(ddof=1) / nb
        P = pooled.setdefault(hn, [0.0, 0.0, 0.0]); P[0] += nT; P[1] += nS; P[2] += nE
        if lag >= LAG_REF:
            P = pooled_ref.setdefault(hn, [0.0, 0.0, 0.0]); P[0] += nT; P[1] += nS; P[2] += nE
        row.append(f"{hn}: R {np.sqrt(nT / nS):6.3f} Z {np.sqrt(nT / nE):6.1f}")
    lines.append(f"t = {lag * dt:6.3f} | " + " | ".join(row))
    print(lines[-1], flush=True)
lines.append("pooled | " + " | ".join(f"{hn}: R {np.sqrt(P[0] / P[1]):.3f} Z {np.sqrt(P[0] / P[2]):.1f}" for hn, P in pooled.items()))
lines.append(f"pooled over lags >= {LAG_REF} | " + " | ".join(f"{hn}: R {np.sqrt(P[0] / P[1]):.3f} Z {np.sqrt(P[0] / P[2]):.1f}" for hn, P in pooled_ref.items()))
lines.append("R = |T|/|S| pooled over psi_m and components; Z = |T|/se(T) (20 batch means)")
with open(report, "w") as f:
    f.write(f"conditional score {cond_path}\nstationary score {stat_path}\n" + "\n".join(lines) + "\n")
print(lines[-3], flush=True); print(lines[-2], flush=True)
