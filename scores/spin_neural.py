#!/usr/bin/env python
"""Neural mobility of the soft-spin chain calibrated with the conditional-score identity (method section and the
"Neural calibration" paragraph of the soft-spin appendix), with the local energy networks of scores/ as stationary and
conditional scores. The calibration method is that of the manuscript:

  initial observables  coordinates m_{i+r,d}
  future observables   the eleven families psi^(a)_i = b_k(rho) m (k = 0, 1, 2), u, T u, P u, C u, a, T a, P a, C a
                       with b_k orthonormal in rho under the data, mean-subtracted
  channels             C_{ac;dr}(t) = N^-1 sum_i <psi~^(a)_{i,c}(t) m~_{i+r,d}(0)>, 11 x 3 x 3 x 12 = 1188
  targets              y(t) = Cdot(t) - <psi~(t) (Phi^T s)(0)>; Cdot by local cubic fits with the truncated Gaussian
                       kernel (bandwidth h = bw dt); Phi = -Cdot_xx(0+) from the one-sided fit with h = dt, onsite and
                       rotation-averaged
  operator             A_t[dM] = -<psi~(t) (dM(x_0)^T s_{t|0})>, dM = M_theta - Phi
  network              shared by all sites, input (z_{i-1}, z_i, z_{i+1}, |z_i|^2), 4 x 256 swish, 9 outputs:
                       M_i = L L^T + [k]_x, L = 0.40 tril(softplus diagonal) + 1e-5 I, k = 7.60 y_{7:9}; initialized at Phi
  loss                 mean over channels and fitted lags of (A - y)^2 / rms(y)^2, no mean penalty
  selection            simulated target correlations of saved checkpoints (forward stage)

    python spin_neural.py prepare  OUT [--q Q] [--stat STAT.h5] [--cond COND.h5] [--bw 3] [--stride 2]
    python spin_neural.py train    OUT [--epochs E] [--lr LR] ...
    python spin_neural.py evaluate OUT CKPT.npz
    python spin_neural.py forward  OUT CKPT.npz OUT.h5 [--nrun 288] [--T 500] [--burn 50]
"""
import os
os.environ.setdefault("MLX_ENABLE_TF32", "0")
import argparse
import json
import math
import time
from functools import partial

import numpy as np
import h5py
import mlx.core as mx
mx.set_cache_limit(int(float(os.environ.get("MLX_CACHE_GB", "4")) * 2 ** 30))   # freed buffers kept by MLX
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten, tree_map

import data as D

FAMILIES = ["rb0", "rb1", "rb2", "u", "Tu", "Pu", "Cu", "a", "Ta", "Pa", "Ca"]
NF = len(FAMILIES)
SYM_SCALE, SKEW_SCALE, SYM_FLOOR = 0.40, 7.60, 1e-5
EZ = mx.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------------------------------------------------
# observables and channels
# ---------------------------------------------------------------------------------------------------------------------
def cross(a, b):
    return mx.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def psi_families(X, Rb):
    """The eleven families at X (..., N, 3): (..., N, 11, 3), as expanded_score_term_observables."""
    r2 = mx.sum(X * X, axis=-1, keepdims=True)
    lap = mx.roll(X, 1, axis=-2) + mx.roll(X, -1, axis=-2) - 2 * X
    mono = (1.0, r2, r2 * r2)
    rb = [float(Rb[k, 0]) * mono[0] + float(Rb[k, 1]) * mono[1] + float(Rb[k, 2]) * mono[2] for k in range(3)]
    udot = mx.sum(X * lap, axis=-1, keepdims=True)
    an = X * EZ
    adot = X[..., 2:3] ** 2
    fams = [rb[0] * X, rb[1] * X, rb[2] * X, lap, r2 * lap - X * udot, X * udot, cross(X, lap),
            an, r2 * an - X * adot, X * adot, cross(X, an)]
    return mx.stack(fams, axis=-2)


def site_corr(F, G):
    """sum_p N^-1 sum_i F[p, i, :] G[p, (i + r) % N, :] for r = 0..N-1: (N_r, kF, kG) (sum over pairs p)."""
    P, N, kF = F.shape
    kG = G.shape[-1]
    M = (F.reshape(P, N * kF).T @ G.reshape(P, N * kG)).reshape(N, kF, N, kG).transpose(0, 2, 1, 3)
    ii = mx.arange(N)[None, :]
    jj = (ii + mx.arange(N)[:, None]) % N
    return mx.sum(M[ii, jj], axis=1) / N                       # (r, kF, kG)


def local_cubic_weights(lags, center, hl, one_sided=False):
    """Weights w_l with Cdot(center) = sum_l w_l C(l) / dt: local cubic in v = (l - center) / hl, kernel exp(-v^2/2) on
    |v| <= 4, derivative alpha_1 / h (appendix on local-polynomial estimation)."""
    v = (np.asarray(lags, float) - center) / hl
    keep = np.abs(v) <= 4 + 1e-12
    if one_sided:
        keep &= v >= 0
    v = v[keep]
    W = np.exp(-v ** 2 / 2)
    X = np.stack([np.ones_like(v), v, v ** 2 / 2, v ** 3 / 6], axis=1)
    coef = np.linalg.solve(X.T @ (W[:, None] * X), (X * W[:, None]).T)      # (4, n)
    w = np.zeros(len(lags))
    w[np.flatnonzero(keep)] = coef[1] / hl
    return w


# ---------------------------------------------------------------------------------------------------------------------
# mobility models
# ---------------------------------------------------------------------------------------------------------------------
_EPS = np.zeros((3, 3, 3), np.float32)
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _EPS[_i, _j, _k], _EPS[_i, _k, _j] = 1.0, -1.0
EPS = mx.array(_EPS)
# unit matrices of the lower-triangular entries (1,1), (2,1), (2,2), (3,1), (3,2), (3,3)
_TRI = np.zeros((6, 3, 3), np.float32)
for _n, (_i, _j) in enumerate(((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))):
    _TRI[_n, _i, _j] = 1.0
TRI = mx.array(_TRI)


def skew(k):
    """[k]_x with [k]_x v = k x v, built arithmetically (stacking zeros breaks multi-step mx.compile)."""
    return -mx.einsum("cde,...e->...cd", EPS, k)


def lower(entries):
    """Lower-triangular matrices from the six entries (..., 6)."""
    return mx.einsum("...n,ncd->...cd", entries, TRI)


def neighbours(X):
    """X_{i-1} and X_{i+1} on the ring by slicing (identical mx.roll nodes in the score and mobility graphs trip
    mx.compile across unrolled steps)."""
    return (mx.concatenate([X[..., -1:, :], X[..., :-1, :]], axis=-2),
            mx.concatenate([X[..., 1:, :], X[..., :1, :]], axis=-2))


def true_mobility(X):
    """M_true = (0.002 + 0.05 rho) I - 0.044 m m^T - 0.8 [m]_x (ctrue of spin_generic.bson), (..., N, 3, 3)."""
    rho = mx.sum(X * X, axis=-1)[..., None, None]
    return (0.002 + 0.05 * rho) * mx.eye(3) - 0.044 * X[..., :, None] * X[..., None, :] - 0.8 * skew(X)


class MobilityNet(nn.Module):
    def __init__(self, width=256, depth=4, xmean=(0.0, 0.0, 0.0), xstd=(1.0, 1.0, 1.0), features="neighbor_r2"):
        """features: "neighbor_r2" (z_{i-1}, z_i, z_{i+1}, |z_i|^2) as in the manuscript, or "local_r2" (z_i, |z_i|^2),
        the onsite assumption of the fixed-basis library."""
        super().__init__()
        self.features = features
        nin = {"neighbor_r2": 10, "local_r2": 4, "local_zcov": 3}[features]
        self.layers = [nn.Linear(nin, width)] + [nn.Linear(width, width) for _ in range(depth - 1)]
        self.out = nn.Linear(width, 9)
        self._xmean = mx.array(np.asarray(xmean, np.float32)); self._xstd = mx.array(np.asarray(xstd, np.float32))

    def raw(self, Xm, X0, Xp):
        zm, z0, zp = [(Y - self._xmean) / self._xstd for Y in (Xm, X0, Xp)]
        r2 = mx.sum(z0 * z0, axis=-1, keepdims=True)
        h = mx.concatenate([zm, z0, zp, r2] if self.features == "neighbor_r2" else [z0, r2], axis=-1)
        for l in self.layers:
            h = nn.silu(l(h))
        return self.out(h)

    @staticmethod
    def _tri_entries(y):
        sp, sc = nn.softplus, SYM_SCALE
        return mx.concatenate([sp(y[..., 0:1]) * sc + SYM_FLOOR, y[..., 1:2] * sc, sp(y[..., 2:3]) * sc + SYM_FLOOR,
                               y[..., 3:5] * sc, sp(y[..., 5:6]) * sc + SYM_FLOOR], axis=-1)

    @staticmethod
    def _tri_tangents(y, ty):
        sc = SYM_SCALE; sg = mx.sigmoid(y)[None]
        return mx.concatenate([sg[..., 0:1] * ty[..., 0:1], ty[..., 1:2], sg[..., 2:3] * ty[..., 2:3], ty[..., 3:5],
                               sg[..., 5:6] * ty[..., 5:6]], axis=-1) * sc

    def blocks(self, Xm, X0, Xp):
        """Cholesky factor L and skew vector k of each onsite block."""
        y = self.raw(Xm, X0, Xp)
        L = lower(self._tri_entries(y))
        return L, y[..., 6:9] * SKEW_SCALE

    def drift_parts(self, X):
        """Cholesky factor L, onsite blocks M and row divergence (div M)_c = sum_d dM_cd / dm_d (central-site input
        only), with the three tangents d/dm_d propagated through the network in forward mode."""
        Xm, Xp = neighbours(X)
        zm, z0, zp = [(Y - self._xmean) / self._xstd for Y in (Xm, X, Xp)]
        r2 = mx.sum(z0 * z0, axis=-1, keepdims=True)
        local = self.features != "neighbor_r2"
        h = mx.concatenate([z0, r2] if local else [zm, z0, zp, r2], axis=-1)
        zero = mx.zeros((3,) + z0.shape)
        tz0 = mx.broadcast_to((mx.eye(3) / self._xstd).reshape((3,) + (1,) * (z0.ndim - 1) + (3,)), zero.shape)
        tr2 = mx.expand_dims(mx.moveaxis(2 * z0 / self._xstd, -1, 0), -1)
        t = mx.concatenate([tz0, tr2] if local else [zero, tz0, zero, tr2], axis=-1)        # (d, ..., features)
        for l in self.layers:
            zl = l(h); tl = t @ l.weight.T
            sg = mx.sigmoid(zl)
            h = zl * sg; t = (sg * (1 + zl * (1 - sg)))[None] * tl
        y = self.out(h); ty = t @ self.out.weight.T

        L = lower(self._tri_entries(y)); dL = lower(self._tri_tangents(y, ty))         # dL: (d, ..., 3, 3)
        M = L @ mx.swapaxes(L, -1, -2) + skew(y[..., 6:9] * SKEW_SCALE)
        dM = dL @ mx.swapaxes(L, -1, -2)[None] + L[None] @ mx.swapaxes(dL, -1, -2) + skew(ty[..., 6:9] * SKEW_SCALE)
        return L, M, sum(dM[d][..., :, d] for d in range(3))

    def factor_and_M(self, X):
        """A factor L with L L^T = sym(M) and the onsite blocks M at X (..., N, 3).
        local_zcov: the block is a function of (m_perp, m_z) in the frame rotated about z onto the spin,
        M(m) = R M_loc(m_perp, m_z) R^T, hence onsite and covariant under rotations about z (as the fixed-basis library)."""
        if self.features == "local_zcov":
            mp = mx.sqrt(X[..., 0] ** 2 + X[..., 1] ** 2 + 1e-12)
            c, sn = X[..., 0] / mp, X[..., 1] / mp
            f = mx.stack([mp / self._xstd[0], (X[..., 2] - self._xmean[2]) / self._xstd[2],
                          (mp ** 2 + X[..., 2] ** 2) / self._xstd[0] ** 2], axis=-1)
            h = f
            for l in self.layers:
                h = nn.silu(l(h))
            y = self.out(h)
            o, z1 = mx.zeros_like(c), mx.ones_like(c)
            R = mx.stack([mx.stack([c, -sn, o], -1), mx.stack([sn, c, o], -1), mx.stack([o, o, z1], -1)], -2)
            L = R @ lower(self._tri_entries(y))
            k = mx.einsum("...cd,...d->...c", R, y[..., 6:9] * SKEW_SCALE)            # R [k]_x R^T = [R k]_x
            return L, L @ mx.swapaxes(L, -1, -2) + skew(k)
        L, k = self.blocks(*(lambda m, p: (m, X, p))(*neighbours(X)))
        return L, L @ mx.swapaxes(L, -1, -2) + skew(k)

    def __call__(self, X):
        """Onsite blocks M_i at X (..., N, 3): (..., N, 3, 3)."""
        return self.factor_and_M(X)[1]

    def step_parts(self, X):
        """Factor, blocks and row divergence for the integrator."""
        if self.features == "neighbor_r2":
            return self.drift_parts(X)
        L, M = self.factor_and_M(X)
        out = 0
        for d in range(3):                                   # onsite: d/dm_d on every site at once is exact
            t = mx.zeros_like(X) + mx.array(np.eye(3, dtype=np.float32)[d])
            _, (jv,) = mx.jvp(lambda Y: self.factor_and_M(Y)[1], [X], [t])
            out = out + jv[..., :, d]
        return L, M, out


def init_to_phi(net, Phi, final_scale=0.01):
    """Glorot weights, zero biases, output layer scaled and biased so that M = Phi (phi_baseline_output_bias)."""
    gl = nn.init.glorot_uniform()
    for l in net.layers + [net.out]:
        l.weight = gl(l.weight); l.bias = mx.zeros_like(l.bias)
    S = 0.5 * (Phi + Phi.T)
    ev, U = np.linalg.eigh(S)
    L = np.linalg.cholesky(U @ np.diag(np.maximum(ev, 1e-8)) @ U.T)
    isp = lambda x: math.log(math.expm1(x)) if x < 20 else x
    b = np.zeros(9, np.float32)
    b[0] = isp((L[0, 0] - SYM_FLOOR) / SYM_SCALE); b[1] = L[1, 0] / SYM_SCALE; b[2] = isp((L[1, 1] - SYM_FLOOR) / SYM_SCALE)
    b[3] = L[2, 0] / SYM_SCALE; b[4] = L[2, 1] / SYM_SCALE; b[5] = isp((L[2, 2] - SYM_FLOOR) / SYM_SCALE)
    b[6] = (Phi[2, 1] - Phi[1, 2]) / (2 * SKEW_SCALE); b[7] = (Phi[0, 2] - Phi[2, 0]) / (2 * SKEW_SCALE)
    b[8] = (Phi[1, 0] - Phi[0, 1]) / (2 * SKEW_SCALE)
    net.out.weight = net.out.weight * final_scale; net.out.bias = mx.array(b)


def row_divergence(net, X):
    """(div M)_{i,c} = sum_d dM_{i,cd} / dm_{i,d}: derivative through the central-site input only."""
    Xm, Xp = neighbours(X)

    def f(X0):
        L, k = net.blocks(Xm, X0, Xp)
        return L @ mx.swapaxes(L, -1, -2) + skew(k)
    out = 0
    for d in range(3):
        t = mx.zeros_like(X) + mx.array(np.eye(3, dtype=np.float32)[d])
        _, (jv,) = mx.jvp(f, [X], [t])
        out = out + jv[..., :, d]
    return out


def save_net(path, net, meta):
    np.savez(path, **{k: np.array(v) for k, v in tree_flatten(net.parameters())}, _meta=json.dumps(meta),
             _xmean=np.array(net._xmean), _xstd=np.array(net._xstd))


def load_net(path):
    z = np.load(path)
    meta = json.loads(str(z["_meta"]))
    net = MobilityNet(meta["width"], meta["depth"], z["_xmean"], z["_xstd"], meta.get("features", "neighbor_r2"))
    net.update(tree_unflatten([(k, mx.array(z[k])) for k in z.files if not k.startswith("_")]))
    return net, meta


# ---------------------------------------------------------------------------------------------------------------------
# prepare: targets and pair cache
# ---------------------------------------------------------------------------------------------------------------------
def prepare(a):
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    A, dt = D.load_states("spin", a.q)                      # (K, T, N, 3), subsampled by q then 10% burn-in removed
    K, T, N, _ = A.shape
    tr, va = D.split("spin")
    stat, _ = D.load_model(a.stat)
    cond, cmeta = D.load_model(a.cond)
    lo = int(math.ceil(a.tmin_fit / dt - 1e-9)); hi = int(math.floor(a.tmax_fit / dt + 1e-9))
    fit = list(range(lo, hi + 1)); hl = a.bw
    Lsup = hi + int(4 * hl)
    assert cmeta["lag_min"] * cmeta["dt"] <= lo * dt + 1e-9 and hi * dt <= cmeta["lag_max"] * cmeta["dt"] + 1e-9, \
        "fitted lags outside the conditional-score training range"
    print(f"q {a.q}: dt {dt:.4g}, {K} trajectories of {T} frames, fitted lags {lo}..{hi} (t = {lo * dt:.4f}..{hi * dt:.4f}), "
          f"support 0..{Lsup}, bandwidth {hl} dt", flush=True)
    # radial basis and stationary means (all sites of frames every 0.584 time units)
    sub = A[:, :: max(1, 16 // a.q)]
    rho = np.sum(sub.astype(np.float64) ** 2, axis=-1).ravel()
    mono = np.stack([np.ones_like(rho), rho, rho ** 2])
    Rb = np.linalg.inv(np.linalg.cholesky(mono @ mono.T / rho.size))       # b = Rb (1, rho, rho^2), Gram-Schmidt order
    Psub = np.array(psi_families(mx.array(sub.reshape(-1, N, 3)), Rb), dtype=np.float64)
    pmean = Psub.mean(axis=(0, 1)).astype(np.float32)                     # (11, 3)
    xmean = sub.reshape(-1, 3).astype(np.float64).mean(0).astype(np.float32)
    xstd = sub.reshape(-1, 3).astype(np.float64).std(0).astype(np.float32)
    del Psub
    sfun = mx.compile(lambda X: stat.evaluate(X, need=1)[1])

    def score(X):
        out = []
        for b in range(0, X.shape[0], 32768):
            out.append(sfun(X[b:b + 32768]))
        return mx.concatenate(out, axis=0)

    # correlations of the families with the coordinates (support lags) and with Phi^T s, (M_true^T s + div) (fitted lags)
    starts = np.arange(0, T - 1 - Lsup, a.stride)
    S = len(starts)
    G = np.zeros((Lsup + 1, N, NF * 3, 3)); Hs = np.zeros((len(fit), N, NF * 3, 3)); Ht = np.zeros_like(Hs)
    st_mx = mx.array(starts)
    Mt_fun = true_mobility
    for k in range(K):
        Xk = mx.array(A[k])
        Pk = (psi_families(Xk, Rb) - mx.array(pmean)).reshape(T, N, NF * 3)
        X0 = Xk[st_mx]
        Sk = score(X0)
        # stationary-score identity with the true mobility: (M^T s)_d + sum_c dM_cd / dm_c
        Mt = Mt_fun(X0)
        div_t = (0.1 - 4 * 0.044) * X0                              # column divergence of M_true
        St = mx.einsum("pncd,pnc->pnd", Mt, Sk) + div_t
        Xc = X0 - mx.array(xmean)
        res = []
        for l in range(Lsup + 1):
            res.append(site_corr(Pk[st_mx + l], Xc))
        res_s, res_t = [], []
        for j, l in enumerate(fit):
            res_s.append(site_corr(Pk[st_mx + l], Sk)); res_t.append(site_corr(Pk[st_mx + l], St))
        mx.eval(res, res_s, res_t)
        G += np.stack([np.array(r, dtype=np.float64) for r in res]) / (K * S)
        Hs += np.stack([np.array(r, dtype=np.float64) for r in res_s]) / (K * S)
        Ht += np.stack([np.array(r, dtype=np.float64) for r in res_t]) / (K * S)
        if k % 12 == 11:
            print(f"  correlations: {k + 1}/{K} trajectories ({time.time() - t0:.0f} s)", flush=True)
    G = G.reshape(Lsup + 1, N, NF, 3, 3); Hs = Hs.reshape(len(fit), N, NF, 3, 3); Ht = Ht.reshape(len(fit), N, NF, 3, 3)
    # Phi: one-sided zero-lag slope of the onsite coordinate correlation (family rb0 = m), h = dt
    w0 = local_cubic_weights(np.arange(Lsup + 1), 0, 1.0, one_sided=True) / dt
    Cd0 = np.tensordot(w0, G[:, 0, 0], axes=(0, 0))                     # (c, d): d/dt <m_c(t) m_d(0)> at 0+
    Pr = -Cd0
    a_, b_, c_ = (Pr[0, 0] + Pr[1, 1]) / 2, (Pr[1, 0] - Pr[0, 1]) / 2, Pr[2, 2]
    Phi = np.array([[a_, -b_, 0], [b_, a_, 0], [0, 0, c_]])
    print(f"Phi: a {a_:.5f} b {b_:.5f} c {c_:.5f} (raw {np.array2string(Pr, precision=5)})", flush=True)
    # Cdot at the fitted lags and targets
    Cdot = np.stack([np.tensordot(local_cubic_weights(np.arange(Lsup + 1), l, hl) / dt, G, axes=(0, 0)) for l in fit])
    Gamma = np.einsum("lrfcx,xd->lrfcd", Hs, Phi)                          # <psi~(t) (Phi^T s)_d(0)>: s_x Phi_xd
    y = Cdot - Gamma
    scale = float(np.sqrt(np.mean(y ** 2)))
    e_stat = float(np.linalg.norm(Ht - Cdot) / np.linalg.norm(y)); e_stat_c = float(np.linalg.norm(Ht - Cdot) / np.linalg.norm(Cdot))
    print(f"targets: rms {scale:.4e}; stationary-score identity with M_true, |Cdot - <psi L^dag m>| = {e_stat:.4f} |y| "
          f"= {e_stat_c:.4f} |Cdot|", flush=True)
    # pair cache at the fitted lags: x0, psi~(xt), s_{t|0}
    cfun = mx.compile(lambda x0, xt, t: cond.evaluate(x0, xt, t, need=1)[1])
    rng = np.random.default_rng(a.seed)
    for split, ids, n in (("train", tr, a.pairs), ("val", va, a.pairs_val)):
        X0s, Ps, Cs = [], [], []
        for l in fit:
            kk = rng.choice(ids, n); ss = rng.integers(0, T - l, n)
            x0 = A[kk, ss]; xt = A[kk, ss + l]
            P, Cc = [], []
            for b in range(0, n, 4096):          # small batches: the patch features of the r = 2 network are large
                x0b = mx.array(x0[b:b + 4096]); xtb = mx.array(xt[b:b + 4096])
                P.append((psi_families(xtb, Rb) - mx.array(pmean)).reshape(-1, N, NF * 3))
                Cc.append(cfun(x0b, xtb, mx.full((x0b.shape[0],), l * dt)))
                mx.eval(P[-1], Cc[-1])
            X0s.append(x0); Ps.append(np.array(mx.concatenate(P))); Cs.append(np.array(mx.concatenate(Cc)))
        np.save(os.path.join(a.out, f"{split}_x0.npy"), np.stack(X0s).astype(np.float32))
        np.save(os.path.join(a.out, f"{split}_psi.npy"), np.stack(Ps).astype(np.float32))
        np.save(os.path.join(a.out, f"{split}_cond.npy"), np.stack(Cs).astype(np.float32))
        print(f"  {split} cache: {len(fit)} lags x {n} pairs ({time.time() - t0:.0f} s)", flush=True)
    with h5py.File(os.path.join(a.out, "prep.h5"), "w") as h:
        h["C"] = G; h["Cdot"] = Cdot; h["Gamma"] = Gamma; h["Gamma_true"] = Ht; h["y"] = y; h["Phi"] = Phi
        h["Phi_raw"] = Pr; h["Rb"] = Rb; h["pmean"] = pmean; h["xmean"] = xmean; h["xstd"] = xstd
        h["fit_lags"] = np.array(fit); h["dt"] = dt; h["scale"] = scale; h["e_stat_true"] = e_stat; h["e_stat_true_cdot"] = e_stat_c
        h.attrs["meta"] = json.dumps(dict(q=a.q, stat=a.stat, cond=a.cond, bw=hl, stride=a.stride, pairs=a.pairs,
                                          pairs_val=a.pairs_val, tmin_fit=a.tmin_fit, tmax_fit=a.tmax_fit,
                                          families=FAMILIES, layout="(lag, r, family, c, d)"))
    # accuracy of the learned conditional-score operator for the known mobility (assessment only)
    Pv = load_prep(a.out)
    Phm = mx.array(Phi.astype(np.float32))
    At = full_operator(true_mobility, Phm, Pv["train"]); Av = full_operator(true_mobility, Phm, Pv["val"])
    print(f"E_A(M_true): train {e_A(At, y):.4f}, held-out {e_A(Av, y):.4f}; b1 family {e_A(At, y, 1):.4f}; per lag " +
          " ".join(f"{np.linalg.norm(At[j] - y[j]) / np.linalg.norm(y[j]):.3f}" for j in range(len(fit))), flush=True)
    print(f"prepared in {time.time() - t0:.0f} s", flush=True)


def load_prep(out, splits=("train", "val")):
    with h5py.File(os.path.join(out, "prep.h5"), "r") as h:
        P = {k: h[k][()] for k in h.keys()}
        P["meta"] = json.loads(h.attrs["meta"])
    for s in splits:
        P[s] = tuple(np.load(os.path.join(out, f"{s}_{k}.npy"), mmap_mode="r") for k in ("x0", "psi", "cond"))
    return P


def operator(Mfun, Phi, x0, ps, sc):
    """Empirical A[M - Phi] = -<psi~(t) ((M - Phi)^T s_{t|0})> at one lag, (r, family, c, d) (mean over the pairs)."""
    dM = Mfun(x0) - Phi
    v = mx.einsum("pncd,pnc->pnd", dM, sc)
    N = x0.shape[1]
    return -site_corr(ps, v).reshape(N, NF, 3, 3) / x0.shape[0]


def full_operator(Mfun, Phi, cache, chunk=16384):
    X0, PS, SC = cache
    out = []
    for j in range(X0.shape[0]):
        acc = 0
        for b in range(0, X0.shape[1], chunk):
            x0 = mx.array(X0[j, b:b + chunk]); ps = mx.array(PS[j, b:b + chunk]); sc = mx.array(SC[j, b:b + chunk])
            r = operator(Mfun, Phi, x0, ps, sc) * x0.shape[0]
            mx.eval(r); acc = acc + np.array(r, dtype=np.float64)
        out.append(acc / X0.shape[1])
    return np.stack(out)


def e_A(Aop, y, fam=None):
    if fam is None:
        return float(np.linalg.norm(Aop - y) / np.linalg.norm(y))
    return float(np.linalg.norm(Aop[:, :, fam] - y[:, :, fam]) / np.linalg.norm(y[:, :, fam]))


# ---------------------------------------------------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------------------------------------------------
def train(a):
    P = load_prep(a.out)
    Phi = mx.array(P["Phi"].astype(np.float32)); y = mx.array(P["y"].astype(np.float32)); scale = float(P["scale"])
    phinorm2 = float(np.sum(P["Phi"] ** 2))
    # weights w of the loss: equal for all channels (manuscript), or per family w_f ~ 1 / rms_f^p (normalized to mean 1)
    rf = np.sqrt(np.mean(P["y"] ** 2, axis=(0, 1, 3, 4)))
    wf = rf ** -a.family_p; wf = wf / np.mean(wf * rf ** 2) * np.mean(rf ** 2)          # keeps the loss scale
    Wch = mx.array(np.broadcast_to(wf[None, :, None, None], P["y"].shape[1:]).astype(np.float32))
    print("family weights:", " ".join(f"{w:.2f}" for w in wf), flush=True)
    X0, PS, SC = P["train"]
    nl, npairs = X0.shape[0], X0.shape[1]
    # the whole training cache on the device
    X0d, PSd, SCd = mx.array(np.asarray(X0)), mx.array(np.asarray(PS)), mx.array(np.asarray(SC))
    mx.random.seed(a.seed)
    net = MobilityNet(a.width, a.depth, P["xmean"], P["xstd"], a.features)
    init_to_phi(net, P["Phi"], a.final_scale)
    mx.eval(net.parameters())
    print(f"init check: max |M - Phi| = {float(mx.max(mx.abs(net(mx.array(np.asarray(X0[0, :256]))) - Phi))):.2e}", flush=True)
    steps = a.epochs * a.batches
    warm = min(a.warmup, steps // 10)
    sched = optim.join_schedules([optim.linear_schedule(a.lr * 1e-2, a.lr, warm),
                                  optim.cosine_decay(a.lr, steps - warm, a.lr * a.lr_final)], [warm]) if a.cosine else a.lr
    opt = optim.AdamW(learning_rate=sched, weight_decay=a.wd)

    def loss_fn(net, lag_idx, pidx):
        tot = 0.0
        for j in range(a.lags_per_step):
            li = lag_idx[j]
            x0 = X0d[li][pidx[j]]; ps = PSd[li][pidx[j]]; sc = SCd[li][pidx[j]]
            if a.ustat:
                h = x0.shape[0] // 2
                A1 = operator(net, Phi, x0[:h], ps[:h], sc[:h]); A2 = operator(net, Phi, x0[h:], ps[h:], sc[h:])
                tot = tot + mx.mean(Wch * (A1 - y[li]) * (A2 - y[li]))
            else:
                tot = tot + mx.mean(Wch * (operator(net, Phi, x0, ps, sc) - y[li]) ** 2)
            if a.mean_w > 0:          # lambda_mean || <M_theta> - Phi ||_F^2 of the loss, relative to || Phi ||_F^2
                dm = mx.mean(net(x0).reshape(-1, 3, 3), axis=0) - Phi
                tot = tot + a.mean_w * scale ** 2 * mx.sum(dm * dm) / phinorm2
        return tot / a.lags_per_step / scale ** 2

    lg = nn.value_and_grad(net, loss_fn)
    state = [net.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step():
        lag_idx = mx.random.randint(0, nl, (a.lags_per_step,))
        pidx = mx.random.randint(0, npairs, (a.lags_per_step, a.batch))
        v, g = lg(net, lag_idx, pidx)
        opt.update(net, g)
        return v

    hist = []; t0 = time.time(); best = (np.inf, -1)
    os.makedirs(os.path.join(a.out, a.tag), exist_ok=True)
    meta = dict(width=a.width, depth=a.depth, features=a.features, q=P["meta"]["q"], tag=a.tag, args=vars(a))
    yv = P["y"]
    for ep in range(a.epochs + 1):
        if ep > 0:
            run = 0.0
            for _ in range(a.batches):
                v = step(); mx.eval(v, state); run += float(v)
            run /= a.batches
        else:
            run = float("nan")
        if ep % a.eval_every == 0 or ep == a.epochs:
            Av = full_operator(net, Phi, P["val"])
            ev = e_A(Av, yv); eb1 = e_A(Av, yv, 1)
            hist.append((ep, run, ev, eb1))
            tag = ""
            if ev < best[0]:
                best = (ev, ep); save_net(os.path.join(a.out, a.tag, "best.npz"), net, dict(meta, epoch=ep, val=ev)); tag = " *"
            if ep % a.save_every == 0:
                save_net(os.path.join(a.out, a.tag, f"epoch{ep:04d}.npz"), net, dict(meta, epoch=ep, val=ev))
            print(f"epoch {ep:4d} | train {run:.5f} | held-out E_A {ev:.4f} (b1 family {eb1:.4f}) | {time.time() - t0:.0f} s{tag}",
                  flush=True)
    save_net(os.path.join(a.out, a.tag, "last.npz"), net, dict(meta, epoch=a.epochs))
    with open(os.path.join(a.out, a.tag, "history.json"), "w") as f:
        json.dump(dict(hist=hist, best=best), f)
    print(f"best held-out E_A {best[0]:.4f} at epoch {best[1]}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# evaluate: residual operator, E_A, field maps and errors
# ---------------------------------------------------------------------------------------------------------------------
def fields(Mfun, m):
    """lambda_par, lambda_perp, c_x of the onsite block at spins m (n, 3), neighbours equal to m."""
    X = mx.array(np.repeat(m[:, None, :], 3, axis=1).astype(np.float32))       # a ring of three equal spins
    M = np.array(Mfun(X)[:, 1], dtype=np.float64)
    Dm = 0.5 * (M + np.swapaxes(M, 1, 2)); R = 0.5 * (M - np.swapaxes(M, 1, 2))
    n = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    lpar = np.einsum("pi,pij,pj->p", n, Dm, n)
    lperp = 0.5 * (np.trace(Dm, axis1=1, axis2=2) - lpar)
    Cm = np.zeros((len(m), 3, 3))
    Cm[:, 0, 1], Cm[:, 0, 2], Cm[:, 1, 2] = -m[:, 2], m[:, 1], -m[:, 0]
    Cm = Cm - np.swapaxes(Cm, 1, 2)
    cx = np.einsum("pij,pij->p", R, Cm) / np.maximum(np.einsum("pij,pij->p", Cm, Cm), 1e-12)
    return lpar, lperp, cx


def evaluate(a):
    P = load_prep(a.out)
    net, meta = load_net(a.ckpt)
    Phi = mx.array(P["Phi"].astype(np.float32)); y = P["y"]
    both = tuple(np.concatenate([P["train"][i], P["val"][i]], axis=1) for i in range(3))
    A_nn = full_operator(net, Phi, both); A_true = full_operator(true_mobility, Phi, both)
    rep = {"E_A all, M_true": e_A(A_true, y), "E_A all, M_theta": e_A(A_nn, y),
           "E_A b1, M_true": e_A(A_true, y, 1), "E_A b1, M_theta": e_A(A_nn, y, 1),
           "stationary-score identity, M_true": float(P["e_stat_true"])}
    # field maps (121 x 91 grid of the appendix) and weighted errors
    mz = np.linspace(-1.25, 1.25, 121); mp = np.linspace(0, 1.25, 91)
    Z, Pp = np.meshgrid(mz, mp, indexing="ij")
    m = np.stack([Pp.ravel(), np.zeros(Pp.size), Z.ravel()], axis=1)
    f_nn = fields(net, m); f_t = fields(true_mobility, m)
    A, _ = D.load_states("spin", 1)
    S = A[:, ::4].reshape(-1, 3)
    iz = np.clip(np.rint((S[:, 2] + 1.25) / (mz[1] - mz[0])).astype(int), 0, len(mz) - 1)
    ip = np.clip(np.rint(np.hypot(S[:, 0], S[:, 1]) / (mp[1] - mp[0])).astype(int), 0, len(mp) - 1)
    w = np.bincount(iz * len(mp) + ip, minlength=Z.size).astype(float); w /= w.sum()
    names = ("lambda_par", "lambda_perp", "c_x")
    for nm, fn, ft in zip(names, f_nn, f_t):
        rep[f"e_{nm}"] = float(np.sqrt(np.sum(w * (fn - ft) ** 2) / np.sum(w * ft ** 2)))
    # drift error on the evaluation frames of run_spin_dt_iscore.jl (start:1000:nt of the saved record): M s + div M
    # with the stationary network score, against the true mobility with the exact score
    stat, _ = D.load_model(a.stat)
    with h5py.File(D.PATHS["spin"], "r") as h:
        ds = h["trajectories/states"]; nt = ds.shape[3]
        Xe = np.concatenate([np.asarray(ds[k][:, :, D.burnin_start(nt)::1000]).transpose(2, 1, 0) for k in range(ds.shape[0])])
    Xe = mx.array(Xe.astype(np.float32))
    S_nn = stat.evaluate(Xe, need=1)[1]
    _, M_nn, div_nn = net.step_parts(Xe)
    F_nn = mx.einsum("pncd,pnd->pnc", M_nn, S_nn) + div_nn
    S_ex = mx.array(D.exact_spin_score(np.array(Xe)).astype(np.float32))
    F_t = mx.einsum("pncd,pnd->pnc", true_mobility(Xe), S_ex) + (0.1 - 4 * 0.044) * Xe
    rep["e_F"] = float(mx.sqrt(mx.sum((F_nn - F_t) ** 2) / mx.sum(F_t ** 2)))
    print(json.dumps(rep, indent=1), flush=True)
    outp = os.path.splitext(a.ckpt)[0] + "_eval.h5"
    with h5py.File(outp, "w") as h:
        h["A_nn"] = A_nn; h["A_true"] = A_true; h["y"] = y; h["Cdot"] = P["Cdot"]; h["Gamma_true"] = P["Gamma_true"]
        h["fit_lags"] = P["fit_lags"]; h["dt"] = P["dt"]; h["Phi"] = P["Phi"]
        h["maps/mz"] = mz; h["maps/mperp"] = mp; h["maps/weight"] = w.reshape(Z.shape)
        for nm, fn, ft in zip(names, f_nn, f_t):
            h[f"maps/nn/{nm}"] = fn.reshape(Z.shape); h[f"maps/true/{nm}"] = ft.reshape(Z.shape)
        h.attrs["report"] = json.dumps(rep); h.attrs["ckpt"] = os.path.abspath(a.ckpt); h.attrs["meta"] = json.dumps(meta)
    print("saved", outp, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# forward: Euler-Maruyama with the network mobility and the stationary network score
# ---------------------------------------------------------------------------------------------------------------------
def integrate(net, stat, nrun, T, burn, dt, save_every, seed, verbose=True, scheme=None):
    """Saved states (nsave, nrun, N, 3) and a divergence flag, from random post-burn-in frames of the data.
    `net` may be a list of networks: the models are integrated in one batch (same initial states and noise for every
    model), returning (nsave, nmodel * nrun, N, 3) and one divergence flag per model."""
    nets = net if isinstance(net, (list, tuple)) else [net]
    scheme = scheme or os.environ.get("FWD_SCHEME", "em")         # heun: predictor-corrector drift, Ito noise
    rng = np.random.default_rng(5)
    with h5py.File(D.PATHS["spin"], "r") as h:
        ds = h["trajectories/states"]; T0 = D.burnin_start(ds.shape[3])
        ks = rng.integers(0, ds.shape[0], nrun); ts = rng.integers(T0, ds.shape[3], nrun)
        init = np.stack([np.asarray(ds[k, :, :, t]).T for k, t in zip(ks, ts)])
    nm = len(nets)
    X = mx.array(np.tile(init, (nm, 1, 1)).astype(np.float32))
    mx.random.seed(seed)
    sq = float(np.sqrt(2 * dt))
    sgrad = mx.grad(lambda Y: mx.sum(stat.evaluate(Y, need=0)[0]))
    state = [mx.random.state]

    def drift_L(X):
        S = sgrad(X)
        parts = [n_.step_parts(X[j * nrun:(j + 1) * nrun]) for j, n_ in enumerate(nets)]
        L, M, div = [mx.concatenate([p_[i] for p_ in parts], axis=0) if nm > 1 else parts[0][i] for i in range(3)]
        return mx.sum(M * S[..., None, :], axis=-1) + div, L

    def one_step(X):
        drift, L = drift_L(X)
        if scheme == "heun":
            drift = 0.5 * (drift + drift_L(X + drift * dt)[0])
        xi = mx.random.normal((nrun,) + X.shape[1:])
        xi = mx.concatenate([xi] * nm, axis=0) if nm > 1 else xi                    # common noise for every model
        return X + drift * dt + sq * mx.sum(L * xi[..., None, :], axis=-1)        # D = L L^T exactly

    KSTEP = 7

    @partial(mx.compile, inputs=state, outputs=state)
    def step(X):
        for _ in range(KSTEP):
            X = one_step(X)
        return X

    nburn = int(round(burn / dt)); nsave = int(round(T / (dt * save_every))) + 1
    out = np.empty((nsave, nm * nrun, X.shape[1], 3), dtype=np.float32)
    divs = np.zeros(nm, dtype=bool); t0 = time.time()
    for s in range(nburn // KSTEP):
        X = step(X)
        if s % 70 == 69:
            mx.eval(X)
    for s in range(nsave):
        for _ in range(save_every // KSTEP):
            X = step(X)
        Xh = np.array(X); out[s] = Xh
        bad = ~np.isfinite(Xh).all(axis=(1, 2)) | (np.abs(Xh).max(axis=(1, 2)) > 20)
        if bad.any():
            for j in range(nm):
                if bad[j * nrun:(j + 1) * nrun].any() and not divs[j]:
                    divs[j] = True; print(f"model {j} diverged at save {s}", flush=True)
            Xh = np.where(np.isfinite(Xh), np.clip(Xh, -20, 20), 0.0); X = mx.array(Xh)
        if verbose and s % 1000 == 0:
            print(f"save {s}/{nsave} ({time.time() - t0:.0f} s)", flush=True)
    return out, (divs if nm > 1 else bool(divs[0]))


def forward(a):
    """CKPT and OUT.h5 may be comma-separated lists: the models are integrated in one batch."""
    cks, outs = a.ckpt.split(","), a.outh5.split(",")
    assert len(cks) == len(outs)
    nets = [load_net(c)[0] for c in cks]
    stat, _ = D.load_model(a.stat)
    dt = a.dt; t0 = time.time()
    out, divs = integrate(nets, stat, a.nrun, a.T, a.burn, dt, a.save_every, a.seed)
    divs = np.atleast_1d(divs); nsave = out.shape[0]
    for j, (ck, oh) in enumerate(zip(cks, outs)):
        with h5py.File(oh, "w") as g:
            g["trajectories/states"] = out[:, j * a.nrun:(j + 1) * a.nrun].transpose(1, 3, 2, 0)      # (run, 3, N, T)
            g["trajectories/time"] = np.arange(nsave) * dt * a.save_every
            g["metadata/diverged"] = int(divs[j]); g["metadata/dt"] = dt; g["metadata/scheme"] = os.environ.get("FWD_SCHEME", "em")
            g["metadata/model"] = "neural " + os.path.abspath(ck); g["metadata/score_bson"] = os.path.abspath(a.stat)
            g["metadata/fields"] = ""; g["metadata/nonpd_steps"] = 0
    print(f"done in {time.time() - t0:.0f} s; saved {a.outh5}", flush=True)


def residuals(a):
    """spin_residuals.h5 of the residual-operator figure: data targets y, A[M_theta - Phi]
    and A[M_true - Phi] with the learned conditional score, channels "mc_<family>_m<c> -> m<d>, sep <r>"."""
    with h5py.File(a.ckpt, "r") as h:
        y, An, At, lags, dt = h["y"][()], h["A_nn"][()], h["A_true"][()], h["fit_lags"][()], float(h["dt"][()])
    comps = "xyz"; N = y.shape[1]
    labels, idx = [], []
    for f, fam in enumerate(FAMILIES):
        for c in range(3):
            for d in range(3):
                for r in range(N):
                    labels.append(f"mc_{fam}_m{comps[c]} -> m{comps[d]}, sep {r}"); idx.append((r, f, c, d))
    pick = lambda Z: np.stack([Z[:, r, f, c, d] for (r, f, c, d) in idx])          # (channels, lags)
    ref, pn, pt = pick(y), pick(An), pick(At)
    rel = lambda P: float(np.linalg.norm(P - ref) / np.linalg.norm(ref))
    corr = lambda P: float(np.corrcoef(P.ravel(), ref.ravel())[0, 1])
    with h5py.File(a.outh5, "w") as h:
        h["labels"] = np.array(labels, dtype="S"); h["taus"] = lags * dt; h["active_lag_indices"] = lags
        h["ref"] = ref; h["pred_nn"] = pn; h["pred_true"] = pt
        for k, P in (("nn", pn), ("true_m", pt)):
            h[f"metrics/{k}/rel"] = rel(P); h[f"metrics/{k}/corr"] = corr(P)
        h["source"] = os.path.abspath(a.ckpt)
    print(f"residual operator: E_A(M_theta) {rel(pn):.4f}, E_A(M_true) {rel(pt):.4f}; saved {a.outh5}", flush=True)


def target_curves(X, L, chunk=8):
    """Same-site and nearest-neighbour autocorrelations of the in-plane (x, y averaged) and axial coordinates,
    lags 0..L saved steps, X (runs, T, N, 3); translation- and run-averaged, centred on the overall mean."""
    mu = X.reshape(-1, 3).astype(np.float64).mean(0)
    T = X.shape[1]; nf = 1 << int(np.ceil(np.log2(2 * T)))
    ss = 0; nn = 0
    for b in range(0, X.shape[0], chunk):
        Xc = X[b:b + chunk].astype(np.float64) - mu
        F = np.fft.rfft(Xc, n=nf, axis=1); Fn = np.fft.rfft(np.roll(Xc, -1, axis=2), n=nf, axis=1)
        ss = ss + np.fft.irfft(F * np.conj(F), n=nf, axis=1)[:, :L + 1].sum(axis=(0, 2))
        nn = nn + np.fft.irfft(Fn * np.conj(F), n=nf, axis=1)[:, :L + 1].sum(axis=(0, 2))
    norm = (T - np.arange(L + 1))[:, None] * X.shape[0] * X.shape[2]
    ss = ss / norm; nn = nn / norm
    return dict(ss_x=ss[:, :2].mean(1), nn_x=nn[:, :2].mean(1), ss_z=ss[:, 2], nn_z=nn[:, 2])


def select(a):
    """Forward runs of the candidate checkpoints; RMSE of the four target correlations on the observed-variance
    scale, in-plane over 0 <= t <= 10 and axial over 0 <= t <= tz (the short runs bound the axial window)."""
    stat, _ = D.load_model(a.stat)
    A, dts = D.load_states("spin", 1)
    Ld = int(round(a.tz / dts))
    cd = target_curves(A, Ld)
    del A
    td = np.arange(Ld + 1) * dts
    res = {}
    cks = a.ckpt.split(","); loaded = [load_net(ck) for ck in cks]
    outs, divs = integrate([n_ for n_, _ in loaded], stat, a.nrun, a.T, a.burn, a.dt, a.save_every, a.seed, verbose=False)
    divs = np.atleast_1d(divs)
    for j, ck in enumerate(cks):
        meta = loaded[j][1]; out = outs[:, j * a.nrun:(j + 1) * a.nrun]; div = divs[j]
        dsv = a.dt * a.save_every; Lm = int(np.ceil(a.tz / dsv)) + 1
        cm = target_curves(np.swapaxes(out, 0, 1), Lm); tm = np.arange(Lm + 1) * dsv
        err = {}
        for k in cd:
            win = 10.0 if k.endswith("_x") else a.tz
            sel = td <= win + 1e-9
            sc = cd["ss_x" if k.endswith("_x") else "ss_z"][0]
            err[k] = float(np.sqrt(np.mean(((np.interp(td[sel], tm, cm[k]) - cd[k][sel]) / sc) ** 2)))
        res[ck] = dict(err, mean=float(np.mean(list(err.values()))), diverged=bool(div), epoch=meta.get("epoch"),
                       val=meta.get("val"))
        print(f"{os.path.basename(ck):16s} epoch {meta.get('epoch')} held-out E_A {meta.get('val', float('nan')):.4f} | " +
              " ".join(f"{k} {v:.4f}" for k, v in err.items()) + f" | mean {res[ck]['mean']:.4f}" +
              (" DIVERGED" if div else ""), flush=True)
    # per run directory (a sampling interval): the candidate with the smallest mean target RMSE
    groups = {}
    for ck in res:
        groups.setdefault(os.path.dirname(os.path.dirname(ck)), []).append(ck)
    sel = {g: min(c, key=lambda k: (res[k]["diverged"], res[k]["mean"])) for g, c in groups.items()}
    best = sel[next(iter(sel))]
    for g, ck in sel.items():
        print("selected", ck, flush=True)
    with open(a.outh5, "w") as f:
        json.dump(dict(results=res, selected=best, selected_by_dir=sel, protocol=dict(nrun=a.nrun, T=a.T, burn=a.burn, tz=a.tz)), f,
                  indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "train", "evaluate", "forward", "select", "residuals"]); ap.add_argument("out")
    ap.add_argument("ckpt", nargs="?"); ap.add_argument("outh5", nargs="?")
    M = "output/models/"
    ap.add_argument("--q", type=int, default=1); ap.add_argument("--stat", default=M + "v3_spin_q16_r1_w128.h5")
    ap.add_argument("--cond", default=M + "condspin_v3_r1_w128.h5"); ap.add_argument("--bw", type=float, default=3.0)
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--pairs", type=int, default=200000)
    ap.add_argument("--pairs_val", type=int, default=50000); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tmin_fit", type=float, default=0.2555); ap.add_argument("--tmax_fit", type=float, default=0.876)
    ap.add_argument("--width", type=int, default=256); ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--features", default="neighbor_r2", choices=["neighbor_r2", "local_r2", "local_zcov"])
    ap.add_argument("--mean_w", type=float, default=0.0); ap.add_argument("--family_p", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8192); ap.add_argument("--lags_per_step", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--wd", type=float, default=1e-7)
    ap.add_argument("--cosine", action="store_true"); ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lr_final", type=float, default=0.01); ap.add_argument("--final_scale", type=float, default=0.01)
    ap.add_argument("--ustat", action="store_true"); ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--save_every", type=int, default=20); ap.add_argument("--tag", default="run")
    ap.add_argument("--nrun", type=int, default=288); ap.add_argument("--T", type=float, default=500.0)
    ap.add_argument("--burn", type=float, default=50.0); ap.add_argument("--dt", type=float, default=7.5e-4)
    ap.add_argument("--save_every_fwd", type=int, default=49); ap.add_argument("--tz", type=float, default=60.0)
    a = ap.parse_args()
    if a.stage in ("forward", "select"):
        a.save_every = a.save_every_fwd
    {"prepare": prepare, "train": train, "evaluate": evaluate, "forward": forward, "select": select,
     "residuals": residuals}[a.stage](a)


if __name__ == "__main__":
    main()
