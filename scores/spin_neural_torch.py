#!/usr/bin/env python
"""PyTorch (CUDA) port of spin_neural.py (same method, observables, targets, network, loss, optimizer, checkpoint format
and selection rule), for running the calibrations on other GPUs. Checkpoints (npz) are interchangeable with the MLX code.
The pair cache stores (x0, xt, s_{t|0}) per fitted lag; the families psi(xt) are recomputed on the fly, which allows
caches several times larger than the MLX default (--pairs).

    python spin_neural_torch.py prepare OUT --q Q --stat STAT.h5 --cond COND.h5 [--pairs 200000] [--pairs_val 50000]

    python spin_neural_torch.py train   OUT [--epochs E] [--batches 64] [--batch 16384] [--lags_per_step 2] [--lr 3e-4] --cosine ...
    python spin_neural_torch.py select  OUT CKPT1.npz,CKPT2.npz,... SELECT.json --stat STAT.h5 --init INIT.h5 --data DATA.h5
    python spin_neural_torch.py forward OUT CKPT.npz OUT.h5 --stat STAT.h5 --init INIT.h5 [--scheme heun]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import h5py
import torch

from forward_spin_torch import SpinEnergy, SpinConditional
import data as D

FAMILIES = ["rb0", "rb1", "rb2", "u", "Tu", "Pu", "Cu", "a", "Ta", "Pa", "Ca"]
NF = len(FAMILIES)
SYM_SCALE, SKEW_SCALE, SYM_FLOOR = 0.40, 7.60, 1e-5
_EPS = np.zeros((3, 3, 3), np.float32)
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _EPS[_i, _j, _k], _EPS[_i, _k, _j] = 1.0, -1.0
_TRI = np.zeros((6, 3, 3), np.float32)
for _n, (_i, _j) in enumerate(((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))):
    _TRI[_n, _i, _j] = 1.0
DEV = None


def skew(k):
    return -torch.einsum("cde,...e->...cd", EPS, k)


def lower(entries):
    return torch.einsum("...n,ncd->...cd", entries, TRI)


def neighbours(X):
    return torch.roll(X, 1, dims=-2), torch.roll(X, -1, dims=-2)


def cross(a, b):
    return torch.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], dim=-1)


LIBF = [(p, g) for g in ("I", "Z", "Ae", "S", "C", "W", "P") for p in ("one", "z", "rho", "z2")
        if {"I": 0, "Z": 0, "Ae": 0, "S": 1, "C": 1, "W": 1, "P": 2}[g] + {"one": 0, "z": 1, "rho": 2, "z2": 2}[p] <= 2]
RESP = False          # response families R_k = G_k s + div G_k of the generic onsite library (scores of STATNET)
QUADPHI = False       # initial observables: coordinates and their onsite quadratic monomials m_c m_d
QP = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
STATNET = None


def library_responses(X, S):
    """R_k(m_i) = G_k(m_i) s_i + (row div G_k)(m_i) for the 19 generic onsite fields: (..., N, 19, 3)."""
    m1, m2, m3 = X[..., 0], X[..., 1], X[..., 2]
    z = torch.zeros_like(m1); o = torch.ones_like(m1)
    rho = m1 * m1 + m2 * m2 + m3 * m3
    mat = lambda rows: torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)
    gens = {
        "I": (mat([[o, z, z], [z, o, z], [z, z, o]]), torch.stack([z, z, z], -1)),
        "Z": (mat([[z, z, z], [z, z, z], [z, z, o]]), torch.stack([z, z, z], -1)),
        "Ae": (mat([[z, -o, z], [o, z, z], [z, z, z]]), torch.stack([z, z, z], -1)),
        "S": (mat([[z, z, m1 / 2], [z, z, m2 / 2], [m1 / 2, m2 / 2, m3]]), torch.stack([z, z, 2 * o], -1)),
        "C": (mat([[z, -m3, m2], [m3, z, -m1], [-m2, m1, z]]), torch.stack([z, z, z], -1)),
        "W": (mat([[z, z, -m1], [z, z, -m2], [m1, m2, z]]), torch.stack([z, z, 2 * o], -1)),
        "P": (mat([[m1 * m1, m1 * m2, m1 * m3], [m2 * m1, m2 * m2, m2 * m3], [m3 * m1, m3 * m2, m3 * m3]]), 4 * X),
    }
    scal = {"one": (o, torch.stack([z, z, z], -1)), "z": (m3, torch.stack([z, z, o], -1)),
            "rho": (rho, 2 * X), "z2": (m3 * m3, torch.stack([z, z, 2 * m3], -1))}
    out = []
    for p, g in LIBF:
        G, rg = gens[g]; sc, ds = scal[p]
        Gs = sc[..., None, None] * G
        rd = torch.sum(G * ds[..., None, :], dim=-1) + sc[..., None] * rg
        out.append(torch.einsum("...cd,...d->...c", Gs, S) + rd)
    return torch.stack(out, dim=-2)


def stat_score_batched(X):
    shp = X.shape
    Xf = X.reshape(-1, shp[-2], shp[-1])
    return torch.cat([STATNET.score(Xf[b:b + 16384]) for b in range(0, Xf.shape[0], 16384)]).reshape(shp)


def psi_families(X, Rb):
    """spin_neural.psi_families: the eleven families at X (..., N, 3): (..., N, 11, 3); with RESP the 19 library
    responses are appended: (..., N, 30, 3)."""
    if RESP:
        return torch.cat([psi_families_base(X, Rb), library_responses(X, stat_score_batched(X))], dim=-2)
    return psi_families_base(X, Rb)


def psi_families_base(X, Rb):
    r2 = torch.sum(X * X, dim=-1, keepdim=True)
    lap = torch.roll(X, 1, dims=-2) + torch.roll(X, -1, dims=-2) - 2 * X
    rb = [float(Rb[k, 0]) + float(Rb[k, 1]) * r2 + float(Rb[k, 2]) * r2 * r2 for k in range(3)]
    udot = torch.sum(X * lap, dim=-1, keepdim=True)
    an = X * EZ
    adot = X[..., 2:3] ** 2
    fams = [rb[0] * X, rb[1] * X, rb[2] * X, lap, r2 * lap - X * udot, X * udot, cross(X, lap),
            an, r2 * an - X * adot, X * adot, cross(X, an)]
    return torch.stack(fams, dim=-2)


def psi_tilde(xt, Rb, pmean):
    return (psi_families(xt, Rb) - pmean).reshape(xt.shape[0], xt.shape[1], -1)


def true_mobility(X):
    rho = torch.sum(X * X, dim=-1)[..., None, None]
    return (0.002 + 0.05 * rho) * torch.eye(3, device=X.device) - 0.044 * X[..., :, None] * X[..., None, :] - 0.8 * skew(X)


def local_cubic_weights(lags, center, hl, one_sided=False):
    v = (np.asarray(lags, float) - center) / hl
    keep = np.abs(v) <= 4 + 1e-12
    if one_sided:
        keep &= v >= 0
    v = v[keep]
    W = np.exp(-v ** 2 / 2)
    X = np.stack([np.ones_like(v), v, v ** 2 / 2, v ** 3 / 6], axis=1)
    coef = np.linalg.solve(X.T @ (W[:, None] * X), (X * W[:, None]).T)
    w = np.zeros(len(lags))
    w[np.flatnonzero(keep)] = coef[1] / hl
    return w


class MobilityNet(torch.nn.Module):
    """spin_neural.MobilityNet with features neighbor_r2."""

    def __init__(self, width=256, depth=4, xmean=(0.0, 0.0, 0.0), xstd=(1.0, 1.0, 1.0), features="neighbor_r2"):
        super().__init__()
        self.features = features
        nin = {"neighbor_r2": 10, "local_r2": 4, "local_zcov": 3}[features]
        self.layers = torch.nn.ModuleList([torch.nn.Linear(nin, width)] + [torch.nn.Linear(width, width) for _ in range(depth - 1)])
        self.out = torch.nn.Linear(width, 9)
        self.register_buffer("xmean", torch.tensor(np.asarray(xmean, np.float32)))
        self.register_buffer("xstd", torch.tensor(np.asarray(xstd, np.float32)))

    @staticmethod
    def _tri_entries(y):
        sp, sc = torch.nn.functional.softplus, SYM_SCALE
        return torch.cat([sp(y[..., 0:1]) * sc + SYM_FLOOR, y[..., 1:2] * sc, sp(y[..., 2:3]) * sc + SYM_FLOOR,
                          y[..., 3:5] * sc, sp(y[..., 5:6]) * sc + SYM_FLOOR], dim=-1)

    @staticmethod
    def _tri_tangents(y, ty):
        sg = torch.sigmoid(y)[None]
        return torch.cat([sg[..., 0:1] * ty[..., 0:1], ty[..., 1:2], sg[..., 2:3] * ty[..., 2:3], ty[..., 3:5],
                          sg[..., 5:6] * ty[..., 5:6]], dim=-1) * SYM_SCALE

    def _mlp(self, h):
        for l in self.layers:
            h = torch.nn.functional.silu(l(h))
        return self.out(h)

    def factor_and_M(self, X):
        """L (L L^T = sym M) and M; onsite modes as spin_neural.MobilityNet.factor_and_M."""
        if self.features == "local_zcov":
            mp = torch.sqrt(X[..., 0] ** 2 + X[..., 1] ** 2 + 1e-12)
            c, sn = X[..., 0] / mp, X[..., 1] / mp
            f = torch.stack([mp / self.xstd[0], (X[..., 2] - self.xmean[2]) / self.xstd[2],
                             (mp ** 2 + X[..., 2] ** 2) / self.xstd[0] ** 2], dim=-1)
            y = self._mlp(f)
            o, z1 = torch.zeros_like(c), torch.ones_like(c)
            R = torch.stack([torch.stack([c, -sn, o], -1), torch.stack([sn, c, o], -1), torch.stack([o, o, z1], -1)], -2)
            L = R @ lower(self._tri_entries(y))
            k = torch.einsum("...cd,...d->...c", R, y[..., 6:9] * SKEW_SCALE)
            return L, L @ L.transpose(-1, -2) + skew(k)
        if self.features == "local_r2":
            z0 = (X - self.xmean) / self.xstd
            y = self._mlp(torch.cat([z0, torch.sum(z0 * z0, dim=-1, keepdim=True)], dim=-1))
            L = lower(self._tri_entries(y))
            return L, L @ L.transpose(-1, -2) + skew(y[..., 6:9] * SKEW_SCALE)
        raise ValueError(self.features)

    def forward(self, X):
        if self.features != "neighbor_r2":
            return self.factor_and_M(X)[1]
        Xm, Xp = neighbours(X)
        zm, z0, zp = [(Y - self.xmean) / self.xstd for Y in (Xm, X, Xp)]
        h = torch.cat([zm, z0, zp, torch.sum(z0 * z0, dim=-1, keepdim=True)], dim=-1)
        for l in self.layers:
            h = torch.nn.functional.silu(l(h))
        y = self.out(h)
        L = lower(self._tri_entries(y))
        return L @ L.transpose(-1, -2) + skew(y[..., 6:9] * SKEW_SCALE)

    def drift_parts(self, X):
        """L, M and the row divergence (central-site input), tangents propagated in forward mode as in MLX."""
        if self.features != "neighbor_r2":                     # onsite: d/dm_d on every site at once is exact
            L, M = self.factor_and_M(X)
            div = 0
            for d in range(3):
                t = torch.zeros_like(X); t[..., d] = 1.0
                _, jv = torch.func.jvp(lambda Y: self.factor_and_M(Y)[1], (X,), (t,))
                div = div + jv[..., :, d]
            return L, M, div
        Xm, Xp = neighbours(X)
        zm, z0, zp = [(Y - self.xmean) / self.xstd for Y in (Xm, X, Xp)]
        h = torch.cat([zm, z0, zp, torch.sum(z0 * z0, dim=-1, keepdim=True)], dim=-1)
        zero = torch.zeros((3,) + z0.shape, device=X.device)
        tz0 = (torch.eye(3, device=X.device) / self.xstd).reshape((3,) + (1,) * (z0.ndim - 1) + (3,)).expand(zero.shape)
        tr2 = torch.movedim(2 * z0 / self.xstd, -1, 0)[..., None]
        t = torch.cat([zero, tz0, zero, tr2], dim=-1)
        for l in self.layers:
            zl = l(h); tl = t @ l.weight.T
            sg = torch.sigmoid(zl)
            h = zl * sg; t = (sg * (1 + zl * (1 - sg)))[None] * tl
        y = self.out(h); ty = t @ self.out.weight.T
        L = lower(self._tri_entries(y)); dL = lower(self._tri_tangents(y, ty))
        M = L @ L.transpose(-1, -2) + skew(y[..., 6:9] * SKEW_SCALE)
        dM = dL @ L.transpose(-1, -2)[None] + L[None] @ dL.transpose(-1, -2) + skew(ty[..., 6:9] * SKEW_SCALE)
        if getattr(self, "_coldiv", False):
            return L, M, sum(dM[d][..., :, d] for d in range(3)), sum(dM[c][..., c, :] for c in range(3))
        return L, M, sum(dM[d][..., :, d] for d in range(3))

    def coldiv_parts(self, X):
        """M and the column divergence sum_c dM_cd / dm_c (central-site input, as the row divergence)."""
        if self.features != "neighbor_r2":
            L, M = self.factor_and_M(X)
            cd = 0
            for c in range(3):
                t = torch.zeros_like(X); t[..., c] = 1.0
                _, jv = torch.func.jvp(lambda Y: self.factor_and_M(Y)[1], (X,), (t,))
                cd = cd + jv[..., c, :]
            return M, cd
        self._coldiv = True
        try:
            _, M, _, cd = self.drift_parts(X)
        finally:
            self._coldiv = False
        return M, cd


def init_to_phi(net, Phi, final_scale=0.01):
    with torch.no_grad():
        for l in list(net.layers) + [net.out]:
            torch.nn.init.xavier_uniform_(l.weight); l.bias.zero_()
        S = 0.5 * (Phi + Phi.T)
        ev, U = np.linalg.eigh(S)
        L = np.linalg.cholesky(U @ np.diag(np.maximum(ev, 1e-8)) @ U.T)
        isp = lambda x: math.log(math.expm1(x)) if x < 20 else x
        b = np.zeros(9, np.float32)
        b[0] = isp((L[0, 0] - SYM_FLOOR) / SYM_SCALE); b[1] = L[1, 0] / SYM_SCALE; b[2] = isp((L[1, 1] - SYM_FLOOR) / SYM_SCALE)
        b[3] = L[2, 0] / SYM_SCALE; b[4] = L[2, 1] / SYM_SCALE; b[5] = isp((L[2, 2] - SYM_FLOOR) / SYM_SCALE)
        b[6] = (Phi[2, 1] - Phi[1, 2]) / (2 * SKEW_SCALE); b[7] = (Phi[0, 2] - Phi[2, 0]) / (2 * SKEW_SCALE)
        b[8] = (Phi[1, 0] - Phi[0, 1]) / (2 * SKEW_SCALE)
        net.out.weight.mul_(final_scale); net.out.bias.copy_(torch.tensor(b))


def save_net(path, net, meta):
    arr = {}
    for k, l in enumerate(net.layers):
        arr[f"layers.{k}.weight"] = l.weight.detach().cpu().numpy(); arr[f"layers.{k}.bias"] = l.bias.detach().cpu().numpy()
    arr["out.weight"] = net.out.weight.detach().cpu().numpy(); arr["out.bias"] = net.out.bias.detach().cpu().numpy()
    np.savez(path, **arr, _meta=json.dumps(meta), _xmean=net.xmean.cpu().numpy(), _xstd=net.xstd.cpu().numpy())


def load_net(path):
    z = np.load(path)
    meta = json.loads(str(z["_meta"]))
    net = MobilityNet(meta["width"], meta["depth"], z["_xmean"], z["_xstd"], meta.get("features", "neighbor_r2")).to(DEV)
    with torch.no_grad():
        for k, l in enumerate(net.layers):
            l.weight.copy_(torch.tensor(z[f"layers.{k}.weight"])); l.bias.copy_(torch.tensor(z[f"layers.{k}.bias"]))
        net.out.weight.copy_(torch.tensor(z["out.weight"])); net.out.bias.copy_(torch.tensor(z["out.bias"]))
    return net, meta


def site_corr(F, G):
    P, N, kF = F.shape
    kG = G.shape[-1]
    M = (F.reshape(P, N * kF).T @ G.reshape(P, N * kG)).reshape(N, kF, N, kG).permute(0, 2, 1, 3)
    ii = torch.arange(N, device=F.device)[None, :]
    jj = (ii + torch.arange(N, device=F.device)[:, None]) % N
    return M[ii, jj].sum(dim=1) / N


def init_side(v, x0):
    """grad phi(x0) . v for the initial observables: the coordinates (v itself) and, with QUADPHI, the onsite
    quadratic monomials m_c m_d (v_c m_d + v_d m_c)."""
    if not QUADPHI:
        return v
    return torch.cat([v] + [v[..., c:c + 1] * x0[..., d:d + 1] + v[..., d:d + 1] * x0[..., c:c + 1] for c, d in QP], dim=-1)


def operator(Mfun, Phi, x0, ps, sc):
    dM = Mfun(x0) - Phi
    v = init_side(torch.einsum("pncd,pnc->pnd", dM, sc), x0)
    N = x0.shape[1]
    return -site_corr(ps, v).reshape(N, -1, 3, v.shape[-1]) / x0.shape[0]


def stat_operator(Mcd, Phi, x0, ps, s0):
    """<psi~(t) ((M - Phi)^T s + coldiv M)(x0)> at one lag (mean over the pairs): equals y for the true mobility
    (stationary-score identity); Mcd(x0) returns (M, column divergence)."""
    M, cd = Mcd(x0)
    v = torch.einsum("pncd,pnc->pnd", M - Phi, s0) + cd
    N = x0.shape[1]
    return site_corr(ps, v).reshape(N, -1, 3, 3) / x0.shape[0]


def true_coldiv(X):
    return true_mobility(X), (0.1 - 4 * 0.044) * X


def full_stat_operator(Mcd, Phi, cache, stat, chunk=8192):
    X0, XT, SC, Rb, pm = cache
    out = []
    with torch.no_grad():
        for j in range(X0.shape[0]):
            acc = 0
            for b in range(0, X0.shape[1], chunk):
                x0 = torch.tensor(np.asarray(X0[j, b:b + chunk]), device=DEV); xt = torch.tensor(np.asarray(XT[j, b:b + chunk]), device=DEV)
                acc = acc + (stat_operator(Mcd, Phi, x0, psi_tilde(xt, Rb, pm), stat.score(x0)) * x0.shape[0]).double().cpu().numpy()
            out.append(acc / X0.shape[1])
    return np.stack(out)


def full_operator(Mfun, Phi, cache, chunk=16384):
    """cache = (X0, XT, SC, Rb, pmean): families recomputed from xt."""
    X0, XT, SC, Rb, pm = cache
    out = []
    with torch.no_grad():
        for j in range(X0.shape[0]):
            acc = 0
            for b in range(0, X0.shape[1], chunk):
                x0 = torch.tensor(np.asarray(X0[j, b:b + chunk]), device=DEV); xt = torch.tensor(np.asarray(XT[j, b:b + chunk]), device=DEV)
                sc = torch.tensor(np.asarray(SC[j, b:b + chunk]), device=DEV)
                acc = acc + (operator(Mfun, Phi, x0, psi_tilde(xt, Rb, pm), sc) * x0.shape[0]).double().cpu().numpy()
            out.append(acc / X0.shape[1])
    return np.stack(out)


def e_A(Aop, y, fam=None):
    if fam is None:
        return float(np.linalg.norm(Aop - y) / np.linalg.norm(y))
    return float(np.linalg.norm(Aop[:, :, fam] - y[:, :, fam]) / np.linalg.norm(y[:, :, fam]))


def load_prep(out, splits=("train", "val"), need_var=True):
    with h5py.File(os.path.join(out, "prep.h5"), "r") as h:
        P = {k: h[k][()] for k in h.keys()}
        P["meta"] = json.loads(h.attrs["meta"])
    pm = torch.tensor(P["pmean"].astype(np.float32), device=DEV)
    for s in splits:
        P[s] = tuple(np.load(os.path.join(out, f"{s}_{k}.npy"), mmap_mode="r") for k in ("x0", "xt", "cond")) + (P["Rb"], pm)
    return P


class AdamWnoBC:
    """mlx.optimizers.AdamW (decoupled weight decay, no bias correction), driven by a learning-rate schedule."""

    def __init__(self, params, sched, wd, b1=0.9, b2=0.999, eps=1e-8):
        self.p = list(params); self.sched = sched; self.wd = wd; self.b1, self.b2, self.eps = b1, b2, eps
        self.m = [torch.zeros_like(q) for q in self.p]; self.v = [torch.zeros_like(q) for q in self.p]; self.t = 0

    @torch.no_grad()
    def step(self):
        lr = self.sched(self.t); self.t += 1
        for q, m, v in zip(self.p, self.m, self.v):
            g = q.grad
            m.mul_(self.b1).add_(g, alpha=1 - self.b1); v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            q.mul_(1 - lr * self.wd)
            q.addcdiv_(m, v.sqrt().add_(self.eps), value=-lr)


def train(a):
    P = load_prep(a.out)
    Phi_np = P["Phi"].astype(np.float32); Phi = torch.tensor(Phi_np, device=DEV)
    y_np = P["y"].astype(np.float32); y = torch.tensor(y_np, device=DEV); scale = float(P["scale"])
    rf = np.sqrt(np.mean(P["y"] ** 2, axis=(0, 1, 3, 4)))
    wf = rf ** -a.family_p; wf = wf / np.mean(wf * rf ** 2) * np.mean(rf ** 2)
    Wnp = np.broadcast_to(wf[None, :, None, None], P["y"].shape[1:]).astype(np.float64)
    WL = np.ones(P["y"].shape)                                        # per (lag, channel) weights
    if a.weights == "noise":
        # inverse noise of each equation: jackknife variance of the targets plus the Monte Carlo variance of the
        # operator of the training cache (estimated with M_true; floor 1e-2 of the median), normalized to keep the
        # loss scale (the fixed-basis weighting)
        v = P["y_var"] + P["A_var"]
        v = np.maximum(v, 1e-2 * np.median(v[v > 0]))
        WL = 1.0 / v; WL = WL / np.mean(WL * P["y"] ** 2) * np.mean(P["y"] ** 2)
        print(f"noise weights: median {np.median(WL):.3g}, max/median {WL.max() / np.median(WL):.3g}", flush=True)
    Wch = torch.tensor(Wnp.astype(np.float32), device=DEV)
    WLd = torch.tensor(WL.astype(np.float32), device=DEV)
    X0, XT, SC, Rb, pm = P["train"]
    nl, npairs = X0.shape[0], X0.shape[1]
    if a.cache_cpu:                                    # cache in pinned host memory, batches gathered and copied per step
        X0d, XTd, SCd = [torch.tensor(np.asarray(Z)).pin_memory() for Z in (X0, XT, SC)]
    else:
        X0d, XTd, SCd = [torch.tensor(np.asarray(Z), device=DEV) for Z in (X0, XT, SC)]
    torch.manual_seed(a.seed)
    net = MobilityNet(a.width, a.depth, P["xmean"], P["xstd"], a.features).to(DEV)
    init_to_phi(net, P["Phi"], a.final_scale)
    with torch.no_grad():
        print(f"init check: max |M - Phi| = {float((net(X0d[0, :256].to(DEV)) - Phi).abs().max()):.2e}", flush=True)
    steps = a.epochs * a.batches
    warm = min(a.warmup, steps // 10)
    lr0, lrf = a.lr, a.lr * a.lr_final

    def sched(s):
        if not a.cosine:
            return a.lr
        if s < warm:
            return a.lr * 1e-2 + (a.lr - a.lr * 1e-2) * s / warm
        dec = steps - warm; u = min(s - warm, dec) / dec
        return lrf + 0.5 * (1 + math.cos(math.pi * u)) * (lr0 - lrf)
    opt = AdamWnoBC(net.parameters(), sched, a.wd)

    statnet = SpinEnergy(a.stat, DEV) if a.stat_w > 0 else None
    if statnet is not None:
        As = full_stat_operator(true_coldiv, Phi, P["val"], statnet)
        print(f"stationary-score identity with M_true on the held-out pairs: {e_A(As, P['y']):.4f}", flush=True)

    cdev = torch.device("cpu") if a.cache_cpu else DEV

    def loss_fn():
        lag_idx = torch.randint(0, nl, (a.lags_per_step,), device=cdev)
        pidx = torch.randint(0, npairs, (a.lags_per_step, a.batch), device=cdev)
        tot = 0.0
        for j in range(a.lags_per_step):
            li = lag_idx[j]
            x0 = X0d[li][pidx[j]].to(DEV, non_blocking=True); ps = psi_tilde(XTd[li][pidx[j]].to(DEV, non_blocking=True), Rb, pm)
            sc = SCd[li][pidx[j]].to(DEV, non_blocking=True); li = int(li)
            tot = tot + torch.mean(Wch * WLd[li] * (operator(net, Phi, x0, ps, sc) - y[li]) ** 2)
            if statnet is not None:              # stationary-score identity on the first stat_batch pairs of the batch
                nb_ = min(a.stat_batch, x0.shape[0])
                with torch.no_grad():
                    s0 = statnet.score(x0[:nb_])
                tot = tot + a.stat_w * torch.mean(Wch * (stat_operator(net.coldiv_parts, Phi, x0[:nb_], ps[:nb_], s0) - y[li]) ** 2)
            if a.mean_w > 0:
                dm = net(x0).reshape(-1, 3, 3).mean(0) - Phi
                tot = tot + a.mean_w * scale ** 2 * torch.sum(dm * dm) / float(np.sum(P["Phi"] ** 2))
        return tot / a.lags_per_step / scale ** 2

    hist = []; t0 = time.time(); best = (np.inf, -1)
    os.makedirs(os.path.join(a.out, a.tag), exist_ok=True)
    meta = dict(width=a.width, depth=a.depth, features=a.features, q=P["meta"]["q"], tag=a.tag, args=vars(a), backend="torch")
    ew = lambda Aop: float(np.sqrt(np.sum(WL * (Aop - P["y"]) ** 2) / np.sum(WL * P["y"] ** 2)))
    for ep in range(a.epochs + 1):
        if ep > 0:
            run = 0.0
            for _ in range(a.batches):
                for q_ in net.parameters():
                    q_.grad = None
                v = loss_fn(); v.backward(); opt.step(); run += float(v)
            run /= a.batches
        else:
            run = float("nan")
        if ep % a.eval_every == 0 or ep == a.epochs:
            Av = full_operator(net, Phi, P["val"])
            ev = e_A(Av, P["y"]) if a.weights == "equal" else ew(Av); eb1 = e_A(Av, P["y"], 1)
            if statnet is not None:              # selection on the combined held-out residual
                es = e_A(full_stat_operator(net.coldiv_parts, Phi, P["val"], statnet), P["y"])
                print(f"           held-out stationary-identity residual {es:.4f}", flush=True)
                ev = float(np.sqrt((ev ** 2 + a.stat_w * es ** 2) / (1 + a.stat_w)))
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


def prepare(a):
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    A, dt = D.load_states("spin", a.q)
    K, T, N, _ = A.shape
    tr, va = D.split("spin")
    stat = SpinEnergy(a.stat, DEV); cond = SpinConditional(a.cond, DEV)
    with h5py.File(a.cond, "r") as h:
        cmeta = json.loads(h.attrs["meta"])
    lo = int(math.ceil(a.tmin_fit / dt - 1e-9)); hi = int(math.floor(a.tmax_fit / dt + 1e-9))
    fit = list(range(lo, hi + 1)); hl = a.bw
    Lsup = hi + int(4 * hl)
    assert cmeta["lag_min"] * cmeta["dt"] <= lo * dt + 1e-9 and hi * dt <= cmeta["lag_max"] * cmeta["dt"] + 1e-9, \
        "fitted lags outside the conditional-score training range"
    print(f"q {a.q}: dt {dt:.4g}, {K} trajectories of {T} frames, fitted lags {lo}..{hi} (t = {lo * dt:.4f}..{hi * dt:.4f}), "
          f"support 0..{Lsup}, bandwidth {hl} dt, response families {RESP}", flush=True)
    NF = len(FAMILIES) + (len(LIBF) if RESP else 0)
    sub = A[:, :: max(1, 16 // a.q)]
    rho = np.sum(sub.astype(np.float64) ** 2, axis=-1).ravel()
    mono = np.stack([np.ones_like(rho), rho, rho ** 2])
    Rb = np.linalg.inv(np.linalg.cholesky(mono @ mono.T / rho.size))
    with torch.no_grad():
        Ps = 0.0; ns = 0
        flat = sub.reshape(-1, N, 3)
        for b in range(0, len(flat), 65536):
            Ps = Ps + psi_families(torch.tensor(flat[b:b + 65536], device=DEV), Rb).double().sum(0).sum(0); ns += len(flat[b:b + 65536]) * N
        pmean = (Ps / ns).float().cpu().numpy()
    xmean = sub.reshape(-1, 3).astype(np.float64).mean(0).astype(np.float32)
    xstd = sub.reshape(-1, 3).astype(np.float64).std(0).astype(np.float32)
    pm = torch.tensor(pmean, device=DEV); xm = torch.tensor(xmean, device=DEV)

    def score(X):
        return torch.cat([stat.score(X[b:b + 32768]) for b in range(0, X.shape[0], 32768)], dim=0)

    starts = np.arange(0, T - 1 - Lsup, a.stride); S = len(starts)
    nphi = 3 + (len(QP) if QUADPHI else 0)
    G = np.zeros((Lsup + 1, N, NF * 3, nphi)); Hs = np.zeros((len(fit), N, NF * 3, 3)); Ht = np.zeros_like(Hs)
    Kq = np.zeros((len(fit), N, NF * 3, 9))                       # <psi~(t) s_a(0) m_b(0)> for the quadratic Gamma
    Gk = np.zeros((K,) + G.shape); Hk = np.zeros((K,) + Hs.shape)
    qmean = torch.tensor(np.array([np.mean(sub[..., c].astype(np.float64) * sub[..., d]) for c, d in QP]), dtype=torch.float32, device=DEV)
    st = torch.tensor(starts, device=DEV)
    with torch.no_grad():
        for k in range(K):
            Xk = torch.tensor(A[k], device=DEV)
            Pk = psi_tilde(Xk, Rb, pm)
            X0 = Xk[st]; Sk = score(X0)
            St = torch.einsum("pncd,pnc->pnd", true_mobility(X0), Sk) + (0.1 - 4 * 0.044) * X0
            Xc = X0 - xm
            if QUADPHI:
                Xc = torch.cat([Xc, torch.stack([X0[..., c] * X0[..., d] for c, d in QP], -1) - qmean], -1)
                SM = (Sk[..., :, None] * X0[..., None, :]).reshape(X0.shape[0], N, 9)
                for j, l in enumerate(fit):
                    Kq[j] += site_corr(Pk[st + l], SM).double().cpu().numpy() / (K * S)
            for l in range(Lsup + 1):
                Gk[k, l] = site_corr(Pk[st + l], Xc).double().cpu().numpy() / (K * S)
            for j, l in enumerate(fit):
                Hk[k, j] = site_corr(Pk[st + l], Sk).double().cpu().numpy() / (K * S)
                Ht[j] += site_corr(Pk[st + l], St).double().cpu().numpy() / (K * S)
            G += Gk[k]; Hs += Hk[k]
            if k % 12 == 11:
                print(f"  correlations: {k + 1}/{K} trajectories ({time.time() - t0:.0f} s)", flush=True)
    G = G.reshape(Lsup + 1, N, NF, 3, nphi); Hs = Hs.reshape(len(fit), N, NF, 3, 3); Ht = Ht.reshape(len(fit), N, NF, 3, 3)
    w0 = local_cubic_weights(np.arange(Lsup + 1), 0, 1.0, one_sided=True) / dt
    Pr = -np.tensordot(w0, G[:, 0, 0, :, :3], axes=(0, 0))
    a_, b_, c_ = (Pr[0, 0] + Pr[1, 1]) / 2, (Pr[1, 0] - Pr[0, 1]) / 2, Pr[2, 2]
    Phi = np.array([[a_, -b_, 0], [b_, a_, 0], [0, 0, c_]])
    print(f"Phi: a {a_:.5f} b {b_:.5f} c {c_:.5f}", flush=True)
    Cdot = np.stack([np.tensordot(local_cubic_weights(np.arange(Lsup + 1), l, hl) / dt, G, axes=(0, 0)) for l in fit])
    Gamma = np.einsum("lrfcx,xd->lrfcd", Hs, Phi)
    if QUADPHI:                       # Gamma of m_c m_d: <psi~ ((Phi^T s)_c m_d + (Phi^T s)_d m_c)>
        Kr = Kq.reshape(len(fit), N, NF, 3, 3, 3)
        Gq = np.stack([np.einsum("lrfgx,x->lrfg", Kr[..., d], Phi[:, c]) + np.einsum("lrfgx,x->lrfg", Kr[..., c], Phi[:, d])
                       for c, d in QP], -1)
        Gamma = np.concatenate([Gamma, Gq], -1)
    y = Cdot - Gamma
    scale = float(np.sqrt(np.mean(y ** 2)))
    # jackknife variance of the targets over trajectories (Phi held fixed)
    Wd = np.stack([local_cubic_weights(np.arange(Lsup + 1), l, hl) / dt for l in fit])
    if QUADPHI:
        Gk = Gk[..., :3]; G3 = G[..., :3]
    else:
        G3 = G
    yJ = []
    for k in range(K):
        Gm = ((G3.reshape(Gk.shape[1:]) - Gk[k]) * K / (K - 1)).reshape(Lsup + 1, N, NF, 3, 3)
        Hm = ((Hs.reshape(Hk.shape[1:]) - Hk[k]) * K / (K - 1)).reshape(len(fit), N, NF, 3, 3)
        yJ.append(np.tensordot(Wd, Gm, axes=(1, 0)) - np.einsum("lrfcx,xd->lrfcd", Hm, Phi))
    yJ = np.stack(yJ); y_var = (K - 1) / K * np.sum((yJ - yJ.mean(0)) ** 2, axis=0)
    if QUADPHI:
        y_var = np.concatenate([y_var, np.full(y_var.shape[:-1] + (len(QP),), np.median(y_var[y_var > 0]))], -1)
    del Gk, Hk, yJ
    print(f"target noise: median |y| / sd {np.median(np.abs(y) / np.sqrt(y_var)):.3g}", flush=True)
    e_stat = float(np.linalg.norm(Ht - Cdot[..., :3]) / np.linalg.norm(y[..., :3]))
    e_stat_c = float(np.linalg.norm(Ht - Cdot[..., :3]) / np.linalg.norm(Cdot[..., :3]))
    print(f"targets: rms {scale:.4e}; stationary-score identity with M_true, |Cdot - <psi L^dag m>| = {e_stat:.4f} |y| "
          f"= {e_stat_c:.4f} |Cdot|", flush=True)
    rng = np.random.default_rng(a.seed)
    if a.reuse_cache:                                 # same fitted lags: link the pair caches of another preparation
        for split in ("train", "val"):
            for k in ("x0", "xt", "cond"):
                dst = os.path.join(a.out, f"{split}_{k}.npy")
                if not os.path.exists(dst):
                    os.symlink(os.path.abspath(os.path.join(a.reuse_cache, f"{split}_{k}.npy")), dst)
    with torch.no_grad():
        for split, ids, n in ((() if a.reuse_cache else (("train", tr, a.pairs), ("val", va, a.pairs_val)))):
            X0s = np.empty((len(fit), n, N, 3), np.float32); XTs = np.empty_like(X0s); Cs = np.empty_like(X0s)
            for j, l in enumerate(fit):
                kk = rng.choice(ids, n); ss = rng.integers(0, T - l, n)
                X0s[j] = A[kk, ss]; XTs[j] = A[kk, ss + l]
                for b in range(0, n, 16384):
                    x0b = torch.tensor(X0s[j, b:b + 16384], device=DEV); xtb = torch.tensor(XTs[j, b:b + 16384], device=DEV)
                    Cs[j, b:b + 16384] = cond.score(x0b, xtb, torch.full((x0b.shape[0],), l * dt, device=DEV)).cpu().numpy()
            np.save(os.path.join(a.out, f"{split}_x0.npy"), X0s); np.save(os.path.join(a.out, f"{split}_xt.npy"), XTs)
            np.save(os.path.join(a.out, f"{split}_cond.npy"), Cs)
            print(f"  {split} cache: {len(fit)} lags x {n} pairs ({time.time() - t0:.0f} s)", flush=True)
    with h5py.File(os.path.join(a.out, "prep.h5"), "w") as h:
        h["C"] = G; h["Cdot"] = Cdot; h["Gamma"] = Gamma; h["Gamma_true"] = Ht; h["y"] = y; h["Phi"] = Phi
        h["Phi_raw"] = Pr; h["Rb"] = Rb; h["pmean"] = pmean; h["xmean"] = xmean; h["xstd"] = xstd
        h["fit_lags"] = np.array(fit); h["dt"] = dt; h["scale"] = scale; h["e_stat_true"] = e_stat; h["e_stat_true_cdot"] = e_stat_c
        h["y_var"] = y_var
        h.attrs["meta"] = json.dumps(dict(q=a.q, stat=a.stat, cond=a.cond, bw=hl, stride=a.stride, pairs=a.pairs, resp=RESP, quadphi=QUADPHI,
                                          pairs_val=a.pairs_val, tmin_fit=a.tmin_fit, tmax_fit=a.tmax_fit,
                                          families=FAMILIES, layout="(lag, r, family, c, d)", cache="x0, xt, cond", backend="torch"))
    Pv = load_prep(a.out, need_var=False)
    Phm = torch.tensor(Phi.astype(np.float32), device=DEV)
    At = full_operator(true_mobility, Phm, Pv["train"]); Av = full_operator(true_mobility, Phm, Pv["val"])
    # Monte Carlo variance of the training-cache operator: eight disjoint blocks of pairs, with M_true
    X0, XT, SC, Rb_, pm_ = Pv["train"]; nb = 8; bs = X0.shape[1] // nb
    Ab = np.stack([full_operator(true_mobility, Phm, (X0[:, i * bs:(i + 1) * bs], XT[:, i * bs:(i + 1) * bs],
                                                     SC[:, i * bs:(i + 1) * bs], Rb_, pm_)) for i in range(nb)])
    A_var = np.var(Ab, axis=0, ddof=1) / nb
    with h5py.File(os.path.join(a.out, "prep.h5"), "a") as h:
        h["A_var"] = A_var
    print(f"operator noise: median |y| / sd {np.median(np.abs(y) / np.sqrt(A_var)):.3g}", flush=True)
    print(f"E_A(M_true): train {e_A(At, y):.4f}, held-out {e_A(Av, y):.4f}; b1 family {e_A(At, y, 1):.4f}; per lag " +
          " ".join(f"{np.linalg.norm(At[j] - y[j]) / np.linalg.norm(y[j]):.3f}" for j in range(len(fit))), flush=True)
    print(f"prepared in {time.time() - t0:.0f} s", flush=True)


def fields(Mfun, m):
    X = torch.tensor(np.repeat(m[:, None, :], 3, axis=1).astype(np.float32), device=DEV)
    with torch.no_grad():
        M = Mfun(X)[:, 1].double().cpu().numpy()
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
    Phi = torch.tensor(P["Phi"].astype(np.float32), device=DEV); y = P["y"]
    if a.fields_only:                     # field maps and drift error only (no operator evaluation)
        A_nn = A_true = np.full_like(y, np.nan)
    else:
        both = tuple(np.concatenate([P["train"][i], P["val"][i]], axis=1) for i in range(3)) + P["train"][3:]
        A_nn = full_operator(net, Phi, both); A_true = full_operator(true_mobility, Phi, both)
    rep = {"E_A all, M_true": e_A(A_true, y), "E_A all, M_theta": e_A(A_nn, y),
           "E_A b1, M_true": e_A(A_true, y, 1), "E_A b1, M_theta": e_A(A_nn, y, 1),
           "stationary-score identity, M_true": float(P["e_stat_true"])}
    mz = np.linspace(-1.25, 1.25, 121); mp = np.linspace(0, 1.25, 91)
    Z, Pp = np.meshgrid(mz, mp, indexing="ij")
    m = np.stack([Pp.ravel(), np.zeros(Pp.size), Z.ravel()], axis=1)
    f_nn = fields(net, m); f_t = fields(true_mobility, m)
    Ad, _ = D.load_states("spin", 1)
    S = Ad[:, ::4].reshape(-1, 3); del Ad
    iz = np.clip(np.rint((S[:, 2] + 1.25) / (mz[1] - mz[0])).astype(int), 0, len(mz) - 1)
    ip = np.clip(np.rint(np.hypot(S[:, 0], S[:, 1]) / (mp[1] - mp[0])).astype(int), 0, len(mp) - 1)
    w = np.bincount(iz * len(mp) + ip, minlength=Z.size).astype(float); w /= w.sum()
    names = ("lambda_par", "lambda_perp", "c_x")
    for nm, fn, ft in zip(names, f_nn, f_t):
        rep[f"e_{nm}"] = float(np.sqrt(np.sum(w * (fn - ft) ** 2) / np.sum(w * ft ** 2)))
    stat = SpinEnergy(a.stat, DEV)
    with h5py.File(D.PATHS["spin"], "r") as h:
        ds = h["trajectories/states"]; nt = ds.shape[3]
        Xe = np.concatenate([np.asarray(ds[k][:, :, D.burnin_start(nt)::1000]).transpose(2, 1, 0) for k in range(ds.shape[0])])
    num = 0.0; den = 0.0
    with torch.no_grad():
        for b0 in range(0, len(Xe), 2048):
            Xt = torch.tensor(Xe[b0:b0 + 2048].astype(np.float32), device=DEV)
            S_nn = stat.score(Xt)
            _, M_nn, div_nn = net.drift_parts(Xt)
            F_nn = torch.einsum("pncd,pnd->pnc", M_nn, S_nn) + div_nn
            S_ex = torch.tensor(D.exact_spin_score(Xe[b0:b0 + 2048].astype(np.float64)).astype(np.float32), device=DEV)
            F_t = torch.einsum("pncd,pnd->pnc", true_mobility(Xt), S_ex) + (0.1 - 4 * 0.044) * Xt
            num += float(torch.sum((F_nn - F_t) ** 2)); den += float(torch.sum(F_t ** 2))
    rep["e_F"] = math.sqrt(num / den)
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


def residuals(a):
    with h5py.File(a.ckpt, "r") as h:
        y, An, At, lags, dt = h["y"][()], h["A_nn"][()], h["A_true"][()], h["fit_lags"][()], float(h["dt"][()])
    comps = "xyz"; N = y.shape[1]
    labels, idx = [], []
    for f, fam in enumerate(FAMILIES):
        for c in range(3):
            for d in range(3):
                for r in range(N):
                    labels.append(f"mc_{fam}_m{comps[c]} -> m{comps[d]}, sep {r}"); idx.append((r, f, c, d))
    pick = lambda Z: np.stack([Z[:, r, f, c, d] for (r, f, c, d) in idx])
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


def integrate(nets, stat, init, T, burn, dt, save_every, seed, scheme="heun", verbose=True):
    nrun = init.shape[0]; nm = len(nets)
    X = torch.tensor(np.tile(init, (nm, 1, 1)), device=DEV)
    torch.manual_seed(seed)
    sq = float(np.sqrt(2 * dt))

    def drift_L(X):
        S = stat.score(X)
        parts = [n_.drift_parts(X[j * nrun:(j + 1) * nrun]) for j, n_ in enumerate(nets)]
        L, M, div = [torch.cat([p_[i] for p_ in parts], dim=0) for i in range(3)]
        return torch.sum(M * S[..., None, :], dim=-1) + div, L

    def one_step_xi(X, xi):
        drift, L = drift_L(X)
        if scheme == "heun":
            drift = 0.5 * (drift + drift_L(X + drift * dt)[0])
        xi = torch.cat([xi] * nm, dim=0)                                   # common noise for every model
        return X + drift * dt + sq * torch.sum(L * xi[..., None, :], dim=-1)
    step = torch.compile(one_step_xi)
    shape = (nrun,) + tuple(X.shape[1:])
    nburn = int(round(burn / dt)); nsave = int(round(T / (dt * save_every))) + 1
    out = np.empty((nsave, nm * nrun, X.shape[1], 3), dtype=np.float32)
    divs = np.zeros(nm, dtype=bool); t0 = time.time()
    with torch.no_grad():
        for s in range(nburn):
            X = step(X, torch.randn(shape, device=DEV))
        for s in range(nsave):
            for _ in range(save_every):
                X = step(X, torch.randn(shape, device=DEV))
            Xh = X.cpu().numpy(); out[s] = Xh
            bad = ~np.isfinite(Xh).all(axis=(1, 2)) | (np.abs(Xh).max(axis=(1, 2)) > 20)
            if bad.any():
                for j in range(nm):
                    if bad[j * nrun:(j + 1) * nrun].any() and not divs[j]:
                        divs[j] = True; print(f"model {j} diverged at save {s}", flush=True)
                Xh = np.where(np.isfinite(Xh), np.clip(Xh, -20, 20), 0.0); X = torch.tensor(Xh, device=DEV)
            if verbose and s % 1000 == 0:
                print(f"save {s}/{nsave} ({time.time() - t0:.0f} s)", flush=True)
    return out, divs


def read_init(a):
    with h5py.File(a.init, "r") as h:
        return np.array(h["init"], dtype=np.float32)[:a.nrun]


def forward(a):
    cks, outs = a.ckpt.split(","), a.outh5.split(",")
    nets = [load_net(c)[0] for c in cks]
    stat = SpinEnergy(a.stat, DEV)
    t0 = time.time()
    out, divs = integrate(nets, stat, read_init(a), a.T, a.burn, a.dt, a.save_every_fwd, a.seed, a.scheme)
    nsave = out.shape[0]; nrun = a.nrun
    for j, (ck, oh) in enumerate(zip(cks, outs)):
        with h5py.File(oh, "w") as g:
            g["trajectories/states"] = out[:, j * nrun:(j + 1) * nrun].transpose(1, 3, 2, 0)
            g["trajectories/time"] = np.arange(nsave) * a.dt * a.save_every_fwd
            g["metadata/diverged"] = int(divs[j]); g["metadata/dt"] = a.dt; g["metadata/scheme"] = a.scheme
            g["metadata/model"] = "neural " + os.path.abspath(ck); g["metadata/score_bson"] = os.path.abspath(a.stat)
            g["metadata/fields"] = ""; g["metadata/nonpd_steps"] = 0
    print(f"done in {time.time() - t0:.0f} s; saved {a.outh5}", flush=True)


def target_curves(X, L, chunk=8):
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


def data_curves(path, Ld):
    """target_curves of the data (states (traj, 3, N, T)), 10% burn-in removed, as D.load_states("spin", 1)."""
    with h5py.File(path, "r") as h:
        ds = h["trajectories/states"]; nt = ds.shape[3]; b = int(math.floor(0.1 * (nt - 1)))
        A = np.stack([np.asarray(ds[k])[:, :, b:].transpose(2, 1, 0) for k in range(ds.shape[0])])
        dts = float(h["metadata/save_dt"][()])
    return target_curves(A, Ld), dts


def select(a):
    stat = SpinEnergy(a.stat, DEV)
    dts = 0.0365
    cd, dts = data_curves(a.data, int(round(a.tz / dts)))
    Ld = len(cd["ss_x"]) - 1
    td = np.arange(Ld + 1) * dts
    res = {}
    cks = a.ckpt.split(","); loaded = [load_net(ck) for ck in cks]
    outs, divs = integrate([n_ for n_, _ in loaded], stat, read_init(a), a.T, a.burn, a.dt, a.save_every_fwd, a.seed,
                           a.scheme, verbose=False)
    nrun = a.nrun
    for j, ck in enumerate(cks):
        meta = loaded[j][1]; out = outs[:, j * nrun:(j + 1) * nrun]; div = divs[j]
        dsv = a.dt * a.save_every_fwd; Lm = int(np.ceil(a.tz / dsv)) + 1
        cm = target_curves(np.swapaxes(out, 0, 1), Lm); tm = np.arange(Lm + 1) * dsv
        err = {}
        for k in cd:
            win = 10.0 if k.endswith("_x") else a.tz
            sel = td <= win + 1e-9
            sc = cd["ss_x" if k.endswith("_x") else "ss_z"][0]
            err[k] = float(np.sqrt(np.mean(((np.interp(td[sel], tm, cm[k]) - cd[k][sel]) / sc) ** 2)))
        res[ck] = dict(err, mean=float(np.mean(list(err.values()))), diverged=bool(div), epoch=meta.get("epoch"), val=meta.get("val"))
        print(f"{os.path.basename(ck):16s} epoch {meta.get('epoch')} held-out E_A {meta.get('val', float('nan')):.4f} | " +
              " ".join(f"{k} {v:.4f}" for k, v in err.items()) + f" | mean {res[ck]['mean']:.4f}" + (" DIVERGED" if div else ""),
              flush=True)
    groups = {}
    for ck in res:
        groups.setdefault(os.path.dirname(os.path.dirname(ck)), []).append(ck)
    sel = {g: min(c, key=lambda k: (res[k]["diverged"], res[k]["mean"])) for g, c in groups.items()}
    best = sel[next(iter(sel))]
    for g, ck in sel.items():
        print("selected", ck, flush=True)
    with open(a.outh5, "w") as f:
        json.dump(dict(results=res, selected=best, selected_by_dir=sel,
                       protocol=dict(nrun=a.nrun, T=a.T, burn=a.burn, tz=a.tz, scheme=a.scheme)), f, indent=1)


def main():
    global DEV, EPS, TRI, EZ, RESP, STATNET, QUADPHI
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "train", "evaluate", "residuals", "forward", "select"]); ap.add_argument("out")
    ap.add_argument("--q", type=int, default=1); ap.add_argument("--cond", default=""); ap.add_argument("--bw", type=float, default=3.0)
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--pairs", type=int, default=200000)
    ap.add_argument("--pairs_val", type=int, default=50000)
    ap.add_argument("--tmin_fit", type=float, default=0.2555); ap.add_argument("--tmax_fit", type=float, default=0.876)
    ap.add_argument("ckpt", nargs="?"); ap.add_argument("outh5", nargs="?")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--stat", default=""); ap.add_argument("--init", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--width", type=int, default=256); ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--features", default="neighbor_r2", choices=["neighbor_r2", "local_r2", "local_zcov"])
    ap.add_argument("--weights", default="equal", choices=["equal", "noise"])
    ap.add_argument("--stat_w", type=float, default=0.0)       # weight of the stationary-score identity in the loss
    ap.add_argument("--cache_cpu", action="store_true"); ap.add_argument("--stat_batch", type=int, default=4096)
    ap.add_argument("--resp", action="store_true"); ap.add_argument("--reuse_cache", default="")
    ap.add_argument("--quadphi", action="store_true"); ap.add_argument("--fields_only", action="store_true")
    ap.add_argument("--mean_w", type=float, default=0.0); ap.add_argument("--family_p", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8192); ap.add_argument("--lags_per_step", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--wd", type=float, default=1e-7)
    ap.add_argument("--cosine", action="store_true"); ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lr_final", type=float, default=0.01); ap.add_argument("--final_scale", type=float, default=0.01)
    ap.add_argument("--eval_every", type=int, default=2); ap.add_argument("--save_every", type=int, default=20)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--nrun", type=int, default=288); ap.add_argument("--T", type=float, default=500.0)
    ap.add_argument("--burn", type=float, default=50.0); ap.add_argument("--dt", type=float, default=7.5e-4)
    ap.add_argument("--save_every_fwd", type=int, default=49); ap.add_argument("--tz", type=float, default=60.0)
    ap.add_argument("--scheme", default="heun", choices=("em", "heun"))
    a = ap.parse_args()
    DEV = torch.device(a.device)
    EPS = torch.tensor(_EPS, device=DEV); TRI = torch.tensor(_TRI, device=DEV); EZ = torch.tensor([0.0, 0.0, 1.0], device=DEV)
    if a.stage != "prepare" and os.path.exists(os.path.join(a.out, "prep.h5")):
        with h5py.File(os.path.join(a.out, "prep.h5"), "r") as h:
            a.resp = a.resp or bool(json.loads(h.attrs["meta"]).get("resp", False))
            a.quadphi = a.quadphi or bool(json.loads(h.attrs["meta"]).get("quadphi", False))
    QUADPHI = a.quadphi
    RESP = a.resp
    if RESP:
        STATNET = SpinEnergy(a.stat, DEV)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    {"prepare": prepare, "train": train, "evaluate": evaluate, "residuals": residuals, "forward": forward,
     "select": select}[a.stage](a)


if __name__ == "__main__":
    main()
