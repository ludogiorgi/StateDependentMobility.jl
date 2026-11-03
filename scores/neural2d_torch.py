#!/usr/bin/env python
"""Neural mobility of the 2D example calibrated with the conditional-score identity (the method of fit_dm.jl), in
PyTorch, with the local energy networks of scores/ as stationary and conditional scores.

  observables      future psi = monomials of degree 1-3 (9); initial phi = coordinates and, optionally, the
                   quadratic monomials (--phi quad)
  identity         d/dt <psi(x_t) phi(x_0)> = Gamma - A[dM], Gamma = <psi(x_t) (Phi:H_phi + (Phi grad phi) . s)(x_0)>,
                   A[dM] = <psi(x_t) grad phi(x_0) . (dM^T s_{t|0})>, dM = M - Phi, Phi = -Cdot_xx(0+)
  targets          derivative form: Gamma - Cdot (local cubic, bandwidth --bwt in time units, >= one sample);
                   integrated form: int Gamma - (C(t_l) - C(t_l-1)) against int A, four-point quadrature on the
                   sampled lags (as the integrated identity of the fixed basis)
  network          as fit_dm.jl: input (x - mu)/sigma, Dense(2,128,tanh), Dense(128,128,tanh), Dense(128,4);
                   l11 = softplus, l21, l22 = softplus, a12; D = L L^T + 1e-5 I, M12 = D12 + a12, M21 = D12 - a12;
                   initialized at Phi (zero last-layer weights)
  loss             mean over channels and equations of (A - y)^2 / rms_channel(y)^2 + mean penalty on <M> - Phi

    python neural2d_torch.py prepare OUT --q Q [--phi quad] [--form integrated] [--pairs 131072]
    python neural2d_torch.py train   OUT [--epochs 400] ...
    python neural2d_torch.py export  OUT CKPT.pt OUT.h5          (weights for to_flux_2d.jl)
"""
import argparse
import json
import math
import os
import time

import numpy as np
import h5py
import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.environ.get("DATA2D", os.environ.get("CSM_2D_DATA", os.path.join(ROOT, "2D", "fixed_basis", "output", "data", "sim_alpha3.h5")))
DEV = None
PSI = [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
PHI = {"coord": [(1, 0), (0, 1)], "quad": [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]}


def mono(x, y, p):
    return x ** p[0] * y ** p[1]


def mono_grad_hess(x, y, p):
    a, b = p
    gx = a * x ** max(a - 1, 0) * y ** b if a > 0 else torch.zeros_like(x)
    gy = b * x ** a * y ** max(b - 1, 0) if b > 0 else torch.zeros_like(x)
    hxx = a * (a - 1) * x ** max(a - 2, 0) * y ** b if a > 1 else torch.zeros_like(x)
    hxy = a * b * x ** max(a - 1, 0) * y ** max(b - 1, 0) if (a > 0 and b > 0) else torch.zeros_like(x)
    hyy = b * (b - 1) * x ** a * y ** max(b - 2, 0) if b > 1 else torch.zeros_like(x)
    return gx, gy, hxx, hxy, hyy


def quadw(l):
    return [(0, 9 / 24), (1, 19 / 24), (2, -5 / 24), (3, 1 / 24)] if l == 1 else \
        [(l - 2, -1 / 24), (l - 1, 13 / 24), (l, 13 / 24), (l + 1, -1 / 24)]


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


# ---------------------------------------------------------------------------------------------------------------------
# scores (iscore.StationaryEnergy / ConditionalEnergy, 2D)
# ---------------------------------------------------------------------------------------------------------------------
def _load(path):
    with h5py.File(path, "r") as h:
        meta = json.loads(h.attrs["meta"])
        arr = {k: np.array(h[k]) for k in h.keys() if not isinstance(h[k], h5py.Group)}
    t = lambda k: torch.tensor(arr[k], dtype=torch.float64, device=DEV)
    return meta, arr, t


class LapNet:
    def __init__(self, t, depth):
        self.Wi, self.bi = t("net.inp.weight"), t("net.inp.bias")
        self.Wb = [t(f"net.blocks.{k}.weight") for k in range(depth)]; self.bb = [t(f"net.blocks.{k}.bias") for k in range(depth)]
        self.Wo, self.bo, self.Ws = t("net.out.weight"), t("net.out.bias"), t("net.skip.weight")
        self.scale = 1.0 / math.sqrt(depth)

    def __call__(self, f):
        h = torch.nn.functional.silu(f @ self.Wi.T + self.bi)
        for W, b in zip(self.Wb, self.bb):
            h = h + self.scale * torch.nn.functional.silu(h @ W.T + b)
        return (h @ self.Wo.T + self.bo)[:, 0] + (f @ self.Ws.T)[:, 0]


class Stat2D:
    def __init__(self, path):
        meta, arr, t = _load(path)
        self.net = LapNet(t, meta["depth"]); self.fmean, self.fstd = t("_fmean"), t("_fstd")
        self.xmean = torch.tensor(meta["xmean"], dtype=torch.float64, device=DEV)
        self.xstd = torch.tensor(meta["xstd"], dtype=torch.float64, device=DEV)
        Lc = torch.tril(t("conf_L")); self.A = Lc @ Lc.T + float(meta["eps_conf"]) * torch.eye(2, dtype=torch.float64, device=DEV)

    def score(self, X):
        """X (n, 2) float64 -> s (n, 2)."""
        with torch.enable_grad():
            Y = X.detach().clone().requires_grad_(True)
            xs = (Y - self.xmean) / self.xstd
            U = self.net((xs - self.fmean) / self.fstd).sum() - 0.5 * torch.sum(xs * (xs @ self.A))
            return torch.autograd.grad(U, Y)[0].detach()


class Cond2D:
    def __init__(self, path):
        meta, arr, t = _load(path)
        self.meta = meta
        self.net = LapNet(t, meta["depth"]); self.fmean, self.fstd = t("_fmean"), t("_fstd")
        self.xmean = torch.tensor(meta["xmean"], dtype=torch.float64, device=DEV)
        self.xstd = torch.tensor(meta["xstd"], dtype=torch.float64, device=DEV)
        self.dscale = torch.tensor(meta["dscale"], dtype=torch.float64, device=DEV)
        self.tmin, self.tmax, self.nfreq = float(meta["tmin"]), float(meta["tmax"]), int(meta["nfreq"])
        pairs = [(i, j) for i in range(4) for j in range(i, 4)]
        self.qa = [p[0] for p in pairs]; self.qb = [p[1] for p in pairs]

    def score(self, x0, xt, t):
        """s_{t|0} = grad_{x0} V, x0, xt (n, 2), t (n,) float64."""
        with torch.enable_grad():
            Y = x0.detach().clone().requires_grad_(True)
            rt = torch.sqrt(t)[:, None]
            w = torch.cat([(Y - self.xmean) / self.xstd, (xt - Y) / rt / self.dscale], dim=1)
            f = torch.cat([w, w[:, self.qa] * w[:, self.qb]], dim=1)
            u = (torch.log(t) - math.log(self.tmin)) / (math.log(self.tmax) - math.log(self.tmin))
            k = torch.arange(1, self.nfreq + 1, dtype=torch.float64, device=DEV) * math.pi
            tf = torch.cat([u[:, None], torch.sin(u[:, None] * k), torch.cos(u[:, None] * k)], dim=1)
            V = self.net((torch.cat([f, tf], dim=1) - self.fmean) / self.fstd).sum()
            return torch.autograd.grad(V, Y)[0].detach()


# ---------------------------------------------------------------------------------------------------------------------
# data and correlations
# ---------------------------------------------------------------------------------------------------------------------
def load_states(q):
    with h5py.File(DATA, "r") as h:
        S = np.asarray(h["trajectories/states"], dtype=np.float64)       # (traj, 2, T)
        dt0 = float(h["metadata/save_dt"][()])
    S = S[:, :, ::q]; T = S.shape[2]; b = int(math.floor(0.1 * (T - 1)))
    return np.ascontiguousarray(S[:, :, b:].transpose(0, 2, 1)), dt0 * q                     # (K, T, 2)


def xcorr(a, b, L):
    """sum_t a(t + l) b(t) / (n - l), l = 0..L."""
    n = len(a); nf = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(a, nf) * np.conj(np.fft.rfft(b, nf)), nf)[:L + 1]
    return c / (n - np.arange(L + 1))


def prepare(a):
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    A, dt = load_states(a.q)
    K, T, _ = A.shape
    phis = PHI[a.phi]; nphi = len(phis)
    va = [k for k in range(K) if k % 6 == 5]; tr = [k for k in range(K) if k % 6 != 5]
    Lmax = int(math.floor(a.tmax_fit / dt + 1e-9)) + 2
    stat, cond = Stat2D(a.stat), Cond2D(a.cond)
    # correlations C[l, psi, phi]
    Ck = np.zeros((K, Lmax + 1, 9, nphi))
    for k in range(K):
        x, y = A[k, :, 0], A[k, :, 1]
        for m, p in enumerate(PSI):
            pv = mono(x, y, p)
            for n, f in enumerate(phis):
                Ck[k, :, m, n] = xcorr(pv, mono(x, y, f), Lmax)
    C = Ck.mean(0)
    # Phi = -Cdot_{x x}(0+), one-sided local cubic with h = one sample
    w0 = local_cubic_weights(np.arange(Lmax + 1), 0, 1.0, one_sided=True) / dt
    Phi = -np.tensordot(w0, C[:, :2, :2], axes=(0, 0))
    print(f"q {a.q}: dt {dt:g}, {K} trajectories of {T} frames, Phi = {Phi.ravel()}", flush=True)
    # Gamma[l, psi, phi] = <psi(x_{t+l}) G_phi(x_t)>, G_phi = Phi:H + (Phi grad phi) . s
    Gk = np.zeros_like(Ck)
    with torch.no_grad():
        for k in range(K):
            X = torch.tensor(A[k], device=DEV)
            s = torch.cat([stat.score(X[b:b + 65536]) for b in range(0, T, 65536)])
            x, y = X[:, 0], X[:, 1]
            for n, f in enumerate(phis):
                gx, gy, hxx, hxy, hyy = mono_grad_hess(x, y, f)
                G = Phi[0, 0] * hxx + (Phi[0, 1] + Phi[1, 0]) * hxy + Phi[1, 1] * hyy + \
                    (Phi[0, 0] * gx + Phi[0, 1] * gy) * s[:, 0] + (Phi[1, 0] * gx + Phi[1, 1] * gy) * s[:, 1]
                G = G.cpu().numpy(); xn, yn = A[k, :, 0], A[k, :, 1]
                for m, p in enumerate(PSI):
                    Gk[k, :, m, n] = xcorr(mono(xn, yn, p), G, Lmax)
    Gm = Gk.mean(0)
    # equations
    lo = max(int(math.ceil(a.tmin_fit / dt - 1e-9)), 3 if a.form == "integrated" else 1)
    hi = int(math.floor(a.tmax_fit / dt + 1e-9))
    if a.form == "integrated":
        cmax = int(math.floor(cond.tmax / dt + 1e-9))
        eqs = [l for l in range(lo, hi + 1) if l + 1 <= cmax and l - 2 >= 1]
        nodes = sorted({j for l in eqs for j, _ in quadw(l)})
        Wq = np.zeros((len(eqs), len(nodes)))
        for e, l in enumerate(eqs):
            for j, w in quadw(l):
                Wq[e, nodes.index(j)] += dt * w
        y = np.einsum("en,nmf->emf", Wq, Gm[nodes]) - (C[eqs] - C[[l - 1 for l in eqs]])
        ytraj = lambda Cc, Gg: np.einsum("en,nmf->emf", Wq, Gg[nodes]) - (Cc[eqs] - Cc[[l - 1 for l in eqs]])
        yJ = np.stack([ytraj((C * K - Ck[k]) / (K - 1), (Gm * K - Gk[k]) / (K - 1)) for k in range(K)])
        y_var = (K - 1) / K * np.sum((yJ - yJ.mean(0)) ** 2, axis=0)
    else:
        hl = max(1.0, a.bwt / dt)
        eqs = list(range(lo, hi + 1)); nodes = eqs; Wq = np.eye(len(eqs))
        Wd = np.stack([local_cubic_weights(np.arange(Lmax + 1), l, hl) / dt for l in eqs])
        y = Gm[eqs] - np.tensordot(Wd, C, axes=(1, 0))
        ytraj = lambda Cc, Gg: Gg[eqs] - np.tensordot(Wd, Cc, axes=(1, 0))
    # jackknife variance of the targets over trajectories (Phi held fixed)
    yJ = np.stack([ytraj((C * K - Ck[k]) / (K - 1), (Gm * K - Gk[k]) / (K - 1)) for k in range(K)])
    y_var = (K - 1) / K * np.sum((yJ - yJ.mean(0)) ** 2, axis=0)
    print(f"{a.form}: {len(eqs)} equations at t = {eqs[0] * dt:g}..{eqs[-1] * dt:g}, {len(nodes)} node lags", flush=True)
    # pair caches at the node lags: x0, xt, s_{t|0}
    rng = np.random.default_rng(a.seed)
    for split, ids, n in (("train", tr, a.pairs), ("val", va, a.pairs_val)):
        X0 = np.empty((len(nodes), n, 2)); XT = np.empty_like(X0); SC = np.empty_like(X0)
        for j, l in enumerate(nodes):
            kk = rng.choice(ids, n); ss = rng.integers(0, T - l, n)
            X0[j] = A[kk, ss]; XT[j] = A[kk, ss + l]
            with torch.no_grad():
                for b in range(0, n, 65536):
                    x0 = torch.tensor(X0[j, b:b + 65536], device=DEV); xt = torch.tensor(XT[j, b:b + 65536], device=DEV)
                    SC[j, b:b + 65536] = cond.score(x0, xt, torch.full((x0.shape[0],), l * dt, dtype=torch.float64, device=DEV)).cpu().numpy()
        np.savez(os.path.join(a.out, f"{split}_cache.npz"), x0=X0.astype(np.float32), xt=XT.astype(np.float32), sc=SC.astype(np.float32))
        print(f"  {split} cache: {len(nodes)} lags x {n} pairs ({time.time() - t0:.0f} s)", flush=True)
    sub = A[:, ::10].reshape(-1, 2)
    np.savez(os.path.join(a.out, "prep.npz"), y=y, y_var=y_var, Wq=Wq, eqs=np.array(eqs), nodes=np.array(nodes), Phi=Phi, dt=dt, C=C, Gamma=Gm,
             phis=np.array(phis), mu=sub.mean(0), sigma=sub.std(0), meta=json.dumps(vars(a)))
    print(f"prepared in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# network, operator, training
# ---------------------------------------------------------------------------------------------------------------------
class Mob2D(torch.nn.Module):
    def __init__(self, mu, sigma, width=128):
        super().__init__()
        self.l1 = torch.nn.Linear(2, width); self.l2 = torch.nn.Linear(width, width); self.l3 = torch.nn.Linear(width, 4)
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32)); self.register_buffer("sigma", torch.tensor(sigma, dtype=torch.float32))

    def forward(self, X):
        """X (n, 2) -> M (n, 2, 2)."""
        h = torch.tanh(self.l1((X - self.mu) / self.sigma)); h = torch.tanh(self.l2(h)); r = self.l3(h)
        l11 = torch.nn.functional.softplus(r[:, 0]); l21 = r[:, 1]; l22 = torch.nn.functional.softplus(r[:, 2]); a12 = r[:, 3]
        d11 = l11 ** 2 + 1e-5; d12 = l11 * l21; d22 = l21 ** 2 + l22 ** 2 + 1e-5
        return torch.stack([torch.stack([d11, d12 + a12], -1), torch.stack([d12 - a12, d22], -1)], -2)


def init_to_phi(net, Phi, jitter=1e-5):
    sym = 0.5 * (Phi + Phi.T); ev = np.linalg.eigvalsh(sym)
    if ev.min() <= jitter:
        sym = sym + (jitter - ev.min() + 1e-6) * np.eye(2)
    L = np.linalg.cholesky(sym + jitter * np.eye(2))
    isp = lambda x: x if x > 20 else math.log(math.expm1(x))
    b = np.array([isp(max(L[0, 0], math.sqrt(jitter))), L[1, 0], isp(max(L[1, 1], math.sqrt(jitter))), 0.5 * (Phi[0, 1] - Phi[1, 0])])
    with torch.no_grad():
        net.l3.weight.zero_(); net.l3.bias.copy_(torch.tensor(b, dtype=torch.float32))


def node_operator(net, Phi, x0, xt, sc, phis):
    """A[l, psi, phi] contribution of one node lag: mean over pairs of psi(xt) grad phi(x0) . (dM^T s)."""
    dM = net(x0) - Phi
    v = torch.einsum("pij,pi->pj", dM, sc)                       # (dM^T s)_j
    xa, ya = xt[:, 0], xt[:, 1]; x0a, y0a = x0[:, 0], x0[:, 1]
    P = torch.stack([mono(xa, ya, p) for p in PSI], 1)            # (p, 9)
    Gr = torch.stack([v[:, 0] * mono_grad_hess(x0a, y0a, f)[0] + v[:, 1] * mono_grad_hess(x0a, y0a, f)[1] for f in phis], 1)
    return P.T @ Gr / x0.shape[0]                                 # (9, nphi)


def train(a):
    P = np.load(os.path.join(a.out, "prep.npz")); phis = [tuple(p) for p in P["phis"]]
    y = torch.tensor(P["y"], dtype=torch.float32, device=DEV); Wq = torch.tensor(P["Wq"], dtype=torch.float32, device=DEV)
    Phi = torch.tensor(P["Phi"], dtype=torch.float32, device=DEV)
    sc_ch = torch.sqrt(torch.mean(y ** 2, dim=0)).clamp_min(1e-12)              # per-channel target scale
    if a.weights == "noise":
        # inverse noise of each equation (jackknife variance of the target, floor 1e-2 of the median), as the weighted
        # least squares of the fixed basis; expressed as a per-equation scale so the loss keeps its normalization
        v = np.maximum(P["y_var"], 1e-2 * np.median(P["y_var"][P["y_var"] > 0]))
        wv = 1.0 / v; wv = wv / np.mean(wv * P["y"] ** 2) * np.mean(P["y"] ** 2 / (np.mean(P["y"] ** 2, axis=0) + 1e-30))
        sc_eq = torch.tensor(1.0 / np.sqrt(wv), dtype=torch.float32, device=DEV)
    else:
        sc_eq = sc_ch.expand_as(y)
    ld = lambda s: {k: torch.tensor(v, device=DEV) for k, v in np.load(os.path.join(a.out, f"{s}_cache.npz")).items()}
    TR, VA = ld("train"), ld("val")
    nn_, npairs = TR["x0"].shape[0], TR["x0"].shape[1]
    torch.manual_seed(a.seed)
    net = Mob2D(P["mu"], P["sigma"], a.width).to(DEV); init_to_phi(net, P["Phi"])
    anchors = TR["x0"][:, :4096].reshape(-1, 2)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    steps = a.epochs * a.batches
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    neq = y.shape[0]

    def full(cache):
        n_ = cache["x0"].shape[1]; out = []
        with torch.no_grad():
            for j in range(cache["x0"].shape[0]):
                acc = 0
                for b in range(0, n_, 65536):
                    e = min(b + 65536, n_)
                    acc = acc + node_operator(net, Phi, cache["x0"][j, b:e], cache["xt"][j, b:e], cache["sc"][j, b:e], phis) * (e - b)
                out.append(acc / n_)
            return torch.einsum("en,nmf->emf", Wq, torch.stack(out))
    best = (np.inf, -1); t0 = time.time(); os.makedirs(os.path.join(a.out, a.tag), exist_ok=True)
    for ep in range(a.epochs + 1):
        run = float("nan")
        if ep > 0:
            run = 0.0
            for _ in range(a.batches):
                eq = torch.randint(0, neq, (a.eq_batch,), device=DEV)
                nodes_used = torch.nonzero(Wq[eq].abs().sum(0) > 0).ravel()
                pidx = torch.randint(0, npairs, (a.batch,), device=DEV)
                An = torch.stack([node_operator(net, Phi, TR["x0"][j][pidx], TR["xt"][j][pidx], TR["sc"][j][pidx], phis)
                                  if (j == nodes_used).any() else torch.zeros((9, len(phis)), device=DEV) for j in range(nn_)])
                Ae = torch.einsum("en,nmf->emf", Wq[eq], An)
                loss = torch.mean(((Ae - y[eq]) / sc_eq[eq]) ** 2)
                dm = net(anchors).mean(0) - Phi
                loss = loss + a.mean_w * torch.sum(dm ** 2) / torch.sum(Phi ** 2)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); run += float(loss)
            run /= a.batches
        if ep % a.eval_every == 0 or ep == a.epochs:
            Av = full(VA); ev = float(torch.sqrt(torch.mean(((Av - y) / sc_eq) ** 2)))
            tag = ""
            if ev < best[0]:
                best = (ev, ep); torch.save(net.state_dict(), os.path.join(a.out, a.tag, "best.pt")); tag = " *"
            print(f"epoch {ep:4d} | train {run:.5f} | held-out normalized RMSE {ev:.4f} | {time.time() - t0:.0f} s{tag}", flush=True)
    At = full(TR)
    print(f"best held-out {best[0]:.4f} at epoch {best[1]}; train normalized RMSE (last) {float(torch.sqrt(torch.mean(((At - y) / sc_ch) ** 2))):.4f}", flush=True)


def evaluate(a):
    """Field and drift errors on the evaluation sample of dt2d_fit.jl (truth2d.h5: reference fields, network score)."""
    P = np.load(os.path.join(a.out, "prep.npz"))
    net = Mob2D(P["mu"], P["sigma"], a.width).to(DEV); net.load_state_dict(torch.load(a.ckpt, map_location=DEV))
    with h5py.File(a.truth, "r") as h:
        X = np.asarray(h["X"]).T; d11, d12, d22, r = (np.asarray(h[k]) for k in ("d11", "d12", "d22", "r"))
        F = np.asarray(h["F"]).T; S = np.asarray(h["s"]).T
    Xt = torch.tensor(X, dtype=torch.float32, device=DEV).requires_grad_(True)
    M = net(Xt)
    div = []
    for i in range(2):
        g = [torch.autograd.grad(M[:, i, j].sum(), Xt, retain_graph=True)[0][:, j] for j in range(2)]
        div.append((g[0] + g[1]).detach())
    M = M.detach().cpu().numpy(); div = torch.stack(div, 1).cpu().numpy()
    m11, m12, m21, m22 = M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1]
    nd12 = 0.5 * (m12 + m21); nr = 0.5 * (m21 - m12)
    nD = np.sqrt(np.mean((d11 - d11.mean()) ** 2 + 2 * (d12 - d12.mean()) ** 2 + (d22 - d22.mean()) ** 2))
    eD = np.sqrt(np.mean((m11 - d11) ** 2 + 2 * (nd12 - d12) ** 2 + (m22 - d22) ** 2)) / nD
    er = np.sqrt(np.mean((nr - r) ** 2)) / np.std(r)
    b1 = m11 * S[:, 0] + m12 * S[:, 1] + div[:, 0]; b2 = m21 * S[:, 0] + m22 * S[:, 1] + div[:, 1]
    nF = np.sqrt(np.mean(np.sum((F - F.mean(0)) ** 2, 1)))
    eF = np.sqrt(np.mean((b1 - F[:, 0]) ** 2 + (b2 - F[:, 1]) ** 2)) / nF
    print(json.dumps(dict(eD=float(eD), er=float(er), eF=float(eF), ckpt=a.ckpt)), flush=True)


def export(a):
    P = np.load(os.path.join(a.out, "prep.npz"))
    sd = torch.load(a.ckpt, map_location="cpu")
    with h5py.File(a.outh5, "w") as h:
        for k in ("l1", "l2", "l3"):
            h[f"{k}/weight"] = sd[f"{k}.weight"].numpy().astype(np.float64); h[f"{k}/bias"] = sd[f"{k}.bias"].numpy().astype(np.float64)
        h["mu"] = sd["mu"].numpy().astype(np.float64); h["sigma"] = sd["sigma"].numpy().astype(np.float64)
        h["Phi"] = P["Phi"]
    print("exported", a.outh5)


def main():
    global DEV
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "train", "evaluate", "export"]); ap.add_argument("out")
    ap.add_argument("--truth", default="truth2d.h5")
    ap.add_argument("ckpt", nargs="?"); ap.add_argument("outh5", nargs="?")
    M = os.path.join(ROOT, "scores", "output", "models")
    ap.add_argument("--q", type=int, default=1); ap.add_argument("--phi", default="coord", choices=list(PHI))
    ap.add_argument("--form", default="derivative", choices=["derivative", "integrated"])
    ap.add_argument("--bwt", type=float, default=0.03)
    ap.add_argument("--tmin_fit", type=float, default=0.025); ap.add_argument("--tmax_fit", type=float, default=1.48)
    ap.add_argument("--stat", default=os.path.join(M, "v2_2d_q1_w64_d3.h5")); ap.add_argument("--cond", default=os.path.join(M, "cond2d_w128_d3.h5"))
    ap.add_argument("--pairs", type=int, default=131072); ap.add_argument("--pairs_val", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=400); ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32768); ap.add_argument("--eq_batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--mean_w", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=10); ap.add_argument("--tag", default="run")
    ap.add_argument("--weights", default="channel", choices=["channel", "noise"])
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    DEV = torch.device(a.device)
    {"prepare": prepare, "train": train, "evaluate": evaluate, "export": export}[a.stage](a)


if __name__ == "__main__":
    main()
