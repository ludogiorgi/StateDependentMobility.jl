#!/usr/bin/env python
"""PyTorch forward simulation of soft-spin mobility models on the generic onsite
library with a stationary local energy network (iscore.StationaryEnergy, spin chain) read from its HDF5 file.
The integrator is Euler-Maruyama or the Heun predictor-corrector for the drift
with the Ito noise of the start of the step (--scheme heun).

    python forward_spin_torch.py SCORE.h5 COEFS.h5 OUTDIR --init INIT.h5 [--names a,b] [--scheme heun] [--device cuda:0]

INIT.h5 holds `init` (nrun, N, 3), the initial states (write_spin_init.py draws them from the data).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import h5py
import torch

LIB = [(p, g) for g in ("I", "Z", "Ae", "S", "C", "W", "P") for p in ("one", "z", "rho", "z2")
       if {"I": 0, "Z": 0, "Ae": 0, "S": 1, "C": 1, "W": 1, "P": 2}[g] + {"one": 0, "z": 1, "rho": 2, "z2": 2}[p] <= 2]


def library_fields_np(X):
    """All 19 fields at X (n, N, 3): matrices (n, N, 19, 3, 3) and row divergences (n, N, 19, 3) (numpy)."""
    m1, m2, m3 = X[..., 0], X[..., 1], X[..., 2]
    z = np.zeros_like(m1); o = np.ones_like(m1)
    rho = m1 * m1 + m2 * m2 + m3 * m3

    def mat(rows):
        return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)

    gens = {
        "I": (mat([[o, z, z], [z, o, z], [z, z, o]]), np.stack([z, z, z], -1)),
        "Z": (mat([[z, z, z], [z, z, z], [z, z, o]]), np.stack([z, z, z], -1)),
        "Ae": (mat([[z, -o, z], [o, z, z], [z, z, z]]), np.stack([z, z, z], -1)),
        "S": (mat([[z, z, m1 / 2], [z, z, m2 / 2], [m1 / 2, m2 / 2, m3]]), np.stack([z, z, 2 * o], -1)),
        "C": (mat([[z, -m3, m2], [m3, z, -m1], [-m2, m1, z]]), np.stack([z, z, z], -1)),
        "W": (mat([[z, z, -m1], [z, z, -m2], [m1, m2, z]]), np.stack([z, z, 2 * o], -1)),
        "P": (mat([[m1 * m1, m1 * m2, m1 * m3], [m2 * m1, m2 * m2, m2 * m3], [m3 * m1, m3 * m2, m3 * m3]]), 4 * X),
    }
    scal = {"one": (o, np.stack([z, z, z], -1)), "z": (m3, np.stack([z, z, o], -1)),
            "rho": (rho, 2 * X), "z2": (m3 * m3, np.stack([z, z, 2 * m3], -1))}
    Fs, Rs = [], []
    for p, g in LIB:
        G, rg = gens[g]; s, ds = scal[p]
        Fs.append(s[..., None, None] * G)
        Rs.append(np.sum(G * ds[..., None, :], axis=-1) + s[..., None] * rg)
    return np.stack(Fs, axis=2), np.stack(Rs, axis=2)


def polynomial_tensors(C):
    """B(m) = T0 + T1 m + T2 (m m) and div B = d0 + D1 m of each model."""
    rng = np.random.default_rng(0)
    P = rng.normal(size=(64, 1, 3))
    F, R = library_fields_np(P)
    F = F[:, 0]; R = R[:, 0]
    m = P[:, 0]
    V = np.concatenate([np.ones((64, 1)), m, np.einsum("pa,pb->pab", m, m).reshape(64, 9)], axis=1)
    Vl = np.concatenate([np.ones((64, 1)), m], axis=1)
    coefF = np.linalg.lstsq(V, F.reshape(64, -1), rcond=None)[0].reshape(13, 19, 3, 3)
    coefR = np.linalg.lstsq(Vl, R.reshape(64, -1), rcond=None)[0].reshape(4, 19, 3)
    T = np.einsum("nk,jkab->njab", C.astype(np.float64), coefF)
    Dv = np.einsum("nk,jka->nja", C.astype(np.float64), coefR)
    return (T[:, 0], T[:, 1:4].transpose(0, 2, 3, 1), T[:, 4:].reshape(-1, 3, 3, 3, 3).transpose(0, 3, 4, 1, 2),
            Dv[:, 0], Dv[:, 1:].transpose(0, 2, 1))


def spin_quadratic_forms(nvec):
    W = 3 * nvec
    Q = []
    for p in range(nvec):
        for q in range(p, nvec):
            A = np.zeros((W, W)); A[3 * p + 2, 3 * q + 2] += 0.5; A[3 * q + 2, 3 * p + 2] += 0.5; Q.append(A)
    for p in range(nvec):
        for q in range(p, nvec):
            A = np.zeros((W, W))
            for k in (0, 1):
                A[3 * p + k, 3 * q + k] += 0.5; A[3 * q + k, 3 * p + k] += 0.5
            Q.append(A)
    for p in range(nvec):
        for q in range(p + 1, nvec):
            A = np.zeros((W, W))
            A[3 * p + 0, 3 * q + 1] += 0.5; A[3 * q + 1, 3 * p + 0] += 0.5
            A[3 * p + 1, 3 * q + 0] -= 0.5; A[3 * q + 0, 3 * p + 1] -= 0.5
            Q.append(A)
    return np.stack(Q)


def reversal_permutation(P, c):
    return np.array([(P - 1 - j) * c + a for j in range(P) for a in range(c)])


class SpinEnergy(torch.nn.Module):
    """iscore.StationaryEnergy for the spin chain (value only; the score is its autograd gradient)."""

    def __init__(self, path, device):
        super().__init__()
        with h5py.File(path, "r") as h:
            meta = json.loads(h.attrs["meta"])
            arr = {k: np.array(h[k]) for k in h.keys() if k not in ("meta",) and not isinstance(h[k], h5py.Group)}
            arr.update({f"net.{g}.{k}": np.array(h["net"][g][k]) for g in h["net"] if g != "blocks"
                        for k in h["net"][g]} if "net" in h and isinstance(h["net"], h5py.Group) else {})
        assert meta["system"] == "spin"
        self.r = meta["r"]; self.depth = meta["depth"]
        t = lambda k: torch.tensor(arr[k], dtype=torch.float32, device=device)
        self.offsets = list(range(-self.r, self.r + 1)); P = len(self.offsets)
        Q = spin_quadratic_forms(P); perm = reversal_permutation(P, 3); Qr = Q[:, perm][:, :, perm]
        self.F = Q.shape[0]
        self.Q = torch.tensor(np.concatenate([Q, Qr]), dtype=torch.float32, device=device)
        Qa = np.concatenate([Q, Qr])                                          # (2F, W, W), symmetric
        self.Qcat = torch.tensor(Qa.transpose(2, 0, 1).reshape(Qa.shape[2], -1), dtype=torch.float32, device=device)
        self.fmean = t("_fmean"); self.fstd = t("_fstd")
        self.Wi = t("net.inp.weight"); self.bi = t("net.inp.bias")
        self.Wb = [t(f"net.blocks.{k}.weight") for k in range(self.depth)]
        self.bb = [t(f"net.blocks.{k}.bias") for k in range(self.depth)]
        self.Wo = t("net.out.weight"); self.bo = t("net.out.bias"); self.Ws = t("net.skip.weight")
        th = float(arr["conf_theta"][0])
        self.kappa = (math.log1p(math.exp(th)) if th < 30 else th) + float(meta["eps_conf"])
        self.scale = 1.0 / math.sqrt(self.depth)

    def net(self, f):
        h = torch.nn.functional.silu(f @ self.Wi.T + self.bi)
        for W, b in zip(self.Wb, self.bb):
            h = h + self.scale * torch.nn.functional.silu(h @ W.T + b)
        return (h @ self.Wo.T + self.bo)[:, 0] + (f @ self.Ws.T)[:, 0]

    def energy(self, X):
        B, N, c = X.shape
        Z = torch.stack([torch.roll(X, -o, dims=1) for o in self.offsets], dim=2).reshape(B * N, -1)
        f = torch.einsum("fij,mi,mj->mf", self.Q, Z, Z)
        u = 0.5 * (self.net((f[:, :self.F] - self.fmean) / self.fstd) + self.net((f[:, self.F:] - self.fmean) / self.fstd))
        rho = torch.sum(X * X, dim=-1)
        return u.reshape(B, N).sum(1) - 0.25 * self.kappa * torch.sum(rho * rho, dim=-1)

    def score_autograd(self, X):
        with torch.enable_grad():
            Y = X.detach().requires_grad_(True)
            return torch.autograd.grad(self.energy(Y).sum(), Y)[0]

    def net_grad(self, f):
        """Gradient of the patch network with respect to its (standardized) features, by explicit backpropagation."""
        sig = torch.sigmoid
        z = f @ self.Wi.T + self.bi; s0 = sig(z); h = z * s0; d0 = s0 * (1 + z * (1 - s0))
        ds = []
        for W, b in zip(self.Wb, self.bb):
            z = h @ W.T + b; sz = sig(z); ds.append(sz * (1 + z * (1 - sz))); h = h + self.scale * z * sz
        g = self.Wo.expand(f.shape[0], -1)
        for W, d in zip(reversed(self.Wb), reversed(ds)):
            g = g + self.scale * ((d * g) @ W)
        return (d0 * g) @ self.Wi + self.Ws

    def score(self, X):
        """Exact score: features w^T Q w of every patch, explicit backpropagation, scatter to the sites."""
        B, N, c = X.shape
        P = len(self.offsets); W = P * c; F2 = self.Q.shape[0]
        Z = torch.stack([torch.roll(X, -o, dims=1) for o in self.offsets], dim=2).reshape(B * N, W)
        QZ = (Z @ self.Qcat).reshape(B * N, F2, W)                         # Q_k w
        f = torch.sum(QZ * Z[:, None, :], dim=-1)
        F = self.F
        g = torch.cat([self.net_grad((f[:, :F] - self.fmean) / self.fstd), self.net_grad((f[:, F:] - self.fmean) / self.fstd)],
                      dim=1) * (0.5 / torch.cat([self.fstd, self.fstd]))
        Gp = (2.0 * torch.einsum("mk,mkw->mw", g, QZ)).reshape(B, N, P, c)
        S = sum(torch.roll(Gp[:, :, j, :], o, dims=1) for j, o in enumerate(self.offsets))
        rho = torch.sum(X * X, dim=-1, keepdim=True)
        return S - self.kappa * rho * X


class SpinConditional(torch.nn.Module):
    """iscore.ConditionalEnergy for the spin chain: s_{t|0} = grad_{x0} V(x0, xt, t) by explicit backpropagation."""

    def __init__(self, path, device):
        super().__init__()
        with h5py.File(path, "r") as h:
            meta = json.loads(h.attrs["meta"])
            arr = {k: np.array(h[k]) for k in h.keys() if not isinstance(h[k], h5py.Group)}
        assert meta["system"] == "spin" and meta["kind"] == "conditional"
        self.r = meta["r"]; self.depth = meta["depth"]; self.nfreq = meta["nfreq"]
        self.tmin = float(meta["tmin"]); self.tmax = float(meta["tmax"])
        t = lambda k: torch.tensor(arr[k], dtype=torch.float32, device=device)
        self.offsets = list(range(-self.r, self.r + 1)); P = len(self.offsets)
        Q = spin_quadratic_forms(2 * P)
        perm = np.array([b * P * 3 + (P - 1 - j) * 3 + a_ for b in range(2) for j in range(P) for a_ in range(3)])
        Qr = Q[:, perm][:, :, perm]
        Qa = np.concatenate([Q, Qr]); self.F = Q.shape[0]; self.W2 = Qa.shape[1]
        self.Qflat = torch.tensor(Qa.reshape(Qa.shape[0], -1).T.copy(), dtype=torch.float32, device=device)   # (W2*W2, 2F)
        self.fmean = t("_fmean"); self.fstd = t("_fstd")
        self.Wi = t("net.inp.weight"); self.bi = t("net.inp.bias")
        self.Wb = [t(f"net.blocks.{k}.weight") for k in range(self.depth)]
        self.bb = [t(f"net.blocks.{k}.bias") for k in range(self.depth)]
        self.Wo = t("net.out.weight"); self.Ws = t("net.skip.weight")
        self.scale = 1.0 / math.sqrt(self.depth)
        self.kf = torch.arange(1, self.nfreq + 1, dtype=torch.float32, device=device) * math.pi

    net_grad = SpinEnergy.net_grad

    def score(self, x0, xt, t):
        """x0, xt (B, N, 3), t (B,) -> s_{t|0} (B, N, 3)."""
        B, N, c = x0.shape
        P = len(self.offsets); W = P * c; F = self.F
        rt = torch.sqrt(t)
        Z0 = torch.stack([torch.roll(x0, -o, dims=1) for o in self.offsets], dim=2).reshape(B * N, W)
        dl = (xt - x0) / rt[:, None, None]
        Zd = torch.stack([torch.roll(dl, -o, dims=1) for o in self.offsets], dim=2).reshape(B * N, W)
        w = torch.cat([Z0, Zd], dim=1)                                             # (M, 2W)
        M_ = w.shape[0]
        f = (w[:, :, None] * w[:, None, :]).reshape(M_, -1) @ self.Qflat             # w^T Q_k w, (M, 2F)
        rtp = rt.repeat_interleave(N)
        u = (torch.log(t) - math.log(self.tmin)) / (math.log(self.tmax) - math.log(self.tmin))
        ang = u[:, None] * self.kf[None, :]
        tf = torch.cat([u[:, None], torch.sin(ang), torch.cos(ang)], dim=-1).repeat_interleave(N, dim=0)
        g = torch.cat([self.net_grad((torch.cat([f[:, k * F:(k + 1) * F], tf], dim=-1) - self.fmean) / self.fstd)[:, :F]
                       / self.fstd[:F] for k in (0, 1)], dim=1) * 0.5                # dV / df_k
        Qg = (g @ self.Qflat.T).reshape(M_, self.W2, self.W2)                        # sum_k g_k Q_k
        Qw = 2.0 * torch.einsum("mij,mj->mi", Qg, w)                                 # dV / dw
        gp = Qw[:, :W] - Qw[:, W:] / rtp[:, None]                                    # chain rule: dw/dx0
        Gp = gp.reshape(B, N, P, c)
        return sum(torch.roll(Gp[:, :, j, :], o, dims=1) for j, o in enumerate(self.offsets))


def clipped_cholesky(B):
    a11, a22, a33 = B[..., 0, 0], B[..., 1, 1], B[..., 2, 2]
    a21 = (B[..., 1, 0] + B[..., 0, 1]) / 2; a31 = (B[..., 2, 0] + B[..., 0, 2]) / 2
    a32 = (B[..., 2, 1] + B[..., 1, 2]) / 2
    l11 = torch.sqrt(torch.clamp(a11, min=0.0))
    safe = lambda x: torch.where(x > 0, x, torch.ones_like(x))
    l21 = torch.where(l11 > 0, a21 / safe(l11), torch.zeros_like(a21)); l31 = torch.where(l11 > 0, a31 / safe(l11), torch.zeros_like(a31))
    l22 = torch.sqrt(torch.clamp(a22 - l21 * l21, min=0.0))
    l32 = torch.where(l22 > 0, (a32 - l31 * l21) / safe(l22), torch.zeros_like(a32))
    l33 = torch.sqrt(torch.clamp(a33 - l31 * l31 - l32 * l32, min=0.0))
    return l11, l21, l22, l31, l32, l33


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score"); ap.add_argument("coefs"); ap.add_argument("outdir")
    ap.add_argument("--init", required=True)
    ap.add_argument("--names", default=""); ap.add_argument("--nrun", type=int, default=288)
    ap.add_argument("--T", type=float, default=500.0); ap.add_argument("--burn", type=float, default=50.0)
    ap.add_argument("--dt", type=float, default=7.5e-4); ap.add_argument("--save_every", type=int, default=49)
    ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--scheme", default="em", choices=("em", "heun"))
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)
    os.makedirs(a.outdir, exist_ok=True)
    with h5py.File(a.coefs, "r") as h:
        names = [n.decode() if isinstance(n, bytes) else n for n in h["names"][()]]
        C = np.array(h["c"], dtype=np.float64)
        lib = [s.decode() if isinstance(s, bytes) else s for s in h["lib"][()]]
    if C.shape[0] != len(names):
        C = C.T
    assert lib == [f"{p} {g}" for p, g in LIB], "library order mismatch"
    if a.names:
        sel = [names.index(n) for n in a.names.split(",")]
        names = [names[i] for i in sel]; C = C[sel]
    nm = len(names)
    model = SpinEnergy(a.score, dev)
    with h5py.File(a.init, "r") as h:
        init = np.array(h["init"], dtype=np.float32)[:a.nrun]
    X = torch.tensor(np.tile(init, (nm, 1, 1)), device=dev)
    T0, T1, T2, d0, D1 = [torch.tensor(np.repeat(A, a.nrun, axis=0), dtype=torch.float32, device=dev)
                          for A in polynomial_tensors(C)]
    torch.manual_seed(a.seed)
    sq = float(np.sqrt(2 * a.dt)); dt = a.dt

    def drift_B(X):
        S = model.score(X)
        B = T0[:, None] + torch.einsum("nabc,nic->niab", T1, X) + torch.einsum("nabcd,nic,nid->niab", T2, X, X)
        rd = d0[:, None] + torch.einsum("nac,nic->nia", D1, X)
        return torch.sum(B * S[..., None, :], dim=-1) + rd, B

    def one_step_xi(X, xi):
        f0, B = drift_B(X)
        if a.scheme == "heun":
            f1, _ = drift_B(X + f0 * dt)
            f0 = 0.5 * (f0 + f1)
        l11, l21, l22, l31, l32, l33 = clipped_cholesky(B)
        eta = torch.stack([l11 * xi[..., 0], l21 * xi[..., 0] + l22 * xi[..., 1],
                           l31 * xi[..., 0] + l32 * xi[..., 1] + l33 * xi[..., 2]], dim=-1)
        return X + f0 * dt + sq * eta

    if a.check:
        S1 = model.score(X[:512]); S2 = model.score_autograd(X[:512])
        print(f"explicit vs autograd score: {float((S1 - S2).norm() / S2.norm()):.2e}", flush=True)
    step_xi = torch.compile(one_step_xi) if a.compile else one_step_xi

    def one_step(X):
        return step_xi(X, torch.randn_like(X))

    nburn = int(round(a.burn / dt)); nsave = int(round(a.T / (dt * a.save_every))) + 1
    out = np.empty((nsave, nm * a.nrun, X.shape[1], 3), dtype=np.float32)
    diverged = np.zeros(nm, dtype=bool)
    t0 = time.time()
    with torch.no_grad():
        for s in range(nburn):
            X = one_step(X)
        print(f"burn-in done ({time.time() - t0:.0f} s)", flush=True)
        for s in range(nsave):
            for _ in range(a.save_every):
                X = one_step(X)
            Xh = X.cpu().numpy()
            out[s] = Xh
            bad = ~np.isfinite(Xh).all(axis=(1, 2)) | (np.abs(Xh).max(axis=(1, 2)) > 20)
            if bad.any():
                for j in range(nm):
                    if bad[j * a.nrun:(j + 1) * a.nrun].any() and not diverged[j]:
                        diverged[j] = True; print(f"model {names[j]} diverged at save {s}", flush=True)
                Xh = np.where(np.isfinite(Xh), np.clip(Xh, -20, 20), 0.0); X = torch.tensor(Xh, device=dev)
            if s % 1000 == 0:
                print(f"save {s}/{nsave} ({time.time() - t0:.0f} s)", flush=True)
    times = np.arange(nsave) * dt * a.save_every
    for j, nm_ in enumerate(names):
        with h5py.File(os.path.join(a.outdir, nm_.replace("/", "_") + ".h5"), "w") as g:
            g["trajectories/states"] = out[:, j * a.nrun:(j + 1) * a.nrun].transpose(1, 3, 2, 0)
            g["trajectories/time"] = times
            g["metadata/diverged"] = int(diverged[j]); g["metadata/dt"] = dt
            g["metadata/model"] = nm_; g["metadata/scheme"] = a.scheme
            g["metadata/score_bson"] = os.path.abspath(a.score)
            g["metadata/fields"] = "; ".join(f"{LIB[k][0]} {LIB[k][1]} {C[j, k]:.10g}" for k in range(19) if C[j, k] != 0)
            g["metadata/nonpd_steps"] = 0
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
