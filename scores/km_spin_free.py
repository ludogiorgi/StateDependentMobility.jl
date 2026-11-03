#!/usr/bin/env python
"""Score-free Kramers--Moyal calibration of the soft-spin chain and its forward simulation.

The drift f_i and the onsite diffusion tensor D_i are fitted directly from the first two conditional moments of the
increments, on libraries that do not involve the score:
  drift (23 vector fields of m = m_i and n = m_{i-1} + m_{i+1}, axially equivariant)
      m * {1, rho, rho^2, rho^3, m_z^2, rho m_z^2, m.n, rho m.n},  n * {1, rho, m_z^2, m.n},
      m_z e_z * {1, rho, rho^2, m_z^2, m.n},  n_z e_z * {1, rho},  (m x n) * {1, rho},  m_z (m x e_z) * {1, rho}
  diffusion (the 11 symmetric onsite fields of the fixed-basis library)
      {1, m_z, rho, m_z^2} * {I, e_z e_z^T},  {1, m_z} * sym(m e_z^T),  m m^T
These contain the exact drift A h - gamma m x h + Theta (4 alpha_par - 2 alpha_perp) m and diffusion Theta A.
Variants: conventional (second moment of the increments) and drift-centered (second moment of dm - f dt).

    python km_spin_free.py fit DATA.h5 GRID.h5 OUT.h5            (numpy; coefficients, field and drift errors)
    python km_spin_free.py forward COEFS.h5 OUTDIR --init INIT.h5 [--device cuda:0]   (torch; Heun drift, Ito noise)
"""
import argparse, math, os, time
import numpy as np
import h5py

DRIFT_NAMES = ["m", "rho m", "rho^2 m", "rho^3 m", "mz^2 m", "rho mz^2 m", "(m.n) m", "rho (m.n) m",
               "n", "rho n", "mz^2 n", "(m.n) n",
               "mz ez", "rho mz ez", "rho^2 mz ez", "mz^3 ez", "(m.n) mz ez",
               "nz ez", "rho nz ez", "m x n", "rho m x n", "mz m x ez", "rho mz m x ez"]
DIFF_NAMES = ["I", "ez ez", "mz I", "mz ez ez", "rho I", "rho ez ez", "mz^2 I", "mz^2 ez ez",
              "sym(m ez)", "mz sym(m ez)", "m m^T"]
KF, KD = len(DRIFT_NAMES), len(DIFF_NAMES)


def _roll(x, s, xp):
    return np.roll(x, s, axis=-2) if xp is np else xp.roll(x, s, dims=-2)


def _dot(a, b, xp):
    return (a * b).sum(-1, keepdims=True) if xp is np else (a * b).sum(-1, keepdim=True)


def drift_fields(m, xp=np):
    """m: (..., N, 3) -> (..., N, KF, 3)."""
    n = _roll(m, 1, xp) + _roll(m, -1, xp)
    rho = _dot(m, m, xp); mz = m[..., 2:3]; mn = _dot(m, n, xp)
    ez = xp.zeros_like(m); ez[..., 2] = 1.0
    mzez = mz * ez; nzez = n[..., 2:3] * ez
    mxn = xp.cross(m, n) if xp is np else xp.linalg.cross(m, n)
    mxez = xp.stack([m[..., 1], -m[..., 0], xp.zeros_like(m[..., 0])], -1)          # m x e_z
    F = [m, rho * m, rho ** 2 * m, rho ** 3 * m, mz ** 2 * m, rho * mz ** 2 * m, mn * m, rho * mn * m,
         n, rho * n, mz ** 2 * n, mn * n,
         mzez, rho * mzez, rho ** 2 * mzez, mz ** 2 * mzez, mn * mzez,
         nzez, rho * nzez, mxn, rho * mxn, mz * mxez, rho * mz * mxez]
    return xp.stack(F, -2)


def diff_fields(m, xp=np):
    """m: (..., 3) -> (..., KD, 3, 3)."""
    rho = (m * m).sum(-1)[..., None, None]; mz = m[..., 2][..., None, None]
    eye = xp.eye(3, dtype=m.dtype) if xp is np else xp.eye(3, dtype=m.dtype, device=m.device)
    I = xp.broadcast_to(eye, m.shape[:-1] + (3, 3))
    ezez = xp.zeros_like(I); ezez[..., 2, 2] = 1.0
    me = xp.zeros_like(I); me[..., :, 2] = m; me = 0.5 * (me + me.swapaxes(-1, -2))
    mm = m[..., :, None] * m[..., None, :]
    return xp.stack([I, ezez, mz * I, mz * ezez, rho * I, rho * ezez, mz ** 2 * I, mz ** 2 * ezez, me, mz * me, mm], -3)


def exact(m, P):
    """Exact drift and diffusion of Eq. (soft_spin_ll_sde_results) with the parameters P."""
    n = np.roll(m, 1, axis=-2) + np.roll(m, -1, axis=-2)
    rho = (m * m).sum(-1, keepdims=True)
    h = -P["lam"] * (rho - P["mstar"] ** 2) * m + P["J"] * (n - 2 * m)
    h[..., 2] += P["Kz"] * m[..., 2]
    mh = (m * h).sum(-1, keepdims=True)
    Ah = P["eps"] * h + P["ap"] * (rho * h - m * mh) + P["al"] * m * mh
    f = Ah - P["gamma"] * np.cross(m, h) + P["Theta"] * (4 * P["al"] - 2 * P["ap"]) * m
    return f


PAR = dict(lam=10.0, mstar=1.0, J=0.35, Kz=0.5, Theta=0.2, gamma=4.0, ap=0.25, al=0.03, eps=1e-2)


def fit(a):
    D = h5py.File(a.data, "r")["trajectories/states"]                 # (K, 3, N, T)
    K, _, N, nt = D.shape; start = int(math.floor(0.1 * (nt - 1)))
    G = h5py.File(a.grid, "r"); mz_g, mp_g, wt, sup = G["mz"][()], G["mp"][()], G["weights"][()], G["support"][()]
    # weights are stored (mz, mp) in Julia order
    if wt.shape != (len(mz_g), len(mp_g)):
        wt, sup = wt.T, sup.T
    Mg = np.stack(np.meshgrid(mp_g, np.zeros(1), mz_g, indexing="ij"), -1)[:, 0]      # (mp, mz, 3) = (p, 0, z)
    Mg = Mg.transpose(1, 0, 2)                                                       # (mz, mp, 3)
    rho_g = (Mg ** 2).sum(-1); nhat = Mg / np.sqrt(np.maximum(rho_g, 1e-12))[..., None]
    truth_perp = PAR["Theta"] * (PAR["eps"] + PAR["ap"] * rho_g); truth_par = PAR["Theta"] * (PAR["eps"] + PAR["al"] * rho_g)
    Sg = diff_fields(Mg)                                                             # (mz, mp, KD, 3, 3)
    ok = np.isfinite(wt) & (wt > 0)
    def maperr(f, t):
        return math.sqrt(np.sum(wt[ok] * (f[ok] - t[ok]) ** 2) / np.sum(wt[ok] * t[ok] ** 2))
    # drift-error frames (every 1000th saved state of every trajectory, as run_spin_dt_iscore.jl)
    Xe = np.concatenate([np.asarray(D[k][:, :, start::1000], dtype=np.float64).transpose(2, 1, 0) for k in range(K)])
    Fe = exact(Xe, PAR); GFe = drift_fields(Xe)
    rows = []; coefs = {}
    for q in (1, 2, 4, 8, 16):
        dt = 0.0365 * q; stride = max(1, 8 // q); t0 = time.time()
        AF = np.zeros((KF, KF)); bF = np.zeros(KF)
        def frames(k):
            x = np.asarray(D[k][:, :, start::q], dtype=np.float64).transpose(2, 1, 0)   # (T, N, 3)
            return x[:-1:stride], x[1::stride][:len(x[:-1:stride])]
        for k in range(K):
            x0, x1 = frames(k); Gf = drift_fields(x0); y = (x1 - x0) / dt
            AF += np.einsum("tnka,tnla->kl", Gf, Gf); bF += np.einsum("tnka,tna->k", Gf, y)
        a_f = np.linalg.solve(AF, bF)
        for v in ("raw", "centered"):
            AD = np.zeros((KD, KD)); bD = np.zeros(KD)
            for k in range(K):
                x0, x1 = frames(k); dx = x1 - x0
                if v == "centered":
                    dx = dx - np.einsum("tnka,k->tna", drift_fields(x0), a_f) * dt
                Y = dx[..., :, None] * dx[..., None, :] / (2 * dt); Sf = diff_fields(x0)
                AD += np.einsum("tnkab,tnlab->kl", Sf, Sf); bD += np.einsum("tnkab,tnab->k", Sf, Y)
            b_d = np.linalg.solve(AD, bD)
            Dg = np.einsum("zpkab,k->zpab", Sg, b_d)
            lpar = np.einsum("zpa,zpab,zpb->zp", nhat, Dg, nhat); lperp = (np.trace(Dg, axis1=-2, axis2=-1) - lpar) / 2
            mineig = np.linalg.eigvalsh(Dg[sup.astype(bool)]).min()
            Fk = np.einsum("tnka,k->tna", GFe, a_f)
            eF = math.sqrt(np.sum((Fk - Fe) ** 2) / np.sum(Fe ** 2))
            e = (maperr(lperp, truth_perp), maperr(lpar, truth_par), eF)
            rows.append((q, v) + e + (mineig,)); coefs[f"{v}/q{q}"] = (a_f, b_d)
            print(f"KM free {v:9s} q={q:2d} dt={dt:.4f} | e_perp {e[0]:.4f} e_par {e[1]:.4f} e_F {e[2]:.4f} "
                  f"mineig {mineig:+.5f} ({time.time() - t0:.0f} s)", flush=True)
    a_true = np.zeros(KF)
    with h5py.File(a.out, "w") as h:
        for key, (af, bd) in coefs.items():
            h[f"{key}/drift"] = af; h[f"{key}/diff"] = bd
        h["rows"] = np.array([(r[0], 0 if r[1] == "raw" else 1) + r[2:] for r in rows], dtype=np.float64)
        h["rows"].attrs["columns"] = "q, variant (0 raw, 1 centered), e_perp, e_par, e_F, mineig"
        h["drift_names"] = np.array(DRIFT_NAMES, dtype="S"); h["diff_names"] = np.array(DIFF_NAMES, dtype="S")
    print("saved", a.out)


def forward(a):
    import torch
    dev = torch.device(a.device)
    with h5py.File(a.coefs, "r") as h:
        keys = [f"{v}/q{q}" for v in ("raw", "centered") for q in (1, 2, 4, 8, 16) if f"{v}/q{q}" in h]
        if a.names:
            keys = [k for k in keys if k in a.names.split(",")]
        AF = np.stack([h[f"{k}/drift"][()] for k in keys]); BD = np.stack([h[f"{k}/diff"][()] for k in keys])
    nm = len(keys)
    with h5py.File(a.init, "r") as h:
        init = np.array(h["init"], dtype=np.float32)[:a.nrun]
    X = torch.tensor(np.tile(init, (nm, 1, 1)), device=dev)
    af = torch.tensor(np.repeat(AF, a.nrun, 0), dtype=torch.float32, device=dev)          # (nm*nrun, KF)
    bd = torch.tensor(np.repeat(BD, a.nrun, 0), dtype=torch.float32, device=dev)
    import forward_spin_torch as FT
    torch.manual_seed(a.seed); dt = a.dt; sq = float(np.sqrt(2 * dt))

    def drift(X):
        return torch.einsum("bnka,bk->bna", drift_fields(X, torch), af)

    def step_xi(X, xi):
        f0 = drift(X)
        if a.scheme == "heun":
            f0 = 0.5 * (f0 + drift(X + f0 * dt))
        Dm = torch.einsum("bnkac,bk->bnac", diff_fields(X, torch), bd)
        l11, l21, l22, l31, l32, l33 = FT.clipped_cholesky(Dm)
        eta = torch.stack([l11 * xi[..., 0], l21 * xi[..., 0] + l22 * xi[..., 1],
                           l31 * xi[..., 0] + l32 * xi[..., 1] + l33 * xi[..., 2]], dim=-1)
        return X + f0 * dt + sq * eta

    nburn = int(round(a.burn / dt)); nsave = int(round(a.T / (dt * a.save_every))) + 1
    out = np.empty((nsave, nm * a.nrun, X.shape[1], 3), dtype=np.float32)
    diverged = np.zeros(nm, dtype=bool); t0 = time.time()
    with torch.no_grad():
        for s in range(nburn):
            X = step_xi(X, torch.randn_like(X))
        print(f"burn-in done ({time.time() - t0:.0f} s)", flush=True)
        for s in range(nsave):
            for _ in range(a.save_every):
                X = step_xi(X, torch.randn_like(X))
            Xh = X.cpu().numpy(); out[s] = Xh
            bad = ~np.isfinite(Xh).all(axis=(1, 2)) | (np.abs(Xh).max(axis=(1, 2)) > 20)
            if bad.any():
                for j in range(nm):
                    if bad[j * a.nrun:(j + 1) * a.nrun].any() and not diverged[j]:
                        diverged[j] = True; print(f"model {keys[j]} diverged at save {s}", flush=True)
                Xh = np.where(np.isfinite(Xh), np.clip(Xh, -20, 20), 0.0); X = torch.tensor(Xh, device=dev)
            if s % 1000 == 0:
                print(f"save {s}/{nsave} ({time.time() - t0:.0f} s)", flush=True)
    times = np.arange(nsave) * dt * a.save_every
    os.makedirs(a.outdir, exist_ok=True)
    for j, k in enumerate(keys):
        with h5py.File(os.path.join(a.outdir, "kmfree_" + k.replace("/", "_") + ".h5"), "w") as g:
            g["trajectories/states"] = out[:, j * a.nrun:(j + 1) * a.nrun].transpose(1, 3, 2, 0)
            g["trajectories/time"] = times
            g["metadata/diverged"] = int(diverged[j]); g["metadata/dt"] = dt; g["metadata/model"] = "kmfree/" + k
            g["metadata/scheme"] = a.scheme; g["metadata/nonpd_steps"] = 0
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="stage", required=True)
    f = sp.add_parser("fit"); f.add_argument("data"); f.add_argument("grid"); f.add_argument("out")
    g = sp.add_parser("forward"); g.add_argument("coefs"); g.add_argument("outdir"); g.add_argument("--init", required=True)
    g.add_argument("--names", default=""); g.add_argument("--nrun", type=int, default=288)
    g.add_argument("--T", type=float, default=500.0); g.add_argument("--burn", type=float, default=50.0)
    g.add_argument("--dt", type=float, default=7.5e-4); g.add_argument("--save_every", type=int, default=49)
    g.add_argument("--seed", type=int, default=2026); g.add_argument("--scheme", default="heun", choices=("em", "heun"))
    g.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    fit(a) if a.stage == "fit" else forward(a)
