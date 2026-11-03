"""Integrated-identity fit of the four selected spin fields from the quadratic-observable sums of invariant_sums.py.

    OUTC=coefs.npz python invariant_fit.py SUMS.npz DATA.h5 [tmax] [psd|nopsd] [quad|coll|both|rho|coll+rho]
"""
import sys

if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import math, numpy as np, h5py
from scipy.optimize import minimize

Z = np.load(sys.argv[1]); dt = float(Z["dt"])
SET = sys.argv[5] if len(sys.argv) > 5 else "quad"            # quad, coll, or both
CQ, HQ = Z["C"].reshape(Z["C"].shape[:2] + (-1,)), Z["H"].reshape(Z["H"].shape[:3] + (-1,))
CC, HC = Z["CM"].reshape(Z["CM"].shape[:2] + (-1,)), Z["HM"].reshape(Z["HM"].shape[:3] + (-1,))
CR, HR = Z["C"].sum((-1, -2)), Z["H"].sum((-1, -2))        # psi = phi = rho = m_z^2 + m_perp^2 (r = -1, 0, 1)
C = {"quad": CQ, "coll": CC, "both": np.concatenate([CQ, CC], -1), "rho": CR,
     "coll+rho": np.concatenate([CC, CR], -1)}[SET]
H = {"quad": HQ, "coll": HC, "both": np.concatenate([HQ, HC], -1), "rho": HR,
     "coll+rho": np.concatenate([HC, HR], -1)}[SET]
tmax = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
psd = len(sys.argv) > 4 and sys.argv[4] == "psd"
K, L1 = C.shape[0], C.shape[1]
quadw = lambda l: [(0, 9 / 24), (1, 19 / 24), (2, -5 / 24), (3, 1 / 24)] if l == 1 else \
    [(l - 2, -1 / 24), (l - 1, 13 / 24), (l, 13 / 24), (l + 1, -1 / 24)]
eqs = [l for l in range(1, L1 - 1) if l * dt <= tmax + 1e-9]

def system(Ck, Hk):
    y = np.stack([Ck[l] - Ck[l - 1] for l in eqs]).reshape(len(eqs), -1)
    B = np.stack([np.stack([dt * sum(w * Hk[j, n] for n, w in quadw(l)) for j in range(4)], -1) for l in eqs])
    return y.ravel(), B.reshape(-1, 4)

y, B = system(C.mean(0), H.mean(0))
J = [system((C.sum(0) - C[k]) / (K - 1), (H.sum(0) - H[k]) / (K - 1)) for k in range(K)]
yJ = np.stack([j[0] for j in J]); BJ = np.stack([j[1] for j in J])
vy = (K - 1) / K * ((yJ - yJ.mean(0)) ** 2).sum(0)
w = 1 / np.maximum(vy, 1e-2 * np.median(vy))
rho = np.concatenate([(np.asarray(h5py.File(sys.argv[2], "r")["trajectories/states"][k][:, :, ::500], dtype=np.float64) ** 2)
                      .sum(0).ravel() for k in range(0, 72, 6)])

def solve(B, y):
    sw = np.sqrt(w); c = np.linalg.lstsq(B * sw[:, None], y * sw, rcond=None)[0]
    if not psd:
        return c
    lo, hi = rho.min(), rho.max()
    cons = [{"type": "ineq", "fun": (lambda c, r=r: c[0] + c[1] * r)} for r in (lo, hi)] + \
           [{"type": "ineq", "fun": (lambda c, r=r: c[0] + (c[1] + c[3]) * r)} for r in (lo, hi)]
    f = lambda c: np.sum(w * (B @ c - y) ** 2) / np.sum(w * y ** 2)
    return minimize(f, c, constraints=cons, method="SLSQP", options=dict(ftol=1e-14, maxiter=500)).x

c = solve(B, y)
cJ = np.stack([solve(BJ[k], yJ[k]) for k in range(K)]); se = np.sqrt((K - 1) / K * ((cJ - cJ.mean(0)) ** 2).sum(0))
ct = np.array([0.002, 0.05, -0.8, -0.044])
lp = lambda c: c[0] + c[1] * rho; ll = lambda c: c[0] + (c[1] + c[3]) * rho
e = lambda f: math.sqrt(np.mean((f(c) - f(ct)) ** 2) / np.mean(f(ct) ** 2))
chi2 = np.sum(w * (B @ c - y) ** 2) / (len(y) - 4)
import os
if os.environ.get("OUTC"):
    if os.environ["OUTC"].endswith((".h5", ".hdf5")):
        with h5py.File(os.environ["OUTC"], "w") as h:
            g = h.create_group(f"q{round(dt / 0.0365)}")
            for key, value in dict(c=c, se=se, chi2=chi2).items():
                g[key] = value
    else:
        np.savez(os.environ["OUTC"], c=c, se=se, chi2=chi2, dt=dt, set=SET)
print(f"[{SET}] dt {dt:.4f}: {len(eqs)} lags, {len(y)} equations, chi2/dof {chi2:.2f}{' (PSD)' if psd else ''}")
print("  c  ", np.array2string(c, precision=5), " se ", np.array2string(se, precision=5))
print(f"  e_perp {e(lp):.4f}  e_par {e(ll):.4f}  e_x {abs(c[2] - ct[2]) / 0.8:.4f}  "
      f"min lambda_perp {lp(c).min():+.5f}  min lambda_par {ll(c).min():+.5f}")
