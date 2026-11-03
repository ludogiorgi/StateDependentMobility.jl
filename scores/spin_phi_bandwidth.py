#!/usr/bin/env python
"""Mean-mobility diagnostic on spin data, with one-sided local-cubic slopes.

Usage: python scores/spin_phi_bandwidth.py DATA.h5 OUT.h5
The bandwidths, trajectory centering and subsampling match the calibration plot.
"""
import sys

if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import math
from pathlib import Path
import h5py
import numpy as np
from spin_neural import local_cubic_weights


def main(data, out):
    L = 12
    C = np.zeros((L + 1, 3, 3)); Mt = np.zeros((3, 3)); nM = 0
    with h5py.File(data, "r") as h:
        ds = h["trajectories/states"]; K = ds.shape[0]
        for k in range(K):
            a = np.asarray(ds[k]).transpose(2, 1, 0).astype(np.float64)
            a = a[int(math.floor(0.1 * (a.shape[0] - 1))):]
            T = a.shape[0]; mu = a.reshape(-1, 3).mean(0)
            x = a - mu
            for lag in range(L + 1):
                C[lag] += np.einsum("tnc,tnd->cd", x[lag:], x[:T - lag]) / ((T - lag) * a.shape[1]) / K
            s = a[::50].reshape(-1, 3); rho = np.sum(s * s, 1)
            Mt += ((0.002 + 0.05 * rho)[:, None, None] * np.eye(3)
                   - 0.044 * s[:, :, None] * s[:, None, :]).sum(0)
            nM += len(s)
    Mt /= nM; dt = 0.0365
    rows = []
    for bw in (0.75, 1.0, 1.5, 2.0, 3.0):
        w = local_cubic_weights(np.arange(L + 1), 0, bw, one_sided=True) / dt
        P = -np.tensordot(w, C, axes=(0, 0))
        rows.append((bw, (P[0, 0] + P[1, 1]) / 2, P[2, 2]))
        print(f"bw = {bw:.2f} :  a = {rows[-1][1]:.6f}   c = {rows[-1][2]:.6f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as h:
        h["bw"] = [r[0] for r in rows]; h["a"] = [r[1] for r in rows]; h["c"] = [r[2] for r in rows]
        h["Mtrue_mean"] = Mt


if __name__ == "__main__":
    main(*sys.argv[1:])
