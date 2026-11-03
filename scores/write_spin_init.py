#!/usr/bin/env python
"""Initial states of the forward runs (random post-burn-in frames of the data, rng seed 5).
    python write_spin_init.py OUT.h5 [--nrun 288]      (data file: data.PATHS["spin"], SPIN_DATA overrides)"""
import sys

if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)
import numpy as np
import h5py
import data as D
out = sys.argv[1]; nrun = int(sys.argv[3]) if len(sys.argv) > 3 else 288
rng = np.random.default_rng(5)
with h5py.File(D.PATHS["spin"], "r") as h:
    ds = h["trajectories/states"]; T0 = D.burnin_start(ds.shape[3])
    ks = rng.integers(0, ds.shape[0], nrun); ts = rng.integers(T0, ds.shape[3], nrun)
    init = np.stack([np.asarray(ds[k, :, :, t]).T for k, t in zip(ks, ts)])
with h5py.File(out, "w") as g:
    g["init"] = init.astype(np.float32); g["source"] = D.PATHS["spin"]
print(out, init.shape)
