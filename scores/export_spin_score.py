#!/usr/bin/env python
"""Evaluate a spin stationary network on every saved frame and write the score files read by the fixed-basis
code (dtstudy/sums_nn_ext.jl, run_spin_stein_nn.jl): two files with `score` (Julia layout
time × site × component × trajectory), `traj` (1-based) and `score_bson` (the model path).

    python export_spin_score.py MODEL.h5 OUTDIR
"""
import os
import sys

if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)
import time
import numpy as np
import h5py
import mlx.core as mx

import data as D

model_path, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
model, meta = D.load_model(model_path)
score = mx.compile(lambda X: model.evaluate(X, need=1)[1])
t0 = time.time()
with h5py.File(D.PATHS["spin"], "r") as h:
    ds = h["trajectories/states"]                       # (traj, 3, N, T)
    nt = ds.shape[0]
    halves = [list(range(0, nt // 2)), list(range(nt // 2, nt))]
    for name, ks in zip(("score_a.h5", "score_b.h5"), halves):
        out = np.empty((len(ks), ds.shape[1], ds.shape[2], ds.shape[3]), dtype=np.float32)
        for j, k in enumerate(ks):
            X = np.asarray(ds[k]).transpose(2, 1, 0)            # (T, N, 3)
            S = np.empty_like(X)
            for s in range(0, len(X), 65536):
                S[s:s + 65536] = np.array(score(mx.array(X[s:s + 65536])))
            out[j] = S.transpose(2, 1, 0)
        with h5py.File(os.path.join(outdir, name), "w") as g:
            g["score"] = out
            g["traj"] = np.array([k + 1 for k in ks], dtype=np.int64)
            g["score_bson"] = os.path.abspath(model_path)
            g["sigma"] = 0.0
        print(f"{name}: trajectories {ks[0] + 1}..{ks[-1] + 1} ({time.time() - t0:.0f} s)", flush=True)
