#!/usr/bin/env python
"""Stationary score by exact implicit score matching with a local energy network.

    python train_stationary.py SYSTEM OUT.h5 [--r R] [--width W] [--depth D] [--epochs E] [--batch B] [--lr LR]

Training data: the frames at the coarsest sampling interval of the KM comparison (q = 50 in 2D, 16 for the spin
chain), with every sixth trajectory held out. The model with the lowest held-out ISM loss (EMA weights) is saved.
"""
import argparse
import json
import math
import time
from functools import partial

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from iscore import StationaryEnergy, ism_terms, linear_ism_init
import data as D

ap = argparse.ArgumentParser()
ap.add_argument("system"); ap.add_argument("out")
ap.add_argument("--r", type=int, default=1); ap.add_argument("--width", type=int, default=128)
ap.add_argument("--depth", type=int, default=3); ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=2048); ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--q", type=int, default=0); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--ema", type=float, default=0.999)
ap.add_argument("--wd", type=float, default=0.0); ap.add_argument("--patience", type=int, default=0)
ap.add_argument("--linear_init", action="store_true")
a = ap.parse_args()
mx.random.seed(a.seed); rng = np.random.default_rng(a.seed)
q = a.q if a.q > 0 else D.COARSEST_Q[a.system]
r = 0 if a.system == "2d" else a.r

tr_ids, va_ids = D.split(a.system)
t0 = time.time()
Xtr, dts = D.load_states(a.system, q, tr_ids)
Xva, _ = D.load_states(a.system, q, va_ids)
ntr_traj, nfr = Xtr.shape[0], Xtr.shape[1]
Xtr = Xtr.reshape(-1, *Xtr.shape[2:]); Xva_traj = Xva; Xva = Xva.reshape(-1, *Xva.shape[2:])
print(f"{a.system}: q = {q} (dt = {dts:g}), train {Xtr.shape[0]} configs, held-out {Xva.shape[0]} "
      f"({len(va_ids)} trajectories), loaded in {time.time() - t0:.0f} s", flush=True)

kw = {}
if a.system == "2d":
    kw = dict(xmean=Xtr[:, 0, :].mean(0).tolist(), xstd=Xtr[:, 0, :].std(0).tolist())
model = StationaryEnergy(a.system, r, a.width, a.depth, **kw)
model.set_feature_stats(mx.array(Xtr[rng.choice(len(Xtr), min(len(Xtr), 50000), replace=False)]))
mx.eval(model.parameters())
if a.linear_init:
    th = linear_ism_init(model, Xtr[rng.choice(len(Xtr), min(len(Xtr), 400000), replace=False)])
    print(f"linear ISM initialization: kappa = {th[-1]:.4f}", flush=True)

steps_per_epoch = len(Xtr) // a.batch
total = steps_per_epoch * a.epochs
warm = min(500, total // 20)
sched = optim.join_schedules([optim.linear_schedule(1e-5, a.lr, warm), optim.cosine_decay(a.lr, total - warm, 1e-2 * a.lr)], [warm])
opt = optim.AdamW(learning_rate=sched, weight_decay=a.wd) if a.wd > 0 else optim.Adam(learning_rate=sched)
loss_and_grad = nn.value_and_grad(model, lambda m, X: mx.mean(sum(ism_terms(m, X))))
state = [model.state, opt.state]


@partial(mx.compile, inputs=state, outputs=state)
def step(X):
    v, g = loss_and_grad(model, X)
    opt.update(model, g)
    return v


ema = tree_map(lambda p: mx.array(p), model.trainable_parameters())


def heldout(m):
    """Held-out ISM loss per trajectory (mean and standard error over held-out trajectories)."""
    per = []
    for k in range(Xva_traj.shape[0]):
        Xk = Xva_traj[k]; tot = 0.0
        for s in range(0, len(Xk), 8192):
            sq, lap = ism_terms(m, mx.array(Xk[s:s + 8192]))
            tot += float(mx.sum(sq + lap))
        per.append(tot / len(Xk))
    per = np.array(per)
    return per.mean(), per.std(ddof=1) / math.sqrt(len(per))


def with_ema(fn):
    cur = tree_map(lambda p: p, model.trainable_parameters())
    model.update(ema); out = fn(model); model.update(cur)
    return out


best = (np.inf, 0.0, -1); hist = []
if a.linear_init:                                     # the linear solution itself is a candidate (epoch 0)
    hv, hse = heldout(model); best = (hv, hse, 0); best_params = tree_map(lambda p: mx.array(p), model.trainable_parameters())
    print(f"epoch   0 | held-out {hv:+.5f} ± {hse:.5f} (linear ISM solution)", flush=True)
Xtr_mx = mx.array(Xtr)
t0 = time.time()
for ep in range(a.epochs):
    perm = mx.array(rng.permutation(len(Xtr)).astype(np.int32))
    run = 0.0
    for s in range(steps_per_epoch):
        v = step(Xtr_mx[perm[s * a.batch:(s + 1) * a.batch]])
        ema = tree_map(lambda e, p: a.ema * e + (1 - a.ema) * p, ema, model.trainable_parameters())
        mx.eval(v, state, ema)
        run += float(v)
    hv, hse = with_ema(heldout)
    hist.append((ep + 1, run / steps_per_epoch, hv, hse))
    if hv < best[0]:
        best = (hv, hse, ep + 1)
        best_params = tree_map(lambda p: mx.array(p), ema)
    print(f"epoch {ep + 1:3d} | train {run / steps_per_epoch:+.5f} | held-out {hv:+.5f} ± {hse:.5f} | "
          f"{time.time() - t0:6.0f} s", flush=True)
    if a.patience > 0 and ep + 1 - best[2] >= a.patience:
        print(f"no held-out improvement for {a.patience} epochs; stopping", flush=True)
        break

model.update(best_params)
meta = dict(kind="stationary", system=a.system, r=r, width=a.width, depth=a.depth, eps_conf=model.eps_conf,
            q=q, dt=dts, epochs=a.epochs, batch=a.batch, lr=a.lr, wd=a.wd, seed=a.seed, best_epoch=best[2],
            linear_init=a.linear_init,
            heldout=best[0], heldout_se=best[1], history=hist, train_ids=tr_ids, heldout_ids=va_ids, **kw)
if a.system == "spin":
    S = np.concatenate([np.array(model.score(mx.array(Xva[s:s + 8192]))) for s in range(0, len(Xva), 8192)])
    St = D.exact_spin_score(Xva.astype(np.float64))
    meta["rel_err_exact"] = float(np.sqrt(np.sum((S - St) ** 2) / np.sum(St ** 2)))
    print(f"relative L2 error against the exact Gibbs score (held-out): {meta['rel_err_exact']:.5f}", flush=True)
D.save_model(a.out, model, meta)
print(f"best epoch {best[2]}: held-out {best[0]:+.5f} ± {best[1]:.5f}; saved {a.out}", flush=True)
