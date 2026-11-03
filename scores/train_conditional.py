#!/usr/bin/env python
"""Conditional score s_{t|0}(xt | x0) = grad_{x0} log p_t(xt | x0) by implicit score matching in x0,

    J = sum_t t < |s|^2 / 2 + div_{x0} s + s_stat(x0) . s >_t ,

with s = grad_{x0} V of a lag-conditioned local energy network and s_stat the stationary network.

    python train_conditional.py SYSTEM STAT.h5 OUT.h5 [--r R] [--width W] [--depth D] [--steps S] [--batch B]
        [--lag_min L0] [--lag_max L1] [--q Q]

Pairs are drawn from all frames of the training trajectories (every sixth trajectory held out), with the lag
uniform over lag_min..lag_max saved steps. With --q the data are first subsampled by q (frames at Δt = q dt only);
the default lag_max then covers the same physical window. The EMA model with the lowest held-out loss is saved.
"""
import argparse
import os
import math
import time
from functools import partial

import numpy as np
import mlx.core as mx
mx.set_cache_limit(int(float(os.environ.get("MLX_CACHE_GB", "4")) * 2 ** 30))   # freed buffers kept by MLX
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from iscore import ConditionalEnergy, cond_ism_terms
import data as D

ap = argparse.ArgumentParser()
ap.add_argument("system"); ap.add_argument("stat"); ap.add_argument("out")
ap.add_argument("--r", type=int, default=1); ap.add_argument("--width", type=int, default=128)
ap.add_argument("--depth", type=int, default=3); ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--batch", type=int, default=2048); ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--lag_min", type=int, default=1); ap.add_argument("--lag_max", type=int, default=0)
ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--ema", type=float, default=0.999); ap.add_argument("--nfreq", type=int, default=8)
ap.add_argument("--q", type=int, default=1)
ap.add_argument("--init", default="")            # warm start (fine-tuning) from a saved conditional network
a = ap.parse_args()
mx.random.seed(a.seed); rng = np.random.default_rng(a.seed)
r = 0 if a.system == "2d" else a.r
lag_max = a.lag_max if a.lag_max > 0 else (150 if a.system == "2d" else 24) // a.q
lags = np.arange(a.lag_min, lag_max + 1)

stat, smeta = D.load_model(a.stat)
tr_ids, va_ids = D.split(a.system)
t0 = time.time()
Atr, dt = D.load_states(a.system, a.q, tr_ids)
Ava, _ = D.load_states(a.system, a.q, va_ids)
K, T = Atr.shape[0], Atr.shape[1]
print(f"{a.system}: lags {lags[0]}..{lags[-1]} (t = {lags[0] * dt:g}..{lags[-1] * dt:g}), "
      f"{K} training trajectories of {T} frames, loaded in {time.time() - t0:.0f} s", flush=True)
tmin, tmax = lags[0] * dt, lags[-1] * dt


def draw(A, n, rng, lag=None):
    k = rng.integers(0, A.shape[0], n)
    l = rng.choice(lags, n) if lag is None else np.full(n, lag)
    s = rng.integers(0, A.shape[1] - l)
    return A[k, s], A[k, s + l], (l * dt).astype(np.float32)


kw = {}
x0, xt, tt = draw(Atr, 200000, rng)
if a.system == "2d":
    dsc = np.sqrt(np.mean(((xt - x0) / np.sqrt(tt)[:, None, None]) ** 2, axis=(0, 1)))
    kw = dict(xmean=Atr[:, :, 0, :].reshape(-1, 2).mean(0).tolist(), xstd=Atr[:, :, 0, :].reshape(-1, 2).std(0).tolist(),
              dscale=dsc.tolist())
model = ConditionalEnergy(a.system, r, a.width, a.depth, tmin, tmax, nfreq=a.nfreq, **kw)
model.set_feature_stats(mx.array(x0[:50000]), mx.array(xt[:50000]), mx.array(tt[:50000]))
if a.init:                                       # weights and input standardization of the initial network
    m0, meta0 = D.load_model(a.init)
    assert (meta0["r"], meta0["width"], meta0["depth"], meta0["nfreq"]) == (r, a.width, a.depth, a.nfreq)
    model.update(m0.parameters()); model._fmean = m0._fmean; model._fstd = m0._fstd
mx.eval(model.parameters())

warm = min(1000, a.steps // 20)
sched = optim.join_schedules([optim.linear_schedule(1e-5, a.lr, warm),
                              optim.cosine_decay(a.lr, a.steps - warm, 1e-2 * a.lr)], [warm])
opt = optim.Adam(learning_rate=sched)
loss_and_grad = nn.value_and_grad(model, lambda m, x0, xt, t, s0: mx.mean(t * cond_ism_terms(m, x0, xt, t, s0)))
state = [model.state, opt.state]
stat_score = mx.compile(lambda X: stat.evaluate(X, need=1)[1])


@partial(mx.compile, inputs=state, outputs=state)
def step(x0, xt, t, s0):
    v, g = loss_and_grad(model, x0, xt, t, s0)
    opt.update(model, g)
    return v


ema = tree_map(lambda p: mx.array(p), model.trainable_parameters())
Atr_mx = mx.array(Atr.reshape(K * T, *Atr.shape[2:]))
lags_mx = mx.array(lags.astype(np.int32))

# held-out pairs: a fixed set per evaluation lag
eval_lags = sorted(set([lags[0], lags[len(lags) // 4], lags[len(lags) // 2], lags[-1]]))
vrng = np.random.default_rng(12345)
VAL = []
for l in eval_lags:
    v0, vt, vtt = draw(Ava, 40000 if a.system == "2d" else 8000, vrng, lag=l)
    VAL.append((l, mx.array(v0), mx.array(vt), mx.array(vtt), stat_score(mx.array(v0))))


def heldout(m):
    out = []
    for (l, v0, vt, vtt, s0) in VAL:
        tot = 0.0
        for s in range(0, v0.shape[0], 4096):
            tot += float(mx.sum(cond_ism_terms(m, v0[s:s + 4096], vt[s:s + 4096], vtt[s:s + 4096], s0[s:s + 4096])))
        out.append(tot / v0.shape[0] * l * dt)                 # weighted by t, as in the loss
    return np.array(out)


def with_ema(fn):
    cur = tree_map(lambda p: p, model.trainable_parameters())
    model.update(ema); out = fn(model); model.update(cur)
    return out


best = (np.inf, None, -1); hist = []
if a.init:                                       # the initial network is itself a candidate (step 0)
    hv = heldout(model); best = (float(hv.sum()), tree_map(lambda p: mx.array(p), model.trainable_parameters()), 0)
    print("step      0 | initial network | held-out " + " ".join(f"t={l * dt:.3g}:{x:+.4f}" for l, x in zip(eval_lags, hv)), flush=True)
t0 = time.time(); run = 0.0
for it in range(1, a.steps + 1):
    k = mx.random.randint(0, K, (a.batch,))
    l = lags_mx[mx.random.randint(0, len(lags), (a.batch,))]
    s = (mx.random.uniform(shape=(a.batch,)) * (T - l).astype(mx.float32)).astype(mx.int32)
    i0 = k * T + s
    x0b = Atr_mx[i0]; xtb = Atr_mx[i0 + l]; tb = l.astype(mx.float32) * dt
    s0 = stat_score(x0b)
    v = step(x0b, xtb, tb, s0)
    ema = tree_map(lambda e, p: a.ema * e + (1 - a.ema) * p, ema, model.trainable_parameters())
    mx.eval(v, state, ema)
    run += float(v)
    if it % a.eval_every == 0:
        hv = with_ema(heldout)
        tot = float(hv.sum())
        hist.append((it, run / a.eval_every, hv.tolist()))
        if tot < best[0]:
            best = (tot, tree_map(lambda p: mx.array(p), ema), it)
        print(f"step {it:6d} | train {run / a.eval_every:+.5f} | held-out " +
              " ".join(f"t={l * dt:.3g}:{x:+.4f}" for l, x in zip(eval_lags, hv)) + f" | {time.time() - t0:.0f} s", flush=True)
        run = 0.0

model.update(best[1])
meta = dict(kind="conditional", system=a.system, r=r, width=a.width, depth=a.depth, tmin=tmin, tmax=tmax, nfreq=a.nfreq,
            q=a.q, dt=dt, lag_min=int(lags[0]), lag_max=int(lags[-1]), steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed,
            best_step=best[2], heldout=best[0], stat=a.stat, init=a.init, history=hist, train_ids=tr_ids, heldout_ids=va_ids, **kw)
D.save_model(a.out, model, meta)
print(f"best step {best[2]}: held-out {best[0]:+.5f}; saved {a.out}", flush=True)
