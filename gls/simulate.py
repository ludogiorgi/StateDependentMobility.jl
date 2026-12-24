"""Paired CUDA simulations, checkpointed after each block of recorded states."""

import hashlib
import math
import os
import resource
import sys
import time
from pathlib import Path

import forward_spin_torch as fs
import numpy as np
import torch as t
from paths import SPIN_SCORE, TWO_SCORE

t.set_num_threads(1)
dev = "cuda"
A = dict(np.load("forward/input.npz"))


def tensor(x, dtype=t.float64):
    return t.as_tensor(x, device=dev, dtype=dtype)


def spin(name):
    model = fs.SpinEnergy(str(SPIN_SCORE), dev)
    x = tensor(A["init_s"], t.float32)
    C = np.zeros((1, 19))
    C[0, [0, 2, 14, 18]] = A[name]
    T0, T1, T2, d0, D1 = [tensor(z, t.float32) for z in fs.polynomial_tensors(C)]
    dt = 0.00075

    def drift(x):
        S = model.score(x)
        B = (
            T0[:, None]
            + t.einsum("nabc,nic->niab", T1, x)
            + t.einsum("nabcd,nic,nid->niab", T2, x, x)
        )
        rd = d0[:, None] + t.einsum("nac,nic->nia", D1, x)
        return (B * S[..., None, :]).sum(-1) + rd, B

    def step(x, xi):
        f, B = drift(x)
        g, _ = drift(x + dt * f)
        a, b, c, d, e, h = fs.clipped_cholesky(B)
        u, v, w = xi.unbind(-1)
        eta = t.stack([a * u, b * u + c * v, d * u + e * v + h * w], -1)
        return x + (0.5 * dt) * (f + g) + math.sqrt(2 * dt) * eta

    se = model.score_autograd(x)
    assert ((se - model.score(x)).norm() / se.norm()).item() < 2.0e-5
    return x, step, 66667, 49, 13606


def two(name):
    import neural2d_torch as nd

    nd.DEV = dev
    model = nd.Stat2D(str(TWO_SCORE))
    mu, sd, means, lo, hi = [tensor(A[k]) for k in ["mu", "sd", "means", "lo", "hi"]]
    c = tensor(A[name])
    p = c[20:]
    off = t.stack([p[0], p[3], (p[1] + p[2]) * 0.5, (p[2] - p[1]) * 0.5])
    W = t.cat([c[:15].reshape(5, 3), c[15:20, None]], 1)
    dt = 0.005

    def step(x, xi):
        z = t.minimum(hi, t.maximum(lo, x))
        u, v = ((z - mu) / sd).unbind(1)
        o = t.ones_like(u)
        q = t.zeros_like(v)
        H = t.stack([u, v, u * u, u * v, v * v], 1) - means
        a, b, h, r = (H @ W + off).unbind(1)
        U = t.stack([o, q, 2 * u, v, q], 1) @ W / sd[0]
        V = t.stack([q, o, q, u, 2 * v], 1) @ W / sd[1]
        sx, sy = model.score(z.float().double()).float().double().unbind(1)
        f = a * sx + (h - r) * sy + U[:, 0] + V[:, 2] - V[:, 3]
        g = (h + r) * sx + b * sy + U[:, 2] + U[:, 3] + V[:, 1]
        shift = (1e-6 - 0.5 * (a + b - t.hypot(a - b, 2 * h))).clamp_min(0)
        l = t.sqrt(a + shift)
        m = h / l
        n = t.sqrt((b + shift - m * m).clamp_min(0))
        i, j = xi.unbind(1)
        return x + dt * t.stack([f, g], 1) + 0.1 * t.stack([l * i, m * i + n * j], 1)

    return tensor(A["init"]), step, 2000, 2, 10000


def curves(Z, spin, center=None):
    # All channels retained on the manuscript lag grid. Group sums allow paired uncertainty estimates.
    groups = 12 if spin else 16
    K = 10900 if spin else 401
    if spin:
        x, y, z = Z.unbind(-1)
        rho = x * x + y * y + z * z
        bond = (Z * Z.roll(-1, 2)).sum(-1)
        values = [x, z, z.mean(2, keepdim=True), rho, bond, z * z]
        stat = [v.mean() for v in values] if center is None else center
        H = (
            t.histogramdd(
                t.stack([z.flatten(), t.hypot(x, y).flatten()], 1).cpu(),
                bins=(78, 39),
                range=(-1.3, 1.3, 0, 1.3),
            )[0].numpy()
            / z.numel()
        )
        L = 25000
    else:
        x, y = Z.unbind(-1)
        values = [x ** (i - j) * y**j for i in range(1, 5) for j in range(i + 1)] + [
            x * x + y * y
        ]
        stat = [v.mean() for v in values]
        H = (
            np.histogram2d(
                x.cpu().numpy().ravel(),
                y.cpu().numpy().ravel(),
                bins=60,
                range=np.array([A["lo"], A["hi"]]).T,
            )[0]
            / x.numel()
        )
        L = 10800
    count = t.arange(Z.shape[1], Z.shape[1] - K, -1, device=dev, dtype=t.float64)

    def fft(a):
        return t.fft.rfft(a, n=L, dim=1)

    def inv(c):
        return t.fft.irfft(c, n=L, dim=0)[:K] / count.view((K,) + (1,) * (c.ndim - 1))

    output = []
    for group in range(groups):
        v = [a[group::groups] for a in values]
        if spin:
            out = []
            for j, val in enumerate(v):
                f = fft(val - stat[j])
                out.append(inv((f * f.conj()).mean((0, 2))))
                if j < 2:
                    out.append(inv((f.roll(-1, 2) * f.conj()).mean((0, 2))))
            output.append(t.stack(out).cpu().numpy())
        else:
            m = t.stack(stat)
            m2 = m[[0, 1, 2, 3, 4, 14]]
            f = fft(t.stack(v, -1))
            p = f[:, :, [0, 1, 2, 3, 4, 14]]
            C = f.transpose(0, 1).transpose(1, 2) @ p.transpose(0, 1).conj() / len(v[0])
            output.append((inv(C) - m[:, None] * m2).permute(1, 2, 0).cpu().numpy())
    return np.stack(output), H


def execute(name, seed, pilot=False):
    label = name if seed == 2026 else name[0] + str(seed) + name[1:]
    isspin = name.startswith("s")
    init, step, burn, stride, ns = (spin if isspin else two)(name)
    X = init.clone()
    gen = t.Generator(device=dev)
    gen.manual_seed(seed)
    noise = t.empty_like(X)
    for _ in range(5):
        X.copy_(step(X, noise.normal_(generator=gen)))
    t.cuda.synchronize()
    G = t.cuda.CUDAGraph()
    with t.cuda.graph(G):
        X.copy_(step(X, noise))
    X.copy_(init)
    noise.normal_(generator=gen)
    Y = step(init, noise)
    G.replay()
    t.testing.assert_close(X, Y)
    X.copy_(init)
    gen.manual_seed(seed)

    def advance(n):
        for i in range(n):
            noise.normal_(generator=gen)
            G.replay()

    t.cuda.synchronize()
    start = time.monotonic()
    if pilot:
        advance(1000)
        t.cuda.synchronize()
        print(
            name,
            "seconds/1000",
            time.monotonic() - start,
            "peak device",
            t.cuda.max_memory_allocated(),
            "cpu kb",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "rms",
            X.square().mean().sqrt().item(),
            flush=True,
        )
        return
    path = Path("forward/results/" + label + ".npz")
    if path.exists():
        return
    ck = Path("forward/results/" + label + ".ckpt")
    raw = Path("forward/results/" + label + ".bin")
    arr = np.memmap(
        raw,
        dtype=np.float32 if isspin else np.float64,
        mode="r+" if ck.exists() else "w+",
        shape=(ns, *init.shape),
    )
    if ck.exists():
        with np.load(ck) as f:
            X.copy_(tensor(f["x"], X.dtype))
            gen.set_state(t.from_numpy(f["rng"]))
            begin = int(f["n"])
    else:
        advance(burn)
        begin = 0
    block = 1000
    for j in range(begin, ns, block):
        n = min(block, ns - j)
        batch = t.empty((n, *X.shape), device=dev, dtype=X.dtype)
        for i in range(n):
            advance(stride)
            batch[i].copy_(X)
        b = batch.cpu().numpy()
        assert np.isfinite(b).all() and abs(b).max() < 20
        arr[j : j + n] = b
        arr.flush()
        with open(str(ck) + ".tmp", "wb") as f:
            np.savez(f, x=b[-1], rng=gen.get_state().numpy(), n=j + n)
        os.replace(str(ck) + ".tmp", ck)
        print(name, j + n, round(time.monotonic() - start, 2), flush=True)
    digest = hashlib.sha256(arr).hexdigest()
    stats, hist = curves(
        t.as_tensor(arr, device=dev, dtype=t.float64).transpose(0, 1), isspin
    )
    with open(str(path) + ".tmp", "wb") as f:
        np.savez(
            f,
            c=stats,
            h=hist,
            coef=A[name],
            end=arr[-1],
            sha256=digest,
            seed=seed,
            n=ns,
            stride=stride,
            burn=burn,
        )
    with np.load(str(path) + ".tmp") as v:
        assert (
            np.isfinite(v["c"]).all()
            and np.array_equal(stats, v["c"])
            and np.array_equal(hist, v["h"])
            and np.array_equal(v["end"], arr[-1])
        )
    os.replace(str(path) + ".tmp", path)
    del arr
    ck.unlink()
    raw.unlink()
    print(
        "DONE",
        name,
        digest,
        round(time.monotonic() - start, 2),
        "peak gpu",
        t.cuda.max_memory_allocated(),
        "cpu kb",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        flush=True,
    )


if __name__ == "__main__":
    from study import keys, summary

    with t.cuda.stream(t.cuda.Stream()):
        for case in keys:
            selected = summary(case)["final"]
            if "pilot" in sys.argv:
                if case in ("d", "s"):
                    execute(case + "_0", 2026, True)
                continue
            for i in np.unique(selected):
                execute(f"{case}_{i}", 2026)
            if case in ("d", "s"):
                for seed in range(2027, 2031):
                    for i in np.unique(selected[[0, 3]]):
                        execute(f"{case}_{i}", seed)
