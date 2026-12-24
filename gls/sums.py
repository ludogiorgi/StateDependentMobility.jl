"""Generate one file of sufficient statistics per trajectory on CUDA."""

from pathlib import Path

import forward_spin_torch as fs
import h5py
import neural2d_torch as nd
import numpy as np
import spin_neural_torch as sn
import torch
from paths import SPIN_DATA, SPIN_SCORE, TWO_DATA, TWO_SCORE

torch.set_num_threads(1)
nd.DEV = "cuda"


def prod(a, b):
    # batched dot products over disjoint time blocks; avoid a single long, narrow DGEMM
    n = a.shape[-2]
    k = 2048
    h = n // k * k

    def part(x):
        return x[..., :h, :].unflatten(-2, (-1, k))

    return (part(a).transpose(-1, -2) @ part(b)).sum(-3) + a[..., h:, :].transpose(
        -1, -2
    ) @ b[..., h:, :]


def spin(t, model):
    x = torch.as_tensor(t.transpose(2, 1, 0).copy(), device="cuda", dtype=torch.float32)

    # skews transpose with a minus sign in the adjoint generator
    def calc(z):
        s = model.score(z)
        r = sn.library_responses(z.double(), s.double())
        r[:, :, [i for i, (_, g) in enumerate(sn.LIBF) if g in ("Ae", "C", "W")]] *= -1
        return torch.cat([z.double().unsqueeze(2), r], 2)

    a = torch.cat([calc(z) for z in x.split(8192)]).transpose(-1, -2).contiguous()
    out = {}
    for q in [1, 2, 4, 8, 16]:
        v = a[::q]
        v = v[int((len(v) - 1) * 0.1) :].contiguous()
        N = len(v)
        m = v.mean((0, 1))
        vv = v.reshape(-1, 20)
        # average over 12 sites; Q rows sum over spin components
        p = torch.stack(
            [v[:, :, c, 0].roll(s, 1) for c in range(3) for s in (0, 1, -1)], -1
        )
        p = p.reshape(N * 12, 3, 3).permute(1, 2, 0).contiguous()
        b = (
            v[:, :, :, [0, 1, 3, 15, 19]]
            .permute(2, 0, 1, 3)
            .reshape(3, -1, 5)
            .contiguous()
        )
        z = b.reshape(3, N, 12, 5).permute(1, 2, 0, 3).reshape(-1, 5).contiguous()
        arr = []
        for l in range(min(30, int(3 / (0.0365 * q)) + 1) + 1):
            n = N - l
            Q = prod(vv[l * 36 :, 1:], z[: n * 36]) / (12 * n)
            T = prod(p[:, :, l * 12 :].transpose(1, 2), b[:, : n * 12]).reshape(
                9, 5
            ) / (12 * n)
            arr.append(torch.cat([Q, T]))
        out["q" + str(q)] = torch.stack(arr).cpu().numpy()
        out["m" + str(q)] = m.cpu().numpy()

    out.update(slow(a))
    return out


def slow(a):
    v = a[int(0.1 * (len(a) - 1)) :: 16][:, :, :, [0, 1, 3, 15, 19]]
    x = v[..., 0]
    rho = x.square().sum(-1)
    m = v.mean(1)
    p = m[..., 0] - m[..., 0].mean(0)
    tr = torch.stack([torch.full_like(rho, 3), 3 * rho, torch.zeros_like(rho), rho], -1)
    resp = 2 * ((v[..., 1:] * x[..., None]).sum(-2) + tr)
    u = torch.cat([rho[..., None], resp], -1)
    r = torch.stack([rho.roll(-i, 1) for i in (-1, 0, 1)], -1)
    y = []
    for l in range(7):
        n = len(x) - l
        c = (p[l:].T @ m[:n].reshape(n, -1) / n).reshape(9, 5)
        d = r[l:].reshape(-1, 3).T @ u[:n].reshape(-1, 5) / (n * 12)
        y.append(torch.cat([c, d, u[:n].mean((0, 1))[None]]))
    return {
        "slow": torch.stack(y).cpu().numpy(),
        "pm": a[int(0.1 * (len(a) - 1)) :: 10, :, :, 0].square().sum(-1).mean().item(),
    }


def two(t, model):

    ref = h5py.File("ref.h5", "r")
    mu, sd, means, psi = [
        torch.tensor(ref[k][()], device="cuda") for k in ["mu", "sd", "means", "psi"]
    ]
    X = torch.tensor(t.T.copy(), dtype=torch.float64, device="cuda")[30000:]
    S = model.score(X.float().double()).float().double()
    x, y = X.T
    u, v = ((X - mu) / sd).T
    sx, sy = sd
    a, b = S.T
    o = torch.ones_like(x)
    z = o * 0
    ex = [(d - i, i) for d in range(1, 6) for i in range(d + 1)]
    P = torch.stack([x**i * y**j for i, j in ex[:9]], 1) - psi
    hs = []
    ax = []
    ay = []
    for k, (i, j) in enumerate(ex):
        h = u**i * v**j - means[k]
        hs.append(h)
        ax.append(h * a + i * u ** max(0, i - 1) * v**j / sx)
        ay.append(h * b + j * u**i * v ** max(0, j - 1) / sy)
    R = []
    U = []
    for val, g1, g2, h1, h2, h3 in [
        (x - mu[0], o, z, 0, 0, 0),
        (y - mu[1], z, o, 0, 0, 0),
        (u * u, 2 * u / sx, z, 2 / sx**2, 0, 0),
        (u * v, v / sx, u / sy, 0, 1 / (sx * sy), 0),
        (v * v, z, 2 * v / sy, 0, 0, 2 / sy**2),
    ]:
        cols = []
        for l in range(9):
            cols.extend(
                (
                    ax[l] * g1 + hs[l] * h1,
                    ay[l] * g2 + hs[l] * h3,
                    ax[l] * g2 + ay[l] * g1 + 2 * hs[l] * h2,
                )
            )
        cols.extend(ay[l] * g1 - ax[l] * g2 for l in range(20))
        R.append(torch.stack(cols, 1))
        U.append(
            torch.stack(
                cols[:15]
                + cols[27:32]
                + [a * g1 + h1, a * g2 + h2, b * g1 + h2, b * g2 + h3, val],
                1,
            )
        )
    Q = torch.stack(R)
    B = torch.stack(U)
    out = {}
    for q in [1, 2, 5, 10, 20, 50]:
        p = P[::q].contiguous()
        bq = B[:, ::q].contiguous()
        r = Q[:, ::q].contiguous()
        n = len(p)
        dt = 0.01 * q
        ls = np.unique(
            np.rint(np.arange(max(0.05, dt), 1.00000001, max(0.05, dt)) / dt).astype(
                int
            )
        )

        def lag(l, n=n, bq=bq, p=p, r=r):
            m = n - l
            V = bq[:, :m]
            T = (p[l:].T @ V).transpose(0, 1).reshape(45, 25)
            A = (r[:, l:].transpose(1, 2) @ V).sum(0)
            return torch.cat((T, A)) / m

        pts = sorted(
            set(range(5)) | {j for l in ls for j in range(max(0, l - 2), max(l + 2, 4))}
        )
        L = {j: lag(j) for j in pts}
        sums = []
        for l in ls:
            b = (
                (9 * L[0] + 19 * L[1] - 5 * L[2] + L[3])
                if l == 1
                else (-L[l - 2] + 13 * L[l - 1] + 13 * L[l] - L[l + 1])
            )
            b *= dt / 24
            b[:, -1] = L[l][:, -1] - L[l - 1][:, -1]
            sums.append(b)
        out["q" + str(q)] = torch.stack(sums).cpu().numpy()
        out["p" + str(q)] = (
            torch.stack([L[i][[0, 1, 5, 6], -1] for i in range(5)]).cpu().numpy()
        )
        if q == 1:
            out["check"] = torch.stack([L[i] for i in range(5, 101, 5)]).cpu().numpy()
    return out


if __name__ == "__main__":
    for label, source, func, model in [
        ("two", TWO_DATA, two, nd.Stat2D(str(TWO_SCORE))),
        ("spin", SPIN_DATA, spin, fs.SpinEnergy(str(SPIN_SCORE), "cuda")),
    ]:
        with h5py.File(source) as f:
            data = f["trajectories/states"]
            assert len(data) == (36 if label == "two" else 72)
            for i in range(len(data)):
                path = Path("sums") / f"{label}{i}.npz"
                if path.exists():
                    continue
                result = func(data[i], model)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, **result)
                tmp.replace(path)
                print(path, flush=True)
