"""Construct trajectory jackknife designs for derivative and integrated identities."""

from functools import lru_cache

import h5py
import numpy as np
from paths import TWO


def loadh(name):
    with h5py.File(name, "r") as f:
        return {k: f[k][()] for k in f if isinstance(f[k], h5py.Dataset)}


ref = loadh("ref.h5")


def stack(N, prefix, key):
    return np.stack(
        [np.load("sums/" + prefix + str(j) + ".npz")[key] for j in range(N)]
    )


def slope(l, bw, dt, size):
    v = (np.arange(size) - l) / bw
    w = np.exp(-v * v / 2) * (abs(v) <= 4)
    X = np.array([np.ones_like(v), v, v**2 / 2, v**3 / 6])
    return np.linalg.solve((X * w) @ X.T, X * w)[1] / (bw * dt)


def order(a, cut):
    return np.concatenate([g.transpose(0, 2, 1, 3) for g in np.split(a, [cut], 2)], 1)


def design(k):
    if k == "d":
        a = np.stack([ref[f"A{i}"].T for i in range(1, 37)])
        a = np.concatenate(
            [a[:, :900].reshape(36, 20, 45, 25), a[:, 900:].reshape(36, 20, 47, 25)], 2
        )
        p = np.array([ref[f"P{i}"].T.ravel() for i in range(1, 37)])
        return order(a, 45), p, 45
    if k[0] == "d":
        q = int(k[1:])
        a = stack(36, "two", "q" + str(q))
        p = stack(36, "two", "p" + str(q))
        return order(a, 45), -np.einsum("l,nlk->nk", slope(0, 1, 0.01 * q, 5), p), 45
    slow = k == "sw"
    if slow:
        z = stack(72, "spin", "slow")
        z[:, :, 9:12] -= stack(72, "spin", "pm").mean() * z[:, :, 12:]
        z = z[:, :, :12]
        p = np.zeros((72, 1))
        cut = 12
        dt = 0.584
        L = 5
    else:
        q = int(k[1:]) if k not in ("s", "si") else 1
        dt = 0.0365 * q
        z = stack(72, "spin", "q" + str(q))
        p = stack(72, "spin", "m" + str(q))
        cut = 19
        L = 24 if k in ("s", "si") else min(29, int(3 / dt + 1e-9))
    if k == "s":
        y = np.einsum(
            "il,nlb->nib",
            np.stack([slope(l, 1, dt, z.shape[1]) for l in range(1, L + 1)]),
            z[..., 0],
        )
        B = z[:, 1 : L + 1, :, 1:]
    else:
        y = np.diff(z[:, : L + 1, :, 0], axis=1)
        B = np.stack(
            [
                (
                    (9 * z[:, 0] + 19 * z[:, 1] - 5 * z[:, 2] + z[:, 3])
                    if l == 1
                    else (-z[:, l - 2] + 13 * z[:, l - 1] + 13 * z[:, l] - z[:, l + 1])
                )
                * dt
                / 24
                for l in range(1, L + 1)
            ],
            1,
        )[..., 1:]
    return order(np.concatenate([B, y[..., None]], -1), cut), p, cut


class Data:
    def __init__(self, k):
        self.k = k
        self.d = k.startswith("d")
        self.a, self.p, self.cut = design(k)
        self.n, self.b, self.l, _ = self.a.shape
        self.ncoef = 20 if self.d else 4
        self.nrow = self.l * self.b
        self.scale = (
            0
            if k == "s"
            else 0.0365 * (1 if k in ("si", "sw") else int(k[1:]))
            if not self.d
            else None
        )

    def sys(self, a, p):
        B = a[..., : self.ncoef].copy()
        y = a[..., -1].copy()
        if self.d:
            y -= np.einsum("...blk,...k->...bl", a[..., 20:24], p)
        elif self.k != "sw":
            r = p[..., [1, 3, 15, 19]]
            Q = np.einsum("...ij,...ik->...jk", p[..., 1:], r)
            T = np.repeat(p[..., :1] * r, 3, axis=-2)
            B -= np.concatenate([Q, T], -2)[..., None, :] * (self.scale or 1)
        return np.concatenate([B, y[..., None]], -1)

    def train(self, I):
        n = len(I)
        A = self.a[I]
        P = self.p[I]
        a = A.mean(0)
        p = P.mean(0)
        J = self.sys((a * n - A) / (n - 1), (p * n - P) / (n - 1))
        J -= J.mean(0)
        J *= np.sqrt((n - 1) / n)
        return self.sys(a, p), J.reshape(n, self.nrow, -1), p

    def test(self, I, p):
        return self.sys(self.a[I].mean(0), p if self.d else self.p[I].mean(0))

    def floor(self, v):
        v = v.copy()
        for b in np.split(v, [self.cut * self.l]):
            if b.size:
                np.maximum(b, 0.01 * np.median(b), out=b)
        return v


def mon(X):
    u, v = ((X - ref["mu"]) / ref["sd"]).T
    return np.stack([u, v, u * u, u * v, v * v], 1) - ref["means"][:5]


support = mon(ref["support"].T)


def mineig(c, p):
    if len(c) == 4:
        return min(c[0] + min(0, 3 * c[1]), c[0] + min(0, 3 * (c[1] + c[3])))
    a, b, z = (support @ c[:15].reshape(5, 3)).T
    a += p[0]
    b += p[3]
    z += (p[1] + p[2]) / 2
    return 0.5 * (a + b - np.hypot(a - b, 2 * z))


@lru_cache(None)
def metricD():
    h = loadh(TWO / "dtstudy/truth2d.h5")
    X = h["X"].T
    S = h["s"].T
    H = mon(X)
    n = len(X)
    Z = np.zeros((n, 25))
    I = np.ones(n)

    def put(j, k, sign=1):
        A = Z.copy()
        A[:, j] = H
        A[:, k] = sign
        return A

    A = put(slice(0, 15, 3), 20)
    B = put(slice(1, 15, 3), 23)
    C = put(slice(2, 15, 3), 21, 0.5)
    C[:, 22] = 0.5
    R = put(slice(15, 20), 22, 0.5)
    R[:, 21] = -0.5
    F1 = A * S[:, :1] + (C - R) * S[:, 1:]
    F2 = B * S[:, 1:] + (C + R) * S[:, :1]
    u, v = ((X - ref["mu"]) / ref["sd"]).T
    dx = np.stack([I, I * 0, 2 * u, v, I * 0], 1) / ref["sd"][0]
    dy = np.stack([I * 0, I, I * 0, u, 2 * v], 1) / ref["sd"][1]
    F1[:, 0:15:3] += dx
    F1[:, 2:15:3] += dy
    F1[:, 15:20] -= dy
    F2[:, 2:15:3] += dx
    F2[:, 1:15:3] += dy
    F2[:, 15:20] += dx
    for mat, tar in zip(
        [A, B, C, R, F1, F2], [h["d11"], h["d22"], h["d12"], h["r"], *h["F"]]
    ):
        mat[:, -1] = -tar

    def g(mat):
        return mat.T @ mat / n

    def v0(mat):
        return np.var(mat[:, -1])

    return np.stack(
        [
            (g(A) + g(B) + 2 * g(C)) / (v0(A) + v0(B) + 2 * v0(C)),
            g(R) / np.var(h["r"], ddof=1),
            (g(F1) + g(F2)) / (v0(F1) + v0(F2)),
        ]
    )


ct = np.array([0.002, 0.05, -0.8, -0.044])
w = np.load("sw.npy")
rho = (
    np.linspace(-1.25, 1.25, 121)[:, None] ** 2 + np.linspace(0, 1.25, 91)[None, :] ** 2
)


def errors(c, p):
    if len(c) == 20:
        x = np.r_[c, p, 1]
        return np.r_[
            np.sqrt(np.maximum(0, x @ metricD() @ x)),
            np.linalg.norm(c[:15] - ref["csym"][:15])
            / np.linalg.norm(ref["csym"][:15]),
        ]

    def e(i):
        f = lambda a: a[0] + (a[1] + i * a[3]) * rho
        return np.sqrt((w * f(c - ct) ** 2).sum() / (w * f(ct) ** 2).sum())

    return np.array(
        [e(0), e(1), abs(c[2] + 0.8) / 0.8, np.linalg.norm(c - ct) / np.linalg.norm(ct)]
    )
