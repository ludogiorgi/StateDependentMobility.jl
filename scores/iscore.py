"""Local energy networks for stationary and conditional scores, trained by exact implicit score matching.

A configuration X has shape (batch, N, c): N sites with c components (the 2D system is N = 1, c = 2).
The log-density is a sum of one shared network over the patches of the sites within radius r of each site,

    U(X) = sum_i u(xi(X[i-r..i+r])) + confinement,      s = grad U,

so the score is conservative, translation invariant and local. Each patch is a coordinate projection, hence the
Laplacian of U is the sum of the patch Laplacians of u. These are propagated exactly through the network together
with the patch gradients (forward Laplacian), at the cost of about D + 2 forward passes for D patch coordinates.

The conditional score s_{t|0} = grad_{x0} V uses the same construction, with patches of x0 and of
(xt - x0)/sqrt(t) and Fourier features of log t; the Laplacian is taken with respect to x0 only.

Features are either linear (standardized coordinates, 2D) or quadratic invariants w^T Q_l w of rotation about z and
of m -> -m (spin chain); the chain-reflection symmetry is imposed by averaging over the reversed patch.
"""
import math
import os
os.environ.setdefault("MLX_ENABLE_TF32", "0")         # full fp32 matmuls (TF32 gives 1e-3 relative errors)
import numpy as np
import mlx.core as mx
import mlx.nn as nn


# --------------------------------------------------------------------------------------------------------------
# Quadratic invariant features
# --------------------------------------------------------------------------------------------------------------
def spin_quadratic_forms(nvec):
    """Q (F, 3 nvec, 3 nvec) for the invariants of nvec 3-vectors v_p under rotation about z and v -> -v:
    v_pz v_qz (p <= q), in-plane dot products (p <= q), in-plane cross products (p < q)."""
    W = 3 * nvec
    Q = []
    for p in range(nvec):                                    # c_p c_q
        for q in range(p, nvec):
            A = np.zeros((W, W)); A[3 * p + 2, 3 * q + 2] += 0.5; A[3 * q + 2, 3 * p + 2] += 0.5; Q.append(A)
    for p in range(nvec):                                    # a_p a_q + b_p b_q
        for q in range(p, nvec):
            A = np.zeros((W, W))
            for k in (0, 1):
                A[3 * p + k, 3 * q + k] += 0.5; A[3 * q + k, 3 * p + k] += 0.5
            Q.append(A)
    for p in range(nvec):                                    # a_p b_q - b_p a_q
        for q in range(p + 1, nvec):
            A = np.zeros((W, W))
            A[3 * p + 0, 3 * q + 1] += 0.5; A[3 * q + 1, 3 * p + 0] += 0.5
            A[3 * p + 1, 3 * q + 0] -= 0.5; A[3 * q + 0, 3 * p + 1] -= 0.5
            Q.append(A)
    return np.stack(Q)


def reversal_permutation(P, c, nblocks=1):
    """Coordinate permutation reversing the order of the P sites of a patch, applied to each block."""
    perm = []
    for b in range(nblocks):
        for j in range(P):
            for a in range(c):
                perm.append(b * P * c + (P - 1 - j) * c + a)
    return np.array(perm)


def fourier_logt(t, nfreq, tmin, tmax):
    u = (mx.log(t) - math.log(tmin)) / (math.log(tmax) - math.log(tmin))
    k = mx.arange(1, nfreq + 1).astype(mx.float32) * math.pi
    ang = u[:, None] * k[None, :]
    return mx.concatenate([u[:, None], mx.sin(ang), mx.cos(ang)], axis=-1)


# --------------------------------------------------------------------------------------------------------------
# Residual SiLU MLP with exact forward propagation of gradients and Laplacians
# --------------------------------------------------------------------------------------------------------------
def _silu3(z):
    s = mx.sigmoid(z)
    return z * s, s * (1 + z * (1 - s)), s * (1 - s) * (2 + z * (1 - 2 * s))


class LapMLP(nn.Module):
    def __init__(self, din, width, depth):
        super().__init__()
        self.inp = nn.Linear(din, width)
        self.blocks = [nn.Linear(width, width) for _ in range(depth)]
        self.out = nn.Linear(width, 1)
        self.skip = nn.Linear(din, 1, bias=False)          # linear readout of the features
        self.skip.weight = mx.zeros((1, din))
        self.scale = 1.0 / math.sqrt(depth)

    def __call__(self, f, G=None, L=None):
        """f (M, F) features, G (M, D, F) their gradients, L (M, F) their Laplacians (or None).
        Returns u (M,), grad u (M, D) and Laplacian (M,) (None when not requested)."""
        z = self.inp(f)
        a, d1, d2 = _silu3(z)
        h = a
        Gh = Lh = None
        if G is not None:
            Gz = G @ self.inp.weight.T
            Gh = d1[:, None, :] * Gz
            if L is not None:
                Lh = d1 * (L @ self.inp.weight.T) + d2 * mx.sum(Gz * Gz, axis=1)
        for blk in self.blocks:
            z = blk(h)
            a, d1, d2 = _silu3(z)
            if G is not None:
                Gz = Gh @ blk.weight.T
                if L is not None:
                    Lh = Lh + self.scale * (d1 * (Lh @ blk.weight.T) + d2 * mx.sum(Gz * Gz, axis=1))
                Gh = Gh + self.scale * d1[:, None, :] * Gz
            h = h + self.scale * a
        u = self.out(h)[:, 0] + self.skip(f)[:, 0]
        Gu = (Gh @ self.out.weight.T + G @ self.skip.weight.T)[..., 0] if G is not None else None
        Lu = (Lh @ self.out.weight.T + L @ self.skip.weight.T)[:, 0] if L is not None else None
        return u, Gu, Lu


def offsets_of(r):
    """Site offsets of a patch: radius r >= 0 gives -r..r; r = -1 denotes the nearest-neighbour pair (0, 1)."""
    return [0, 1] if r == -1 else list(range(-r, r + 1))


def patches(X, r):
    """X (B, N, c) -> (B, N, P, c) with entry [b, i, j] = X[b, i + o_j] for the patch offsets o_j (periodic in i)."""
    if r == 0:
        return X[:, :, None, :]
    return mx.stack([mx.roll(X, -o, axis=1) for o in offsets_of(r)], axis=2)


def scatter_patch_grad(Gp, r):
    """Gp (B, N, P, c) patch gradients -> site gradients (B, N, c)."""
    if r == 0:
        return Gp[:, :, 0, :]
    S = None
    for j, o in enumerate(offsets_of(r)):
        term = mx.roll(Gp[:, :, j, :], o, axis=1)
        S = term if S is None else S + term
    return S


# --------------------------------------------------------------------------------------------------------------
# Stationary energy
# --------------------------------------------------------------------------------------------------------------
class StationaryEnergy(nn.Module):
    def __init__(self, system, r, width, depth, xmean=None, xstd=None, eps_conf=None):
        super().__init__()
        self.system = system; self.r = r; self.width = width; self.depth = depth
        P = len(offsets_of(r))
        if system == "2d":
            din = 2
            self._xmean = mx.array(np.asarray(xmean, dtype=np.float32))
            self._xstd = mx.array(np.asarray(xstd, dtype=np.float32))
        else:
            Q = spin_quadratic_forms(P)
            perm = reversal_permutation(P, 3)
            Qr = Q[:, perm][:, :, perm]
            self._Q = mx.array(np.concatenate([Q, Qr]).astype(np.float32))           # (2F, W, W)
            self._trQ = mx.array(np.concatenate([np.trace(Q, axis1=1, axis2=2), np.trace(Qr, axis1=1, axis2=2)]).astype(np.float32))
            din = Q.shape[0]
        self.din = din
        self._fmean = mx.zeros(din); self._fstd = mx.ones(din)
        self.net = LapMLP(din, width, depth)
        self.eps_conf = (0.01 if system == "2d" else 0.1) if eps_conf is None else float(eps_conf)
        # learnable confinement: -x^T A x / 2 with A = Lc Lc^T + eps I (2D), -kappa rho^2 / 4 per site with
        # kappa = softplus(theta) + eps (spin chain)
        if system == "2d":
            self.conf_L = mx.eye(2) * math.sqrt(0.5)
        else:
            self.conf_theta = mx.array([0.5413])                 # softplus = 1

    def raw_features(self, w, need):
        """w (M, W) patch coordinates -> list of (f, G, L) with G (M, W, F); one entry per symmetry image."""
        if self.system == "2d":
            f = (w - self._xmean) / self._xstd
            G = mx.broadcast_to(mx.diag(1.0 / self._xstd)[None], (w.shape[0], 2, 2)) if need >= 1 else None
            L = mx.zeros_like(f) if need >= 2 else None
            return [(f, G, L)]
        Qw = mx.einsum("fij,mj->mfi", self._Q, w)                                   # (M, 2F, W)
        f = mx.sum(Qw * w[:, None, :], axis=-1)
        G = 2.0 * mx.transpose(Qw, (0, 2, 1)) if need >= 1 else None                  # (M, W, 2F)
        L = mx.broadcast_to(2.0 * self._trQ[None], f.shape) if need >= 2 else None
        F = self.din
        out = []
        for k in (0, 1):
            sl = slice(k * F, (k + 1) * F)
            out.append((f[:, sl], G[:, :, sl] if G is not None else None, L[:, sl] if L is not None else None))
        return out

    def patch_terms(self, w, need=2):
        """Patch energy, its gradient over the patch coordinates and its Laplacian (need = 0, 1, 2)."""
        imgs = self.raw_features(w, need)
        u = Gu = Lu = None
        for (f, G, L) in imgs:
            fs = (f - self._fmean) / self._fstd
            Gs = G / self._fstd if G is not None else None
            Ls = L / self._fstd if L is not None else None
            a, b, c = self.net(fs, Gs, Ls)
            u = a if u is None else u + a
            if b is not None: Gu = b if Gu is None else Gu + b
            if c is not None: Lu = c if Lu is None else Lu + c
        k = 1.0 / len(imgs)
        return u * k, (Gu * k if Gu is not None else None), (Lu * k if Lu is not None else None)

    def conf_matrix(self):
        Lt = mx.tril(self.conf_L)
        return Lt @ Lt.T + self.eps_conf * mx.eye(2)

    def conf_kappa(self):
        return nn.softplus(self.conf_theta)[0] + self.eps_conf

    def confinement(self, X):
        if self.system == "2d":
            A = self.conf_matrix()
            xs = (X[:, 0, :] - self._xmean) / self._xstd
            Ax = xs @ A
            e = -0.5 * mx.sum(xs * Ax, axis=-1)
            g = (-Ax / self._xstd)[:, None, :]
            lap = -mx.sum(mx.diag(A) / (self._xstd * self._xstd)) * mx.ones(X.shape[0])
            return e, g, lap
        k = self.conf_kappa()
        rho = mx.sum(X * X, axis=-1)
        e = -0.25 * k * mx.sum(rho * rho, axis=-1)
        g = -k * rho[..., None] * X
        lap = -0.25 * k * mx.sum(20.0 * rho, axis=-1)
        return e, g, lap

    def evaluate(self, X, need=2):
        """X (B, N, c) -> energy (B,), score (B, N, c), Laplacian (B,) (None if need < 2)."""
        B, N, c = X.shape
        Z = patches(X, self.r)
        P = Z.shape[2]
        u, Gu, Lu = self.patch_terms(Z.reshape(B * N, P * c), need)
        ec, gc, lc = self.confinement(X)
        E = mx.sum(u.reshape(B, N), axis=1) + ec
        S = scatter_patch_grad(Gu.reshape(B, N, P, c), self.r) + gc if need >= 1 else None
        lap = mx.sum(Lu.reshape(B, N), axis=1) + lc if need >= 2 else None
        return E, S, lap

    def score(self, X):
        return self.evaluate(X, need=1)[1]

    def set_feature_stats(self, X):
        """Standardize the network inputs with feature moments on a data sample X (B, N, c)."""
        B, N, c = X.shape
        Z = patches(X, self.r)
        f = self.raw_features(Z.reshape(B * N, -1), 0)[0][0]
        self._fmean = mx.mean(f, axis=0); self._fstd = mx.std(f, axis=0) + 1e-6


def ism_terms(model, X):
    _, S, lap = model.evaluate(X, need=2)
    return 0.5 * mx.sum(S * S, axis=(1, 2)), lap


def ism_loss(model, X):
    sq, lap = ism_terms(model, X)
    return mx.mean(sq + lap)


# --------------------------------------------------------------------------------------------------------------
# Conditional energy: s_{t|0}(xt | x0) = grad_{x0} V(x0, xt, t)
# --------------------------------------------------------------------------------------------------------------
class ConditionalEnergy(nn.Module):
    def __init__(self, system, r, width, depth, tmin, tmax, nfreq=8, xmean=None, xstd=None, dscale=None):
        super().__init__()
        self.system = system; self.r = r; self.width = width; self.depth = depth
        self.tmin = float(tmin); self.tmax = float(tmax); self.nfreq = nfreq
        P = len(offsets_of(r))
        nt = 2 * nfreq + 1
        if system == "2d":
            self._xmean = mx.array(np.asarray(xmean, dtype=np.float32))
            self._xstd = mx.array(np.asarray(xstd, dtype=np.float32))
            self._dscale = mx.array(np.asarray(dscale, dtype=np.float32))
            pairs = [(i, j) for i in range(4) for j in range(i, 4)]
            self._qa = mx.array([p[0] for p in pairs]); self._qb = mx.array([p[1] for p in pairs])
            self.nq = 4 + len(pairs)                            # w = (x0 standardized, delta scaled) and w_a w_b
        else:
            Q = spin_quadratic_forms(2 * P)             # vectors: x0 patch sites, then delta patch sites
            perm = reversal_permutation(P, 3, nblocks=2)
            Qr = Q[:, perm][:, :, perm]
            QQ = np.concatenate([Q, Qr])
            W = 3 * P
            self._Q = mx.array(QQ.astype(np.float32))
            tr = lambda A: np.trace(A, axis1=1, axis2=2)
            self._T00 = mx.array(tr(QQ[:, :W, :W]).astype(np.float32))
            self._T0d = mx.array(tr(QQ[:, :W, W:]).astype(np.float32))
            self._Tdd = mx.array(tr(QQ[:, W:, W:]).astype(np.float32))
            self.nq = Q.shape[0]
        self.din = self.nq + nt
        self._fmean = mx.zeros(self.din); self._fstd = mx.ones(self.din)
        self.net = LapMLP(self.din, width, depth)

    def raw_features(self, w0, wd, rt, need):
        """w0, wd (M, W) patches of x0 and delta = (xt - x0)/sqrt(t); rt (M,) = sqrt(t).
        Returns [(f, G, L)] with gradients and Laplacians with respect to the x0 patch coordinates."""
        M = w0.shape[0]
        if self.system == "2d":
            w = mx.concatenate([(w0 - self._xmean) / self._xstd, wd / self._dscale], axis=-1)       # (M, 4)
            wa, wb = w[:, self._qa], w[:, self._qb]
            f = mx.concatenate([w, wa * wb], axis=-1)
            G = L = None
            if need >= 1:
                # J[m, d, k] = d w_k / d x0_d
                g0 = mx.broadcast_to(mx.diag(1.0 / self._xstd)[None], (M, 2, 2))
                gd = -mx.diag(1.0 / self._dscale)[None] / rt[:, None, None]
                J = mx.concatenate([g0, gd], axis=-1)                                   # (M, 2, 4)
                Ja, Jb = J[:, :, self._qa], J[:, :, self._qb]
                G = mx.concatenate([J, Ja * wb[:, None, :] + Jb * wa[:, None, :]], axis=-1)
                if need >= 2:
                    L = mx.concatenate([mx.zeros_like(w), 2.0 * mx.sum(Ja * Jb, axis=1)], axis=-1)
            return [(f, G, L)]
        W = w0.shape[1]
        w = mx.concatenate([w0, wd], axis=-1)
        Qw = mx.einsum("fij,mj->mfi", self._Q, w)                                       # (M, 2F, 2W)
        f = mx.sum(Qw * w[:, None, :], axis=-1)
        G = L = None
        if need >= 1:
            G = 2.0 * mx.transpose(Qw[:, :, :W] - Qw[:, :, W:] / rt[:, None, None], (0, 2, 1))    # (M, W, 2F)
        if need >= 2:
            L = 2.0 * (self._T00[None] - 2.0 * self._T0d[None] / rt[:, None] + self._Tdd[None] / (rt * rt)[:, None])
        F = self.nq
        out = []
        for k in (0, 1):
            sl = slice(k * F, (k + 1) * F)
            out.append((f[:, sl], G[:, :, sl] if G is not None else None, L[:, sl] if L is not None else None))
        return out

    def evaluate(self, x0, xt, t, need=2):
        """x0, xt (B, N, c), t (B,) -> V (B,), s_{t|0} (B, N, c), Laplacian over x0 (B,)."""
        B, N, c = x0.shape
        rt = mx.sqrt(t)
        Z0 = patches(x0, self.r); Zd = patches((xt - x0) / rt[:, None, None], self.r)
        P = Z0.shape[2]; W = P * c
        rtp = mx.repeat(rt, N)
        tf = mx.repeat(fourier_logt(t, self.nfreq, self.tmin, self.tmax), N, axis=0)       # (B N, nt)
        nt = tf.shape[1]
        imgs = self.raw_features(Z0.reshape(B * N, W), Zd.reshape(B * N, W), rtp, need)
        v = Gv = Lv = None
        for (f, G, L) in imgs:
            ff = mx.concatenate([f, tf], axis=-1)
            fs = (ff - self._fmean) / self._fstd
            Gs = Ls = None
            if G is not None:
                Gs = mx.concatenate([G, mx.zeros((G.shape[0], G.shape[1], nt))], axis=-1) / self._fstd
            if L is not None:
                Ls = mx.concatenate([L, mx.zeros((L.shape[0], nt))], axis=-1) / self._fstd
            a, b, cc = self.net(fs, Gs, Ls)
            v = a if v is None else v + a
            if b is not None: Gv = b if Gv is None else Gv + b
            if cc is not None: Lv = cc if Lv is None else Lv + cc
        k = 1.0 / len(imgs)
        V = mx.sum((v * k).reshape(B, N), axis=1)
        S = scatter_patch_grad((Gv * k).reshape(B, N, P, c), self.r) if Gv is not None else None
        lap = mx.sum((Lv * k).reshape(B, N), axis=1) if Lv is not None else None
        return V, S, lap

    def set_feature_stats(self, x0, xt, t):
        B, N, c = x0.shape
        rt = mx.sqrt(t)
        Z0 = patches(x0, self.r); Zd = patches((xt - x0) / rt[:, None, None], self.r)
        W = Z0.shape[2] * c
        f = self.raw_features(Z0.reshape(B * N, W), Zd.reshape(B * N, W), mx.repeat(rt, N), 0)[0][0]
        tf = mx.repeat(fourier_logt(t, self.nfreq, self.tmin, self.tmax), N, axis=0)
        ff = mx.concatenate([f, tf], axis=-1)
        self._fmean = mx.mean(ff, axis=0); self._fstd = mx.std(ff, axis=0) + 1e-6


def cond_ism_terms(model, x0, xt, t, s0):
    """Per-pair terms of the conditional ISM loss; s0 (B, N, c) is the stationary score at x0."""
    _, S, lap = model.evaluate(x0, xt, t, need=2)
    return 0.5 * mx.sum(S * S, axis=(1, 2)) + lap + mx.sum(s0 * S, axis=(1, 2))


def cond_ism_loss(model, x0, xt, t, s0):
    return mx.mean(t * cond_ism_terms(model, x0, xt, t, s0))


# --------------------------------------------------------------------------------------------------------------
# Exact ISM solution of the linear part (feature readout and confinement), used to initialize the network
# --------------------------------------------------------------------------------------------------------------
def linear_ism_init(model, X, chunk=4096, ridge=1e-8):
    """Solve the ISM normal equations of the sub-model linear in (readout weights, confinement coefficient) on the
    configurations X (B, N, c), set the readout and the confinement to the solution and zero the MLP output layer,
    so that training starts from the best linear-in-parameters score and the network learns the nonlinear residual.
    Implemented for the spin chain (quadratic invariant features and quartic onsite confinement).
    The relative ridge gives the minimum-norm (pseudoinverse) solution in the zero-ridge limit;
    the default 1e-8 ridge approximates it with a stable solve."""
    assert model.system == "spin"
    F = model.din
    A = np.zeros((F + 1, F + 1)); bvec = np.zeros(F + 1); nconf = 0
    for s in range(0, len(X), chunk):
        Xb = mx.array(X[s:s + chunk])
        B, N, c = Xb.shape
        Z = patches(Xb, model.r); P = Z.shape[2]
        imgs = model.raw_features(Z.reshape(B * N, P * c), 2)
        G = sum(g / model._fstd for (_, g, _) in imgs) / len(imgs)                     # (M, W, F)
        L = sum(l / model._fstd for (_, _, l) in imgs) / len(imgs)                     # (M, F)
        Gs = mx.stack([scatter_patch_grad(G[:, :, k].reshape(B, N, P, c), model.r) for k in range(F)], axis=-1)
        rho = mx.sum(Xb * Xb, axis=-1)
        gconf = (-rho[..., None] * Xb)[..., None]                                     # d/dkappa of -kappa rho^2/4
        Phi = mx.concatenate([Gs, gconf], axis=-1).reshape(-1, F + 1)
        lap = mx.concatenate([mx.sum(L.reshape(B, N, F), axis=1), mx.sum(-5.0 * rho, axis=1, keepdims=True)], axis=-1)
        Pn = np.array(Phi).astype(np.float64); A += Pn.T @ Pn; bvec += np.array(lap).astype(np.float64).sum(0)
        nconf += B
    A /= nconf; bvec /= nconf
    theta = -np.linalg.solve(A + ridge * np.trace(A) / (F + 1) * np.eye(F + 1), bvec)
    model.net.skip.weight = mx.array(theta[None, :F].astype(np.float32))
    kappa = max(float(theta[F]) - model.eps_conf, 1e-3)
    model.conf_theta = mx.array([math.log(math.expm1(kappa)) if kappa < 30 else kappa], dtype=mx.float32)
    model.net.out.weight = mx.zeros_like(model.net.out.weight); model.net.out.bias = mx.zeros_like(model.net.out.bias)
    return theta
