"""Fixed-basis equations of the soft-spin chain with rotation-invariant quadratic observables, for the four selected
fields (I, rho I, [m]x, m m^T), at the data subsampled by q. Also the equations of the collective magnetization
M = N^-1 sum_j m_j (future) with the coordinates m_{i,b} (initial): the exchange torque cancels in M, so these
correlations are free of the short-wavelength spin waves.

Initial observables phi in {m_z^2, m_perp^2} at site i, future observables psi in {m_z^2, m_perp^2} at site i + r
(r = -1, 0, 1, centred by their stationary means). For a fixed onsite field F the stationary-score form of the identity
gives d/dt C_{psi phi}(t) = < psi~(x_t) (L^dag_F phi)(x_0) >, with
    L^dag_F (m_c m_d) = (F^T s + div_col F)_c m_d + (F^T s + div_col F)_d m_c + 2 sym(F)_cd.
Per trajectory, the correlations C (lags 0..L) and the operators H_k (lags 0..L) are written for the jackknife.

    python invariant_sums.py DATA.h5 SCORE_DIR q L OUT.npz
"""
import sys

if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import math, glob, numpy as np, h5py

data, sdir, q, L, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
D = h5py.File(data, "r")["trajectories/states"]                     # (K, 3, N, T)
K, _, N, nt = D.shape
start = int(math.floor(0.1 * (nt - 1)))
S = {}
for f in sorted(glob.glob(sdir + "/*.h5")):
    h = h5py.File(f, "r")
    for j, k in enumerate(h["traj"][()]):
        S[int(k) - 1] = (f, j)                                       # Julia trajectory index -> (file, row)

def load(k):
    x = np.asarray(D[k][:, :, start::q], dtype=np.float64).transpose(2, 1, 0)        # (T, N, 3)
    f, j = S[k]
    s = np.asarray(h5py.File(f, "r")["score"][j][:, :, start::q], dtype=np.float64).transpose(2, 1, 0)
    return x, s

def quads(x):
    return np.stack([x[..., 2] ** 2, x[..., 0] ** 2 + x[..., 1] ** 2], -1)          # (T, N, 2): m_z^2, m_perp^2

def Lphi(x, s, k):
    """(L^dag_F phi)(x) for the field k and phi = (m_z^2, m_perp^2): (T, N, 2)."""
    rho = (x * x).sum(-1, keepdims=True)
    if k == 0:   F = lambda v: v;                                cd = 0.0;      Dzz = 1.0;            Dpp = 2.0
    if k == 1:   F = lambda v: rho * v;                          cd = 2 * x;    Dzz = rho[..., 0];    Dpp = 2 * rho[..., 0]
    if k == 2:   F = lambda v: -np.cross(x, v);                  cd = 0.0;      Dzz = 0.0;            Dpp = 0.0
    if k == 3:   F = lambda v: x * (x * v).sum(-1, keepdims=True); cd = 4 * x;  Dzz = x[..., 2] ** 2; Dpp = x[..., 0] ** 2 + x[..., 1] ** 2
    # F^T s: I, rho I, m m^T are symmetric; [m]x^T s = -[m]x s = -(m x s)
    Fd = F(s) + cd
    gz = 2 * Fd[..., 2] * x[..., 2] + 2 * Dzz
    gp = 2 * Fd[..., 0] * x[..., 0] + 2 * Fd[..., 1] * x[..., 1] + 2 * Dpp
    return np.stack([np.broadcast_to(gz, x.shape[:2]), np.broadcast_to(gp, x.shape[:2])], -1)

def Lcoord(x, s, k):
    """(L^dag_F m_b)(x) = (F^T s + div_col F)_b: (T, N, 3)."""
    rho = (x * x).sum(-1, keepdims=True)
    if k == 0: return s
    if k == 1: return rho * s + 2 * x
    if k == 2: return -np.cross(x, s)
    return x * (x * s).sum(-1, keepdims=True) + 4 * x

def xcorr(a, b, L):
    """mean_t a(t + tau) b(t) for tau = 0..L, a, b: (T, ...) along axis 0."""
    T = a.shape[0]; n = 1 << int(np.ceil(np.log2(2 * T)))
    r = np.fft.irfft(np.fft.rfft(a, n=n, axis=0) * np.conj(np.fft.rfft(b, n=n, axis=0)), n=n, axis=0)[:L + 1]
    return r / (T - np.arange(L + 1)).reshape((-1,) + (1,) * (a.ndim - 1))

# stationary means of the future observables (all trajectories, every tenth frame)
pm = np.mean([quads(np.asarray(D[k][:, :, start::10], dtype=np.float64).transpose(2, 1, 0)).reshape(-1, 2).mean(0)
              for k in range(K)], axis=0)
R = (-1, 0, 1)
C = np.zeros((K, L + 1, 3, 2, 2)); H = np.zeros((K, 4, L + 1, 3, 2, 2))
CM = np.zeros((K, L + 1, 3, 3)); HM = np.zeros((K, 4, L + 1, 3, 3))
for k in range(K):
    x, s = load(k); P = quads(x); Ps = P - pm
    G = [Lphi(x, s, j) for j in range(4)]
    for ir, r in enumerate(R):
        Pr = np.roll(Ps, -r, axis=1)                                 # psi at site i + r
        for a in range(2):
            for b in range(2):
                C[k, :, ir, a, b] = xcorr(Pr[..., a], P[..., b], L).mean(-1)
                for j in range(4):
                    H[k, j, :, ir, a, b] = xcorr(Pr[..., a], G[j][..., b], L).mean(-1)
    M = x.mean(1); M = M - M.mean(0)                                 # collective magnetization (centred per trajectory)
    Gc = [Lcoord(x, s, j) for j in range(4)]
    for a in range(3):
        for b in range(3):
            CM[k, :, a, b] = xcorr(M[:, a], x[..., b].mean(1), L)
            for j in range(4):
                HM[k, j, :, a, b] = xcorr(M[:, a], Gc[j][..., b].mean(1), L)
    if k % 12 == 11:
        print(f"q {q}: trajectory {k + 1}/{K}", flush=True)
np.savez(out, C=C, H=H, CM=CM, HM=HM, dt=0.0365 * q, q=q, pm=pm)
print("saved", out)
