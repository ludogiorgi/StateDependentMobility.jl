import os

import h5py
import numpy as np
from paths import TWO_DATA
from scipy.fft import irfft, next_fast_len, rfft


def stats(t):
    x, y = t[:, 30000:]
    O = np.stack(
        [x ** (d - j) * y**j for d in range(1, 5) for j in range(d + 1)]
        + [x * x + y * y]
    )
    n = len(x)
    L = next_fast_len(n + 400)
    A = rfft(O, n=L)
    B = A[[0, 1, 2, 3, 4, 14]]
    C = np.stack([irfft(b.conj() * A, n=L)[:, :401] for b in B], axis=1) / (
        n - np.arange(401)
    )
    return C, O.mean(1), (O**2).mean(1)


if __name__ == "__main__":
    a = h5py.File(TWO_DATA, "r")["trajectories/states"]
    for i in range(36):
        if not os.path.isfile(f"corr/t{i}.npz"):
            np.savez(f"corr/t{i}", *stats(a[i]))
    if len(a) == 36:
        c, m, v = [
            np.mean([np.load(f"corr/t{i}.npz")[f"arr_{j}"] for i in range(36)], 0)
            for j in range(3)
        ]
        c -= np.outer(m, m[[0, 1, 2, 3, 4, 14]])[..., None]
        s = np.sqrt(v - m * m)
        np.savez("obs.npz", c=c, s=np.outer(s, s[[0, 1, 2, 3, 4, 14]]))
