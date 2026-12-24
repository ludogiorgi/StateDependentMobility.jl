"""Evaluate the spin drift on the common reference sample."""

import forward_spin_torch as fs
import h5py
import numpy as np
import torch
from paths import SPIN_DATA, SPIN_SCORE
from systems import ct

torch.set_num_threads(1)
model = fs.SpinEnergy(str(SPIN_SCORE), "cpu")


def measure(t):
    x = t.transpose(2, 1, 0).astype(float)
    r = (x * x).sum(-1, keepdims=True)
    exact = (50 - 50 * r) * x + 1.75 * (np.roll(x, 1, 1) + np.roll(x, -1, 1) - 2 * x)
    exact[:, :, 2] += 2.5 * x[:, :, 2]
    s = model.score(torch.tensor(x, dtype=torch.float32)).detach().numpy().astype(float)

    def fields(sc):
        return np.stack(
            [
                sc,
                r * sc + 2 * x,
                np.cross(x, sc),
                x * ((x * sc).sum(-1, keepdims=True) + 4),
            ],
            -1,
        )

    A = fields(s)
    true = fields(exact) @ ct
    Z = np.concatenate([A, -true[..., None]], -1).reshape(-1, 5)
    return Z.T @ Z


if __name__ == "__main__":
    with h5py.File(SPIN_DATA) as f:
        a = f["trajectories/states"]
        n = 72
        start = int(0.1 * (a.shape[-1] - 1))
        M = sum(measure(a[i, :, :, start::1000]) for i in range(n))
        if n == 72:
            np.save("drift.npy", M / M[-1, -1])
