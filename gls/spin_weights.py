import h5py
import numpy as np
from paths import SPIN

s = h5py.File(SPIN / "data/spin_states.h5", "r")["trajectories/states"]
t = int(0.1 * (s.shape[-1] - 1))
w = np.zeros((121, 91))
for i in range(len(s)):
    x, y, z = s[i][:, :, t::37].astype("f")
    ix = np.rint((z.astype(float) + 1.25) * 48).astype(int).clip(0, 120)
    iy = np.rint(np.sqrt(x * x + y * y).astype(float) * 72).astype(int).clip(0, 90)
    np.add.at(w, (ix, iy), 1)
np.save("sw.npy", w / w.sum())
