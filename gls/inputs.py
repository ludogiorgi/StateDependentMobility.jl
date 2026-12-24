"""Pack the distinct fits and shared initial conditions for the paired simulations."""

import h5py
import numpy as np
from paths import SPIN
from study import keys, summary
from systems import ref

v = {"mu": ref["mu"], "sd": ref["sd"], "means": ref["means"][:5]}
for k in keys:
    a = summary(k)
    for i in np.unique(a["final"]):
        v[k + "_" + str(i)] = np.r_[a["c"][i], a["p"][:4]] if k[0] == "d" else a["c"][i]
with h5py.File("forward/refs.h5", "r") as f:
    for k in ["lo", "hi", "init"]:
        v[k] = f[k][()]
with h5py.File(SPIN / "fine/init.h5", "r") as f:
    v["init_s"] = f["init"][()][:288]
v["init"] = v["init"].T.copy()
print(v["init"].shape, v["init_s"].shape)
np.savez("forward/input.npz", **v)
print([k for k in v if "_" in k])
