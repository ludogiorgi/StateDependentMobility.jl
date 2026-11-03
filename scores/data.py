"""Trajectory data of the two examples as arrays (traj, time, N, c), and model input/output helpers."""
import json
import math
import os
import numpy as np
import h5py

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
PATHS = {"2d": os.environ.get("CSM_2D_DATA", os.path.join(ROOT, "2D", "fixed_basis", "output", "data", "sim_alpha3.h5")),
         "spin": os.environ.get("SPIN_DATA", os.path.join(ROOT, "SoftSpinLLGChain", "fixed_basis", "output", "data", "spin_states.h5"))}
COARSEST_Q = {"2d": 50, "spin": 16}          # coarsest sampling interval of the KM comparison (0.5 and 0.584)


def burnin_start(n, frac=0.1):
    """0-based index of burnin_start_index(n, frac) of the Julia code."""
    return int(math.floor(frac * (n - 1)))


def load_states(system, q=1, traj=None):
    """States (traj, time, N, c) float32 subsampled by q (first) and with the first 10% discarded (then),
    and the sampling interval."""
    with h5py.File(PATHS[system], "r") as h:
        ds = h["trajectories/states"]
        save_dt = float(h["metadata/save_dt"][()])
        ks = range(ds.shape[0]) if traj is None else traj
        out = []
        for k in ks:
            if system == "2d":
                a = np.asarray(ds[k], dtype=np.float32)[:, ::q].T[:, None, :]          # (T, 1, 2)
            else:
                a = np.asarray(ds[k])[:, :, ::q].transpose(2, 1, 0)                    # (T, 12, 3)
            out.append(a[burnin_start(a.shape[0]):])
    return np.stack(out), save_dt * q


def ntraj(system):
    with h5py.File(PATHS[system], "r") as h:
        return h["trajectories/states"].shape[0]


def split(system):
    """Held-out trajectories: every sixth (0-based k % 6 == 5)."""
    n = ntraj(system)
    val = [k for k in range(n) if k % 6 == 5]
    return [k for k in range(n) if k % 6 != 5], val


def exact_spin_score(X, meta=None):
    """Exact Gibbs score of the soft-spin chain, X (B, N, 3)."""
    if meta is None:
        with h5py.File(PATHS["spin"], "r") as h:
            meta = {k: h["metadata/" + k][()] for k in ("lambda", "mstar", "J", "K", "Theta")}
    Th = meta["Theta"]
    b1, b3, bJ, bK = meta["lambda"] * meta["mstar"] ** 2 / Th, -meta["lambda"] / Th, meta["J"] / Th, meta["K"] / Th
    rho = np.sum(X * X, axis=-1, keepdims=True)
    S = (b1 + b3 * rho) * X + bJ * (np.roll(X, 1, axis=1) + np.roll(X, -1, axis=1) - 2 * X)
    S[..., 2] += bK * X[..., 2]
    return S


def save_model(path, model, meta):
    """Weights (and frozen buffers) to an HDF5 file readable from Julia, metadata as JSON attribute."""
    from mlx.utils import tree_flatten
    params = dict(tree_flatten(model.parameters()))
    with h5py.File(path, "w") as h:
        for k, v in params.items():
            h.create_dataset(k, data=np.array(v))
        h.create_dataset("_fmean", data=np.array(model._fmean))
        h.create_dataset("_fstd", data=np.array(model._fstd))
        h.attrs["meta"] = json.dumps(meta)
        for k, v in meta.items():                      # plain copies of the simple entries, for Julia
            if isinstance(v, (int, float, str)) or (isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v)):
                h.create_dataset("meta/" + k, data=np.array(v) if not isinstance(v, str) else v)


def load_model(path):
    import mlx.core as mx
    from iscore import StationaryEnergy, ConditionalEnergy
    with h5py.File(path, "r") as h:
        meta = json.loads(h.attrs["meta"])
        arrs = {k: np.array(h[k]) for k in _walk(h) if not k.startswith("_") and not k.startswith("meta/")}
        fmean, fstd = np.array(h["_fmean"]), np.array(h["_fstd"])
    if meta["kind"] == "stationary":
        m = StationaryEnergy(meta["system"], meta["r"], meta["width"], meta["depth"],
                             xmean=meta.get("xmean"), xstd=meta.get("xstd"), eps_conf=meta.get("eps_conf"))
    else:
        m = ConditionalEnergy(meta["system"], meta["r"], meta["width"], meta["depth"], meta["tmin"], meta["tmax"],
                              nfreq=meta["nfreq"], xmean=meta.get("xmean"), xstd=meta.get("xstd"),
                              dscale=meta.get("dscale"))
    from mlx.utils import tree_unflatten
    m.update(tree_unflatten([(k, mx.array(v)) for k, v in arrs.items()]))
    m._fmean = mx.array(fmean); m._fstd = mx.array(fstd)
    return m, meta


def _walk(h, prefix=""):
    keys = []
    for k in h.keys():
        o = h[k]
        name = prefix + k
        if isinstance(o, h5py.Dataset):
            keys.append(name)
        else:
            keys.extend(_walk(o, name + "/"))
    return keys
