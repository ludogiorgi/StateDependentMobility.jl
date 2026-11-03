"""HDF5 array readers and spin-channel labels shared by the paper figures."""
import numpy as np


def jl(dset):
    """Read a Julia-written dataset in Julia index order."""
    a = dset[()]
    return a.T if isinstance(a, np.ndarray) and a.ndim > 1 else a

def strs(dset):
    return [s.decode() if isinstance(s, bytes) else str(s) for s in dset[()]]

FAMILY_TEX = {
    "rb0": r"b_0(r_i^2)\,m_{i,{c}}", "rb1": r"b_1(r_i^2)\,m_{i,{c}}",
    "rb2": r"b_2(r_i^2)\,m_{i,{c}}",
    "u": r"u_{i,{c}}", "Tu": r"(T_iu_i)_{c}", "Pu": r"(P_iu_i)_{c}", "Cu": r"(C_iu_i)_{c}",
    "a": r"a_{i,{c}}", "Ta": r"(T_ia_i)_{c}", "Pa": r"(P_ia_i)_{c}", "Ca": r"(C_ia_i)_{c}",
}

def spin_channel_title(label):
    lhs, rhs = label.split(" -> ")
    parts = lhs.split("_")             # mc, family, comp
    fam, comp = parts[1], parts[2][1]
    tgt, sep = rhs.split(", sep ")
    tgt = tgt.strip()[1]
    sep = int(sep)
    obs = FAMILY_TEX[fam].replace("{c}", comp)
    site = "i" if sep == 0 else f"i+{sep}"
    return rf"${obs}\;\to\;m_{{{site},{tgt}}}$"
