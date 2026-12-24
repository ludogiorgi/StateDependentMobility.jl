"""Render Figs. S3–S5 and print the entries of Table S2."""

import csv
import sys

import csmstyle as S
import matplotlib.pyplot as plt
import numpy as np
from fit import opts
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from study import dt, keys, row, splits, summary
from systems import ref

OUT = sys.argv.pop(1) + "/"
S.setup()
col = ["#CC79A7", "0.50", "#E69F00", "#0072B2"]
mk = ["o", "s", "^", "D"]
lst = ["-", "-", "-", (0, (4.2, 1.6))]
lab = ["weights of Eq.~(18)", "residual diagonal", "lag blocks", "full covariance"]


def H(i, **k):
    return Line2D(
        [], [], color=col[i], marker=mk[i], ms=3.8, lw=1.15, label=lab[i], **k
    )


def put(ax, i, x=-0.02):
    S.panel_label(ax, "abcdefgh"[i], x=x, y=1.03)


LG = {"loc": "upper center", "handlelength": 2.4, "handletextpad": 0.4}
# ---- fits and cross-validation
f = plt.figure(figsize=(S.TEXTWIDTH, 3.7))
g = f.add_gridspec(
    2,
    2,
    height_ratios=[1, 0.85],
    hspace=0.55,
    wspace=0.32,
    left=0.085,
    right=0.99,
    top=0.90,
    bottom=0.115,
)
ax = f.add_subplot(g[0, :])
J = np.load("jack_d.npz")
a = summary("d")
x = np.arange(1, 16)
assert list(J["ix"][:2]) == [0, 1]
ax.axhline(0, color=".45", lw=0.7)
for i in (0, 1):
    ax.errorbar(
        x + (i - 0.5) * 0.26,
        1e3 * (a["c"][i, :15] - ref["csym"][:15]),
        yerr=1e3 * J["fe"][i, :15],
        fmt=mk[i],
        color=col[i],
        ms=3.6,
        elinewidth=0.8,
        capsize=1.6,
        lw=0,
    )
    print(
        "coefficients beyond 1 SE",
        lab[i],
        np.sum(abs(a["c"][i, :15] - ref["csym"][:15]) > J["fe"][i, :15]),
    )
ax.set(
    xlim=(0.4, 15.6),
    xticks=x,
    xlabel="coefficient index",
    ylabel=r"error $(\times10^{-3})$",
)
ax.xaxis.set_minor_locator(NullLocator())
ax.set_title(r"coefficients of $\bm D$, two-dimensional diffusion")
put(ax, 0)
for j, (k, ti) in enumerate(
    [("d", "two-dimensional diffusion"), ("s", "soft-spin chain")]
):
    ax = f.add_subplot(g[1, j])
    v = splits(k)[:, :, 0]
    ax.axvline(0, color=".45", lw=0.7)
    for i in (1, 2, 3):
        ax.plot(
            v[:, i],
            3 - i + np.linspace(-0.2, 0.2, len(v)),
            ls="",
            marker=mk[i],
            color=col[i],
            ms=3,
            alpha=0.5,
            mew=0,
        )
        ax.plot(
            [np.median(v[:, i])] * 2,
            [3 - i - 0.33, 3 - i + 0.33],
            color=col[i],
            lw=2.2,
            solid_capstyle="butt",
        )
        print(
            k,
            lab[i],
            f"median {np.median(v[:, i]):.3f}",
            "improved",
            (v[:, i] < 0).sum(),
            "/",
            len(v),
        )
    ax.set(
        yticks=[2, 1, 0],
        yticklabels=lab[1:] if not j else [""] * 3,
        ylim=(-0.55, 2.55),
        xlabel=r"change in held-out residual $(\%)$",
    )
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="y", length=0)
    ax.set_title(ti)
    put(ax, j + 1)
f.legend(
    handles=[
        Line2D([], [], color=col[i], marker=mk[i], ms=3.8, ls="", label=lab[i])
        for i in (0, 1)
    ],
    ncol=2,
    bbox_to_anchor=(0.53, 1.02),
    **{**LG, "handlelength": 1},
)
S.save(f, OUT + "gls_fits")
# ---- sampling interval
f, axs = plt.subplots(2, 3, figsize=(S.TEXTWIDTH, 3.95))
f.subplots_adjust(
    left=0.075, right=0.99, top=0.88, bottom=0.105, hspace=0.62, wspace=0.30
)
T = [
    [r"diffusion $\bm D$", r"circulation $r$", r"drift $\bm F$"],
    ["transverse diffusion", "longitudinal diffusion", r"drift $\bm F$"],
]
for j, cs in enumerate([keys[1:7], keys[9:]]):
    F = 100 * np.array([row(k) for k in cs])
    h = np.array([dt[keys.index(k)] for k in cs])
    for r, ax in enumerate(axs[j]):
        for i in (0, 3):
            n = len(h) - (1 if j else 0)
            ax.loglog(
                h[:n],
                F[:n, i, r],
                color=col[i],
                marker=mk[i],
                ms=3.6 if i == 0 else 3.0,
                lw=1.15,
                ls=lst[i],
                zorder=5 + i,
            )
            if j:
                ax.plot(
                    h[-1:],
                    F[-1:, i, r],
                    color=col[i],
                    marker="*",
                    ms=7,
                    ls="",
                    mew=0,
                    zorder=5 + i,
                )
        ax.set_title(T[j][r])
        ax.set_xlabel(r"sampling interval $\Delta t$")
        ax.xaxis.set_major_locator(
            FixedLocator(h if j else [0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
        )
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(axis="x", labelsize=7.2)
        ax.margins(x=0.07)
        lim, tk = [
            [
                ((2.5, 85), [3, 5, 10, 20, 50]),
                ((9.8, 65), [10, 20, 30, 50]),
                ((5.5, 38), [6, 10, 20, 30]),
            ],
            [
                ((0.055, 25), [0.1, 0.3, 1, 3, 10]),
                ((0.24, 5), [0.3, 0.5, 1, 2, 4]),
                ((0.1, 2), [0.1, 0.2, 0.5, 1, 2]),
            ],
        ][j][r]
        assert F[:, [0, 3], r].min() > lim[0] and F[:, [0, 3], r].max() < lim[1]
        ax.set_ylim(*lim)
        ax.yaxis.set_major_locator(FixedLocator(tk))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        if not r:
            ax.set_ylabel(r"relative error $(\%)$")
        put(ax, 3 * j + r)
    print(cs, "\n", F[:, [0, 3]].round(3).tolist())
f.legend(
    handles=[H(0), H(3, ls=lst[3])]
    + [
        Line2D(
            [], [], color=".3", marker="*", ls="", ms=7, mew=0, label="slow observables"
        )
    ],
    ncol=3,
    bbox_to_anchor=(0.53, 1.01),
    **LG,
)
S.save(f, OUT + "gls_sampling")


# ---- forward simulations
def rd(name):
    with open("forward/" + name) as stream:
        return list(csv.DictReader(stream))


rep = rd("replication.csv")
er = rd("errors.csv")
f, axs = plt.subplots(2, 2, figsize=(S.TEXTWIDTH, 3.9))
f.subplots_adjust(
    left=0.085, right=0.99, top=0.88, bottom=0.11, hspace=0.62, wspace=0.24
)
for j, (m, c, ti) in enumerate(
    [("2D", "d", "two-dimensional diffusion"), ("spin", "s", "soft-spin chain")]
):
    D = [q for q in rep if q["model"] == m and q["metric"] == "target"]
    assert len(D) == 6 and D[-1]["seed_or_summary"] == "mean_error"
    b, t = np.array([[1e3 * float(q[k]) for q in D] for k in ("baseline", "tuned")])
    ax = axs[0, j]
    x = np.arange(1, 7)
    ax.axvspan(5.5, 6.5, color=".93", lw=0, zorder=0)
    for u in range(6):
        ax.plot([x[u] - 0.09, x[u] + 0.09], [b[u], t[u]], color=".6", lw=0.8, zorder=2)
    ax.plot(x - 0.09, b, ls="", marker=mk[0], color=col[0], ms=4.4, zorder=4)
    ax.plot(x + 0.09, t, ls="", marker=mk[3], color=col[3], ms=3.7, zorder=5)
    ax.set(
        xticks=x,
        xticklabels=list("12345") + ["mean"],
        xlim=(0.5, 6.5),
        xlabel="noise realization",
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title(ti)
    put(ax, j)
    E = [
        q
        for q in er
        if q["method"] == "full"
        and q["case"][0] == c
        and q["case"] not in ("d", "s", "si")
        and q["metric"] == "target"
    ]
    h, d, s = np.array(
        [
            [float(q[k]) for q in E]
            for k in ("sampling_interval", "difference", "paired_MC_SE")
        ]
    )
    ax = axs[1, j]
    ax.axhline(0, color=".45", lw=0.7)
    n = len(h) - (c == "s")
    ax.errorbar(
        h[:n],
        1e3 * d[:n],
        yerr=1e3 * s[:n],
        fmt=mk[3],
        color=col[3],
        ms=3.4,
        elinewidth=0.8,
        capsize=1.6,
    )
    if c == "s":
        ax.errorbar(
            h[n:],
            1e3 * d[n:],
            yerr=1e3 * s[n:],
            fmt="*",
            color=col[3],
            ms=6,
            elinewidth=0.8,
            capsize=1.6,
        )
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(h))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(r"sampling interval $\Delta t$")
    ax.margins(x=0.07)
    put(ax, j + 2)
    ax.set_title(ti)
    if not j:
        axs[0, 0].set_ylabel(r"RMSE $(\times10^{-3})$")
        ax.set_ylabel(r"change $(\times10^{-3})$")
f.legend(
    handles=[
        Line2D([], [], color=col[i], marker=mk[i], ms=4, ls="", label=lab[i])
        for i in (0, 3)
    ],
    ncol=2,
    bbox_to_anchor=(0.53, 1.01),
    **{**LG, "handlelength": 1},
)
S.save(f, OUT + "gls_forward")
# Table S2 in manuscript order, without rounding intermediate results.
print("model,weights,chi,field_1,field_2,drift,change")
for case in ("d", "s"):
    change = np.median(splits(case)[:, :, 0], axis=0)
    for i, z in enumerate(summary(case)["final"]):
        chi = f"{1 - opts[z][1]:.2g}" if i else "--"
        delta = f"{change[i]:+.1f}" if i else "--"
        fields = ",".join(f"{e:.2f}" for e in 100 * row(case)[i])
        print(f"{case},{lab[i]},{chi},{fields},{delta}")
