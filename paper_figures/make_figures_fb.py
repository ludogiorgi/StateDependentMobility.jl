#!/usr/bin/env python3
"""Render the paper figures from exported plot arrays.

Usage: python make_figures_fb.py EXPORT_DIR FIGURE_DIR [KEY ...]
The keys and ordered exporters are listed in README.md.
"""
import os
import sys

if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import csmstyle as S
import figure_data as MF
from figure_data import jl, strs

EXPORT, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(OUT, exist_ok=True)
S.setup()
C_FB = "#CC79A7"
C_COORD, C_QUAD = "#E69F00", "#0072B2"
C_BS, C_NW = "#CC79A7", "#0072B2"
S.STYLES["bS"] = dict(color=C_BS, lw=S.LW, ls=(0, (5.0, 1.4, 1.2, 1.4)), zorder=6)
S.STYLES["nw"] = dict(color=C_NW, lw=S.LW, ls=(0, (6.0, 1.8)), zorder=4)
C_INT = "#882255"   # basis calibration with the integrated identity (sampling-interval appendix figures)
S.STYLES["fb"] = dict(color=C_FB, lw=S.LW, ls=(0, (5.0, 1.4, 1.2, 1.4)), zorder=6)
S.STYLES["cs"] = dict(color="#009E73", lw=S.LW, ls=(0, (7.0, 1.5, 1.2, 1.5, 1.2, 1.5)), zorder=4)
LAB_FB = r"fixed basis $M_{\hat c}$"
LAB_NN = r"conditional score $M_\theta$"
MF.FAMILY_TEX.update({"rb0": r"b_0(\varrho_i)\,m_{i,{c}}", "rb1": r"b_1(\varrho_i)\,m_{i,{c}}",
                      "rb2": r"b_2(\varrho_i)\,m_{i,{c}}"})
LIB_TITLES = [("coord_T", "$\\phi$: $x,y$\n$\\psi$: targets"),
              ("coord_TQ", "$\\phi$: $x,y$\n$\\psi$: targets and $q_{jn}$"),
              ("quad_T", "$\\phi$: $x,y,u^2\\!,uv,v^2$\n$\\psi$: targets"),
              ("quad_TQ", "$\\phi$: $x,y,u^2\\!,uv,v^2$\n$\\psi$: targets and $q_{jn}$")]

def _eta_map(ax, E, PD, PR, norm, cmap, show_y):
    im = ax.imshow(np.where(np.isnan(E), np.nan, E), origin="lower", cmap=cmap, norm=norm, aspect="auto",
                   extent=(PR[0] - 0.5, PR[-1] + 0.5, PD[0] - 0.5, PD[-1] + 0.5))
    for i, a in enumerate(PD):
        for j, b in enumerate(PR):
            v = E[i, j]
            if np.isnan(v):
                ax.text(b, a, r"$\Phi$", ha="center", va="center", fontsize=S.FS_TICK - 1, color="0.35")
                continue
            txt = f"{v:.2f}" if v < 9.95 else f"{v:.0f}"
            dark = abs(np.log10(v)) > 0.85
            ax.text(b, a, txt, ha="center", va="center", fontsize=S.FS_TICK - 2.3,
                    color="white" if dark else "black")
    ax.set_xticks(PR); ax.set_yticks(PD)
    ax.minorticks_off(); ax.tick_params(length=0, top=False, right=False)
    ax.set_xlabel(r"$P_R$", labelpad=1)
    if show_y:
        ax.set_ylabel(r"$P_D$", labelpad=1)
    else:
        ax.set_yticklabels([])
    return im

def fig_calib_2d():
    with h5py.File(os.path.join(EXPORT, "calib_2d.h5")) as f:
        PD, PR = f["PD"][()], f["PR"][()]
        etaB = {k: jl(f[f"etaB/{k}"]) for k, _ in LIB_TITLES}
        spec = {k: f[f"spectrum/{k}"][()] for k in ("coord", "quad")}
        tau = f["perlag/tau"][()]
        pl = {k: f[f"perlag/{k}"][()] for k in ("coord_T", "coord_TQ", "quad_T", "quad_TQ")}
        win = f["fit_window"][()]
    from matplotlib.colors import LogNorm
    fig = plt.figure(figsize=(S.TEXTWIDTH, 4.5))
    gs = gridspec.GridSpec(2, 5, figure=fig, width_ratios=[1, 1, 1, 1, 0.07], height_ratios=[1, 1.05],
                           left=0.065, right=0.93, top=0.895, bottom=0.095, wspace=0.12, hspace=0.5)
    norm = LogNorm(vmin=0.03, vmax=30.0)
    cmap = plt.get_cmap("RdBu_r")
    for j, (k, title) in enumerate(LIB_TITLES):
        ax = fig.add_subplot(gs[0, j])
        im = _eta_map(ax, etaB[k], PD, PR, norm, cmap, j == 0)
        if k == "quad_TQ":
            ax.add_patch(plt.Rectangle((1.5, 1.5), 1.0, 1.0, fill=False, ec="black", lw=1.4, zorder=5))
        ax.set_title(title, fontsize=S.FS_TITLE - 1.5, linespacing=1.15)
        S.panel_label(ax, S.letters(4)[j], x=0.0, y=1.16, ha="left")
    cax = fig.add_subplot(gs[0, 4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.03, 0.1, 0.3, 1, 3, 10, 30]); cb.set_ticklabels(["0.03", "0.1", "0.3", "1", "3", "10", "30"])
    cb.ax.minorticks_off(); cb.ax.tick_params(labelsize=S.FS_TICK - 1, length=2)
    cb.set_label(r"$\eta_B$", labelpad=2); cb.outline.set_linewidth(0.5)
    gs2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :4], wspace=0.3, width_ratios=[1, 1.25])
    ax = fig.add_subplot(gs2[0, 0])
    n = len(spec["coord"])
    ax.semilogy(np.arange(1, n + 1), spec["coord"], "s", color=C_COORD, ms=3.6, label=r"$\phi=x,y$")
    ax.semilogy(np.arange(1, n + 1), spec["quad"], "o", color=C_QUAD, ms=3.6, mfc="none", mew=0.9,
                label=r"$\phi=x,y,u^2\!,uv,v^2$")
    ax.set_xlabel(r"eigenvalue index"); ax.set_ylabel(r"$\lambda_k/\lambda_{\max}$")
    ax.set_xlim(0, n + 1); ax.set_ylim(2e-4, 2)
    ax.set_title(r"spectrum of $G_\phi$, $(P_D,P_R)=(2,2)$")
    ax.legend(loc="lower right", fontsize=S.FS_LEGEND - 1, handlelength=1.0)
    S.panel_label(ax, "e")
    ax = fig.add_subplot(gs2[0, 1])
    ax.axvspan(win[0], win[1], color="0.92", zorder=0, lw=0)
    ax.axhline(1.0, color="0.5", lw=0.6, ls=(0, (3, 2)))
    # (a): a single lag of the coordinate targets has fewer equations than coefficients (eta_B infinite)
    ta = tau[tau >= win[0]][::2]                    # every 0.1 from 0.05, clear of both frame edges
    ax.plot(ta, np.full(len(ta), 22.0), ls="none", marker=r"$\uparrow$", ms=6.5, color="0.45",
            label=r"(a) $\phi=x,y$; $\psi$: targets ($\eta_B=\infty$)")
    ax.semilogy(tau, pl["coord_TQ"], color=C_COORD, lw=1.2, marker="s", ms=2.4,
                label=r"(b) $\phi=x,y$; $\psi$: targets, $q_{jn}$")
    ax.semilogy(tau, pl["quad_T"], color=C_FB, lw=1.2, marker="D", ms=2.2,
                label=r"(c) $\phi=x,y,u^2\!,uv,v^2$; $\psi$: targets")
    ax.semilogy(tau, pl["quad_TQ"], color=C_QUAD, lw=1.2, marker="o", ms=2.4,
                label=r"(d) $\phi=x,y,u^2\!,uv,v^2$; $\psi$: targets, $q_{jn}$")
    ax.set_xlim(-0.04, 2.04); ax.set_ylim(0.004, 40)
    ax.set_xlabel(r"lag $t$"); ax.set_ylabel(r"$\eta_B$ at a single lag")
    ax.set_title(r"single-lag designs, $(P_D,P_R)=(2,2)$")
    ax.legend(loc="lower right", fontsize=S.FS_LEGEND - 1.8, handlelength=1.6, labelspacing=0.2,
              borderaxespad=0.3, framealpha=0.9, frameon=True, edgecolor="none")
    S.panel_label(ax, "f")
    S.save(fig, os.path.join(OUT, "calib_2d"))

LAB_BS = "basis"

LAB_NW = "network"

LAB_PHI = r"$M=\Phi$"

def _model_handles(with_data=True, with_phi=True):
    h = [S.handle("obs", "data")] if with_data else []
    h += [S.handle("bS", LAB_BS), S.handle("nw", LAB_NW)]
    if with_phi:
        h.append(S.handle("phi", LAB_PHI))
    return h

def _pr_axis(ax, PR, label=True):
    ax.set_xticks(PR); ax.set_xlim(PR[0] - 0.35, PR[-1] + 0.35)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    if label:
        ax.set_xlabel(r"circulation degree $P_R$")

def _clipped(ax, x, y, ymax, color, marker, err=None, **kw):
    """Plot y against x; points above ymax are drawn as arrows at the top edge."""
    y = np.asarray(y, float); over = y > ymax
    yy = np.where(over, np.nan, y)
    if err is None:
        ax.plot(x, yy, color=color, marker=marker, ms=3.4, lw=1.15, **kw)
    else:
        ax.errorbar(x, yy, yerr=np.where(over, np.nan, err), color=color, marker=marker, ms=3.4, lw=1.15,
                    capsize=1.4, elinewidth=0.7, **kw)
    if over.any():
        ax.plot(np.asarray(x)[over], np.full(over.sum(), ymax / 1.18), ls="none", marker=r"$\uparrow$", ms=7,
                color=color, zorder=9)

def fig_accuracy_2d():
    with h5py.File(os.path.join(EXPORT, "accuracy_2d.h5")) as f:
        g = lambda k: f[k][()]
        PD, PR = g("PD"), g("PR")
        cv, etaB = jl(f["cv_rel"]), jl(f["etaB"])
        bS = {k: g(f"basisS/{k}") for k in ("etaB", "errD", "errD_se", "errr", "errr_se")}
        nwD, nwr = g("network/errD"), g("network/errr")
        repR = g("repR")
        fS = f["fwd/basisS"][()]          # (PR, group)
        fN, fR1, fR4 = g("fwd/network"), g("fwd/ref_implicit"), g("fwd/ref_denoising")
        cex, cfit, cse = g("coef/exact"), g("coef/fit"), g("coef/se")
    with h5py.File(os.path.join(EXPORT, "fields_2d.h5")) as f:
        x, y = f["x"][()], f["y"][()]
        sup = jl(f["support"]).astype(bool)
        fld = {m: {c: np.where(sup, jl(f[f"{m}/{c}"]), np.nan) for c in ("d11", "d12", "d22", "r")}
               for m in ("reference", "basisS", "network")}
        ferr = {m: f[f"err/{m}"][()] for m in ("basisS", "network")}
        nrm = {"d11": f["norm/D"][()], "d12": f["norm/D"][()], "d22": f["norm/D"][()], "r": f["norm/r"][()]}

    fig = plt.figure(figsize=(S.TEXTWIDTH, 7.9))
    top = gridspec.GridSpec(2, 3, figure=fig, left=0.085, right=0.985, top=0.935, bottom=0.55,
                            wspace=0.37, hspace=0.62)
    okS = bS["etaB"] < 1
    mk = dict(ms=3.4, lw=1.15, capsize=1.4, elinewidth=0.7)

    # (a) selection
    ax = fig.add_subplot(top[0, 0])
    pdsty = {1: dict(color="0.62", marker="s"), 2: dict(color=C_BS, marker="o"), 3: dict(color="0.25", marker="^")}
    for i, a in enumerate(PD):
        if a == 0:
            continue
        yv = np.where(etaB[i] < 1, cv[i], np.nan)
        ax.plot(PR, yv, lw=1.1, ms=3.4, label=rf"$P_D={a}$", **pdsty[a])
    j = list(PR).index(2)
    ax.plot([2], [cv[list(PD).index(2), j]], marker="o", ms=9, mfc="none", mec="black", mew=0.9, zorder=8)
    ax.set_yscale("log"); _pr_axis(ax, PR); ax.set_ylim(0.5, 40)
    ax.set_ylabel("residual / minimum"); ax.set_title(r"held-out residual (selection)")
    ax.legend(loc="upper right", fontsize=S.FS_LEGEND - 1.5, handlelength=1.5, labelspacing=0.25, borderaxespad=0.3)
    S.panel_label(ax, "a")

    # (b,c) field errors along P_D = 2
    for k, (key, title, lab) in enumerate((("errD", r"diffusion tensor $D$", "b"), ("errr", r"circulation $r$", "c"))):
        ax = fig.add_subplot(top[0, 1 + k])
        if key == "errr":
            ax.plot(PR, repR, color="0.6", lw=3.0, alpha=0.45, solid_capstyle="butt", zorder=1)
        ymax = 1.6
        _clipped(ax, PR[okS], bS[key][okS], ymax, C_BS, "o", err=bS[key + "_se"][okS], zorder=6)
        ax.axhline(nwD if key == "errD" else nwr, color=C_NW, lw=1.2, ls=S.STYLES["nw"]["ls"], zorder=4)
        ax.plot([2], [bS[key][j]], marker="o", ms=9, mfc="none", mec="black", mew=0.9, zorder=8)
        ax.set_yscale("log"); _pr_axis(ax, PR); ax.set_ylim(8e-3, 1.6)
        ax.set_ylabel(r"relative $L^2(p_{\rm ss})$ error"); ax.set_title(title)
        S.panel_label(ax, lab)

    # (d,e) forward errors along P_D = 2
    for k, (gi, title, lab) in enumerate(((0, "target correlations", "d"), (3, r"$\varrho$ autocorrelation (withheld)", "e"))):
        ax = fig.add_subplot(top[1, k])
        ax.plot(PR[okS], fS[okS, gi], color=C_BS, marker="o", ms=3.4, lw=1.15, zorder=6)
        ax.axhline(fN[gi], color=C_NW, lw=1.2, ls=S.STYLES["nw"]["ls"], zorder=4)
        ax.plot([2], [fS[j, gi]], marker="o", ms=9, mfc="none", mec="black", mew=0.9, zorder=8)
        _pr_axis(ax, PR); ax.set_ylim(bottom=0); ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.set_ylabel("correlation RMSE"); ax.set_title(title)
        S.panel_label(ax, lab)

    # (f) coefficients of the selected basis
    ax = fig.add_subplot(top[1, 2])
    lim = 1.15 * max(np.max(np.abs(cex)), np.max(np.abs(cfit) + cse))
    ax.plot([-lim, lim], [-lim, lim], color="0.55", lw=0.7, zorder=1)
    ax.errorbar(cex, cfit, yerr=cse, fmt="o", color=C_BS, ms=3.2, elinewidth=0.7, capsize=1.2, zorder=5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("exact coefficient"); ax.set_ylabel("fitted coefficient", labelpad=1)
    ax.set_title(r"coefficients of $D$")
    S.panel_label(ax, "f")

    # (g-i) fields
    comps = [("d11", r"$D_{11}$"), ("d12", r"$D_{12}$"), ("d22", r"$D_{22}$"), ("r", r"$r$")]
    bot = gridspec.GridSpec(3, 5, figure=fig, width_ratios=[1, 1, 1, 1, 0.05], left=0.135, right=0.925,
                            top=0.475, bottom=0.05, wspace=0.08, hspace=0.1)
    rows = [("reference", "reference\n" + r"$M_{\rm ref}$"),
            ("basisS", "basis"), ("network", "network")]
    ref = fld["reference"]
    vr, vd = 1.0, 1.0          # reference: common absolute scale; differences: relative to the spatial std
    for q, (c, ctitle) in enumerate(comps):
        for r_, (m, mlab) in enumerate(rows):
            ax = fig.add_subplot(bot[r_, q])
            if m == "reference":
                im0 = ax.pcolormesh(x, y, ref[c].T, cmap="RdBu_r", vmin=-vr, vmax=vr, shading="nearest", rasterized=True)
            else:
                im1 = ax.pcolormesh(x, y, ((fld[m][c] - ref[c]) / nrm[c]).T, cmap="PuOr_r", vmin=-vd, vmax=vd,
                                    shading="nearest", rasterized=True)
            ax.set_aspect("equal"); ax.set_xlim(-1.15, 2.1); ax.set_ylim(-1.15, 2.1)
            ax.set_xticks([-1, 0, 1, 2]); ax.set_yticks([-1, 0, 1, 2]); ax.minorticks_off()
            ax.tick_params(top=False, right=False, length=2.2, labelsize=S.FS_TICK - 1)
            if r_ < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$x$", labelpad=0.5)
            if q > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(r"$y$", labelpad=0.5)
                ax.text(-0.5, 0.5, mlab,
                        transform=ax.transAxes, ha="center", va="center", rotation=90,
                        fontsize=S.FS_TICK - 0.5, linespacing=1.15)
                S.panel_label(ax, "ghi"[r_], x=-0.17, y=0.97)
            if r_ == 0:
                ax.set_title(ctitle, fontsize=S.FS_TITLE)
            if m != "reference" and q in (0, 3):
                e = ferr[m][0 if q == 0 else 1]
                ax.text(0.04, 0.96, (r"$e_D=" if q == 0 else r"$e_r=") + f"{e:.2f}$", transform=ax.transAxes,
                        ha="left", va="top", fontsize=S.FS_TICK - 1.5,
                        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
    for sl, im, v, ext, lab in ((bot[0, 4], im0, vr, "neither", r"$M_{\rm ref}$"),
                                (bot[1:, 4], im1, vd, "both", r"relative error $(M-M_{\rm ref})/\sigma_{\rm ref}$")):
        cax = fig.add_subplot(sl)
        cb = fig.colorbar(im, cax=cax, ticks=[-v, -v / 2, 0, v / 2, v], extend=ext)
        cb.ax.set_yticklabels([("$-$" if t < 0 else "") + f"{abs(t):g}" for t in (-v, -v / 2, 0, v / 2, v)])
        cb.outline.set_linewidth(0.4); cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=S.FS_TICK - 1, length=2, pad=1.5)
        cb.set_label(lab, fontsize=S.FS_TICK - 1, labelpad=2)

    h = [plt.Line2D([], [], color=C_BS, marker="o", ms=3.4, lw=1.15, label=LAB_BS),
         plt.Line2D([], [], color=C_NW, lw=1.2, ls=S.STYLES["nw"]["ls"], label=LAB_NW),
         plt.Line2D([], [], color="0.6", lw=3.0, alpha=0.45, label="best approximation"),
         plt.Line2D([], [], ls="none", marker="o", ms=8, mfc="none", mec="black", mew=0.9, label="selected")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), fontsize=S.FS_LEGEND - 0.5,
               handlelength=2.0, columnspacing=1.8, labelspacing=0.3)
    S.save(fig, os.path.join(OUT, "accuracy_2d"))

FWD_PANELS = [(0, r"$C_{x,y}(t)$"), (1, r"$C_{y,x}(t)$"), (2, r"$C_{x^2\!,x}(t)$"), (3, r"$C_{y^2\!,y}(t)$")]

def fig_forward_2d(withheld=((4, r"$C_{y^4\!,x}(t)$"), (5, r"$C_{x^4\!,y}(t)$"), (9, r"$C_{\varrho,\varrho}(t)$"))):
    with h5py.File(os.path.join(EXPORT, "forward_2d.h5")) as f:
        tau = f["tau"][()]
        cur = {k: (jl(f[f"{k}/cur"]), jl(f[f"{k}/se"])) for k in ("data", "phi", "basisS", "network")}
        kde = {k: jl(f[f"{k}/kde"]) for k in ("data", "basisS", "network")}
        kx, ky = f["kde_x"][()], f["kde_y"][()]
    keys = [("phi", "phi"), ("network", "nw"), ("basisS", "bS")]
    tm = tau <= 4.0
    fig = plt.figure(figsize=(S.TEXTWIDTH, 5.5))
    outer = gridspec.GridSpec(2, 4, figure=fig, left=0.085, right=0.99, top=0.855, bottom=0.075,
                              wspace=0.38, hspace=0.5)
    panels = [(FWD_PANELS[i][0], FWD_PANELS[i][1], "fitted") for i in range(4)] + \
             [(j, t, "withheld") for j, t in withheld]
    for p, (j, title, kind) in enumerate(panels):
        sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[p // 4, p % 4], height_ratios=[2.3, 1],
                                               hspace=0.06)
        ax = fig.add_subplot(sub[0]); axr = fig.add_subplot(sub[1], sharex=ax)
        d, dse = cur["data"][0][:, j], cur["data"][1][:, j]
        arrs = [d] + [cur[k][0][:, j] for k, _ in keys]
        (sc, e) = S.scaled(*[a[tm] for a in arrs]); s = 10.0 ** e
        S.zero_line(ax); S.zero_line(axr)
        S.line(ax, tau[tm], d[tm] / s, "obs")
        band = None
        for k, sty in keys:
            m, mse = cur[k][0][:, j], cur[k][1][:, j]
            S.line(ax, tau[tm], m[tm] / s, sty)
            S.line(axr, tau[tm], (m[tm] - d[tm]) / s, sty, lw=1.0)
            if k == "basisS":
                band = 2 * np.sqrt(dse ** 2 + mse ** 2)
        axr.fill_between(tau[tm], -band[tm] / s, band[tm] / s, color="0.85", lw=0, zorder=0)
        top_ = max(np.nanmax(np.abs((cur[k][0][:, j] - d)[tm])) for k, _ in keys) / s
        _lin_strip_axis(axr, max(top_, np.nanmax(band[tm]) / s))
        ax.set_title(title + S.scale_tag(e), fontsize=S.FS_TITLE - 0.5)
        ax.set_xlim(0, 4); plt.setp(ax.get_xticklabels(), visible=False)
        axr.set_xlabel(r"lag $t$", labelpad=1)
        axr.tick_params(labelsize=S.FS_TICK - 1.5)
        if p % 4 == 0:
            ax.set_ylabel(r"$C_{mn}(t)$"); axr.set_ylabel("model $-$\ndata", fontsize=S.FS_TICK - 1, linespacing=1.0)
        S.panel_label(ax, "abcdefgh"[p])
        if p in (0, 4):
            fig.text(0.012, ax.get_position().y1 + 0.047, "Fitted correlations" if p == 0 else
                     "Correlations withheld from every calibration", fontsize=S.FS_LABEL, ha="left", va="bottom")
    # (h) joint density
    ax = fig.add_subplot(outer[1, 3])
    lev = np.max(kde["data"]) * np.array([0.12, 0.3, 0.5, 0.7, 0.9])
    ax.contour(kx, ky, kde["data"].T, levels=lev, colors=S.C_OBS, linewidths=1.3)
    for k, sty in (("network", "nw"), ("basisS", "bS")):
        st_ = S.STYLES[sty]
        ax.contour(kx, ky, kde[k].T, levels=lev, colors=st_["color"], linewidths=1.0, linestyles=[st_["ls"]])
    ax.set_xlim(-1.0, 1.6); ax.set_ylim(-1.0, 1.6); ax.set_aspect("equal")
    ax.set_xlabel(r"$x$", labelpad=1); ax.set_ylabel(r"$y$", labelpad=1)
    ax.set_title(r"$p_{\rm ss}(x,y)$", fontsize=S.FS_TITLE - 0.5)
    S.panel_label(ax, "h")
    fig.legend(handles=_model_handles(), loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.0),
               fontsize=S.FS_LEGEND - 0.5, handlelength=2.4, columnspacing=1.3)
    S.save(fig, os.path.join(OUT, "forward_2d"))

def fig_forward_all_2d():
    """Appendix: the eighteen target correlations, same protocol and curves as fig_forward_2d."""
    with h5py.File(os.path.join(EXPORT, "forward_2d.h5")) as f:
        tau = f["tau"][()]
        cur = {k: jl(f[f"{k}/cur"]) for k in ("data", "phi", "basisS", "network")}
        lp = [l.decode() if isinstance(l, bytes) else l for l in f["labels_psi"][()]]
        lf = [l.decode() if isinstance(l, bytes) else l for l in f["labels_phi"][()]]
    tex = lambda m: m.replace("^2", "^2\\!").replace("^3", "^3\\!")
    tm = tau <= 4.0
    nrow, ncol = 6, 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(S.TEXTWIDTH, 8.2), sharex=True)
    for k, ax in enumerate(axes.flat):
        j = 12 + k
        arrs = [cur[c][tm, j] for c in ("data", "phi", "basisS", "network")]
        (d, p_, b, n), e = S.scaled(*arrs)
        S.zero_line(ax)
        S.line(ax, tau[tm], p_, "phi"); S.line(ax, tau[tm], d, "obs")
        S.line(ax, tau[tm], n, "nw"); S.line(ax, tau[tm], b, "bS")
        ax.set_xlim(0, 4)
        ax.set_title(rf"$C_{{{tex(lp[j])},{lf[j]}}}(t)$" + S.scale_tag(e), fontsize=S.FS_TITLE - 0.5)
        if k // ncol == nrow - 1:
            ax.set_xlabel(r"lag $t$")
        if k % ncol == 0:
            ax.set_ylabel(r"$C_{mn}(t)$")
    fig.legend(handles=_model_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(h_pad=0.9, w_pad=1.0)
    S.save(fig, os.path.join(OUT, "forward_all_2d"))

def _spin_map_rows(fig, maps, mz, mp, nrm, eb, en, letters, top):
    """Rows of local-mobility maps: true mobility, and relative errors of the basis and the network."""
    bot = gridspec.GridSpec(4, 4, figure=fig, height_ratios=[0.06, 1, 1, 1], width_ratios=[1, 1, 1, 0.05],
                            left=0.12, right=0.92, top=top, bottom=0.05, wspace=0.12, hspace=0.12)
    fields = [r"$\lambda_\perp$", r"$\lambda_\parallel$", r"$c_\times$"]
    rows = [("truth", "true\nmobility"), ("basis", "basis"), ("network", "network")]
    for q in range(3):
        tr = maps["truth"][q]
        lo, hi = np.nanmin(tr), np.nanmax(tr)
        if np.isclose(lo, hi):
            lo, hi = lo - 0.05 * abs(lo), hi + 0.05 * abs(hi)
        sc = 10.0 ** np.floor(np.log10(hi - lo)); lo, hi = np.floor(lo / sc) * sc, np.ceil(hi / sc) * sc
        for r_, (m, lab) in enumerate(rows):
            ax = fig.add_subplot(bot[1 + r_, q])
            if m == "truth":
                im0 = ax.pcolormesh(mz, mp, tr.T, cmap="viridis", vmin=lo, vmax=hi, shading="nearest", rasterized=True)
            else:
                im1 = ax.pcolormesh(mz, mp, ((maps[m][q] - tr) / nrm[q]).T, cmap="PuOr_r", vmin=-1, vmax=1,
                                    shading="nearest", rasterized=True)
                e = (eb if m == "basis" else en)[q]
                ax.text(0.04, 0.95, rf"$e={e:.3f}$" if e < 0.01 else rf"$e={e:.2f}$", transform=ax.transAxes,
                        ha="left", va="top", fontsize=S.FS_TICK - 1.5,
                        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
            ax.set_xlim(mz[0], mz[-1]); ax.set_ylim(mp[0], mp[-1])
            ax.tick_params(top=False, right=False, length=2.2, labelsize=S.FS_TICK - 1); ax.minorticks_off()
            if r_ < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$m_z$", labelpad=0.5)
            if q > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(r"$m_\perp$", labelpad=0.5)
                ax.text(-0.42, 0.5, lab, transform=ax.transAxes, rotation=90, ha="center", va="center",
                        fontsize=S.FS_TICK - 0.5, linespacing=1.1)
                S.panel_label(ax, letters[r_], x=-0.17, y=0.97)
        hold = fig.add_subplot(bot[0, q]); hold.axis("off")
        cax = hold.inset_axes([0.1, 0.0, 0.8, 1.0])
        cb = fig.colorbar(im0, cax=cax, orientation="horizontal", ticks=np.linspace(lo, hi, 3))
        cb.ax.set_xticklabels([(f"{v:.3g}").replace("-", "$-$") for v in np.linspace(lo, hi, 3)])
        cb.ax.xaxis.set_ticks_position("top"); cb.outline.set_linewidth(0.4); cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=S.FS_TICK - 1.5, length=2, pad=1.5)
        bb = cax.get_position()
        fig.text((bb.x0 + bb.x1) / 2, bb.y1 + 0.019, fields[q], ha="center", va="bottom", fontsize=S.FS_TITLE)
    cax = fig.add_subplot(bot[2:, 3]); cb = fig.colorbar(im1, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1], extend="both")
    cb.ax.set_yticklabels(["$-$1", "$-$0.5", "0", "0.5", "1"]); cb.outline.set_linewidth(0.4); cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=S.FS_TICK - 1, length=2, pad=1.5)
    cb.set_label(r"relative error $(M-M_{\rm true})/\|M_{\rm true}\|$", fontsize=S.FS_TICK - 1.5, labelpad=2)

SPIN_LIBS = ["targets", "q", "q + targets"]

LIB_STY = {"targets": dict(color="#E69F00", marker="s"), "q": dict(color="#56B4E9", marker="D"),
           "q + targets": dict(color=C_BS, marker="o")}

LIB_LAB = {"targets": r"$\psi$: targets", "q": r"$\psi=q$", "q + targets": r"$\psi=q$ and targets"}

def fig_spin_residuals_final():
    with h5py.File(os.path.join(EXPORT, "spin_residuals.h5")) as f:
        taus = f["taus"][()]
        labels = strs(f["labels"])
        ref = f["ref"][()]; p_true = f["pred_true"][()]; p_nn = f["pred_nn"][()]
        p_fb = f["pred_fb"][()] if "pred_fb" in f else None
    fam = lambda l: "_".join(l.split(" -> ")[0].split("_")[:2])
    fams = list(dict.fromkeys(fam(l) for l in labels))
    sel = []
    for fm in fams:
        cols = [i for i, l in enumerate(labels) if fam(l) == fm]
        rms = [np.sqrt(np.mean(ref[c] ** 2)) for c in cols]
        sel.append(cols[int(np.argmax(rms))])
    nrow, ncol = 3, 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(S.TEXTWIDTH, 5.7), sharex=True)
    for k, ax in enumerate(axes.flat):
        if k >= len(sel):
            ax.axis("off")
            continue
        c = sel[k]
        S.zero_line(ax)
        S.line(ax, taus, p_true[c], "true")
        S.line(ax, taus, ref[c], "obs")
        S.line(ax, taus, p_nn[c], "nw")
        if p_fb is not None:
            S.line(ax, taus, p_fb[c], "bS")
        ax.set_title(MF.spin_channel_title(labels[c]), fontsize=S.FS_TITLE - 0.5)
        ax.set_xlim(taus[0], taus[-1]); ax.set_xticks([0.3, 0.5, 0.7])
        if k // ncol == nrow - 1 or k + ncol >= len(sel):
            ax.tick_params(labelbottom=True); ax.set_xlabel(r"lag $t$")
        if k % ncol == 0:
            ax.set_ylabel(r"$\mathcal{A}_{ac;dr}(t)$")
        S.panel_label(ax, S.letters(len(sel))[k])
    hs = [S.handle("obs", "data target"), S.handle("nw", LAB_NW)] + ([S.handle("bS", LAB_BS)] if p_fb is not None else [])
    axes.flat[-1].legend(handles=hs + [S.handle("true", "true mobility")],
                         loc="center", handlelength=3.0, labelspacing=0.8)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    S.save(fig, os.path.join(OUT, "spin_residuals_final"))

def fig_calib_spin_gen():
    with h5py.File(os.path.join(EXPORT, "calib_spin.h5")) as f:
        bw, ar, cr = f["bandwidth"][()], f["a_rel"][()], f["c_rel"][()]
        tau = f["perlag/tau"][()]; win = f["fit_window"][()]
        eta = {L: f[f"perlag/{L}"][()] for L in SPIN_LIBS}; eta_st = {L: float(f[f"stacked/{L}"][()]) for L in SPIN_LIBS}
        fields = strs(f["coef/fields"]); ct = f["coef/true"][()]
        coef = {L: (f[f"coef/{L}/c"][()], f[f"coef/{L}/se"][()]) for L in SPIN_LIBS}
        path = {L: {k: f[f"paths/{L}/{k}"][()] for k in ("nfields", "etaB", "mineig", "selected")} for L in SPIN_LIBS}
    fig = plt.figure(figsize=(S.TEXTWIDTH, 2.45))
    gs = gridspec.GridSpec(1, 4, figure=fig, left=0.05, right=0.995, top=0.74, bottom=0.2, wspace=0.5)
    # (a) mean mobility
    ax = fig.add_subplot(gs[0, 0])
    ax.axhline(1.0, color="0.5", lw=0.6, ls=(0, (3, 2)))
    ax.plot(bw, ar, color="0.15", marker="o", lw=1.0, ms=3.2, label=r"in-plane $a$")
    ax.plot(bw, cr, color="0.55", marker="s", lw=1.0, ms=3.2, label=r"axial $c$")
    ax.set_xlabel(r"bandwidth $/\,\Delta t$"); ax.set_ylabel(r"estimate $/\,\mathbb{E}_p[M]$", labelpad=1)
    ax.set_ylim(0.88, 1.01); ax.set_title(r"mean mobility $\Phi$")
    ax.legend(loc="lower left", fontsize=S.FS_LEGEND - 1.5, handlelength=1.5)
    S.panel_label(ax, "a")
    # (b) identifiability and admissibility of the subsets along each elimination path (open: indefinite diffusion)
    ax = fig.add_subplot(gs[0, 1])
    ax.axhline(1.0, color="0.5", lw=0.6, ls=(0, (3, 2)))
    for L in SPIN_LIBS:
        st = LIB_STY[L]; d = path[L]; o = np.argsort(d["nfields"])
        nf, e, ok = d["nfields"][o], d["etaB"][o], d["mineig"][o] >= 0
        ax.semilogy(nf, e, color=st["color"], lw=1.0, zorder=5)
        ax.plot(nf[ok], e[ok], ls="none", marker=st["marker"], color=st["color"], ms=2.8, zorder=6)
        ax.plot(nf[~ok], e[~ok], ls="none", marker=st["marker"], mfc="white", mec=st["color"], mew=0.8, ms=2.8, zorder=6)
        j = int(d["selected"]) - 1
        ax.plot([d["nfields"][j]], [d["etaB"][j]], marker="o", ms=7.5, mfc="none", mec="black", mew=0.8, ls="none", zorder=8)
    ax.set_xlim(0.3, 19.7); ax.set_xticks([1, 5, 10, 15, 19]); ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylim(1e-4, 300); ax.set_xlabel("fields", labelpad=1); ax.set_ylabel(r"$\eta_B$ (all fitted lags)", labelpad=1)
    ax.set_title("candidate subsets")
    ax.legend(handles=[plt.Line2D([], [], ls="none", marker="s", color="0.3", ms=3, label=r"$\widehat{\bm D}\succeq0$"),
                       plt.Line2D([], [], ls="none", marker="s", mfc="white", mec="0.3", mew=0.8, ms=3,
                                  label=r"indefinite $\widehat{\bm D}$"),
                       plt.Line2D([], [], ls="none", marker="o", ms=6, mfc="none", mec="black", mew=0.8, label="selected")],
              loc="lower right", fontsize=S.FS_LEGEND - 1.8, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.2)
    S.panel_label(ax, "b")
    # (c) identifiability of the reported set, per lag
    ax = fig.add_subplot(gs[0, 2])
    ax.axvspan(win[0], win[1], color="0.92", zorder=0, lw=0)
    ax.axhline(1.0, color="0.5", lw=0.6, ls=(0, (3, 2)))
    for L in SPIN_LIBS:
        st = LIB_STY[L]; e = np.where(np.isfinite(eta[L]), eta[L], np.nan)
        ax.semilogy(tau, e, color=st["color"], marker=st["marker"], ms=1.8, lw=1.0)
        ax.plot([win[0], win[1]], [eta_st[L]] * 2, color=st["color"], lw=1.0, ls=(0, (3, 1.5)))
    ax.set_xlim(0, tau[-1] + 0.02); ax.set_ylim(1e-4, 300)
    ax.set_xlabel(r"lag $t$"); ax.set_ylabel(r"$\eta_B$", labelpad=1); ax.set_title("selected basis")
    ax.legend(handles=[plt.Line2D([], [], color="0.3", lw=1.0, label="single lag"),
                       plt.Line2D([], [], color="0.3", lw=1.0, ls=(0, (3, 1.5)), label="all fitted lags")],
              loc="lower right", fontsize=S.FS_LEGEND - 1.8, handlelength=1.6, framealpha=0.9, frameon=True, edgecolor="none")
    S.panel_label(ax, "c")
    # (d) coefficients of the reported set (fields with a nonzero true coefficient)
    ax = fig.add_subplot(gs[0, 3])
    ks = [i for i in range(len(ct)) if ct[i] != 0]
    lab = {"I": r"$\bm{I}$", "rho I": r"$\varrho\bm{I}$", "[m]x": r"$[\bm{m}]_{\!\times}$", "m m^T": r"$\bm{m}\bm{m}^{\!T}$"}
    for k, L in enumerate(SPIN_LIBS):
        c, se = coef[L]; st = LIB_STY[L]; x = np.arange(len(ks)) + (k - 1) * 0.24
        ax.semilogy(x, np.abs(c[ks] / ct[ks] - 1), ls="none", marker=st["marker"], color=st["color"], ms=3.3, zorder=5)
        ax.semilogy(x, np.abs(se[ks] / ct[ks]), ls="none", marker=st["marker"], mfc="white", mec=st["color"], mew=0.9,
                    ms=3.3, zorder=4)
        ax.vlines(x, np.abs(c[ks] / ct[ks] - 1), np.abs(se[ks] / ct[ks]), color=st["color"], lw=0.5, alpha=0.6, zorder=3)
    ax.set_ylim(1e-5, 100)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([lab.get(fields[i], fields[i]) for i in ks], fontsize=S.FS_TICK - 2)
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set_xlim(-0.5, len(ks) - 0.5); ax.set_ylabel(r"relative to $|c|$", labelpad=1); ax.set_title("coefficients")
    ax.legend(handles=[plt.Line2D([], [], ls="none", marker="o", color="0.3", ms=3.3, label="error"),
                       plt.Line2D([], [], ls="none", marker="o", mfc="white", mec="0.3", mew=0.9, ms=3.3, label="standard error")],
              loc="upper right", fontsize=S.FS_LEGEND - 1.8, handletextpad=0.2, borderaxespad=0.3)
    S.panel_label(ax, "d")
    h = [plt.Line2D([], [], color=LIB_STY[L]["color"], marker=LIB_STY[L]["marker"], ms=3.4, lw=1.1, label=LIB_LAB[L])
         for L in SPIN_LIBS]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), fontsize=S.FS_LEGEND - 0.5,
               columnspacing=2.0, title="future-time library", title_fontsize=S.FS_LEGEND - 0.5)
    S.save(fig, os.path.join(OUT, "calib_spin"))

def fig_spin_accuracy_gen():
    with h5py.File(os.path.join(EXPORT, "spin_accuracy.h5")) as f:
        g = lambda k: f[k][()]
        P = {}
        for L in SPIN_LIBS:      # paths are stored from the full library down; order them by the number of fields
            nf = g(f"{L}/nfields"); o = np.argsort(nf)
            P[L] = dict(nf=nf[o], cv=g(f"{L}/cv_rel")[o], me=jl(f[f"{L}/map_err"])[:, o], fw=jl(f[f"{L}/fwd"])[:, o])
        rp = dict(nf=int(g("reported/nfields")), me=g("reported/map_err"), fw=g("reported/fwd"))
        phme, phfw = g("phi/map_err"), g("phi/fwd")
        men, fwt, fwn = g("map_err_network"), g("fwd_true"), g("fwd_network")
        mz, mp = g("mz"), g("mp"); sup = jl(f["support"]).astype(bool)
        maps = {m: [np.where(sup, jl(f[f"maps/{m}/{r}"]), np.nan) for r in (1, 2, 3)] for m in ("truth", "basis", "network")}
        nrm = g("norm"); eb, en = g("err_basis"), g("err_network")
    fig = plt.figure(figsize=(S.TEXTWIDTH, 8.3))
    top = gridspec.GridSpec(2, 4, figure=fig, left=0.075, right=0.99, top=0.925, bottom=0.565, wspace=0.5, hspace=0.62)
    star = dict(marker="*", ms=9, color="black", zorder=9, ls="none")
    def xaxis(ax):
        ax.set_xlim(-0.6, 19.6); ax.set_xticks([0, 5, 10, 15]); ax.set_xticklabels([r"$\Phi$", "5", "10", "15"])
        ax.tick_params(axis="x", which="minor", bottom=False, top=False); ax.set_xlabel("fields", labelpad=1)
    ax = fig.add_subplot(top[0, 0])
    for L in SPIN_LIBS:
        st = LIB_STY[L]; d = P[L]
        ax.plot(d["nf"], d["cv"], color=st["color"], marker=st["marker"], ms=2.6, lw=1.1, zorder=6)
    ax.set_yscale("log"); xaxis(ax)
    ax.set_ylabel("residual / minimum"); ax.set_title("held-out residual")
    S.panel_label(ax, "a")
    for k, (r, title, lab) in enumerate(((0, r"$\lambda_\perp$", "b"), (1, r"$\lambda_\parallel$", "c"),
                                         (2, r"precession $c_\times$", "d"))):
        ax = fig.add_subplot(top[0, 1 + k])
        ax.axhline(men[r], color=C_NW, lw=1.2, ls=S.STYLES["nw"]["ls"], zorder=3)
        for L in SPIN_LIBS:
            st = LIB_STY[L]; d = P[L]
            x = np.concatenate([[0], d["nf"]]); y = np.concatenate([[phme[r]], d["me"][r]])
            ax.plot(x, y, color=st["color"], marker=st["marker"], ms=2.6, lw=1.1, zorder=6, clip_on=False)
        ax.plot([rp["nf"]], [rp["me"][r]], **star)
        ax.set_yscale("log"); xaxis(ax)
        if k == 0:
            ax.set_ylabel(r"relative $L^2(p)$ error")
        ax.set_title(title)
        S.panel_label(ax, lab)
    for k, (gi, title, lab) in enumerate(((0, "fitted correlations", "e"), (1, r"$\varrho_i$ (withheld)", "f"),
                                          (2, r"$\bm{m}_i\!\cdot\!\bm{m}_{i+1}$ (withheld)", "g"))):
        ax = fig.add_subplot(top[1, k])
        ax.axhline(fwt[gi], color="0.35", lw=0.9, ls=(0, (1, 1.3)), zorder=2)
        ax.axhline(fwn[gi], color=C_NW, lw=1.2, ls=S.STYLES["nw"]["ls"], zorder=4)
        for L in SPIN_LIBS:
            st = LIB_STY[L]; d = P[L]
            x = np.concatenate([[0], d["nf"]]); y = np.concatenate([[phfw[gi]], d["fw"][gi]])
            ok = np.isfinite(y)
            ax.plot(x[ok], y[ok], color=st["color"], marker=st["marker"], ms=2.6, lw=1.1, zorder=6)
        ax.plot([rp["nf"]], [rp["fw"][gi]], **star)
        xaxis(ax)
        if k == 0:
            ax.set_ylabel("correlation RMSE")
        ax.set_title(title, fontsize=S.FS_TITLE - (1 if gi == 2 else 0))
        S.panel_label(ax, lab, x=-0.06)
    ax = fig.add_subplot(top[1, 3]); ax.axis("off")
    h = [plt.Line2D([], [], color=LIB_STY[L]["color"], marker=LIB_STY[L]["marker"], ms=3.4, lw=1.15, label=LIB_LAB[L])
         for L in SPIN_LIBS]
    h += [plt.Line2D([], [], color=C_NW, lw=1.2, ls=S.STYLES["nw"]["ls"], label=LAB_NW),
          plt.Line2D([], [], color="0.35", lw=0.9, ls=(0, (1, 1.3)), label=r"$M_{\rm true}$, same score"),
          plt.Line2D([], [], ls="none", marker="*", ms=9, color="black", label="fixed-basis calibration")]
    ax.legend(handles=h, loc="center", fontsize=S.FS_LEGEND - 1, handlelength=2.0, labelspacing=0.45, borderaxespad=0.0)
    _spin_map_rows(fig, maps, mz, mp, nrm, eb, en, "hij", top=0.445)
    S.save(fig, os.path.join(OUT, "spin_accuracy"))

def _lin_strip_axis(axr, top):
    """Linear, symmetric model-minus-data axis that contains every curve."""
    axr.set_ylim(-1.22 * top, 1.22 * top)
    axr.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, steps=[1, 2, 2.5, 5, 10]))
    axr.yaxis.set_minor_locator(plt.NullLocator())

def _strip(axr, x, d, dse, models, sel):
    """Model minus data on a linear axis, with the two-sigma sampling band in gray."""
    S.zero_line(axr)
    band = None
    for m, mse, sty in models:
        S.line(axr, x[sel], (m - d)[sel], sty, lw=1.0)
        if sty == "bS":
            band = 2 * np.sqrt(dse ** 2 + mse ** 2)
    axr.fill_between(x[sel], -band[sel], band[sel], color="0.85", lw=0, zorder=0)
    top_ = max(np.nanmax(np.abs((m - d)[sel])) for m, _, _ in models)
    _lin_strip_axis(axr, max(top_, np.nanmax(band[sel])))
    axr.tick_params(labelsize=S.FS_TICK - 1.5)

def fig_spin_forward2():
    with h5py.File(os.path.join(EXPORT, "spin_forward2.h5")) as f:
        t = f["t"][()]
        have = [k for k in ("phi", "basis", "network") if k in f]
        Q = ("ss_x", "nn_x", "ss_z", "nn_z", "rho", "bond", "mz2", "Mz")
        cur = {k: {q: (f[f"{k}/{q}"][()], f[f"{k}/{q}_se"][()]) for q in Q} for k in ["data"] + have}
    keys = [(k, {"phi": "phi", "basis": "bS", "network": "nw"}[k]) for k in ("phi", "network", "basis") if k in have]
    fig = plt.figure(figsize=(S.TEXTWIDTH, 5.5))
    outer = gridspec.GridSpec(2, 4, figure=fig, left=0.085, right=0.99, top=0.855, bottom=0.075, wspace=0.38, hspace=0.5)
    panels = [("ss_x", r"$m_x$, same site", 10), ("nn_x", r"$m_x$, neighbors", 10), ("ss_z", r"$m_z$, same site", 300),
              ("nn_z", r"$m_z$, neighbors", 300), ("rho", r"amplitude $\varrho_i$$^\ast$", 10),
              ("bond", r"bond $\bm m_i\!\cdot\!\bm m_{i+1}$$^\ast$", 10), ("mz2", r"$m_{i,z}^2$$^\ast$", 20),
              ("Mz", r"total $M_z$", 400)]
    for p, (q, title, tmax) in enumerate(panels):
        sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[p // 4, p % 4], height_ratios=[2.3, 1], hspace=0.06)
        ax = fig.add_subplot(sub[0]); axr = fig.add_subplot(sub[1], sharex=ax)
        tm = t <= tmax
        d, dse = cur["data"][q]
        S.zero_line(ax)
        S.line(ax, t[tm], d[tm], "obs")
        for k, sty in keys:
            S.line(ax, t[tm], cur[k][q][0][tm], sty)
        _strip(axr, t, d, dse, [(cur[k][q][0], cur[k][q][1], sty) for k, sty in keys], tm)
        ax.set_title(title, fontsize=S.FS_TITLE - 0.5); ax.set_xlim(0, tmax)
        plt.setp(ax.get_xticklabels(), visible=False)
        axr.set_xlabel(r"lag $t$", labelpad=1)
        if p % 4 == 0:
            ax.set_ylabel(r"$C_{fg}(t)/(\sigma_{f,\rm data}\sigma_{g,\rm data})$"); axr.set_ylabel("model $-$\ndata", fontsize=S.FS_TICK - 1, linespacing=1.0)
        S.panel_label(ax, "abcdefgh"[p])
        if p in (0, 4):
            fig.text(0.012, ax.get_position().y1 + 0.047, "Fitted correlations" if p == 0 else
                     r"Further correlations ($^\ast$ withheld from every calibration)", fontsize=S.FS_LABEL,
                     ha="left", va="bottom")
    fig.legend(handles=_model_handles(), loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.0),
               fontsize=S.FS_LEGEND - 0.5, handlelength=2.4, columnspacing=1.3)
    S.save(fig, os.path.join(OUT, "spin_forward2"))

C_FBI = "#882255"

DT_STY = {"fb": dict(color=C_FBI, marker="s", ms=4.0, lw=1.6, ls="-", mfc=C_FBI, zorder=6,
                     label="fixed basis, analytic score, integrated identity"),
          "raw": dict(color="#D55E00", marker="^", ms=4.3, lw=1.1, ls="-", mfc="#D55E00", zorder=4,
                      label="Kramers--Moyal, conventional"),
          "centered": dict(color="#E69F00", marker="v", ms=4.3, lw=1.1, ls=(0, (3.5, 1.5)), mfc="white", zorder=4,
                           label="Kramers--Moyal, drift-centered"),
          "extrapolated": dict(color="#56B4E9", marker="D", ms=3.4, lw=1.1, ls=(0, (5, 1.2, 1.2, 1.2)), mfc="white",
                               zorder=4, label=r"Kramers--Moyal, extrapolated to $\Delta t\to0$")}
DT_STY["fbn"] = dict(color="#117733", marker="o", ms=4.0, lw=1.6, ls="-", mfc="white", zorder=7,
                     label="fixed basis, integrated identity")
DT_STY["nn"] = dict(color="#0072B2", marker="h", ms=4.4, lw=1.6, ls=(0, (4.5, 1.6)), mfc="#0072B2", zorder=7,
                    label="neural mobility, conditional-score identity")

KM_ONLY_FBN = os.environ.get("KM_ONLY_FBN", "1") == "1"      # drop the analytic-score fixed-basis curve

KM_VARIANTS = tuple(os.environ.get("KM_PLOT", "centered").split(","))

FBN = "fb/iscore/integrated"

REF_STY = dict(color="0.3", lw=0.9, ls=(0, (1, 1.4)), zorder=2)

ALT_STY = dict(marker="*", ms=8.5, mfc="#117733", mec="#117733", mew=0.6, zorder=8)

def _dt_curve(ax, dt, y, sty, ymax):
    """Log-log curve; diverged (inf) or off-scale values are drawn on the top edge as open triangles, missing (NaN)
    values are left out."""
    y = np.asarray(y, float)
    have = ~np.isnan(y)
    dt, y = np.asarray(dt)[have], y[have]
    if y.size == 0:
        return
    bad = ~np.isfinite(y) | (y > ymax)
    yc = np.where(bad, ymax, y)
    good = ~bad
    st = dict(sty); st.pop("label", None)
    ax.loglog(dt, yc, **{**st, "marker": None})
    ax.plot(dt[good], yc[good], ls="none", marker=sty["marker"], ms=sty["ms"], mfc=sty["mfc"], mec=sty["color"],
            mew=0.9, zorder=sty["zorder"] + 0.5)
    if bad.any():
        ax.plot(dt[bad], yc[bad], ls="none", marker="^", ms=5.5, mfc="white", mec=sty["color"], mew=1.0,
                zorder=sty["zorder"] + 0.5, clip_on=False)

def _dt_axis(ax, dt, labels, show_x):
    """Ticks at every sampling interval; empty strings in labels leave a tick unlabeled."""
    ax.set_xticks(dt); ax.set_xticklabels(labels, fontsize=S.FS_TICK - 1.5)
    ax.xaxis.set_minor_locator(plt.NullLocator()); ax.set_xlim(dt[0] / 1.35, dt[-1] * 1.35)
    if show_x:
        ax.set_xlabel(r"sampling interval $\Delta t$")

def _dt_legend(fig, y=1.0, network=False, neural=False, alt=False):
    fbk = ("fbn",) if (network and KM_ONLY_FBN) else (("fb", "fbn") if network else ("fb",))
    h = [plt.Line2D([], [], **DT_STY[k]) for k in fbk + (("nn",) if neural else ()) + KM_VARIANTS]
    if alt:
        h.insert(1, plt.Line2D([], [], ls="none", **ALT_STY, label=r"fixed basis, $\varrho_i$ and $\bar{\bm m}$ observables"))
    h += [plt.Line2D([], [], **REF_STY, label="exact drift and diffusion"),
          plt.matplotlib.patches.Patch(color="0.87", label="sampling level")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, y), fontsize=S.FS_LEGEND - 0.6,
               columnspacing=1.3, handlelength=2.8, frameon=False)

def _dt_panels(fig):
    gs = gridspec.GridSpec(2, 4, left=0.075, right=0.99, top=0.84, bottom=0.095, wspace=0.44, hspace=0.45)
    return [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(4)]

def _dt_labels(dt, shown):
    return [f"{v:g}" if any(np.isclose(v, w) for w in shown) else "" for v in dt]

def fig_km_2d():
    """Sec. 3.2: fixed-basis calibration (shared energy score, integrated identity) against Kramers-Moyal versus Δt."""
    with h5py.File(os.path.join(EXPORT, "km_2d.h5")) as f:
        dt = f["dt"][()]; floor = f["floor"][()]; floorL1 = f["floorL1"][()]; floorMom = f["floorMom"][()]
        fig = plt.figure(figsize=(S.TEXTWIDTH, 4.6)); axes = _dt_panels(fig)
        fb = "fb/implicit/integrated"; network = FBN in f; neural = "nn/eD" in f
        # (quantity, forward group, title, y-limits, y-label)
        specs = [("eD", None, r"diffusion $\bm D$", (5e-3, 3), "relative field error"),
                 ("eF", None, r"drift $\bm F$", (5e-3, 3), None),
                 ("L1", None, "stationary density", (8e-3, 0.7), r"$L^1$ distance"),
                 ("mom", None, r"stationary moments", (1.5e-3, 1.0), "moment RMSE"),
                 ("fwd", 0, "target correlations", (1.5e-3, 0.3), "correlation RMSE"),
                 ("fwd", 1, r"quadratic correlations$^\ast$", (1.5e-3, 0.3), None),
                 ("fwd", 2, r"quartic correlations$^\ast$", (1.5e-3, 0.3), None),
                 ("fwd", 3, r"$C_{\varrho,\varrho}(t)^\ast$", (1.5e-3, 3.0), None)]
        for j, (ax, (key, g, title, yl, ylab)) in enumerate(zip(axes, specs)):
            get = (lambda name: jl(f[name])[g]) if key == "fwd" else (lambda name: jl(f[name]))
            if key in ("fwd", "L1", "mom"):
                ax.axhspan(yl[0], {"L1": floorL1, "mom": floorMom}.get(key, floor[g] if g is not None else None),
                           color="0.87", lw=0, zorder=0)
                ax.axhline(get(f"ref/true/{key}"), **REF_STY)
            for v in KM_VARIANTS:
                _dt_curve(ax, dt, get(f"km/{v}/{key}"), DT_STY[v], yl[1])
            if not (network and KM_ONLY_FBN):
                _dt_curve(ax, dt, get(f"{fb}/{key}"), DT_STY["fb"], yl[1])
            if network:
                _dt_curve(ax, dt, get(f"{FBN}/{key}"), DT_STY["fbn"], yl[1])
            if neural:
                _dt_curve(ax, dt, get(f"nn/{key}"), DT_STY["nn"], yl[1])
            ax.set_ylim(*yl); ax.set_title(title, fontsize=S.FS_TITLE - 1)
            if ylab:
                ax.set_ylabel(ylab, labelpad=1)
            _dt_axis(ax, dt, _dt_labels(dt, (0.01, 0.05, 0.2, 0.5)), True)
            S.panel_label(ax, "abcdefgh"[j])
    _dt_legend(fig, network=network, neural=neural)
    S.save(fig, os.path.join(OUT, "km_2d"))

def fig_km_spin():
    """Sec. 3.3: fixed-basis calibration (shared energy score, integrated identity) against Kramers-Moyal versus Δt."""
    with h5py.File(os.path.join(EXPORT, "km_spin.h5")) as f:
        dt = f["dt"][()]; fk = strs(f["fkeys"]); dk = strs(f["dkeys"]); floor = f["floor"][()]
        floorDens = f["floorDens"][()]
        fig = plt.figure(figsize=(S.TEXTWIDTH, 4.6)); axes = _dt_panels(fig)
        fb = "fb/implicit/integrated"; network = FBN in f; neural = "nn/eperp" in f
        has_alt = network and f"{FBN}/alt" in f and bool(np.any(f[f"{FBN}/alt"][()]))
        inplane = os.environ.get("SPIN_KM_PANELS", "inplane") == "inplane"
        targets = [fk.index(k) for k in (("ss_x", "nn_x") if inplane else ("ss_x", "nn_x", "ss_z", "nn_z"))]
        def sel(a, key, grp="fwd"):
            a = np.asarray(a, float)
            if key == "targets":
                return a[targets].mean(axis=0)
            if grp == "dens":
                return a[dk.index(key)]
            return a[fk.index(key)]
        specs = [("eperp", None, r"transverse $\lambda_\perp$", (3e-4, 30), "relative field error"),
                 ("epar", None, r"longitudinal $\lambda_\parallel$", (1e-3, 30), None),
                 ("eF", None, r"drift $\bm F$", (3e-4, 3), None),
                 ("zp", "dens", r"one-site density", (3e-3, 3), r"$L^1$ distance"),
                 ("targets", "fwd", "in-plane targets" if inplane else "target correlations",
                  (2e-4, 3.0) if inplane else (1.5e-3, 3.0), "correlation RMSE"),
                 ("rho", "fwd", r"$C_{\varrho,\varrho}(t)^\ast$", (2e-4, 5), None),
                 ("bond", "fwd", r"$C_{e,e}(t)^\ast$", (2e-4, 5), None),
                 ("mz2", "fwd", r"$C_{m_z^2,m_z^2}(t)^\ast$", (2e-4, 5), None)]
        for j, (ax, (key, grp, title, yl, ylab)) in enumerate(zip(axes, specs)):
            if grp is None:
                get = lambda name: jl(f[name])
            else:
                get = lambda name: sel(jl(f[name]), key, grp)
                ax.axhspan(yl[0], sel(floor if grp == "fwd" else floorDens, key, grp), color="0.87", lw=0, zorder=0)
                ax.axhline(get(f"ref/true/{grp}"), **REF_STY)
            for v in KM_VARIANTS:
                _dt_curve(ax, dt, get(f"km/{v}/{key if grp is None else grp}"), DT_STY[v], yl[1])
            if not (network and KM_ONLY_FBN):
                _dt_curve(ax, dt, get(f"{fb}/{key if grp is None else grp}"), DT_STY["fb"], yl[1])
            if network:
                _dt_curve(ax, dt, get(f"{FBN}/{key if grp is None else grp}"), DT_STY["fbn"], yl[1])
                if f"{FBN}/alt" in f:                   # intervals calibrated on the spin-length and collective equations
                    alt = np.asarray(f[f"{FBN}/alt"][()], bool); ya = np.asarray(get(f"{FBN}/{key if grp is None else grp}"), float)
                    ok = alt & np.isfinite(ya) & (ya <= yl[1])
                    ax.plot(dt[ok], ya[ok], ls="none", **ALT_STY)
            if neural:
                _dt_curve(ax, dt, get(f"nn/{key if grp is None else grp}"), DT_STY["nn"], yl[1])
            ax.set_ylim(*yl); ax.set_title(title, fontsize=S.FS_TITLE - 1)
            if ylab:
                ax.set_ylabel(ylab, labelpad=1)
            _dt_axis(ax, dt, _dt_labels(dt, (dt[0], dt[2], dt[4])), True)
            S.panel_label(ax, "abcdefgh"[j])
    _dt_legend(fig, network=network, neural=neural, alt=has_alt)
    S.save(fig, os.path.join(OUT, "km_spin"))

FIGURES = {
    "calib_2d": fig_calib_2d,
    "accuracy_2d": fig_accuracy_2d,
    "forward_2d": fig_forward_2d,
    "forward_all_2d": fig_forward_all_2d,
    "km_2d": fig_km_2d,
    "calib_spin_gen": fig_calib_spin_gen,
    "spin_accuracy_gen": fig_spin_accuracy_gen,
    "spin_forward2": fig_spin_forward2,
    "spin_residuals_final": fig_spin_residuals_final,
    "km_spin": fig_km_spin,
}

if __name__ == "__main__":
    for name in (sys.argv[3:] or list(FIGURES)):
        FIGURES[name]()
