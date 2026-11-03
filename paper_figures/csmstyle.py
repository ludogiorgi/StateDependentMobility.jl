"""Shared publication style for the conditional-score manuscript figures.

All figures are drawn at their final printed size (two-column article,
\\textwidth = 7.14 in, \\columnwidth = 3.445 in) so that the font sizes
below are the sizes that appear in print.  Text is typeset by LaTeX with
Latin Modern fonts to match the manuscript body.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

TEXTWIDTH = 7.0          # in; slightly below \textwidth so no rescaling is needed
COLUMNWIDTH = 3.4

FS_TICK = 8.5
FS_LABEL = 9.5
FS_TITLE = 9.5
FS_LEGEND = 9.0
FS_PANEL = 10.0

# Okabe--Ito colour-blind-safe palette; every model keeps one colour and one
# dash pattern in every figure.
C_OBS = "#000000"
C_NN = "#0072B2"
C_PHI = "#D55E00"
C_PHYS = "#009E73"
C_TRUE = "#7A7A7A"

LW = 1.35
STYLES = {
    "obs":  dict(color=C_OBS, lw=LW + 0.15, ls="-", zorder=4),
    "nn":   dict(color=C_NN, lw=LW, ls=(0, (4.2, 1.6)), zorder=5),
    "phi":  dict(color=C_PHI, lw=LW, ls=(0, (1.1, 1.3)), zorder=3),
    "phys": dict(color=C_PHYS, lw=LW, ls=(0, (5.0, 1.4, 1.2, 1.4)), zorder=4),
    "true": dict(color=C_TRUE, lw=LW, ls=(0, (1.0, 1.2)), zorder=2),
}


def setup():
    mpl.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": (r"\usepackage[T1]{fontenc}\usepackage{lmodern}"
                                r"\usepackage{amsmath,amssymb,bm}"),
        "font.family": "serif",
        "font.size": FS_LABEL,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_TITLE,
        "axes.titlepad": 4.0,
        "axes.labelpad": 2.5,
        "axes.linewidth": 0.6,
        "axes.ymargin": 0.1,          # headroom so that thick curves are not cut by the frame
        "axes.edgecolor": "#222222",
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 2.5,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "legend.fontsize": FS_LEGEND,
        "legend.frameon": False,
        "legend.handlelength": 2.6,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.6,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "butt",
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "image.interpolation": "nearest",
        "axes.formatter.use_mathtext": False,
        "axes.formatter.limits": (-3, 4),
    })


def line(ax, x, y, key, **kw):
    style = dict(STYLES[key])
    style.update(kw)
    return ax.plot(x, y, **style)[0]


def handle(key, label):
    s = STYLES[key]
    return Line2D([], [], color=s["color"], lw=s["lw"], ls=s["ls"], label=label)


def zero_line(ax, **kw):
    ax.axhline(0.0, color="#9a9a9a", lw=0.5, ls="-", zorder=0, **kw)


def panel_label(ax, text, x=-0.02, y=1.02, ha="right", va="bottom", **kw):
    ax.text(x, y, rf"\textbf{{({text})}}", transform=ax.transAxes,
            fontsize=FS_PANEL, ha=ha, va=va, **kw)


def letters(n, start=0):
    return [chr(ord("a") + start + i) for i in range(n)]


def sci_axis(ax, axis="y"):
    """Scientific offset with a LaTeX-typeset multiplier."""
    fmt = mpl.ticker.ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-2, 3))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
    off = ax.yaxis.get_offset_text() if axis == "y" else ax.xaxis.get_offset_text()
    off.set_fontsize(FS_TICK)


def save(fig, path_stem):
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=300)
    plt.close(fig)
    print("saved", path_stem)


def scaled(*arrays):
    """Return arrays divided by a common power of ten and the exponent."""
    m = max(np.nanmax(np.abs(a)) for a in arrays)
    e = int(np.floor(np.log10(m))) if m > 0 else 0
    if -1 <= e <= 1:
        e = 0
    return [a / 10.0 ** e for a in arrays], e


def scale_tag(e):
    return "" if e == 0 else rf"\;\;$(\times10^{{{e}}})$"
