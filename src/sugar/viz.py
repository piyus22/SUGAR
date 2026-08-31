"""House chart style.

Palette and mark specs follow a validated categorical system: the three
categorical slots used here clear the all-pairs colour-vision-deficiency and
normal-vision separation gates on this surface. Slot 3 (aqua) sits below 3:1
contrast, so every series in this module is also direct-labelled -- identity is
never carried by colour alone.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Categorical slots, fixed order, never cycled.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SERIES = [BLUE, ORANGE, AQUA]

# Status colours -- reserved, never reused as a series.
GOOD, WARNING, CRITICAL = "#0ca30c", "#fab219", "#d03b3b"

# Chrome & ink
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Sequential blue ramp (light -> dark)
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#256abf", "#184f95", "#0d366b"]


def use_house_style() -> None:
    """Apply the house rcParams. Call once per figure script."""
    mpl.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "600",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "axes.labelsize": 10,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK_SECONDARY,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "lines.solid_capstyle": "round",
    })


def title(ax, headline: str, sub: str | None = None) -> None:
    """Left-aligned headline with an optional multi-line subtitle beneath it.

    Both are drawn as offset annotations rather than an axes title, so the
    headline is pushed up by exactly the height of the subtitle and the two can
    never overlap however many lines the subtitle runs to.
    """
    LINE_PT = 13.0      # leading for the 9.5pt subtitle
    GAP_PT = 9.0        # gap between subtitle top and headline baseline

    if sub:
        n_lines = sub.count("\n") + 1
        ax.annotate(sub, xy=(0, 1), xytext=(0, 8), xycoords="axes fraction",
                    textcoords="offset points", ha="left", va="bottom",
                    fontsize=9.5, color=INK_SECONDARY, linespacing=1.45)
        head_dy = 8 + n_lines * LINE_PT + GAP_PT
    else:
        head_dy = 10

    ax.annotate(headline, xy=(0, 1), xytext=(0, head_dy), xycoords="axes fraction",
                textcoords="offset points", ha="left", va="bottom",
                fontsize=13.5, fontweight="600", color=INK)


def footnote(fig, text: str) -> None:
    """Source / caveat line at the foot of a figure."""
    fig.text(0.005, -0.015, text, ha="left", va="top", fontsize=8, color=INK_MUTED, wrap=True)


def label_end(ax, x, y, text, color, dx=6, dy=0, **kw):
    """Direct label at a series end -- required relief for low-contrast slots."""
    return ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                       color=color, fontsize=9, fontweight="600",
                       va="center", ha="left", **kw)


def bar_value_labels(ax, bars, fmt="{:.3f}", color=INK_SECONDARY, pad=3):
    """Value labels on bar ends. Selective by construction -- pass only what matters."""
    for b in bars:
        w = b.get_width()
        ax.annotate(fmt.format(w), xy=(w, b.get_y() + b.get_height() / 2),
                    xytext=(pad, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9, color=color, fontweight="600")


def save(fig, name: str, outdir=None):
    """Write a figure to reports/figures and echo the path."""
    from . import config as C
    outdir = outdir or C.FIGURES_DIR
    path = outdir / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  [figure] {path.relative_to(C.ROOT)}")
    return path


def fig_title(fig, headline: str, sub: str | None = None, x: float = 0.0, y: float = 1.0):
    """Figure-level headline + subtitle for multi-panel figures.

    Use instead of :func:`title` whenever there is more than one axes, so the text
    cannot collide with a panel's own title or tick labels.
    """
    fig.text(x, y, headline, ha="left", va="bottom", fontsize=13.5,
             fontweight="600", color=INK)
    if sub:
        fig.text(x, y - 0.035, sub, ha="left", va="top", fontsize=9.5,
                 color=INK_SECONDARY, linespacing=1.45)
