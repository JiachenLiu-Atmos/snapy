"""Recreate the full-strength pressure response with NumPy and Matplotlib.

Run python docs/derivations/plot_acoustic_filter.py from the source tree.
Each nonzero wavevector component is t. The curves compare the same
component wavenumber, so the oblique cuts reach the Fourier-domain corners.
"""

from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from check_acoustic_filter import grid
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure

OUTPUT = Path(__file__).resolve().parents[1] / "_static/acoustic/response.png"
INK, TEAL, BLUE, ORANGE = "#18384c", "#006861", "#236fb0", "#ce5428"
OFFSETS = np.arange(-3, 4)
X, Z = np.meshgrid(OFFSETS, OFFSETS)
# Per-cell numerators over 512, indexed by squared distance. The central
# coefficient follows from summing the off-centre conservative differences.
WEIGHTS = np.zeros_like(X)
for radius2, weight in ((1, 30), (2, 17), (4, 29), (5, 9), (18, -15)):
    WEIGHTS[X**2 + Z**2 == radius2] = weight
WEIGHTS[3, 3] = 512 - WEIGHTS.sum()


def response(theta):
    if len(theta) == 2:
        phase = X[..., None] * theta[0] + Z[..., None] * theta[1]
        return (WEIGHTS[..., None] * np.cos(phase)).sum(axis=(0, 1)) / 512

    # Fourier symbol of the six-neighbour operator before four passes.
    q = 1 + (9 / 64) * sum(2 * np.cos(t) - 2 for t in theta)
    return 0.1 + 0.9 * q**4


def verify():
    assert WEIGHTS[3, 3] == 196 and (WEIGHTS * X**2).sum() == 0
    # Cross-check the individual weights against the orbit averages and
    # the repeated 3D operator against the symbol used for the RK3 scan.
    n = 8
    for d in (2, 3):
        points = np.array(list(combinations_with_replacement(range(-n, n + 1), d)))
        angles = np.pi * points[points[:, 0] + points[:, -1] >= 0].T / n
        np.testing.assert_allclose(response(angles), grid(d, n)[2], rtol=0, atol=3e-15)


def stencil(ax):
    palette = LinearSegmentedColormap.from_list(
        "weights",
        [(0.0, ORANGE), (0.5, "#f0f5f6"), (0.58, "#78c7bb"), (1.0, TEAL)],
        N=257,
    )
    ax.imshow(WEIGHTS, origin="lower", cmap=palette, norm=TwoSlopeNorm(0, -15, 196))
    ax.set_xticks(range(7), OFFSETS)
    ax.set_yticks(range(7), OFFSETS)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(np.arange(0.5, 6), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", colors=INK, labelsize=11, length=0, pad=6)
    for row, col in zip(*np.nonzero(WEIGHTS)):
        w = WEIGHTS[row, col]
        ax.text(
            col,
            row,
            str(w).replace("-", "−"),
            ha="center",
            va="center",
            fontsize=13,
            weight="bold",
            color="white" if w < 0 or w > 30 else INK,
        )
    ax.set_title(
        "2D stencil   /   weights × 512",
        fontsize=15,
        color=INK,
        weight="bold",
        loc="left",
        pad=15,
    )
    ax.set_xlabel(
        "Cell offsets in grid units. Blank cells have zero weight.",
        fontsize=11,
        color=INK,
        labelpad=10,
    )
    ax.set_frame_on(False)


def curves(ax, dimension):
    t = np.linspace(0, np.pi, 513)
    ax.axhline(1, color=INK, lw=1.5, ls="--", label="Main")
    for n, color in enumerate((TEAL, ORANGE, BLUE)[:dimension], 1):
        values = response([t] * n + [0] * (dimension - n))
        label = "(" + ", ".join(["t"] * n + ["0"] * (dimension - n)) + ")"
        ax.plot(t, values, color=color, lw=2.4, label=label)
    ax.set_xlim(0, np.pi)
    ax.set_ylim(0, 1.09)
    ax.set_xticks(np.linspace(0, np.pi, 5), ["0", "π/4", "π/2", "3π/4", "π"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter("{x:g}")
    ax.set_axisbelow(True)
    ax.grid(color="#d9e5e7", linewidth=0.7)
    ax.tick_params(colors=INK, labelsize=11, length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        f"{dimension}D pressure multiplier S",
        fontsize=14,
        color=INK,
        weight="bold",
        loc="left",
        pad=14,
    )
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1, 0.9),
        ncol=2,
        columnspacing=1.3,
        frameon=False,
        labelcolor=INK,
        handlelength=2.1,
        fontsize=11,
    )


if __name__ == "__main__":
    verify()
    figure = Figure(figsize=(12.5, 6))
    panels = figure.add_gridspec(
        2,
        2,
        width_ratios=(1, 1.23),
        hspace=0.48,
        wspace=0.24,
        left=0.04,
        right=0.98,
        top=0.92,
        bottom=0.13,
    )
    stencil(figure.add_subplot(panels[:, 0]))
    curves(figure.add_subplot(panels[0, 1]), 2)
    bottom = figure.add_subplot(panels[1, 1])
    curves(bottom, 3)
    bottom.set_xlabel(
        "Wavevector component t (radians per cell)", fontsize=11, color=INK, labelpad=10
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=150, bbox_inches="tight", pad_inches=0.15)
