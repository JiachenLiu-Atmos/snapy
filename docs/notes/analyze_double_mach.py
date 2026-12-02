"""Compare double_mach density snapshots and plot the mixed and FP64 fields."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize


def read_density(path):
    data = np.fromfile(path, dtype=np.float64)
    ny = math.isqrt(data.size // 4)
    if ny == 0 or data.size != 4 * ny**2:
        raise ValueError(f"{path} must contain a 4:1 double_mach density grid")
    if not np.all(np.isfinite(data) & (data > 0)):
        raise ValueError(f"{path} contains invalid density")
    return data.reshape(ny, 4 * ny)


def compare(label, field, reference):
    if field.shape != reference.shape:
        raise ValueError(f"{label} grid {field.shape} differs from {reference.shape}")
    delta = np.abs(field - reference)
    relative = delta / reference
    j, i = np.unravel_index(relative.argmax(), relative.shape)
    ny = reference.shape[0]
    print(
        f"{label}: max={relative[j, i]:.7g} at x={(i + 0.5) / ny:.5f}, "
        f"y={(j + 0.5) / ny:.5f}; p99={np.quantile(relative, 0.99):.7g}; "
        f"relative_L1={delta.sum() / reference.sum():.7g}; "
        f"fraction_over_1pct={np.mean(relative > 0.01):.7g}"
    )
    return relative


def plot(reference, mixed, error, output, time):
    fig = plt.figure(figsize=(9.6, 7.8), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=(28, 1))
    axes = [fig.add_subplot(grid[row, 0]) for row in range(3)]
    ny, nx = reference.shape
    fig.suptitle(
        f"Double Mach reflection   ·   Mach 10   ·   {nx} × {ny}   ·   t = {time:g}",
        fontsize=15,
        fontweight="bold",
    )
    density_norm = Normalize(min(reference.min(), mixed.min()), max(reference.max(), mixed.max()))
    extent = (0, 4, 0, 1)
    for ax, field, title in zip(
        axes[:2], (reference, mixed), ("FP64 density", "Mixed-precision density")
    ):
        density = ax.imshow(
            field,
            extent=extent,
            origin="lower",
            cmap="cividis",
            norm=density_norm,
            interpolation="antialiased",
        )
        ax.set_title(title, loc="left", fontsize=11)
    fig.colorbar(density, cax=fig.add_subplot(grid[:2, 1]), label="Density")

    # Preserve narrow differences when mapping the full field to fewer pixels.
    stride = 1
    while ny % (2 * stride) == 0 and ny // stride > 256:
        stride *= 2
    pooled = error.reshape(ny // stride, stride, nx // stride, stride).max((1, 3))
    lower = 1e-7
    upper = max(10 * lower, 10.0 ** math.ceil(math.log10(max(lower, error.max()))))
    cmap = plt.get_cmap("magma").with_extremes(under="#f2f2f2")
    difference = axes[2].imshow(
        np.maximum(pooled, lower / 2),
        extent=extent,
        origin="lower",
        cmap=cmap,
        norm=LogNorm(lower, upper),
        interpolation="nearest",
    )
    j, i = np.unravel_index(error.argmax(), error.shape)
    axes[2].plot(
        (i + 0.5) / ny,
        (j + 0.5) / ny,
        marker="o",
        fillstyle="none",
        markersize=8,
        markeredgewidth=1.3,
        color="#00b7d4",
    )
    axes[2].set_title(
        f"Relative difference   ·   {stride} × {stride} patch maximum   ·   ring marks peak",
        loc="left",
        fontsize=11,
    )
    fig.colorbar(
        difference, cax=fig.add_subplot(grid[2, 1]), label="Relative difference", extend="min"
    )
    for ax in axes:
        ax.set_ylabel("y")
        ax.set_yticks((0, 0.5, 1))
        ax.set_xticks(np.arange(0, 4.5, 0.5))
    for ax in axes[:2]:
        ax.tick_params(labelbottom=False)
    axes[2].set_xlabel("x")
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp64", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("--fp32", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--time", type=float, default=0.2)
    args = parser.parse_args()
    reference = read_density(args.fp64)
    mixed = read_density(args.mixed)
    error = compare("mixed", mixed, reference)
    if args.fp32:
        compare("fp32", read_density(args.fp32), reference)
    if args.plot:
        plot(reference, mixed, error, args.plot, args.time)
