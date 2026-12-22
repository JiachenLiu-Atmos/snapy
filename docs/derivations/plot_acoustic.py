"""Plot matched main and acoustic-filter benchmarks from acoustic_cases.py.

Save the decks and outputs under <runs>/{main,filtered}/{straka,robert,bryan}/.
Each case folder should contain one time-zero file and one final NetCDF file.
Run from the repository root with NumPy, netCDF4 and Matplotlib installed::

    python docs/derivations/plot_acoustic.py --runs runs --output docs/_static/acoustic
"""

import argparse
from pathlib import Path

import numpy as np
from compare_acoustic import compare, endpoints, thermal_departure
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

CASES = ("straka", "robert", "bryan")
INK = "#18384c"
TEAL = "#006861"
PALETTE = LinearSegmentedColormap.from_list(
    "signed",
    ["#12325b", "#236fb0", "#64b7d8", "#f7faf9", "#f6b059", "#ce5428", "#7b1c35"],
    N=257,
)


def read_pair(root, case):
    def snapshot(name):
        folder = root / name / case
        files = list(folder.glob("*.00001.nc"))
        if len(files) != 1:
            raise ValueError(f"Expected one final snapshot in {folder}")
        return files[0]

    main, filtered = snapshot("main"), snapshot("filtered")
    metrics = compare(case, main, filtered)  # checks same IC, grid, time
    grid, initial, base, time = endpoints(main)
    _, _, candidate, _ = endpoints(filtered)
    extent = np.r_[grid["x2f"][[0, -1]], grid["x1f"][[0, -1]]] / 1e3
    return case, extent, initial, base, candidate, time, metrics["errors"]


def bound(fields):
    """Round the largest magnitude up to two digits without clipping."""
    peak = max(np.abs(field).max() for field in fields)
    if peak == 0:
        return 1
    step = 10 ** (np.floor(np.log10(peak)) - 1)
    return np.ceil(peak / step) * step


def plot(pairs, output, velocity):
    quantity, unit = (
        ("Vertical velocity", "m/s") if velocity else ("Temperature departure", "K")
    )
    # Preserve physical aspect ratios. The columns share distances, both
    # solution panels share their scale, and the residual has its own scale.
    width, left, panel, gap = 12, 0.58, 3.45, 0.42
    xpos = [left + i * (panel + gap) for i in range(3)]
    heights = [panel * (z1 - z0) / (x1 - x0) for _, (x0, x1, z0, z1), *_ in pairs]
    height = sum(heights) + 1.1 + 1.52 * len(pairs)
    fig = Figure(figsize=(width, height))

    def label(x, y, text, size=12, color=INK, **style):
        fig.text(x / width, 1 - y / height, text, color=color, fontsize=size, **style)

    def axes(x, y, w, h):
        return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])

    label(left, 0.31, f"{quantity} ({unit})", 17, weight="bold")
    label(xpos[2] + panel, 0.31, "Horizontal distance and height in km", 11, ha="right")
    for x, title in zip(xpos, ("Main", "Filtered", "Filtered − main")):
        label(x + panel / 2, 0.72, title, 13, weight="bold", ha="center")

    top = 1.15
    for (case, extent, initial, base, candidate, time, errors), h in zip(
        pairs, heights
    ):
        if velocity:
            name = "vertical_velocity_m_s"
            a, b = base["vel1"], candidate["vel1"]
        else:
            name = "theta_e_prime_K" if case == "bryan" else "theta_prime_K"
            a, b = [thermal_departure(case, initial, d) for d in (base, candidate)]
        delta = b - a
        label(left, top, f"{case.title()}   /   {time:,.0f} s", 12, TEAL, weight="bold")
        label(
            xpos[2] + panel,
            top,
            f"RMS difference   {errors[name]['rmse']:.3g} {unit}",
            11,
            TEAL,
            ha="right",
        )
        top += 0.12
        field_limit = bound([a, b])
        for n, (x, data) in enumerate(zip(xpos, (a, b, delta))):
            limit = field_limit if n < 2 else bound([delta])
            ax = axes(x, top, panel, h)
            image = ax.imshow(
                data,
                origin="lower",
                extent=extent,
                cmap=PALETTE,
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
            )
            ax.set_xticks(np.linspace(*extent[:2], 5))
            ax.set_yticks(np.linspace(*extent[2:], 4 if case == "robert" else 3))
            ax.xaxis.set_major_formatter("{x:g}")
            ax.yaxis.set_major_formatter("{x:g}")
            ax.tick_params(
                colors=INK, labelsize=11, length=3, left=n == 0, labelleft=n == 0
            )
            for spine in ax.spines.values():
                spine.set_color("#8399a4")
            if n == 0:
                continue
            bar_width = panel * 2 + gap if n == 1 else panel
            bar = fig.colorbar(
                image,
                orientation="horizontal",
                cax=axes(
                    xpos[0 if n == 1 else 2] + 0.24,
                    top + h + 0.44,
                    bar_width - 0.48,
                    0.095,
                ),
                ticks=np.linspace(-limit, limit, 5 if n == 1 else 3),
                format="%g",
            )
            bar.outline.set_visible(False)
            bar.ax.tick_params(colors=INK, labelsize=11, length=2)
        top += h + 1.4
    fig.savefig(output, dpi=170, bbox_inches="tight", pad_inches=0.14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = [read_pair(args.runs, case) for case in CASES]
    args.output.mkdir(parents=True, exist_ok=True)
    plot(pairs, args.output / "temperature.png", False)
    plot(pairs, args.output / "velocity.png", True)
