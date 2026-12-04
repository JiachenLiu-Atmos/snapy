"""Compare Snapy's final mountain wave with Doyle & Skamarock (2005), Figs 1–2.

Pass the ridge output directory and optionally its flat control. Comparison files
are written to the current directory. The analytic field uses the EB centroids.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import netcdf_file

SOURCE = "https://www2.mmm.ucar.edu/projects/srnwp_tests/2d_mountain_waves/2d_mountain_waves.html"
U, T, G, P0, A, HM = 20.0, 250.0, 9.81, 100000.0, 10000.0, 1.0


def theory(x, z, rd):
    scale_height = rd * T / G
    buoyancy_frequency = G / np.sqrt(3.5 * rd * T)
    ell = np.sqrt((buoyancy_frequency / U) ** 2 - 0.25 / scale_height**2)
    q = x / A
    # U times the x derivative of the published displacement (their Eq. 1).
    w = (
        U
        * HM
        / A
        * np.exp(z / (2 * scale_height))
        * ((q * q - 1) * np.sin(ell * z) - 2 * q * np.cos(ell * z))
        / (1 + q * q) ** 2
    )
    rho = P0 / (rd * T) * np.exp(-z / scale_height)
    flux = -np.pi / 4 * P0 / (rd * T) * buoyancy_frequency * U * HM**2
    return w, rho, flux, 2 * np.pi / ell


def scores(w, ref, mask):
    actual, expected = w[mask], ref[mask]
    return {
        "relative_l2": float(
            np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        ),
        "correlation": float(np.corrcoef(actual, expected)[0, 1]),
        "rms_snapy_m_s": float(np.sqrt(np.mean(actual**2))),
        "rms_reference_m_s": float(np.sqrt(np.mean(expected**2))),
    }


def snapshots(folder):
    return sorted(
        folder.glob("state-*.npz"), key=lambda path: float(path.stem.split("-")[1])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hill", type=Path)
    parser.add_argument("flat", type=Path, nargs="?")
    args = parser.parse_args()
    history = snapshots(args.hill)
    with np.load(history[-1]) as data:
        x, z, w, u, rho, p, frac = [
            data[k] for k in ("x", "z", "w", "u", "rho", "p", "fraction")
        ]
        t, rd, steps, retries = [
            data[k].item() for k in ("time", "R", "steps", "retries")
        ]
    flat = None
    if args.flat:
        with np.load(args.flat / history[-1].name) as control:
            if control["time"].item() != t or control["w"].shape != w.shape:
                raise ValueError("The flat control must match the hill grid and time.")
            flat = control["w"]
    ref, rho0, m0, wavelength = theory(x, z, rd)
    error = w - ref
    xc, zc = x[-1], z[:, 0].copy()
    dz = zc[2] - zc[1]
    zc[0] = zc[1] - dz
    dx = xc[1] - xc[0]
    low = (abs(x) <= 20000.0) & (z >= 500.0) & (z <= 6000.0)
    below = (abs(x) <= 20000.0) & (z >= 500.0) & (z <= 15000.0)

    # Midpoint quadrature of rho_0 * u' * w' across the entire 80-km domain.
    def flux_ratio(horizontal, vertical):
        return (rho0 * (horizontal - U) * vertical).sum(axis=1) * dx / m0

    profile = flux_ratio(u, w)
    first_wave = (zc >= 1000.0) & (zc <= 6000.0)
    # Average the two columns straddling the summit and interpolate zero
    # crossings. Adjacent crossings are separated by half a vertical wavelength.
    mid = np.argsort(np.abs(xc))[:2]
    centerline = w[:, mid].mean(axis=1)
    k = np.flatnonzero(centerline[1:] * centerline[:-1] < 0)
    roots = zc[k] - dz * centerline[k] / (centerline[k + 1] - centerline[k])
    roots = roots[(roots >= 500.0) & (roots <= 15000.0)]
    metrics = {
        "dx_m": float(dx),
        "dz_m": float(dz),
        "ridge_wavelength_m": float(2 * np.diff(roots).mean())
        if len(roots) > 1
        else None,
        "ridge_zero_crossings_m": roots.tolist(),
        "time_s": t,
        "steps": steps,
        "retries": retries,
        "theory_wavelength_m": wavelength,
        "central_0p5_to_6km": scores(w, ref, low),
        "central_0p5_to_15km": scores(w, ref, below),
        "theory_momentum_flux_N_per_m": m0,
        "momentum_flux_ratio_1_to_6km": {
            "min": float(profile[first_wave].min()),
            "mean": float(profile[first_wave].mean()),
            "max": float(profile[first_wave].max()),
        },
        "history": [],
    }
    if flat is not None:
        metrics["max_flat_vertical_speed_m_s"] = float(abs(flat).max())
    for path in history:
        with np.load(path) as data:
            wh = data["w"]
            metrics["history"].append(
                {
                    "time_s": data["time"].item(),
                    "relative_l2": scores(wh, ref, low)["relative_l2"]
                    if np.any(wh[low])
                    else 1.0,
                    "mean_flux_ratio": float(
                        flux_ratio(data["u"], wh)[first_wave].mean()
                    ),
                }
            )
    Path("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    with netcdf_file("agnesi-comparison.nc", "w") as f:
        f.title = "Snapy embedded boundary vs steady linear hydrostatic mountain-wave solution"
        f.reference = SOURCE
        f.simulation_time_s = float(t)
        f.momentum_flux_reference_N_per_m = float(m0)
        for name, coord in (("x", xc), ("z", zc)):
            f.createDimension(name, len(coord))
            v = f.createVariable(name, "d", (name,))
            v.units = "m"
            v[:] = coord
        for name, field, unit in (
            ("centroid_x", x, "m"),
            ("centroid_z", z, "m"),
            ("fluid_fraction", frac, "1"),
            ("w_snapy", w, "m s-1"),
            ("w_theory", ref, "m s-1"),
            ("w_error", error, "m s-1"),
            ("u_snapy", u, "m s-1"),
            ("pressure", p, "Pa"),
            ("density", rho, "kg m-3"),
        ):
            v = f.createVariable(name, "d", ("z", "x"))
            v.units = unit
            v[:] = field
        if flat is not None:
            v = f.createVariable("w_flat_control", "d", ("z", "x"))
            v.units = "m s-1"
            v[:] = flat
        v = f.createVariable("normalized_momentum_flux", "d", ("z",))
        v.units = "1"
        v[:] = profile

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(13.2, 4.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1, 0.8]},
    )
    core = zc < 15500.0
    levels = np.arange(-4, 4.1, 0.5)
    for ax, values, title in zip(
        axes, (ref, w, error), ("Linear theory", "Snapy", "Snapy minus theory")
    ):
        art = ax.contourf(
            x[core] / 1000,
            z[core] / 1000,
            1000 * values[core],
            levels=levels,
            extend="both",
            cmap="RdBu_r",
        )
        ax.set(xlabel="Distance (km)", title=title, ylim=(0, 15), xlim=(-40, 40))
    axes[0].set_ylabel("Height (km)")
    fig.colorbar(
        art,
        ax=axes[:3],
        location="bottom",
        shrink=0.7,
        aspect=45,
        label="Vertical velocity (mm/s)",
    )
    ax = axes[3]
    ax.plot(profile[core], zc[core] / 1000, lw=2, label="Snapy")
    ax.axvline(1.0, ls="--", lw=1, color="k", label="Linear theory")
    ax.fill_betweenx(
        [1, 6], 0.95, 1.0, color="#87ac70", alpha=0.55, label="Published range¹"
    )
    ax.set(xlabel="Flux / linear flux", title="Momentum flux", ylim=(0, 15))
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"One-metre Agnesi ridge at {t:,.0f} s", fontsize=15)
    fig.text(
        0.99,
        0.002,
        "¹ COAMPS / WRF low-level range reported by Doyle & Skamarock (2005).",
        ha="right",
        fontsize=8,
    )
    fig.savefig("agnesi-comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
