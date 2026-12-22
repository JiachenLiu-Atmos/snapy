#!/usr/bin/env python3
"""Compare main and filtered runs from acoustic_cases.py at matched times.

Pass each run's final .00001.nc (the initial .00000.nc is read alongside it)
or a combined file containing both times. Relative errors use the reference
field, drifts use that run's initial integral. All fields are cell centered.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


def read(path):
    with Dataset(path) as ds:
        data = {}
        for name, var in ds.variables.items():
            a = var[:]
            if np.ma.is_masked(a) or not np.isfinite(a).all():
                raise ValueError(f"{path} has missing or nonfinite {name}")
            if name in {"rho", "press"} and np.any(a <= 0):
                raise ValueError(f"{path} has nonpositive {name}")
            if name in {"H2O", "H2O_l_"} and np.any(a < 0):
                raise ValueError(f"{path} has negative {name}")
            data[name] = np.asarray(a, dtype=float)
    return data


def endpoints(path):
    data = read(path)
    if len(data["time"]) == 1:
        first = read(path.with_suffix("").with_suffix(".00000.nc"))
    else:
        first = data
    if (
        first["time"][0] != 0
        or data["time"][-1] <= 0
        or np.any(np.diff(data["time"]) <= 0)
    ):
        raise ValueError(
            f"{path} needs an initial state at zero and a later final state"
        )
    grid = {k: data[k] for k in ("x1", "x2", "x3", "x1f", "x2f")}
    if len(grid["x3"]) != 1 or any(not np.array_equal(first[k], grid[k]) for k in grid):
        raise ValueError(f"{path} requires an unchanged 2D grid")

    def frame(d, t):
        # SNAPy stores fields as (time, x1=height, x3, x2=horizontal).
        return {k: a[t, :, 0, :] for k, a in d.items() if a.ndim == 4}

    return grid, frame(first, 0), frame(data, -1), data["time"][-1]


def errors(ref, cand):
    delta = cand - ref
    norm = np.linalg.norm(ref)
    return {
        "rmse": np.sqrt(np.mean(delta**2)),
        "relative_l2": np.linalg.norm(delta) / norm if norm else None,
        "max_abs": np.abs(delta).max(),
    }


def horizontal_asymmetry(field):
    """Relative mismatch under left-right reflection of a centered bubble."""
    norm = np.linalg.norm(field)
    return np.linalg.norm(field - field[:, ::-1]) / norm if norm else None


def thermal_departure(case, initial, frame):
    """Use the undisturbed edge column in the moist, stratified atmosphere."""
    if case == "bryan":
        return frame["theta_e"] - initial["theta_e"][:, :1]
    return frame["theta"] - (300.0 if case == "straka" else 303.15)


def compare(case, reference, candidate):
    grid, initial, ref, time = endpoints(reference)
    other_grid, other_initial, cand, other_time = endpoints(candidate)
    if time != other_time:
        raise ValueError(f"Final times differ ({time} and {other_time} s)")
    for label, a, b in [("grid", grid, other_grid), ("IC", initial, other_initial)]:
        if a.keys() != b.keys() or any(not np.array_equal(a[k], b[k]) for k in a):
            raise ValueError(f"{label} mismatch")

    z = grid["x1"][:, None]
    x = grid["x2"]
    area = np.outer(np.diff(grid["x1f"]), np.diff(grid["x2f"]))
    g = 9.81 if case == "bryan" else 9.8

    def integral(y):
        return (area * y).sum()

    def energy(y):
        return y["Etot"] + g * z * y["rho"]

    def drift(y, y0):
        return integral(y - y0) / integral(y0)

    def diagnostics(y):
        stats = {
            "max_updraft_m_s": y["vel1"].max(),
            "mass_relative_drift": drift(y["rho"], initial["rho"]),
            "gas_plus_potential_energy_relative_drift": drift(
                energy(y), energy(initial)
            ),
        }
        theta = thermal_departure(case, initial, y)
        if case == "bryan":
            if not np.allclose(y["qtol"], y["H2O"] + y["H2O_l_"]):
                raise ValueError("Bryan vapor and liquid do not sum to total water")
            # The bubble leaves the initial x2-edge column unperturbed.
            # p/rho is proportional to virtual temperature, including loading.
            env = initial["press"][:, :1] / initial["rho"][:, :1]
            buoyancy = g * ((y["press"] / y["rho"]) / env - 1)
            liquid = y["rho"] * y["H2O_l_"]
            water = y["rho"] * y["qtol"]
            stats.update(
                max_buoyancy_m_s2=buoyancy.max(),
                liquid_kg_per_m=integral(liquid),
                water_relative_drift=drift(water, initial["rho"] * initial["qtol"]),
            )
            fields = {
                "theta_e_prime_K": theta,
                "buoyancy_m_s2": buoyancy,
                "liquid_kg_m3": liquid,
                "total_water_kg_m3": water,
            }
        else:
            fields = {"theta_prime_K": theta}
            if case == "straka":
                cold = x[np.any((theta < -1.0) & (z <= 1000.0), axis=0)]
                stats["cold_front_x_m"] = cold.max() if cold.size else None
            else:
                warm = np.maximum(theta, 0.0)
                total = integral(warm)
                stats["warm_centroid_z_m"] = (
                    integral(warm * z) / total if total else None
                )
        fields["vertical_velocity_m_s"] = y["vel1"]
        fields["pressure_change_Pa"] = y["press"] - initial["press"]
        if case in ("robert", "bryan"):
            stats["thermal_mirror_mismatch"] = horizontal_asymmetry(theta)
            stats["w_mirror_mismatch"] = horizontal_asymmetry(y["vel1"])
        return stats, fields

    a, af = diagnostics(ref)
    b, bf = diagnostics(cand)
    return {
        "case": case,
        "time_s": time,
        "finite": True,
        "same_initial_fields": True,
        "reference": a,
        "candidate": b,
        "errors": {k: errors(v, bf[k]) for k, v in af.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["straka", "robert", "bryan"], required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    args = p.parse_args()
    try:
        result = compare(args.case, args.reference, args.candidate)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"case": args.case, "error": str(exc)}))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
