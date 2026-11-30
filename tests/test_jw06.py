"""Verify the height inversion, both hemisphere jets, and the pressure split."""

import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import jw06


def analytic():
    lat = torch.tensor([0.0, math.pi / 4, -math.pi / 4, 2 * math.pi / 9], dtype=torch.float64)
    lon = torch.full_like(lat, math.pi / 9)
    eta = torch.tensor([0.9, 0.252, 0.252, 0.08], dtype=lat.dtype, requires_grad=True)
    phi = jw06.geopotential(eta, *jw06.latitude_terms(lat))
    (dphi,) = torch.autograd.grad(phi.sum(), eta)
    p, rho, u = jw06.initial_fields(lon, lat, phi.detach() / jw06.G, False)
    torch.testing.assert_close(p, eta * 1.0e5, rtol=2.0e-14, atol=0)
    torch.testing.assert_close(rho, -1.0e5 / dphi, rtol=2.0e-13, atol=0)
    torch.testing.assert_close(u[1:3], torch.full_like(u[1:3], 35.0))
    _, _, disturbed = jw06.initial_fields(lon, lat, phi.detach() / jw06.G, True)
    torch.testing.assert_close((disturbed - u)[-1], torch.ones_like(u[-1]))


# FP32 vs FP64 after these runs, max |difference| of (rho, v1, v2, v3, p) in
# kg/m^3, m/s and Pa. The largest errors measured on CPU and CUDA, at both
# subdivisions, are 7.4e-11, 1.7e-7, 1.14e-5, 1.14e-5 and 9.7e-5. The 3-step
# JW06 change itself is 7.25 Pa in p and 2.7e-4 / 5.0e-4 m/s in v2 / v3.
FP32_LIMITS = (3.0e-10, 7.0e-7, 5.0e-5, 5.0e-5, 4.0e-4)
NAMES = ("rho", "v1", "v2", "v3", "p")

# Grid-scale pressure noise, in Pa. Left and right face pressures then differ
# at every face, panel seams included, so a seam pressure background that is
# not the same on both sides of a seam shows up as a velocity error.
SEAM_NOISE = 100.0
initial_fields = jw06.initial_fields


def noisy_fields(lon, lat, height, disturbed):
    p, rho, u = initial_fields(lon, lat, height, disturbed)
    noise = torch.sign(torch.sin(37.0 * lon) * torch.sin(41.0 * lat))
    return p + SEAM_NOISE * noise, rho, u


def evolve(device, subdivide, mode, execution, steps=3, noisy=False):
    args = SimpleNamespace(
        device=device,
        mode=mode,
        subdivide=subdivide,
        resolution=16,
        levels=8,
        balanced=noisy,
        execution=execution,
    )
    jw06.initial_fields = noisy_fields if noisy else initial_fields
    try:
        mesh, states = jw06.make(args)
    finally:
        jw06.initial_fields = initial_fields
    for _ in range(steps):
        for stage in range(3):
            mesh.forward(states, 1.0, stage)
        assert mesh.check_redo(states) == 0
    if execution == "cuda-graph":
        report = mesh.execution_report()
        assert report["captures"] > 0 and report["eager"] == 0, report
    assert all(s["hydro_u"].dtype == torch.float64 for s in states)
    face_dtype = torch.float32 if mode == "fp32" else torch.float64
    assert all(b.module("hydro").buffer("F1").dtype == face_dtype for b in mesh.blocks)
    panels = torch.empty((6, 5, args.resolution, args.resolution, args.levels), dtype=torch.float64)
    width = args.resolution // subdivide
    for rank, (block, state) in enumerate(zip(mesh.blocks, states)):
        x, y, face = block.get_layout().loc_of(rank)
        w = jw06.final_primitive(block, state)[:, 3:-3, 3:-3, 3:-3]
        panels[face, :, y * width : (y + 1) * width, x * width : (x + 1) * width] = w.cpu()
    return panels


def check_fp32(result, plain, case):
    error = (result - plain).abs().amax(dim=(0, 2, 3, 4)).tolist()
    print(case, "FP32 - FP64:", ", ".join(f"{n} {e:.3g}" for n, e in zip(NAMES, error)))
    over = [n for n, e, limit in zip(NAMES, error, FP32_LIMITS) if not e <= limit]
    assert not over, f"{case}: FP32 - FP64 exceeds {FP32_LIMITS} in {over}: {error}"


def seam_background(device, subdivide):
    """One step from a state with grid-scale pressure noise."""
    plain = evolve(device, subdivide, "fp64", "eager", steps=1, noisy=True)
    result = evolve(device, subdivide, "fp32", "eager", steps=1, noisy=True)
    check_fp32(result, plain, "seam background")


def compare(device, subdivide):
    plain = evolve(device, subdivide, "fp64", "eager")
    # Decomposition invariance: 6 and 24 blocks give bitwise equal fields.
    if subdivide > 1:
        torch.testing.assert_close(evolve(device, 1, "fp64", "eager"), plain, rtol=0, atol=0)
    for mode in ("split64", "fp32"):
        result = evolve(device, subdivide, mode, "eager")
        if mode == "fp32":
            check_fp32(result, plain, "JW06")
        else:
            torch.testing.assert_close(result, plain, rtol=1.0e-11, atol=1.0e-10)
        if subdivide > 1:
            single = evolve(device, 1, mode, "eager")
            torch.testing.assert_close(single, result, rtol=0, atol=0)
        if device == "cuda" and mode == "fp32":
            captured = evolve(device, subdivide, mode, "cuda-graph")
            torch.testing.assert_close(captured, result, rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--subdivide", type=int, default=1)
    args = parser.parse_args()
    analytic()
    compare(args.device, args.subdivide)
    seam_background(args.device, args.subdivide)
    print("JW06 analytic and evolution checks passed")
