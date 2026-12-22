"""Registered Jupiter kinetics after a moist perturbation RK3 step (#447)."""

import os
import tempfile

import kintera as kt
import torch
import yaml
from cuda_build import build_has_cuda
from snapy import MeshBlock, MeshBlockOptions, kICY, kIPR
from test_sk4_mesh_chemistry import deck, fill


def run(device, precision, filtered, chemistry, *, perturbation=True, cast=False):
    cfg = deck(precision, nb2=1)
    dyn = cfg["dynamics"]
    del dyn["anomaly"], dyn["perturbation-flux"]
    dyn["perturbation"] = perturbation
    dyn["acoustic-filter"] = filtered
    if perturbation:
        dyn["reference-column"] = {
            "pressure": 1.0e7,
            "temperature": [400.0],
            "mass-fractions": {"H2O": [0.01], "NH3": [0.001]},
        }
    cfg["integration"]["execution"] = "eager"
    if cast:
        cfg["scalar"] = {"names": ["uniform"]}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f)
        f.flush()
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
        if chemistry:
            block.set_chemistry(kt.KineticsOptions.from_yaml(f.name))
    dtype = getattr(torch, precision)
    if cast:
        block.to(torch.device(device), torch.float32)
        # Perturbation precision is set by the deck. A total-state block
        # can narrow its EOS buffers independently of the reaction tables.
        if not perturbation:
            dtype = torch.float32
        assert block.module("hydro.eos.thermo").buffer("inv_mu").dtype == dtype
    else:
        block.to(torch.device(device))
    initial = fill(block)
    if cast:
        # External initial conditions can have a different dtype from
        # the block buffers, including the passive tracer mixing ratio.
        initial = {key: value.float() for key, value in initial.items()}
    # VIC leaves the filter horizontal. Give it a pressure variation across x2.
    initial["hydro_w"][kIPR, :, 5, :] *= 1.001
    state, _ = block.initialize(initial)
    fields = ("hydro_w", "hydro_u", "scalar_r", "scalar_s") if cast else ("hydro_w", "hydro_u")
    for field in fields:
        assert state[field].dtype == dtype, field
    assert len(block.intg.stages) == 3
    owned = block.part((0, 0, 0), False)
    stages = []
    for stage in range(3):
        block.forward(state, 0.1, stage)
        for field in fields:
            assert state[field].dtype == dtype
            assert torch.isfinite(state[field][owned]).all()
        stages.append(state["hydro_u"][owned].clone())
    assert block.check_redo(state) == 0
    return stages


def check(device, precision, *, perturbation=True, cast=False):
    first = []
    for filtered in ((False, True) if perturbation else (False,)):
        case = (device, precision, filtered)
        # Both paths include the saturation adjustment. Only one then runs
        # kinetics, which redistributes species at fixed mass and energy.
        control = run(*case, chemistry=False, perturbation=perturbation, cast=cast)
        reacting = run(*case, chemistry=True, perturbation=perturbation, cast=cast)
        first.append(reacting[0])
        for stage in (0, 1):
            assert torch.equal(control[stage], reacting[stage]), (case, stage)
        a, b = control[-1], reacting[-1]
        assert torch.equal(a[:kICY], b[:kICY]), case
        # Check vapor + cloud + precipitation for H2O and NH3 separately.
        for family in ([0, 2, 3], [1, 4, 5]):
            before = a[kICY:][family].double()
            after = b[kICY:][family].double()
            assert not torch.equal(before, after), (case, family)
            scale = before.abs().sum(0) + after.abs().sum(0)
            residual = (after - before).sum(0).abs()
            assert (residual <= 8 * torch.finfo(a.dtype).eps * scale).all(), case
        print(f"PASS {device} {precision} kinetics {perturbation=} {filtered=} {cast=}", flush=True)
    if perturbation:
        assert not torch.equal(*first), (device, precision, "filter had no effect")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for device in ["cpu"] + (["cuda"] if build_has_cuda() else []):
        os.environ.update(DEVICE=device, DEVICE_ID="0")
        for precision in ("float32", "float64"):
            check(device, precision)
        for perturbation in (False, True):
            check(device, "float64", perturbation=perturbation, cast=True)
