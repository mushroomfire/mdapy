# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Ranges of ions on the GPU: single collisions and whole flights as on the
processor, the same statistics, the same ions in batches of any size, and a full
buffer. Skipped without the GPU part of MDAPY or a device."""

import math

import numpy as np
import pytest
from simulation.ion_scattering import Zbl
from simulation.test_ion_ranges import LS, NONE, one_atom, silicon

import mdapy
from mdapy import _core
from mdapy.build import build_crystal
from mdapy.calculators import _gpu
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.simulation import _ion_ranges as inside
from mdapy.simulation.ion_ranges import Layer, debye_displacement, ion_ranges

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

NUMBERS = ["x", "y", "depth", "energy", "electronic", "nuclear", "path"]


def both(*args, **options):
    return [ion_ranges(*args, device=d, **options) for d in ("cpu", "cuda")]


def same(first, second):
    """Bit by bit."""
    assert first.ions.equals(second.ions)
    assert first.recoils.equals(second.recoils)


@pytest.mark.parametrize("energy", [1e3, 1e5])
def test_one_collision(energy):
    made = inside._Target(
        inside._layers(one_atom()), "Si", 28.085, 1e6, NONE, None, None, None, 1, None,
        "cuda",
    )  # fmt: skip
    impacts = np.array([0.0, 0.02, 0.1, 0.5, 1.5])
    starts = np.column_stack(
        [20 + impacts, np.full(5, 20.0), np.full(5, -made.cutoff - 0.01)]
    )
    options = dict(
        seed=1, first=0, positions=starts, directions=np.tile([0.0, 0.0, 1.0], (5, 1)),
        energies=np.full(5, energy), threshold=0.0,
    )  # fmt: skip
    ends, _, recoils, origins = made.kernel.run(**options)[:4]
    zbl = Zbl(14, 14)
    for k, impact in enumerate(impacts):
        hit = recoils[(origins[:, 0] == k) & (origins[:, 2] == 0)]
        assert hit[0, 6] == pytest.approx(zbl.transfer(energy, 1.0, impact), rel=4.5e-3)
    assert ends[:, 10].max() < 1e-4


def film():
    return Layer(silicon(), thickness=8 * 5.431)


def disordered():
    places = np.random.default_rng(1).random((1000, 3)) * 20.0
    return mdapy.System(places, np.eye(3) * 20.0, elements="C")


def stack():
    diamond = build_crystal("diamond", 3.567, elements="C")
    return [Layer(disordered(), thickness=20.0, shift_images=True), Layer(diamond)]


@pytest.mark.parametrize(
    "target, ion, energy, options",
    [
        (film, "Si", 1e4, {"displacements": {"Si": 0.079}, "direction": (7, 30)}),
        (film, "B", 1e4, {"displacements": {"Si": 0.079}, "local": 0.5}),
        (stack, "N", 4e3, {"displacements": {"C": 0.043}}),
    ],
)
def test_whole_flights(target, ion, energy, options):
    """Rounding grows by about a power of ten with each of some hard hits, so after the
    20 of these flights most ions agree to 1e-6 A, and none has to."""
    options = {"stopping": LS, "recoil_threshold": 1.0, **options}
    cpu, gpu = both(target(), ion, energy, 300, **options)
    a, b = (r.ions.select(NUMBERS).to_numpy() for r in (cpu, gpu))
    apart = np.abs(a - b).max(1)
    assert np.median(apart) < 1e-6
    assert (cpu.ions["fate"] == gpu.ions["fate"]).mean() > 0.9
    assert gpu.worst_violation < 1e-3
    # a place off by a part of the impact parameter changes the energy as much
    ions = np.flatnonzero(apart < 1e-6)
    hit = [r.recoils.filter(r.recoils["ion"].is_in(ions)) for r in (cpu, gpu)]
    assert (
        hit[0]
        .select("ion", "layer", "atom", "element")
        .equals(hit[1].select("ion", "layer", "atom", "element"))
    )
    np.testing.assert_allclose(hit[0]["energy"], hit[1]["energy"], rtol=1e-4)


@pytest.mark.parametrize(
    "structure, ion, energy, options",
    [
        (
            build_crystal("diamond", 5.431, elements="Si"), "B", 15e3,
            {"displacements": {"Si": 0.079}, "direction": (7, 30)},
        ),
        (
            build_crystal("bcc", 3.165, elements="W"), "W", 20e3,
            {"displacements": {"W": debye_displacement("W", 310.0, 300.0)}},
        ),
    ],
)  # fmt: skip
def test_the_same_statistics(structure, ion, energy, options):
    cpu = ion_ranges(structure, ion, energy, 4000, stopping=LS, **options)
    gpu = ion_ranges(
        structure, ion, energy, 4000, stopping=LS, seed=9, device="cuda", **options
    )
    error = math.hypot(cpu.mean_depth_error, gpu.mean_depth_error)
    assert gpu.mean_depth == pytest.approx(cpu.mean_depth, abs=4 * error)
    assert gpu.straggle == pytest.approx(cpu.straggle, rel=0.08)
    for name in ("electronic", "nuclear"):
        a, b = cpu.ions[name], gpu.ions[name]
        error = math.sqrt((a.var() + b.var()) / 4000)
        assert b.mean() == pytest.approx(a.mean(), abs=4 * error)
    assert gpu.mean_violation == pytest.approx(cpu.mean_violation, rel=0.1)
    assert gpu.worst_violation < 5e-3
    # all the energy lost is in the profile, and in the same places
    edges = np.linspace(0, 1.2 * cpu.ions["depth"].max(), 9)
    here, there = cpu.profile(edges), gpu.profile(edges)
    for name in ("electronic", "nuclear"):
        sigma = np.hypot(here[f"{name}_error"], there[f"{name}_error"])
        assert (np.abs(here[name] - there[name]) < 5 * sigma + 1e-9).all()
        total = gpu.losses[:, :, 0 if name == "electronic" else 1].sum()
        assert total == pytest.approx(gpu.ions[name].sum(), rel=1e-9)


def test_any_batch_gives_the_same_ions(monkeypatch):
    options = dict(
        stopping=LS, displacements={"Si": 0.079}, recoil_threshold=1.0, device="cuda"
    )
    whole = ion_ranges(silicon(), "Si", 5e3, 3000, **options)
    same(whole, ion_ranges(silicon(), "Si", 5e3, 3000, **options))
    for batch in (1000, 777):
        monkeypatch.setattr(inside, "_BATCH_GPU", batch)
        parts = ion_ranges(silicon(), "Si", 5e3, 3000, **options)
        same(whole, parts)
        np.testing.assert_allclose(parts.losses, whole.losses, atol=1e-9)
    monkeypatch.setattr(inside, "_BATCH_GPU", 2**20)
    few = ion_ranges(silicon(), "Si", 5e3, 3000, **options | {"recoil_threshold": 0.0})
    # every atom touched by 3000 ions does not fit into the buffer at once
    assert len(few.recoils) > 2 * 64 * 3000
    assert few.ions.equals(whole.ions)
    kept = few.recoils.filter(few.recoils["energy"] >= 1.0)
    assert kept.equals(whole.recoils)


def test_lists_that_grow():
    """A crystal of two halves, one dense: the mean density does not tell how many
    atoms are near an ion there."""
    rng = np.random.default_rng(2)
    places = rng.random((3000, 3)) * [30.0, 30.0, 12.0]
    target = mdapy.System(places, np.diag([30.0, 30.0, 90.0]), elements="C")
    options = dict(stopping=LS, displacements=None)
    cpu, gpu = both(Layer(target, thickness=60.0), "N", 2e4, 200, **options)
    assert np.median(np.abs(cpu.ions["depth"] - gpu.ions["depth"])) < 1e-6
    dense = mdapy.System(rng.random((900, 3)) * 6.0, np.eye(3) * 6.0, elements="C")
    with pytest.raises(InvalidParameter, match="too many atoms"):
        ion_ranges(dense, "N", 2e4, 10, device="cuda", **options)


def test_energies_and_angles_of_each_ion():
    energies = np.linspace(2e3, 8e3, 50)
    angles = np.column_stack([np.linspace(0, 40, 50), np.linspace(0, 90, 50)])
    options = dict(stopping=LS, displacements=None, direction=angles)
    cpu, gpu = both(film(), "Si", energies, 50, **options)
    near = np.abs(cpu.ions["depth"] - gpu.ions["depth"])
    assert np.median(near) < 1e-6


def test_progress_cancel_and_log(tmp_path):
    seen = []
    options = dict(stopping=LS, displacements=None, device="cuda")
    path = tmp_path / "log"
    ion_ranges(silicon(), "Si", 2e3, 500, log=path, progress=lambda *a: seen.append(a),
               **options)  # fmt: skip
    assert seen[-1] == (500, 500)
    assert cuda.device_name() in path.read_text()
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        ion_ranges(silicon(), "Si", 2e3, 500, cancel=token, **options)
    assert _core.ions.groups == 32
