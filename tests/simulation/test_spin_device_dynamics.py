# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamics of magnetic moments on the GPU, its steps called on a
stand-in for the GPU module that computes on the processor: the runs of the
processor with the moments turned in the order of the GPU, the checkerboard
that gives that order, and what a SpinHamiltonian on the GPU computes by
itself. tests/cuda runs the GPU itself."""

import numpy as np
import pytest

import mdapy.simulation._spins as spins_module
from mdapy.build import build_crystal
from mdapy.calculators import EAM, Morse, Overlay, SpinHamiltonian, _gpu
from mdapy.errors import InvalidParameter
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, SpinLangevin

from calculators.gpu_stand_in import stand_in

A, B, D, CUTOFF = 0.01363, 0.2171, 1.841, 3.5
SKIN = 1.0  # of the dynamics


@pytest.fixture
def gpu(monkeypatch):
    monkeypatch.setattr(_gpu, "cuda", stand_in)


def iron(seed=0, repeat=4, tilt=0.6, spread=0.02, speed=1.0):
    """bcc iron with tilted moments, its planes between the faces of the
    cells of the checkerboard, so that no atom changes cell in a short run."""
    rng = np.random.default_rng(seed)
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(repeat,) * 3)
    n = len(crystal)
    e = np.tile([0.0, 0.0, 1.0], (n, 1)) + tilt * rng.normal(size=(n, 3))
    e /= np.linalg.norm(e, axis=1)[:, None]
    return crystal.with_columns(
        magmoms=2.2 * e,
        positions=crystal["positions"] + 2.8665 / 4 + spread * rng.normal(size=(n, 3)),
        velocities=speed * rng.normal(size=(n, 3)),
    )


def potential(device, **options):
    spin = SpinHamiltonian((A, B, D), CUTOFF, device=device, **options)
    morse = Morse({"Fe": (0.4174, 1.3885, 2.845)}, 4.5, device=device)
    return Overlay([morse, spin])


def run(system, calculator, steps, thermo=None, **options):
    with MolecularDynamics(system, calculator, timestep=1e-3) as md:
        md.run(steps, thermo=thermo or steps // 2, **options)
        return md.system, md.thermo


def same(a, b):
    (sa, ta), (sb, tb) = a, b
    np.testing.assert_allclose(sa.box.matrix, sb.box.matrix, atol=1e-10)
    np.testing.assert_allclose(sa["positions"], sb["positions"], atol=1e-9)
    np.testing.assert_allclose(sa["velocities"], sb["velocities"], atol=1e-8)
    np.testing.assert_allclose(sa["magmoms"], sb["magmoms"], atol=1e-9)
    for name in ("total_energy", "magnetic_energy", "spin_temperature"):
        np.testing.assert_allclose(ta[name], tb[name], rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(
        np.stack(ta["magnetization"].to_numpy()),
        np.stack(tb["magnetization"].to_numpy()),
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"ensemble": "nve"},
        {"ensemble": "nvt", "temperature": 300.0},
        {"ensemble": "npt", "temperature": 300.0, "pressure": 1.0},
        {"controls": [SpinLangevin((200.0, 400.0), 0.1, seed=4)]},
    ],
    ids=["nve", "nvt", "npt", "bath"],
)
def test_the_runs_of_the_processor(gpu, monkeypatch, options):
    system = iron()
    terms = {"anisotropy": 2e-3, "axis": (1, 1, 0), "field": (0.0, 3.0, 10.0)}
    on_gpu = run(system, potential("cuda", **terms), 40, **options)
    # the processor turns the moments in the order of the atoms, another
    # dynamics of the same accuracy
    plain = run(system, potential("cpu", **terms), 40, **options)
    assert np.abs(plain[0]["magmoms"] - on_gpu[0]["magmoms"]).max() > 1e-7
    monkeypatch.setattr(spins_module, "BOARD", CUTOFF + SKIN)
    same(on_gpu, run(system, potential("cpu", **terms), 40, **options))
    np.testing.assert_allclose(
        np.linalg.norm(on_gpu[0]["magmoms"], axis=1), 2.2, rtol=0, atol=1e-12
    )


def test_held_atoms_with_the_exchange_of_shells(gpu, monkeypatch):
    system = iron(spread=0.0, speed=0.0)
    hold = Hold(np.ones(len(system), dtype=bool))
    shells = ([2.4825, 2.8665], [0.02, 0.008])
    options = {"controls": [hold, SpinLangevin(300.0, 0.2, seed=2)]}
    on_gpu = run(system, SpinHamiltonian(shells, 3.0, device="cuda"), 30, **options)
    monkeypatch.setattr(spins_module, "BOARD", 3.0 + SKIN)
    same(on_gpu, run(system, SpinHamiltonian(shells, 3.0), 30, **options))
    np.testing.assert_array_equal(on_gpu[0]["positions"], system["positions"])


def test_a_restart_of_the_moments_on_the_device(gpu, tmp_path):
    system = iron(seed=3)
    calculator = potential("cuda", anisotropy=1e-3)
    options = {"thermo": 10, "controls": [SpinLangevin(200.0, 0.1, seed=5)]}
    whole = run(system, calculator, 40, **options)
    path = tmp_path / "md.restart"
    with MolecularDynamics(system, calculator, timestep=1e-3) as md:
        frames = md.iterate(
            40, save_every=20, restart=path, restart_every=20, **options
        )
        for frame in frames:
            if frame.info["timestep"] >= 40:
                break
        frames.close()
    again = MolecularDynamics.load(path, calculator)
    assert again.step == 20
    kept = again.system["magmoms"]
    assert np.abs(kept - system["magmoms"]).max() > 1e-3
    again.resume()
    np.testing.assert_allclose(again.system["magmoms"], whole[0]["magmoms"], atol=1e-11)
    np.testing.assert_allclose(
        again.system["positions"], whole[0]["positions"], atol=1e-11
    )


def test_what_a_calculator_on_the_gpu_computes_by_itself(gpu):
    # the moments are on the GPU in the dynamics alone: by itself each part
    # computes, the SpinHamiltonian on the processor
    system = iron()
    wanted = ("energy", "forces", "virial", "mforces")
    a = potential("cuda", field=(0, 0, 5.0)).compute(system, wanted)
    b = potential("cpu", field=(0, 0, 5.0)).compute(system, wanted)
    assert a.energy == pytest.approx(b.energy, rel=1e-12)
    for name in ("forces", "virial", "mforces"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-11)
    spin = SpinHamiltonian((A, B, D), CUTOFF, device="cuda")
    assert spin.precision == "mixed" and "device='cuda'" in repr(spin)
    assert "device" not in repr(SpinHamiltonian((A, B, D), CUTOFF))
    assert spin.compute(system).energy == pytest.approx(
        SpinHamiltonian((A, B, D), CUTOFF).compute(system).energy, rel=1e-12
    )
    with pytest.raises(InvalidParameter, match="device must be"):
        SpinHamiltonian((A, B, D), CUTOFF, device="gpu")
    # the potentials of the atoms still need the same elements
    with pytest.raises(InvalidParameter, match="the same elements"):
        Overlay(
            [
                EAM.zhou(["Fe"], device="cuda"),
                EAM.zhou(["Fe", "Ni"], device="cuda"),
                spin,
            ]
        )
    two = Overlay([spin, EAM.zhou(["Fe", "Ni"], device="cuda")])
    mixed = system.with_columns(element=["Fe", "Ni"] * (len(system) // 2))
    np.testing.assert_array_equal(two._species(mixed)[:4], [0, 1, 0, 1])


@pytest.mark.parametrize("pbc", [(True, True, True), (True, False, True), (False,) * 3])
def test_the_checkerboard_keeps_the_cells_of_a_color_apart(pbc):
    rng = np.random.default_rng(1)
    h = np.array([[20.0, 0.0, 0.0], [3.0, 18.0, 0.0], [1.0, 2.0, 25.0]])
    lo = np.array([1.0, -2.0, 0.5])
    n, reach = 1500, 4.5
    x = lo + rng.random((n, 3)) @ h
    # with atoms out of the box, which an open side leaves and a periodic one wraps
    x[:50] += rng.normal(size=(50, 3)) * 8.0
    order, starts, colors = spins_module.checkerboard(x, h, lo, pbc, reach)
    assert sorted(order) == list(range(n))
    assert starts[0] == 0 and starts[-1] == n and (np.diff(starts) > 0).all()
    assert colors[0] == 0 and colors[-1] == len(starts) - 1 and len(colors) == 9
    assert (np.diff(colors) > 0).all()  # eight colors, all with cells
    cell = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    color = np.repeat(np.arange(8), np.diff(colors))[cell]
    xs = x[order]
    d = (xs[:, None, :] - xs[None, :, :]) @ np.linalg.inv(h)
    d -= np.round(d) * np.array(pbc)
    near = np.linalg.norm(d @ h, axis=2) < reach
    clash = near & (color[:, None] == color[None, :]) & (cell[:, None] != cell[None, :])
    assert not clash.any()
    # the atoms of a cell in the order of their indices
    assert all((np.diff(order[a:b]) > 0).all() for a, b in zip(starts, starts[1:]))


def test_the_checkerboard_of_a_thin_box():
    # thinner than twice the reach along a periodic vector: one cell along it
    h = np.diag([8.0, 30.0, 8.9])
    x = np.random.default_rng(2).random((200, 3)) @ h
    order, starts, colors = spins_module.checkerboard(
        x, h, np.zeros(3), (True,) * 3, 4.5
    )
    assert len(starts) - 1 == 6 and list(np.diff(colors)) == [3, 0, 3, 0, 0, 0, 0, 0]
    one = spins_module.checkerboard(
        x, np.diag([8.0, 8.0, 8.0]), np.zeros(3), (True,) * 3, 4.5
    )
    np.testing.assert_array_equal(one[0], np.arange(200))
    assert list(one[1]) == [0, 200] and list(one[2]) == [0] + [1] * 8
