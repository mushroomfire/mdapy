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
from simulation.spin_terms import CUTOFF as CUTOFF_OF_TERMS
from simulation.spin_terms import TERMS, hamiltonian, held, magnet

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


WELL = (-0.075, 0.075 / (2 * 2.2**2))  # the energy of the size of a moment


@pytest.mark.parametrize(
    "options",
    [
        {"ensemble": "nve"},
        {"ensemble": "npt", "temperature": 300.0, "pressure": 1.0,
         "controls": [SpinLangevin(300.0, 0.0, longitudinal=100.0, seed=4)]},
        {"controls": [SpinLangevin((200.0, 400.0), 0.1, longitudinal=100.0, seed=4)]},
        {"controls": [SpinLangevin(0.0, 0.1, longitudinal=100.0, seed=4)]},
        {"controls": [SpinLangevin(300.0, 0.0, longitudinal=100.0, precession=False,
                                   seed=4)]},
        {"ensemble": "nvt", "temperature": 300.0,
         "controls": [SpinLangevin((200.0, 400.0), 0.1, precession=False, seed=4)]},
    ],
    ids=["nve", "npt", "baths", "cold", "no precession", "no precession, held"],
)  # fmt: skip
def test_moments_moved_together_as_on_the_processor(gpu, monkeypatch, options):
    # every moment at once, the same on the two: no order to follow
    monkeypatch.setattr(spins_module, "TOGETHER", True)
    system = iron()
    terms = {"anisotropy": 2e-3, "axis": (1, 1, 0), "field": (0.0, 3.0, 10.0)}
    terms["landau"] = WELL
    on_gpu = run(system, potential("cuda", **terms), 40, **options)
    on_cpu = run(system, potential("cpu", **terms), 40, **options)
    same(on_gpu, on_cpu)
    np.testing.assert_allclose(on_gpu[1]["mean_moment"], on_cpu[1]["mean_moment"])
    sizes = np.linalg.norm(on_gpu[0]["magmoms"], axis=1)
    has = np.linalg.norm(system["magmoms"], axis=1) > 0
    assert not sizes[~has].any()
    bath = options.get("controls", [None])[0]
    if bath is not None and bath.longitudinal is not None:
        assert np.abs(sizes[has] - 2.2).max() > 1e-4  # the bath changed them
    else:
        np.testing.assert_allclose(sizes[has], 2.2, rtol=0, atol=1e-12)
        moved = np.abs(on_gpu[0]["magmoms"] - system["magmoms"]).max()
        assert moved > 1e-3


def test_the_two_schemes_and_a_restart_on_the_device(gpu, tmp_path):
    system = iron(seed=3)
    calculator, on_cpu = potential("cuda", landau=WELL), potential("cpu", landau=WELL)
    free = {"thermo": 10,
            "controls": [SpinLangevin(300.0, 0.1, longitudinal=100.0, seed=5)]}  # fmt: skip
    fixed = {"thermo": 10, "controls": [SpinLangevin(300.0, 0.1, seed=6)]}
    finals = []
    for which in (calculator, on_cpu):
        with MolecularDynamics(system, which, timestep=1e-3) as md:
            md.run(20, **free)
            middle = np.linalg.norm(md.system["magmoms"], axis=1)
            md.run(20, **fixed)  # the sweeps, with the sizes the bath left
            np.testing.assert_allclose(
                np.linalg.norm(md.system["magmoms"], axis=1), middle, rtol=1e-12
            )
            if which is calculator:
                path = tmp_path / "md.restart"
                frames = md.iterate(
                    20, save_every=10, restart=path, restart_every=10, **free
                )
                for frame in frames:
                    if frame.info["timestep"] >= 60:
                        break
                frames.close()
            else:
                md.run(20, **free)
            finals.append(md.system)
    assert np.abs(middle - 2.2).max() > 0.01
    # the first run of the two is that of the processor
    with MolecularDynamics(system, calculator, timestep=1e-3) as md:
        md.run(20, **free)
        first = md.system["magmoms"]
    with MolecularDynamics(system, on_cpu, timestep=1e-3) as md:
        md.run(20, **free)
        np.testing.assert_allclose(md.system["magmoms"], first, atol=1e-9)
    again = MolecularDynamics.load(path, calculator)
    assert again.step == 50
    again.resume()
    np.testing.assert_allclose(
        again.system["magmoms"], finals[0]["magmoms"], atol=1e-11
    )
    np.testing.assert_allclose(
        again.system["positions"], finals[0]["positions"], atol=1e-11
    )


@pytest.mark.parametrize("term", TERMS)
def test_the_terms_of_each_bond_and_atom(gpu, monkeypatch, term):
    """The sweeps with a bath, and all the moments together, as on the processor."""
    system = magnet(6, bare=0.05)
    options = {
        "controls": [held(system), SpinLangevin((300.0, 500.0), 0.1, seed=2)],
        "thermo": 10,
    }
    reach = {} if term == "all" else {"field": (0.0, 3.0, 10.0)}
    on_gpu = hamiltonian(term, device="cuda", **reach)
    on_cpu = hamiltonian(term, **reach)
    plain = run(system, on_cpu, 40, **options)
    ours = run(system, on_gpu, 40, **options)
    assert np.abs(plain[0]["magmoms"] - ours[0]["magmoms"]).max() > 1e-7
    assert np.abs(system["magmoms"] - ours[0]["magmoms"]).max() > 0.5
    monkeypatch.setattr(spins_module, "BOARD", CUTOFF_OF_TERMS + SKIN)
    same(ours, run(system, on_cpu, 40, **options))
    assert ours[1]["potential_energy"][-1] == pytest.approx(
        on_cpu.compute(ours[0]).energy, rel=1e-11
    )
    monkeypatch.setattr(spins_module, "TOGETHER", True)
    same(run(system, on_gpu, 20, **options), run(system, on_cpu, 20, **options))


@pytest.mark.parametrize("term", ["bonds", "dmi and a curve", "types"])
def test_the_terms_in_a_thin_box(gpu, monkeypatch, term):
    # the potential computes copies of the atoms, and the sweeps run on the processor
    system = magnet(1)
    options = {"controls": [held(system)], "thermo": 5}
    on_gpu, on_cpu = (
        hamiltonian(term, field=(0.0, 3.0, 10.0), device=device)
        for device in ("cuda", "cpu")
    )
    same(run(system, on_gpu, 20, **options), run(system, on_cpu, 20, **options))
    monkeypatch.setattr(spins_module, "TOGETHER", True)
    same(run(system, on_gpu, 20, **options), run(system, on_cpu, 20, **options))


@pytest.mark.parametrize("repeat", [4, 1])
def test_an_anisotropy_by_type_of_atoms_that_move(gpu, monkeypatch, repeat):
    # one cell is thin: the potentials compute copies, the processor sweeps
    system = iron(repeat=repeat)
    system = system.with_columns(type=np.arange(len(system)) % 3 + 1)
    terms = {
        "anisotropy": [5e-3, 0.0, -8e-3],
        "axis": [(0, 0, 1), (1, 0, 0), (1, 1, 0)],
    }
    on_gpu = run(system, potential("cuda", **terms), 40)
    if repeat == 4:
        monkeypatch.setattr(spins_module, "BOARD", CUTOFF + SKIN)
    same(on_gpu, run(system, potential("cpu", **terms), 40))
    monkeypatch.setattr(spins_module, "BOARD", None)
    monkeypatch.setattr(spins_module, "TOGETHER", True)
    same(
        run(system, potential("cuda", **terms), 20),
        run(system, potential("cpu", **terms), 20),
    )


def test_a_restart_with_bonds_on_the_device(gpu, tmp_path):
    system, spin = magnet(3, seed=7), hamiltonian("all", device="cuda")
    options = {"controls": [held(system), SpinLangevin(200.0, 0.1, seed=5)]}
    whole = run(system, spin, 20, **options)[0]["magmoms"]
    path = tmp_path / "md.restart"
    with MolecularDynamics(system, spin, timestep=1e-3) as md:
        frames = md.iterate(
            20, save_every=10, restart=path, restart_every=10, **options
        )
        for frame in frames:
            if frame.info["timestep"] >= 20:
                break
        frames.close()
    again = MolecularDynamics.load(path, spin)
    assert again.step == 10
    again.resume()
    np.testing.assert_allclose(again.system["magmoms"], whole, atol=1e-11)
