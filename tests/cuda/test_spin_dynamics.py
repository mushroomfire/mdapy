# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamics of magnetic moments on the GPU against MDAPY's own on the
processor with the moments turned in the same order, the same equations: the
same trajectories to rounding in double precision; and what the dynamics
keeps over builds of the neighbor list. Skipped without the GPU part of MDAPY
or a device."""

import numpy as np
import pytest
from simulation.spin_terms import CUTOFF as CUTOFF_OF_TERMS
from simulation.spin_terms import TERMS, hamiltonian, held, magnet

import mdapy.simulation._spins as spins_module
from mdapy.build import build_crystal
from mdapy.calculators import Morse, Overlay, SpinHamiltonian, _gpu
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, SpinLangevin

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

A, B, D, CUTOFF = 0.01363, 0.2171, 1.841, 3.5
SKIN = 1.0  # of the dynamics


def iron(seed=0, repeat=8, tilt=0.6, spread=0.02, speed=1.0, bare=0.0):
    """bcc iron with tilted moments, its planes between the faces of the
    cells of the checkerboard, so that no atom changes cell in a short run;
    a share bare of the atoms without a moment."""
    rng = np.random.default_rng(seed)
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(repeat,) * 3)
    n = len(crystal)
    e = np.tile([0.0, 0.0, 1.0], (n, 1)) + tilt * rng.normal(size=(n, 3))
    e /= np.linalg.norm(e, axis=1)[:, None]
    e[rng.random(n) < bare] = 0.0
    return crystal.with_columns(
        magmoms=2.2 * e,
        positions=crystal["positions"] + 2.8665 / 4 + spread * rng.normal(size=(n, 3)),
        velocities=speed * rng.normal(size=(n, 3)),
    )


def potential(device, precision=None, **options):
    if device == "cuda":
        precision = precision or "double"
    spin = SpinHamiltonian(
        (A, B, D), CUTOFF, device=device, precision=precision, **options
    )
    morse = Morse(
        {"Fe": (0.4174, 1.3885, 2.845)},
        4.5,
        shift=True,
        device=device,
        precision=precision,
    )
    return Overlay([morse, spin])


def run(system, calculator, steps, thermo=None, **options):
    with MolecularDynamics(system, calculator, timestep=1e-3) as md:
        md.run(steps, thermo=thermo or steps // 4, **options)
        return md.system, md.thermo


def same(a, b):
    (sa, ta), (sb, tb) = a, b
    np.testing.assert_allclose(sa.box.matrix, sb.box.matrix, atol=1e-10)
    np.testing.assert_allclose(sa["positions"], sb["positions"], atol=1e-9)
    np.testing.assert_allclose(sa["velocities"], sb["velocities"], atol=1e-8)
    np.testing.assert_allclose(sa["magmoms"], sb["magmoms"], atol=1e-9)
    for name in ("total_energy", "magnetic_energy", "spin_temperature"):
        np.testing.assert_allclose(ta[name], tb[name], rtol=1e-8, atol=1e-8)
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
def test_the_runs_of_the_processor(monkeypatch, options):
    system = iron(bare=0.05)
    terms = {"anisotropy": 2e-3, "axis": (1, 1, 0), "field": (0.0, 3.0, 10.0)}
    on_gpu = run(system, potential("cuda", **terms), 40, **options)
    plain = run(system, potential("cpu", **terms), 40, **options)
    assert np.abs(plain[0]["magmoms"] - on_gpu[0]["magmoms"]).max() > 1e-7
    monkeypatch.setattr(spins_module, "BOARD", CUTOFF + SKIN)
    same(on_gpu, run(system, potential("cpu", **terms), 40, **options))
    sizes = np.linalg.norm(on_gpu[0]["magmoms"], axis=1)
    np.testing.assert_allclose(sizes[sizes > 0], 2.2, rtol=0, atol=1e-12)
    assert (sizes == 0).sum() == (np.linalg.norm(system["magmoms"], axis=1) == 0).sum()


def test_the_turn_of_lammps_on_the_device(monkeypatch):
    # the Cayley transform with the rate at the start of a turn
    monkeypatch.setattr(spins_module, "CAYLEY", True)
    monkeypatch.setattr(spins_module, "PASSES", 0)
    system = iron(seed=1)
    terms = {"anisotropy": 2e-3, "field": (0.0, 3.0, 10.0)}
    on_gpu = run(system, potential("cuda", **terms), 40)
    monkeypatch.setattr(spins_module, "BOARD", CUTOFF + SKIN)
    same(on_gpu, run(system, potential("cpu", **terms), 40))


def test_held_atoms_with_the_exchange_of_shells(monkeypatch):
    system = iron(spread=0.0, speed=0.0)
    hold = Hold(np.ones(len(system), dtype=bool))
    shells = ([2.4825, 2.8665], [0.02, 0.008])
    options = {"controls": [hold, SpinLangevin(300.0, 0.2, seed=2)]}
    on_gpu = run(system, SpinHamiltonian(shells, 3.0, device="cuda"), 40, **options)
    monkeypatch.setattr(spins_module, "BOARD", 3.0 + SKIN)
    same(on_gpu, run(system, SpinHamiltonian(shells, 3.0), 40, **options))


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_the_energy_over_builds_of_the_list(precision):
    # hot atoms, whose neighbor list is built again and again with a new
    # order of the sweeps: the total energy stays, the moments keep their size
    system = iron(seed=2, repeat=10, speed=6.0)
    calculator = potential("cuda", precision, anisotropy=1e-3, field=(0, 0, 5.0))
    with MolecularDynamics(system, calculator, timestep=1e-3) as md:
        md.run(600, thermo=20)
        thermo, final = md.thermo, md.system
    moved = np.abs(final["positions"] - system["positions"]).max()
    assert moved > 0.5  # more than half the skin: the list was built again
    energy = thermo["total_energy"].to_numpy()
    kinetic = thermo["kinetic_energy"].to_numpy()
    # (to what the step of the atoms keeps with the Morse potential alone)
    assert np.abs(energy - energy[0]).max() < 4e-3 * kinetic.mean()
    np.testing.assert_allclose(
        np.linalg.norm(final["magmoms"], axis=1), 2.2, rtol=0, atol=1e-12
    )
    assert thermo["magnetic_energy"].to_numpy().std() > 1e-3  # the two exchange energy


def test_the_moments_of_a_bath_on_the_device():
    # moments apart in a field at a temperature: the Langevin function
    crystal = build_crystal("sc", 5.0, elements="Fe", repeat=(12, 12, 12))
    n = len(crystal)
    system = crystal.with_columns(magmoms=np.tile([2.0, 0.0, 0.0], (n, 1)))
    field, t = 60.0, 150.0
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, field=(0, 0, field), device="cuda")
    with MolecularDynamics(system, spin, timestep=2e-3) as md:
        hold = Hold(np.ones(n, dtype=bool))
        md.run(3000, thermo=10, controls=[hold, SpinLangevin(t, 0.5, seed=3)])
        m = np.stack(md.thermo["magnetization"].to_numpy())[100:, 2] / 2.0
    from mdapy import units

    x = 2.0 * units.BOHR_MAGNETON * field / (units.BOLTZMANN * t)
    assert m.mean() == pytest.approx(1.0 / np.tanh(x) - 1.0 / x, abs=0.01)


WELL = (-0.075, 0.075 / (2 * 2.2**2))  # the energy of the size of a moment


@pytest.mark.parametrize(
    "bath",
    [
        {"damping": 0.1},
        {"damping": 0.1, "longitudinal": 100.0},
        {"damping": 0.0, "longitudinal": 100.0},
        {"damping": 0.1, "precession": False},
        {"damping": 0.0, "longitudinal": 100.0, "precession": False},
    ],
    ids=["sweeps", "sizes", "sizes alone", "no precession", "sizes, no precession"],
)
def test_the_noise_of_a_seed_goes_on_over_the_runs(tmp_path, bath):
    """The random fields and the random motion of the sizes of a seed are
    one sequence over the runs: a run in two parts on the device is the run,
    and so is one whose second part was finished from its restart file."""
    from mdapy.simulation.controls import Langevin

    system = iron(seed=2, repeat=6)
    calculator = potential("cuda", landau=WELL)
    everyone = np.ones(len(system), dtype=bool)

    def options():
        return {"controls": [SpinLangevin(300.0, seed=5, **bath),
                             Langevin(everyone, 300.0, damping=0.05, seed=6)]}  # fmt: skip

    def alike(a, b):
        np.testing.assert_allclose(a["magmoms"], b["magmoms"], atol=1e-9)
        np.testing.assert_allclose(a["positions"], b["positions"], atol=1e-9)
        np.testing.assert_allclose(a["velocities"], b["velocities"], atol=1e-8)

    with MolecularDynamics(system, calculator, timestep=1e-3) as md:
        md.run(60, **options())
        whole = md.system
    with MolecularDynamics(system, calculator, timestep=1e-3) as md:
        md.run(25, **options())
        md.run(35, **options())
        alike(md.system, whole)
    path = tmp_path / "md.restart"
    with MolecularDynamics(system, calculator, timestep=1e-3) as md:
        md.run(25, **options())
        frames = md.iterate(35, save_every=10, restart=path, restart_every=10,
                            **options())  # fmt: skip
        for frame in frames:
            if frame.info["timestep"] >= 45:
                break
        frames.close()
    again = MolecularDynamics.load(path, calculator)
    assert again.step == 35
    again.resume()
    alike(again.system, whole)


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
def test_moments_moved_together_as_on_the_processor(monkeypatch, options):
    # every moment at once, the same on the two: no order to follow
    monkeypatch.setattr(spins_module, "TOGETHER", True)
    system = iron(bare=0.05)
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


def test_the_two_schemes_and_a_restart_on_the_device(tmp_path):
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
def test_the_terms_of_each_bond_and_atom(monkeypatch, term):
    """The sweeps with a bath, and all the moments together, as on the processor."""
    system = magnet(6, bare=0.05)
    options = {
        "controls": [held(system), SpinLangevin((300.0, 500.0), 0.1, seed=2)],
        "thermo": 10,
    }
    reach = {} if term == "all" else {"field": (0.0, 3.0, 10.0)}
    on_gpu = hamiltonian(term, device="cuda", precision="double", **reach)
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
def test_the_terms_in_a_thin_box(monkeypatch, term):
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


def test_an_anisotropy_by_type_of_atoms_that_move(monkeypatch):
    system = iron()
    system = system.with_columns(type=np.arange(len(system)) % 3 + 1)
    terms = {
        "anisotropy": [5e-3, 0.0, -8e-3],
        "axis": [(0, 0, 1), (1, 0, 0), (1, 1, 0)],
    }
    on_gpu = run(system, potential("cuda", **terms), 40)
    monkeypatch.setattr(spins_module, "BOARD", CUTOFF + SKIN)
    same(on_gpu, run(system, potential("cpu", **terms), 40))
    monkeypatch.setattr(spins_module, "BOARD", None)
    monkeypatch.setattr(spins_module, "TOGETHER", True)
    same(
        run(system, potential("cuda", **terms), 20),
        run(system, potential("cpu", **terms), 20),
    )


def test_the_terms_over_more_builds_of_the_list():
    """An anisotropy by type stays with its atom as the device sorts the atoms: the
    magnetic energy is that of the calculator, and the total energy stays."""
    system = iron(seed=2, repeat=10, speed=6.0)
    system = system.with_columns(type=np.arange(len(system)) % 3 + 1)
    terms = {
        "anisotropy": [0.03, 0.0, -0.05],
        "axis": [(0, 0, 1), (1, 0, 0), (1, 1, 0)],
    }
    with MolecularDynamics(system, potential("cuda", **terms), timestep=1e-3) as md:
        md.run(400, thermo=20)
        thermo, final = md.thermo, md.system
    assert np.abs(final["positions"] - system["positions"]).max() > 0.5
    assert thermo["potential_energy"][-1] == pytest.approx(
        potential("cpu", **terms).compute(final).energy, rel=1e-9
    )
    energy = thermo["total_energy"].to_numpy()
    assert np.abs(energy - energy[0]).max() < 4e-3 * thermo["kinetic_energy"].mean()
