# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Electrons in a uniform vector potential on the GPU: the Hamiltonian at k in A
is that at k + A on the plane waves both have, and dH/dA the difference of it,
at Gamma too, where the projectors of l = 1 have a slope and no value; a step in
A is the exponential of its matrix; the momentum is the difference of the
energy with the bands kept; the energy at k in A is that at k + A. Through
laser_excitation: the work of the field is the energy gained, the error falls
with the square of the time step, nothing changes after the pulse; the
operations that keep the field give the whole mesh, for linear and circular
light; hot aluminium; PBE and both spins; fields so strong that the spectrum
moves by more than its margin; the current after a kick, of independent
electrons that of dielectric_function on the same mesh, Gamma in it; atoms that
move in the field and without it, which keep the energy; a run gone on from its folder is the run; what
is refused. The pulses, the files and the log are tested without the GPU in
tests/properties/test_laser.py."""

import math
import os

import numpy as np
import pytest

from mdapy import System, units
from mdapy.calculators import DFT
from mdapy.calculators._dft import calculator as calculator_of
from mdapy.calculators._dft import radial, scf
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties import _laser, _stopping
from mdapy.properties.electronic import (
    LaserPulse,
    electronic_structure,
    kick_spectrum,
    laser_excitation,
)

from dft import espresso, gpu, hamiltonians

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

FIELD = np.array([0.21, -0.13, 0.34])


def matrix(h):
    """The matrix of H on the plane waves of its k-point."""
    return h.apply(np.eye(len(h.miller), dtype=complex)).T


@pytest.fixture(scope="module")
def operator():
    """A Hamiltonian of Gaussian projectors, its cell and atoms."""
    h, a, grid, table, dij, positions, _ = hamiltonians.setup([0.0, 0.0, 0.0])
    local = np.random.default_rng(3).normal(size=tuple(grid))

    def make(k, field=(0, 0, 0)):
        h.set_vector_potential(list(field))
        h.set_k(list(k))
        h.set_potential(local)
        return h

    return make, a, grid, table, dij, positions, local


def test_the_hamiltonian_is_that_of_the_shifted_k(operator):
    make, a, *_, positions, _ = operator
    b = 2 * math.pi * np.linalg.inv(a).T
    k = np.array([0.125, -0.25, 0.375])
    shift = np.array([0.11, -0.07, 0.19])  # fractions of the reciprocal vectors
    h = make(k, shift @ b)
    waves, inside = np.array(h.miller), matrix(h)
    h = make(k + shift)
    others, outside = np.array(h.miller), matrix(h)
    where = {tuple(m): i for i, m in enumerate(others)}
    here = [i for i, m in enumerate(waves) if tuple(m) in where]
    there = [where[tuple(waves[i])] for i in here]
    assert 0.8 * len(waves) < len(here) < len(waves)
    np.testing.assert_allclose(
        inside[np.ix_(here, here)], outside[np.ix_(there, there)],
        atol=1e-11 * np.abs(outside).max(),
    )  # fmt: skip
    # and without the field it is again that of k
    np.testing.assert_array_equal(matrix(make(k)), matrix(make(k, (0, 0, 0))))


@pytest.mark.parametrize("k", [(0.0, 0.0, 0.0), (0.125, -0.25, 0.375)])
@pytest.mark.parametrize("field", [(0.0, 0.0, 0.0), tuple(FIELD)])
def test_the_velocity_is_the_derivative_by_the_field(operator, k, field):
    make, *_ = operator
    # small beside the steps of the tables, at whose points the slope jumps
    step = 1e-4
    for d in range(3):
        e = step * np.eye(3)[d]
        found = make(k, field)
        velocity = found.apply_velocity(np.eye(len(found.miller), dtype=complex), d).T
        ends = [
            matrix(make(k, np.asarray(field) + s * e)) for s in (1, -1, 2, -2)
        ]  # fmt: skip
        slope = (8 * (ends[0] - ends[1]) - (ends[2] - ends[3])) / (12 * step)
        np.testing.assert_allclose(velocity, slope, atol=2e-6 * np.abs(velocity).max())
        np.testing.assert_allclose(velocity, velocity.conj().T, atol=1e-12)


def test_a_step_is_the_exponential_of_the_matrix_in_the_field(operator):
    make, a, grid, table, dij, positions, _ = operator
    k, cutoff, dt = [0.125, -0.25, 0.375], 3.0, 0.7
    dij = 0.01 * dij
    kinds = np.array([0, 0], dtype=np.int32)
    miller, *_ = _dft.sphere(a, [0.0, 0.0, 0.0], 4 * cutoff, grid)
    g = np.linalg.norm(miller @ (2 * math.pi * np.linalg.inv(a).T), axis=1)
    local = (-3.0 * np.exp(-0.1 * g * g))[None]
    phases = np.exp(-2j * math.pi * (miller @ positions.T)).sum(axis=1)
    h = _dft.Hamiltonian(a, grid, cutoff, [table], [hamiltonians.ANGULAR], [dij],
                         radial.DQ, positions, kinds)  # fmt: skip
    rng = np.random.default_rng(0)
    fields = rng.normal(size=(40, 3)) * [0.1, 0.4, 1.0]
    fields *= 0.9 / np.linalg.norm(fields, axis=1).max()
    h.set_k(k)
    psi = rng.normal(size=(4, len(h.miller))) + 1j * rng.normal(size=(4, len(h.miller)))
    psi /= np.linalg.norm(psi, axis=1)[:, None]
    # of a weight so small that its density has no potential
    p = _dft.Propagation(
        a, list(grid), cutoff, 4 * cutoff, [table], [hamiltonians.ANGULAR], [dij],
        radial.DQ, positions, kinds, np.ones(2), np.zeros((2, 3)), np.array([k]),
        np.array([1e-13]), local, None, "lda_pw", 1, [np.ones(4)], bands=[psi],
    )  # fmt: skip
    exact = psi.T
    # jumps that move the spectrum by up to 4 hartree: its bounds are found again
    for i, field in enumerate(fields):
        p.advance(dt, middle=field.tolist(), end=(2 * field).tolist())
        assert p.vector_potential == pytest.approx((2 * field).tolist())
        h.set_vector_potential(field.tolist())
        h.set_k(k)
        h.set_potential(scf.on_grid(local[0] * phases, miller, grid))
        levels, vectors = np.linalg.eigh(matrix(h))
        exact = (vectors * np.exp(-1j * levels * dt)) @ (vectors.conj().T @ exact)
        np.testing.assert_allclose(p.bands(0), exact.T, atol=1e-9 * (i + 1))


@pytest.fixture(scope="module")
def silicon():
    """Two atoms of silicon displaced a little, arbitrary bands on two k-points,
    Gamma among them, and a function that starts them in a field."""
    pseudos = [read_upf(espresso.pseudo("Si_std.upf"))]
    h = 5.13
    cell = np.array([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])
    atoms = np.array([[0.0, 0, 0], [0.26, 0.24, 0.25]])
    cutoff = 6.0
    b = 2 * math.pi * np.linalg.inv(cell).T

    def start(field, kpoints, coefficients, functional="lda_pw"):
        grid = [24, 24, 24]
        ground = {"grid": grid, "kpoints": np.asarray(kpoints, float),
                  "weights": np.array([0.25, 0.75]), "occupations": np.ones((1, 2, 4))}  # fmt: skip
        p = scf.propagation(
            cell, atoms, [0, 0], pseudos, np.zeros((2, 3)), ground, cutoff, 4 * cutoff,
            bands=coefficients, functional=functional, field=1.0,
        )  # fmt: skip
        p.vector_potential = list(field)
        return p

    def waves(k):
        miller, *_ = _dft.sphere(cell, list(k), cutoff, [24, 24, 24])
        return np.array(miller)

    return start, waves, b


def low(miller, seed):
    """Four orthonormal bands of the plane waves of small Miller indices."""
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(4, len(miller))) + 1j * rng.normal(size=(4, len(miller)))
    c *= np.exp(-((miller**2).sum(axis=1)))
    q, _ = np.linalg.qr(c.T)
    return np.ascontiguousarray(q.T)


@pytest.mark.parametrize("functional", ["lda_pw", "pbe_pw"])
def test_the_momentum_is_the_derivative_of_the_energy(silicon, functional):
    start, waves, _ = silicon
    kpoints = [(0.0, 0.0, 0.0), (0.125, -0.25, 0.375)]
    bands = [low(waves(k), i) for i, k in enumerate(kpoints)]
    step = 1e-3
    for field in (np.zeros(3), FIELD):
        p = start(field, kpoints, bands, functional)
        now = p.measure(forces=False, momentum=True)
        assert "forces" not in now and "momentum" not in p.measure()
        slope = []
        for d in range(3):
            energies = []
            for s in (1, -1, 2, -2):
                p.vector_potential = list(field + s * step * np.eye(3)[d])
                energies.append(p.measure(forces=False)["energy"])
            slope.append((8 * (energies[0] - energies[1]) - (energies[2] - energies[3])) / (12 * step))  # fmt: skip
        assert np.linalg.norm(now["momentum"]) > 0.1
        np.testing.assert_allclose(now["momentum"], slope, atol=2e-7)


def test_a_constant_field_is_another_k_point(silicon):
    start, waves, b = silicon
    kpoints = np.array([(0.0, 0.0, 0.0), (0.125, -0.25, 0.375)])
    shift = np.array([0.11, -0.07, 0.19])
    bands, moved = [], []
    for i, k in enumerate(kpoints):
        # of the plane waves that both have
        both = {tuple(m) for m in waves(k)} & {tuple(m) for m in waves(k + shift)}
        shared = np.array([tuple(m) in both for m in waves(k)])
        c = np.zeros((4, len(shared)), complex)
        c[:, shared] = low(waves(k)[shared], i)
        bands.append(c)
        where = {tuple(m): i for i, m in enumerate(waves(k))}
        there = waves(k + shift)
        moved.append(np.array([c[:, where[tuple(m)]] if tuple(m) in where else np.zeros(4)
                               for m in there]).T.copy())  # fmt: skip
    inside = start(shift @ b, kpoints, bands).measure(momentum=True)
    outside = start(np.zeros(3), kpoints + shift, moved).measure(momentum=True)
    assert inside["energy"] == pytest.approx(outside["energy"], abs=1e-9)
    np.testing.assert_allclose(inside["momentum"], outside["momentum"], atol=1e-8)
    np.testing.assert_allclose(inside["forces"], outside["forces"], atol=1e-8)


# ---- through the calculator


@pytest.fixture(scope="module")
def folder():
    for element in ("Al", "Si"):
        espresso.pseudo(f"{element}_std.upf")
    return os.environ["MDAPY_PSEUDO_DIR"]


@pytest.fixture(scope="module")
def crystal():
    return fcc(5.431, "Si", [[0, 0, 0], [0.25, 0.25, 0.25]])


def fcc(a, element, basis=((0, 0, 0),)):
    """The primitive cell of a face-centred lattice, x, y and z the cube's."""
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    return System(np.asarray(basis) @ cell, cell, elements=[element] * len(basis))


def calculator(folder, **options):
    return DFT(170, **{"pseudopotentials": folder, "kpoints": (2, 2, 2), "functional": "lda_pw",
                       "smearing": "fixed", "sigma": 0.0, "tolerance": 1e-9, **options})  # fmt: skip


PULSE = LaserPulse(
    3.1, field=1.0, duration=0.003, polarization=(0, 0, 1), envelope="cos2"
)
SHORT = LaserPulse(6.0, field=1.0, duration=0.001, polarization=(0, 0, 1))


def test_the_work_is_the_energy_gained(folder, crystal, tmp_path):
    log = tmp_path / "log"
    runs = [
        laser_excitation(
            crystal,
            calculator(folder),
            PULSE,
            timestep=dt,
            after=0.0005,
            log=log if dt == 1e-5 else None,
        )  # fmt: skip
        for dt in (2e-5, 1e-5, 5e-6)
    ]
    off = [abs(r.work[-1] - r.energies[-1]) for r in runs]
    assert runs[2].energies[-1] > 1.0
    assert off[2] < 2e-4 * runs[2].energies[-1]
    assert off[0] > 3 * off[1] > 9 * off[2]
    a, b, c = (r.absorbed_energy for r in runs)
    assert abs(b - c) < 3e-4 * c and abs(a - c) > 2.5 * abs(b - c)
    for r in runs:
        beyond = r.times >= PULSE.duration
        assert np.ptp(r.energies[beyond]) < 2e-3 * r.energies[-1]
        assert r.absorbed_energy == pytest.approx(r.energies[beyond].mean() / 2)
        assert np.isnan(r.excited_electrons[1:][~beyond[1:]]).all()
        assert r.excited_electrons[0] == pytest.approx(0, abs=1e-8)
        assert not r.field[beyond].any()
        # along the field alone, by the symmetry
        assert np.abs(r.current[:, :2]).max() < 1e-10 * np.abs(r.current[:, 2]).max()
    left = runs[2].excited_electrons[-1]
    # each took a photon of 3.1 eV or more, or several
    assert 0.1 < left < runs[2].energies[-1] / 2.0
    rows = np.loadtxt(log)
    assert len(rows) == len(runs[1].times) - 1
    assert rows[:, 11].max() < 1e-6


@pytest.mark.parametrize("polarization", [(0, 0, 1), (1, 1j, 0), (1, 1, 1)])
def test_the_symmetry_gives_the_whole_mesh(folder, crystal, polarization):
    pulse = LaserPulse(6.0, field=2.0, duration=0.001, polarization=polarization)
    found = [
        laser_excitation(crystal, calculator(folder, symmetry=s), pulse, after=0.0002)
        for s in (None, False)
    ]
    a, b = found
    assert b.energies[-1] > 0.1
    np.testing.assert_allclose(a.energies, b.energies, atol=2e-5)
    np.testing.assert_allclose(
        a.current, b.current, atol=2e-5 * np.abs(b.current).max()
    )
    np.testing.assert_allclose(a.excited_electrons, b.excited_electrons, atol=2e-5)


def test_hot_aluminium(folder):
    metal = fcc(4.05, "Al")
    pulse = LaserPulse(1.55, field=1.0, duration=0.002, polarization=(0, 0, 1))
    dft = calculator(folder, kpoints=(3, 3, 3), smearing="fermi-dirac", sigma=0.1,
                     electron_temperature=12000)  # fmt: skip
    r = laser_excitation(metal, dft, pulse, after=0.0002, timestep=5e-6)
    largest = np.abs(r.energies).max()
    assert largest > 0.01
    assert np.abs(r.work - r.energies)[-1] < 1e-3 * largest
    assert r.excited_electrons[-1] >= 0


def test_the_bands_of_hot_electrons_are_enough(folder, monkeypatch):
    metal = fcc(4.05, "Al")
    dft = DFT(170, pseudopotentials=folder, kpoints=(2, 2, 2), functional="lda_pw",
              electron_temperature=25000)  # fmt: skip
    taken = dft._real_time(metal, field=np.array([[0, 0, 1.0]]))
    monkeypatch.setattr(calculator_of, "_hot_bands", lambda *_: 1)
    ground = dft._real_time_ground(taken)
    # more than the count without a temperature, which it starts from
    assert ground["occupations"].shape[-1] > 6
    assert ground["occupations"][..., -1].max() <= 1e-5
    monkeypatch.setattr(calculator_of, "_HOT_TRIES", 1)
    with pytest.raises(CalculationFailed, match="6 bands still leave"):
        dft._real_time_ground(taken)


def test_pbe_and_both_spins(folder, crystal):
    found = {
        (f, bool(m)): laser_excitation(
            crystal, calculator(folder, functional=f, magmoms=m), SHORT, after=0.0001
        )
        for f in ("lda_pw", "pbe_pw")
        for m in (None, {"Si": 0.0})
    }
    for f in ("lda_pw", "pbe_pw"):
        alone, both = found[f, False], found[f, True]
        assert np.abs(alone.energies).max() > 0.02
        assert abs(alone.work[-1] - alone.energies[-1]) < 2e-3 * alone.energies.max()
        np.testing.assert_allclose(both.energies, alone.energies, atol=1e-6)
        np.testing.assert_allclose(both.current, alone.current, atol=1e-6 * np.abs(alone.current).max())  # fmt: skip
    # another functional, another gain
    assert (
        abs(found["pbe_pw", False].energies[-1] - found["lda_pw", False].energies[-1])
        > 1e-5
    )


def test_a_moment_in_the_field(folder):
    """Aluminium with a moment that a smearing keeps: the spins differ."""
    metal = fcc(6.5, "Al")
    dft = calculator(folder, kpoints=(2, 2, 2), smearing="gaussian", sigma=0.05,
                     magmoms={"Al": 1.0})  # fmt: skip
    taken = dft._real_time(metal, field=np.array([[0, 0, 1.0]]), shift=True)
    ground = dft._real_time_ground(taken)
    up, down = ground["occupations"]
    assert np.abs(up - down).max() > 0.3
    r = laser_excitation(metal, dft, SHORT, after=0.0001, timestep=5e-6)
    assert np.abs(r.energies).max() > 0.02
    assert abs(r.work[-1] - r.energies[-1]) < 2e-3 * np.abs(r.energies).max()


def test_a_strong_field(folder, crystal):
    """A of 0.7 atomic units moves the spectrum by 2.5 hartree, the margin of
    its bounds is 0.5."""
    pulse = LaserPulse(1.55, field=2.0, duration=0.003, polarization=(0, 0, 1))
    assert pulse._largest() * _laser._POTENTIAL > 0.65
    r = laser_excitation(
        crystal, calculator(folder), pulse, after=0.0001, timestep=2e-5
    )
    assert abs(r.work[-1] - r.energies[-1]) < 0.02 * r.energies.max()


def test_gone_on_from_its_folder(folder, crystal, tmp_path, monkeypatch):
    dft = calculator(folder)
    options = {"after": 0.0001}
    whole = laser_excitation(crystal, dft, SHORT, **options)
    monkeypatch.setattr(_stopping, "_SAVE", -1.0)
    taken, calls = _laser._measured, []

    def stops(*arguments):
        calls.append(1)
        if len(calls) == 40:
            raise KeyboardInterrupt
        return taken(*arguments)

    monkeypatch.setattr(_laser, "_measured", stops)
    with pytest.raises(KeyboardInterrupt):
        laser_excitation(crystal, dft, SHORT, restart=tmp_path, **options)
    r = laser_excitation(crystal, dft, SHORT, restart=tmp_path, **options)
    assert len(calls) == 40 + len(whole.times) - 39
    np.testing.assert_allclose(r.energies, whole.energies, atol=1e-7)
    np.testing.assert_allclose(r.work, whole.work, atol=1e-7)
    np.testing.assert_allclose(r.excited_electrons, whole.excited_electrons, atol=1e-7)


def test_a_kick_of_independent_electrons(folder, crystal):
    """Every transition of the mesh through Gamma, against the sum over the
    bands."""
    dft = calculator(folder)
    w = np.linspace(0.5, 12.0, 47)
    r = kick_spectrum(crystal, dft, w, (0, 0, 1), sigma=0.3, interacting=False, shift=False)  # fmt: skip
    # nearly all that the cutoff has
    bands = electronic_structure(crystal, dft)
    s = bands.dielectric_function(w, mesh=(2, 2, 2), bands=90, sigma=0.3)
    expected = s.epsilon[:, 2, 2]
    np.testing.assert_allclose(r.epsilon.imag, expected.imag, atol=2e-3 * expected.imag.max())  # fmt: skip
    np.testing.assert_allclose(r.epsilon.real, expected.real, atol=5e-3 * np.abs(expected.real).max())  # fmt: skip
    # the electrons screen the kick
    follows = kick_spectrum(crystal, dft, w, (0, 0, 1), sigma=0.3, shift=False)
    assert np.abs(follows.epsilon - r.epsilon).max() > 1.0


def loose(crystal, speeds=None):
    """The crystal with one atom out of its place and a mass of 1 u, so that
    something happens within femtoseconds."""
    x = crystal["positions"].copy()
    x[0] += [0.15, 0.05, -0.05]
    s = crystal.with_columns(positions=x, mass=np.ones(2))
    return s if speeds is None else s.with_columns(velocities=speeds)


def test_atoms_that_move(folder, crystal):
    system = loose(crystal)
    runs = [
        laser_excitation(
            system, calculator(folder), PULSE, move_atoms=True, after=0.001, timestep=dt
        )  # fmt: skip
        for dt in (2e-5, 1e-5)
    ]
    off = [abs(r.work[-1] - r.energies[-1]) for r in runs]
    b = runs[1]
    kinetic = 0.5 * units.AMU_A2_PER_PS2_TO_EV * (b.velocities**2).sum(axis=(1, 2))
    assert kinetic[-1] > 0.02 and b.energies[-1] > 0.5
    assert off[1] < 1e-3 * b.energies[-1] and off[0] > 3 * off[1]
    assert np.ptp(b.energies[b.times >= PULSE.duration]) < 1e-3 * b.energies[-1]


# of a gain that is all error
@pytest.mark.filterwarnings("ignore:the work of the field")
def test_atoms_that_move_slowly_stay_on_their_ground_state(folder, crystal):
    """Without a field, of which one is so weak that it does nothing: what the
    atoms gain is what the ground state loses."""
    system = loose(crystal)
    dft = calculator(folder)
    weak = LaserPulse(3.1, field=1e-6, duration=0.004, polarization=(0, 0, 1))
    r = laser_excitation(system, dft, weak, move_atoms=True, shift=False, after=0.0)
    kinetic = 0.5 * units.AMU_A2_PER_PS2_TO_EV * (r.velocities**2).sum(axis=(1, 2))
    at = [dft.compute(system.with_columns(positions=r.positions[i])).energy for i in (0, -1)]  # fmt: skip
    assert kinetic[-1] > 0.03
    assert np.abs(r.energies).max() < 1e-4 * kinetic[-1]
    assert kinetic[-1] == pytest.approx(at[0] - at[1], rel=0.03)


def test_atoms_that_move_go_on(folder, crystal, tmp_path, monkeypatch):
    system = loose(crystal, np.array([[10.0, 0, 5.0], [0, -20.0, 0]]))
    given = {"after": 0.0001, "move_atoms": True, "corrections": 1}
    dft = calculator(folder)
    whole = laser_excitation(system, dft, SHORT, **given)
    monkeypatch.setattr(_stopping, "_SAVE", -1.0)
    taken, calls = _laser._measured, []

    def stops(*arguments):
        calls.append(1)
        if len(calls) == 40:
            raise KeyboardInterrupt
        return taken(*arguments)

    monkeypatch.setattr(_laser, "_measured", stops)
    with pytest.raises(KeyboardInterrupt):
        laser_excitation(system, dft, SHORT, restart=tmp_path, **given)
    r = laser_excitation(system, dft, SHORT, restart=tmp_path, **given)
    np.testing.assert_allclose(r.energies, whole.energies, atol=1e-7)
    np.testing.assert_allclose(r.positions, whole.positions, atol=1e-10)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"functional": "r2scan"}, "not the functional 'r2scan'"),
        ({"functional": "hse"}, "not the functional 'hse'"),
        ({"functional": "kdt16", "electron_temperature": 1e4}, "not the functional 'kdt16'"),
        ({"hubbard": {"Si": ("3P", 1.0)}}, "not hubbard"),
        ({"spin_orbit": True}, "not spin_orbit"),
        ({"magmoms": {"Si": (0, 0, 1.0)}}, "not noncollinear magmoms"),
        ({"charge": 1.0}, "not charge"),
        ({"electron_temperature": 40000}, "not an electron temperature of 34814 K or more"),
        ({"dipole_correction": 2}, "not dipole_correction"),
    ],
)  # fmt: skip
def test_calculators_it_refuses(folder, crystal, options, message):
    dft = calculator(folder, **{"smearing": "fermi-dirac", "sigma": 0.1, **options})
    with pytest.raises(InvalidParameter, match=message):
        laser_excitation(crystal, dft, SHORT)


def test_a_field_that_does_not_converge(folder, crystal):
    dft = calculator(folder, max_iterations=2)
    with pytest.raises(CalculationFailed, match="did not converge in 2 steps"):
        laser_excitation(crystal, dft, SHORT)


def test_what_the_propagation_refuses(silicon):
    start, waves, _ = silicon
    kpoints = [(0.0, 0.0, 0.0), (0.125, -0.25, 0.375)]
    bands = [low(waves(k), i) for i, k in enumerate(kpoints)]
    p = start(np.zeros(3), kpoints, bands)
    with pytest.raises(ValueError, match="a vector potential of numbers"):
        p.advance(0.1, middle=[math.nan, 0, 0], end=[0, 0, 0])
    with pytest.raises(ValueError, match="the bands of every spin and k-point"):
        p.excited(bands[:1])
    with pytest.raises(ValueError, match="bands of other plane waves or counts"):
        p.excited([bands[0][:2].copy(), bands[1]])
    p.vector_potential = [9.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="stop short of the sphere"):
        p.measure()
