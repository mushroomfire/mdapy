# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Self-consistent phonons: harmonic crystals, whose answer is exact; two atoms
bound by a polynomial, three oscillators whose self-consistent equation and exact
states are found by quadrature and by diagonalization; and EAM crystals."""

import numpy as np
import pytest

from mdapy import Box, System, units
from mdapy.build import build_crystal
from mdapy.calculators import EAM, Calculator, CalculatorResult
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.properties._gaussian import _expanded
from mdapy.properties._phonons import _supercell, _translated
from mdapy.properties.phonons import (
    force_constants,
    phonons,
    primitive_cell,
    self_consistent_phonons,
    thermal_phonons,
)
from mdapy.simulation import minimize

HBAR = units.PLANCK / (2 * np.pi)
Q = [[0.5, 0.5, 0.5], [0.5, 0, 0.5], [0.25, 0, 0.25], [0.5, 0.25, 0.75]]


class Harmonic(Calculator):
    """The harmonic crystal of force constants, with an energy at rest."""

    cutoff = 3.0
    implemented = frozenset({"energy", "forces"})

    def __init__(self, result, rest=-1.5):
        self.sites = _supercell(result.cell, result.supercell)
        moved = _translated(result.cell, result.supercell)
        self.matrix = _expanded(result.force_constants, moved)
        self.rest = rest

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        u = system.box.minimum_image(system["positions"] - self.sites["positions"])
        f = -(self.matrix @ u.reshape(-1))
        energy = self.rest * len(system) - 0.5 * f @ u.reshape(-1)
        return CalculatorResult(energy=energy, forces=f.reshape(-1, 3))


class Bond(Calculator):
    """Two atoms bound by a polynomial of each component of the difference of
    their displacements: k/2 d² + c d³ + l d⁴, with its own k, c and l."""

    cutoff = 3.0
    implemented = frozenset({"energy", "forces"})

    def __init__(self, cell, k, l, c=(0.0, 0.0, 0.0)):  # noqa: E741
        self.sites = cell["positions"]
        self.k, self.c, self.l = (np.broadcast_to(x, 3) for x in (k, c, l))

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        u = system.box.minimum_image(system["positions"] - self.sites)
        d = u[1] - u[0]
        energy = (0.5 * self.k * d**2 + self.c * d**3 + self.l * d**4).sum()
        f = -(self.k * d + 3 * self.c * d**2 + 4 * self.l * d**3)
        return CalculatorResult(energy=float(energy), forces=np.array([-f, f]))


MASS = 20.0  # of each atom, so that the difference has the mass 10
REDUCED = MASS / 2 * units.AMU_A2_PER_PS2_TO_EV  # eV ps²/Å²


def pair_cell(height=4.0, place=0.5):
    """Two atoms in a cubic cell, or in a polar tetragonal one."""
    cell = System(
        np.array([[0.0, 0.0, 0.0], [2.0, 2.0, place * height]]),
        np.diag([4.0, 4.0, height]),
        elements=["Ne", "Ar"],
    )
    return cell.with_columns(mass=np.array([MASS, MASS]))


def spread(constant, temperature, quantum=True):
    """The mean square of an oscillator and its free energy."""
    kt = units.BOLTZMANN * temperature
    omega = np.sqrt(constant / REDUCED)
    if not quantum:
        return kt / constant, kt * np.log(HBAR * omega / kt)
    if temperature == 0:
        return HBAR * omega / (2 * constant), HBAR * omega / 2
    x = HBAR * omega / kt
    return (
        HBAR * omega / (2 * constant) / np.tanh(x / 2),
        HBAR * omega / 2 + kt * np.log(-np.expm1(-x)),
    )


def self_consistent(k, c, quartic, temperature, quantum=True):
    """The self-consistent force constant, place and free energy of one
    component: of a Gaussian, <V''> = K and <V'> = 0."""
    constant, place = 5.0, 0.0
    for _ in range(20000):
        s, _ = spread(constant, temperature, quantum)
        slope = k * place + 3 * c * (place**2 + s) + 4 * quartic * place**3
        slope += 12 * quartic * place * s
        wanted = k + 6 * c * place + 12 * quartic * (place**2 + s)
        constant += 0.05 * (wanted - constant)
        place -= 0.05 * slope / constant
    s, free = spread(constant, temperature, quantum)
    square = place**2 + s
    cube = place**3 + 3 * place * s
    fourth = place**4 + 6 * place**2 * s + 3 * s**2
    energy = 0.5 * k * square + c * cube + quartic * fourth - 0.5 * constant * s
    return constant, place, free + energy


def exact(k, c, quartic, temperature):
    """The free energy of one component from the states on a fine grid."""
    x = np.linspace(-2.0, 2.0, 801)
    h = x[1] - x[0]
    # the kinetic energy of plane waves on the grid (Colbert and Miller, 1992)
    i = np.arange(len(x))
    apart = i[:, None] - i
    with np.errstate(divide="ignore"):
        kinetic = np.where(apart == 0, np.pi**2 / 3, 2.0 / apart.astype(float) ** 2)
    kinetic *= (-1.0) ** apart * HBAR**2 / (2 * REDUCED * h**2)
    states = np.linalg.eigvalsh(
        kinetic + np.diag(0.5 * k * x**2 + c * x**3 + quartic * x**4)
    )
    if temperature == 0:
        return states[0]
    kt = units.BOLTZMANN * temperature
    return states[0] - kt * np.log(np.exp(-(states - states[0]) / kt).sum())


@pytest.fixture(scope="module")
def copper():
    potential = EAM.zhou(["Cu"])
    start = build_crystal("fcc", 3.6, elements="Cu")
    cell = minimize(start, potential, cell="isotropic", max_force=1e-8).system
    return primitive_cell(cell), potential


@pytest.mark.parametrize("quantum", [True, False])
@pytest.mark.parametrize("temperature", [0.0, 40.0, 900.0])
def test_a_harmonic_crystal_is_a_fixed_point(copper, temperature, quantum):
    if temperature == 0 and not quantum:
        return  # classical atoms do not move at 0 K
    result = phonons(*copper, supercell=3)
    harmonic = Harmonic(result)
    found = self_consistent_phonons(
        result.cell,
        harmonic,
        temperature,
        supercell=3,
        num_frames=4,
        quantum=quantum,
    )
    assert found.converged and found.num_frames == 4
    assert found.effective_frames == pytest.approx(4)
    np.testing.assert_allclose(
        found.phonons.force_constants, result.force_constants, atol=1e-8
    )
    assert found.anharmonic_energy == pytest.approx(-1.5, abs=1e-9)
    assert found.free_energy_error < 1e-9
    assert found.stress is None and found.pressure is None
    if quantum:
        for mesh in (3, 8):  # 3: the wave vectors of the supercell
            free = result.thermal([temperature], mesh=mesh).free_energy[0]
            assert found.free_energy(mesh) == pytest.approx(free - 1.5, abs=1e-9)
        assert found.free_energy(None) == pytest.approx(found.free_energy(3), abs=1e-9)
    else:
        kt = units.BOLTZMANN * temperature
        nu = result.frequencies(
            np.stack(np.meshgrid(*[np.arange(3) / 3] * 3), -1).reshape(-1, 3)
        )
        free = kt * np.log(units.PLANCK * nu[nu > 1e-3] / kt).sum() / 27 - 1.5
        assert found.free_energy(None) == pytest.approx(free, abs=1e-9)


@pytest.mark.parametrize("quantum", [True, False])
@pytest.mark.parametrize(
    "k, temperature, tolerance",
    [
        (2.0, 0.0, 0.03),
        (2.0, 300.0, 0.03),
        (2.0, 3000.0, 0.06),
        (-1.0, 0.0, 0.2),  # a double well
        (-1.0, 300.0, 0.12),
        (-1.0, 1000.0, 0.12),
    ],
)
def test_quartic_oscillators(k, temperature, tolerance, quantum):
    if temperature == 0 and not quantum:
        return  # classical atoms do not move at 0 K
    cell, quartic = pair_cell(), 3.0
    found = self_consistent_phonons(
        cell,
        Bond(cell, k, quartic),
        temperature,
        supercell=1,
        quantum=quantum,
        tolerance=tolerance,
        num_frames=1000,
        max_rounds=40,
    )
    constant, _, free = self_consistent(k, 0.0, quartic, temperature, quantum)
    frequency = np.sqrt(constant / REDUCED) / (2 * np.pi)
    got = found.phonons.frequencies([0, 0, 0])
    assert found.converged
    np.testing.assert_allclose(
        got[3:], frequency, atol=4 * found.frequency_error + 0.01
    )
    here = 2 * found.free_energy(None) / 3  # of each of the three components
    margin = 2 / 3 * found.free_energy_error
    assert here == pytest.approx(free, abs=4 * margin + 1e-5)
    if quantum:
        assert free > exact(k, 0.0, quartic, temperature)
        assert here > exact(k, 0.0, quartic, temperature)


def test_atoms_find_their_mean_places():
    # the cubic term along z moves the atoms apart, and the symmetry allows it
    cell = pair_cell(height=5.0, place=0.45)
    k, c, quartic = np.array([3.0, 3.0, 2.0]), np.array([0.0, 0.0, -1.5]), 2.0
    found = self_consistent_phonons(
        cell, Bond(cell, k, quartic, c), 400.0, supercell=1, num_frames=1000
    )
    assert found.converged
    along = self_consistent(2.0, -1.5, quartic, 400.0)
    across = self_consistent(3.0, 0.0, quartic, 400.0)
    moved = found.phonons.cell["positions"] - cell["positions"]
    assert moved[1] - moved[0] == pytest.approx([0.0, 0.0, along[1]], abs=4e-3)
    assert along[1] > 0.03
    np.testing.assert_allclose(moved.sum(axis=0), 0.0, atol=1e-12)
    constants = np.diag(found.phonons.force_constants[1, 1])
    np.testing.assert_allclose(constants, [across[0], across[0], along[0]], rtol=0.02)
    free = 2 * across[2] + along[2]
    margin = 8 * found.free_energy_error
    assert 2 * found.free_energy(None) == pytest.approx(free, abs=margin)


def test_pressure_is_the_change_of_the_free_energy(copper):
    cell, potential = copper
    options = {"supercell": 3, "num_frames": 200, "tolerance": 0.01}
    here = self_consistent_phonons(cell, potential, 300.0, **options)
    free, volumes = [], []
    for scale in (0.995, 1.005):
        other = cell.with_box(cell.box.matrix * scale, scale_positions=True)
        found = self_consistent_phonons(other, potential, 300.0, **options)
        free.append(27 * found.free_energy(None))
        volumes.append(27 * other.box.volume)
    slope = -np.diff(free)[0] / np.diff(volumes)[0] * units.EV_PER_A3_TO_GPA
    assert here.pressure == pytest.approx(slope, abs=4 * here.pressure_error + 0.02)
    # the atoms at rest are without pressure: all of it is their motion
    assert here.pressure > 2.0
    np.testing.assert_allclose(
        here.stress, -here.pressure * np.eye(3), atol=5 * here.stress_error.max()
    )


class Even(Calculator):
    """A potential without its odd terms in the displacements of a supercell."""

    def __init__(self, potential, sites):
        # in units of the box, which the dynamics may turn
        self.sites = sites.box.to_fractional(sites["positions"])
        self.potential = potential
        self.cutoff, self.elements = potential.cutoff, potential.elements
        self.implemented = frozenset({"energy", "forces", "virial"})

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        u = system.box.to_fractional(system["positions"]) - self.sites
        u -= u[0]  # the crystal may drift
        u = (u - np.round(u)) @ system.box.matrix
        sites = self.sites @ system.box.matrix
        one, two = (
            self.potential.compute(
                system.with_columns(positions=sites + sign * u),
                ("energy", "forces", "virial"),
            )
            for sign in (1, -1)
        )
        return CalculatorResult(
            energy=0.5 * (one.energy + two.energy),
            forces=0.5 * (one.forces - two.forces),
            virial=0.5 * (one.virial + two.virial),
            volume=system.box.volume,
        )


def test_classical_ones_agree_with_molecular_dynamics(copper):
    # without odd terms the atoms of a weakly anharmonic crystal have a Gaussian
    # density; the odd terms lower the frequencies of the dynamics alone
    cell, potential = copper
    result = phonons(cell, potential, supercell=3)
    even = Even(potential, _supercell(cell, result.supercell))
    found = self_consistent_phonons(
        cell, even, 300.0, start=result, quantum=False, tolerance=0.01
    )
    moving = thermal_phonons(
        cell,
        even,
        300.0,
        supercell=3,
        pressure=None,
        timestep=0.002,
        production=10.0,
        equilibration=1.0,
    )
    q = [[1 / 3, 0, 1 / 3], [1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 3, 1 / 3]]
    ours, theirs = found.phonons.frequencies(q), moving.frequencies(q)
    shift = np.abs(ours - result.frequencies(q)).max()
    assert np.abs(ours - theirs).max() < 0.1 * shift
    assert shift > 0.1


def test_bcc_magnesium_is_bound_by_its_vibrations():
    potential = EAM.zhou(["Mg"])
    start = build_crystal("bcc", 3.57, elements="Mg")
    cell = minimize(start, potential, cell="isotropic", max_force=1e-8).system
    cell = primitive_cell(cell)
    n_point = [0, 0, 0.5]
    assert phonons(cell, potential, supercell=4).frequencies(n_point)[0] < -0.9
    found = self_consistent_phonons(cell, potential, 300.0, supercell=4)
    assert found.converged
    assert found.phonons.frequencies(n_point)[0] > 1.0
    # the free energy of the rounds comes down to that of the last one
    free = found.history["free_energy"]
    assert free[0] > free[-1] + 0.005
    assert free.min() > found.free_energy(None) - 5 * found.free_energy_error
    assert len(found.history["change"]) * 100 == found.num_frames
    assert (
        repr(found)
        == f"SelfConsistentPhonons(300 K, quantum, {found.num_frames} frames)"
    )


def test_seeds_and_errors(copper):
    cell, potential = copper
    options = {"supercell": 2, "max_rounds": 1}

    def run(seed, frames, start):
        return self_consistent_phonons(
            cell, potential, 800.0, seed=seed, num_frames=frames, start=start, **options
        )

    start = self_consistent_phonons(
        cell, potential, 800.0, supercell=2, num_frames=400, tolerance=0.01
    ).phonons
    one, same, other = (run(seed, 40, start) for seed in (3, 3, 4))
    assert (one.phonons.force_constants == same.phonons.force_constants).all()
    assert one.free_energy() == same.free_energy()
    assert one.free_energy() != other.free_energy()
    # the scatter of many runs is what the errors say, and falls as 1/sqrt(frames)
    scatter = []
    for frames in (40, 160):
        runs = [run(seed, frames, start) for seed in range(20)]
        free = np.array([r.free_energy(None) for r in runs])
        said = np.sqrt(np.mean([r.free_energy_error**2 for r in runs]))
        assert 0.6 < free.std(ddof=1) / said < 1.6
        nu = np.array([r.phonons.frequencies(Q) for r in runs])
        scatter.append(np.sqrt(nu.var(axis=0, ddof=1).mean()))
        said = np.sqrt(np.mean([r.frequency_error**2 for r in runs]))
        assert 0.5 < scatter[-1] / said < 1.6
    assert 1.5 < scatter[0] / scatter[1] < 2.7


def test_supercells_of_a_temperature(copper):
    cell, potential = copper
    result = phonons(cell, potential, supercell=3)
    sites = _supercell(cell, result.supercell)["positions"]
    for quantum, temperature in ((True, 0.0), (True, 300.0), (False, 300.0)):
        frames = result.thermal_supercells(
            temperature, count=500, quantum=quantum, seed=5
        )
        assert len(frames) == 1000
        moves = np.array([f["positions"] for f in frames]) - sites
        np.testing.assert_allclose(moves[0::2], -moves[1::2], atol=1e-12)
        np.testing.assert_allclose(moves.mean(axis=1), 0.0, atol=1e-12)
        got = (moves**2).mean()
        if quantum:
            wanted = result.thermal_displacements([temperature], mesh=3)[0, 0]
            assert got == pytest.approx(np.trace(wanted) / 3, rel=0.02)
        else:
            harmonic = Harmonic(result, rest=0.0)
            energy = np.mean([harmonic.compute(f).energy for f in frames])
            kt = units.BOLTZMANN * temperature
            assert energy == pytest.approx(1.5 * 26 * kt, rel=0.02)
    # frames and force_constants alone take the same step
    frames = [
        f.with_columns(forces=potential.compute(f, ("forces",)).forces)
        for f in result.thermal_supercells(300.0, count=50, seed=1)
    ]
    step = force_constants(cell, frames).phonons()
    found = self_consistent_phonons(
        cell, potential, 300.0, start=result, max_rounds=1, seed=1
    )
    assert not found.converged and "not converged" in repr(found)
    np.testing.assert_allclose(
        found.phonons.force_constants, step.force_constants, atol=1e-6
    )


def test_wrong_supercells_of_a_temperature(copper):
    cell, potential = copper
    result = phonons(cell, potential, supercell=2)
    for options in (
        {"temperature": -1.0},
        {"temperature": np.nan},
        {"temperature": 0.0, "quantum": False},
        {"temperature": 1.0, "count": 0},
        {"temperature": 1.0, "count": True},
    ):
        with pytest.raises(InvalidParameter):
            result.thermal_supercells(**options)
    with pytest.raises(InvalidParameter, match="two atoms"):
        phonons(cell, potential, supercell=1).thermal_supercells(1.0)
    soft = type(result)(cell, result.supercell, -result.force_constants, np.ones(1))
    with pytest.raises(InvalidParameter, match="imaginary"):
        soft.thermal_supercells(300.0)


def test_wrong_input(copper):
    cell, potential = copper

    def run(cell=cell, potential=potential, temperature=300.0, **options):
        return self_consistent_phonons(
            cell, potential, temperature, **{"supercell": 2, **options}
        )

    class Forces(Bond):
        implemented = frozenset({"forces"})

    pair = pair_cell()
    result = phonons(cell, potential, supercell=2)
    wrong = [
        ({"potential": "Cu"}, "calculator"),
        ({"cell": pair, "potential": Forces(pair, 1.0, 0.0)}, "energies"),
        ({"cell": cell.with_box(Box(cell.box.matrix, pbc=[1, 1, 0]))}, "periodic"),
        ({"temperature": -1.0}, "negative"),
        ({"temperature": 0.0, "quantum": False}, "classical"),
        ({"num_frames": 5}, "even"),
        ({"num_frames": 2}, "even"),
        ({"max_rounds": 0}, "max_rounds"),
        ({"seed": -1}, "seed"),
        ({"tolerance": 0.0}, "tolerance"),
        ({"supercell": 1}, "two atoms"),
        ({"supercell": 3, "start": result}, "start"),
        ({"symmetry": False, "supercell": 3, "num_frames": 4}, "num_frames"),
        ({"cell": pair, "potential": Bond(pair, 0.0, 0.0), "supercell": 1}, "bind"),
    ]
    for options, message in wrong:
        with pytest.raises(InvalidParameter, match=message):
            run(**options)
    with pytest.raises(InvalidParameter, match="mesh"):
        run(num_frames=4, max_rounds=1).free_energy(0)
    # without a supercell, one twice as thick as the cutoff
    large = run(num_frames=4, max_rounds=1, supercell=None)
    assert (large.phonons.supercell == phonons(cell, potential).supercell).all()
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        run(cancel=token)
    token, seen = CancelToken(), []

    def progress(done, total):
        seen.append((done, total))
        if done == 3:
            token.cancel()

    with pytest.raises(Cancelled):
        run(progress=progress, cancel=token, max_rounds=2)
    assert seen == [(1, 200), (2, 200), (3, 200)]


def test_imaginary_frequencies_between_the_wave_vectors(copper):
    # a supercell of 2 has the frequencies at its own wave vectors alone
    found = self_consistent_phonons(
        *copper, 300.0, supercell=2, num_frames=4, max_rounds=1
    )
    constants = found.phonons.force_constants.copy()
    soft = type(found.phonons)(
        found.phonons.cell, found.phonons.supercell, -constants, np.ones(1)
    )
    object.__setattr__(found, "phonons", soft)
    with pytest.raises(InvalidParameter, match="larger supercell"):
        found.free_energy()
    assert np.isfinite(found.free_energy(None))
