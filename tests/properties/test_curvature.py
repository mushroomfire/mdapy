# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The curvature of the free energy of self-consistent phonons, against finite
differences of the free energy of crystals whose potential is a polynomial of
fourth degree. Its means over a Gaussian are exact, so that the self-consistent
equation is solved to the last digits with the atoms at any places."""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from mdapy import System, units
from mdapy.build import build_crystal
from mdapy.calculators import EAM, Calculator, CalculatorResult
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.properties import _curvature as module
from mdapy.properties import _self_consistent
from mdapy.properties._gaussian import _expanded, _Gaussian
from mdapy.properties._phonons import _supercell, _translated
from mdapy.properties.phonons import (
    Phonons,
    primitive_cell,
    self_consistent_phonons,
    thermal_phonons,
)
from mdapy.simulation import minimize

HBAR = units.PLANCK / (2 * np.pi)
MASSES = np.array([20.0, 8.0, 8.0])
MATRIX = np.diag([2, 2, 1])


def crystal():
    """Three atoms in a tetragonal cell: A at a corner, and two B whose height
    the symmetry leaves free."""
    a, c = 3.0, 6.0
    positions = [[0.0, 0.0, 0.0], [a / 2, a / 2, 0.2 * c], [a / 2, a / 2, 0.8 * c]]
    cell = System(np.array(positions), np.diag([a, a, c]), elements=["Ti", "O", "O"])
    return cell.with_columns(mass=MASSES)


class Quartic(Calculator):
    """A crystal whose energy is a polynomial of fourth degree of the
    displacements in its supercell: springs, and products of the lengthenings of
    bonds and of the sides of triangles."""

    cutoff = 3.0
    implemented = frozenset({"energy", "forces"})

    def __init__(self, soft=0.0, cubic=1.0, quartic=1.0):
        self.cell = crystal()
        self.sites = _supercell(self.cell, MATRIX)
        size = 3 * len(self.sites)
        self.first = np.zeros(size)
        self.second = np.zeros((size, size))
        self.third = np.zeros((size,) * 3)
        self.fourth = np.zeros((size,) * 4)
        box, x = self.sites.box, self.sites["positions"]
        count = len(x)

        def bond(i, j, along=None):
            """The part of u_j - u_i along the bond or an axis."""
            form = np.zeros((count, 3))
            r = box.minimum_image((x[j] - x[i])[None])[0]
            e = r / np.linalg.norm(r) if along is None else np.eye(3)[along]
            form[j] += e
            form[i] -= e
            return form.reshape(-1)

        def add(weight, *forms):
            tensor = getattr(self, ("second", "third", "fourth")[len(forms) - 2])
            letters = "abcd"[: len(forms)]
            here = np.flatnonzero(np.abs(forms).sum(axis=0))
            tensor[np.ix_(*[here] * len(forms))] += weight * np.einsum(
                ",".join(letters) + "->" + letters, *(form[here] for form in forms)
            )

        def near(i, j, length):
            r = box.minimum_image((x[j] - x[i])[None])[0]
            return abs(np.linalg.norm(r) - length) < 1e-6

        ab, bb, aa = np.sqrt(4.5 + 1.2**2), 2.4, 3.0
        kind = np.arange(count) % 3 > 0
        for i, j in itertools.combinations(range(count), 2):
            axes = [bond(i, j, k) for k in range(3)]
            s = bond(i, j)
            if near(i, j, ab) and kind[i] != kind[j]:
                add(1.5, s, s)
                add(-2.0 * cubic, s, s, s)
                add(2.5 * quartic, s, s, s, s)
                for d in axes:
                    add(0.15 - soft, d, d)
                    add(-0.5 * cubic, s, d, d)
                    for e in axes:
                        add(0.6 * quartic, d, d, e, e)
            elif near(i, j, bb) and kind[i] and kind[j]:
                add(1.0, s, s)
                add(-1.5 * cubic, s, s, s)
                add(1.0 * quartic, s, s, s, s)
                for k in range(count):
                    if not kind[k] and near(i, k, ab) and near(j, k, ab):
                        one, two = bond(i, k), bond(j, k)
                        add(1.2 * cubic, s, one, two)
                        add(0.8 * quartic, one, one, two, two)
                        add(-0.4 * quartic, s, s, one, two)
            elif near(i, j, aa):
                for d in axes:
                    add(0.2, d, d)
        # the derivatives of the products
        self.second, self.third, self.fourth = (
            sum(tensor.transpose(p) for p in itertools.permutations(range(tensor.ndim)))
            for tensor in (self.second, self.third, self.fourth)
        )

    def held(self, temperature):
        """The same crystal with constant forces that keep the mean places of the
        atoms where they are."""
        self.first = -solved(self, np.zeros(len(self.first)), temperature, True)[1]
        return self

    def at(self, u):
        """The energy and its first and second derivatives at displacements."""
        two = self.third @ u
        one, three = two @ u, self.fourth @ u @ u
        energy = self.first @ u + u @ self.second @ u / 2 + u @ one / 6
        energy += u @ three @ u / 24
        slope = self.first + self.second @ u + one / 2 + three @ u / 6
        return energy, slope, self.second + two + three / 2

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        u = system.box.minimum_image(system["positions"] - self.sites["positions"])
        energy, slope, _ = self.at(u.reshape(-1))
        return CalculatorResult(energy=float(energy), forces=-slope.reshape(-1, 3))


def solved(potential, places, temperature, quantum, start=None):
    """The self-consistent force constants with the atoms displaced by
    ``places``: the free energy, the mean slope of the energy, the force
    constants and the covariance, all exact."""
    root = np.sqrt(np.repeat(np.tile(MASSES, 4), 3))
    rest, slope, second = potential.at(places)
    together = np.tile(np.eye(3), (len(root) // 3, 1))
    full = potential.second + 5 * np.eye(len(root)) if start is None else start
    full = full - full @ together @ together.T * 3 / len(root)
    kt = units.BOLTZMANN * temperature
    for _ in range(2000):
        values, vectors = np.linalg.eigh(full / np.outer(root, root))
        kept = np.abs(values) > 1e-9  # without the translations
        values, vectors = values[kept], vectors[:, kept]
        values = np.abs(values)  # of a step that went too far
        quanta = HBAR * np.sqrt(values / units.AMU_A2_PER_PS2_TO_EV)
        if not quantum:
            squares, free = kt / values, kt * np.log(quanta / kt)
        elif temperature == 0:
            squares, free = quanta / (2 * values), quanta / 2
        else:
            squares = quanta / (2 * values) / np.tanh(quanta / (2 * kt))
            free = quanta / 2 + kt * np.log(-np.expm1(-quanta / kt))
        half = vectors * np.sqrt(squares) / root[:, None]
        covariance = half @ half.T
        bent = np.tensordot(potential.fourth, covariance, 2)
        wanted = second + bent / 2
        change = np.abs(wanted - full).max()
        if change < 1e-13:
            break
        full = full + 0.7 * (wanted - full)
    energy = rest + (second * covariance).sum() / 2 + (bent * covariance).sum() / 8
    energy += free.sum() - (full * covariance).sum() / 2
    slope = slope + np.tensordot(potential.third, covariance, 2) / 2 + bent @ places / 2
    return energy, slope, full, covariance


def settled(potential, temperature, quantum):
    """The mean places of the atoms, where the mean slope vanishes, and the
    self-consistent force constants there."""
    # the symmetry leaves the height of the B atoms free, which the secant finds
    free = np.zeros((12, 3))
    free[1::3, 2], free[2::3, 2] = 1.0, -1.0
    free = free.reshape(-1)
    height, last, full = 0.0, None, None
    for _ in range(50):
        _, slope, full, _ = solved(potential, height * free, temperature, quantum, full)
        if np.abs(slope).max() < 1e-12:
            break
        here = height, slope @ free
        stiff = 8.0 if last is None else (here[1] - last[1]) / (height - last[0])
        height, last = height - here[1] / stiff, here
    assert np.abs(slope).max() < 1e-12
    assert np.linalg.eigvalsh(full)[0] > -1e-9
    return height * free, full


def rows_of(full):
    """The force constants of a result from those between all atoms."""
    return full[:9].reshape(3, 3, 12, 3).transpose(0, 2, 1, 3)


def exact_result(potential, temperature, quantum, symmetry=None, **options):
    """A result of ``self_consistent_phonons`` with its random error taken out:
    its frames, with the exact force constants and places."""
    options = {"num_frames": 100, "max_rounds": 1, **options}
    found = self_consistent_phonons(
        potential.cell,
        potential,
        temperature,
        supercell=MATRIX,
        quantum=quantum,
        symmetry=symmetry,
        **options,
    )
    places, full = settled(potential, temperature, quantum)
    here = found.phonons.cell["positions"] - potential.cell["positions"]
    moves = found._samples.moves + np.tile(here, (4, 1)) - places.reshape(-1, 3)
    problem = _self_consistent._Problem(potential.cell, MATRIX, symmetry)
    parameters = problem.of(rows_of(full))
    np.testing.assert_allclose(problem.full(parameters), full, atol=1e-10)
    samples = replace(found._samples, parameters=parameters, moves=moves)
    return replace(found, _samples=samples), places, full


def slopes(potential, places, temperature, quantum, full):
    """(9, 36) the change of the mean slope of the energy, at the
    self-consistent force constants, with each coordinate of the cell."""

    def quotient(i, h):
        moved = np.eye(36)[i] * h
        one, two = (
            solved(potential, places + sign * moved, temperature, quantum, full)[1]
            for sign in (1, -1)
        )
        return (one - two) / (2 * h)

    return np.array([(4 * quotient(i, 2e-3) - quotient(i, 4e-3)) / 3 for i in range(9)])


# a crystal bound at rest, one that only its vibrations bind, and one whose
# self-consistent phonons are real where it is not stable
CASES = [
    (Quartic(), 0.0, True),
    (Quartic(), 300.0, False),
    (Quartic(0.25, 1.5, 1.5), 0.0, True),
    (Quartic(0.25, 1.5, 1.5), 300.0, True),
    (Quartic(0.25, 1.5, 1.5), 300.0, False),
    (Quartic(0.25, 5.0, 2.0).held(300.0), 300.0, True),
]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_against_differences_of_the_free_energy(case):
    potential, temperature, quantum = CASES[case]
    result, places, full = exact_result(potential, temperature, quantum)
    found = result.curvature(2.95, 2.95)
    ours = found.phonons.force_constants
    options = places, temperature, quantum, full
    wanted = rows_of(slopes(potential, *options))
    np.testing.assert_allclose(ours, wanted, atol=2e-7 if case < 5 else 1e-5)
    # of all atoms, along any direction: the free energy itself
    moved = _translated(potential.cell, MATRIX)
    every = _expanded(ours, moved)
    direction = np.random.default_rng(1).normal(size=36)
    h = 4e-3 / np.linalg.norm(direction)
    free = [
        solved(potential, places + k * h * direction, *options[1:])[0]
        for k in (-2, -1, 0, 1, 2)
    ]
    second = np.array([-1, 16, -30, 16, -1]) @ free / (12 * h**2)
    assert direction @ every @ direction == pytest.approx(second, rel=1e-5)
    # both terms count
    change = np.abs(wanted - rows_of(full)).max()
    fourth = np.abs(found.bubble.force_constants - wanted).max()
    assert change > 0.1 and fourth > 0.02 * change
    # exchange of the atoms, and no force when all move together
    np.testing.assert_allclose(every, every.T, atol=1e-10)
    np.testing.assert_allclose(ours.sum(axis=1), 0.0, atol=1e-10)
    if case == 5:
        assert np.linalg.eigvalsh(full)[3] > 0.5
        lowest = found.squared_frequencies(found.wave_vectors)[0].min()
        assert lowest < -20.0


def test_weak_anharmonicity():
    """The bubble, the loop and the tadpole of perturbation theory, with the
    differences of the frequencies and the occupations of the modes."""
    temperature = 300.0
    _, _, _, start = solved(
        Quartic(cubic=0.0, quartic=0.0), np.zeros(36), temperature, True
    )
    left = []
    for size in (0.1, 0.05):
        potential = Quartic(cubic=size, quartic=size**2)
        found = exact_result(potential, temperature, True)[0].curvature(2.95, 2.95)
        root = np.sqrt(np.repeat(np.tile(MASSES, 4), 3))
        values, vectors = np.linalg.eigh(potential.second / np.outer(root, root))
        omega = np.sqrt(values[3:] / units.AMU_A2_PER_PS2_TO_EV)
        modes = vectors[:, 3:] / root[:, None]
        kt = units.BOLTZMANN * temperature
        n = 1 / np.expm1(HBAR * omega / kt)
        apart = omega[:, None] - omega
        same = np.abs(apart) < 1e-6
        slope = -HBAR / kt * n * (n + 1)
        ratio = (n[:, None] - n) / np.where(same, 1.0, apart)
        ratio = np.where(same, slope, ratio)
        pairs = ratio - (n[:, None] + n + 1) / (omega[:, None] + omega)
        pairs *= HBAR / units.AMU_A2_PER_PS2_TO_EV**2 / (4 * np.outer(omega, omega))
        third = modes.T @ potential.third @ modes
        bubble = np.einsum("amn,mn,bmn->ab", third, pairs, third)
        loop = 0.5 * np.tensordot(potential.fourth, start, 2)
        pull = 0.5 * np.tensordot(potential.third, start, 2)
        moved = -np.linalg.pinv(potential.second, rcond=1e-9) @ pull
        tadpole = potential.third @ moved
        wanted = rows_of(potential.second + bubble + loop + tadpole)
        left.append(np.abs(found.phonons.force_constants - wanted).max())
        assert left[-1] < 0.02 * np.abs(bubble).max()
    # what is left is of the next order, the fourth power of the size
    assert left[0] / left[1] == pytest.approx(16, rel=0.1)


def test_without_symmetry():
    potential = CASES[2][0]
    one, two = (
        exact_result(potential, 300.0, True, symmetry, num_frames=count)[0].curvature(
            2.95, 2.95
        )
        for symmetry, count in ((None, 100), (False, 200))
    )
    np.testing.assert_allclose(
        one.phonons.force_constants, two.phonons.force_constants, atol=1e-8
    )
    assert two.constants.parameters_fourth > 5 * one.constants.parameters_fourth


def test_with_random_errors():
    """The whole calculation, with the errors it says."""
    potential, temperature, quantum = CASES[3]
    found = self_consistent_phonons(
        potential.cell,
        potential,
        temperature,
        supercell=MATRIX,
        quantum=quantum,
        num_frames=400,
        tolerance=0.03,
    )
    assert found.converged
    curvature = found.curvature(2.95, 2.95)
    places, full = settled(potential, temperature, quantum)
    exact = rows_of(slopes(potential, places, temperature, quantum, full))
    exact = Phonons(potential.cell, MATRIX, exact, MASSES)
    q = curvature.wave_vectors
    assert q.shape == (4, 3) and (q[0] == 0).all()
    squares, errors = curvature.squared_frequencies(q)
    wanted = exact.frequencies(q) * np.abs(exact.frequencies(q))
    ratio = (squares - wanted)[0, 3:] / errors[0, 3:]
    assert np.sqrt(np.mean(ratio**2)) < 2.5
    here = found.phonons.frequencies(q) - curvature.phonons.frequencies(q)
    assert np.abs(here).max() > 3 * curvature.frequency_error
    assert 0.3 < curvature.frequency_error / found.frequency_error < 3
    # the averaged derivatives are those of the energy at the mean places
    third = potential.third + potential.fourth @ places
    third = third.reshape(12, 3, 12, 3, 12, 3).transpose(0, 2, 4, 1, 3, 5)[:3]
    constants = curvature.constants
    np.testing.assert_allclose(constants.third, third, atol=0.05 * np.abs(third).max())
    assert (constants.second == found.phonons.force_constants).all()
    assert (constants.cutoff_third, constants.cutoff_fourth) == (2.95, 2.95)
    assert len(constants.fourth) == 273
    assert repr(curvature) == "FreeEnergyCurvature(300 K, quantum, fourth order)"


@pytest.fixture(scope="module")
def copper():
    potential = EAM.zhou(["Cu"])
    start = build_crystal("fcc", 3.6, elements="Cu")
    cell = minimize(start, potential, cell="isotropic", max_force=1e-8).system
    return primitive_cell(cell), potential


def test_a_harmonic_crystal_gives_itself():
    potential = Quartic(cubic=0.0, quartic=0.0)
    for temperature, quantum in ((0.0, True), (300.0, True), (300.0, False)):
        found = self_consistent_phonons(
            potential.cell,
            potential,
            temperature,
            supercell=MATRIX,
            quantum=quantum,
            num_frames=100,
        )
        for cutoffs in ((2.95,), (2.95, 2.95)):
            result = found.curvature(*cutoffs)
            np.testing.assert_allclose(
                result.phonons.force_constants,
                found.phonons.force_constants,
                atol=1e-8,
            )
            assert result.frequency_error < 1e-6
        assert result.quantum is quantum and result.temperature == temperature


def test_classical_ones_agree_with_molecular_dynamics(copper):
    # the classical density of the atoms holds the curvature of the free energy:
    # to first order in the temperature, the dynamics have these frequencies,
    # which the self-consistent ones miss
    cell, potential = copper
    found = self_consistent_phonons(
        cell, potential, 300.0, supercell=3, quantum=False, tolerance=0.01
    )
    moving = thermal_phonons(
        cell,
        potential,
        300.0,
        supercell=3,
        pressure=None,
        timestep=0.001,
        production=15.0,
        equilibration=1.0,
    )
    q = [[1 / 3, 0, 1 / 3], [1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 3, 1 / 3]]
    apart = [
        np.sqrt(np.mean((p.frequencies(q) - moving.frequencies(q)) ** 2))
        for p in (found.phonons, found.curvature(3.7).phonons)
    ]
    assert apart[0] > 0.08
    assert apart[1] < 0.3 * apart[0]


def test_seeds_and_errors(copper):
    cell, potential = copper
    start = self_consistent_phonons(
        cell, potential, 800.0, supercell=3, num_frames=400, tolerance=0.02
    ).phonons
    q = [[1 / 3, 0, 1 / 3], [1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 3, 1 / 3]]
    squares, errors = [], []
    for seed in range(20):
        run = self_consistent_phonons(
            cell,
            potential,
            800.0,
            supercell=3,
            start=start,
            num_frames=40,
            max_rounds=1,
            seed=seed,
        ).curvature(2.6)
        values, said = run.squared_frequencies(q)
        squares.append(values)
        errors.append(said)
    assert run.bubble is run.phonons and "third order" in repr(run)
    scatter = np.var(squares, axis=0, ddof=1)
    ratio = np.sqrt(np.mean(scatter / np.mean(np.square(errors), axis=0)))
    assert 0.6 < ratio < 1.6


def test_equal_frequencies():
    """The change of the covariance at frequencies that nearly agree goes over
    to that at equal ones, and to the classical one at high temperatures."""
    masses, count = np.full(3, 20.0), 9
    constants = np.random.default_rng(1).normal(size=(count, count))
    constants = constants @ constants.T + np.eye(count)
    together = np.tile(np.eye(3), (3, 3)) / 3
    constants = (np.eye(count) - together) @ constants @ (np.eye(count) - together)
    for temperature in (0.0, 100.0, 1e5):
        density = _Gaussian(constants, masses, temperature, True)
        values = density.values
        for gap in (1e-3, 1.0001e-5, 0.9999e-5, 0.0):
            density.values = values[0] * (1 + np.arange(6) * gap)
            for name in ("frequencies", "spread", "response_root"):
                density.__dict__.pop(name, None)
            root = density.response_root
            assert root[0, 1] == pytest.approx(root[0, 0], rel=2 * gap + 1e-9)
    classical = _Gaussian(constants, masses, 1e5, False)
    quantum = _Gaussian(constants, masses, 1e5, True)
    np.testing.assert_allclose(
        classical.response_root, quantum.response_root, rtol=1e-6
    )
    kt = units.BOLTZMANN * 1e5
    np.testing.assert_allclose(
        classical.response_root**2,
        kt / np.outer(classical.values, classical.values),
        rtol=1e-9,
    )


def test_wrong_input(copper, monkeypatch):
    cell, potential = copper
    found = self_consistent_phonons(
        cell, potential, 300.0, supercell=3, num_frames=4, max_rounds=1
    )
    with pytest.raises(InvalidParameter, match="cutoff_third"):
        found.curvature(9.0)
    with pytest.raises(InvalidParameter, match="cutoff_fourth"):
        found.curvature(2.6, -1.0)
    with pytest.raises(InvalidParameter, match="num_frames"):
        exact_result(CASES[2][0], 300.0, True, num_frames=4)[0].curvature(2.95, 2.95)
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        found.curvature(2.6, cancel=token)
    monkeypatch.setattr(module, "_MEMORY", 1e3)
    with pytest.raises(InvalidParameter, match="shorter cutoffs"):
        found.curvature(2.6)
    monkeypatch.undo()
    monkeypatch.setattr(_self_consistent, "_MEMORY", 1e3)
    with pytest.raises(InvalidParameter, match="too many"):
        found.curvature(2.6)
    monkeypatch.undo()
    # fourth derivatives that no potential with these phonons has
    values = module._cluster_values
    monkeypatch.setattr(
        module,
        "_cluster_values",
        lambda c, x: values(c, x) if c.order == 3 else -100 * values(c, x),
    )
    result = exact_result(CASES[2][0], 300.0, True)[0]
    with pytest.raises(InvalidParameter, match="not a minimum"):
        result.curvature(2.95, 2.95)
