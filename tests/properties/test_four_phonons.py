# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Scattering of four phonons in the thermal conductivity: against the golden
rule summed in NumPy over every process of a small mesh, with the wave vectors
and phases of the processes themselves; the symmetry of the crystal, the
limits of the temperature, detailed balance and a crystal with one mode worked
out by hand."""

import dataclasses
import functools
import itertools

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter
from mdapy.properties import _conductivity, _four_phonons
from mdapy.properties.phonons import (
    ForceConstants,
    FourthOrder,
    Phonons,
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.properties.transport import thermal_conductivity
from properties.springs import with_springs

EV = units.ELEMENTARY_CHARGE
AMU = units.ATOMIC_MASS_UNIT_SI
HBAR = units.PLANCK_SI / (2 * np.pi)
KB = units.BOLTZMANN_SI


def constants_of(cell, supercell, count, **cutoffs):
    potential = EAM.zhou(["Cu", "Ni"])
    frames = displaced_supercells(
        cell,
        supercell=supercell,
        method="random",
        displacement=0.03,
        count=count,
        seed=3,
    )
    frames = [
        f.with_columns(forces=potential.compute(f, ("forces",)).forces) for f in frames
    ]
    return force_constants(cell, frames, **cutoffs)


@pytest.fixture(scope="module")
def copper():
    cell = primitive_cell(build_crystal("fcc", 3.615, elements="Cu"))
    return constants_of(cell, 4, 6, cutoff_third=2.8, cutoff_fourth=2.8)


@pytest.fixture(scope="module")
def slanted():
    """Two atoms in a cell without symmetry."""
    matrix = np.array([[2.55, 0, 0], [0.1, 2.6, 0], [0.2, 0.15, 3.6]])
    positions = np.array([[0.0, 0, 0], [1.35, 1.5, 1.75]])
    cell = mdapy.System(positions, mdapy.Box(matrix), elements=["Cu", "Ni"])
    return constants_of(
        cell, (4, 4, 3), 16, cutoff=3.4, cutoff_third=2.7, cutoff_fourth=2.65
    )


def golden_rule(constants, q, counts, temperature, sigma=None, least=0.0):
    """gamma in THz of the modes at a wave vector: Fermi's golden rule for each
    process of four phonons, sums over all wave vectors and modes; sigma in
    THz, or widths from the group velocities."""
    cell, fourth = constants.cell, constants.fourth
    phonons = constants.phonons()
    masses = np.repeat(cell_masses(cell), 3)
    box = cell.box.matrix
    reciprocal = 2 * np.pi * np.linalg.inv(box).T
    grid = np.array(list(itertools.product(*map(range, counts)))) / counts
    total = len(grid)
    places = np.asarray(cell["positions"])
    # where each atom of a set is, that of the first the origin
    apart = fourth.cells @ box + places[fourth.atoms[:, 1:]]
    apart = np.concatenate([places[fourth.atoms[:, :1]], apart], axis=1)
    steps = reciprocal / np.asarray(counts)[:, None]
    values = fourth.values * EV * 1e40

    @functools.cache
    def modes(*k):
        """rad/s, (3n,) and the vectors with the phases of the atoms."""
        frequencies, vectors = phonons.modes(k)
        vectors = vectors.reshape(len(frequencies), -1)
        speeds = phonons.group_velocities(k) @ steps.T  # over a step, rad/ps
        occupied = np.where(frequencies > 1e-4, frequencies, 1.0) * 2 * np.pi * 1e12
        n = 1 / np.expm1(HBAR * occupied / (KB * temperature))
        return frequencies * 2 * np.pi * 1e12, vectors / np.sqrt(masses), n, speeds

    def strength(waves, vectors):
        """|V|^2 (3n, 3n, 3n, 3n) of one wave with each atom of the sets."""
        phase = np.exp(1j * np.einsum("skx,kx->s", apart, waves @ reciprocal))
        at = 3 * fourth.atoms[..., None] + np.arange(3)
        legs = [vectors[k][:, at[:, k]] for k in range(4)]
        found = np.einsum("s,sabcd,isa->isbcd", phase, values, legs[0], optimize=True)
        found = np.einsum("isbcd,jsb->ijscd", found, legs[1], optimize=True)
        found = np.einsum("ijscd,ksc->ijksd", found, legs[2], optimize=True)
        return np.abs(np.einsum("ijksd,lsd->ijkl", found, legs[3], optimize=True)) ** 2

    here = modes(*q)
    out = np.zeros(len(here[0]))
    live = 2 * np.pi * 1e8
    for q1, q2 in itertools.product(grid, grid):
        # what is absorbed beside q (+1) or emitted (-1), its part of the
        # ordered sum
        for signs, share in (((1, 1, -1), 2), ((1, -1, -1), 2), ((-1, -1, -1), 6)):
            q3 = -signs[2] * (q + signs[0] * q1 + signs[1] * q2)
            q3 = q3 - np.floor(q3 + 1e-9)  # the phases have no part of a whole wave
            waves = [q, q1, q2, q3]
            each = [here, modes(*q1), modes(*q2), modes(*np.round(q3 % 1.0, 9))]
            vectors = [here[1]] + [
                e[1] if s > 0 else e[1].conj() for s, e in zip(signs, each[1:])
            ]
            squares = strength(np.array([1, *signs])[:, None] * waves, vectors)
            w0, w1, w2, w3 = np.meshgrid(*[e[0] for e in each], indexing="ij")
            _, n1, n2, n3 = np.meshgrid(*[e[2] for e in each], indexing="ij")
            n0 = here[2][:, None, None, None]
            forward = backward = 1.0
            for s, n in zip(signs, (n1, n2, n3)):
                forward = forward * (n if s > 0 else 1 + n)
                backward = backward * (1 + n if s > 0 else n)
            apart_by = w0 + signs[0] * w1 + signs[1] * w2 + signs[2] * w3
            if sigma is not None:
                width = 2 * np.pi * 1e12 * sigma
            else:
                # one wave vector moves, another the other way if both are
                # on one side, else with it: the change of the energies is
                # the difference of the velocities in every case
                a, b, c = (e[3] for e in each[1:])
                a, b, c = a[:, None, None], b[None, :, None], c[None, None, :]
                square = (
                    ((a - b) ** 2).sum(-1)
                    + ((b - c) ** 2).sum(-1)
                    + ((c - a) ** 2).sum(-1)
                )
                width = 1e12 * np.sqrt(
                    square / 72 + (2 * np.pi * least) ** 2
                )  # half the spread: 1/4 of 2/3 of 1/12
            delta = np.exp(-0.5 * (apart_by / width) ** 2) / (
                np.sqrt(2 * np.pi) * width
            )
            delta[np.abs(apart_by) > 5 * width] = 0.0
            if signs == (1, -1, -1):
                close = 2 * np.pi * 1e8
                for other, third, q_other in ((w2, w3, q2), (w3, w2, q3)):
                    if np.abs((q_other - q) - np.round(q_other - q)).max() < 1e-9:
                        delta[
                            (np.abs(other - w0) < close) & (np.abs(third - w1) < close)
                        ] = 0.0
            alive = (w0 > live) & (w1 > live) & (w2 > live) & (w3 > live)
            product = np.where(alive, w0 * w1 * w2 * w3, np.inf)
            rate = np.pi * HBAR**2 / (8 * total**2) * squares / product * delta
            rate *= (forward + backward) / (1 + 2 * n0) / share
            out += rate.sum(axis=(1, 2, 3))
    return out / (4 * np.pi) / 1e12  # 1/tau in 1/s to gamma


def cell_masses(cell):
    return mdapy.elements.atomic_masses(list(cell["element"])) * AMU


def widest(constants, mesh, **options):
    """What thermal_conductivity adds to the widths in quadrature, in THz."""
    found = []
    changes = _four_phonons._changes

    def seen(*args):
        found.append(changes(*args))
        return found[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_conductivity, "_changes", seen)
        thermal_conductivity(constants, 300.0, mesh=mesh, four_phonons=True, **options)
    return found[0][1]


@pytest.mark.parametrize("sigma", [0.4, None])
def test_the_golden_rule(slanted, sigma):
    """Every mode of a crystal without symmetry, by all processes."""
    mesh = (2, 3, 2)
    result = thermal_conductivity(
        slanted, [200.0], mesh=mesh, sigma=sigma, four_phonons=True
    )
    least = widest(slanted, mesh) if sigma is None else 0.0
    for k in (0, 3, 5):
        expected = golden_rule(slanted, result.q[k], mesh, 200.0, sigma, least)
        assert expected.max() > 0
        np.testing.assert_allclose(
            result.gamma_four[0, k], expected, rtol=1e-7, atol=1e-10
        )


def test_the_golden_rule_with_symmetry(copper):
    """The mean over modes of one frequency in a cubic crystal."""
    mesh = (3, 3, 3)
    result = thermal_conductivity(copper, [300.0], mesh=3, sigma=0.5, four_phonons=True)
    for k, q in enumerate(result.q):
        expected = golden_rule(copper, q, mesh, 300.0, 0.5)
        same = np.abs(np.subtract.outer(*[result.frequencies[k]] * 2)) < 1e-4
        expected = (same @ expected) / same.sum(axis=1)
        np.testing.assert_allclose(
            result.gamma_four[0, k], expected, rtol=1e-7, atol=1e-12
        )


@pytest.mark.parametrize("sigma", [0.4, None])
@pytest.mark.parametrize("mesh", [4, (4, 4, 2)])
def test_the_irreducible_quadruplets_give_all(copper, monkeypatch, mesh, sigma):
    """One of each set of wave vectors that the operations and the order of
    the phonons relate, times their number, gives what all of them give."""
    options = dict(mesh=mesh, sigma=sigma, four_phonons=True)
    few = thermal_conductivity(copper, [50.0, 300.0], **options)

    class Every:
        def __init__(self, index, counts, images):
            grid = np.array(list(itertools.product(*map(range, counts))))
            first, second = np.divmod(np.arange(len(grid) ** 2), len(grid))
            third = (grid[index] - grid[first] - grid[second]) % counts
            third = third @ [counts[1] * counts[2], counts[2], 1]
            self.sets = np.column_stack([first, second, third]).astype(np.int32)
            reduced, times = _four_phonons._Quadruplets(index, counts, images)[0]
            assert times.sum() == len(self.sets) and len(times) < len(self.sets) / 5

        def __len__(self):
            return 1

        def __getitem__(self, part):
            return self.sets, np.ones(len(self.sets), dtype=np.int32)

    monkeypatch.setattr(_conductivity, "_Quadruplets", Every)
    every = thermal_conductivity(copper, [50.0, 300.0], **options)
    np.testing.assert_allclose(
        few.gamma_four, every.gamma_four, rtol=1e-9, atol=1e-12 * few.gamma_four.max()
    )
    np.testing.assert_allclose(few.kappa, every.kappa, rtol=1e-9, atol=1e-9)


def test_any_vectors_of_modes_of_one_frequency(copper, monkeypatch):
    """The widths do not depend on how the modes of one frequency are mixed."""
    options = dict(mesh=4, four_phonons=True)
    expected = thermal_conductivity(copper, [300.0], **options)
    modes, random = Phonons.modes, np.random.default_rng(4)

    def mixed(self, q):
        frequencies, vectors = modes(self, q)
        vectors = vectors.reshape(len(q), 3, 3).copy()
        for f, v in zip(frequencies, vectors):
            for pair in (slice(0, 2), slice(1, 3)):
                if np.ptp(f[pair]) < 1e-6:
                    turn = random.normal(size=(2, 2, 2)) @ [1, 1j]
                    v[pair] = np.linalg.qr(turn)[0] @ v[pair]
        return frequencies, vectors

    monkeypatch.setattr(Phonons, "modes", mixed)
    found = thermal_conductivity(copper, [300.0], **options)
    np.testing.assert_allclose(found.gamma_four, expected.gamma_four, rtol=1e-8)


def test_hot_and_strong(copper):
    """In a hot crystal the widths go as the square of the temperature; at all
    as the square of the force constants."""
    hot = thermal_conductivity(copper, [5e4, 1e5], mesh=4, four_phonons=True)
    live = hot.gamma_four[0] > 0
    assert live.sum() == live.size - 3
    np.testing.assert_allclose(
        (hot.gamma_four[1] / np.where(live, hot.gamma_four[0], 1.0))[live], 4, rtol=1e-4
    )
    np.testing.assert_allclose(hot.gamma[1][live], 2 * hot.gamma[0][live], rtol=1e-4)
    fourth = copper.fourth
    double = dataclasses.replace(
        copper,
        fourth=FourthOrder(fourth.cell, fourth.atoms, fourth.cells, 2 * fourth.values),
    )
    strong = thermal_conductivity(double, [5e4], mesh=4, four_phonons=True)
    np.testing.assert_allclose(strong.gamma_four[0], 4 * hot.gamma_four[0], rtol=1e-12)


def test_occupations_where_the_energy_is_conserved():
    """The factor of the kernels, (forward + backward) / (1 + 2 n), is
    forward - backward for each process that conserves the energy."""
    n = lambda x: 1 / np.expm1(x)  # noqa: E731
    random = np.random.default_rng(1)
    for _ in range(100):
        x, y, z = random.uniform(0.1, 3.0, 3)
        for w, forward, backward in (
            (x + y + z, (1 + n(x)) * (1 + n(y)) * (1 + n(z)), n(x) * n(y) * n(z)),
            (x + y - z, n(z) * (1 + n(x)) * (1 + n(y)), (1 + n(z)) * n(x) * n(y)),
            (z - x - y, n(x) * n(y) * (1 + n(z)), (1 + n(x)) * (1 + n(y)) * n(z)),
        ):
            if w > 0.01:
                assert (forward + backward) / (1 + 2 * n(w)) == pytest.approx(
                    forward - backward, rel=1e-9
                )


def test_one_mode_by_hand():
    """A cubic lattice of springs, two wave vectors along x: beside Γ, the
    longitudinal mode at the boundary of the zone is the only one that the
    springs scatter, and only with itself. With both atoms of a bond displaced
    by u and -u the energy is k (2 u)⁴ / 24, so that V is 16 k / m². The
    scattering into the same two modes is no scattering, which leaves the
    splitting and the three recombinations, 2 ω off the energy."""
    a, k2, k4, temperature, sigma = 3.0, 3.0, 40.0, 300.0, 5.0
    cell = mdapy.System(np.zeros((1, 3)), mdapy.Box(a * np.eye(3)), elements=["Cu"])
    second = np.zeros((1, 27, 3, 3))
    # the cells of a supercell, the third axis fastest
    places = np.array(list(itertools.product(range(3), repeat=3)))
    for axis in range(3):
        for step in (1, 2):
            at = np.flatnonzero((places == step * np.eye(3)[axis]).all(axis=1))
            second[0, at] = -k2 * np.eye(3)
    second[0, 0] = 6 * k2 * np.eye(3)
    plain = ForceConstants(cell, 3, second, np.zeros((1, 27, 27, 3, 3, 3)))
    result = thermal_conductivity(
        with_springs(plain, 1.1 * a, k4),
        [temperature],
        mesh=(2, 1, 1),
        sigma=sigma,
        four_phonons=True,
    )
    mass = cell_masses(cell)[0]
    omega = np.sqrt(4 * k2 * EV * 1e20 / mass)
    np.testing.assert_allclose(result.frequencies[1], omega / (2 * np.pi * 1e12))
    strength = (16 * k4 * EV * 1e40 / mass**2) ** 2
    width = 2 * np.pi * 1e12 * sigma
    delta = np.exp(-2 * (omega / width) ** 2) / (np.sqrt(2 * np.pi) * width)
    n = 1 / np.expm1(HBAR * omega / (KB * temperature))
    splitting = ((1 + n) ** 3 + n**3) / 6
    recombination = (n**2 * (1 + n) + (1 + n) ** 2 * n) / 2
    rate = np.pi * HBAR**2 / (8 * 2**2) * strength / omega**4 * delta
    rate *= (splitting + recombination) / (1 + 2 * n)
    # three modes of one frequency share the width of the longitudinal one
    expected = rate / (4 * np.pi) / 1e12 / 3
    np.testing.assert_allclose(result.gamma_four[0, 1], expected, rtol=1e-9)
    assert not result.gamma_four[0, 0].any()


@pytest.mark.parametrize("method", ["relaxation", "direct"])
def test_what_the_four_phonons_change(copper, method):
    """The widths add up in the lifetimes, the others stay as they are."""
    options = dict(mesh=5, method=method, boundary=1000.0, mass_variances=True)
    three = thermal_conductivity(copper, [100.0, 600.0], **options)
    four = thermal_conductivity(copper, [100.0, 600.0], four_phonons=True, **options)
    assert not three.gamma_four.any() and four.gamma_four.shape == (2, *four.q.shape)
    assert not four.gamma_four.flags.writeable
    for name in ("gamma", "gamma_masses", "gamma_boundary", "heat_capacities"):
        np.testing.assert_array_equal(getattr(three, name), getattr(four, name))
    widths = four.gamma + four.gamma_four + four.gamma_masses + four.gamma_boundary
    live = widths > 0
    np.testing.assert_allclose(four.lifetimes[live], 1 / (4 * np.pi * widths[live]))
    drop = 1 - four.kappa[:, 0, 0] / three.kappa[:, 0, 0]
    assert 0 < drop[0] < drop[1] < 0.5
    alone = thermal_conductivity(copper, [600.0], four_phonons=True, **options)
    np.testing.assert_allclose(alone.gamma_four[0], four.gamma_four[1], rtol=1e-12)


def test_parts_and_threads(copper, monkeypatch):
    seen = []
    whole = thermal_conductivity(copper, [300.0], mesh=5, four_phonons=True)
    monkeypatch.setattr(_four_phonons, "_SETS", 200)
    parts = thermal_conductivity(
        copper,
        [300.0],
        mesh=5,
        four_phonons=True,
        progress=lambda done, total: seen.append((done, total)),
    )
    assert seen[-1][0] == seen[-1][1] > 2 * len(whole.q)
    np.testing.assert_allclose(parts.gamma_four, whole.gamma_four, rtol=1e-12)
    before = mdapy.get_num_threads()
    try:
        mdapy.set_num_threads(1)
        one = thermal_conductivity(copper, [300.0], mesh=5, four_phonons=True)
    finally:
        mdapy.set_num_threads(before)
    np.testing.assert_array_equal(one.gamma_four, parts.gamma_four)


def test_no_fourth_order(copper):
    plain = dataclasses.replace(copper, fourth=None)
    with pytest.raises(InvalidParameter, match="cutoff_fourth"):
        thermal_conductivity(plain, 300.0, mesh=2, four_phonons=True)
    # a mesh of Γ alone has nothing that scatters
    alone = thermal_conductivity(copper, 300.0, mesh=1, four_phonons=True)
    assert not alone.gamma_four.any()
