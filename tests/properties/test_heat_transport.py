# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What thermal_conductivity takes beside the relaxation times of three
phonons: scattering by masses against sums over the mesh and against the
density of states, by boundaries in its limits; the parts of the
conductivity by length and frequency; the collision matrix symmetric,
positive definite and conserving energy, its solution above that of the
relaxation times and that of a dense solver; and the Wigner formulation the
same for a cell and its double. phono3py is in test_conductivity_phono3py.py.
"""

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.elements import mass_variances
from mdapy.errors import InvalidParameter
from mdapy.properties import _boltzmann, _conductivity
from mdapy.properties._boltzmann import _degenerate_means
from mdapy.properties._phonons import _supercell
from mdapy.properties.phonons import (
    ForceConstants,
    Phonons,
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.properties.transport import thermal_conductivity
from mdapy.simulation import minimize

from calculators.eam_files import write_setfl

NAMES = ["Ni", "Cu", "Cu", "Cu"]


def constants_of(cell, potential, supercell, count, **cutoffs):
    frames = displaced_supercells(
        cell,
        supercell=supercell,
        method="random",
        displacement=0.01,
        count=count,
        seed=3,
    )
    frames = [
        f.with_columns(forces=potential.compute(f, ("forces",)).forces) for f in frames
    ]
    return force_constants(cell, frames, **cutoffs)


@pytest.fixture(scope="module")
def potential(tmp_path_factory):
    return EAM(write_setfl(tmp_path_factory.mktemp("eam") / "CuNi.eam.alloy"))


@pytest.fixture(scope="module")
def copper(potential):
    """fcc copper of the test EAM, its third order of the nearest neighbors."""
    cell = minimize(
        build_crystal("fcc", 3.29, elements="Cu"),
        potential,
        cell="full",
        max_force=1e-10,
        max_stress=1e-8,
        max_steps=10000,
    ).system
    return constants_of(primitive_cell(cell), potential, 4, 3, cutoff_third=2.8)


@pytest.fixture(scope="module")
def four(potential):
    """L1_2 Cu3Ni with another mass for each of its atoms."""
    cell = minimize(
        build_crystal("l1_2", 3.29, elements=("Cu", "Ni")),
        potential,
        cell="full",
        max_force=1e-10,
        max_stress=1e-8,
        max_steps=10000,
    ).system
    cell = cell.with_columns(mass=[58.693, 63.546, 90.0, 120.0])
    return constants_of(cell, potential, 3, 3, cutoff_third=2.8)


def gaussian(x, sigma):
    return np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


@pytest.mark.parametrize("crystal", ["copper", "four"])
def test_scattering_by_masses_is_the_sum_over_the_mesh(request, crystal):
    """Tamura's rate as he writes it, mode by mode, in rad/ps."""
    constants = request.getfixturevalue(crystal)
    variances = np.linspace(0.001, 0.02, len(constants.cell))
    mesh, sigma = (4, 3, 2), 0.4
    result = thermal_conductivity(
        constants, [300.0], mesh=mesh, sigma=sigma, mass_variances=variances
    )
    axes = [np.arange(c) / c for c in mesh]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    frequencies, vectors = constants.phonons().modes(grid)
    omega = 2 * np.pi * frequencies
    here = [int(np.flatnonzero((grid == q).all(axis=1))[0]) for q in result.q]
    for slot, index in enumerate(here):
        rates = np.zeros(omega.shape[1])
        for line in range(len(rates)):
            for k in range(len(grid)):
                for other in range(len(rates)):
                    if frequencies[k, other] < 1e-3 or frequencies[index, line] < 1e-3:
                        continue
                    products = np.array(
                        [
                            np.vdot(vectors[index, line, b], vectors[k, other, b])
                            for b in range(len(variances))
                        ]
                    )
                    strength = (variances * np.abs(products) ** 2).sum()
                    delta = gaussian(
                        omega[index, line] - omega[k, other], 2 * np.pi * sigma
                    )
                    rates[line] += strength * delta
        rates *= np.pi / 2 * omega[index] ** 2 / len(grid)
        # modes of one frequency share their mean
        means = _boltzmann._degenerate_means(frequencies[index][None])[0]
        np.testing.assert_allclose(
            4 * np.pi * result.gamma_masses[slot], means @ rates, atol=1e-10
        )
    assert result.gamma_masses.max() > 1e-3


def test_scattering_by_masses_of_a_cubic_crystal(copper):
    """In a cubic crystal of one atom a third of every mode of a frequency
    takes part, so that the density of states alone gives the rate, π/6 g ω²
    times that of one atom; with tetrahedra both."""
    variance = 0.003
    result = thermal_conductivity(
        copper, [300.0], mesh=7, mass_variances=[variance], symmetry=True
    )
    levels = result.frequencies.reshape(-1)
    near = np.concatenate([levels - 1e-6, levels + 1e-6])
    order = np.argsort(near)
    dos = np.empty(len(near))
    dos[order] = copper.phonons().dos(7, frequencies=near[order]).dos  # 1/THz
    dos = dos.reshape(2, -1).mean(axis=0)
    # rate = π/6 g (2π ν)² dos/(2π) = 4π gamma
    expected = np.pi / 12 * variance * levels**2 * dos
    found = result.gamma_masses.reshape(-1)
    np.testing.assert_allclose(found, expected, atol=5e-4 * expected.max())


def test_ways_to_give_the_variances(four):
    def widths(variances):
        return thermal_conductivity(
            four, [300.0], mesh=2, mass_variances=variances
        ).gamma_masses

    natural = widths(True)
    assert natural.max() > 0
    np.testing.assert_array_equal(natural, widths(mass_variances(NAMES)))
    np.testing.assert_array_equal(
        widths({"Cu": 0.1, "Ni": 0.0}), widths([0.0, 0.1, 0.1, 0.1])
    )
    for none in (None, False, [0.0] * 4):
        assert (widths(none) == 0).all()
    for bad in ([0.1], [0.1, 0.1, 0.1, -0.1], [0.1, 0.1, 0.1, np.nan]):
        with pytest.raises(InvalidParameter, match="mass_variances must be"):
            widths(bad)
    with pytest.raises(InvalidParameter, match="mass_variances has no Ni"):
        widths({"Cu": 0.1})
    masses = four.cell.table.drop("element")
    nameless = ForceConstants(
        mdapy.System(table=masses, box=four.cell.box),
        four.supercell,
        four.second,
        four.third,
    )
    with pytest.raises(InvalidParameter, match="atoms with elements"):
        thermal_conductivity(nameless, [300.0], mesh=2, mass_variances=True)


@pytest.mark.parametrize("method", ["relaxation", "direct"])
def test_boundaries(copper, method):
    """The rate v/L; nothing in a very large sample, and the conductivity as
    the size of a very small one, C v²/v L."""

    def run(boundary):
        return thermal_conductivity(
            copper, [300.0], mesh=5, sigma=0.3, method=method, boundary=boundary
        )

    plain, large, small = run(None), run(1e12), run(1e-3)
    assert (plain.gamma_boundary == 0).all()
    np.testing.assert_allclose(large.kappa, plain.kappa, rtol=1e-6)
    speed = np.linalg.norm(small.group_velocities, axis=2)
    np.testing.assert_allclose(4 * np.pi * small.gamma_boundary, speed / 1e-3)
    volume = copper.cell.box.volume
    ballistic = (
        (small.weights[:, None] * small.heat_capacities[0] * speed).sum()
        * 1e-3
        / (3 * 125 * volume)
    )  # eV/(K ps Å)
    unit = units.ELEMENTARY_CHARGE * 1e22
    assert small.kappa[0, 0, 0] == pytest.approx(ballistic * unit, rel=1e-4)


@pytest.mark.parametrize("method", ["relaxation", "direct"])
def test_the_parts_of_the_conductivity(four, method):
    result = thermal_conductivity(
        four, [200.0, 400.0], mesh=3, sigma=0.4, method=method, symmetry=False
    )
    paths = np.linalg.norm(result.mean_free_paths, axis=-1)
    if method == "relaxation":
        times = np.where(np.isfinite(result.lifetimes), result.lifetimes, 0)
        expected = result.group_velocities * times[..., None]
        np.testing.assert_allclose(result.mean_free_paths, expected)
    lengths, kappa = result.by_mean_free_path()
    assert lengths.shape == (200,) and kappa.shape == (2, 200, 3, 3)
    assert lengths[0] == pytest.approx(paths[paths > 0].min())
    np.testing.assert_allclose(kappa[:, -1], result.kappa, atol=1e-9)
    frequencies, kappa = result.by_frequency()
    assert frequencies[0] == 0 and frequencies[-1] == result.frequencies.max()
    np.testing.assert_allclose(kappa[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(kappa[:, -1], result.kappa, atol=1e-9)
    # the parts themselves, from the modes: heat capacity, velocity and path,
    # as the crystal has no symmetry but time reversal
    unit = units.ELEMENTARY_CHARGE * 1e22 / (27 * four.cell.box.volume)
    each = unit * np.einsum(
        "q,tqm,qma,tqmb->tqmab",
        result.weights,
        result.heat_capacities,
        result.group_velocities,
        result.mean_free_paths,
    )
    each = 0.5 * (each + each.transpose(0, 1, 2, 4, 3))
    middle = float(np.median(paths[0]))
    _, short = result.by_mean_free_path([middle])
    np.testing.assert_allclose(
        short[0, 0], each[0][paths[0] <= middle].sum(axis=0), atol=1e-10
    )
    _, low = result.by_frequency([3.0, 5.0])
    for k, limit in enumerate((3.0, 5.0)):
        np.testing.assert_allclose(
            low[1, k], each[1][result.frequencies <= limit].sum(axis=0), atol=1e-10
        )
    with pytest.raises(InvalidParameter, match="lengths must be a list"):
        result.by_mean_free_path([[1.0]])
    with pytest.raises(InvalidParameter, match="frequencies must be a list"):
        result.by_frequency([np.nan])


def test_no_mean_free_paths(copper):
    none = ForceConstants(
        copper.cell, copper.supercell, copper.second, 0 * copper.third
    )
    result = thermal_conductivity(none, [300.0], mesh=3)
    assert (result.mean_free_paths == 0).all()
    with pytest.raises(InvalidParameter, match="no mode has a mean free path"):
        result.by_mean_free_path()


def test_the_phonons_of_the_caller(copper, four):
    own = thermal_conductivity(four, [300.0], mesh=2, phonons=four.phonons())
    plain = thermal_conductivity(four, [300.0], mesh=2)
    np.testing.assert_array_equal(own.kappa, plain.kappa)
    with pytest.raises(InvalidParameter, match="those of the cell"):
        thermal_conductivity(four, [300.0], mesh=2, phonons=copper.phonons())


def captured(monkeypatch):
    """The matrices, diagonals and forces that the solver gets."""
    seen = []
    solve = _boltzmann._conjugate_gradients

    def keep(rest, diagonal, force):
        found = solve(rest, diagonal, force)
        seen.append((rest.copy(), diagonal, force, found))
        return found

    monkeypatch.setattr(_boltzmann, "_conjugate_gradients", keep)
    return seen


@pytest.mark.parametrize("crystal, mesh", [("copper", 7), ("four", 3)])
def test_the_collision_matrix(request, monkeypatch, crystal, mesh):
    """With Gaussians it is symmetric to rounding, though each half comes from
    other wave vectors, and positive definite; the solution is that of a
    dense solver; and the conductivity along any direction is no less than
    what the variational principle gives for the relaxation times as a trial,
    their own conductivity where the rest of the matrix lowers it."""
    constants = request.getfixturevalue(crystal)
    seen = captured(monkeypatch)
    keywords = dict(mesh=mesh, sigma=0.4, mass_variances=[0.01] * len(constants.cell))
    direct = thermal_conductivity(
        constants, [150.0, 600.0], method="direct", **keywords
    )
    relaxed = thermal_conductivity(constants, [150.0, 600.0], **keywords)
    assert direct.method == "direct" and relaxed.method == "relaxation"
    np.testing.assert_array_equal(direct.gamma, relaxed.gamma)
    assert len(seen) == 2
    for rest, diagonal, force, found in seen:
        np.testing.assert_allclose(rest, rest.T, atol=1e-10 * np.abs(rest).max())
        whole = np.diag(diagonal) + rest
        scaled = whole / np.sqrt(np.outer(diagonal, diagonal))
        assert np.linalg.eigvalsh(scaled).min() > 0.1
        np.testing.assert_allclose(
            found, np.linalg.solve(whole, force), atol=1e-8 * np.abs(found).max()
        )
    for rest, diagonal, force, found in seen:
        # sum c v F over all three axes
        trial = force / diagonal
        relaxing = force @ trial
        bound = relaxing**2 / (relaxing + trial @ rest @ trial)
        assert force @ found > bound * (1 + 1e-6) and bound > 0.5 * relaxing
    unit = [k.trace() / (f @ x) for k, (_, _, f, x) in zip(direct.kappa, seen)]
    assert unit[0] == pytest.approx(unit[1], rel=1e-8)


@pytest.mark.parametrize("sigma", [0.3, None])
def test_the_direct_solution_of_the_whole_mesh(copper, monkeypatch, sigma):
    """With and without the rotations of the crystal, the velocities those of
    the crystal both times."""
    velocities = Phonons._velocities
    monkeypatch.setattr(
        Phonons, "_velocities", lambda self, *modes: velocities(self, *modes[:3], None)
    )
    keywords = dict(mesh=5, sigma=sigma, method="direct")
    reduced = thermal_conductivity(copper, [300.0], **keywords)
    whole = thermal_conductivity(copper, [300.0], symmetry=False, **keywords)
    assert len(whole.q) > 2 * len(reduced.q)
    if sigma is None:
        # the tetrahedra of one main diagonal without the rotations
        np.testing.assert_allclose(reduced.kappa, whole.kappa, atol=0.2 * whole.kappa.max())  # fmt: skip
    else:
        np.testing.assert_allclose(
            reduced.kappa, whole.kappa, atol=1e-8 * whole.kappa.max()
        )


def lost_energy(constants, monkeypatch, name, even=True, **keywords):
    """How much of the energy the collisions do not keep: the sum of each row
    of the collision matrix times the energies of the modes, over that of its
    diagonal. The matrix of the direct solution is that of deviations odd
    in the wave vector; for the energy, which is even, a mode that is taken
    up counts with the other sign."""
    weights = getattr(_conductivity._scattering, name)
    axes = [np.arange(keywords["mesh"]) / keywords["mesh"]] * 3
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

    def energy(nu):
        """ν sqrt(n (n + 1)) at 300 K."""
        moving = nu > 1e-3
        x = units.PLANCK * np.where(moving, nu, 1.0) / (units.BOLTZMANN * 300.0)
        return np.where(moving, nu / (2 * np.sinh(x / 2)), 0.0)

    energies = energy(constants.phonons().frequencies(grid))
    columns = []
    for place, sign in enumerate((-1, 1)):  # the modes of q', then of q''
        kept = []

        def doctored(*args, **more):
            joined, parted, whole = weights(*args, **more)
            return joined, parted, joined + sign * parted if even else whole

        with monkeypatch.context() as patch:
            patch.setattr(_conductivity._scattering, name, doctored)
            patch.setattr(
                _boltzmann._CollisionMatrix, "add", lambda self, *a: kept.append(a)
            )
            result = thermal_conductivity(
                constants, [300.0], method="direct", **keywords
            )
        columns += kept[place::2]
    rows = result.gamma[0] * energy(result.frequencies)
    held = rows.sum()
    for slot, points, coupling in columns:
        rows[slot] -= np.einsum("klm,km->l", coupling[:, 0], energies[points])
    # modes of one frequency can be mixed at will, only their mean has a meaning
    rows = np.einsum("qlm,qm->ql", _degenerate_means(result.frequencies), rows)
    return np.abs(rows).sum() / held


def test_collisions_conserve_energy(copper, monkeypatch):
    """The energy is a null vector of the collision matrix as far as the
    deltas hold it: with tetrahedra the loss falls with the mesh. With the
    signs of the direct solution it is none."""
    name = "tetrahedron_triplet_weights"
    coarse, fine = (
        lost_energy(copper, monkeypatch, name, mesh=mesh) for mesh in (5, 11)
    )
    assert coarse < 0.005 and fine < 0.3 * coarse
    assert lost_energy(copper, monkeypatch, name, even=False, mesh=5) > 0.3
    name = "gaussian_triplet_weights"
    assert lost_energy(copper, monkeypatch, name, mesh=9, sigma=0.2) < 0.02


def test_normal_processes_keep_a_drift(copper, monkeypatch):
    """Without the pairs whose sum leaves the first zone a drift of all
    phonons does not decay, and the conductivity has no limit: the matrix
    takes the drift, a wave vector over the frequency of each mode, to almost
    nothing, where all pairs together do not."""
    mesh = 7
    triplets = _conductivity._triplets

    def inside(k):
        return (k + mesh // 2) % mesh - mesh // 2

    def normal(index, grid, counts, images):
        second, third, times = triplets(index, grid, counts, images)
        kept = (inside(grid[index]) == inside(grid[second]) + inside(grid[third])).all(
            axis=1
        )
        return second[kept], third[kept], times[kept]

    def decay():
        seen = captured(monkeypatch)
        try:
            result = thermal_conductivity(
                copper, [300.0], mesh=mesh, symmetry=False, method="direct"
            )
        except InvalidParameter:
            result = thermal_conductivity(copper, [300.0], mesh=mesh, symmetry=False)
        rest, diagonal = seen[-1][:2]
        x = units.PLANCK * result.frequencies / (units.BOLTZMANN * 300.0)
        moving = result.frequencies > 1e-3
        root = np.where(moving, 1 / (2 * np.sinh(np.where(moving, x, 1) / 2)), 0)
        waves = (
            inside(np.round(result.q * mesh)) @ np.linalg.inv(copper.cell.box.matrix).T
        )
        root *= np.sqrt(result.weights)[:, None]
        drift = (root[..., None] * waves[:, None]).reshape(-1)
        return (drift @ (diagonal * drift + rest @ drift)) / (
            drift @ (diagonal * drift)
        )

    every = decay()
    monkeypatch.setattr(_conductivity, "_triplets", normal)
    assert abs(decay()) < 0.05 and every > 0.4


def test_a_mesh_too_coarse_for_the_direct_solution(copper):
    """At a few kelvin only modes that the mesh does not hold carry heat, and
    the tetrahedra no longer give a positive definite matrix."""
    with pytest.raises(InvalidParameter, match="not positive definite at 3 K"):
        thermal_conductivity(copper, [3.0], mesh=9, method="direct")


def test_conjugate_gradients():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(30, 30))
    a = a @ a.T + 30 * np.eye(30)
    diagonal, force = np.diag(a).copy(), rng.normal(size=30)
    rest = a - np.diag(diagonal)
    found = _boltzmann._conjugate_gradients(rest, diagonal, force)
    np.testing.assert_allclose(a @ found, force, atol=1e-8)
    zero = _boltzmann._conjugate_gradients(rest, diagonal, 0 * force)
    assert (zero == 0).all()
    assert _boltzmann._conjugate_gradients(rest - 50 * np.eye(30), diagonal, force) is None  # fmt: skip
    # nothing that converges
    broken = np.full((30, 30), np.nan)
    assert _boltzmann._conjugate_gradients(broken, diagonal, force) is None


def test_the_memory_of_the_direct_solution(copper, monkeypatch):
    monkeypatch.setattr(_boltzmann, "memory_bytes", lambda: 10_000)
    with pytest.raises(InvalidParameter, match="collision matrix takes"):
        thermal_conductivity(copper, [300.0], mesh=5, method="direct")
    monkeypatch.setattr(_boltzmann, "memory_bytes", lambda: 0)  # not known
    thermal_conductivity(copper, [300.0], mesh=3, sigma=0.4, method="direct")


@pytest.mark.parametrize("method", ["relaxation", "direct"])
def test_the_same_for_any_number_of_threads(four, method):
    keywords = dict(mesh=3, method=method, sigma=0.4, mass_variances=True)
    before = mdapy.get_num_threads()
    try:
        mdapy.set_num_threads(1)
        one = thermal_conductivity(four, [300.0], **keywords)
        mdapy.set_num_threads(4)
        four = thermal_conductivity(four, [300.0], **keywords)
    finally:
        mdapy.set_num_threads(before)
    np.testing.assert_array_equal(one.gamma_masses, four.gamma_masses)
    np.testing.assert_allclose(one.kappa, four.kappa, rtol=1e-12)


def doubled(constants):
    """The same force constants for a cell twice as long along its first
    vector, in the same supercell."""
    cell = constants.cell
    big = _supercell(cell, constants.supercell)
    twice = _supercell(cell, np.diag([2, 1, 1]))
    half = constants.supercell // np.array([2, 1, 1])
    other = _supercell(twice, half)
    n = len(cell)

    def places(positions, origin):
        """The atoms of the supercell of the single cell at positions seen
        from an atom of the first cell."""
        apart = positions - origin
        steps = big.box.to_fractional(big["positions"][:, None] - apart[None])
        gap = np.abs(steps - np.round(steps)).max(axis=2)
        assert (gap.min(axis=0) < 1e-6).all()
        return gap.argmin(axis=0)

    second, third = [], []
    for atom in range(len(twice)):
        origin = twice["positions"][atom] - cell["positions"][atom % n]
        order = places(other["positions"], origin)
        second.append(constants.second[atom % n][order])
        third.append(constants.third[atom % n][order][:, order])
    return ForceConstants(twice, half, np.array(second), np.array(third))


def test_a_cell_and_its_double(copper):
    """Two atoms of the double cell differ by a thousandth in mass: two waves
    of one frequency mix, to standing ones that carry no heat by themselves,
    though nothing that matters has changed. With the coherences between
    them the conductivity is what it was (Simoncelli 2022)."""
    keywords = dict(sigma=0.3, symmetry=False, mass_variances={"Cu": 0.01})
    one = thermal_conductivity(copper, [300.0], mesh=(4, 4, 4), **keywords)
    keywords["mesh"] = (2, 4, 4)
    double = doubled(copper)
    two = thermal_conductivity(double, [300.0], **keywords)
    total = one.kappa + one.kappa_coherences
    size = np.trace(one.kappa[0]) / 3
    np.testing.assert_allclose(
        two.kappa + two.kappa_coherences, total, atol=1e-6 * size
    )
    mass = double.cell.table["element"].cast(str).to_list()
    mass = mdapy.elements.atomic_masses(mass) * [1.001, 0.999]
    apart = ForceConstants(
        double.cell.with_columns(mass=mass),
        double.supercell,
        double.second,
        double.third,
    )
    mixed = thermal_conductivity(apart, [300.0], **keywords)
    np.testing.assert_allclose(
        mixed.kappa + mixed.kappa_coherences, total, atol=0.01 * size
    )
    assert np.trace(mixed.kappa[0]) / 3 < 0.8 * size


def test_the_velocity_operator(four):
    """Its diagonal holds the group velocities, and it is the derivative of
    the root of the dynamical matrix."""
    phonons = four.phonons()
    q = np.array([[0.13, 0.21, 0.37]])
    frequencies, vectors = phonons.modes(q)
    vectors = vectors.reshape(1, 12, 12)
    operator = phonons._velocities(q, frequencies, vectors, None)[1][0]
    np.testing.assert_allclose(operator, operator.conj().transpose(0, 2, 1), atol=1e-9)
    np.testing.assert_allclose(
        np.einsum("amm->ma", operator).real, phonons.group_velocities(q)[0], atol=1e-8
    )

    def root(q):
        """2π times the root of the dynamical matrix, rad/ps, with the phases
        of the places of the atoms."""
        nu, e = phonons.modes(q[None])
        e = e.reshape(12, 12)
        return 2 * np.pi * (e.T * nu[0]) @ e.conj()

    to_q = four.cell.box.matrix / (2 * np.pi)
    step = 1e-4
    for axis in range(3):
        move = to_q[:, axis] * step
        change = (root(q[0] + move) - root(q[0] - move)) / (2 * step)
        expected = vectors[0].conj() @ change @ vectors[0].T
        np.testing.assert_allclose(operator[axis], expected, atol=1e-5)
