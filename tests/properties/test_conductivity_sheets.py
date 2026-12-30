# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The thermal conductivity and the line shapes of sheets: against the golden
rule summed in NumPy with the weights of linear triangles, and those against
the integral; against sheets stacked in a periodic crystal without any force
between them; what the reflection of a flat sheet forbids; the symmetry and
the choice of the cell. phono3py is in test_conductivity_phono3py.py."""

import dataclasses

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import Tersoff
from mdapy.errors import InvalidParameter
from mdapy.properties import _conductivity
from mdapy.properties._phonons import _supercell
from mdapy.properties.phonons import (
    ForceConstants,
    Phonons,
    displaced_supercells,
    force_constants,
    line_shapes,
)
from mdapy.properties.transport import thermal_conductivity
from mdapy.simulation import minimize

from .springs import with_springs
from .test_conductivity import weights_at
from .test_four_phonons import cell_masses, golden_rule, widest

EV = units.ELEMENTARY_CHARGE
HBAR = units.PLANCK_SI / (2 * np.pi)
KB = units.BOLTZMANN_SI
THZ = 2 * np.pi * 1e12  # rad/s
SHEET = (True, True, False)
# Lindsay and Broido, Phys. Rev. B 81, 205441 (2010)
CARBON = (
    "C C C 3.0 1.0 0.0 38049 4.3484 -0.93 0.72751 1.5724e-7 2.2119 430.0 "
    "1.95 0.15 3.4879 1393.6\n"
)


@pytest.fixture(scope="module")
def graphene(tmp_path_factory):
    """Graphene at rest, to fourth order."""
    path = tmp_path_factory.mktemp("tersoff") / "C.tersoff"
    path.write_text(CARBON)
    potential = Tersoff(path)
    crystal = build_crystal("graphene", 2.49, c=15.0, elements="C")
    cell = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=SHEET))
    cell = minimize(
        cell, potential, cell="full", max_stress=1e-8, max_force=1e-10, max_steps=20000
    ).system
    frames = displaced_supercells(
        cell, supercell=5, method="random", displacement=0.02, count=8, seed=1
    )
    frames = [
        f.with_columns(forces=potential.compute(f, ("forces",)).forces) for f in frames
    ]
    return force_constants(cell, frames, cutoff_third=2.7, cutoff_fourth=2.6)


@pytest.fixture(scope="module")
def slanted():
    """Two layers of atoms, of copper and of nickel, in a cell without any
    symmetry, with anharmonic springs between neighbors."""
    matrix = np.array([[2.5, 0, 0], [0.4, 2.7, 0], [0, 0, 9.0]])
    positions = np.array([[0.0, 0, 4], [1.2, 1.5, 5.7]])
    cell = mdapy.System(positions, mdapy.Box(matrix, pbc=SHEET), elements=["Cu", "Ni"])
    big = _supercell(cell, np.diag([4, 4, 1]))
    second = np.zeros((2, len(big), 3, 3))
    third = np.zeros((2, len(big), len(big), 3, 3, 3))
    for i, j in np.ndindex(second.shape[:2]):
        apart = big["positions"][j] - big["positions"][i]
        bond = big.box.minimum_image(apart).reshape(3)
        length = np.linalg.norm(bond)
        if not 1e-6 < length < 3.2:
            continue
        e = bond / length
        # of the energy k s²/2 + g s³/6 for a spring longer by s
        for b in (i, j):
            second[i, b] += (1 if b == i else -1) * 3.0 * np.multiply.outer(e, e)
            for c in (i, j):
                sign = -1 if (b == i) == (c == i) else 1
                third[i, b, c] += sign * -12.0 * np.einsum("a,b,c->abc", e, e, e)
    return with_springs(ForceConstants(cell, (4, 4, 1), second, third), 3.2)


def triangle_weight(values, levels):
    """The integral over a triangle, of area one, of the delta function of a
    linear function at levels, times that which is 1 at its first corner and 0
    at the others: the length of the line at the level, times the mean of the
    second function at its two ends."""
    order = np.argsort(values, kind="stable")
    e = np.asarray(values, dtype=float)[order]
    corner = (order == 0).astype(float)
    out = np.zeros(np.shape(levels))
    for k, x in np.ndenumerate(levels):
        if not e[0] <= x < e[2]:
            continue
        far = (x - e[0]) / (e[2] - e[0])  # the way from the first to the last
        end = corner[0] + far * (corner[2] - corner[0])
        if x < e[1]:
            near = (x - e[0]) / (e[1] - e[0])
            other = corner[0] + near * (corner[1] - corner[0])
            density = 2 * near / (e[2] - e[0])
        else:
            near = (e[2] - x) / (e[2] - e[1])
            other = corner[2] + near * (corner[1] - corner[2])
            density = 2 * near / (e[2] - e[0])
        out[k] = density * (end + other) / 2
    return out


@pytest.mark.parametrize("values", [(0.3, 1.1, 2.6), (2, 0.5, 1), (1, 1, 2), (1, 2, 2)])
def test_the_weight_of_a_triangle(values):
    """Against the integral over the triangle cut into small ones."""
    n = 300
    up = [(i + 1 / 3, j + 1 / 3) for i in range(n) for j in range(n - i)]
    down = [(i + 2 / 3, j + 2 / 3) for i in range(n) for j in range(n - i - 1)]
    second, third = np.array(up + down).T / n
    first = 1 - second - third
    energies = values[0] * first + values[1] * second + values[2] * third
    levels = np.linspace(0.0, 3.0, 3001)
    below = np.cumsum(triangle_weight(values, levels)) * (levels[1] - levels[0])
    for at in range(0, 3001, 250):
        expected = (first * (energies < levels[at])).sum() / len(first)
        assert below[at] == pytest.approx(expected, abs=2e-3)
    assert below[-1] == pytest.approx(1 / 3, abs=2e-3)


def triangles_around(counts, reciprocal):
    """The six triangles that share a point of a mesh in the plane, as the
    steps to their two other corners: the cells of the mesh are cut along
    their shorter diagonal."""
    first, second = (reciprocal / np.asarray(counts)[:, None])[:2]
    a, b = np.array([1, 0]), np.array([0, 1])
    if np.linalg.norm(first - second) < np.linalg.norm(first + second):
        b = -b
    ring = [a, a + b, b, -a, -a - b, -b]
    return [(ring[k], ring[(k + 1) % 6]) for k in range(6)]


@pytest.mark.parametrize("slope", [0.4, -0.4])
def test_the_weights_of_the_kernel_are_those_of_triangles(slope):
    counts = np.array([5, 4, 1])
    cell = np.array([[2.0, 0, 0], [slope, 2.2, 0], [0, 0, 7.0]])
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    star = _conductivity._tetrahedron_star(counts, reciprocal, np.eye(3)[None], True)
    assert len(star["steps"]) == 7
    around = triangles_around(counts, reciprocal)
    values = np.random.default_rng(3).uniform(1.0, 4.0, (5, 4))
    values[2, 2] = values[2, 1] = values[1, 1]  # corners of one value
    for level in (0.9, 1.7, 2.2, 3.1):
        found = weights_at(values.reshape(-1, 1), counts, star, level)[:, 0]
        expected = [
            sum(
                triangle_weight(
                    [values[i, j]]
                    + [values[(i + s) % 5, (j + t) % 4] for s, t in steps],
                    level,
                )
                for steps in around
            )
            / 2  # of the area of a cell
            for i, j in np.ndindex(5, 4)
        ]
        np.testing.assert_allclose(found, expected, rtol=1e-9, atol=1e-12)


def three_phonons_by_definition(constants, temperature, mesh, thickness, sigma):
    """(N, 3n) gamma in THz of the modes of the whole mesh and (3, 3) the
    conductivity in W/(m K) in the relaxation-time approximation, by their
    definitions; with Gaussians, or with triangles for sigma None. For modes
    of different frequencies."""
    cell = constants.cell
    n, modes = len(cell), 3 * len(cell)
    masses = cell_masses(cell)
    phonons = constants.phonons()
    big = _supercell(cell, constants.supercell)
    a, j, k = np.nonzero((constants.third != 0).any(axis=(3, 4, 5)))
    values = constants.third[a, j, k] * EV * 1e30
    values /= np.sqrt(masses[a] * masses[j % n] * masses[k % n])[:, None, None, None]
    to_b = big.box.minimum_image(big["positions"][j] - big["positions"][a])
    to_c = big.box.minimum_image(big["positions"][k] - big["positions"][a])
    reciprocal = 2 * np.pi * np.linalg.inv(cell.box.matrix).T
    steps = np.array(list(np.ndindex(*mesh)))
    waves = steps / mesh
    w, e = phonons.modes(waves)
    live = w > 1e-4
    omega = np.where(live, w, 1.0) * THZ
    x = HBAR * omega / (KB * temperature)
    occupied = np.where(live, 1 / np.expm1(x), 0.0)
    around = triangles_around(mesh, reciprocal)

    def index(step):
        return int(np.ravel_multi_index(step[:2] % mesh[:2], mesh[:2]))

    def corners(here, step):
        """(6, 3) the points of the mesh around one."""
        return [
            [index(here[:2] + step * np.asarray(s)) for s in ((0, 0), *pair)]
            for pair in around
        ]

    gamma = np.zeros_like(w)
    for q, q1 in np.ndindex(len(waves), len(waves)):
        q2 = index(steps[q] - steps[q1])
        phase = np.exp(
            1j * (to_b @ (waves[q1] @ reciprocal))
            + 1j * (to_c @ ((waves[q] - waves[q1]) @ reciprocal))
        )
        # not those of q2, whose phases are of another cell of the zone
        e2 = phonons.modes(waves[q] - waves[q1])[1]
        phi = np.einsum(
            "tabc,t,lta,mtb,ktc->lmk", values, phase, e[q].conj()[:, a],
            e[q1][:, j % n], e2[:, k % n], optimize=True,
        )  # fmt: skip
        ones, twos = corners(steps[q1], 1), corners(steps[q2], -1)
        for l, m, s in np.ndindex(modes, modes, modes):  # noqa: E741
            if not (live[q, l] and live[q1, m] and live[q2, s]):
                continue

            def delta(first, second):
                """Of w - first w' - second w''."""
                if sigma is not None:
                    z = (w[q, l] - first * w[q1, m] - second * w[q2, s]) / sigma
                    return np.exp(-(z**2) / 2) / (sigma * np.sqrt(2 * np.pi))
                return 0.5 * sum(
                    triangle_weight(
                        first * np.maximum(w[one, m], 0)
                        + second * np.maximum(w[two, s], 0),
                        w[q, l],
                    )
                    for one, two in zip(ones, twos)
                )

            n1, n2 = occupied[q1, m], occupied[q2, s]
            strength = abs(phi[l, m, s]) ** 2 * HBAR**3 / 8
            strength /= 36 * omega[q, l] * omega[q1, m] * omega[q2, s]
            gamma[q, l] += strength * (
                (n1 + n2 + 1) * delta(1, 1) + (n1 - n2) * (delta(-1, 1) - delta(1, -1))
            )
    # Γ in rad/s, from the delta function of THz, to THz
    gamma *= 18 * np.pi / HBAR**2 / len(waves) / THZ / THZ
    v = phonons.group_velocities(waves) * 100.0  # m/s
    heat = np.where(live, KB * x**2 * np.exp(x) / np.expm1(x) ** 2, 0.0)
    lifetime = np.where(gamma > 0, 1e-12 / (4 * np.pi * np.maximum(gamma, 1e-300)), 0)
    area = np.linalg.norm(np.cross(*cell.box.matrix[:2])) * 1e-20
    kappa = np.einsum("ql,qla,qlb->ab", heat * lifetime, v, v)
    return gamma, kappa / (len(waves) * area * thickness * 1e-10)


@pytest.mark.parametrize("sigma", [None, 0.6])
def test_against_the_definition(slanted, sigma):
    mesh = np.array([4, 3, 1])
    gamma, kappa = three_phonons_by_definition(slanted, 200.0, mesh, 5.0, sigma)
    ours = thermal_conductivity(slanted, 200.0, mesh=mesh, thickness=5.0, sigma=sigma)
    assert ours.thickness == 5.0
    at = np.round(ours.q * mesh).astype(int) @ [3, 1, 0]
    np.testing.assert_allclose(
        ours.gamma[0], gamma[at], rtol=1e-6, atol=1e-7 * gamma.max()
    )
    np.testing.assert_allclose(ours.kappa[0], kappa, atol=1e-6 * kappa.max())
    assert (ours.kappa[0, 2] == 0).all() and kappa[0, 0] > 0


@pytest.mark.parametrize("sigma", [None, 0.6])
def test_four_phonons_against_the_golden_rule(slanted, sigma):
    mesh, options = (3, 3, 1), {"thickness": 5.0}
    ours = thermal_conductivity(
        slanted, 200.0, mesh=mesh, sigma=sigma, four_phonons=True, **options
    )
    least = widest(slanted, mesh, **options) if sigma is None else 0.0
    for k in (1, 4):
        expected = golden_rule(slanted, ours.q[k], mesh, 200.0, sigma, least)
        assert expected.max() > 0
        np.testing.assert_allclose(
            ours.gamma_four[0, k], expected, rtol=1e-7, atol=1e-10
        )


def closed(constants):
    """The sheet as a layer of a crystal periodic in every direction, with
    layers that do not feel each other."""
    cell = constants.cell.with_box(
        mdapy.Box(constants.cell.box.matrix, origin=constants.cell.box.origin)
    )
    fourth = dataclasses.replace(constants.fourth, cell=cell)
    return dataclasses.replace(constants, cell=cell, fourth=fourth)


@pytest.fixture
def rounded(monkeypatch):
    """Frequencies the same to the last bit at every height of the zone of
    the stack, as levels at the corners of tetrahedra need."""
    modes = Phonons.modes

    def found(self, q, **options):
        frequencies, vectors = modes(self, q, **options)
        return np.round(frequencies, 9), vectors

    monkeypatch.setattr(Phonons, "modes", found)


ALL = {"mass_variances": True, "boundary": 500.0}


@pytest.mark.parametrize("across", [1, 3])
@pytest.mark.parametrize("method", ["relaxation", "direct"])
@pytest.mark.parametrize("options", [{}, ALL, {"sigma": 0.8}])
@pytest.mark.parametrize("name, mesh", [("graphene", (9, 9)), ("slanted", (6, 5))])
def test_a_stack_of_sheets(request, rounded, name, mesh, options, method, across):
    """The conductance of a layer of a stack, whatever the number of wave
    vectors across it, is that of the sheet."""
    constants = request.getfixturevalue(name)
    options = {**options, "method": method}
    sheet = thermal_conductivity(
        constants, [150.0, 600.0], mesh=(*mesh, 1), thickness=3.0, **options
    )
    stack = thermal_conductivity(
        closed(constants), [150.0, 600.0], mesh=(*mesh, across), **options
    )
    assert stack.thickness is None
    height = constants.cell.box.matrix[2, 2]
    largest = 3.0 * sheet.kappa.max()
    for part in ("kappa", "kappa_coherences"):
        np.testing.assert_allclose(
            3.0 * getattr(sheet, part)[:, :2, :2],
            height * getattr(stack, part)[:, :2, :2],
            atol=1e-8 * largest,
            err_msg=part,
        )
    plane = stack.q[:, 2] == 0
    assert len(sheet.q) == plane.sum()
    for part in ("gamma", "gamma_masses"):
        there = getattr(stack, part)[..., plane, :]
        np.testing.assert_allclose(
            getattr(sheet, part), there, rtol=1e-8, atol=1e-11, err_msg=part
        )


@pytest.mark.parametrize("sigma", [None, 0.8])
@pytest.mark.parametrize("name, mesh", [("graphene", (6, 6)), ("slanted", (4, 3))])
def test_four_phonons_in_a_stack(request, name, mesh, sigma):
    """With one wave vector across: with more, the stack counts collisions
    of two phonons that keep their places in the sheet."""
    constants = request.getfixturevalue(name)
    options = {"mesh": (*mesh, 1), "sigma": sigma, "four_phonons": True}
    sheet = thermal_conductivity(constants, 300.0, thickness=3.0, **options)
    stack = thermal_conductivity(closed(constants), 300.0, **options)
    assert sheet.gamma_four.max() > 1e-4
    np.testing.assert_allclose(
        sheet.gamma_four, stack.gamma_four, rtol=1e-8, atol=1e-12
    )


@pytest.mark.parametrize("sigma", [None, 0.8])
@pytest.mark.parametrize("name", ["graphene", "slanted"])
def test_line_shapes(request, rounded, name, sigma):
    """Those of the stack, on the mesh and off it; the widths are those of the
    conductivity. The height of the wave vector does not matter."""
    constants = request.getfixturevalue(name)
    q = [[0.25, 0.5, 0.0], [0.31, 0.12, 0.0], [0.31, 0.12, 0.4]]
    options = {"q": q, "sigma": sigma, "step": 0.1}
    sheet = line_shapes(constants, 300.0, mesh=4, **options)
    stack = line_shapes(closed(constants), 300.0, mesh=(4, 4, 3), **options)
    size = np.abs(stack.self_energy).max()
    np.testing.assert_allclose(sheet.self_energy, stack.self_energy, atol=1e-8 * size)
    np.testing.assert_allclose(sheet.gamma, stack.gamma, atol=1e-8 * size)
    np.testing.assert_allclose(sheet.gamma[:, 1], sheet.gamma[:, 2], atol=1e-8 * size)
    whole = thermal_conductivity(
        constants, 300.0, mesh=4, thickness=3.0, sigma=sigma, symmetry=False
    )
    at = np.flatnonzero((whole.q == q[0]).all(axis=1))
    if len(at) == 0:  # the opposite wave vector stands for it
        at = np.flatnonzero((whole.q == [0.75, 0.5, 0.0]).all(axis=1))
    np.testing.assert_allclose(sheet.gamma[:, 0], whole.gamma[:, at[0]], rtol=1e-3)


def test_the_reflection_of_a_flat_sheet(graphene):
    """Three phonons scatter only with an even number of them out of the
    plane: the constants of an odd number are zero, those with none widen the
    modes in the plane alone, and what they and those of two do adds up. The
    conductivity is the same along every direction of a hexagonal sheet."""

    def of(third):
        some = ForceConstants(graphene.cell, graphene.supercell, graphene.second, third)
        return thermal_conductivity(some, 300.0, mesh=8, thickness=3.35)

    out = np.array([0, 0, 1])
    number = out[:, None, None] + out[:, None] + out
    third = graphene.third
    assert np.abs(third[..., number % 2 == 1]).max() < 1e-10 * np.abs(third).max()
    whole, none, two = of(third), of(third * (number == 0)), of(third * (number == 2))
    np.testing.assert_allclose(
        whole.gamma, none.gamma + two.gamma, atol=1e-10 * whole.gamma.max()
    )
    _, vectors = graphene.phonons().modes(whole.q)
    height = (np.abs(vectors[..., 2]) ** 2).sum(axis=-1)
    flat = np.abs(height - 1) < 1e-6  # away from crossings
    assert flat.sum() > len(whole.q)
    assert none.gamma[0][flat].max() < 1e-12 * none.gamma.max()
    kappa = whole.kappa[0, :2, :2]
    np.testing.assert_allclose(kappa, kappa[0, 0] * np.eye(2), atol=1e-9 * kappa[0, 0])


def test_most_collisions_in_graphene_pass_the_heat_on(graphene):
    """The normal processes, which the relaxation-time approximation counts as
    a loss: Lindsay, Broido and Mingo, Phys. Rev. B 82, 115427 (2010)."""
    options = {"mesh": 12, "thickness": 3.35}
    relaxed = thermal_conductivity(graphene, 300.0, **options)
    direct = thermal_conductivity(graphene, 300.0, method="direct", **options)
    assert direct.kappa[0, 0, 0] > 3 * relaxed.kappa[0, 0, 0]


def test_the_vectors_of_the_cell_exchanged_and_turned(slanted):
    """Another description of the same sheet gives the same conductivity,
    turned with it."""
    c, s = np.cos(0.7), np.sin(0.7)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    cell = slanted.cell
    other = cell.with_box(
        mdapy.Box(cell.box.matrix[[1, 0, 2]] @ turn.T, pbc=SHEET)
    ).with_columns(positions=cell["positions"] @ turn.T)
    here = _supercell(cell, slanted.supercell)["positions"] @ turn.T
    big = _supercell(other, slanted.supercell)
    apart = big.box.minimum_image((big["positions"][:, None] - here).reshape(-1, 3))
    order = np.linalg.norm(apart, axis=1).reshape(len(here), -1).argmin(axis=1)
    second = np.einsum("iaxy,Xx,Yy->iaXY", slanted.second[:, order], turn, turn)
    third = np.einsum(
        "iabxyz,Xx,Yy,Zz->iabXYZ",
        slanted.third[:, order][:, :, order], turn, turn, turn,
        optimize=True,
    )  # fmt: skip
    options = {"thickness": 3.0, "method": "direct"}
    one = thermal_conductivity(slanted, 300.0, mesh=(5, 4, 1), **options)
    two = thermal_conductivity(
        ForceConstants(other, slanted.supercell, second, third),
        300.0,
        mesh=(4, 5, 1),
        **options,
    )
    np.testing.assert_allclose(
        two.kappa[0], turn @ one.kappa[0] @ turn.T, atol=1e-7 * one.kappa.max()
    )


def test_errors(slanted):
    with pytest.raises(InvalidParameter, match="needs its thickness"):
        thermal_conductivity(slanted, 300.0, mesh=3)
    with pytest.raises(InvalidParameter, match="thickness must be positive"):
        thermal_conductivity(slanted, 300.0, mesh=3, thickness=0.0)
    with pytest.raises(InvalidParameter, match="one wave vector along z"):
        thermal_conductivity(slanted, 300.0, mesh=(3, 3, 2), thickness=3.0)
    with pytest.raises(InvalidParameter, match="one wave vector along z"):
        line_shapes(slanted, 300.0, mesh=(3, 3, 2), q=[0.1, 0, 0])
    wire = slanted.cell.with_box(
        mdapy.Box(slanted.cell.box.matrix, pbc=(True, False, True))
    )
    with pytest.raises(InvalidParameter, match="or a sheet"):
        thermal_conductivity(
            ForceConstants(wire, slanted.supercell, slanted.second, slanted.third),
            300.0,
            mesh=3,
        )
