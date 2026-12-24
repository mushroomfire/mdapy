# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Dynamical matrices on a mesh of wave vectors, with the force constants of
a classical potential in a supercell as their source: the Fourier sum and its
inverse; the matrices of the whole mesh from those of its irreducible wave
vectors by the operations of the crystal (fcc, hcp with its screw axis, a
crystal without symmetry, a mesh that the operations do not keep); the phonons
of the force constants made of them; the operations that keep a wave vector,
the atoms they do not relate, and the matrices from the rows of those atoms
alone."""

import numpy as np
import pytest

from mdapy.analysis._symmetry import _symmetry
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.properties import _dynamical
from mdapy.properties._phonons import Phonons, _lattice_points, _masses, _symmetrized
from mdapy.properties.phonons import phonons, primitive_cell

from calculators.eam_files import write_setfl


@pytest.fixture(scope="module")
def potential(tmp_path_factory):
    return EAM(write_setfl(tmp_path_factory.mktemp("eam") / "CuNi.eam.alloy"))


def crystal(kind):
    if kind == "low":  # two atoms off every site of symmetry
        cell = primitive_cell(build_crystal("fcc", 3.4, elements="Cu"))
        box = 1.6 * cell.box.matrix * np.array([[1.0], [1.04], [0.97]])
        fractions = np.array([[0.0, 0.0, 0.0], [0.47, 0.52, 0.55]])
        return System(fractions @ box, Box(box), elements=["Cu", "Cu"])
    return primitive_cell(build_crystal(kind, 3.3, elements="Cu"))


def test_mesh_points():
    points = _dynamical.mesh_points(np.array([2, 1, 3]))
    assert points.shape == (6, 3)
    np.testing.assert_allclose(points[:4], [[0, 0, 0], [0, 0, 1 / 3], [0, 0, 2 / 3], [0.5, 0, 0]])  # fmt: skip
    # the cells of the supercell in the order of its force constants
    np.testing.assert_array_equal(
        _lattice_points(np.diag([2, 1, 3])), np.rint(points * [2, 1, 3])
    )


@pytest.mark.parametrize(
    "kind, counts, stars", [("fcc", (2, 2, 2), 3), ("hcp", (3, 3, 2), 6)]
)
def test_the_mesh_from_its_irreducible_wave_vectors(potential, kind, counts, stars):
    cell = crystal(kind)
    counts = np.array(counts)
    known = phonons(cell, potential, supercell=counts, displacement=1e-3, symmetry=True)
    constants = known.force_constants
    points = _dynamical.mesh_points(counts)
    matrices = np.array(
        [_dynamical.from_force_constants(counts, constants, q) for q in points]
    )
    # the Fourier sum and its inverse
    np.testing.assert_allclose(
        _dynamical.force_constants(counts, matrices), constants, atol=1e-12
    )
    # Hermitian, and that of -q the conjugate
    np.testing.assert_allclose(matrices, matrices.conj().transpose(0, 2, 1), atol=1e-9)
    operations = _symmetry(cell, True)
    first = _dynamical.irreducible(counts, operations.rotations)
    assert len(first) == stars and first[0] == 0
    fractions = cell["positions"] @ np.linalg.inv(cell.box.matrix)
    whole = _dynamical.complete(
        counts, fractions, operations.rotations, operations.cartesian, operations.atoms,
        {int(i): matrices[i] for i in first},
    )  # fmt: skip
    np.testing.assert_allclose(whole, matrices, atol=1e-8 * np.abs(matrices).max())
    # the phonons of the force constants of the whole mesh, anywhere
    matrix = np.diag(counts)
    again = Phonons(
        cell, matrix,
        _symmetrized(_dynamical.force_constants(counts, whole), matrix), _masses(cell),
    )  # fmt: skip
    q = np.random.default_rng(0).random((6, 3))
    np.testing.assert_allclose(again.frequencies(q), known.frequencies(q), atol=1e-7)


def test_a_mesh_the_operations_do_not_keep(potential):
    """Two cells along one vector of fcc: most operations of the crystal take
    (1/2, 0, 0) off the mesh, and those images are passed over; the others
    leave each matrix as it is."""
    cell = crystal("fcc")
    counts = np.array([2, 1, 1])
    known = phonons(cell, potential, supercell=counts, displacement=1e-3, symmetry=True)
    points = _dynamical.mesh_points(counts)
    matrices = np.array(
        [_dynamical.from_force_constants(counts, known.force_constants, q) for q in points]
    )  # fmt: skip
    operations = _symmetry(cell, True)
    first = _dynamical.irreducible(counts, operations.rotations)
    np.testing.assert_array_equal(first, [0, 1])
    fractions = cell["positions"] @ np.linalg.inv(cell.box.matrix)
    whole = _dynamical.complete(
        counts, fractions, operations.rotations, operations.cartesian, operations.atoms,
        {0: matrices[0], 1: matrices[1]},
    )  # fmt: skip
    np.testing.assert_allclose(whole, matrices, atol=1e-8 * np.abs(matrices).max())


def test_without_symmetry(potential):
    cell = crystal("low")
    counts = np.array([2, 1, 2])
    known = phonons(cell, potential, supercell=counts, displacement=1e-3, symmetry=False)  # fmt: skip
    points = _dynamical.mesh_points(counts)
    matrices = np.array(
        [_dynamical.from_force_constants(counts, known.force_constants, q) for q in points]
    )  # fmt: skip
    # time reversal alone: each q with -q, here itself
    identity = np.eye(3, dtype=int)[None]
    first = _dynamical.irreducible(counts, identity)
    np.testing.assert_array_equal(first, np.arange(4))
    fractions = cell["positions"] @ np.linalg.inv(cell.box.matrix)
    whole = _dynamical.complete(
        counts, fractions, identity, np.eye(3)[None], np.arange(2)[None],
        {int(i): matrices[i] for i in first},
    )  # fmt: skip
    np.testing.assert_allclose(whole, matrices, atol=1e-9 * np.abs(matrices).max())
    with pytest.raises(ValueError, match="do not reach"):
        _dynamical.complete(
            counts, fractions, identity, np.eye(3)[None], np.arange(2)[None],
            {0: matrices[0]},
        )  # fmt: skip


@pytest.mark.parametrize(
    "kind, counts", [("fcc", (2, 2, 2)), ("hcp", (3, 3, 2)), ("low", (3, 1, 2))]
)
def test_the_moments_of_the_mesh(kind, counts):
    """The change of a number of each atom, the sum of a function of the
    distances to all the others, with the positions of the atoms of the
    supercell: carried by the operations from the columns of the atoms they
    do not relate at the irreducible wave vectors, and summed."""
    cell, counts = crystal(kind), np.array(counts)
    n, matrix = len(cell), cell.box.matrix
    cells = np.indices(tuple(counts)).reshape(3, -1).T
    images = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    # atom I of the first cell, atom J of the cell R: d/du_J of exp(-r^2 / 2)
    apart = (cells @ matrix)[None, :, None] + cell["positions"][None, None] - cell["positions"][:, None, None]  # fmt: skip
    vectors = apart[..., None, :] + (images * counts) @ matrix
    squares = (vectors**2).sum(axis=-1)
    each = -np.exp(-squares / 2) * (squares > 1e-9)
    expected = (each[..., None] * vectors).sum(axis=-2)  # (n, S, n, 3)
    expected[np.arange(n), 0, np.arange(n)] -= expected.sum(axis=(1, 2))
    points = _dynamical.mesh_points(counts)
    phases = np.exp(2j * np.pi * (cells @ points.T))
    changes = np.einsum("rq,irjb->qijb", phases, expected).reshape(len(points), n, -1)
    np.testing.assert_allclose(
        _dynamical.moment_constants(counts, changes),
        expected.reshape(n, -1, 3), atol=1e-12,
    )  # fmt: skip
    operations = _symmetry(cell, True)
    fractions = cell["positions"] @ np.linalg.inv(matrix)
    known: dict = {}
    for i in _dynamical.irreducible(counts, operations.rotations):
        group, _ = _dynamical.small_group(points[i], counts, operations.rotations)
        for moved, _ in _dynamical.unrelated_atoms(operations.atoms[group]):
            part = np.zeros_like(changes[i])
            columns = (3 * moved[:, None] + np.arange(3)).ravel()
            part[:, columns] = changes[i][:, columns]
            known.setdefault(int(i), []).append((part, moved))
    given = (counts, fractions, operations.rotations, operations.cartesian, operations.atoms)  # fmt: skip
    whole = _dynamical.complete_moments(*given, known)
    np.testing.assert_allclose(whole, changes, atol=1e-10)
    del known[0]
    with pytest.raises(ValueError, match="columns do not reach"):
        _dynamical.complete_moments(*given, known)


def test_the_operations_that_keep_a_wave_vector():
    cell = crystal("fcc")
    rotations = _symmetry(cell, True).rotations
    mesh = np.array([4, 4, 4])
    # Gamma: every operation, and every one again with time reversal
    group, reversals = _dynamical.small_group(np.zeros(3), mesh, rotations)
    assert len(group) == 96 and reversals.sum() == 48
    # L, X and W (in 2 pi / a) are their own opposites to within a reciprocal
    # lattice vector
    for q, order in [((0.5, 0.5, 0.5), 12), ((1.0, 0.0, 0.0), 16), ((1.0, 0.5, 0.0), 8)]:  # fmt: skip
        fraction = cell.box.matrix @ np.array(q) / 3.3
        group, reversals = _dynamical.small_group(fraction, mesh, rotations)
        assert len(group) == 2 * order and reversals.sum() == order
    # inside the zone: the operations of the line, and as many that turn it over
    inside = cell.box.matrix @ np.array([0.25, 0.25, 0.25]) / 3.3
    group, reversals = _dynamical.small_group(inside, mesh, rotations)
    assert len(group) == 12 and reversals.sum() == 6
    # a group: the product of two is one of them, with the reversals of both
    found = {(rotations[k].tobytes(), bool(r)) for k, r in zip(group, reversals)}
    for a, ra in zip(group, reversals):
        for b, rb in zip(group, reversals):
            assert ((rotations[a] @ rotations[b]).tobytes(), bool(ra ^ rb)) in found
    # each takes q to itself, or to its opposite
    for k, back in zip(group, reversals):
        image = np.linalg.solve(rotations[k].T.astype(float), inside)
        apart = image - (-inside if back else inside)
        np.testing.assert_allclose(apart, np.rint(apart), atol=1e-12)
    # a general wave vector: the identity, and inversion with time reversal
    group, reversals = _dynamical.small_group(np.array([0.1, 0.27, -0.4]), mesh, rotations)  # fmt: skip
    assert len(group) == 2 and reversals.tolist() == [False, True]
    # a grid of the density that all keep, and one that few do
    translations = _symmetry(cell, True).translations
    group, _ = _dynamical.small_group(np.zeros(3), mesh, rotations, translations, (20, 20, 20))  # fmt: skip
    assert len(group) == 96
    group, _ = _dynamical.small_group(np.zeros(3), mesh, rotations, translations, (20, 24, 30))  # fmt: skip
    assert 0 < len(group) < 96
    # diamond: half its operations move the crystal by a quarter of each vector
    diamond = _symmetry(
        primitive_cell(build_crystal("diamond", 3.6, elements="Cu")), True
    )
    assert len(_dynamical.small_group(np.zeros(3), mesh, diamond.rotations, diamond.translations, (20, 20, 20))[0]) == 96  # fmt: skip
    assert len(_dynamical.small_group(np.zeros(3), mesh, diamond.rotations, diamond.translations, (18, 18, 18))[0]) == 48  # fmt: skip
    # a mesh that few operations keep
    group, _ = _dynamical.small_group(np.zeros(3), np.array([4, 2, 3]), rotations)
    assert 0 < len(group) < 96
    turn = np.linalg.inv(rotations[group].transpose(0, 2, 1).astype(float))
    steps = turn * np.array([4, 2, 3])[:, None] / np.array([4, 2, 3])[None, :]
    np.testing.assert_allclose(steps, np.rint(steps), atol=1e-12)


def test_the_atoms_the_operations_do_not_relate():
    # hcp: the screw axis takes one atom to the other; the mirrors keep both
    atoms = _symmetry(crystal("hcp"), True).atoms
    (found, keeping), = _dynamical.unrelated_atoms(atoms)  # fmt: skip
    assert found.tolist() == [0] and len(keeping) == 12
    assert (atoms[keeping][:, 0] == 0).all()
    (found, keeping), = _dynamical.unrelated_atoms(atoms, together=True)  # fmt: skip
    assert found.tolist() == [0, 1] and len(keeping) == 24
    # atoms that no operation relates, kept by different ones
    images = np.array([[0, 1, 2, 3], [0, 1, 3, 2], [1, 0, 2, 3], [1, 0, 3, 2]])
    sets = _dynamical.unrelated_atoms(images)
    assert [(a.tolist(), k.tolist()) for a, k in sets] == [([0], [0, 1]), ([2], [0, 2])]
    # and those kept by the same operations together
    sets = _dynamical.unrelated_atoms(images[:2])
    assert [(a.tolist(), k.tolist()) for a, k in sets] == [([0, 1], [0, 1]), ([2], [0])]


@pytest.mark.parametrize("kind, counts", [("fcc", (2, 2, 2)), ("hcp", (3, 3, 2))])
def test_the_mesh_from_the_rows_of_unrelated_atoms(potential, kind, counts):
    """The matrices of the irreducible wave vectors known only in the rows
    of the atoms that the operations of each wave vector do not relate."""
    cell = crystal(kind)
    counts = np.array(counts)
    known = phonons(cell, potential, supercell=counts, displacement=1e-3, symmetry=True)
    points = _dynamical.mesh_points(counts)
    matrices = np.array(
        [_dynamical.from_force_constants(counts, known.force_constants, q) for q in points]
    )  # fmt: skip
    operations = _symmetry(cell, True)
    fractions = cell["positions"] @ np.linalg.inv(cell.box.matrix)
    n = len(fractions)
    parts, fewer = {}, False
    for index in _dynamical.irreducible(counts, operations.rotations):
        group, _ = _dynamical.small_group(points[index], counts, operations.rotations)
        parts[int(index)] = []
        for found, _ in _dynamical.unrelated_atoms(operations.atoms[group]):
            rows = np.zeros_like(matrices[index])
            mine = (3 * found[:, None] + np.arange(3)).ravel()
            rows[mine] = matrices[index][mine]
            parts[int(index)].append((rows, found))
            fewer = fewer or len(found) < n
    assert fewer == (kind == "hcp")
    whole = _dynamical.complete(
        counts, fractions, operations.rotations, operations.cartesian, operations.atoms, parts
    )  # fmt: skip
    np.testing.assert_allclose(whole, matrices, atol=1e-8 * np.abs(matrices).max())
    if (
        kind == "hcp"
    ):  # the rows of one atom carried by the operations that keep it alone
        keeping = (operations.atoms == np.arange(n)).all(axis=1)
        with pytest.raises(ValueError, match="do not reach"):
            _dynamical.complete(
                counts, fractions, operations.rotations[keeping], operations.cartesian[keeping],
                operations.atoms[keeping], parts,
            )  # fmt: skip
