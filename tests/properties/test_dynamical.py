# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Dynamical matrices on a mesh of wave vectors, with the force constants of
a classical potential in a supercell as their source: the Fourier sum and its
inverse; the matrices of the whole mesh from those of its irreducible wave
vectors by the operations of the crystal (fcc, hcp with its screw axis, a
crystal without symmetry, a mesh that the operations do not keep); the phonons
of the force constants made of them."""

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

pytest.importorskip("spglib")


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
