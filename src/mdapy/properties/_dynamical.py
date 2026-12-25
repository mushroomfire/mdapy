# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Dynamical matrices on a mesh of wave vectors: those of the whole mesh from
the ones of its irreducible wave vectors by the operations of the crystal, and
their Fourier sum, the force constants of the supercell the mesh belongs to;
the operations that keep one wave vector, and the atoms whose displacements
they do not relate.

A dynamical matrix here is D(Ia, Jb; q), (3 N, 3 N) complex with rows and
columns 3 I + a: the second derivative of the energy of a cell by conj(u_Ia)
and u_Jb when atom J of the cell at the lattice vector R moves by u_Jb
exp(iq.R), not divided by the masses; D(q) = sum_R C(0 I, R J) exp(iq.R) of
the force constants C. Wave vectors are fractions of the reciprocal lattice
vectors."""

import numpy as np


def mesh_points(counts: np.ndarray) -> np.ndarray:
    """The wave vectors of a mesh through Γ.

    Parameters
    ----------
    counts : numpy.ndarray
        (3,) int64 wave vectors along each reciprocal lattice vector.

    Returns
    -------
    numpy.ndarray
        (Q, 3) float64 the wave vectors (i / n1, j / n2, k / n3), the third
        index the fastest.
    """
    counts = np.asarray(counts, dtype=int)
    index = np.indices(tuple(counts)).reshape(3, -1).T
    return index / counts


def _place(q: np.ndarray, counts: np.ndarray) -> int | None:
    """The index in ``mesh_points`` of a wave vector, modulo the reciprocal
    lattice; None off the mesh."""
    scaled = q * counts
    whole = np.rint(scaled)
    if np.abs(scaled - whole).max() > 1e-6:
        return None
    i, j, k = (int(w) % int(c) for w, c in zip(whole, counts))
    return (i * int(counts[1]) + j) * int(counts[2]) + k


def _smooth(fractions: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(3 N, 3 N) the phases exp(iq.(x_J - x_I)) that take a dynamical matrix
    to the one whose displacements turn with the positions of the atoms."""
    turn = np.exp(2j * np.pi * (fractions @ q))
    return np.repeat(turn.conj(), 3)[:, None] * np.repeat(turn, 3)[None, :]


def irreducible(counts: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """The wave vectors of a mesh that the operations of the crystal and time
    reversal do not relate to one before them.

    Parameters
    ----------
    counts : numpy.ndarray
        (3,) int64 wave vectors along each reciprocal lattice vector.
    rotations : numpy.ndarray
        (K, 3, 3) int32 the rotations of the operations on fractional
        coordinates.

    Returns
    -------
    numpy.ndarray
        (F,) int64 their indices in ``mesh_points``.
    """
    return np.unique(stars(counts, rotations))


def stars(counts: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """(Q,) int64 of each wave vector of ``mesh_points`` the first one that
    the operations of the crystal and time reversal, as ``irreducible`` takes
    them, relate it to."""
    counts = np.asarray(counts, dtype=int)
    points = mesh_points(counts)
    first = np.full(len(points), -1, dtype=np.int64)
    for i, q in enumerate(points):
        if first[i] >= 0:
            continue
        first[i] = i
        for r in rotations:
            image = r.T @ q
            for sign in (1.0, -1.0):
                j = _place(sign * image, counts)
                if j is not None:
                    first[j] = i
    return first


def small_group(
    q: np.ndarray,
    mesh: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray | None = None,
    grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The operations of a crystal that keep a wave vector and a mesh: those
    that take the wave vector to itself, and those that take it to its
    opposite, which time reversal brings back, each to within a reciprocal
    lattice vector. An operation that does both is there twice.

    Parameters
    ----------
    q : numpy.ndarray
        (3,) float64 the wave vector.
    mesh : numpy.ndarray
        (3,) int64 wave vectors of a mesh through Γ along each reciprocal
        lattice vector, which the operations must take to itself.
    rotations : numpy.ndarray
        (K, 3, 3) int32 the rotations R of the operations x -> R x + t on
        fractional coordinates, a group.
    translations : numpy.ndarray, optional
        (K, 3) float64 their translations t, with ``grid``.
    grid : numpy.ndarray, optional
        (3,) int64 the points of a grid along each vector of the cell, which
        the operations must take to itself too, as those of a density on it
        do. Default none.

    Returns
    -------
    tuple of numpy.ndarray
        (S,) int64 the indices of the operations, and (S,) bool whether each
        takes the wave vector to its opposite and is joined with time
        reversal: a group.
    """
    q = np.asarray(q, dtype=float)
    mesh = np.asarray(mesh, dtype=float)
    index, reversals = [], []
    for k, r in enumerate(np.asarray(rotations)):
        # the wave vectors turn with the inverse transpose of R
        turn = np.linalg.inv(r.T.astype(float))
        steps = turn * mesh[:, None] / mesh[None, :]
        if np.abs(steps - np.rint(steps)).max() > 1e-8:
            continue
        if grid is not None:
            points = np.asarray(grid, dtype=float)
            moved = np.concatenate([
                (r * points[:, None] / points[None, :]).ravel(),
                np.asarray(translations, dtype=float)[k] * points,
            ])  # fmt: skip
            if np.abs(moved - np.rint(moved)).max() > 1e-6:
                continue
        image = turn @ q
        for sign in (1.0, -1.0):
            apart = image - sign * q
            if np.abs(apart - np.rint(apart)).max() < 1e-6:
                index.append(k)
                reversals.append(sign < 0)
    return np.array(index, dtype=np.int64), np.array(reversals, dtype=bool)


def unrelated_atoms(
    atoms: np.ndarray, together: bool = False
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The atoms that a group of operations does not relate, each with the
    operations that keep it: the displacements of these atoms, each found
    with its own operations, give those of every atom.

    Parameters
    ----------
    atoms : numpy.ndarray
        (S, N) int32 the atom each operation of the group takes atom I to.
    together : bool, optional
        Every atom with the whole group instead. Default False.

    Returns
    -------
    list of tuple
        (A,) int64 atoms in rising order with the (H,) int64 operations that
        keep each of them, the atoms kept by the same operations together.
    """
    atoms = np.asarray(atoms)
    count, n = atoms.shape
    if together:
        return [(np.arange(n), np.arange(count))]
    reached = np.zeros(n, dtype=bool)
    kept: dict[tuple, list[int]] = {}
    for i in range(n):
        if reached[i]:
            continue
        reached[atoms[:, i]] = True
        kept.setdefault(tuple(np.flatnonzero(atoms[:, i] == i)), []).append(i)
    return [
        (np.array(found, dtype=np.int64), np.array(group, dtype=np.int64))
        for group, found in kept.items()
    ]


def _carried(q, matrix, rows, fractions, rotations, cartesian, atoms):
    """The rows ``rows`` (atoms) of a dynamical matrix at q carried by each
    operation, and by each with time reversal: the wave vector they land on,
    the rows (3 A,) of the matrix they are there, and that matrix."""
    n = len(fractions)
    smooth = (matrix * _smooth(fractions, q)).reshape(n, 3, n, 3)
    for r, c, to in zip(rotations, cartesian, atoms):
        # the wave vector turns with the inverse transpose of R
        image = np.linalg.solve(r.T.astype(float), q)
        turned = np.zeros_like(smooth)
        turned[np.ix_(to, range(3), to, range(3))] = np.einsum(
            "ax,ixjy,by->iajb", c, smooth, c
        )
        turned = turned.reshape(3 * n, 3 * n)
        there = np.repeat(to[rows], 3) * 3 + np.tile(np.arange(3), len(rows))
        for sign in (1.0, -1.0):
            found = turned if sign > 0 else turned.conj()
            yield (
                sign * image,
                there,
                found * _smooth(fractions, sign * image).conj(),
            )


def complete(
    counts: np.ndarray,
    fractions: np.ndarray,
    rotations: np.ndarray,
    cartesian: np.ndarray,
    atoms: np.ndarray,
    known: dict[int, np.ndarray],
) -> np.ndarray:
    """The dynamical matrices of a whole mesh from those of some of its wave
    vectors: each known one carried by every operation of the crystal, and by
    time reversal, to the wave vectors of its star, and the images that meet
    at a wave vector averaged, so that each matrix has the symmetry of its
    wave vector.

    Parameters
    ----------
    counts : numpy.ndarray
        (3,) int64 wave vectors along each reciprocal lattice vector.
    fractions : numpy.ndarray
        (N, 3) float64 the positions of the atoms, fractions of the cell
        vectors.
    rotations : numpy.ndarray
        (K, 3, 3) int32 the rotations R of the operations x -> R x + t on
        fractional coordinates.
    cartesian : numpy.ndarray
        (K, 3, 3) float64 the same on Cartesian vectors.
    atoms : numpy.ndarray
        (K, N) int32 the atom each operation takes atom I to.
    known : dict
        The (3 N, 3 N) complex dynamical matrix of each index of
        ``mesh_points`` it holds; or a list of pairs of such a matrix and
        the (A,) int64 atoms whose rows of it are known, each pair with rows
        the operations and time reversal alone relate to those of others,
        such as their sums over the irreducible wave vectors of a mesh of
        the electrons under the operations that keep these atoms.

    Returns
    -------
    numpy.ndarray
        (Q, 3 N, 3 N) complex128 the dynamical matrices of the mesh.

    Raises
    ------
    ValueError
        If no known row reaches some row of a wave vector of the mesh.
    """
    counts = np.asarray(counts, dtype=int)
    fractions = np.asarray(fractions, dtype=float)
    points = mesh_points(counts)
    n = len(fractions)
    out = np.zeros((len(points), 3 * n, 3 * n), dtype=complex)
    met = np.zeros((len(points), n), dtype=int)
    parts = [
        (index, np.asarray(matrix), np.asarray(rows, dtype=int))
        for index, given in known.items()
        for matrix, rows in (
            given if isinstance(given, list) else [(given, np.arange(n))]
        )
    ]
    for index, matrix, rows in parts:
        for image, there, found in _carried(
            points[index], matrix, rows, fractions, rotations, cartesian, atoms
        ):
            at = _place(image, counts)
            if at is not None:
                out[at, there] += found[there]
                met[at, there[::3] // 3] += 1
    if not met.all():
        raise ValueError("the known rows do not reach the whole mesh")
    out /= np.repeat(met, 3, axis=1)[:, :, None]
    return 0.5 * (out + out.conj().transpose(0, 2, 1))


def complete_moments(
    counts: np.ndarray,
    fractions: np.ndarray,
    rotations: np.ndarray,
    cartesian: np.ndarray,
    atoms: np.ndarray,
    known: dict[int, list],
) -> np.ndarray:
    """The changes of the moments of the atoms with the displacements at a
    whole mesh of wave vectors from those of some, as ``complete`` for the
    dynamical matrices: M(I, Jb; q) = sum_R T(0 I, R J b) exp(iq.R), a moment
    a number that an operation takes from atom to atom.

    Parameters
    ----------
    counts, fractions, rotations, cartesian, atoms
        As in ``complete``; the operations keep the moment of every atom.
    known : dict
        Of each index of ``mesh_points`` it holds, a list of pairs of a
        (N, 3 N) complex M and the (A,) int64 atoms J whose columns it has.

    Returns
    -------
    numpy.ndarray
        (Q, N, 3 N) complex128 the changes at the mesh.

    Raises
    ------
    ValueError
        If no known column reaches some column of a wave vector of the mesh.
    """
    counts = np.asarray(counts, dtype=int)
    points, n = mesh_points(counts), len(fractions)
    out = np.zeros((len(points), n, n, 3), dtype=complex)
    met = np.zeros((len(points), n), dtype=int)

    def smooth(q):
        turn = np.exp(2j * np.pi * (np.asarray(fractions, dtype=float) @ q))
        return (turn.conj()[:, None] * turn[None, :])[:, :, None]

    for index, given in known.items():
        q = points[index]
        for change, columns in given:
            columns = np.asarray(columns, dtype=int)
            still = np.asarray(change).reshape(n, n, 3) * smooth(q)
            for r, c, to in zip(rotations, cartesian, atoms):
                image = np.linalg.solve(r.T.astype(float), q)
                turned = np.zeros_like(still)
                turned[np.ix_(to, to)] = still @ c.T
                for sign in (1.0, -1.0):
                    at = _place(sign * image, counts)
                    if at is None:
                        continue
                    found = turned if sign > 0 else turned.conj()
                    # the phases of the wave vector of the mesh, which the
                    # image may leave by a reciprocal lattice vector
                    found = found * smooth(sign * image).conj()
                    out[at][:, to[columns]] += found[:, to[columns]]
                    met[at, to[columns]] += 1
    if not met.all():
        raise ValueError("the known columns do not reach the whole mesh")
    return (out / met[:, None, :, None]).reshape(len(points), n, 3 * n)


def moment_constants(counts: np.ndarray, changes: np.ndarray) -> np.ndarray:
    """The change of the moment of each atom of the cell with the position of
    each atom of the supercell of a mesh, the Fourier sum of
    ``complete_moments``: (N, N Q, 3) float64, the atoms of the supercell in
    the order of ``force_constants``."""
    counts = np.asarray(counts, dtype=int)
    points = mesh_points(counts)
    cells = np.indices(tuple(counts)).reshape(3, -1).T
    n = changes.shape[1]
    phases = np.exp(-2j * np.pi * (cells @ points.T))
    blocks = np.einsum("rq,qab->rab", phases, changes).real / len(points)
    blocks = blocks.reshape(len(cells), n, n, 3).transpose(1, 0, 2, 3)
    return np.ascontiguousarray(blocks.reshape(n, len(cells) * n, 3))


def force_constants(counts: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    """The force constants of the supercell of a mesh from the dynamical
    matrices of its wave vectors, their Fourier sum.

    Parameters
    ----------
    counts : numpy.ndarray
        (3,) int64 wave vectors along each reciprocal lattice vector, the
        repeats of the cell along its vectors in the supercell.
    matrices : numpy.ndarray
        (Q, 3 N, 3 N) complex128 the dynamical matrices at ``mesh_points``.

    Returns
    -------
    numpy.ndarray
        (N, N Q, 3, 3) float64 the second derivatives of the energy by the
        positions of each atom of the cell and of each atom of the supercell,
        whose cells follow one another as the wave vectors of ``mesh_points``
        do, each with the atoms of the cell in their order.
    """
    counts = np.asarray(counts, dtype=int)
    points = mesh_points(counts)
    cells = np.indices(tuple(counts)).reshape(3, -1).T
    n = matrices.shape[1] // 3
    phases = np.exp(-2j * np.pi * (cells @ points.T))  # (cells, Q)
    blocks = np.einsum("rq,qab->rab", phases, matrices).real / len(points)
    blocks = blocks.reshape(len(cells), n, 3, n, 3).transpose(1, 0, 3, 2, 4)
    return np.ascontiguousarray(blocks.reshape(n, len(cells) * n, 3, 3))


def from_force_constants(
    counts: np.ndarray, constants: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """The dynamical matrix at a wave vector of the mesh from the force
    constants of its supercell, the inverse of ``force_constants``.

    Parameters
    ----------
    counts : numpy.ndarray
        (3,) int64 the repeats of the cell in the supercell.
    constants : numpy.ndarray
        (N, N Q, 3, 3) float64 force constants as ``force_constants`` gives
        them.
    q : numpy.ndarray
        (3,) float64 a wave vector of the mesh.

    Returns
    -------
    numpy.ndarray
        (3 N, 3 N) complex128 the dynamical matrix.
    """
    counts = np.asarray(counts, dtype=int)
    cells = np.indices(tuple(counts)).reshape(3, -1).T
    n = constants.shape[0]
    phases = np.exp(2j * np.pi * (cells @ np.asarray(q, dtype=float)))
    blocks = constants.reshape(n, len(cells), n, 3, 3)
    return np.einsum("r,irjab->iajb", phases, blocks).reshape(3 * n, 3 * n)
