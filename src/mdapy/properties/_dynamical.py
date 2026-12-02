# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Dynamical matrices on a mesh of wave vectors: those of the whole mesh from
the ones of its irreducible wave vectors by the operations of the crystal, and
their Fourier sum, the force constants of the supercell the mesh belongs to.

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
    counts = np.asarray(counts, dtype=int)
    points = mesh_points(counts)
    reached = np.zeros(len(points), dtype=bool)
    first = []
    for i, q in enumerate(points):
        if reached[i]:
            continue
        first.append(i)
        for r in rotations:
            image = r.T @ q
            for sign in (1.0, -1.0):
                j = _place(sign * image, counts)
                if j is not None:
                    reached[j] = True
    return np.array(first, dtype=np.int64)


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
        ``mesh_points`` it holds.

    Returns
    -------
    numpy.ndarray
        (Q, 3 N, 3 N) complex128 the dynamical matrices of the mesh.

    Raises
    ------
    ValueError
        If no known wave vector reaches some wave vector of the mesh.
    """
    counts = np.asarray(counts, dtype=int)
    fractions = np.asarray(fractions, dtype=float)
    points = mesh_points(counts)
    n = len(fractions)
    out = np.zeros((len(points), 3 * n, 3 * n), dtype=complex)
    met = np.zeros(len(points), dtype=int)
    for index, matrix in known.items():
        q = points[index]
        smooth = (np.asarray(matrix) * _smooth(fractions, q)).reshape(n, 3, n, 3)
        for r, c, to in zip(rotations, cartesian, atoms):
            # the wave vector turns with the inverse transpose of R
            image = np.linalg.solve(r.T.astype(float), q)
            turned = np.zeros_like(smooth)
            turned[np.ix_(to, range(3), to, range(3))] = np.einsum(
                "ax,ixjy,by->iajb", c, smooth, c
            )
            turned = turned.reshape(3 * n, 3 * n)
            for sign in (1.0, -1.0):
                at = _place(sign * image, counts)
                if at is None:
                    continue
                there = turned if sign > 0 else turned.conj()
                out[at] += there * _smooth(fractions, sign * image).conj()
                met[at] += 1
    if not met.all():
        raise ValueError("the known wave vectors do not reach the whole mesh")
    out /= met[:, None, None]
    return 0.5 * (out + out.conj().transpose(0, 2, 1))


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
