# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The harmonic lattice under forces and displacements that do not change along
a line: its Green function, and how its sublattices shift under a strain."""

from typing import Any

import numpy as np

from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._force_constants import ForceConstants
from mdapy.properties._phonons import Phonons, _lattice_points

# the Green function comes from lattices repeated after these multiples of a
# length of at least _NEAREST times the largest distance
_REPEATS = (2, 3, 4, 6)
_NEAREST = 2.0
# atoms farther than this (Å) from every site of the crystal do not fit it
_TOLERANCE = 1e-3
# sublattices that shift less than this (Å per unit of strain) stay
_SHIFT = 1e-2
# the information of a cylinder whose sublattices are shifted by the strain
SHIFTED = "sublattices_shifted"


class LineLattice:
    """The harmonic crystal of force constants along z: ``constants`` (M, 3n,
    3n) between the atoms of a cell and those of the cells (M, 2) away from
    it along the first two vectors, summed along the third."""

    def __init__(self, force_constants: Any):
        if isinstance(force_constants, Phonons):
            second = force_constants.force_constants
            supercell = force_constants.supercell
            if force_constants.epsilon is not None:
                raise InvalidParameter(
                    "force constants with dipoles of long range (with_dielectric) "
                    "have no Green function of a line here"
                )
        elif isinstance(force_constants, ForceConstants):
            second = force_constants.second
            supercell = force_constants.supercell_second
        else:
            raise InvalidParameter(
                "force_constants must be Phonons or ForceConstants, not "
                f"{type(force_constants).__name__}"
            )
        cell = force_constants.cell
        matrix = cell.box.matrix
        if not cell.box.pbc.all():
            raise InvalidParameter(
                "force_constants must be those of a crystal periodic in every direction"
            )
        if np.abs(matrix[2, :2]).max() > _TOLERANCE:
            raise InvalidParameter(
                "the third vector of the cell of force_constants must be along z, "
                "the line of the dislocation"
            )
        self.cell, self.n, self.period = cell, len(cell), abs(matrix[2, 2])
        self.cells, self.constants = _summed(cell, supercell, second)
        # a uniform translation costs nothing
        whole = self.constants.sum(axis=0).reshape(self.n, 3, self.n, 3).sum(axis=2)
        home = int(np.flatnonzero((self.cells == 0).all(axis=1))[0])
        for a in range(self.n):
            self.constants[home, 3 * a : 3 * a + 3, 3 * a : 3 * a + 3] -= whole[a]
        # the matrix at k = 0 and its inverse on all but the translations
        zero = self.constants.sum(axis=0)
        values, vectors = np.linalg.eigh(0.5 * (zero + zero.T))
        if self.n > 1 and values[3:].min() <= 0:
            raise _unstable()
        part = vectors[:, 3:]
        self.optical = (part / values[3:]) @ part.T

    def shifts(self) -> np.ndarray:
        """(n, 3, 2, 3) displacements in Å of each atom of the cell, along
        each axis, under a displacement field whose component c grows along
        x or y by 1: the last two axes are (x or y, c). They add up to zero."""
        across = self.cell.box.matrix[:2, :2]
        x = self.cell["positions"][:, :2]
        forces = np.zeros((3 * self.n, 2, 3))
        for cell, constants in zip(self.cells, self.constants):
            field = x + cell @ across  # (n, 2)
            block = constants.reshape(3 * self.n, self.n, 3)
            forces -= np.einsum("ijc,ja->iac", block, field)
        return (self.optical @ forces.reshape(3 * self.n, 6)).reshape(self.n, 3, 2, 3)

    def shifted(self) -> bool:
        """Whether a strain shifts the sublattices against each other: not if
        every atom is a center of inversion."""
        return bool(np.abs(self.shifts()).max() > _SHIFT)

    def sites(self, crystal: System) -> tuple[np.ndarray, np.ndarray]:
        """The cell (N, 2) of each atom of a crystal and which atom of the
        cell (N,) it is."""
        matrix, own = self.cell.box.matrix, self.cell["positions"]
        inverse = np.linalg.inv(matrix)
        best = np.full(len(crystal), np.inf)
        cells = np.zeros((len(crystal), 3), dtype=int)
        atoms = np.zeros(len(crystal), dtype=int)
        for a in range(self.n):
            fractional = (crystal["positions"] - own[a]) @ inverse
            nearest = np.round(fractional)
            away = np.linalg.norm((fractional - nearest) @ matrix, axis=1)
            closer = away < best
            best[closer] = away[closer]
            cells[closer], atoms[closer] = nearest[closer].astype(int), a
        if not best.max() < _TOLERANCE:
            raise InvalidParameter(
                "the crystal of force_constants does not fit the reference: an atom is "
                f"{best.max():.3g} Å away from its sites; compute the force constants "
                "of a cell with the orientation, the lattice constant and the origin "
                "of the dislocation, as build_crystal(structure, a, "
                "orientation=DISLOCATIONS[name].orientation) makes it"
            )
        return cells[:, :2], atoms

    def green(self, reach: tuple[int, int]) -> np.ndarray:
        """(2 r1 + 1, 2 r2 + 1, 3n, 3n) the Green function in Å²/eV: the
        displacement of the atoms of one cell under forces per period on those
        of the cell l1, l2 away, l1 and l2 from -r to r, relative to that of
        the first atom under a force on itself.

        It is the limit of lattices repeated after ever longer distances. What
        they miss is a series in the inverse square of these distances, for
        every crystal, as the images lie symmetric about the center."""
        across = self.cell.box.matrix[:2, :2]
        # the distances between opposite sides of the cell
        widths = abs(np.linalg.det(across)) / np.linalg.norm(across[::-1], axis=1)
        largest = np.linalg.norm(across, axis=1) @ reach
        length = max(_NEAREST * largest, 40.0) / _REPEATS[0]
        base = np.maximum(np.ceil(2 * length / widths), 2).astype(int)
        inverse_squares = np.array([(_REPEATS[0] / k) ** 2 for k in _REPEATS])
        weights = np.linalg.inv(np.vander(inverse_squares, increasing=True))[0]
        return sum(
            w * self.repeated(tuple(base * k), reach) for w, k in zip(weights, _REPEATS)
        )

    def repeated(self, counts: tuple[int, int], reach: tuple[int, int]) -> np.ndarray:
        """The same for a lattice that repeats after counts of cells, a force
        spread evenly over it balancing the one that acts."""
        m, half = 3 * self.n, counts[0] // 2
        waves = [np.arange(c) / c for c in counts]
        phases = [
            np.exp(-2j * np.pi * np.outer(np.arange(-r, r + 1), k))
            for r, k in zip(reach, waves)
        ]
        flat = self.constants.reshape(len(self.cells), m * m)
        along = np.exp(2j * np.pi * np.outer(waves[1], self.cells[:, 1]))
        rows = np.zeros((2 * reach[0] + 1, counts[1] * m * m), dtype=complex)
        for i in range(half + 1):
            turn = np.exp(2j * np.pi * waves[0][i] * self.cells[:, 0])
            matrices = ((along * turn) @ flat).reshape(-1, m, m)
            matrices = 0.5 * (matrices + matrices.conj().transpose(0, 2, 1))
            inverses = np.empty_like(matrices)
            if i == 0:
                inverses[0] = self.optical
            rest = slice(1 if i == 0 else 0, None)
            try:
                np.linalg.cholesky(matrices[rest])
            except np.linalg.LinAlgError:
                raise _unstable() from None
            inverses[rest] = np.linalg.inv(matrices[rest])
            # the wave -k has the complex conjugate: its part is added at the end
            once = i == 0 or 2 * i == counts[0]
            rows += np.outer(
                phases[0][:, i] * (0.5 if once else 1.0), inverses.reshape(-1)
            )
        rows = rows.reshape(2 * reach[0] + 1, counts[1], m * m).transpose(1, 0, 2)
        green = phases[1] @ rows.reshape(counts[1], -1)
        green = 2 * green.real / (counts[0] * counts[1])
        green = green.reshape(2 * reach[1] + 1, 2 * reach[0] + 1, m, m)
        green = green.transpose(1, 0, 2, 3)
        return green - np.tile(green[reach[0], reach[1], :3, :3], (self.n, self.n))

    def between(
        self, crystal: System, moved: np.ndarray, pushed: np.ndarray
    ) -> np.ndarray:
        """(3 len(moved), 3 len(pushed)) Green function between atoms of a
        crystal."""
        cells, atoms = self.sites(crystal)
        reach = tuple(int(v) for v in np.ptp(cells, axis=0))
        green = self.green(reach).reshape(
            2 * reach[0] + 1, 2 * reach[1] + 1, self.n, 3, self.n, 3
        )
        out = np.empty((len(moved), 3, len(pushed), 3))
        for column, j in enumerate(pushed):
            apart = cells[j] - cells[moved] + reach
            out[:, :, column] = green[
                apart[:, 0], apart[:, 1], atoms[moved], :, atoms[j]
            ]
        return out.reshape(3 * len(moved), 3 * len(pushed))


def _unstable() -> InvalidParameter:
    return InvalidParameter(
        "the crystal of force_constants is not stable: a wave across the line lowers "
        "its energy, so that it has no Green function; relax the cell first, or take a "
        "larger supercell"
    )


def _summed(
    cell: System, supercell: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The force constants summed along the third vector of the cell: the
    cells (M, 2) and the matrices (M, 3n, 3n). A pair of atoms goes to its
    shortest distance in the supercell, shared if there are several."""
    n, matrix = len(cell), cell.box.matrix
    supercell = np.asarray(supercell)
    big = supercell @ matrix
    repeats = _lattice_points(supercell)
    own = cell["positions"]
    grid = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1)
    grid = grid.reshape(-1, 3)
    places, parts, pairs = [], [], []
    for a in range(n):
        for j in range(n):
            apart = repeats @ matrix + own[j] - own[a]
            nearest = -np.round(apart @ np.linalg.inv(big))
            shifts = nearest[:, None, :] + grid[None]  # (S, 125, 3)
            lengths = np.linalg.norm(apart[:, None, :] + shifts @ big, axis=2)
            shortest = lengths.min(axis=1, keepdims=True)
            s, g = np.nonzero(lengths < shortest + 1e-5 * (1 + shortest))
            share = np.bincount(s, minlength=len(repeats))[s]
            cells = np.round(repeats[s] + shifts[s, g] @ supercell).astype(int)
            places.append(cells[:, :2])
            parts.append(second[a, s * n + j] / share[:, None, None])
            pairs.append(np.full((len(s), 2), (a, j)))
    places, parts, pairs = map(np.concatenate, (places, parts, pairs))
    cells, index = np.unique(places, axis=0, return_inverse=True)
    constants = np.zeros((len(cells), n, n, 3, 3))
    np.add.at(constants, (index.reshape(-1), pairs[:, 0], pairs[:, 1]), parts)
    constants = constants.transpose(0, 1, 3, 2, 4).reshape(len(cells), 3 * n, 3 * n)
    kept = (np.abs(constants).max(axis=(1, 2)) > 0) | (cells == 0).all(axis=1)
    return cells[kept], constants[kept]
