# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the kernels of four-phonon scattering take, for
``thermal_conductivity``: the fourth order force constants by their bonds, the
sets of wave vectors that scatter, and the widths of the Gaussians."""

from dataclasses import dataclass

import numpy as np

from mdapy import units
from mdapy._core import analysis as _scattering
from mdapy.properties._boltzmann import _degenerate_means
from mdapy.properties._fourth_order import FourthOrder
from mdapy.properties._phonons import _SAME_VELOCITY

_HBAR = units.PLANCK_SI / (2 * np.pi)  # J s
# the sets of three wave vectors looked through at once
_SETS = 4_000_000
# the width of the Gaussians over the spread of the energy in a cell of the
# mesh: at half of it the widths of copper and silicon are nearest to their
# limit of fine meshes, on coarse meshes and on fine ones
_WIDTH = 0.5


@dataclass(frozen=True)
class _Quartic:
    """The scattering of the modes of a mesh by four phonons: the bonds and
    the terms of the force constants, as the kernels take them; (N, B, 4) the
    changes of the frequencies from one point of the mesh to the next, None
    where every width is sigma, which else is added to those; and the scale
    from the sums of the kernels to THz."""

    bonds: dict[str, np.ndarray]
    terms: dict[str, np.ndarray]
    changes: np.ndarray | None
    sigma: float
    scale: float


def _quartic(
    fourth: FourthOrder, points: int, changes: np.ndarray | None, sigma: float
) -> _Quartic:
    # over THz⁶, and the square of the points of the mesh
    scale = np.pi * _HBAR**2 / (96 * points**2) / (2 * np.pi * 1e12) ** 6
    return _Quartic(*_quartic_terms(fourth), changes, sigma, scale)


def _quartic_terms(
    fourth: FourthOrder,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The force constants that are not zero, in J/m⁴, of atoms a, b, c and d:
    the bonds, each a step from the cell of d to that of c for one pair of
    atoms (d, c) of the cell; the triples of each bond, by b and its step from
    d; and the sets of each triple, by a and its step to d."""
    n = len(fourth.cell)
    used = (fourth.values != 0).any(axis=(1, 2, 3, 4))
    a, b, c, d = fourth.atoms[used].T
    cell_b, cell_c, cell_d = fourth.cells[used].transpose(1, 0, 2)
    keys = np.column_stack([d * n + c, cell_c - cell_d, b, cell_b - cell_d, a])
    order = np.lexsort(keys.T[::-1])
    keys = keys[order]

    def starts(columns: int) -> np.ndarray:
        """Where the first columns of the keys change."""
        new = np.ones(len(keys), dtype=bool)
        new[1:] = (keys[1:, :columns] != keys[:-1, :columns]).any(axis=1)
        return np.flatnonzero(new)

    bonds, triples = starts(4), starts(8)
    first = {
        "pair_offsets": np.searchsorted(keys[bonds, 0], np.arange(n * n + 1)),
        "steps": keys[bonds, 1:4],
    }
    second = {
        "bond_offsets": np.append(np.searchsorted(triples, bonds), len(triples)),
        "seconds": keys[triples, 4],
        "steps": keys[triples, 5:8],
        "set_offsets": np.append(triples, len(keys)),
        "atoms": a[order],
        "cells": cell_d[order],
        "values": fourth.values[used][order].reshape(-1, 81)
        * (units.ELEMENTARY_CHARGE * 1e40),
    }
    return tuple(
        {
            name: np.ascontiguousarray(v, dtype=float if name == "values" else np.int64)
            for name, v in part.items()
        }
        for part in (first, second)
    )


def _changes(
    counts: np.ndarray,
    reciprocal: np.ndarray,
    frequencies: np.ndarray,
    operator: np.ndarray,
    irreducible: np.ndarray,
    first: np.ndarray,
    rotations: np.ndarray,
    images: np.ndarray,
) -> tuple[np.ndarray, float]:
    """How the frequency of each mode changes over a step of the mesh, in THz,
    _WIDTH of the root of the mean square over a cell: (N, B, 4) a vector
    and the square of its length, from the velocity operator (Q, 3, B, B) of
    the irreducible points, whose frequencies are (Q, B). Modes of one
    frequency share the means of both, so that the choice of their vectors
    does not matter. And the change of second order that is left where the
    first vanishes."""
    steps = reciprocal / counts[:, None] / (2 * np.pi)
    # of a value linear in a cell of the mesh, the mean over the rotations: the
    # steps of the mesh themselves do not keep the symmetry of the crystal
    spread = np.einsum("dx,dy->xy", steps, steps) * _WIDTH**2 / 12
    spread = np.einsum("rxa,ab,ryb->xy", rotations, spread, rotations) / len(rotations)
    root = np.linalg.cholesky(spread)
    means = _degenerate_means(frequencies)
    velocities = np.einsum("qlm,qxmm->qlx", means, operator).real
    squares = np.abs(np.einsum("qxlm,xy->qylm", operator, root)) ** 2
    squares = np.einsum("qlm,qmk->ql", means, squares.sum(axis=1) * (means > 0))
    # the rotation from the irreducible point to each of the mesh, any that does
    turns = np.zeros((len(first), 3, 3))
    turns[images[:, irreducible]] = rotations[:, None]
    slots = np.searchsorted(irreducible, first)
    out = np.empty((len(first), frequencies.shape[1], 4))
    out[..., :3] = np.einsum("nxy,nly,xz->nlz", turns, velocities[slots], root)
    out[..., 3] = squares[slots]
    second = out[..., 3].mean() / max(frequencies.max(), _SAME_VELOCITY)
    return out, max(second, _SAME_VELOCITY)


class _Quadruplets:
    """The wave vectors q1, q2 and q3 of a mesh whose sum is q, one of each set
    that scatter alike, in parts: for each of the parts by its number (K, 3)
    int32 indices and (K,) int32 the number that each stands for."""

    def __init__(self, index: int, counts: np.ndarray, images: np.ndarray):
        self.__index, self.__counts = index, counts
        kept = images[images[:, index] == index]
        # an operation is known by the images of a step along each axis
        total = images.shape[1]
        axes = np.array([counts[1] * counts[2], counts[2], 1]) % total
        _, each = np.unique(kept[:, axes] @ [total**2, total, 1], return_index=True)
        self.__images = np.ascontiguousarray(kept[each], dtype=np.int64)
        firsts = np.unique(self.__images.min(axis=0))
        # each has at most half of the points as q2
        many = max(1, 2 * _SETS // total)
        self.__firsts = [firsts[i : i + many] for i in range(0, len(firsts), many)]

    def __len__(self) -> int:
        return len(self.__firsts)

    def __getitem__(self, part: int) -> tuple[np.ndarray, np.ndarray]:
        return _scattering.phonon_quadruplets(
            self.__counts, self.__index, self.__images, self.__firsts[part]
        )
