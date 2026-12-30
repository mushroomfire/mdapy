# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The lattice thermal conductivity of a crystal in the relaxation-time
approximation, from its second and third order force constants."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy._core import analysis as _scattering
from mdapy.analysis._symmetry import _rotations
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.properties._force_constants import ForceConstants
from mdapy.properties._phonons import (
    _SAME_VELOCITY,
    _masses,
    _repeat,
    _supercell,
)
from mdapy.properties._sheets import _is_sheet

_HBAR = units.PLANCK_SI / (2 * np.pi)  # J s
_EV = units.ELEMENTARY_CHARGE  # J
_AMU = units.ATOMIC_MASS_UNIT_SI  # kg
_KB = units.BOLTZMANN_SI  # J/K
# corner values closer than this are one value, as in phonopy
_SAME_VERTEX = 1e-10
# the pairs of wave vectors taken at once, times the modes cubed: the weights
# of their energies take 16 bytes for each, and more memory does nothing for
# the speed
_ELEMENTS = 4_000_000


@dataclass(frozen=True, eq=False, repr=False)
class ThermalConductivity:
    """The lattice thermal conductivity of a crystal in the relaxation-time
    approximation, with the phonons of the irreducible wave vectors of the
    mesh.

    Attributes
    ----------
    temperatures : numpy.ndarray
        (T,) float64 temperatures in K.
    kappa : numpy.ndarray
        (T, 3, 3) float64 thermal conductivity in W/(m K).
    q : numpy.ndarray
        (Q, 3) float64 the irreducible wave vectors of the mesh, in units of
        the reciprocal lattice vectors of the cell.
    weights : numpy.ndarray
        (Q,) int64 the number of wave vectors of the mesh that each stands
        for.
    frequencies : numpy.ndarray
        (Q, 3n) float64 frequencies in THz.
    group_velocities : numpy.ndarray
        (Q, 3n, 3) float64 group velocities in Å/ps.
    gamma : numpy.ndarray
        (T, Q, 3n) float64 the imaginary part of the self energy of each
        mode by three-phonon scattering, half its linewidth, in THz.
    lifetimes : numpy.ndarray
        (T, Q, 3n) float64 lifetimes in ps, 1/(4π gamma); infinite for modes
        that do not scatter.
    heat_capacities : numpy.ndarray
        (T, Q, 3n) float64 heat capacity of each mode in eV/K.
    """

    temperatures: np.ndarray
    kappa: np.ndarray
    q: np.ndarray
    weights: np.ndarray
    frequencies: np.ndarray
    group_velocities: np.ndarray
    gamma: np.ndarray
    lifetimes: np.ndarray
    heat_capacities: np.ndarray

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            getattr(self, name).flags.writeable = False

    def __repr__(self) -> str:
        return (
            f"ThermalConductivity({len(self.temperatures)} temperatures, "
            f"{len(self.q)} irreducible wave vectors)"
        )


def _irreducible(
    counts: np.ndarray, reciprocal: np.ndarray, rotations: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The wave vectors of a mesh through Γ, in the order of its indices, the
    third fastest; the index of the irreducible one of each, under the
    rotations that map the mesh onto itself and time reversal; the rotations
    used; and the index of the image of each wave vector by each of them."""
    axes = [np.arange(c) for c in counts]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    inverse = np.linalg.inv(reciprocal)
    # the rotations and their opposites, as time reversal gives -q the
    # phonons of q
    rotations = np.concatenate([rotations, -rotations])
    rotations = rotations[
        np.unique(np.round(rotations, 8), axis=0, return_index=True)[1]
    ]
    kept, images = [], []
    for rotation in rotations:
        # the rotation on wave vectors in units of the reciprocal vectors
        turn = reciprocal @ rotation.T @ inverse
        moved = (grid / counts) @ turn * counts
        if np.abs(moved - np.round(moved)).max() > 1e-6:
            continue  # it does not map the mesh onto itself
        moved = np.round(moved).astype(np.int64) % counts
        kept.append(rotation)
        images.append((moved[:, 0] * counts[1] + moved[:, 1]) * counts[2] + moved[:, 2])
    images = np.array(images)
    first = images.min(axis=0)  # the smallest index of each orbit
    return grid / counts, first, np.array(kept), images


def _triplets(
    index: int, grid: np.ndarray, counts: np.ndarray, images: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of wave vectors q', q'' of a mesh whose sum is the one at an
    index, one of each set of pairs that scatter alike: q' and q'' in either
    order, turned by the operations (R, Q) ``images`` that keep q. The
    indices of q' and of q'', and the number of q' that each stands for."""
    strides = np.array([counts[1] * counts[2], counts[2], 1])
    partner = (grid[index] - grid) % counts @ strides
    kept = images[images[:, index] == index]
    first = np.minimum(kept.min(axis=0), kept[:, partner].min(axis=0))
    second, times = np.unique(first, return_counts=True)
    return second, partner[second], times.astype(float)


def _tetrahedra_around(counts: np.ndarray, reciprocal: np.ndarray) -> np.ndarray:
    """(24, 4, 3) int64 steps on the mesh to the corners of the 24 tetrahedra
    that share a mesh point, the point itself first: six in each cell of the
    mesh, around its shortest main diagonal (the first of those of one
    length, as phonopy)."""
    step = reciprocal / counts[:, None]  # rows: the vectors of a cell
    signs = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    lengths = ((signs @ step) ** 2).sum(axis=1)
    # the first within rounding of the shortest
    sign = signs[np.flatnonzero(lengths <= lengths.min() * (1 + 1e-10))[0]]
    start = (1 - sign) // 2
    cell = []
    for a, b in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)):
        second = start.copy()
        second[a] += sign[a]
        third = second.copy()
        third[b] += sign[b]
        cell.append([start, second, third, start + sign])
    cell = np.array(cell)  # (6, 4, 3) corners of the tetrahedra of a cell
    around = []
    for tetrahedron in cell:
        for corner in range(4):
            rest = [k for k in range(4) if k != corner]
            around.append(tetrahedron[[corner, *rest]] - tetrahedron[corner])
    return np.array(around, dtype=np.int64)


def _tetrahedron_star(
    counts: np.ndarray, reciprocal: np.ndarray, rotations: np.ndarray
) -> dict[str, np.ndarray]:
    """The tetrahedra around a mesh point turned by every rotation, those sets
    of 24 that differ once each, so that the weights keep the symmetry, as
    the kernel takes them: the steps to the points around, the corners of
    each tetrahedron among them, the point first, and how many sets share
    it."""
    around = _tetrahedra_around(counts, reciprocal)
    inverse = np.linalg.inv(reciprocal)
    sets = {}
    for rotation in rotations:
        turn = reciprocal @ rotation.T @ inverse
        turned = np.round((around / counts) @ turn * counts).astype(np.int64)
        # the order of the three corners but the point does not matter
        tetrahedra = [(t[0], *sorted(t[1:])) for t in map(_as_tuples, turned)]
        sets.setdefault(frozenset(tetrahedra), None)
    times = {}
    for tetrahedra in sets:
        for tetrahedron in sorted(tetrahedra):
            times[tetrahedron] = times.get(tetrahedron, 0) + 1
    steps = sorted({step for tetrahedron in times for step in tetrahedron})
    place = {step: k for k, step in enumerate(steps)}
    return {
        "steps": np.array(steps, dtype=np.int64),
        "corners": np.array([[place[s] for s in t] for t in times], dtype=np.int64),
        "times": np.array(list(times.values()), dtype=float),
    }


def _as_tuples(rows: np.ndarray) -> list[tuple[int, ...]]:
    return [tuple(row) for row in rows.tolist()]


def _cubic(
    constants: ForceConstants,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The third order force constants that are not zero, in J/m³, of the atoms
    a of the cell with atoms b and c at the shortest vectors from a, as the
    kernel takes them: the bonds, each a step from the cell of c to that of b
    for one pair of atoms (c, b) of the cell, and the terms of each bond."""
    cell = constants.cell
    n = len(cell)
    third = constants.third
    big = _supercell(cell, constants.supercell)
    a, j, k = np.nonzero((third != 0).any(axis=(3, 4, 5)))
    positions = big["positions"]
    to_cell = np.linalg.inv(cell.box.matrix)

    def cells(other: np.ndarray) -> np.ndarray:
        """(terms, 3) the lattice vectors from the cell of a to that of
        another atom, in units of the cell."""
        apart = big.box.minimum_image(positions[other] - positions[a])
        inside = positions[other % n] - positions[a]
        return np.round((apart - inside) @ to_cell).astype(np.int64)

    cell_b, cell_c = cells(j), cells(k)
    pair = (k % n) * n + j % n
    keys = np.column_stack([pair, cell_b - cell_c])
    order = np.lexsort((a, keys[:, 3], keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]
    new = np.ones(len(keys), dtype=bool)
    new[1:] = (keys[1:] != keys[:-1]).any(axis=1)
    starts = np.flatnonzero(new)
    bonds = {
        "pair_offsets": np.searchsorted(keys[starts, 0], np.arange(n * n + 1)),
        "steps": keys[starts, 1:],
    }
    terms = {
        "offsets": np.append(starts, len(keys)),
        "atoms": a[order],
        "cells": cell_c[order],
        "values": third[a[order], j[order], k[order]].reshape(-1, 27) * _EV * 1e30,
    }
    return tuple(
        {
            name: np.ascontiguousarray(v, dtype=float if name == "values" else np.int64)
            for name, v in part.items()
        }
        for part in (bonds, terms)
    )


def thermal_conductivity(
    constants: ForceConstants,
    temperatures: ArrayLike,
    *,
    mesh: int | ArrayLike,
    sigma: float | None = None,
    symmetry: bool | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> ThermalConductivity:
    """The lattice thermal conductivity of a crystal in the relaxation-time
    approximation, from three-phonon scattering.

    Parameters
    ----------
    constants : ForceConstants
        Second and third order force constants of a crystal periodic in every
        direction, each atom with an element or a mass, such as those of
        ``force_constants`` with ``cutoff_third``.
    temperatures : array_like of float64
        Temperatures in K, positive.
    mesh : int32 or array_like
        Number of wave vectors along each reciprocal lattice vector, of a
        mesh through Γ.
    sigma : float64, optional
        Width in THz of a Gaussian that stands for the conservation of
        energy in each scattering; by default the linear tetrahedron method,
        with the tetrahedra of every rotation of the crystal and the weights
        averaged over modes of one frequency.
    symmetry : bool, optional
        Compute the irreducible wave vectors only, and average the group
        velocities, with the rotations of the crystal found by spglib.
        Default None, which means True.
    progress : callable, optional
        Called as ``progress(done, total)`` with the pieces of the scattering
        computed, those of each irreducible wave vector in turn.
    cancel : CancelToken, optional
        Stops the calculation between pieces, which raises
        ``mdapy.errors.Cancelled``.

    Returns
    -------
    ThermalConductivity
        The conductivity at each temperature, with the frequencies, group
        velocities, lifetimes and heat capacities of the modes of the
        irreducible wave vectors.

    Raises
    ------
    InvalidParameter
        If the force constants have no third order, the box is not periodic
        in every direction, an atom has no mass, a temperature is not
        positive, the mesh is not positive integers, or sigma is not
        positive.
    Cancelled
        If cancelled.
    """
    if constants.third is None:
        raise InvalidParameter(
            "thermal conductivity needs third order force constants: "
            "force_constants(..., cutoff_third=...)"
        )
    cell = constants.cell
    if _is_sheet(cell.box, "thermal conductivity"):
        raise InvalidParameter(
            "thermal conductivity needs a box periodic in every direction"
        )
    temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if temperatures.ndim != 1 or not (temperatures > 0).all():
        raise InvalidParameter("temperatures must be positive")
    if sigma is not None and not sigma > 0:
        raise InvalidParameter(f"sigma must be positive, not {sigma!r}")
    counts = _repeat(mesh, "mesh")
    phonons = constants.phonons()
    masses = _masses(cell) * _AMU
    n = len(cell)
    modes = 3 * n
    reciprocal = 2 * np.pi * np.linalg.inv(cell.box.matrix).T
    rotations = _rotations(cell, symmetry, masses=_masses(cell))
    q, first, rotations, images = _irreducible(counts, reciprocal, rotations)
    irreducible, weights = np.unique(first, return_counts=True)
    total = len(q)

    # the phonons of the mesh
    frequencies, vectors = phonons.modes(q)  # THz, (Q, 3n, n, 3)
    # equal frequencies equal to the last bit: a level at the corner of a
    # tetrahedron, such as that of q' = q, lies on one side of it or the other
    frequencies = frequencies[first]
    # the phase of the place of each atom in the cell makes them periodic in q
    phases = np.exp(2j * np.pi * q @ cell.box.to_fractional(cell["positions"]).T)
    vectors = vectors * (phases / np.sqrt(masses))[:, None, :, None]
    vectors = vectors.reshape(total, modes, modes)
    live = frequencies > _SAME_VELOCITY
    omega = 2 * np.pi * frequencies * 1e12  # rad/s
    x_ = np.where(
        live[None], _HBAR * omega[None] / (_KB * temperatures[:, None, None]), 1.0
    )
    occupation = np.where(live[None], 1.0 / np.expm1(x_), 0.0)  # (T, Q, 3n)

    def flat(values: np.ndarray) -> np.ndarray:
        """Complex values as float64 pairs, for the kernel."""
        return np.ascontiguousarray(values, dtype=complex).view(np.float64)

    bonds, terms = _cubic(constants)
    star = (
        None if sigma is not None else _tetrahedron_star(counts, reciprocal, rotations)
    )
    grid = np.round(q * counts).astype(np.int64)
    flat_vectors = flat(vectors)
    rates = np.zeros((len(temperatures), len(irreducible), modes))
    chunk = max(1, _ELEMENTS // modes**3)
    pieces = sum(
        -(-len(_triplets(index, grid, counts, images)[0]) // chunk)
        for index in irreducible
    )
    done = 0

    def check() -> None:
        if progress is not None:
            progress(done, pieces)
        if cancel is not None and cancel.cancelled:
            raise Cancelled("the thermal conductivity was cancelled")

    check()
    for slot, index in enumerate(irreducible):
        levels = frequencies[index]
        second, third, times = _triplets(index, grid, counts, images)
        folded = _scattering.fold_constants(
            counts, **bonds, **terms, q=index, vectors=flat(vectors[index])
        )
        for start in range(0, len(second), chunk):
            part = slice(start, start + chunk)
            pairs = (frequencies, levels, second[part], third[part], _SAME_VELOCITY)
            if sigma is None:
                joined, parted = _scattering.tetrahedron_triplet_weights(
                    *pairs, counts, **star, same=_SAME_VERTEX
                )
            else:
                joined, parted = _scattering.gaussian_triplet_weights(*pairs, sigma)
            rates[:, slot] += _scattering.three_phonon_rates(
                *pairs,
                counts,
                **bonds,
                folded=folded,
                joined=joined,
                parted=parted,
                times=times[part],
                vectors=flat_vectors,
                occupations=occupation,
                degenerate=_SAME_VELOCITY,
            ).reshape(len(temperatures), modes)
            done += 1
            check()
    # of 1/THz⁴ to s⁴
    rates /= (2 * np.pi * 1e12) ** 4
    gamma = rates * (18 * np.pi / _HBAR**2) * (_HBAR / 2) ** 3 / 36 / total
    gamma /= 2 * np.pi * 1e12  # THz
    # modes of one frequency share their width
    reduced = frequencies[irreducible]
    for slot in range(len(irreducible)):
        apart = np.flatnonzero(np.diff(reduced[slot]) >= _SAME_VELOCITY) + 1
        for same in np.split(np.arange(modes), apart):
            gamma[:, slot, same] = gamma[:, slot, same].mean(axis=1, keepdims=True)

    velocities = phonons.group_velocities(q[irreducible], symmetry=symmetry)
    alive = live[irreducible][None] & (gamma > 0)
    lifetimes = np.where(alive, 1 / (4 * np.pi * np.where(alive, gamma, 1.0)), np.inf)
    x = x_[:, irreducible]
    heat = np.where(
        live[irreducible][None], _KB * x**2 * np.exp(x) / np.expm1(x) ** 2, 0.0
    )
    # v v over the rotations, as the wave vectors of the orbit hold them
    v = velocities * 100  # m/s
    pairs = np.einsum("rab,qmb,rcd,qmd->qmac", rotations, v, rotations, v) / len(
        rotations
    )
    seconds = np.where(alive, lifetimes, 0.0) * 1e-12
    volume = abs(np.linalg.det(cell.box.matrix)) * 1e-30
    kappa = np.einsum("q,tqm,qmac,tqm->tac", weights, heat, pairs, seconds) / (
        total * volume
    )
    return ThermalConductivity(
        temperatures=temperatures,
        kappa=kappa,
        q=q[irreducible],
        weights=weights.astype(np.int64),
        frequencies=reduced,
        group_velocities=velocities,
        gamma=gamma,
        lifetimes=lifetimes,
        heat_capacities=heat / _EV,
    )
