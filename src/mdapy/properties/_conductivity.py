# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The lattice thermal conductivity of a crystal from its second and third
order force constants, by the Boltzmann equation of its phonons in the
relaxation-time approximation or solved directly."""

from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, dataclass, field

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy import units
from mdapy._core import analysis as _scattering
from mdapy.analysis._symmetry import _rotations
from mdapy.calculators import _gpu
from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.elements import mass_variances as _natural_variances
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.properties._boltzmann import (
    _CollisionMatrix,
    _degenerate_means,
    _MassDisorder,
    _wigner,
)
from mdapy.properties._conductivity_device import _OnDevice
from mdapy.properties._force_constants import ForceConstants
from mdapy.properties._four_phonons import _changes, _Quadruplets, _Quartic, _quartic
from mdapy.properties._phonons import (
    _SAME_VELOCITY,
    Phonons,
    _flat,
    _masses,
    _mesh_counts,
    _supercell,
)
from mdapy.properties._sheets import _in_periodic_box, _is_sheet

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
    """The lattice thermal conductivity of a crystal from the linearized
    Boltzmann equation of its phonons, in the relaxation-time approximation or
    solved directly, with the phonons of the irreducible wave vectors of the
    mesh.

    Attributes
    ----------
    method : str
        ``"relaxation"`` or ``"direct"``, that of ``kappa``.
    temperatures : numpy.ndarray
        (T,) float64 temperatures in K.
    kappa : numpy.ndarray
        (T, 3, 3) float64 thermal conductivity in W/(m K), of the heat that
        the phonons carry with their group velocities; of a sheet that of a
        layer as thick as ``thickness``, zero along z.
    kappa_coherences : numpy.ndarray
        (T, 3, 3) float64 what the coherences between two modes of one wave
        vector add to ``kappa`` in the Wigner formulation, in W/(m K), with
        the lifetimes of the modes.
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
    gamma_four : numpy.ndarray
        (T, Q, 3n) float64 that by four-phonon scattering, in THz; zero
        without ``four_phonons``.
    gamma_masses : numpy.ndarray
        (Q, 3n) float64 that by the different masses of the atoms at one
        site, in THz; zero without ``mass_variances``.
    gamma_boundary : numpy.ndarray
        (Q, 3n) float64 that by boundaries, in THz; zero without
        ``boundary``.
    lifetimes : numpy.ndarray
        (T, Q, 3n) float64 lifetimes in ps, 1/(4π gamma) with the sum of the
        four; infinite for modes that do not scatter.
    heat_capacities : numpy.ndarray
        (T, Q, 3n) float64 heat capacity of each mode in eV/K.
    mean_free_paths : numpy.ndarray
        (T, Q, 3n, 3) float64 the mean free displacement of each mode in Å:
        its group velocity times its lifetime in the relaxation-time
        approximation, what stands for that in the direct solution. Zero for
        modes that do not scatter.
    thickness : float64 or None
        The thickness of a sheet in Å that ``kappa`` and
        ``kappa_coherences`` are over; None for a crystal.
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
    _: KW_ONLY
    # with defaults for code that makes one of the arrays before 2.4 alone
    method: str = "relaxation"
    kappa_coherences: np.ndarray | None = None
    gamma_four: np.ndarray | None = None
    gamma_masses: np.ndarray | None = None
    gamma_boundary: np.ndarray | None = None
    mean_free_paths: np.ndarray | None = None
    thickness: float | None = None
    # (T, Q, 3n, 3, 3) that sum to kappa
    _mode_kappa: np.ndarray | None = field(init=False, default=None)

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, np.ndarray):
                value.flags.writeable = False

    def __repr__(self) -> str:
        return (
            f"ThermalConductivity({len(self.temperatures)} temperatures, "
            f"{len(self.q)} irreducible wave vectors)"
        )

    def by_mean_free_path(
        self, lengths: ArrayLike | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The part of ``kappa`` of the modes whose mean free path, the
        length of their ``mean_free_paths``, is no longer than each length.

        Parameters
        ----------
        lengths : array_like of float64, optional
            (M,) lengths in Å; by default 200 from the shortest to the
            longest mean free path at any temperature, equally spaced in
            their logarithm.

        Returns
        -------
        lengths : numpy.ndarray
            (M,) float64 the lengths in Å.
        kappa : numpy.ndarray
            (T, M, 3, 3) float64 the conductivity in W/(m K).
        """
        paths = np.linalg.norm(self.mean_free_paths, axis=-1)
        if lengths is None:
            moving = paths[paths > 0]
            if len(moving) == 0:
                raise InvalidParameter("no mode has a mean free path: give lengths")
            lengths = np.geomspace(moving.min(), moving.max(), 200)
            lengths[-1] = moving.max()  # to the last bit
        return self.__accumulated(paths, lengths, "lengths")

    def by_frequency(
        self, frequencies: ArrayLike | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The part of ``kappa`` of the modes whose frequency is no higher
        than each frequency.

        Parameters
        ----------
        frequencies : array_like of float64, optional
            (M,) frequencies in THz; by default 200 from zero to the highest
            of the crystal.

        Returns
        -------
        frequencies : numpy.ndarray
            (M,) float64 the frequencies in THz.
        kappa : numpy.ndarray
            (T, M, 3, 3) float64 the conductivity in W/(m K).
        """
        if frequencies is None:
            frequencies = np.linspace(0.0, self.frequencies.max(), 200)
        every = np.broadcast_to(self.frequencies, self.gamma.shape)
        return self.__accumulated(every, frequencies, "frequencies")

    def __accumulated(
        self, values: np.ndarray, limits: ArrayLike, name: str
    ) -> tuple[np.ndarray, np.ndarray]:
        limits = np.array(limits, dtype=float)
        if limits.ndim != 1 or not np.isfinite(limits).all():
            raise InvalidParameter(f"{name} must be a list of numbers")
        out = np.zeros((len(self.temperatures), len(limits), 3, 3))
        for t in range(len(out)):
            order = np.argsort(values[t], axis=None)
            sums = np.zeros((len(order) + 1, 3, 3))
            np.cumsum(
                self._mode_kappa[t].reshape(-1, 3, 3)[order], axis=0, out=sums[1:]
            )
            below = values[t].reshape(-1)[order]
            out[t] = sums[np.searchsorted(below, limits, side="right")]
        return limits, out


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
    x, y, z = ((here - np.arange(c)) % c for here, c in zip(grid[index], counts))
    partner = ((x[:, None, None] * counts[1] + y[:, None]) * counts[2] + z).reshape(-1)
    kept = images[images[:, index] == index]
    first = kept.min(axis=0)
    times = np.bincount(np.minimum(first, first[partner]))
    second = np.flatnonzero(times)
    return second, partner[second], times[second].astype(float)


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
    counts: np.ndarray,
    reciprocal: np.ndarray,
    rotations: np.ndarray,
    sheet: bool = False,
) -> dict[str, np.ndarray | float]:
    """The tetrahedra around a mesh point turned by every rotation, those sets
    of 24 that differ once each, so that the weights keep the symmetry, as
    the kernel takes them: the steps to the points around, the corners of
    each tetrahedron among them, the point first, and how many sets share
    it.

    On the mesh of a sheet the frequencies do not change across it, and those
    interpolated in the tetrahedra are those interpolated in the triangles
    that the tetrahedra cover: the steps across are left out, so that two
    corners of each tetrahedron are one point, and the weights are those of
    linear triangles."""
    around = _tetrahedra_around(counts, reciprocal)
    inverse = np.linalg.inv(reciprocal)
    sets = {}
    for rotation in rotations:
        turn = reciprocal @ rotation.T @ inverse
        turned = np.round((around / counts) @ turn * counts).astype(np.int64)
        if sheet:
            turned[..., 2] = 0
        # the order of the three corners but the point does not matter
        tetrahedra = [(t[0], *sorted(t[1:])) for t in map(_as_tuples, turned)]
        sets.setdefault(tuple(sorted(tetrahedra)), None)
    times = {}
    for tetrahedra in sets:
        for tetrahedron in tetrahedra:
            times[tetrahedron] = times.get(tetrahedron, 0) + 1
    steps = sorted({step for tetrahedron in times for step in tetrahedron})
    place = {step: k for k, step in enumerate(steps)}
    return {
        "counts": np.asarray(counts, dtype=np.int64),
        "same": _SAME_VERTEX,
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


def _variances(
    cell: System, mass_variances: bool | Mapping[str, float] | ArrayLike | None
) -> np.ndarray | None:
    """(n,) the variance of the mass at each site of a cell, relative to its
    square; None without any."""
    if mass_variances is None or mass_variances is False:
        return None
    if mass_variances is True or isinstance(mass_variances, Mapping):
        if "element" not in cell.table.columns:
            raise InvalidParameter(
                "mass_variances by element need atoms with elements: give one "
                "number for each atom"
            )
        names = cell.table["element"].cast(pl.String).to_list()
        if mass_variances is True:
            return _natural_variances(names)
        missing = sorted(set(names) - set(mass_variances))
        if missing:
            raise InvalidParameter(f"mass_variances has no {', '.join(missing)}")
        mass_variances = [mass_variances[name] for name in names]
    values = np.array(mass_variances, dtype=float)
    if values.shape != (len(cell),) or not (values >= 0).all():
        raise InvalidParameter(
            f"mass_variances must be True, numbers by element or {len(cell)} "
            "numbers, not negative"
        )
    return values


def _checked(
    constants: ForceConstants, phonons: Phonons | None, subject: str
) -> Phonons:
    """The phonons to take for a calculation with the third order force
    constants, those given or those of the constants; refuses constants of
    which this subject cannot be computed."""
    if constants.third is None:
        raise InvalidParameter(
            f"{subject} needs third order force constants: "
            "force_constants(..., cutoff_third=...)"
        )
    cell = constants.cell
    _is_sheet(cell.box, "phonons")  # refuses other boxes
    if phonons is None:
        return constants.phonons()
    if not (
        len(phonons.cell) == len(cell)
        and np.allclose(phonons.cell.box.matrix, cell.box.matrix)
        and np.allclose(phonons.cell["positions"], cell["positions"])
    ):
        raise InvalidParameter("phonons must be those of the cell of the constants")
    return phonons


def _rate_scale(points: int) -> float:
    """What the sums of the kernel over a mesh of so many points, in units of
    THz to the -4 and of the constants of ``_cubic``, are times in THz."""
    return (
        18 * np.pi / _HBAR**2 * (_HBAR / 2) ** 3 / 36 / points
        / (2 * np.pi * 1e12) ** 5
    )  # fmt: skip


class _OnProcessor:
    """The scattering of the modes of the irreducible wave vectors, computed
    by the kernels of the processor: added up triplet by triplet, and with a
    collision matrix its elements. ``_OnDevice`` is the same on a GPU."""

    def __init__(
        self,
        *,
        counts: np.ndarray,
        frequencies: np.ndarray,
        vectors: np.ndarray,
        occupations: np.ndarray,
        irreducible: np.ndarray,
        images: np.ndarray,
        bonds: dict[str, np.ndarray],
        terms: dict[str, np.ndarray],
        star: dict[str, np.ndarray | float] | None,
        sigma: float | None,
        variances: np.ndarray | None,
        scale: float,
        matrix: _CollisionMatrix | None,
        quartic: _Quartic | None,
    ):
        # vectors (N, B, B) over the square roots of the masses; variances (n,)
        # of the masses; scale from the sums of the kernels to THz
        self.__counts = counts
        self.__frequencies = frequencies
        self.__vectors = vectors
        self.__occupations = occupations
        self.__irreducible = irreducible
        self.__bonds, self.__terms = bonds, terms
        self.__star, self.__sigma = star, sigma
        self.__scale = scale
        self.__matrix = matrix
        self.__flat_vectors = _flat(vectors)
        self.__disorder = None
        if variances is not None:
            self.__disorder = _MassDisorder(
                frequencies, vectors, variances, images, star, sigma
            )
        if matrix is not None:
            matrix.reserve()
        shape = (len(irreducible), frequencies.shape[1])
        self.__gamma = np.zeros((len(occupations), *shape))
        self.__gamma_four = np.zeros_like(self.__gamma)
        self.__gamma_masses = np.zeros(shape)
        self.__folded = (-1, None)  # the slot and the constants folded for it
        self.__quartic = quartic
        self.__folded_four = (-1, None)
        #: the triplets that by_phonons takes at once
        self.at_once = max(1, _ELEMENTS // frequencies.shape[1] ** 3)

    def by_masses(self, slot: int) -> None:
        """Adds the scattering of a slot by the masses."""
        rates, points, coupling = self.__disorder.scattering(self.__irreducible[slot])
        self.__gamma_masses[slot] = rates
        if self.__matrix is not None:
            self.__matrix.add(slot, points, coupling[:, None])

    def by_phonons(
        self, slot: int, second: np.ndarray, third: np.ndarray, times: np.ndarray
    ) -> None:
        """Adds the scattering of a slot with pairs of wave vectors."""
        index = self.__irreducible[slot]
        if self.__folded[0] != slot:
            folded = _scattering.fold_constants(
                self.__counts,
                **self.__bonds,
                **self.__terms,
                q=index,
                vectors=_flat(self.__vectors[index]),
            )
            self.__folded = (slot, folded)
        whole = self.__matrix is not None
        levels = self.__frequencies[index]
        pairs = (self.__frequencies, levels, second, third, _SAME_VELOCITY)
        if self.__sigma is None:
            deltas = _scattering.tetrahedron_triplet_weights(
                *pairs, **self.__star, whole=whole
            )
        else:
            deltas = _scattering.gaussian_triplet_weights(*pairs, self.__sigma, whole)
        rates, to_second, to_third = _scattering.three_phonon_rates(
            *pairs,
            self.__counts,
            **self.__bonds,
            folded=self.__folded[1],
            joined=deltas[0],
            parted=deltas[1],
            whole=deltas[2],
            times=times,
            vectors=self.__flat_vectors,
            occupations=self.__occupations,
            degenerate=_SAME_VELOCITY,
        )
        self.__gamma[:, slot] += self.__scale * rates
        if whole:
            many = (self.__scale * times)[:, None, None, None]
            self.__matrix.add(slot, second, many * to_second)
            self.__matrix.add(slot, third, many * to_third)

    def by_four_phonons(
        self, slot: int, quadruplets: np.ndarray, times: np.ndarray
    ) -> None:
        """Adds the scattering of a slot with sets of three wave vectors."""
        index, given = self.__irreducible[slot], self.__quartic
        if self.__folded_four[0] != slot:
            folded = _scattering.fold_quartic(
                self.__counts,
                **given.bonds,
                terms=given.terms,
                q=index,
                vectors=_flat(self.__vectors[index]),
            )
            self.__folded_four = (slot, folded)
        self.__gamma_four[:, slot] += given.scale * _scattering.four_phonon_rates(
            self.__frequencies,
            self.__flat_vectors,
            self.__occupations,
            changes=given.changes,
            sigma=given.sigma,
            live=_SAME_VELOCITY,
            same=_SAME_VELOCITY,
            counts=self.__counts,
            **given.bonds,
            terms=given.terms,
            q=index,
            folded=self.__folded_four[1],
            quadruplets=quadruplets,
            times=times,
        )

    def finish(self, slot: int) -> None:
        """Called after all of a slot."""

    def rates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(T, Q, B) gamma in THz by three and by four phonons, and (Q, B) by
        masses."""
        return self.__gamma, self.__gamma_four, self.__gamma_masses

    def solve(self, *arguments: np.ndarray) -> np.ndarray:
        """The solution with the collision matrix, ``_CollisionMatrix.solve``."""
        return self.__matrix.solve(*arguments)


def thermal_conductivity(
    constants: ForceConstants,
    temperatures: ArrayLike,
    *,
    mesh: int | ArrayLike,
    method: str = "relaxation",
    sigma: float | None = None,
    four_phonons: bool = False,
    phonons: Phonons | None = None,
    mass_variances: bool | Mapping[str, float] | ArrayLike | None = None,
    boundary: float | None = None,
    thickness: float | None = None,
    symmetry: bool | None = None,
    device: str = "cpu",
    precision: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> ThermalConductivity:
    """The lattice thermal conductivity of a crystal from the scattering of
    three, and if asked for four, phonons, by the linearized Boltzmann equation
    of the phonons.

    Parameters
    ----------
    constants : ForceConstants
        Second and third order force constants of a crystal periodic in every
        direction, or of a sheet, periodic along two vectors in the x-y plane
        and not along a third along z; each atom with an element or a mass.
        Such as those of
        ``force_constants`` with ``cutoff_third``; for four phonons of fourth
        order too, with ``cutoff_fourth``.
    temperatures : array_like of float64
        Temperatures in K, positive.
    mesh : int32 or array_like
        Number of wave vectors along each reciprocal lattice vector, of a
        mesh through Γ; one integer means the plane of a sheet, whose third
        is 1.
    method : str, optional
        ``"relaxation"``, the default, for the relaxation-time approximation,
        in which each mode loses its heat by itself, or ``"direct"`` for the
        solution of the equation with the whole collision matrix.
    sigma : float64, optional
        Width in THz of a Gaussian that stands for the conservation of
        energy in each scattering; by default the linear tetrahedron method,
        with the tetrahedra (for a sheet, triangles) of every rotation of the
        crystal and the weights averaged over modes of one frequency, and for four phonons Gaussians
        whose widths follow from the group velocities and the mesh.
    four_phonons : bool, optional
        Add the scattering of four phonons, from the fourth order force
        constants. By default three phonons alone. In the direct solution it
        enters as a loss of each mode, without the heat that the other phonons
        take on.
    phonons : Phonons, optional
        Phonons of the same cell to take in place of those of the second
        order force constants, such as those of a polar crystal with its
        non-analytic correction,
        ``constants.phonons().with_dielectric(epsilon, born_charges)``.
    mass_variances : bool, dict of float64 or array_like of float64, optional
        Scattering by atoms of different masses at one site, as isotopes:
        the mean of (m / <m> - 1)² of each site. True for natural isotopes,
        a dict for one number by element, or (n,) numbers, one for each atom
        of the cell, such as those of ``mdapy.elements.mass_variances``. By
        default none.
    boundary : float64, optional
        Scattering by the boundaries of a sample of this size in Å: each mode
        at the rate of its group velocity over the size. By default none.
    thickness : float64, optional
        For a sheet alone, which needs it: the thickness in Å that its heat
        flux is taken over, such as the distance of the layers in the bulk
        crystal, 3.35 for graphene. The conductivity goes as its inverse.
    symmetry : bool, optional
        Compute the irreducible wave vectors only, and average the group
        velocities, with the rotations of the crystal found by spglib.
        Default None, which means True.
    device : str, optional
        ``"cpu"``, the default, or ``"cuda"`` for the scattering and the
        direct solution on an NVIDIA or AMD GPU.
    precision : str, optional
        ``"double"``, the default, or on the GPU ``"mixed"``, which computes
        the strength of each scattering in single precision.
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
        If the force constants have no third order, or no fourth for four
        phonons, the box is neither periodic in every direction nor that of a
        sheet, an atom has no mass, a temperature is not positive, the mesh
        is not positive integers or has more than one wave vector across a
        sheet, the method is none of the two, sigma, boundary or thickness is
        not positive, a sheet has no thickness or a crystal has one, the
        phonons are those of another cell, the variances are negative or not those of the atoms,
        the collision matrix is too large for the memory of the machine, or
        the device is not there or not one of the two.
    MemoryError
        If the phonons of the mesh do not fit in the memory of the GPU.
    Cancelled
        If cancelled.
    """
    phonons = _checked(constants, phonons, "thermal conductivity")
    if four_phonons and constants.fourth is None:
        raise InvalidParameter(
            "four_phonons needs fourth order force constants: "
            "force_constants(..., cutoff_fourth=...)"
        )
    cell = constants.cell
    temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if temperatures.ndim != 1 or not (temperatures > 0).all():
        raise InvalidParameter("temperatures must be positive")
    if method not in ("relaxation", "direct"):
        raise InvalidParameter(f'method is "relaxation" or "direct", not {method!r}')
    direct = method == "direct"
    precision = _gpu.resolve(device, precision or "double")[1]
    if device == "cuda":
        _gpu.cuda()  # refuses before any work where there is no GPU
    sheet = _is_sheet(cell.box, "phonons")
    if sheet and thickness is None:
        raise InvalidParameter(
            "the thermal conductivity of a sheet needs its thickness in Å, such as "
            "the distance of its layers in the bulk crystal"
        )
    if not sheet and thickness is not None:
        raise InvalidParameter("thickness is that of a sheet, not of a crystal")
    for name, value in (
        ("sigma", sigma),
        ("boundary", boundary),
        ("thickness", thickness),
    ):
        if value is not None and not value > 0:
            raise InvalidParameter(f"{name} must be positive, not {value!r}")
    variances = _variances(cell, mass_variances)
    counts = _mesh_counts(mesh, sheet)
    masses = _masses(cell) * _AMU
    n = len(cell)
    modes = 3 * n
    reciprocal = 2 * np.pi * np.linalg.inv(cell.box.matrix).T
    periodic = _in_periodic_box(cell) if sheet else cell
    rotations = _rotations(periodic, symmetry, masses=_masses(cell))
    if variances is not None and len(rotations) > 1:
        # rotations that take an atom to one of another variance do not hold
        rotations = _rotations(
            periodic, symmetry, masses=_masses(cell) * (1 + variances)
        )
    q, first, rotations, images = _irreducible(counts, reciprocal, rotations)
    irreducible, weights = np.unique(first, return_counts=True)
    total = len(q)

    grid = np.round(q * counts).astype(np.int64)

    # the phonons of the mesh, those of -q the conjugate of those of q
    opposite = -grid % counts @ [counts[1] * counts[2], counts[2], 1]
    half = np.flatnonzero(np.arange(total) <= opposite)
    frequencies = np.zeros((total, modes))  # THz
    vectors = np.zeros((total, modes, modes), dtype=complex)
    frequencies[half], solved = phonons.modes(q[half])
    frequencies[opposite[half]] = frequencies[half]
    # equal frequencies equal to the last bit: a level at the corner of a
    # tetrahedron, such as that of q' = q, lies on one side of it or the other
    frequencies = frequencies[first]
    # the phase of the place of each atom in the cell makes them periodic in q
    phases = np.exp(2j * np.pi * q @ cell.box.to_fractional(cell["positions"]).T)
    phases = np.repeat(phases / np.sqrt(masses), 3, axis=1)[:, None]
    vectors[half] = solved.reshape(-1, modes, modes) * phases[half]
    vectors[opposite[half]] = vectors[half].conj()
    reduced = frequencies[irreducible]
    velocities, operator = phonons._velocities(
        q[irreducible], reduced, vectors[irreducible] / phases[irreducible], symmetry
    )
    if sheet:
        # nothing moves across it: what is left are the places of the atoms
        # in the phases, and rounding
        velocities[..., 2] = 0.0
        operator[:, 2] = 0.0
    live = frequencies > _SAME_VELOCITY
    omega = 2 * np.pi * frequencies * 1e12  # rad/s
    x_ = np.where(
        live[None], _HBAR * omega[None] / (_KB * temperatures[:, None, None]), 1.0
    )
    occupation = np.where(live[None], 1.0 / np.expm1(x_), 0.0)  # (T, Q, 3n)

    bonds, terms = _cubic(constants)
    star = (
        _tetrahedron_star(counts, reciprocal, rotations, sheet)
        if sigma is None
        else None
    )
    scale = _rate_scale(total)
    matrix = None
    if direct:
        matrix = _CollisionMatrix(
            len(temperatures),
            frequencies,
            irreducible,
            first,
            weights,
            rotations,
            images,
        )
    quartic = None
    if four_phonons:
        changes, width = None, sigma
        if sigma is None:
            changes, width = _changes(
                counts,
                reciprocal,
                reduced,
                operator,
                irreducible,
                first,
                rotations,
                images,
            )
        quartic = _quartic(constants.fourth, total, changes, width)
    mesh_phonons = {
        "counts": counts,
        "frequencies": frequencies,
        "vectors": vectors,
        "occupations": occupation,
        "irreducible": irreducible,
        "images": images,
        "bonds": bonds,
        "terms": terms,
        "star": star,
        "sigma": sigma,
        "variances": None if variances is None else variances * masses**2,
        "scale": scale,
        "matrix": matrix,
        "quartic": quartic,
    }
    if device == "cuda":
        scattering = _OnDevice(**mesh_phonons, precision=precision)
    else:
        scattering = _OnProcessor(**mesh_phonons)
    chunk = scattering.at_once
    pieces = sum(
        -(-len(_triplets(index, grid, counts, images)[0]) // chunk)
        for index in irreducible
    )
    if four_phonons:
        pieces += sum(len(_Quadruplets(k, counts, images)) for k in irreducible)
    done = 0

    def check() -> None:
        if progress is not None:
            progress(done, pieces)
        if cancel is not None and cancel.cancelled:
            raise Cancelled("the thermal conductivity was cancelled")

    check()
    for slot, index in enumerate(irreducible):
        if variances is not None:
            scattering.by_masses(slot)
        second, third, times = _triplets(index, grid, counts, images)
        for start in range(0, len(second), chunk):
            part = slice(start, start + chunk)
            scattering.by_phonons(slot, second[part], third[part], times[part])
            done += 1
            check()
        if four_phonons:
            sets = _Quadruplets(index, counts, images)
            for part in range(len(sets)):
                scattering.by_four_phonons(slot, *sets[part])
                done += 1
                check()
        scattering.finish(slot)
    gamma, gamma_four, gamma_masses = scattering.rates()
    # modes of one frequency share their width
    means = _degenerate_means(reduced)
    gamma = np.einsum("qlm,tqm->tql", means, gamma)
    gamma_four = np.einsum("qlm,tqm->tql", means, gamma_four)

    gamma_boundary = np.zeros((len(irreducible), modes))
    if boundary is not None:
        gamma_boundary = np.linalg.norm(velocities, axis=2) / (4 * np.pi * boundary)
    widths = gamma + gamma_four + gamma_masses + gamma_boundary
    alive = live[irreducible][None] & (widths > 0)
    lifetimes = np.where(alive, 1 / (4 * np.pi * np.where(alive, widths, 1.0)), np.inf)
    x = x_[:, irreducible]
    heat = np.where(
        live[irreducible][None], _KB / _EV * x**2 * np.exp(x) / np.expm1(x) ** 2, 0.0
    )
    if direct:
        paths = scattering.solve(
            temperatures, np.where(alive, widths, 0.0), heat, velocities
        )
    else:
        paths = velocities * np.where(alive, lifetimes, 0.0)[..., None]
    # over the rotations, as the wave vectors of the orbit hold them
    turned = np.einsum("rab,rcd->acbd", rotations, rotations) / len(rotations)
    turned = 0.5 * (turned + turned.transpose(1, 0, 2, 3))
    # eV/(K ps Å) to W/(m K)
    if sheet:
        volume = abs(np.linalg.det(cell.box.matrix[:2, :2])) * thickness
    else:
        volume = abs(np.linalg.det(cell.box.matrix))
    unit = _EV * 1e22 / (total * volume)
    carried = unit * weights[:, None] * heat  # (T, Q, 3n)
    mode_kappa = np.einsum(
        "tqm,qmb,tqmd,acbd->tqmac", carried, velocities, paths, turned, optimize=True
    )
    # the whole of the Wigner formulation less what the group velocities and
    # the lifetimes hold
    spread = np.einsum(
        "tqm,qmb,qmd,tqm->tbd",
        carried,
        velocities,
        velocities,
        np.where(alive, lifetimes, 0.0),
        optimize=True,
    )
    wigner = _wigner(reduced, operator, np.where(alive, widths, 0.0), carried)
    result = ThermalConductivity(
        method=method,
        temperatures=temperatures,
        kappa=mode_kappa.sum(axis=(1, 2)),
        kappa_coherences=np.einsum("acbd,tbd->tac", turned, wigner - spread),
        q=q[irreducible],
        weights=weights.astype(np.int64),
        frequencies=reduced,
        group_velocities=velocities,
        gamma=gamma,
        gamma_four=gamma_four,
        gamma_masses=gamma_masses,
        gamma_boundary=gamma_boundary,
        lifetimes=lifetimes,
        heat_capacities=heat,
        mean_free_paths=paths,
        thickness=None if thickness is None else float(thickness),
    )
    mode_kappa.flags.writeable = False
    object.__setattr__(result, "_mode_kappa", mode_kappa)
    return result
