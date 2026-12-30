# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The phonons of a large cell on the wave vectors of a small one: the site of
the ideal crystal that each atom belongs to, and the spectral weights."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter

# modes of a frequency closer than this in THz to the next share their weights
_SAME_FREQUENCY = 1e-4


@dataclass(frozen=True)
class UnfoldedPhonons(Result):
    """The phonons of a supercell along a path through the Brillouin zone of a
    primitive cell, each mode with its spectral weight there.

    Attributes
    ----------
    q : numpy.ndarray
        (P, 3) float64 wave vectors in units of the reciprocal lattice vectors
        of the primitive cell.
    distances : numpy.ndarray
        (P,) float64 distance of each wave vector along the path, in 1/Å.
    frequencies : numpy.ndarray
        (P, 3N) float64 frequencies of the supercell in THz, ascending at each
        wave vector; imaginary ones as negative.
    weights : numpy.ndarray
        (P, 3N) float64 the spectral weight of each mode at the wave vector,
        from 0 to 1: the part of it with the translational symmetry of the
        primitive cell at that wave vector.
    projected : numpy.ndarray
        (P, 3N, E) float64 the part of each weight that belongs to the atoms of
        each element, which add up to it; negative for an element that moves
        against the rest. E is 0 without elements.
    elements : tuple of str
        The E elements of ``projected``.
    labels : tuple of (float64, str)
        The distance and the label of each special point.
    """

    q: np.ndarray
    distances: np.ndarray
    frequencies: np.ndarray
    weights: np.ndarray
    projected: np.ndarray
    elements: tuple[str, ...]
    labels: tuple[tuple[float, str], ...]

    def spectral(
        self,
        frequencies: ArrayLike,
        sigma: float = 0.1,
        *,
        element: str | None = None,
    ) -> np.ndarray:
        """The spectral function: the weight of the modes near each frequency
        at each wave vector.

        Parameters
        ----------
        frequencies : array_like of float64
            (F,) frequencies in THz.
        sigma : float64, optional
            Width in THz of a Gaussian for each mode. Default 0.1.
        element : str, optional
            The part of the atoms of this element alone. Default all atoms.

        Returns
        -------
        numpy.ndarray
            (P, F) float64 weights per THz.

        Raises
        ------
        InvalidParameter
            For a sigma that is not positive, or an element that is not among
            ``elements``.
        """
        if not sigma > 0:
            raise InvalidParameter(f"sigma must be positive, not {sigma!r}")
        weights = self.weights
        if element is not None:
            if element not in self.elements:
                raise InvalidParameter(
                    f"element must be one of {self.elements}, not {element!r}"
                )
            weights = self.projected[:, :, self.elements.index(element)]
        grid = np.asarray(frequencies, dtype=float).reshape(-1)
        out = np.empty((len(self.q), len(grid)))
        for k, (centers, w) in enumerate(zip(self.frequencies, weights)):
            x = (grid[:, None] - centers) / sigma
            out[k] = np.exp(-0.5 * x * x) @ w
        return out / (sigma * np.sqrt(2 * np.pi))


def _supercell_of(system: System, primitive: System) -> np.ndarray:
    """(3, 3) the integer matrix whose rows times the vectors of the primitive
    cell are those of the system."""
    matrix = system.box.matrix @ np.linalg.inv(primitive.box.matrix)
    whole = np.round(matrix)
    if (
        not np.allclose(matrix, whole, atol=1e-5)
        or round(abs(np.linalg.det(whole))) < 1
    ):
        raise InvalidParameter("the box is not a supercell of the primitive cell")
    return whole.astype(int)


def _sites(
    system: System, primitive: System, whole: np.ndarray, base: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The site of the ideal crystal that each atom of the system, a supercell
    of the matrix whole, is nearest: its atom (N,) in the primitive cell, and
    how far the atom is from it, (N, 3) in Å. The ideal crystal is shifted as
    a whole to where the atoms are nearest it. base holds short vectors of the
    lattice of the primitive cell."""
    positions, sites = system["positions"], primitive["positions"]
    n = len(positions)
    inverse = np.linalg.inv(base)

    def nearest(shift: np.ndarray):
        apart = positions[:, None] - sites - shift  # (N, S, 3)
        cells = np.round(apart @ inverse)
        off = apart - cells @ base
        site = np.argmin((off**2).sum(axis=2), axis=1)
        atoms = np.arange(n)
        return site, cells[atoms, site], off[atoms, site]

    best = None
    # an atom on each of the sites, for some atoms, as one may be far off its own
    for atom in np.unique(np.linspace(0, n - 1, min(n, 8)).astype(int)):
        for start in sites:
            shift = positions[atom] - start
            for _ in range(20):
                site, cells, off = nearest(shift)
                move = off.mean(axis=0)
                shift = shift + move
                if np.abs(move).max() < 1e-10:
                    break
            size = float((off**2).sum())
            if best is None or size < best[0] - 1e-9:
                best = size, site, cells, off
    _, site, cells, off = best
    # each site once: its cell in the supercell, from its place in the units of it
    count = round(abs(np.linalg.det(whole)))
    vectors = np.round(cells @ base @ np.linalg.inv(primitive.box.matrix))
    inside = np.round(vectors @ np.linalg.inv(whole) * count).astype(int) % count
    if len(np.unique(np.column_stack([site, inside]), axis=0)) < n:
        raise InvalidParameter(
            "two atoms are nearest the same site of the primitive cell: the atoms "
            "must be those of its crystal, displaced, replaced or missing, without "
            "interstitials"
        )
    return site, off


def _elements(system: System) -> tuple[tuple[str, ...], np.ndarray]:
    """The elements of the system in the order they appear, and that of each
    atom; none, and zeros, without the column."""
    if "element" not in system.table.columns:
        return (), np.zeros(len(system), dtype=int)
    names = system.table["element"].cast(pl.String).to_list()
    elements = tuple(dict.fromkeys(names))
    return elements, np.array([elements.index(name) for name in names])


def _weights(
    vectors: np.ndarray,
    phases: np.ndarray,
    site: np.ndarray,
    kind: np.ndarray,
    cells: int,
) -> np.ndarray:
    """(K, M, E) the spectral weights of modes at K wave vectors, their
    vectors (K, M, N, 3) at the same Cartesian wave vectors, by the kind of the
    atoms: the share of the sum over the lattice translations of the primitive
    cell of the displacements, each turned back by the phase of its cell, where
    phases (K, N) hold what the atoms are off their sites."""
    sites, kinds = int(site.max()) + 1, int(kind.max()) + 1
    member = np.zeros((len(site), sites * kinds))
    member[np.arange(len(site)), site * kinds + kind] = 1.0
    moved = (vectors * phases[:, None, :, None]).transpose(0, 1, 3, 2) @ member
    moved = moved.reshape(*moved.shape[:3], sites, kinds)
    whole = moved.sum(axis=4)
    return np.einsum("kmxs,kmxse->kme", whole.conj(), moved).real / cells


def _shared(frequencies: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """weights (M, E) of modes of ascending frequencies, each the mean over the
    modes of its frequency, whose split the eigensolver chooses at random."""
    apart = np.diff(frequencies) > _SAME_FREQUENCY
    group = np.concatenate([[0], np.cumsum(apart)])
    sums = np.zeros((group[-1] + 1, weights.shape[1]))
    np.add.at(sums, group, weights)
    return (sums / np.bincount(group)[:, None])[group]
