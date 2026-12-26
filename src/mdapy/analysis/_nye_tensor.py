# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Nye tensor of each atom, after Hartley and Mishin."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy._core import analysis as _native
from mdapy.build._defects import _axis
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList

# neighbors match a vector of the perfect crystal within this part of the
# smallest angle between two of its vectors: 27 degrees in fcc
_REACH = 0.45
# the largest number of sites with neighbors of their own
_SITES = 64
# heights along the line at which a circle is followed, and its steps in Å
_HEIGHTS = 8
_STEP = 0.05


@dataclass(frozen=True)
class NyeTensorResult(Result):
    """The Nye tensor of each atom.

    Attributes
    ----------
    tensor : numpy.ndarray
        (N, 3, 3) float64 Nye tensor in 1/Å, the density of dislocations:
        component [i, j] is the Burgers vector along i of the lines along j;
        NaN where the neighbors do not tell.
    correspondence : numpy.ndarray
        (N, 3, 3) float64, the matrix that takes the neighbor vectors of each
        atom to those of the perfect crystal, the inverse of the elastic
        deformation gradient; NaN where the matched neighbors do not span
        space.
    matched : numpy.ndarray
        (N,) int32 number of neighbors matched to the perfect crystal.
    """

    tensor: np.ndarray
    correspondence: np.ndarray
    matched: np.ndarray
    _gradient: np.ndarray = field(repr=False)
    _positions: np.ndarray = field(repr=False)
    _box: Box = field(repr=False)
    _cutoff: float = field(repr=False)

    def columns(self) -> dict[str, np.ndarray]:
        return {"nye_tensor": self.tensor, "nye_matched": self.matched}

    def burgers(
        self, center: ArrayLike, radius: float, *, line: int | str = 2
    ) -> np.ndarray:
        """The Burgers vector of the dislocations through a circle.

        Parameters
        ----------
        center : array_like
            (3,) float64 center of the circle in Å.
        radius : float64
            Its radius in Å, large enough that it runs through crystal, not
            through cores.
        line : int32 or str, optional
            The Cartesian axis normal to the circle, along the dislocations.
            Default z.

        Returns
        -------
        numpy.ndarray
            (3,) float64 Burgers vector in Å of the lines along +line, with
            the sign of the dislocation analysis.

        Raises
        ------
        InvalidParameter
            For a circle that leaves the crystal or meets atoms without a
            correspondence, and for a box periodic along the line whose vector
            is tilted from it.
        """
        axis = _axis(line)
        first, second = (axis + 1) % 3, (axis + 2) % 3
        radius = float(radius)
        if not radius > 0:
            raise InvalidParameter(f"radius must be positive, not {radius!r}")
        middle = np.asarray(center, dtype=float)
        if middle.shape != (3,):
            raise InvalidParameter("center must have three components")
        # the images of the atoms nearest the center, and those above and
        # below them
        moved = self._box.minimum_image(self._positions - middle)
        rest = np.hypot(moved[:, first], moved[:, second])
        near = np.abs(rest - radius) < self._cutoff
        vectors, index = moved[near], np.flatnonzero(near)
        low, span = 0.0, 0.0
        if self._box.pbc[axis]:
            period = self._box.matrix[axis]
            span = abs(period[axis])
            if not np.isclose(span, np.linalg.norm(period)):
                raise InvalidParameter(
                    f"the box vector {'abc'[axis]} is not along the {'xyz'[axis]} axis: a "
                    "circle in a periodic box needs one along the line"
                )
            reach = int(np.ceil(self._cutoff / span)) + 1
            images = np.arange(-reach, reach + 1)
            vectors = (vectors[:, None] + images[None, :, None] * period).reshape(-1, 3)
            index = np.repeat(index, len(images))
        elif len(vectors):  # the middle half of the heights the atoms take
            low, high = np.quantile(vectors[:, axis], [0.25, 0.75])
            span = high - low
        steps = max(360, int(np.ceil(2 * np.pi * radius / _STEP)))
        angle = 2 * np.pi * (np.arange(steps) + 0.5) / steps
        points = np.zeros((steps, 3))
        points[:, first], points[:, second] = (
            radius * np.cos(angle),
            radius * np.sin(angle),
        )
        walk = np.zeros((steps, 3))
        walk[:, first], walk[:, second] = -np.sin(angle), np.cos(angle)
        walk *= 2 * np.pi * radius / steps
        total = np.zeros(3)
        for k in range(_HEIGHTS):
            points[:, axis] = low + span * (k + 0.5) / _HEIGHTS
            here = np.abs(vectors[:, axis] - points[0, axis]) < self._cutoff
            nearest = _nearest(points, vectors[here], self._cutoff)
            if (nearest < 0).any():
                raise InvalidParameter("the circle leaves the crystal")
            atoms = index[here][nearest]
            offset = points - vectors[here][nearest]
            matrix = self.correspondence[atoms] + np.einsum(
                "nijk,nk->nij", self._gradient[atoms], offset
            )
            total += np.einsum("nij,nj->i", matrix, walk)
        if not np.isfinite(total).all():
            raise InvalidParameter(
                "the circle meets atoms unlike the perfect crystal; "
                "take another radius or center"
            )
        return total / _HEIGHTS


def _nearest(points: np.ndarray, atoms: np.ndarray, cutoff: float) -> np.ndarray:
    """The atom nearest each point, -1 for none within the cutoff."""
    found = np.full(len(points), -1)
    if len(atoms):
        for start in range(0, len(points), 512):
            part = points[start : start + 512]
            d2 = ((part[:, None] - atoms[None]) ** 2).sum(axis=2)
            best = d2.argmin(axis=1)
            close = d2[np.arange(len(part)), best] < cutoff**2
            found[start : start + 512] = np.where(close, best, -1)
    return found


def _sites(perfect: System, cutoff: float) -> list[np.ndarray]:
    """The neighbor vectors of the sites of a perfect crystal that differ;
    those of its surfaces, part of the neighbors of a whole site, left out."""
    pairs = NeighborList.build(perfect, cutoff)
    vectors, counts, atom = pairs.vectors, pairs.counts, pairs.i
    left = counts > 0
    sites: list[np.ndarray] = []
    while left.any():
        if len(sites) == _SITES:
            raise InvalidParameter(
                f"the atoms of perfect have more than {_SITES} different "
                "surroundings: it is not a perfect crystal"
            )
        most = int(np.argmax(np.where(left, counts, 0)))
        site = vectors[pairs.offsets[most] : pairs.offsets[most + 1]]
        sites.append(site)
        found = np.zeros(len(vectors), dtype=bool)
        for v in site:
            found |= np.abs(vectors - v).max(axis=1) < 1e-3 * cutoff
        left &= np.bincount(atom, weights=~found, minlength=len(counts)) > 0
    if not sites:
        raise InvalidParameter("the perfect crystal has no neighbors within cutoff")
    return sites


class NyeTensor:
    """The Nye tensor of each atom, the density of dislocations, from the way
    its neighbors correspond to those of a perfect crystal.

    Parameters
    ----------
    perfect : System
        The perfect crystal, turned as the crystal of the systems: a unit
        cell is enough, and atoms need not match.
    cutoff : float64
        Neighbors closer than cutoff, in Å, are matched, between two shells of
        neighbors of the perfect crystal.
    """

    def __init__(self, perfect: System, cutoff: float):
        if not cutoff > 0:
            raise InvalidParameter(f"cutoff must be positive, not {cutoff!r}")
        self.perfect = perfect
        self.cutoff = float(cutoff)
        self.__sites = _sites(perfect, self.cutoff)
        largest = -1.0
        for site in self.__sites:
            unit = site / np.linalg.norm(site, axis=1)[:, None]
            cosine = unit @ unit.T
            np.fill_diagonal(cosine, -1.0)
            # vectors along one direction are told apart by their lengths
            cosine[cosine > 1 - 1e-6] = -1.0
            largest = max(largest, float(cosine.max()))
        self.__cosine = float(np.cos(_REACH * np.arccos(largest)))

    def compute(
        self, system: System, *, progress: Any = None, cancel: Any = None
    ) -> NyeTensorResult:
        """The Nye tensor of the atoms of a system.

        Parameters
        ----------
        system : System
            The atoms, their crystal turned as the perfect one.

        Returns
        -------
        NyeTensorResult
            The Nye tensor of each atom.
        """
        pairs = NeighborList.build(system, self.cutoff, cancel=cancel)
        box = system.box
        correspondence, gradient, matched = _native.nye_tensor(
            np.ascontiguousarray(system["positions"]),
            np.ascontiguousarray(box.matrix),
            pairs.offsets,
            pairs.j,
            pairs.shifts,
            np.cumsum([0] + [len(site) for site in self.__sites]).astype(np.int64),
            np.concatenate(self.__sites),
            self.__cosine,
            progress,
            _native_token(cancel),
        )
        gradient = gradient.reshape(-1, 3, 3, 3)
        # the curl of each row of the correspondence
        tensor = np.stack(
            [
                gradient[:, :, (j + 2) % 3, (j + 1) % 3]
                - gradient[:, :, (j + 1) % 3, (j + 2) % 3]
                for j in range(3)
            ],
            axis=2,
        )
        return NyeTensorResult(
            tensor=tensor,
            correspondence=correspondence.reshape(-1, 3, 3),
            matched=matched,
            _gradient=gradient,
            _positions=system["positions"],
            _box=box,
            _cutoff=self.cutoff,
        )

    def __repr__(self) -> str:
        return f"NyeTensor(cutoff={self.cutoff!r}, sites={len(self.__sites)})"
