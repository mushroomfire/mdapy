# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Long-range chemical order on the two sublattices of a bcc crystal."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy.analysis._bonds import _elements
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter, MissingProperty

LATTICES = ("bcc",)
# the largest distance of an atom from its site along an axis, in units of
# half the lattice constant; at 0.5 two points of the grid are as near
_TOLERANCE = 0.45


@dataclass(frozen=True)
class SublatticeOrderResult(Result):
    """Long-range chemical order on the two sublattices of a bcc crystal.

    Attributes
    ----------
    elements : tuple of str
        The elements, by atomic number.
    cells : numpy.ndarray
        (3,) int64 numbers of cubic cells along x, y and z.
    sublattice : numpy.ndarray
        (N,) int8, +1 for an atom on the first sublattice, the corners of
        the cubic cells, and -1 on the second, their centers.
    spin : numpy.ndarray
        (N,) int8, the sublattice for an atom of the plus elements, minus
        it for one of the minus elements, and 0 for the others.
    order : float64
        The mean spin of the atoms of the plus and minus elements: +1 with
        the plus elements all on the first sublattice and the minus ones on
        the second, -1 the other way round, near 0 without order.
    excess : numpy.ndarray
        (elements,) float64, for each element, its atoms on the first
        sublattice less those on the second, over all its atoms.
    local_order : numpy.ndarray or None
        (N,) float64, the mean spin of the atoms of the plus and minus
        elements in the cube around each atom's site, 0 where it holds none;
        with a radius.
    domain : numpy.ndarray or None
        (N,) int8, +1 where the local order is above the threshold, -1
        where it is below minus the threshold, 0 between; with a radius.
    fractions : numpy.ndarray or None
        (3,) float64 fractions of the atoms in the domains +1, -1 and 0;
        with a radius.
    compositions : numpy.ndarray or None
        (3, elements) float64 fraction of each element among the atoms of
        the domains +1, -1 and 0, 0 for a domain without atoms; with a
        radius.
    """

    elements: tuple[str, ...]
    cells: np.ndarray
    sublattice: np.ndarray
    spin: np.ndarray
    order: float
    excess: np.ndarray
    local_order: np.ndarray | None = None
    domain: np.ndarray | None = None
    fractions: np.ndarray | None = None
    compositions: np.ndarray | None = None

    def columns(self) -> dict[str, np.ndarray]:
        found = {"sublattice": self.sublattice, "sublattice_spin": self.spin}
        if self.local_order is not None:
            found["sublattice_order"] = self.local_order
            found["sublattice_domain"] = self.domain
        return found


def _box_sum(values: np.ndarray, reach: int, axis: int) -> np.ndarray:
    """The periodic sums of the values over the 2 reach + 1 points of the
    grid centered on each, along one axis."""
    n = values.shape[axis]
    total = np.take(values, np.arange(-reach - 1, n + reach) % n, axis=axis)
    np.cumsum(total, axis=axis, out=total)
    upper = [slice(None)] * values.ndim
    lower = [slice(None)] * values.ndim
    upper[axis] = slice(2 * reach + 1, n + 2 * reach + 1)
    lower[axis] = slice(0, n)
    return total[tuple(upper)] - total[tuple(lower)]


def _number(x: object) -> bool:
    """Whether x is a finite real number, not text or a bool."""
    return (
        isinstance(x, (int, float, np.integer, np.floating))
        and not isinstance(x, bool)
        and bool(np.isfinite(x))
    )


def _symbols(name: str, given: str | Sequence[str]) -> tuple[str, ...]:
    symbols = (given,) if isinstance(given, str) else tuple(given)
    for symbol in symbols:
        if symbol not in SYMBOLS[1:]:
            raise InvalidParameter(f"unknown element {symbol!r} in {name}")
    return symbols


class SublatticeOrder:
    """Long-range chemical order on the two sublattices of a bcc crystal,
    the order of the B2 (CsCl) structure: each atom is placed on its site of
    the ideal lattice, which is on the corners of the cubic cells or on
    their centers, and two groups of elements are counted on each.

    Parameters
    ----------
    plus : str or sequence of str
        The elements that the order puts on the first sublattice, the
        corners of the cubic cells, when it is positive.
    minus : str or sequence of str
        The elements that the order puts on the second sublattice, the
        centers, when it is positive.
    a : float64
        The lattice constant in Å, approximate: the box holds the whole
        number of cubic cells nearest its length over a along each axis,
        and the sites are spaced by the box over the cells.
    lattice : str, optional
        The lattice, one of ``LATTICES``. Default "bcc".
    origin : array_like, optional
        (3,) float64 position in Å of a site of the first sublattice.
        Default the origin of the box.
    radius : float64, optional
        Half the edge in Å of the cube around each site in which the local
        order is the mean spin, a site counted once for each of its periodic
        images inside; without, no local order.
    threshold : float64, optional
        The local order above which an atom is in a domain of positive
        order, and below minus which in one of negative order, from 0 to 1.
        Default 0.5.
    """

    def __init__(
        self,
        plus: str | Sequence[str],
        minus: str | Sequence[str],
        a: float,
        *,
        lattice: str = "bcc",
        origin: ArrayLike | None = None,
        radius: float | None = None,
        threshold: float = 0.5,
    ):
        self.plus = _symbols("plus", plus)
        self.minus = _symbols("minus", minus)
        if not self.plus or not self.minus:
            raise InvalidParameter("plus and minus must each name an element")
        both = set(self.plus) & set(self.minus)
        if both:
            raise InvalidParameter(f"{sorted(both)} in both plus and minus")
        if not (_number(a) and a > 0):
            raise InvalidParameter(f"a must be a positive finite number, not {a!r}")
        if lattice not in LATTICES:
            raise InvalidParameter(
                f"lattice must be one of {LATTICES}, not {lattice!r}"
            )
        if origin is not None:
            origin = np.asarray(origin, dtype=np.float64)
            if origin.shape != (3,) or not np.isfinite(origin).all():
                raise InvalidParameter("origin must be three finite numbers")
        if radius is not None and not (_number(radius) and radius > 0):
            raise InvalidParameter(
                f"radius must be a positive finite number, not {radius!r}"
            )
        if not (_number(threshold) and 0 <= threshold < 1):
            raise InvalidParameter(
                f"threshold must be at least 0 and below 1, not {threshold!r}"
            )
        self.a = float(a)
        self.lattice = lattice
        self.origin = origin
        self.radius = None if radius is None else float(radius)
        self.threshold = float(threshold)

    def __sites(self, system: System) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The cubic cells along each axis, the spacing of the grid of sites
        along each, and the site of every atom."""
        box = system.box
        if not box.is_orthogonal:
            raise InvalidParameter(
                "the box must have its edges along x, y and z, the cubic axes"
            )
        if not box.pbc.all():
            raise InvalidParameter("the box must be periodic along x, y and z")
        lengths = np.diag(box.matrix)
        cells = np.rint(lengths / self.a).astype(np.int64)
        if (cells < 1).any():
            raise InvalidParameter(
                f"the box {lengths} Å holds no cubic cell of a = {self.a} Å"
            )
        origin = box.origin if self.origin is None else self.origin
        # positions in units of the grid of sites, half a cubic cell
        grid = (np.asarray(system["positions"]) - origin) / lengths * (2 * cells)
        nearest = np.rint(grid)
        off = float(np.abs(grid - nearest).max())
        if off > _TOLERANCE:
            raise InvalidParameter(
                f"an atom is {off:.2f} times half the lattice constant from the "
                f"nearest site along an axis, more than {_TOLERANCE}: check a and "
                "origin, or give the positions of the ideal sites"
            )
        site = nearest.astype(np.int64) % (2 * cells)
        if (site % 2 != site[:, :1] % 2).any():
            raise InvalidParameter(
                f"an atom is not on a site of the {self.lattice} lattice"
            )
        taken = np.zeros(tuple(2 * cells), dtype=bool)
        taken[tuple(site.T)] = True
        if np.count_nonzero(taken) < len(site):
            raise InvalidParameter("two atoms are on the same site")
        return cells, lengths / (2 * cells), site

    def compute(self, system: System) -> SublatticeOrderResult:
        """The order of a system.

        Parameters
        ----------
        system : System
            Atoms with elements on or near the sites of the lattice, in a
            periodic box along the cubic axes.

        Returns
        -------
        SublatticeOrderResult
            The sublattice and spin of each atom, the order and the excess
            of each element; and the local order and domains, with a radius.

        Raises
        ------
        InvalidParameter
            For no atoms, no atom of the plus or minus elements, a box that
            is not periodic or not along the cubic axes, or an atom that is
            not near a site of the lattice or shares one.
        MissingProperty
            Without an element column.
        """
        if len(system) == 0:
            raise InvalidParameter("the system has no atoms")
        found = _elements(system)
        if found is None:
            raise MissingProperty("SublatticeOrder needs the element column")
        elements, kind = found
        cells, spacing, site = self.__sites(system)
        sign = np.zeros(len(elements), dtype=np.int64)
        sign[[elements.index(e) for e in self.plus if e in elements]] = 1
        sign[[elements.index(e) for e in self.minus if e in elements]] = -1
        sublattice = np.where(site[:, 0] % 2 == 0, 1, -1)
        spin = sign[kind] * sublattice
        weight = np.abs(spin)
        if weight.sum() == 0:
            raise InvalidParameter("no atom is of the plus or minus elements")
        counts = np.bincount(kind, minlength=len(elements))
        local = {}
        if self.radius is not None:
            local = self.__local(
                cells, spacing, site, spin, weight, kind, len(elements)
            )
        return SublatticeOrderResult(
            elements=elements,
            cells=cells,
            sublattice=sublattice.astype(np.int8),
            spin=spin.astype(np.int8),
            order=float(spin.sum() / weight.sum()),
            excess=np.bincount(kind, sublattice, minlength=len(elements)) / counts,
            **local,
        )

    def __local(self, cells, spacing, site, spin, weight, kind, n_elements):
        """The local order of every atom, its domain, and the fractions and
        compositions of the domains."""
        shape = tuple(2 * cells)
        # the cube reaches the points of the grid within the radius
        reach = np.rint(self.radius / spacing).astype(np.int64)
        at = tuple(site.T)
        # the partial sums stay below the product of the padded lengths
        small = np.prod((2 * cells + 2 * reach + 1).astype(float)) < 2**31
        sums = []
        for values in (spin, weight):
            grid = np.zeros(shape, dtype=np.int32 if small else np.int64)
            grid[at] = values
            for axis in range(3):
                grid = _box_sum(grid, int(reach[axis]), axis)
            sums.append(grid[at])
        with np.errstate(invalid="ignore", divide="ignore"):
            local = np.where(sums[1] > 0, sums[0] / sums[1], 0.0)
        domain = np.where(
            local > self.threshold, 1, np.where(local < -self.threshold, -1, 0)
        )
        fractions = np.empty(3)
        compositions = np.zeros((3, n_elements))
        for k, value in enumerate((1, -1, 0)):
            members = domain == value
            fractions[k] = members.mean()
            if members.any():
                compositions[k] = np.bincount(kind[members], minlength=n_elements)
                compositions[k] /= members.sum()
        return {
            "local_order": local,
            "domain": domain.astype(np.int8),
            "fractions": fractions,
            "compositions": compositions,
        }

    def __repr__(self) -> str:
        return f"SublatticeOrder({self.plus!r}, {self.minus!r}, {self.a!r})"
