# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The correlation of the orientations of bonds with distance."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy._core import analysis as _native
from mdapy.analysis._steinhardt import SteinhardtParameters
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList
from mdapy.neighbor._neighbor_list import _view


@dataclass(frozen=True)
class BondOrientationalCorrelationResult(Result):
    """The correlation of the bond orientations of pairs of atoms.

    Attributes
    ----------
    r : numpy.ndarray
        (bins,) float64 centers of the bins in Å.
    edges : numpy.ndarray
        (bins + 1,) float64 edges of the bins in Å.
    correlation : numpy.ndarray
        (degrees, bins) float64 correlation at each distance: 1 for
        environments alike and turned alike, 0 without correlation; NaN in a
        bin without pairs, and for a degree that vanishes for every atom.
    pairs : numpy.ndarray
        (bins,) int64 number of pairs of atoms in each bin, each counted once.
    degrees : tuple of int32
        The degree l of each row.
    """

    r: np.ndarray
    edges: np.ndarray
    correlation: np.ndarray
    pairs: np.ndarray
    degrees: tuple[int, ...]

    def __getitem__(self, degree: int) -> np.ndarray:
        """The correlation of one degree, (bins,) float64."""
        if degree not in self.degrees:
            raise KeyError(f"degree {degree} is not among {self.degrees}")
        return self.correlation[self.degrees.index(degree)]


class BondOrientationalCorrelation:
    """How the orientations of the bonds of two atoms are correlated, by the
    distance between the atoms.

    Parameters
    ----------
    parameters : SteinhardtParameters, optional
        The degrees and the neighbors of each atom, without ``average`` and
        ``solid``. Default degree 6 with the neighbors across the faces of the
        Voronoi cell, weighted by the area of the face.
    cutoff : float64, optional
        Largest distance between two atoms in Å. Default 15.
    bins : int32, optional
        Number of bins of equal width. Default 75.
    """

    def __init__(
        self,
        parameters: SteinhardtParameters | None = None,
        *,
        cutoff: float = 15.0,
        bins: int = 75,
    ):
        if parameters is None:
            parameters = SteinhardtParameters((6,), voronoi=True, weighted=True)
        if not isinstance(parameters, SteinhardtParameters):
            raise InvalidParameter(
                f"parameters must be SteinhardtParameters, not {parameters!r}"
            )
        if parameters.average or parameters.solid:
            raise InvalidParameter(
                "the correlation is that of the bonds of each atom: give parameters "
                "without average and solid"
            )
        if not (cutoff > 0 and np.isfinite(cutoff)):
            raise InvalidParameter(f"cutoff must be positive, not {cutoff!r}")
        if int(bins) != bins or bins < 1:
            raise InvalidParameter(f"bins must be at least 1, not {bins!r}")
        self.parameters = parameters
        self.cutoff = float(cutoff)
        self.bins = int(bins)

    def compute(
        self,
        system: System,
        *,
        neighbors: NeighborList | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> BondOrientationalCorrelationResult:
        """The correlation in a system.

        Parameters
        ----------
        system : System
            The atoms.
        neighbors : NeighborList, optional
            The neighbors that give the bonds of each atom, as
            ``parameters`` takes them. The pairs up to ``cutoff`` are always
            searched.

        Returns
        -------
        BondOrientationalCorrelationResult
            The correlation of each degree in each bin.
        """
        degrees = self.parameters.degrees
        nl, count, cutoff = self.parameters._neighbors(system, neighbors)
        box = system.box
        with nl._reading():
            sums, counts, squares = _native.bond_correlation(
                *_view(system, nl),
                count,
                cutoff,
                nl.areas if self.parameters.weighted else None,
                list(degrees),
                np.ascontiguousarray(box.origin),
                np.ascontiguousarray(box.pbc),
                self.cutoff,
                self.bins,
                progress,
                _native_token(cancel),
            )
        # a degree that symmetry forbids, as odd ones about a center of
        # inversion, leaves rounding errors only
        mean = squares / max(len(system), 1)
        mean = np.where(mean > 1e-20, mean, np.nan)[:, None]
        with np.errstate(invalid="ignore"):
            correlation = sums.reshape(len(degrees), self.bins) / counts / mean
        edges = np.linspace(0.0, self.cutoff, self.bins + 1)
        return BondOrientationalCorrelationResult(
            r=(edges[1:] + edges[:-1]) / 2,
            edges=edges,
            correlation=correlation,
            pairs=counts // 2,
            degrees=degrees,
        )

    def __repr__(self) -> str:
        return (
            f"BondOrientationalCorrelation({self.parameters!r}, "
            f"cutoff={self.cutoff!r}, bins={self.bins})"
        )
