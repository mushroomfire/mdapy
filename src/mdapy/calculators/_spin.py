# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The energy of magnetic moments: exchange between the moments of pairs of
atoms, an easy axis, a magnetic field and the energy of the size of each
moment.

The moments are the column ``magmoms`` of a system, in Bohr magnetons; e_i is
the direction of the moment of atom i and m_i its size. The energy is

    -sum_{i != j} J(r_ij) (e_i . e_j - c) - K sum_i (e_i . n)^2
    - mu_B sum_i m_i e_i . B + sum_i (A m_i^2 + B m_i^4 + C m_i^6)

every pair counted twice, as ``mdapy.properties`` gives the exchange of
shells; c is 1 with ``offset``, 0 without; the last sum, the Landau energy
of the sizes, only when given. The exchange of LAMMPS's pair
style spin/exchange counts a pair once: its J is twice this one. The field
on a moment, -dE/dm_i, is what turns it in the dynamics
(simulation/_spins.py)."""

import copy
import math
from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np

from mdapy import units
from mdapy.calculators import _gpu
from mdapy.calculators._base import MFORCES, Calculator, CalculatorResult
from mdapy.core.system import System
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList
from mdapy.neighbor._neighbor_list import _given_or_built

# eV/T
MU_B = units.BOHR_MAGNETON


class _Terms(NamedTuple):
    """The terms of the moments of a system at the places of its atoms: the
    directions e and sizes m of the moments; the pairs (offsets, j) of a
    full list with the exchange J of each in eV, zero beyond the cutoff and
    with an atom without a moment, and its derivative with the distance; the
    vectors and distances of the pairs; the field each moment feels by
    itself, m mu_B B in eV; the anisotropy in eV and its axis; the three
    coefficients of the energy of the sizes."""

    directions: np.ndarray
    sizes: np.ndarray
    offsets: np.ndarray
    j: np.ndarray
    couplings: np.ndarray
    slopes: np.ndarray
    vectors: np.ndarray
    distances: np.ndarray
    fields: np.ndarray
    anisotropy: float
    axis: np.ndarray
    landau: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def pulls(self, directions: np.ndarray | None = None) -> np.ndarray:
        """(N, 3) eV, -dE/de of each moment as if e were free: twice the
        exchange with its neighbors, its own field and the pull of the axis;
        of other directions of the moments when given."""
        e = self.directions if directions is None else directions
        return self.linear(e) + (2.0 * self.anisotropy) * np.outer(
            (e @ self.axis) * (self.sizes > 0), self.axis
        )

    def linear(self, directions: np.ndarray | None = None) -> np.ndarray:
        """The part of ``pulls`` that does not change with the moment
        itself: the exchange and the field."""
        e = self.directions if directions is None else directions
        n = len(e)
        i = np.repeat(np.arange(n), np.diff(self.offsets))
        weighted = self.couplings[:, None] * e[self.j]
        out = np.stack(
            [np.bincount(i, weights=weighted[:, k], minlength=n) for k in range(3)],
            axis=1,
        )
        return 2.0 * out + self.fields

    def energy(self, offset: float, directions: np.ndarray | None = None) -> float:
        """The energy in eV, the exchange of aligned moments taken as
        ``offset`` times J."""
        e = self.directions if directions is None else directions
        i = np.repeat(np.arange(len(e)), np.diff(self.offsets))
        aligned = np.einsum("ij,ij->i", e[i], e[self.j])
        along = e @ self.axis
        energy = float(
            -(self.couplings * (aligned - offset)).sum()
            - self.anisotropy * (along * along).sum()
            - np.einsum("ij,ij->", e, self.fields)
        )
        if any(self.landau):
            energy += float(self.well()[0].sum())
        return energy

    def well(self) -> tuple[np.ndarray, np.ndarray]:
        """(N,) the energy of the size of each moment in eV, and its
        derivative with the size over the size, in eV per squared Bohr
        magneton."""
        a, b, c = self.landau
        m2 = self.sizes * self.sizes
        return m2 * (a + m2 * (b + m2 * c)), 2.0 * a + m2 * (4.0 * b + 6.0 * c * m2)


def _split(magmoms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The directions and the sizes of moments, the direction of none 0."""
    sizes = np.sqrt(np.einsum("ij,ij->i", magmoms, magmoms))
    directions = np.zeros_like(magmoms)
    has = sizes > 0
    directions[has] = magmoms[has] / sizes[has, None]
    return directions, sizes


class SpinHamiltonian(Calculator):
    """The energy of the magnetic moments of atoms: a Heisenberg exchange
    between the directions of pairs, an easy axis, a magnetic field and,
    with ``landau``, the energy of the size of each moment. Added to the
    potential of the atoms with ``Overlay``, it makes the moments precess in
    ``mdapy.simulation.MolecularDynamics``, coupled to the motion of the
    atoms through the change of the exchange with distance; their sizes
    stay unless the bath of the run changes them
    (``mdapy.simulation.controls.SpinLangevin`` with ``longitudinal``).

    The systems need the column ``magmoms``, (N, 3) float64, the moments in
    Bohr magnetons; an atom with a zero moment takes no part.

    Parameters
    ----------
    exchange : (float64, float64, float64) or (numpy.ndarray, numpy.ndarray)
        The exchange J of a pair with its distance r, every pair counted
        twice in the energy. Three numbers a (eV), b and d (Å) give the
        Bethe-Slater curve 4 a (r/d)² (1 - b (r/d)²) exp(-(r/d)²), a half
        that of LAMMPS's pair style spin/exchange. Two arrays, (S,) float64
        each, give the distances in Å and the J in eV of shells of
        neighbors, as ``mdapy.properties`` finds them: a pair takes the J
        of the shell nearest to its distance, no force comes from the
        exchange, and the atoms must not move.
    cutoff : float64
        The largest distance of pairs that interact, in Å.
    offset : bool, optional
        Whether the exchange energy of a pair is counted from aligned
        moments, -J (e_i . e_j - 1), which adds nothing to the energy,
        forces and pressure of a ferromagnet whose potential holds them
        already. Default True.
    anisotropy : float64, optional
        The energy K of an easy axis in eV per atom, -K (e . n)²; negative
        for an easy plane. Default 0.
    axis : (float64, float64, float64), optional
        The axis n of the anisotropy, any length. Default (0, 0, 1).
    field : (float64, float64, float64), optional
        The magnetic field B in tesla. Default none.
    landau : (float64, float64) or (float64, float64, float64), optional
        The coefficients A, B and C (0 when two are given) of the energy of
        the size m of each moment, A m² + B m⁴ + C m⁶, in eV per Bohr
        magneton to the power 2, 4 and 6; the last that is not 0 must be
        positive, so that the energy holds the size. Default none: the
        energy does not change with the sizes, but for the field.
    device : {"cpu", "cuda"}, optional
        Where molecular dynamics computes it and turns the moments: on the
        processor, or on a GPU, with the potentials of an
        ``Overlay`` that are there. ``compute`` itself always runs on the
        processor. Default "cpu".
    precision : {"mixed", "double"}, optional
        As for the other calculators on the GPU, of which an ``Overlay``
        takes the same; the moments are computed in double precision with
        either. Default "mixed" on the GPU, "double" on the processor, which
        has no other.

    Attributes
    ----------
    cutoff : float64
        The cutoff in Å.
    rigid : bool
        Whether the exchange is that of shells, which gives no forces.

    Raises
    ------
    InvalidParameter
        If the exchange is neither form, a number is not finite, d or the
        cutoff is not positive, the distances of the shells are not positive
        and different, the axis is zero, or ``landau`` is not two or three
        finite numbers the last of which, of those not 0, is positive.
    """

    implemented = frozenset({"energy", "forces", "virial", MFORCES})
    elements = None
    _takes_wider_lists = True
    _concurrent = True
    # no species: on the GPU an Overlay takes those of its other potentials
    _any_species = True

    def __init__(
        self,
        exchange: Any,
        cutoff: float,
        *,
        offset: bool = True,
        anisotropy: float = 0.0,
        axis: Any = (0.0, 0.0, 1.0),
        field: Any = (0.0, 0.0, 0.0),
        landau: Any = None,
        device: str = "cpu",
        precision: str | None = None,
    ):
        self.device, self.precision = _gpu.resolve(device, precision)
        if not (np.ndim(cutoff) == 0 and 0.0 < float(cutoff) < math.inf):
            raise InvalidParameter(f"cutoff must be positive, in Å, not {cutoff!r}")
        self.cutoff = float(cutoff)
        if not isinstance(offset, (bool, np.bool_)):
            raise InvalidParameter(f"offset must be a bool, not {offset!r}")
        self.__offset = 1.0 if offset else 0.0
        try:
            parts = tuple(np.asarray(part, dtype=float) for part in exchange)
        except (TypeError, ValueError):
            parts = ()
        if len(parts) == 3 and all(p.ndim == 0 for p in parts):
            a, b, d = (float(p) for p in parts)
            if not (math.isfinite(a) and math.isfinite(b) and 0.0 < d < math.inf):
                raise InvalidParameter(
                    "the exchange (a, b, d) needs finite numbers and a positive d"
                )
            self.__curve: tuple[float, float, float] | None = (a, b, d)
            self.__shells: tuple[np.ndarray, np.ndarray] | None = None
        elif (
            len(parts) == 2 and parts[0].ndim == 1 and parts[0].shape == parts[1].shape
        ):
            distances, couplings = parts
            order = np.argsort(distances)
            distances, couplings = distances[order], couplings[order]
            if (
                len(distances) < 1
                or not (np.isfinite(distances).all() and np.isfinite(couplings).all())
                or not distances[0] > 0.0
                or not (np.diff(distances) > 0.0).all()
            ):
                raise InvalidParameter(
                    "the shells of the exchange need positive distances that "
                    "differ and finite J"
                )
            self.__curve = None
            self.__shells = (distances, couplings)
        else:
            raise InvalidParameter(
                "exchange is (a, b, d) of the Bethe-Slater curve or (distances, "
                f"couplings) of shells, not {exchange!r}"
            )
        if not (np.ndim(anisotropy) == 0 and math.isfinite(anisotropy)):
            raise InvalidParameter(
                f"anisotropy must be a finite number, in eV, not {anisotropy!r}"
            )
        self.__anisotropy = float(anisotropy)
        n = np.asarray(axis, dtype=float)
        if n.shape != (3,) or not np.isfinite(n).all() or not n.any():
            raise InvalidParameter(f"axis must be three numbers, not all 0: {axis!r}")
        self.__axis = n / math.sqrt(float(n @ n))
        b = np.asarray(field, dtype=float)
        if b.shape != (3,) or not np.isfinite(b).all():
            raise InvalidParameter(
                f"field must be three finite numbers, in tesla, not {field!r}"
            )
        self.__field = b.copy()
        well = np.zeros(3)
        if landau is not None:
            try:
                given = np.atleast_1d(np.asarray(landau, dtype=float))
            except (TypeError, ValueError):
                given = np.zeros(0)
            last = given[np.flatnonzero(given)[-1:]]
            if (
                given.shape not in ((2,), (3,))
                or not np.isfinite(given).all()
                or (len(last) and last[0] < 0.0)
            ):
                raise InvalidParameter(
                    "landau must be two or three finite numbers, the last that "
                    f"is not 0 positive, not {landau!r}"
                )
            well[: len(given)] = given
        self.__landau = (float(well[0]), float(well[1]), float(well[2]))
        self.__gpu: _gpu.OnDevice | None = None
        if self.device == "cuda":
            none = np.zeros(0)
            curve = self.__curve or (0.0, 0.0, 1.0)
            shells = self.__shells or (none, none)
            self.__gpu = _gpu.OnDevice(
                _gpu.cuda().make_spin(
                    *curve,
                    np.ascontiguousarray(shells[0]),
                    np.ascontiguousarray(shells[1]),
                    self.cutoff,
                    self.__offset,
                    self.__anisotropy,
                    self.__axis,
                    MU_B * self.__field,
                    np.array(self.__landau),
                ),
                self.cutoff,
            )

    def _in_double(self) -> "Calculator":
        """The same: its terms are computed in double precision either way."""
        double = copy.copy(self)
        double.precision = "double"
        return double

    @property
    def _on_device(self) -> _gpu.OnDevice | None:
        """The terms on the GPU, for the molecular dynamics there."""
        return self.__gpu

    def _species(self, system: System) -> np.ndarray:
        """One kind of atom, whatever its element, (N,) int32."""
        return np.zeros(len(system), dtype=np.int32)

    @property
    def rigid(self) -> bool:
        return self.__shells is not None

    @property
    def _offset(self) -> float:
        return self.__offset

    def __exchange(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """J in eV and dJ/dr in eV/Å at the distances r."""
        if self.__shells is not None:
            distances, couplings = self.__shells
            if len(distances) == 1:
                return np.full(r.shape, couplings[0]), np.zeros(r.shape)
            middles = 0.5 * (distances[1:] + distances[:-1])
            return couplings[np.searchsorted(middles, r)], np.zeros(r.shape)
        a, b, d = self.__curve
        ra = (r / d) ** 2
        decay = np.exp(-ra)
        return (
            4.0 * a * ra * (1.0 - b * ra) * decay,
            8.0 * a * r / (d * d) * decay * (1.0 - ra - b * ra * (2.0 - ra)),
        )

    def _spin_terms(self, system: System, neighbors: NeighborList | None) -> _Terms:
        """The terms of the moments of a system, from a list of its pairs
        that reaches the cutoff, or one built."""
        if "magmoms" not in system.table.columns:
            raise MissingProperty(
                "a SpinHamiltonian needs the moments of the atoms: a magmoms column"
            )
        magmoms = np.asarray(system["magmoms"], dtype=float)
        directions, sizes = _split(magmoms)
        neighbors = _given_or_built(system, self.cutoff, neighbors)
        vectors = neighbors.vectors
        r = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
        j = neighbors.j
        i = np.repeat(np.arange(len(system)), np.diff(neighbors.offsets))
        both = (r <= self.cutoff) & (sizes[i] > 0) & (sizes[j] > 0)
        couplings, slopes = self.__exchange(r)
        return _Terms(
            directions,
            sizes,
            neighbors.offsets,
            j,
            np.where(both, couplings, 0.0),
            np.where(both, slopes, 0.0),
            vectors,
            r,
            MU_B * sizes[:, None] * self.__field,
            self.__anisotropy,
            self.__axis,
            self.__landau,
        )

    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: NeighborList | None = None,
    ) -> CalculatorResult:
        wanted = self._check_properties(properties)
        terms = self._spin_terms(system, neighbors)
        e, m = terms.directions, terms.sizes
        n = len(system)
        forces = virial = mforces = None
        if wanted & {"forces", "virial"}:
            i = np.repeat(np.arange(n), np.diff(terms.offsets))
            aligned = np.einsum("ij,ij->i", e[i], e[terms.j]) - self.__offset
            # -dE/dr of the two countings of a pair, along the pair
            pull = np.zeros(len(i))
            near = terms.slopes != 0.0
            pull[near] = terms.slopes[near] * aligned[near] / terms.distances[near]
            if "forces" in wanted:
                each = (-2.0 * pull)[:, None] * terms.vectors
                forces = np.stack(
                    [np.bincount(i, weights=each[:, k], minlength=n) for k in range(3)],
                    axis=1,
                )
            if "virial" in wanted:
                virial = np.einsum("p,pa,pb->ab", pull, terms.vectors, terms.vectors)
        if MFORCES in wanted:
            # the exchange and the axis turn a moment and do not change its
            # size; the field of the magnet pulls on its size too
            pulls = terms.pulls() - terms.fields
            across = pulls - np.einsum("ij,ij->i", pulls, e)[:, None] * e
            mforces = np.zeros((n, 3))
            has = m > 0
            mforces[has] = (across[has] + terms.fields[has]) / m[has, None]
            if any(self.__landau):
                # the energy of the size pulls along the moment
                mforces -= terms.well()[1][:, None] * (m[:, None] * e)
        return CalculatorResult(
            energy=terms.energy(self.__offset) if "energy" in wanted else None,
            forces=forces,
            virial=virial,
            mforces=mforces,
            volume=system.box.volume,
        )

    def __repr__(self) -> str:
        if self.__shells is not None:
            exchange = f"{len(self.__shells[0])} shells"
        else:
            exchange = "a={!r}, b={!r}, d={!r}".format(*self.__curve)
        return (
            f"SpinHamiltonian({exchange}, cutoff={self.cutoff!r}, "
            f"offset={bool(self.__offset)!r}, anisotropy={self.__anisotropy!r}, "
            f"axis={self.__axis.tolist()!r}, field={self.__field.tolist()!r}"
            + (f", landau={self.__landau!r}" if any(self.__landau) else "")
            + ("" if self.device == "cpu" else f", device={self.device!r}")
            + ")"
        )
