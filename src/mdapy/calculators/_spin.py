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
(simulation/_spins.py).

Of atoms at rest the exchange may also be given bond by bond, by the vector
from an atom to its neighbor and the types of the two, as a number or as a
tensor, -e_i . J_ij e_j, and the Dzyaloshinskii-Moriya interaction as
-sum_{i != j} D_ij . (e_i x e_j), which is the antisymmetric part of such a
tensor, J_bc = sum_a eps_abc D_a. The bond seen from its other end has the
transposed tensor, -D."""

import copy
import math
from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np

from mdapy import _core, units
from mdapy.calculators import _gpu
from mdapy.calculators._base import (
    MFORCES,
    WITHOUT_ENERGY,
    Calculator,
    CalculatorResult,
)
from mdapy.core.system import System
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList
from mdapy.neighbor._neighbor_list import _given_or_built

# eV/T
MU_B = units.BOHR_MAGNETON
# how far the vector of a pair may be from that of its bond, in Å
NEAR = 0.1
_AT_ONCE = 1 << 20  # pairs whose tensors are multiplied at once
# eps[a, b, c]
_EPS = np.zeros((3, 3, 3))
for _a in range(3):
    _EPS[_a, (_a + 1) % 3, (_a + 2) % 3] = 1.0
    _EPS[_a, (_a + 2) % 3, (_a + 1) % 3] = -1.0


class _Terms(NamedTuple):
    """The terms of the moments of a system at the places of its atoms: the
    directions e and sizes m of the moments; the pairs (offsets, j) of a
    full list with the exchange J of each in eV, zero beyond the cutoff and
    with an atom without a moment, and its derivative with the distance; the
    vectors and distances of the pairs; the field each moment feels by
    itself, m mu_B B in eV; the anisotropy in eV and its axis, one for all or
    (N,) and (N, 3); the three coefficients of the energy of the sizes; and,
    of bonds with more than a number J, what they add to it: for each pair
    the number in a table of (3, 3) tensors in eV, its first 0."""

    directions: np.ndarray
    sizes: np.ndarray
    offsets: np.ndarray
    j: np.ndarray
    couplings: np.ndarray
    slopes: np.ndarray
    vectors: np.ndarray
    distances: np.ndarray
    fields: np.ndarray
    anisotropy: float | np.ndarray
    axis: np.ndarray
    landau: tuple[float, float, float] = (0.0, 0.0, 0.0)
    kinds: np.ndarray | None = None
    table: np.ndarray | None = None

    def own(self) -> np.ndarray:
        """(P,) whether each pair is an atom and its own image, in a box that
        thin. Its J and D make a constant energy, whatever the moment; a tensor
        would not and is refused."""
        i = np.repeat(np.arange(len(self.sizes)), np.diff(self.offsets))
        own = i == self.j
        if self.kinds is not None and own.any():
            tensors = self.table[self.kinds[own]]
            uneven = np.abs(tensors + tensors.transpose(0, 2, 1)).max()
            if uneven > 1e-12 * np.abs(tensors).max():
                raise InvalidParameter(
                    "the box is so thin that an atom is its own neighbor by a tensor "
                    "J that is not a number: take a larger one"
                )
        return own

    def along(self, directions: np.ndarray) -> np.ndarray:
        """(N,) the part of each direction along its axis."""
        return np.einsum(
            "ij,ij->i", directions, np.broadcast_to(self.axis, directions.shape)
        )

    def __turned(self, e: np.ndarray) -> np.ndarray:
        """(P, 3) J_ij e_j of each pair in eV."""
        out = self.couplings[:, None] * e[self.j]
        if self.kinds is not None:
            for at in range(0, len(out), _AT_ONCE):
                part = slice(at, at + _AT_ONCE)
                out[part] += np.einsum(
                    "pab,pb->pa", self.table[self.kinds[part]], e[self.j[part]]
                )
        return out

    def pulls(self, directions: np.ndarray | None = None) -> np.ndarray:
        """(N, 3) eV, -dE/de of each moment as if e were free: twice the
        exchange with its neighbors, its own field and the pull of the axis;
        of other directions of the moments when given."""
        e = self.directions if directions is None else directions
        pull = 2.0 * self.anisotropy * self.along(e) * (self.sizes > 0)
        return self.linear(e) + pull[:, None] * self.axis

    def linear(self, directions: np.ndarray | None = None) -> np.ndarray:
        """The part of ``pulls`` that does not change with the moment
        itself: the exchange and the field."""
        e = self.directions if directions is None else directions
        n = len(e)
        i = np.repeat(np.arange(n), np.diff(self.offsets))
        weighted = self.__turned(e)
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
        if self.kinds is None:
            aligned = np.einsum("ij,ij->i", e[i], e[self.j])
            exchange = -(self.couplings * (aligned - offset)).sum()
        else:
            exchange = offset * self.couplings.sum() - np.einsum(
                "ij,ij->", e[i], self.__turned(e)
            )
        along = self.along(e)
        energy = float(
            exchange
            - (self.anisotropy * along * along).sum()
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


def _bonds_of(name: str, parts: Any, tensor: bool) -> tuple:
    """The bonds (vectors, values) or (vectors, values, types) of an option,
    checked, each with its reverse: the vectors (B, 3) in Å, the values in eV
    as (B, 3, 3) tensors, and the types (B, 2) int32 of the two atoms, 0 for
    any. tensor: whether the values are (B,) or (B, 3, 3) J, else (B, 3) D."""
    shape = "(B,) or (B, 3, 3) J" if tensor else "(B, 3) D"
    wrong = InvalidParameter(
        f"the bonds of {name} are (vectors, values) or (vectors, values, types): "
        f"finite (B, 3) vectors in Å, {shape} in eV and (B, 2) positive integers"
    )
    try:
        given = [np.asarray(part, dtype=float) for part in parts]
    except (TypeError, ValueError):
        raise wrong from None
    if len(given) not in (2, 3) or any(not np.isfinite(g).all() for g in given):
        raise wrong
    vectors, values = given[:2]
    count = len(vectors) if vectors.ndim else 0
    shapes = ((count,), (count, 3, 3)) if tensor else ((count, 3),)
    if count == 0 or vectors.shape != (count, 3) or values.shape not in shapes:
        raise wrong
    types = np.zeros((count, 2), dtype=np.int32)
    if len(given) == 3:
        if given[2].shape != (count, 2) or (given[2] != np.rint(given[2])).any():
            raise wrong
        types = given[2].astype(np.int32)
        if (types < 1).any():
            raise wrong
    if (np.einsum("ij,ij->i", vectors, vectors) <= NEAR**2).any():
        raise InvalidParameter(f"a bond of {name} has no length")
    if values.ndim == 1:
        values = values[:, None, None] * np.eye(3)
    elif not tensor:
        values = np.einsum("abc,pa->pbc", _EPS, values)
    # the bonds that are bond k, and those that are it seen from the other end
    scale = float(np.abs(values).max())
    alone = []
    for k in range(count):
        for sign, kinds in ((1.0, types[k]), (-1.0, types[k, ::-1])):
            away = vectors - sign * vectors[k]
            same = (np.einsum("ij,ij->i", away, away) < NEAR**2) & (types == kinds).all(
                axis=1
            )
            found = np.flatnonzero(same)
            if sign > 0.0 and len(found) > 1:
                raise InvalidParameter(
                    f"the bond {vectors[k].tolist()} of {name} is given twice"
                )
            if sign < 0.0 and len(found) == 0:
                alone.append(k)
            elif sign < 0.0 and (
                np.abs(values[found[0]] - values[k].T).max() > 1e-6 * scale
            ):
                raise InvalidParameter(
                    f"the bond {vectors[k].tolist()} of {name} and its reverse do not "
                    "agree: the reverse has "
                    + ("the transposed J" if tensor else "the opposite D")
                )
    return (
        np.concatenate([vectors, -vectors[alone]]),
        np.concatenate([values, values[alone].transpose(0, 2, 1)]),
        np.concatenate([types, types[alone, ::-1]]),
    )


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
    exchange : (float64, float64, float64), tuple of numpy.ndarray, Exchange or PairExchange
        The exchange J of a pair with its distance r, every pair counted
        twice in the energy. Three numbers a (eV), b and d (Å) give the
        Bethe-Slater curve 4 a (r/d)² (1 - b (r/d)²) exp(-(r/d)²), a half
        that of LAMMPS's pair style spin/exchange. Two arrays, (S,) float64
        each, give the distances in Å and the J in eV of shells of
        neighbors, as ``mdapy.properties`` finds them: a pair takes the J
        of the shell nearest to its distance, no force comes from the
        exchange, and the atoms must not move. Two or three arrays
        (vectors, couplings[, types]) give bonds: (B, 3) float64, the vector
        in Å from an atom to its neighbor, (B,) or (B, 3, 3) float64, J in eV
        as a number or as the tensor of -e_i . J e_j, and (B, 2) int32, the
        ``type`` of the atom and of the neighbor, for any when left out. A
        bond may be given from one end or from both; a pair takes the bond
        within 0.1 Å of its vector, or none. The ``Exchange`` of
        ``mdapy.properties.magnetism.exchange`` gives such bonds, and the
        ``PairExchange`` of ``mdapy.properties.magnetism.pair_exchange`` those
        of its column ``J`` between the types of its ``system``.
    cutoff : float64
        The largest distance of pairs that interact, in Å.
    offset : bool, optional
        Whether the exchange energy of a pair is counted from aligned
        moments, -J (e_i . e_j - 1), which adds nothing to the energy,
        forces and pressure of a ferromagnet whose potential holds them
        already. Default True.
    dmi : tuple of numpy.ndarray, optional
        The Dzyaloshinskii-Moriya interaction by bonds (vectors, D[, types]),
        as those of ``exchange``: (B, 3) float64, D in eV, of the energy
        -D . (e_i x e_j), every pair counted twice. The atoms must not move.
        Default none.
    anisotropy : float64 or numpy.ndarray, optional
        The energy K of an easy axis in eV per atom, -K (e . n)²; negative
        for an easy plane. (S,) float64, one for each ``type`` from 1 to S.
        Default 0.
    axis : numpy.ndarray, optional
        (3,) float64, the axis n of the anisotropy, any length, or (S, 3),
        one for each ``type``. Default (0, 0, 1).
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
        processor. ``mdapy.simulation.monte_carlo.spin_monte_carlo`` runs
        there. Default "cpu".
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
        Whether the exchange is that of shells or bonds, which give no forces.

    Raises
    ------
    InvalidParameter
        If the exchange is neither form, a number is not finite, d or the
        cutoff is not positive, the distances of the shells are not positive
        and different, bonds are given twice or differ from their reverse,
        there is not one axis or one for each K, an axis is zero, or ``landau`` is not two or three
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
        dmi: Any = None,
        anisotropy: Any = 0.0,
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
        if all(hasattr(exchange, name) for name in ("vectors", "couplings", "cell")):
            exchange = (exchange.vectors @ exchange.cell, 1e-3 * exchange.couplings)
        elif all(hasattr(exchange, name) for name in ("bonds", "shells", "sum_rule")):
            frame = exchange.bonds
            exchange = (
                frame.select("x", "y", "z").to_numpy(),
                1e-3 * frame["J"].to_numpy(),
                frame.select("first", "second").to_numpy() + 1,
            )
        # the bonds of the exchange, and those of the DMI
        self.__bonds: tuple | None = None
        self.__dmi = None if dmi is None else _bonds_of("dmi", dmi, False)
        self.__curve: tuple[float, float, float] | None = None
        self.__shells: tuple[np.ndarray, np.ndarray] | None = None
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
            self.__curve = (a, b, d)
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
            self.__shells = (distances, couplings)
        elif len(parts) in (2, 3) and parts[0].shape[1:] == (3,):
            self.__bonds = _bonds_of("exchange", parts, True)
        else:
            raise InvalidParameter(
                "exchange is (a, b, d) of the Bethe-Slater curve, (distances, "
                "couplings) of shells, (vectors, couplings[, types]) of bonds, an "
                f"Exchange or a PairExchange, not {exchange!r}"
            )
        k = np.asarray(anisotropy, dtype=float)
        if k.ndim > 1 or k.size == 0 or not np.isfinite(k).all():
            raise InvalidParameter(
                "anisotropy must be a finite number, in eV, or one for each type, "
                f"not {anisotropy!r}"
            )
        n = np.asarray(axis, dtype=float)
        if n.ndim not in (1, 2) or n.shape[-1] != 3 or not np.isfinite(n).all():
            raise InvalidParameter(
                f"axis must be three numbers, or three for each type: {axis!r}"
            )
        lengths = np.sqrt((n * n).sum(axis=-1, keepdims=True))
        if not (lengths > 0.0).all():
            raise InvalidParameter(f"axis must not be 0: {axis!r}")
        n = n / lengths
        # by type: (S,) and (S, 3)
        self.__typed = k.ndim == 1 or n.ndim == 2
        if self.__typed:
            count = len(k) if k.ndim == 1 else len(n)
            if n.ndim == 2 and len(n) != count:
                raise InvalidParameter(
                    f"anisotropy has {count} types and axis {len(n)}: one of each, or "
                    "one for all"
                )
            k, n = np.broadcast_to(k, count), np.broadcast_to(n, (count, 3))
        self.__anisotropy = k.copy() if self.__typed else float(k)
        self.__axis = np.ascontiguousarray(n)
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
                    # by type: those of each atom, as _terms_of_atoms gives them
                    0.0 if self.__typed else self.__anisotropy,
                    np.array([0.0, 0.0, 1.0]) if self.__typed else self.__axis,
                    MU_B * self.__field,
                    np.array(self.__landau),
                    self.__bonds is None,
                    self._of_atoms,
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
        return self.__curve is None or self.__dmi is not None

    @property
    def _bonded(self) -> bool:
        """Whether it has terms bond by bond, an exchange or a DMI, which hold
        for the atoms where they are."""
        return self.__bonds is not None or self.__dmi is not None

    @property
    def _of_atoms(self) -> bool:
        """Whether terms of each atom are more than the distances of its
        pairs tell: bonds, a DMI, or an anisotropy by type."""
        return self._bonded or self.__typed

    def _terms_of_atoms(self, terms: _Terms) -> dict[str, np.ndarray | None]:
        """Those terms, of the terms of a system, as the atoms on the GPU
        take them (Atoms.set_spin_terms): the anisotropy and the axis of each
        atom and, of bonds, the pairs that have one with what they add to the
        exchange by distance; None for no bonds."""
        n = len(terms.sizes)
        out: dict[str, np.ndarray | None] = {
            "anisotropy": np.ascontiguousarray(np.broadcast_to(terms.anisotropy, n)),
            "axes": np.ascontiguousarray(np.broadcast_to(terms.axis, (n, 3))),
        } | dict.fromkeys(("offsets", "neighbors", "couplings", "kinds", "table"))
        if not self._bonded:
            return out
        couplings = terms.couplings
        if self.__bonds is None:  # the GPU adds the exchange by distance
            couplings = np.zeros(len(terms.j))
        live = couplings != 0.0
        if terms.kinds is not None:
            live |= terms.table.any(axis=(1, 2))[terms.kinds]
            out["kinds"] = terms.kinds[live]
            out["table"] = np.ascontiguousarray(terms.table.reshape(-1, 9))
        before = np.concatenate([[0], np.cumsum(live)]).astype(np.int64)
        return out | {
            "offsets": before[terms.offsets],
            "neighbors": terms.j[live],
            "couplings": couplings[live],
        }

    @property
    def _leaves_energy_out(self) -> bool:
        """Whether the forces alone take less: there are none of bonds."""
        return self.__bonds is not None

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

    def __kinds(
        self, name: str, bonds: tuple, system: System, magnetic: np.ndarray, pairs: Any
    ) -> np.ndarray:
        """(P,) int32 the bond of each pair, -1 for none, from the offsets,
        neighbors and vectors of the pairs."""
        vectors, _, types = bonds
        kind = np.zeros(len(system), dtype=np.int32)
        if types.any():
            kind = self.__types(system, f"the bonds of {name}")
        kind = np.where(magnetic, kind, -1).astype(np.int32)
        found = _core.calculators.match_bonds(*pairs, kind, vectors, types, NEAR)
        # a bond that no pair has: another lattice constant or orientation
        seen = np.bincount(found[found >= 0], minlength=len(vectors)) > 0
        looked = np.einsum("ij,ij->i", vectors, vectors) <= (self.cutoff - NEAR) ** 2
        there = (types == 0) | np.isin(types, kind[magnetic])
        looked &= there.all(axis=1) & magnetic.any()
        missing = np.flatnonzero(looked & ~seen)
        if len(missing) and (all(system.box.pbc) or not seen.any()):
            v = ", ".join(f"{x:.3f}" for x in vectors[missing[0]])
            raise InvalidParameter(
                f"no pair of atoms has the bond ({v}) Å of {name}: the crystal must have "
                "the orientation and the lattice constant of the bonds"
            )
        return found

    @staticmethod
    def __types(system: System, what: str) -> np.ndarray:
        """(N,) int32 the type of each atom."""
        if "type" not in system.table.columns:
            raise MissingProperty(f"{what} by type need the type column")
        return np.asarray(system["type"], dtype=np.int32)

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
        pairs = (neighbors.offsets, j, vectors)
        kinds = table = None
        if self.__bonds is not None:
            found = self.__kinds("exchange", self.__bonds, system, sizes > 0, pairs)
            tensors = self.__bonds[1]
            means = np.trace(tensors, axis1=1, axis2=2) / 3.0
            couplings, slopes = np.append(means, 0.0)[found], np.zeros(r.shape)
            rest = tensors - means[:, None, None] * np.eye(3)
            if np.abs(rest).max() > 1e-12 * np.abs(tensors).max():
                kinds, table = found + 1, np.concatenate([np.zeros((1, 3, 3)), rest])
        else:
            couplings, slopes = self.__exchange(r)
        if self.__dmi is not None:
            found = self.__kinds("dmi", self.__dmi, system, sizes > 0, pairs) + 1
            more = np.concatenate([np.zeros((1, 3, 3)), self.__dmi[1]])
            if kinds is None:
                kinds, table = found, more
            else:
                # each bond of the one with each of the other
                table = (table[:, None] + more[None]).reshape(-1, 3, 3)
                kinds = kinds * np.int32(len(more)) + found
        if kinds is not None:
            kinds = np.where(both, kinds, 0).astype(np.int32)
        anisotropy, axis = self.__anisotropy, self.__axis
        if self.__typed:
            kind = self.__types(system, "the anisotropy")
            if kind.max(initial=1) > len(axis):
                raise InvalidParameter(
                    f"the anisotropy has {len(axis)} types, the system type {kind.max()}"
                )
            anisotropy, axis = anisotropy[kind - 1], axis[kind - 1]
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
            anisotropy,
            axis,
            self.__landau,
            kinds,
            table,
        )

    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: NeighborList | None = None,
    ) -> CalculatorResult:
        wanted = self._check_properties(properties)
        if (
            self._leaves_energy_out
            and WITHOUT_ENERGY in properties
            and MFORCES not in wanted
        ):
            return CalculatorResult(
                energy=math.nan,
                forces=np.zeros((len(system), 3)),
                virial=np.zeros((3, 3)) if "virial" in wanted else None,
                volume=system.box.volume,
            )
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
        elif self.__bonds is not None:
            exchange = f"{len(self.__bonds[0])} bonds"
        else:
            exchange = "a={!r}, b={!r}, d={!r}".format(*self.__curve)
        return (
            f"SpinHamiltonian({exchange}, cutoff={self.cutoff!r}, "
            f"offset={bool(self.__offset)!r}, "
            + ("" if self.__dmi is None else f"dmi={len(self.__dmi[0])} bonds, ")
            + f"anisotropy={np.asarray(self.__anisotropy).tolist()!r}, "
            f"axis={self.__axis.tolist()!r}, field={self.__field.tolist()!r}"
            + (f", landau={self.__landau!r}" if any(self.__landau) else "")
            + ("" if self.device == "cpu" else f", device={self.device!r}")
            + ")"
        )
