# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The barriers of the jumps of a vacancy on a lattice: a model of them, and its
fit to bands of a potential. The barrier of a jump is Q + dE / 2, dE the change of
the energy of pairs, and Q a number of the element that jumps and of the atoms near
the jump, the same for the jump back (vacancy.h)."""

import json
import math
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mdapy._core import calculators as _native
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators._base import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import num_threads
from mdapy.elements import SYMBOLS
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.simulation._log import _apart, _Log, _machine
from mdapy.simulation._minimize import minimize
from mdapy.simulation._neb import neb
from mdapy.simulation.monte_carlo._kmc import _count, _positive
from mdapy.simulation.monte_carlo._lattice_sites import (
    _CELLS,
    DEFAULT_SHELLS,
    LATTICES,
    SHELLS,
    Sites,
    sites_of,
    surroundings,
)
from mdapy.simulation.monte_carlo._swap import swap_monte_carlo
from mdapy.units import BOLTZMANN

_FORMAT = "MDAPY vacancy jumps 1"
_RIDGE = 0.3  # of the numbers of atoms, against those the jumps do not fix
_FOLDS = 5
# a band of few images first; a profile with a shallow minimum in the middle, as in
# bcc, keeps an image that climbs there from settling, and takes more of them
_IMAGES, _STEPS = (6, 15), (120, 1000)
_BAND_FORCE, _STATE_FORCE = 0.02, 0.005  # eV/Å
_SWAPS = 80  # an atom, before a jump is taken from an arrangement with its order


@dataclass(frozen=True)
class VacancyJumpFit(Result):
    """How a ``VacancyJumpModel`` was fitted.

    Attributes
    ----------
    error : float64
        Root mean square error of the barriers in eV, each of the jumps
        predicted by a model fitted without it (five parts, one left out in
        turn), forward and back together.
    spread : float64
        Standard deviation of the barriers of the bands in eV.
    unconverged : int64
        Jumps left out because their band did not converge.
    moved : int64
        Jumps left out because an atom left its site when a state was relaxed.
    bands : polars.DataFrame
        The jumps of the fit, one row each: ``element`` (str) of the atom that
        jumps, and ``barrier``, ``reverse`` and ``fitted`` (float64, eV), the
        barriers of the band forward and back and that forward of the model.
    """

    error: float
    spread: float
    unconverged: int
    moved: int
    bands: pl.DataFrame


def _elements_of(elements: Any) -> tuple[str, ...]:
    if isinstance(elements, str):
        elements = [elements]
    try:
        names = tuple(elements)
    except TypeError:
        names = ()
    if (
        not 1 <= len(names) <= 10
        or len(set(names)) != len(names)
        or not all(isinstance(e, str) and e in SYMBOLS[1:] for e in names)
    ):
        raise InvalidParameter(
            f"elements must be up to ten different symbols, not {elements!r}"
        )
    return names


def _shells_of(name: str, values: Any, lattice: str) -> np.ndarray:
    out = np.atleast_1d(np.asarray(values, dtype=float))
    least, most = SHELLS[lattice]
    if out.ndim != 1 or not least <= len(out) <= most or not np.isfinite(out).all():
        raise InvalidParameter(
            f"{name} must be energies in eV, one for each of {least} to {most} shells"
        )
    return out


def _kinds(lattice: str) -> int:
    """Of jumps: in hcp one in the plane and one out of it."""
    return 2 if lattice == "hcp" else 1


def _of_each(
    name: str, values: Any, elements: tuple[str, ...], kinds: int
) -> np.ndarray:
    """(M, kinds) float64, a number of each element for each kind of jump."""
    if not isinstance(values, Mapping) or set(values) != set(elements):
        raise InvalidParameter(f"{name} must give a number for each of {elements}")
    try:
        out = np.stack(
            [np.broadcast_to(np.array(values[e], float), kinds) for e in elements]
        )
    except (TypeError, ValueError):
        raise InvalidParameter(
            f"{name} must be a number for each element"
            + (", or two, in the plane and out of it" if kinds > 1 else "")
        ) from None
    if not np.isfinite(out).all():
        raise InvalidParameter(f"{name} must be finite numbers")
    return out


def _by_element(elements: tuple[str, ...], values: np.ndarray) -> dict[str, Any]:
    if values.shape[1] == 1:
        return dict(zip(elements, values[:, 0].tolist()))
    return {e: v.copy() for e, v in zip(elements, values)}


def _prefactors_of(
    prefactors: Any, elements: tuple[str, ...], kinds: int
) -> np.ndarray:
    if not isinstance(prefactors, Mapping):
        return np.full((len(elements), kinds), _positive("prefactors", prefactors))
    out = _of_each("prefactors", prefactors, elements, kinds)
    if not (out > 0).all():
        raise InvalidParameter("prefactors must be positive, in THz")
    return out


class VacancyJumpModel:
    """The barriers of the jumps of a vacancy on an fcc, bcc or hcp lattice, for
    ``vacancy_monte_carlo``, from given energies. ``fit_vacancy_jumps`` makes one
    from a potential.

    Parameters
    ----------
    lattice : {"fcc", "bcc", "hcp"}
        The lattice.
    elements : sequence of str
        The elements.
    pairs : mapping of (str, str) to array_like
        For every two elements, and each with itself, the energy in eV of a pair of
        their atoms in each shell of neighbors, (S,) float64, negative for a bond. S
        is from 1 to 5, in hcp from 2 to 6. There the shells are the neighbors that
        are alike by symmetry, at any c / a: 6 in the basal plane, 6 nearest out of
        it, 6 at 1.41 a, 2 along c, 6 in the plane at 1.73 a and 12 out of it (the
        distances are those of the ideal c / a).
    vacancy_pairs : mapping of str to array_like
        For every element the energy in eV of a pair of its atom and the vacancy in
        each shell, (S,) float64.
    saddles : mapping of str to float64 or array_like, optional
        For every element the energy in eV of its atom between two sites. In hcp one
        number, or two, (2,) float64, for a jump in the plane and one out of it. The
        barrier is this energy less that of all pairs of the atom and of the
        vacancy in the state before the jump, their own pair counted once.
    barriers : mapping of str to float64 or array_like, optional
        Instead of ``saddles``, for every element the barrier in eV of a jump that
        does not change the energy of the pairs, in hcp one or two as well.
    prefactors : float64 or mapping of str to float64 or array_like, optional
        The attempt frequency in THz, one or one for every element, in hcp one or two
        for each. Default 10.

    Attributes
    ----------
    lattice : str
        The lattice.
    elements : tuple of str
        The elements.
    shells : int32
        Number of shells of neighbors of the pairs.
    pairs : dict of (str, str) to numpy.ndarray
        The energies of the pairs in eV, (S,) float64. Only some differences
        matter: in a fitted model all pairs of its first element are zero.
    vacancy_pairs : dict of str to numpy.ndarray
        Those of the pairs with the vacancy.
    barriers : dict of str to float64 or numpy.ndarray
        For each element the barrier in eV of a jump that does not change the
        energy, in the first element; with ``saddles`` among no atoms at all. In hcp
        (2,) float64, for a jump in the plane and one out of it.
    prefactors : dict of str to float64 or numpy.ndarray
        The attempt frequencies in THz, in hcp (2,) float64.
    fit : VacancyJumpFit or None
        How it was fitted, None for given energies.

    Raises
    ------
    InvalidParameter
        For invalid numbers, or elements or pairs without one.
    """

    __slots__ = (
        "__local",
        "__pairs",
        "__prefactors",
        "__q",
        "__vacancy",
        "elements",
        "fit",
        "lattice",
        "shells",
    )

    def __init__(
        self,
        lattice: str,
        elements: Any,
        *,
        pairs: Mapping[tuple[str, str], Any],
        vacancy_pairs: Mapping[str, Any],
        saddles: Mapping[str, Any] | None = None,
        barriers: Mapping[str, Any] | None = None,
        prefactors: float | Mapping[str, Any] = 10.0,
    ):
        names = _elements_of(elements)
        if lattice not in LATTICES:
            raise InvalidParameter(f"lattice must be fcc, bcc or hcp, not {lattice!r}")
        if (saddles is None) == (barriers is None):
            raise InvalidParameter("give either saddles or barriers")
        m = len(names)
        needed = {frozenset((a, b)) for a in names for b in names}
        if not isinstance(pairs, Mapping) or sorted(
            map(sorted, map(frozenset, pairs))
        ) != sorted(map(sorted, needed)):
            raise InvalidParameter(
                f"pairs must give energies for each two of {names}, and each with itself"
            )
        if not isinstance(vacancy_pairs, Mapping) or set(vacancy_pairs) != set(names):
            raise InvalidParameter(
                f"vacancy_pairs must give energies for each of {names}"
            )
        rows = {
            k: _shells_of(f"the energies of {k}", v, lattice) for k, v in pairs.items()
        }
        bound = {
            k: _shells_of(f"the energies of {k} and the vacancy", v, lattice)
            for k, v in vacancy_pairs.items()
        }
        count = {len(v) for v in (*rows.values(), *bound.values())}
        if len(count) != 1:
            raise InvalidParameter("all pairs must have the same number of shells")
        shells = count.pop()
        table = np.zeros((shells, m, m))
        for (a, b), values in rows.items():
            i, j = names.index(a), names.index(b)
            table[:, i, j] = table[:, j, i] = values
        vacancy = np.column_stack([bound[e] for e in names])
        orbits, kinds = surroundings(lattice, shells).pairs, _kinds(lattice)
        local = np.zeros((len(orbits), m, m))
        if barriers is not None:
            q = _of_each("barriers", barriers, names, kinds)
        else:  # the mean of the bonds cut before the jump and before that back
            q = _of_each("saddles", saddles, names, kinds) - vacancy[:kinds].T
            cut = np.concatenate(
                [np.zeros((1, m, m)), -0.5 * (table + vacancy[:, None])]
            )
            for k, (a, b) in enumerate(orbits):
                local[k] = cut[a] + cut[b]
        self._fill(
            lattice,
            names,
            table,
            vacancy,
            q,
            local,
            _prefactors_of(prefactors, names, kinds),
        )

    def _fill(
        self,
        lattice: str,
        elements: tuple[str, ...],
        pairs: np.ndarray,
        vacancy: np.ndarray,
        q: np.ndarray,
        local: np.ndarray,
        prefactors: np.ndarray,
        fit: VacancyJumpFit | None = None,
    ) -> "VacancyJumpModel":
        """pairs: (S, M, M), vacancy: (S, M), q and prefactors: (M, kinds of jumps),
        local: (orbits, M, M)."""
        values = {
            "lattice": lattice,
            "elements": elements,
            "shells": len(pairs),
            "fit": fit,
            "_VacancyJumpModel__pairs": pairs,
            "_VacancyJumpModel__vacancy": vacancy,
            "_VacancyJumpModel__q": q,
            "_VacancyJumpModel__local": local,
            "_VacancyJumpModel__prefactors": prefactors,
        }
        for name, value in values.items():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
            object.__setattr__(self, name, value)
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("a VacancyJumpModel does not change")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("a VacancyJumpModel does not change")

    def __copy__(self) -> "VacancyJumpModel":
        return self

    def __deepcopy__(self, memo: dict) -> "VacancyJumpModel":
        return self

    def __reduce__(self) -> tuple:
        return (_from_state, (self._state(),))

    def __repr__(self) -> str:
        error = "" if self.fit is None else f", error {self.fit.error:.3f} eV"
        return (
            f"VacancyJumpModel({self.lattice}, {'-'.join(self.elements)}, "
            f"{self.shells} shells{error})"
        )

    @property
    def pairs(self) -> dict[tuple[str, str], np.ndarray]:
        e = self.elements
        return {
            (a, e[j]): self.__pairs[:, i, j].copy()
            for i, a in enumerate(e)
            for j in range(i, len(e))
        }

    @property
    def vacancy_pairs(self) -> dict[str, np.ndarray]:
        return {e: self.__vacancy[:, i].copy() for i, e in enumerate(self.elements)}

    @property
    def barriers(self) -> dict[str, Any]:
        return _by_element(self.elements, self.__q)

    @property
    def prefactors(self) -> dict[str, Any]:
        return _by_element(self.elements, self.__prefactors)

    def _energies(self) -> tuple[np.ndarray, np.ndarray]:
        """The energies of the pairs as the walk takes them, flat."""
        return self.__pairs.ravel(), self.__vacancy.ravel()

    def _walk(
        self,
        sites: Sites,
        occupants: np.ndarray,
        vacancy: int,
        *,
        temperature: float,
        host: int,
        seed: int = 0,
        first: int = 0,
        keep: bool = True,
        basins: bool = False,
    ) -> Any:
        """The walk of the vacancy at this site, occupants the element at each."""
        near = surroundings(self.lattice, self.shells)
        m, z = len(self.elements), near.jumps
        # those beyond the last shell, and the atom that jumps itself, count nothing
        local = np.concatenate([self.__local, np.zeros((1, m, m))])
        saddle = local[near.orbits].transpose(2, 0, 1, 3)  # (M, Z, S, M)
        steps = np.concatenate(
            [np.zeros((1, m, m)), 0.5 * (self.__pairs - self.__vacancy[:, None])]
        )
        half = steps[near.shells][None] - steps[near.others]
        half[np.arange(z), np.arange(z)] = 0.0
        try:
            return _native.VacancyWalk(
                box=sites.box.ravel(),
                offsets=near.offsets.ravel(),
                shells=near.shells,
                saddle=np.ascontiguousarray(saddle).ravel(),
                half=np.ascontiguousarray(half.transpose(2, 0, 1, 3)).ravel(),
                barriers=self.__q[:, near.kinds].ravel(),
                prefactors=1e12 * self.__prefactors[:, near.kinds].ravel(),
                alternate=sites.alternate,
                beta=1.0 / (BOLTZMANN * temperature),
                occupants=occupants,
                vacancy=vacancy,
                host=host,
                keep=keep,
                basins=basins,
                seed=seed,
                first=first,
            )
        except ValueError as error:
            raise InvalidParameter(str(error)) from None

    def _placed(self, system: System) -> tuple[Sites, np.ndarray, int]:
        """The sites of a system, the element at each, uint8, and the vacant one."""
        if "element" not in system.table.columns:
            raise MissingProperty("the system has no element column")
        names = np.asarray(system["element"]).astype(str)
        missing = sorted(set(names.tolist()) - set(self.elements))
        if missing:
            raise InvalidParameter(f"the model has {self.elements}, not {missing}")
        sites = sites_of(system, self.lattice)
        vacancy = sites.vacancy()
        occupants = np.zeros(sites.count, dtype=np.uint8)
        index = np.zeros(len(names), dtype=np.uint8)
        for k, e in enumerate(self.elements):
            index[names == e] = k
        occupants[sites.index(sites.places)] = index
        return sites, occupants, vacancy

    def barrier(self, system: System) -> pl.DataFrame:
        """The barriers of all jumps into the vacancy of a system.

        Parameters
        ----------
        system : System
            A crystal of the lattice with one vacant site and an ``element``
            column, periodic in all directions, relaxed or not.

        Returns
        -------
        polars.DataFrame
            One row for each neighbor of the vacancy: ``atom`` (int64, its index),
            ``element`` (str), ``barrier`` and ``reverse`` (float64, eV), of the
            jump and of the jump back.

        Raises
        ------
        InvalidParameter
            If the system is no such crystal, or too small.
        MissingProperty
            If it has no elements.
        """
        sites, occupants, vacancy = self._placed(system)
        walk = self._walk(sites, occupants, vacancy, temperature=300.0, host=0)
        forward, back = walk.barriers()
        atoms = np.full(sites.count, -1, dtype=np.int64)
        atoms[sites.index(sites.places)] = np.arange(len(system))
        near = surroundings(self.lattice, self.shells)
        places = near.places(sites.place(vacancy), sites.alternate)
        near = atoms[sites.index(places[: near.jumps])]
        return pl.DataFrame(
            {
                "atom": near,
                "element": np.asarray(system["element"]).astype(str)[near].tolist(),
                "barrier": forward,
                "reverse": back,
            }
        )

    def _state(self) -> dict[str, Any]:
        fit = None
        if self.fit is not None:
            fit = {
                k: getattr(self.fit, k)
                for k in ("error", "spread", "unconverged", "moved")
            }
            fit["bands"] = self.fit.bands.to_dict(as_series=False)
        return {
            "format": _FORMAT,
            "lattice": self.lattice,
            "elements": list(self.elements),
            "pairs": self.__pairs.tolist(),
            "vacancy": self.__vacancy.tolist(),
            "barriers": self.__q.tolist(),
            "surroundings": self.__local.tolist(),
            "prefactors": self.__prefactors.tolist(),
            "fit": fit,
        }

    def write(self, path: str | os.PathLike) -> None:
        """Writes the model to a file, a JSON text.

        Parameters
        ----------
        path : str or os.PathLike
            The file, overwritten.
        """
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(self._state(), stream)

    @classmethod
    def read(cls, path: str | os.PathLike) -> "VacancyJumpModel":
        """The model of a file that ``write`` made.

        Parameters
        ----------
        path : str or os.PathLike
            The file.

        Returns
        -------
        VacancyJumpModel
            The same numbers.

        Raises
        ------
        InvalidParameter
            If the file holds no such model.
        """
        try:
            with open(path, encoding="utf-8") as stream:
                state = json.load(stream)
        except (OSError, ValueError) as error:
            raise InvalidParameter(f"cannot read {os.fspath(path)}: {error}") from None
        if not isinstance(state, dict) or state.get("format") != _FORMAT:
            raise InvalidParameter(f"{os.fspath(path)} is no model of vacancy jumps")
        return _from_state(state)


def _from_state(state: dict[str, Any]) -> VacancyJumpModel:
    fit = state["fit"]
    if fit is not None:
        fit = VacancyJumpFit(**(fit | {"bands": pl.DataFrame(fit["bands"])}))
    numbers = (
        np.array(state[k], dtype=float)
        for k in ("pairs", "vacancy", "barriers", "surroundings", "prefactors")
    )
    return object.__new__(VacancyJumpModel)._fill(
        state["lattice"], tuple(state["elements"]), *numbers, fit
    )


class _Counts:
    """The numbers of atoms around jumps, and the least squares on them."""

    def __init__(self, lattice: str, shells: int, elements: int):
        self.near = surroundings(lattice, shells)
        self.elements, self.shells = elements, shells
        self.__kinds = _kinds(lattice)
        # the pairs that matter: of two elements but the first, and with the vacancy
        m = elements
        self.__free = [(a, b) for a in range(1, m) for b in range(a, m)]

    def of(self, element: int, direction: int, around: np.ndarray) -> tuple:
        """Two rows of a jump, around: (S,) the element at each site near it: what
        multiplies the numbers of Q, and those of the change of energy."""
        m, shells = self.elements, self.shells
        orbit = self.near.orbits[direction]
        kinds = self.__kinds
        saddle = np.zeros((m, kinds + len(self.near.pairs) * (m - 1)))
        saddle[element, self.near.kinds[direction]] = 1.0
        change = np.zeros((shells, m))
        for s, b in enumerate(around):
            if b == 0 or s == direction:
                continue
            if orbit[s] >= 0:
                saddle[element, kinds + orbit[s] * (m - 1) + b - 1] += 1
            if self.near.shells[s]:
                change[self.near.shells[s] - 1, b] += 1
            if self.near.others[direction, s]:
                change[self.near.others[direction, s] - 1, b] -= 1
        pairs = np.zeros((shells, len(self.__free) + m - 1))
        for k, (a, b) in enumerate(self.__free):
            if element == a:
                pairs[:, k] += change[:, b]
            elif element == b:
                pairs[:, k] += change[:, a]
        pairs[:, len(self.__free) :] = -change[:, 1:]
        return saddle.ravel(), pairs.ravel()

    def solve(
        self, rows: np.ndarray, values: np.ndarray, constants: bool
    ) -> np.ndarray:
        ridge = np.full(rows.shape[1], _RIDGE)
        if constants:  # the barrier of an element in the host is not held back
            ridge.reshape(self.elements, -1)[:, : self.__kinds] = 1e-9
        return np.linalg.solve(rows.T @ rows + np.diag(ridge), rows.T @ values)

    def model(
        self,
        lattice: str,
        elements: tuple[str, ...],
        q: np.ndarray,
        d: np.ndarray,
        prefactors: np.ndarray,
        fit: VacancyJumpFit,
    ) -> VacancyJumpModel:
        m, shells = self.elements, self.shells
        q = q.reshape(m, -1)
        local = np.zeros((len(self.near.pairs), m, m))
        kinds = self.__kinds
        local[:, :, 1:] = q[:, kinds:].reshape(m, -1, m - 1).transpose(1, 0, 2)
        d = d.reshape(shells, -1)
        pairs, vacancy = np.zeros((shells, m, m)), np.zeros((shells, m))
        for k, (a, b) in enumerate(self.__free):
            pairs[:, a, b] = pairs[:, b, a] = d[:, k]
        vacancy[:, 1:] = d[:, len(self.__free) :]
        return object.__new__(VacancyJumpModel)._fill(
            lattice,
            elements,
            pairs,
            vacancy,
            q[:, :kinds].copy(),
            local,
            prefactors,
            fit,
        )


def _floored(q: np.ndarray, change: np.ndarray) -> np.ndarray:
    return np.maximum(q, 0.5 * np.abs(change) + 0.02)  # kLeast of vacancy.h


def _fitted(
    lattice: str,
    elements: tuple[str, ...],
    shells: int,
    jumps: list[tuple],
    prefactors: np.ndarray,
    unconverged: int,
    moved: int,
) -> VacancyJumpModel:
    """jumps: (element, direction, around, barrier, reverse) of each."""
    counts = _Counts(lattice, shells, len(elements))
    saddle, pairs = map(np.array, zip(*(counts.of(*j[:3]) for j in jumps)))
    forward, back = np.array([j[3:] for j in jumps]).T
    middle, change = 0.5 * (forward + back), forward - back

    def solved(use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            counts.solve(saddle[use], middle[use], True),
            counts.solve(pairs[use], change[use], False),
        )

    part = np.random.default_rng(0).permutation(len(jumps)) % _FOLDS
    wrong = np.empty((2, len(jumps)))
    for k in range(_FOLDS):
        out = part == k
        q, d = solved(~out)
        predicted = pairs[out] @ d
        q = _floored(saddle[out] @ q, predicted)
        wrong[:, out] = (
            q + 0.5 * predicted - forward[out],
            q - 0.5 * predicted - back[out],
        )
    q, d = solved(np.ones(len(jumps), dtype=bool))
    predicted = pairs @ d
    fit = VacancyJumpFit(
        error=float(np.sqrt((wrong**2).mean())),
        spread=float(np.concatenate([forward, back]).std()),
        unconverged=unconverged,
        moved=moved,
        bands=pl.DataFrame(
            {
                "element": [elements[j[0]] for j in jumps],
                "barrier": forward,
                "reverse": back,
                "fitted": _floored(saddle @ q, predicted) + 0.5 * predicted,
            }
        ),
    )
    return counts.model(lattice, elements, q, d, prefactors, fit)


class _Bands:
    """Draws jumps of a vacancy in alloys and finds their barriers."""

    def __init__(
        self,
        calculator: Calculator,
        lattice: str,
        lengths: dict[str, float],
        elements: tuple[str, ...],
        shares: np.ndarray,
        shells: int,
        temperature: float,
        seed: int,
    ):
        self.__calculator = calculator
        self.__elements, self.__shares = elements, shares
        self.__temperature, self.__seed = temperature, seed
        self.near = surroundings(lattice, shells)
        # the smallest box in which no site near a jump is its own image, and not
        # smaller than what the relaxation around a vacancy needs
        repeat = np.array(
            {"fcc": (4, 4, 4), "bcc": (5, 5, 5), "hcp": (6, 6, 4)}[lattice]
        )
        while True:
            self.__crystal = build_crystal(
                lattice, **lengths, elements=elements[0], repeat=tuple(repeat.tolist())
            )
            self.__sites = sites_of(self.__crystal, lattice)
            index = self.__sites.index(
                np.concatenate([np.zeros((1, 3), int), self.near.offsets])
            )
            if len(np.unique(index)) == len(index):
                break
            repeat += 1
        self.__number = self.__sites.index(self.__sites.places)
        self.__nearest = np.linalg.norm(self.__sites.cell[0])
        self.swaps = hasattr(calculator, "_swap_chain")

    @property
    def atoms(self) -> int:
        return len(self.__crystal)

    def __arrangement(self, k: int, rng: np.random.Generator) -> System:
        """A crystal between the pure first element and twice the other elements, or
        at least a tenth of them; every second with the order of the temperature."""
        others = self.__shares[1:].sum()
        share = rng.random() * min(max(2.0 * others, 0.1), 1.0)
        weights = np.concatenate([[1 - share], share * self.__shares[1:] / others])
        n = len(self.__crystal)
        numbers = np.floor(weights[1:] * n + rng.random(len(weights) - 1)).astype(int)
        numbers = np.maximum(numbers, 1)  # one of each: every element can jump
        names = np.zeros(n, dtype=int)
        places = rng.permutation(n)[: numbers.sum()]
        names[places] = np.repeat(np.arange(1, len(weights)), numbers)[: len(places)]
        alloy = self.__crystal.with_columns(element=[self.__elements[i] for i in names])
        if k % 2 and self.swaps and len(np.unique(names)) > 1:
            return swap_monte_carlo(
                alloy,
                self.__calculator,
                temperature=self.__temperature,
                swaps=_SWAPS * n,
                seed=int(rng.integers(2**31)),
            ).system
        return alloy

    def __call__(self, k: int) -> tuple | str:
        """Jump k: (element, direction, around, barrier, reverse), or why not."""
        rng = np.random.default_rng([self.__seed, k])
        alloy = self.__arrangement(k, rng)
        names = np.asarray(alloy["element"]).astype(str)
        present = [e for e in self.__elements if (names == e).any()]
        element = present[int(rng.integers(len(present)))]
        j = int(rng.choice(np.flatnonzero(names == element)))
        d = int(rng.integers(self.near.jumps))
        sites = self.__sites
        atom_at = np.empty(sites.count, dtype=np.int64)
        atom_at[self.__number] = np.arange(len(names))
        step = self.near.offsets[d].astype(np.int64)  # to the atom from the vacancy
        if sites.alternate and (sites.places[j, 2] - step[2]) % 2:
            step = -step
        place = sites.places[j] - step
        around = atom_at[sites.index(self.near.places(place, sites.alternate))]
        v = int(atom_at[sites.index(place[None])[0]])
        before = add_vacancies(alloy, atoms=[v])
        positions = alloy["positions"].copy()
        move = sites.positions(np.stack([sites.places[j], place]))
        positions[j] += move[1] - move[0]
        after = before.with_columns(positions=np.delete(positions, v, axis=0))
        states = []
        for state in (before, after):
            relaxed = minimize(
                state, self.__calculator, max_force=_STATE_FORCE, max_steps=2000
            )
            if not relaxed.converged:
                return "unconverged"
            away = relaxed.system["positions"] - state["positions"]
            away = np.linalg.norm(state.box.minimum_image(away), axis=1).max()
            if away > 0.5 * self.__nearest:
                return "moved"
            states.append(relaxed.system)
        for images, steps in zip(_IMAGES, _STEPS):
            band = neb(
                *states,
                self.__calculator,
                images=images,
                max_force=_BAND_FORCE,
                max_steps=steps,
            )
            if band.converged:
                energies = band.energies
                around = [self.__elements.index(names[i]) for i in around]
                return (
                    self.__elements.index(element),
                    d,
                    np.array(around),
                    float(energies.max() - energies[0]),
                    float(energies.max() - energies[-1]),
                )
        return "unconverged"


def _lattice_of(alloy: System) -> tuple[str, dict[str, float]]:
    """The lattice of a crystal and its lattice parameters at this volume."""
    reasons = []
    for lattice in LATTICES:
        try:
            sites = sites_of(alloy, lattice)
        except InvalidParameter as error:
            reasons.append(str(error))
            continue
        if lattice == "hcp":
            a = np.linalg.norm(sites.cell[:2], axis=1).mean()
            c = alloy.box.volume / sites.count * 4 / (3**0.5 * a**2)
            return lattice, {"a": float(a), "c": float(c)}
        count = _CELLS[lattice][1]
        a = (count * alloy.box.volume / sites.count) ** (1 / 3)
        return lattice, {"a": float(a)}
    raise InvalidParameter(
        "alloy must be an fcc, bcc or hcp crystal, periodic in all directions, each "
        "atom near its site: " + "; ".join(dict.fromkeys(reasons))
    )


def fit_vacancy_jumps(
    alloy: System,
    calculator: Calculator,
    *,
    temperature: float,
    shells: int | None = None,
    jumps: int | None = None,
    prefactor: float | Mapping[str, Any] = 10.0,
    seed: int = 0,
    parallel: int = 1,
    log: Any = None,
) -> VacancyJumpModel:
    """A model of the barriers of the jumps of a vacancy in an alloy, fitted to
    barriers that a potential gives with nudged elastic bands.

    Parameters
    ----------
    alloy : System
        A crystal of the alloy, fcc, bcc or hcp, periodic in all directions, with an
        ``element`` column of two elements or more. Its elements, its composition, its
        volume and in hcp its c / a count, not the arrangement of its atoms or its
        size. The jumps are
        taken in small crystals at the same volume, whose compositions lie between the
        pure most frequent element and twice the part of the others, at least a tenth.
    calculator : Calculator
        The potential. With an EAM, NEP or MIRAP every second of the jumps is
        taken in a crystal with the order of ``temperature``, from
        ``swap_monte_carlo``; the others, and all of another calculator, in random
        alloys.
    temperature : float64
        The temperature in K of that order, near those of the runs to come.
    shells : int32, optional
        Shells of neighbors whose atoms count, 1 to 5, in hcp 2 to 6 of those that
        ``VacancyJumpModel`` lists. Default None, 3 in fcc and bcc and 6 in hcp.
    jumps : int64, optional
        Number of jumps. Default 300 for two elements and 300 more for every further
        one.
    prefactor : float64 or mapping of str to float64 or array_like, optional
        The attempt frequency in THz, one or one for every element, in hcp one or two
        for each, in the plane and out of it. Default 10.
    seed : int64, optional
        Seed of the draws, not negative. Default 0.
    parallel : int32, optional
        Jumps computed at the same time, each on one thread. Default 1, one after
        the other on all threads.
    log : str, os.PathLike or stream, optional
        Writes a row for every jump to this file, which it overwrites, or to this
        stream. Default None, writing none.

    Returns
    -------
    VacancyJumpModel
        The model, its first element the most frequent one, with its error in
        ``fit``.

    Raises
    ------
    InvalidParameter
        For invalid options, or an alloy that is not such a crystal.
    MissingProperty
        If the alloy has no elements.
    CalculationFailed
        If more than half of the jumps had to be left out.
    """
    temperature = _positive("temperature", temperature)
    if shells is not None:
        shells = _count("shells", shells, 1)
    seed = _count("seed", seed, 0)
    parallel = _count("parallel", parallel, 1)
    if "element" not in alloy.table.columns:
        raise MissingProperty("the alloy has no element column")
    numbers, count = np.unique(alloy["element"], return_counts=True)
    order = sorted(
        range(len(numbers)), key=lambda k: (-count[k], SYMBOLS.index(str(numbers[k])))
    )
    elements = _elements_of([str(numbers[k]) for k in order])
    if len(elements) < 2:
        raise InvalidParameter("a fit needs an alloy of two elements or more")
    shares = count[order] / count.sum()
    jumps = (
        300 * (len(elements) - 1)
        if jumps is None
        else _count("jumps", jumps, 2 * _FOLDS)
    )
    _apart(log, calculator)
    lattice, lengths = _lattice_of(alloy)
    least, most = SHELLS[lattice]
    shells = DEFAULT_SHELLS[lattice] if shells is None else shells
    if not least <= shells <= most:
        raise InvalidParameter(
            f"shells must be from {least} to {most} in {lattice}, not {shells}"
        )
    frequencies = _prefactors_of(prefactor, elements, _kinds(lattice))
    bands = _Bands(
        calculator, lattice, lengths, elements, shares, shells, temperature, seed
    )
    done, unconverged, moved = [], 0, 0
    writer = _Log(log)
    try:
        if writer.on:
            writer.title("barriers of the jumps of a vacancy")
            writer.comment(
                f"{lattice}, "
                + ", ".join(f"{k} {v:.4f} Å" for k, v in lengths.items())
                + ", "
                + ", ".join(f"{e} {100 * x:.3g} %" for e, x in zip(elements, shares)),
                f"potential: {calculator!r}",
                f"machine: {_machine()}",
                f"{jumps} jumps in crystals of {bands.atoms} sites, {shells} shells, "
                f"temperature {temperature!r} K, seed {seed}",
                "left out: 1 for a band that did not converge, 2 for an atom that left its site",
                "",
            )
            writer.columns(
                (
                    ("jump", "{:d}", 8),
                    ("number", "{:d}", 8),
                    ("barrier", "{:.4f}", 10),
                    ("reverse", "{:.4f}", 10),
                    ("left", "{:d}", 6),
                )
            )

        def noted(k: int, found: tuple | str) -> None:
            nonlocal unconverged, moved
            if isinstance(found, str):
                unconverged += found == "unconverged"
                moved += found == "moved"
                left = 1 if found == "unconverged" else 2
                writer.row(k + 1, 0, math.nan, math.nan, left)
                return
            done.append(found)
            z = SYMBOLS.index(elements[found[0]])
            writer.row(k + 1, z, *found[3:], 0)

        if parallel == 1:
            for k in range(jumps):
                noted(k, bands(k))
        else:
            with num_threads(1), ThreadPoolExecutor(parallel) as pool:
                for k, found in enumerate(pool.map(bands, range(jumps))):
                    noted(k, found)
        if len(done) < max(jumps // 2, 2 * _FOLDS):
            raise CalculationFailed(
                f"{unconverged} of {jumps} bands did not converge, and in {moved} an atom "
                "left its site: too few are left for a fit"
            )
        model = _fitted(
            lattice, elements, shells, done, frequencies, unconverged, moved
        )
        writer.comment(
            f"{model.fit.error:.4f} eV error, {model.fit.spread:.4f} eV spread, "
            f"{unconverged} did not converge, {moved} left a site"
        )
    finally:
        writer.close()
    return model
