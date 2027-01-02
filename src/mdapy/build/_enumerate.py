# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Enumeration of ordered structures and of collinear magnetic orders."""

from collections.abc import Iterator, Mapping, Sequence
from functools import cached_property
from typing import NamedTuple

import numpy as np
import polars as pl

from mdapy._core import build as _native
from mdapy.analysis._symmetry import _dataset
from mdapy.build import _supercells as _sc
from mdapy.build._space_group import _spglib
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter

_VACANCY = "Va"
_TOLERANCE = 1e-5  # Å within which sites are images of each other
_MAX_ATOMS = 2000
_MAX_SPECIES = 36  # one digit of a name each
_LIMIT = 10_000_000  # structures of one superlattice
_BATCH = 2_000_000  # structures expected of the superlattices searched together
_DIGITS = np.array(list("0123456789abcdefghijklmnopqrstuvwxyz"))


def _reduced(vectors: np.ndarray) -> np.ndarray:
    """(3, 3) short vectors of the lattice of the rows."""
    with _spglib() as spglib:
        return np.asarray(spglib.niggli_reduce(vectors, eps=_TOLERANCE), dtype=float)


def _right_handed(vectors: np.ndarray) -> np.ndarray:
    return -vectors if np.linalg.det(vectors) < 0 else vectors


def _apart(frac: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Distances of fractional differences to the nearest lattice point."""
    return np.linalg.norm((frac - np.round(frac)) @ vectors, axis=-1)


class _Parent:
    """The primitive cell of a crystal whose sites differ by what they may
    hold, and the operations of its space group."""

    def __init__(self, system: System, allowed: list[tuple[int, ...]]):
        box = system.box
        kinds = sorted(set(allowed))
        kind = np.array([kinds.index(a) for a in allowed], dtype=np.int64)
        given = box.to_fractional(system["positions"])
        vectors = np.array(box.matrix, dtype=float)
        dataset = _dataset(system, _TOLERANCE, kind)
        identity = (np.asarray(dataset.rotations) == np.eye(3)).all(axis=(1, 2))
        shifts = np.asarray(dataset.translations)[identity]
        # the lattice of the cell and of the translations inside it
        order = len(shifts)
        integers = np.rint(shifts * order).astype(np.int64)
        basis = _sc.hermite(np.column_stack([order * np.eye(3, dtype=int), integers.T]))
        vectors = _reduced((basis / order).T @ vectors)
        inside = given @ box.matrix @ np.linalg.inv(vectors)
        chosen: list[int] = []
        for i in range(len(system)):
            if not chosen or _apart(inside[i] - inside[chosen], vectors).min() > 1e-3:
                chosen.append(i)
        self.origin = np.array(box.origin, dtype=float)
        self.vectors = vectors
        self.frac = inside[chosen] % 1.0
        self.allowed = [allowed[i] for i in chosen]
        self.kind = kind[chosen]
        cell = System(self.frac @ vectors, Box(vectors), types=(self.kind + 1).tolist())
        symmetry = _dataset(cell, _TOLERANCE, self.kind)
        self.operations = []
        for rotation, translation in zip(symmetry.rotations, symmetry.translations):
            rotation = np.asarray(rotation, dtype=np.int64)
            moved = self.frac @ rotation.T + translation
            apart = moved[:, None, :] - self.frac[None]
            sites = np.argmin(_apart(apart, vectors), axis=1)
            offsets = np.rint(apart[np.arange(len(sites)), sites]).astype(np.int64)
            self.operations.append((rotation, sites, offsets))
        self.rotations = list(
            {op[0].tobytes(): op[0] for op in self.operations}.values()
        )

    def __len__(self) -> int:
        return len(self.allowed)


class _Job(NamedTuple):
    """One superlattice to search, and how its labelings become structures."""

    lattice: np.ndarray  # (3, 3) the Hermite normal form searched
    cells: int  # parent cells of the structures
    vectors: np.ndarray  # (3, 3) the box of the structures
    source: np.ndarray  # (cells S,) the searched site that each site copies
    multiplicity: int  # the superlattices that this one stands for


class Enumeration:
    """Structures that no symmetry operation turns into each other, made one
    at a time: what ``ordered_structures`` and ``magnetic_orders`` return.

    Iterating gives the structures as System objects, in the order of the
    number of cells, the superlattice and the labels, the same in every run.
    ``len()`` and ``count`` give their number without making them, and an
    index or a slice gives some of them. Each system has in ``info``:
    ``name`` (str, the cells, the superlattice and the labels), ``cells``
    (int64, parent cells), ``supercell`` ((3, 3) int64, its box vectors in
    those of the primitive parent) and ``degeneracy`` (int64, the number of
    arrangements on the sites that it stands for).

    Attributes
    ----------
    species : tuple of str
        What a site can hold: element symbols and "Va", or for magnetic orders
        names such as "Fe up" and "Fe down".
    """

    def __init__(
        self,
        parent: _Parent,
        species: tuple[str, ...],
        exchanges: list[list[int]],
        *,
        cells: tuple[int, int] | None,
        supercell: np.ndarray | None,
        bounds: Mapping[int, tuple[float, float]],
        balanced: list[tuple[int, int]],
        moments: Mapping[str, float] | None,
    ):
        self.__parent = parent
        self.species = species
        self.__exchanges = exchanges
        self.__cells = cells
        self.__supercell = supercell
        self.__bounds = dict(bounds)
        self.__balanced = balanced
        self.__moments = moments
        self.__variable = np.array([len(a) > 1 for a in parent.allowed])

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name) or not name.startswith(("_Enumeration__", "species")):
            raise AttributeError("an Enumeration cannot be changed")
        super().__setattr__(name, value)

    def __repr__(self) -> str:
        where = (
            f"cells={self.__cells}"
            if self.__supercell is None
            else f"supercell={self.__supercell.tolist()}"
        )
        return f"Enumeration(species={self.species}, {where})"

    # the superlattices

    @cached_property
    def __jobs(self) -> list[_Job]:
        parent = self.__parent
        s = len(parent)
        jobs = []
        if self.__supercell is None:
            for n in range(self.__cells[0], self.__cells[1] + 1):
                for h, same in _sc.superlattices(n, parent.rotations):
                    vectors = _right_handed(_reduced(h.T @ parent.vectors))
                    source = np.arange(n * s)
                    jobs.append(_Job(h, n, vectors, source, len(same)))
            return jobs
        vectors = self.__supercell
        columns = np.rint(np.linalg.solve(parent.vectors.T, vectors.T)).astype(np.int64)
        whole = _sc.hermite(columns)
        n = int(np.prod(np.diag(whole)))
        t = _sc.translations(whole)
        vectors = _right_handed(vectors)
        for smaller in _sc.divisors(n):
            for h, same in _sc.superlattices(smaller, parent.rotations):
                inside = [m for m in same if _sc.contains(m, whole)]
                if not inside:
                    continue
                target = inside[0]
                operation = next(
                    op
                    for op in parent.operations
                    if np.array_equal(_sc.hermite(op[0] @ h), target)
                )
                back = np.argsort(_sc.images(h, target, operation))
                sites = _sc.number(target, t)[:, None] * s + np.arange(s)
                jobs.append(_Job(h, n, vectors, back[sites.ravel()], len(inside)))
        return jobs

    # the sites and the bounds of one superlattice

    def __sites(self, job: _Job) -> tuple[np.ndarray, int]:
        return _sc.group(job.lattice, self.__parent.operations, self.__variable)

    def __allowed(self, job: _Job) -> np.ndarray:
        """(N, K) which species each variable site may hold."""
        table = np.zeros((len(self.__parent), len(self.species)), dtype=np.uint8)
        for site, choices in enumerate(self.__parent.allowed):
            table[site, list(choices)] = 1
        n = int(np.prod(np.diag(job.lattice)))
        return np.tile(table[self.__variable], (n, 1))

    def __limits(self, job: _Job) -> tuple[list[int], list[int]] | None:
        """The fewest and most variable sites of each species, or None where
        no composition of this superlattice is within the bounds."""
        allowed = self.__allowed(job)
        size = len(allowed)
        lowest = [0] * len(self.species)
        highest = [size] * len(self.species)
        for k, (low, high) in self.__bounds.items():
            # a fraction such as 0.1 of 30 sites is 3, whatever the rounding
            lowest[k] = int(np.ceil(low * size - 1e-8))
            highest[k] = int(np.floor(high * size + 1e-8))
        for up, down in self.__balanced:
            sites = int(allowed[:, up].sum())
            if sites % 2:
                return None
            lowest[up] = lowest[down] = highest[up] = highest[down] = sites // 2
        if any(a > b for a, b in zip(lowest, highest)) or sum(lowest) > size:
            return None
        return lowest, highest

    def __empty(self, job: _Job, limits: tuple[list[int], list[int]]) -> bool:
        """Whether the arrangement without any atom is among those of a job."""
        if _VACANCY not in self.species or len(job.source) != len(self.__parent):
            return False
        void = self.species.index(_VACANCY)
        size = int(self.__variable.sum())
        return (
            all(void in choices for choices in self.__parent.allowed)
            and int(np.prod(np.diag(job.lattice))) == 1
            and limits[1][void] >= size
            and all(a == 0 for k, a in enumerate(limits[0]) if k != void)
        )

    # numbers

    @cached_property
    def __numbers(self) -> list[dict[tuple[int, ...], int]]:
        """For each superlattice, the number of structures by the count of each
        species on all its sites."""
        parent = self.__parent
        found = []
        for job in self.__jobs:
            limits = self.__limits(job)
            if limits is None:
                found.append({})
                continue
            permutations, n = self.__sites(job)
            counts = _sc.count(
                permutations, n, self.__allowed(job), *limits, self.__exchanges
            )
            if self.__empty(job, limits):
                void = self.species.index(_VACANCY)
                key = tuple(
                    permutations.shape[1] if k == void else 0
                    for k in range(len(self.species))
                )
                counts[key] -= 1
                if not counts[key]:
                    del counts[key]
            # with the sites that do not vary, and on the whole cell
            fixed = [0] * len(self.species)
            for choices in parent.allowed:
                if len(choices) == 1:
                    fixed[choices[0]] += 1
            times = job.cells // n
            whole: dict[tuple[int, ...], int] = {}
            for key, number in counts.items():
                total = [(c + f * n) * times for c, f in zip(key, fixed)]
                if self.__moments is not None:
                    total = self.__majority_up(np.array([total]))[0]
                whole[tuple(int(x) for x in total)] = number
            found.append(whole)
        return found

    @property
    def count(self) -> int:
        """The number of structures, int without bound."""
        return sum(sum(numbers.values()) for numbers in self.__numbers)

    def __len__(self) -> int:
        return self.count

    def table(self) -> pl.DataFrame:
        """The number of structures of each composition, without making them.

        Returns
        -------
        polars.DataFrame
            The columns ``cells`` (int64), one int64 per entry of ``species``
            with its number of sites in the structure, and ``count``.
        """
        rows: dict[tuple[int, ...], int] = {}
        for job, numbers in zip(self.__jobs, self.__numbers):
            for composition, number in numbers.items():
                key = (job.cells, *composition)
                rows[key] = rows.get(key, 0) + number
        keys = sorted(rows)
        schema = {name: pl.Int64 for name in ("cells", *self.species)}
        frame = pl.DataFrame(keys, schema=schema, orient="row")
        counts = [rows[k] for k in keys]
        wide = any(c >= 2**63 for c in counts)
        return frame.with_columns(
            pl.Series("count", counts, dtype=pl.Int128 if wide else pl.Int64)
        )

    # the structures

    def __majority_up(self, counts: np.ndarray, labels: np.ndarray | None = None):
        """Of an arrangement of moments and its reversal the one with more up
        at the first element where they differ: the counts (M, K) of species,
        and with them the labels (M, N)."""
        if len(self.__exchanges) > 1:
            swap = np.array(self.__exchanges[1])
            difference = counts[:, swap != np.arange(len(swap))]
            difference = difference[:, ::2] - difference[:, 1::2]
            first = np.argmax(difference != 0, axis=1)
            turn = difference[np.arange(len(counts)), first] < 0
            counts = np.where(turn[:, None], counts[:, swap], counts)
            if labels is not None:
                labels = np.where(turn[:, None], swap[labels], labels)
        return counts if labels is None else labels

    def __searched(self, jobs: Sequence[int]) -> Iterator[tuple]:
        """(job, names, labels (M, cells S), degeneracies (M,)) of the
        superlattices of these numbers, searched a few at a time."""
        parent = self.__parent
        exchanges = np.array(self.__exchanges, dtype=np.int32)
        batch: list[tuple] = []
        expected = 0.0
        for index, number in enumerate(jobs):
            job = self.__jobs[number]
            limits = self.__limits(job)
            if limits is not None:
                permutations, n = self.__sites(job)
                allowed = self.__allowed(job)
                choices = np.log(allowed.sum(axis=1).clip(1)).sum()
                bound = np.exp(min(choices, 100.0)) / len(permutations)
                expected += min(float(bound), float(_LIMIT))
                batch.append((job, permutations, n, allowed, limits))
            if not batch or (expected < _BATCH and index + 1 < len(jobs)):
                continue
            found = _native.enumerate_labelings(
                [
                    (p, n, a, np.array(low, np.int64), np.array(high, np.int64))
                    for _, p, n, a, (low, high) in batch
                ],
                exchanges,
                _LIMIT,
            )
            for (job, permutations, n, _, limits), result in zip(batch, found):
                labels, stabilizers, complete = result
                if not complete:
                    total = sum(
                        _sc.count(
                            permutations,
                            n,
                            self.__allowed(job),
                            *limits,
                            self.__exchanges,
                        ).values()
                    )
                    raise InvalidParameter(
                        f"a superlattice of {n} cells has {total} structures, more "
                        f"than the {_LIMIT} that are made of one: narrow the "
                        "concentrations or take fewer cells"
                    )
                full = np.empty((len(labels), n * len(parent)), dtype=np.int64)
                fixed = [c[0] if len(c) == 1 else -1 for c in parent.allowed]
                full[:] = np.tile(fixed, n)
                full[:, np.tile(self.__variable, n)] = labels
                full = full[:, job.source]
                keep = np.ones(len(full), dtype=bool)
                if _VACANCY in self.species:
                    keep = (full != self.species.index(_VACANCY)).any(axis=1)
                degeneracy = (
                    job.multiplicity * len(permutations) * len(exchanges)
                ) // stabilizers.astype(np.int64)
                if self.__moments is not None:
                    counts = np.stack(
                        [(full == k).sum(axis=1) for k in range(len(self.species))],
                        axis=1,
                    )
                    full = self.__majority_up(counts, full)
                h = job.lattice
                head = (
                    f"n{n}-h{h[0, 0]}.{h[1, 0]}.{h[1, 1]}.{h[2, 0]}.{h[2, 1]}."
                    f"{h[2, 2]}-"
                )
                names = [head + "".join(row) for row in _DIGITS[labels[keep]]]
                yield job, names, full[keep], degeneracy[keep]
            batch, expected = [], 0.0

    @cached_property
    def __kinds(self) -> tuple[list[str], np.ndarray]:
        """The element and the moment of each entry of species."""
        elements = [name.split()[0] for name in self.species]
        moments = np.zeros(len(self.species))
        if self.__moments is not None:
            for k, name in enumerate(self.species):
                if " " in name:
                    sign = 1.0 if name.endswith("up") else -1.0
                    moments[k] = sign * self.__moments[elements[k]]
        return elements, moments

    def __positions(self, job: _Job) -> np.ndarray:
        """(cells S, 3) the sites of the structures of a job, in its box."""
        parent = self.__parent
        if self.__supercell is None:
            lattice = job.lattice
        else:
            columns = np.linalg.solve(parent.vectors.T, self.__supercell.T)
            lattice = _sc.hermite(np.rint(columns).astype(np.int64))
        t = _sc.translations(lattice)
        cart = ((t[:, None, :] + parent.frac[None]) @ parent.vectors).reshape(-1, 3)
        frac = cart @ np.linalg.inv(job.vectors)
        return (frac - np.floor(frac + 1e-8)) @ job.vectors + parent.origin

    def __info(self, job: _Job) -> dict:
        matrix = job.vectors @ np.linalg.inv(self.__parent.vectors)
        return {"cells": job.cells, "supercell": np.rint(matrix).astype(np.int64)}

    def __systems(
        self, job: _Job, names: list[str], labels: np.ndarray, degeneracy: np.ndarray
    ) -> Iterator[System]:
        elements, moments = self.__kinds
        box = Box(job.vectors, origin=self.__parent.origin)
        positions = self.__positions(job)
        info = self.__info(job)
        symbols = np.array(elements, dtype=object)
        there = np.array([e != _VACANCY for e in elements])
        for name, row, number in zip(names, labels, degeneracy):
            atoms = there[row]
            system = System(
                positions[atoms],
                box,
                elements=symbols[row[atoms]].tolist(),
                info={**info, "name": name, "degeneracy": int(number)},
            )
            if self.__moments is not None:
                system = system.with_columns(magmoms=moments[row[atoms]])
            yield system

    def __iter__(self) -> Iterator[System]:
        for found in self.__searched(range(len(self.__jobs))):
            yield from self.__systems(*found)

    def __getitem__(self, index: int | slice) -> System | list[System]:
        total = self.count
        if isinstance(index, slice):
            wanted = range(total)[index]
        elif isinstance(index, int | np.integer) and not isinstance(index, bool):
            if not -total <= index < total:
                raise IndexError(f"there are {total} structures, not {index}")
            wanted = [int(index) % total]
        else:
            raise InvalidParameter(
                f"index must be an integer or a slice, not {index!r}"
            )
        # the superlattice and the place within it of each structure wanted
        starts = [0]
        for numbers in self.__numbers:
            starts.append(starts[-1] + sum(numbers.values()))
        places: dict[int, list[tuple[int, int]]] = {}
        for position, i in enumerate(wanted):
            job = int(np.searchsorted(np.array(starts, dtype=object), i, "right")) - 1
            places.setdefault(job, []).append((position, i - starts[job]))
        made: list = [None] * len(wanted)
        for number, chosen in sorted(places.items()):
            rows = [row for _, row in chosen]
            for job, names, labels, degeneracy in self.__searched([number]):
                systems = self.__systems(
                    job, [names[r] for r in rows], labels[rows], degeneracy[rows]
                )
                for (position, _), system in zip(chosen, systems):
                    made[position] = system
        return made if isinstance(index, slice) else made[0]

    def labels(self) -> Iterator[tuple[System, np.ndarray, np.ndarray]]:
        """The structures of each superlattice as arrays, for many of them.

        Returns
        -------
        iterator of (System, numpy.ndarray, numpy.ndarray)
            The sites of a superlattice (positions and box, with ``cells`` and
            ``supercell`` in ``info``), the (M, N) int64 index in ``species``
            of what each of its N sites holds in each of M structures, and the
            (M,) int64 degeneracies.
        """
        for job, _, labels, degeneracy in self.__searched(range(len(self.__jobs))):
            sites = System(
                self.__positions(job),
                Box(job.vectors, origin=self.__parent.origin),
                info=self.__info(job),
            )
            yield sites, labels, degeneracy


def _checked_parent(system: object) -> System:
    if not isinstance(system, System):
        raise InvalidParameter(f"the parent must be a System, not {type(system)}")
    if not system.box.pbc.all() or not 0 < len(system) <= _MAX_ATOMS:
        raise InvalidParameter(
            f"the parent needs 1 to {_MAX_ATOMS} atoms in a box periodic in every "
            "direction"
        )
    return system


def _whole(value: object) -> bool:
    return isinstance(value, int | np.integer) and not isinstance(value, bool)


def _extent(
    system: System, cells: object, supercell: object
) -> tuple[tuple[int, int] | None, np.ndarray | None]:
    """The range of cells, or the box vectors of the one cell asked for."""
    if (cells is None) == (supercell is None):
        raise InvalidParameter("give either cells or supercell")
    if cells is not None:
        pair = (1, cells) if _whole(cells) else cells
        if not (
            isinstance(pair, Sequence)
            and len(pair) == 2
            and all(_whole(x) for x in pair)
            and 1 <= pair[0] <= pair[1]
        ):
            raise InvalidParameter(
                f"cells must be a positive integer or (smallest, largest), not {cells!r}"
            )
        return (int(pair[0]), int(pair[1])), None
    matrix = np.asarray(supercell)
    if matrix.shape != (3, 3) or matrix.dtype.kind not in "iu":
        raise InvalidParameter("supercell must be a (3, 3) array of integers")
    if np.linalg.det(matrix) < 0.5:
        raise InvalidParameter("the determinant of supercell must be positive")
    return None, matrix.astype(np.int64) @ np.array(system.box.matrix, dtype=float)


def _names(given: object) -> tuple[str, ...]:
    """What a site may hold, checked."""
    names = tuple(given) if isinstance(given, Sequence) else ()
    if isinstance(given, str) or not names:
        raise InvalidParameter(
            f"species must be a list of element symbols, not {given!r}"
        )
    for name in names:
        if name != _VACANCY and name not in SYMBOLS[1:]:
            raise InvalidParameter(f"unknown element {name!r} in species")
    if len(set(names)) != len(names):
        raise InvalidParameter(f"species repeats an element: {list(names)}")
    return names


def ordered_structures(
    parent: System,
    species: Sequence[str] | Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    *,
    cells: int | tuple[int, int] | None = None,
    concentrations: Mapping[str, tuple[float, float]] | None = None,
    supercell: Sequence[Sequence[int]] | None = None,
) -> Enumeration:
    """All ways to put elements on the sites of a crystal, up to a size of the
    cell, that no symmetry operation of the crystal turns into each other.

    Parameters
    ----------
    parent : System
        The sites, a crystal periodic in every direction of at most 2000
        atoms. A larger cell of a crystal is reduced to its primitive cell, in
        which sites differ only by what they may hold.
    species : sequence of str, or mapping of str to sequence, or per atom
        The elements that the sites may hold, "Va" for a vacancy. One list
        means every site; a mapping names elements of the parent, whose sites
        may hold the elements listed, and other sites keep theirs; one list
        per atom of the parent gives each site its own.
    cells : int64 or (int64, int64), optional
        The largest number of primitive parent cells, or the smallest and the
        largest. Either cells or supercell is given.
    concentrations : mapping of str to (float64, float64), optional
        The smallest and largest fraction of an element among the sites that
        may hold more than one.
    supercell : (3, 3) int64, optional
        One cell, whose vectors are the rows of supercell times the box of
        the parent: all arrangements that repeat in it, those of a smaller
        cell included. Two that any symmetry operation of the parent turns
        into each other are one, even if the operation does not keep the cell.

    Returns
    -------
    Enumeration
        The structures, made one at a time, with their positions on the sites
        of the parent; vacancies are left out.

    Raises
    ------
    InvalidParameter
        If an argument does not fit, or no site may hold more than one
        element.
    """
    system = _checked_parent(parent)
    n = len(system)
    present = "element" in system.table.columns
    elements = system.table["element"].to_list() if present else [None] * n
    if isinstance(species, Mapping):
        if not present:
            raise InvalidParameter(
                "a mapping of species needs the element of each atom"
            )
        for name in species:
            if name not in elements:
                raise InvalidParameter(f"the parent has no element {name!r}")
        given = {name: _names(value) for name, value in species.items()}
        lists = [given.get(e, (e,)) for e in elements]
    elif (
        isinstance(species, Sequence)
        and len(species) > 0
        and all(isinstance(x, Sequence) and not isinstance(x, str) for x in species)
    ):
        if len(species) != n:
            raise InvalidParameter(
                f"species has {len(species)} lists for {n} atoms of the parent"
            )
        lists = [_names(x) for x in species]
    else:
        lists = [_names(species)] * n
    if not any(len(x) > 1 for x in lists):
        raise InvalidParameter("no site may hold more than one element")
    names = tuple(dict.fromkeys(name for x in lists for name in x))
    if len(names) > _MAX_SPECIES:
        raise InvalidParameter(f"at most {_MAX_SPECIES} species, not {len(names)}")
    allowed = [tuple(sorted(names.index(name) for name in x)) for x in lists]
    bounds = {}
    for name, pair in (concentrations or {}).items():
        if name not in {x for many in lists if len(many) > 1 for x in many}:
            raise InvalidParameter(f"{name!r} is not a species of a varying site")
        try:
            low, high = (float(x) for x in pair)
        except (TypeError, ValueError):
            low, high = 1.0, 0.0
        if not 0.0 <= low <= high <= 1.0:
            raise InvalidParameter(
                f"the concentration of {name} must be (min, max) within 0 to 1, "
                f"not {pair!r}"
            )
        bounds[names.index(name)] = (low, high)
    extent, vectors = _extent(system, cells, supercell)
    return Enumeration(
        _Parent(system, allowed),
        names,
        [list(range(len(names)))],
        cells=extent,
        supercell=vectors,
        bounds=bounds,
        balanced=[],
        moments=None,
    )


def magnetic_orders(
    system: System,
    moments: Mapping[str, float],
    *,
    cells: int | tuple[int, int] | None = None,
    supercell: Sequence[Sequence[int]] | None = None,
    zero_moment: bool = False,
) -> Enumeration:
    """All collinear orders of magnetic moments, up or down, on the atoms of
    some elements of a crystal, up to a size of the cell. Two orders are the
    same if a symmetry operation of the crystal, or the reversal of all
    moments, turns one into the other.

    Parameters
    ----------
    system : System
        The crystal, periodic in every direction, with elements; columns such
        as ``magmoms`` are ignored.
    moments : mapping of str to float64
        The magnetic elements and the size of their moments in μB, positive.
    cells : int64 or (int64, int64), optional
        The largest number of primitive cells of the crystal, or the smallest
        and the largest. Either cells or supercell is given.
    supercell : (3, 3) int64, optional
        One cell, whose vectors are the rows of supercell times the box: all
        orders that repeat in it, the ferromagnetic one included, each once
        under all symmetry operations, also those that do not keep the cell.
    zero_moment : bool, optional
        Only orders with as many moments up as down of each magnetic element.

    Returns
    -------
    Enumeration
        The structures, with the column ``magmoms``, (N,) float64 in μB, 0 on
        the other elements.

    Raises
    ------
    InvalidParameter
        If an argument does not fit.
    """
    system = _checked_parent(system)
    if "element" not in system.table.columns:
        raise InvalidParameter("magnetic orders need the element of each atom")
    elements = system.table["element"].to_list()
    if not isinstance(moments, Mapping) or not moments:
        raise InvalidParameter("moments must name at least one element")
    for name, value in moments.items():
        if name not in elements:
            raise InvalidParameter(f"the crystal has no element {name!r}")
        if not (
            isinstance(value, int | float | np.integer | np.floating)
            and not isinstance(value, bool)
            and 0 < value < np.inf
        ):
            raise InvalidParameter(f"the moment of {name} must be positive")
    if not isinstance(zero_moment, bool | np.bool_):
        raise InvalidParameter(f"zero_moment must be a bool, not {zero_moment!r}")
    names: list[str] = []
    of: dict[str, tuple[int, ...]] = {}
    swap: list[int] = []
    balanced = []
    for name in dict.fromkeys([*moments, *elements]):
        k = len(names)
        if name in moments:
            names += [f"{name} up", f"{name} down"]
            of[name] = (k, k + 1)
            swap += [k + 1, k]
            if zero_moment:
                balanced.append((k, k + 1))
        else:
            names.append(name)
            of[name] = (k,)
            swap.append(k)
    if len(names) > _MAX_SPECIES:
        raise InvalidParameter(f"at most {_MAX_SPECIES} species, not {len(names)}")
    extent, vectors = _extent(system, cells, supercell)
    return Enumeration(
        _Parent(system, [of[e] for e in elements]),
        tuple(names),
        [list(range(len(names))), swap],
        cells=extent,
        supercell=vectors,
        bounds={},
        balanced=balanced,
        moments={k: float(v) for k, v in moments.items()},
    )
