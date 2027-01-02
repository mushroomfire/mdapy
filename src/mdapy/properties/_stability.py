# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Stability of phases of any number of elements at 0 K.

The energy of the lower convex hull at a composition is a small linear program,
solved by a simplex method, and the chemical potentials in which a phase is
stable are the polytope of its dual, enumerated by the double description
method. Both work with formation energies, so the size of the total energies
does not enter the tolerances."""

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from mdapy import elements as _elements
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter, MissingProperty

# eV per atom within which an entry is on the hull
_STABLE = 1e-8
# reduced costs, weights and steps of the simplex that count as zero
_COST = 1e-11
# eV within which a vertex of a region lies on a plane, as it is cut and when done
_ON = 1e-10
_TIGHT = 1e-9
# eV within which two vertices of a region are one
_SAME = 1e-7
# degenerate pivots after which the simplex takes the smallest index (Bland)
_STALLS = 20


def _lp(
    x: np.ndarray,
    f: np.ndarray,
    references: list[int],
    b: np.ndarray,
    skip: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Minimizes ``f @ w`` with ``x.T @ w = b`` and ``w >= 0`` from the basis of
    the pure elements: the basis, its weights and the chemical potentials."""
    basis = list(references)
    inverse = np.eye(len(b))
    weights = b.copy()
    stalls = 0
    while True:
        mu = inverse @ f[basis]
        reduced = f - x @ mu
        reduced[basis] = 0.0
        if skip is not None:
            reduced[skip] = 0.0
        negative = np.flatnonzero(reduced < -_COST)
        if not len(negative):
            return basis, weights, mu
        if stalls < _STALLS:
            entering = int(reduced.argmin())
        else:
            entering = int(negative[0])
        step = x[entering] @ inverse
        positive = np.flatnonzero(step > _COST)
        ratios = weights[positive] / step[positive]
        length = ratios.min()
        ties = positive[ratios <= length + _COST]
        leaving = int(min(ties, key=lambda k: basis[k]))
        stalls = stalls + 1 if length <= _COST else 0
        basis[leaving] = entering
        inverse = np.linalg.inv(x[basis])
        weights = np.maximum(b @ inverse, 0.0)


def _canonical(
    fractions: np.ndarray, formation: np.ndarray, names: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The order of the entries that does not depend on that of the input, the
    composition of each entry in this order, and the entry of lowest energy of
    each pure element."""
    _, group = np.unique(fractions, axis=0, return_inverse=True)
    group = group.ravel()
    order = np.lexsort((np.array(names), np.round(formation, 8), group))
    x = fractions[order]
    references = [int(np.flatnonzero(x[:, k] == 1.0)[0]) for k in range(x.shape[1])]
    return order, group[order], references


def _decomposed(
    names: list[str], basis: list[int], weights: np.ndarray
) -> dict[str, float]:
    found = {names[j]: float(w) for j, w in zip(basis, weights) if w > _COST}
    return dict(sorted(found.items()))


def _cut(a: np.ndarray, c: np.ndarray, low: np.ndarray) -> np.ndarray:
    """The vertices of ``low <= y <= 0`` and ``a @ y <= c`` by the double
    description method: the box is cut by one half-space at a time, and new
    vertices come on the edges between a kept and a removed one. Two vertices
    share an edge if no third one lies on all the planes that both lie on."""
    size = len(low)
    vertices = np.array(
        list(itertools.product(*[(value, 0.0) for value in low])), dtype=float
    )
    tight = np.zeros((len(vertices), 2 * size + len(a)), dtype=bool)
    tight[:, 0 : 2 * size : 2] = vertices == low
    tight[:, 1 : 2 * size : 2] = vertices == 0.0
    for h, (normal, limit) in enumerate(zip(a, c)):
        excess = vertices @ normal - limit
        removed = excess > _ON
        tight[np.abs(excess) <= _ON, 2 * size + h] = True
        if not removed.any():
            continue
        inner = np.flatnonzero(excess < -_ON)
        outer = np.flatnonzero(removed)
        counts = tight.astype(np.float32)
        first, second = np.nonzero(counts[inner] @ counts[outer].T >= size - 1)
        new, planes = [], []
        for i, j in zip(inner[first], outer[second]):
            common = tight[i] & tight[j]
            if (counts @ common.astype(np.float32) >= common.sum()).sum() > 2:
                continue
            part = excess[i] / (excess[i] - excess[j])
            new.append(vertices[i] + part * (vertices[j] - vertices[i]))
            common[2 * size + h] = True
            planes.append(common)
        vertices, tight = vertices[~removed], tight[~removed]
        if new:
            vertices = np.vstack([vertices, new])
            tight = np.vstack([tight, planes])
    return vertices


def _independent(rows: np.ndarray) -> list[int]:
    """The first rows that are linearly independent, as many as the columns."""
    basis: list[np.ndarray] = []
    chosen = []
    for k, row in enumerate(rows):
        rest = row.copy()
        for direction in basis:
            rest -= (rest @ direction) * direction
        length = float(np.linalg.norm(rest))
        if length > 1e-8:
            basis.append(rest / length)
            chosen.append(k)
            if len(chosen) == rows.shape[1]:
                break
    return chosen


@dataclass(frozen=True)
class StabilityRegion(Result):
    """The chemical potentials in which one phase is stable: a polytope, given
    by its vertices. At each vertex the phase coexists with the other phases
    named there.

    Attributes
    ----------
    phase : str
        The name given to ``PhaseStability.stability_region``.
    phases : tuple of str
        The stable entries of the composition of the phase.
    elements : tuple of str
        The elements, in alphabetical order.
    fractions : numpy.ndarray
        (n,) float64, the atom fraction of each element in the phase.
    vertices : numpy.ndarray
        (V, n) float64, the chemical potential of each element at each vertex in eV,
        on the scale of the energies of the entries.
    relative : numpy.ndarray
        (V, n) float64, the same minus the energy per atom of the pure element.
    coexisting : tuple of tuple of str
        The stable entries in equilibrium at each vertex.
    bounded : numpy.ndarray
        (V,) bool, False for a vertex where an element that the phase does not
        contain is at ``lowest``: its potential has no lower limit there.
    lowest : float64
        The relative potential in eV at which such elements are cut off.
    """

    phase: str
    phases: tuple[str, ...]
    elements: tuple[str, ...]
    fractions: np.ndarray
    vertices: np.ndarray
    relative: np.ndarray
    coexisting: tuple[tuple[str, ...], ...]
    bounded: np.ndarray
    lowest: float

    @property
    def chemical_potentials(self) -> tuple[dict[str, float], ...]:
        """One dict of element to chemical potential in eV for each vertex, such
        as ``defect_formation_energy`` accepts."""
        return tuple(dict(zip(self.elements, row.tolist())) for row in self.vertices)

    def rich(self, element: str) -> dict[str, float]:
        """The vertex at which the chemical potential of an element is highest,
        such as the Al-rich limit. Of several such vertices, the one where the
        other elements, in alphabetical order, have the highest potentials.

        Parameters
        ----------
        element : str
            One of ``elements``.

        Returns
        -------
        dict of str to float64
            The chemical potential in eV of each element.

        Raises
        ------
        InvalidParameter
            For an element that is not one of ``elements``.
        """
        if element not in self.elements:
            raise InvalidParameter(
                f"element must be one of {', '.join(self.elements)}, not {element!r}"
            )
        first = self.elements.index(element)
        left = np.arange(len(self.relative))
        for k in [first, *(k for k in range(len(self.elements)) if k != first)]:
            values = self.relative[left, k]
            left = left[values >= values.max() - _SAME]
        return self.chemical_potentials[int(left[0])]


@dataclass(frozen=True)
class PhaseStability(Result):
    """The stability of phases at 0 K from the lower convex hull of their
    formation energies. Energies are per atom, and the entries are in the order
    in which they were given.

    Attributes
    ----------
    elements : tuple of str
        The elements, in alphabetical order.
    names : tuple of str
        The names of the entries.
    fractions : numpy.ndarray
        (M, n) float64, the atom fraction of each element in each entry.
    energy : numpy.ndarray
        (M,) float64, the energy of each entry in eV per atom.
    references : numpy.ndarray
        (n,) float64, the lowest energy per atom of each pure element in eV.
    formation_energy : numpy.ndarray
        (M,) float64, the energy minus that of the pure elements in eV per atom.
    above_hull : numpy.ndarray
        (M,) float64, the formation energy minus that of the hull in eV per atom,
        0 for a stable entry.
    without_composition : numpy.ndarray
        (M,) float64, the formation energy minus that of the hull built without
        any entry of the same composition, in eV per atom: negative for a stable
        compound. The same as ``above_hull`` for pure elements and for a
        composition without a stable entry.
    stable : numpy.ndarray
        (M,) bool, whether the entry is on the hull.
    decompositions : tuple of dict of str to float64
        For each entry, the stable entries into which it decomposes and the
        fraction of the atoms that goes into each. A stable entry is itself.
    """

    elements: tuple[str, ...]
    names: tuple[str, ...]
    fractions: np.ndarray
    energy: np.ndarray
    references: np.ndarray
    formation_energy: np.ndarray
    above_hull: np.ndarray
    without_composition: np.ndarray
    stable: np.ndarray
    decompositions: tuple[dict[str, float], ...]

    def __index(self, name: str) -> int:
        if name not in self.names:
            raise InvalidParameter(f"there is no entry {name!r}")
        return self.names.index(name)

    def __at(
        self, composition: Mapping[str, float]
    ) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        """The decomposition at a composition, its fractions and the potentials."""
        counts = _counts(composition, "the composition")
        other = sorted(set(counts) - set(self.elements))
        if other:
            raise InvalidParameter(f"no entry contains {', '.join(other)}")
        b = np.array([counts.get(e, 0.0) for e in self.elements])
        b /= b.sum()
        order, _, references = _canonical(
            self.fractions, self.formation_energy, self.names
        )
        basis, weights, mu = _lp(
            self.fractions[order], self.formation_energy[order], references, b
        )
        names = [self.names[i] for i in order]
        return _decomposed(names, basis, weights), b, mu

    def decomposition(self, which: str | Mapping[str, float]) -> dict[str, float]:
        """The stable phases into which an entry or a composition decomposes.

        Parameters
        ----------
        which : str or mapping of str to float64
            The name of an entry, or the number or fraction of atoms of each
            element.

        Returns
        -------
        dict of str to float64
            The fraction of the atoms that goes into each stable entry.

        Raises
        ------
        InvalidParameter
            For an unknown name, or an invalid composition.
        """
        if isinstance(which, str):
            return dict(self.decompositions[self.__index(which)])
        return self.__at(which)[0]

    def hull_energy(self, composition: Mapping[str, float]) -> float:
        """The formation energy of the hull at a composition, that of the best
        mixture of phases.

        Parameters
        ----------
        composition : mapping of str to float64
            The number or fraction of atoms of each element.

        Returns
        -------
        float64
            The energy in eV per atom.

        Raises
        ------
        InvalidParameter
            For an invalid composition.
        """
        _, b, mu = self.__at(composition)
        return float(b @ mu)

    def table(self) -> pl.DataFrame:
        """A table with one row for each entry: ``name``, the atom fraction of
        each element under its symbol, ``formation_energy``, ``above_hull`` and
        ``without_composition`` in eV per atom, and ``decomposition`` as text."""
        columns: dict[str, object] = {"name": list(self.names)}
        for k, element in enumerate(self.elements):
            columns[element] = self.fractions[:, k]
        columns["formation_energy"] = self.formation_energy
        columns["above_hull"] = self.above_hull
        columns["without_composition"] = self.without_composition
        columns["decomposition"] = [
            " + ".join(f"{value:.4g} {name}" for name, value in parts.items())
            for parts in self.decompositions
        ]
        return pl.DataFrame(columns)

    def stability_region(self, name: str, *, lowest: float = -10.0) -> StabilityRegion:
        """The chemical potentials in which a stable phase is in equilibrium: no
        other phase has a negative grand potential there.

        Parameters
        ----------
        name : str
            A stable entry.
        lowest : float64, optional
            The potential in eV, relative to the pure element, at which an
            element that the phase does not contain is cut off, because it has no
            lower limit. Default -10.

        Returns
        -------
        StabilityRegion
            The vertices of the region and the phases that coexist at each.

        Raises
        ------
        InvalidParameter
            For an unknown name, an entry above the hull, or a ``lowest`` that
            is not negative or lies above the whole region.
        """
        index = self.__index(name)
        if not self.stable[index]:
            raise InvalidParameter(
                f"{name!r} is {self.above_hull[index]:.4g} eV/atom above the hull: "
                "it is stable at no chemical potentials"
            )
        lowest = float(lowest)
        if not (math.isfinite(lowest) and lowest < 0):
            raise InvalidParameter(f"lowest must be negative, not {lowest!r}")

        # one constraint for each composition with a stable entry
        order, group, references = _canonical(
            self.fractions, self.formation_energy, self.names
        )
        kept = order[self.stable[order]]
        of = group[self.stable[order]]
        _, first = np.unique(of, return_index=True)
        x = self.fractions[kept[first]]
        # the energies of the hull itself, so that a phase within the tolerance
        # of it leaves no empty region
        sorted_x = self.fractions[order]
        sorted_f = self.formation_energy[order]
        f = np.array([row @ _lp(sorted_x, sorted_f, references, row)[2] for row in x])
        entries = [sorted(self.names[i] for i in kept[of == g]) for g in of[first]]
        here = int(np.flatnonzero((x == self.fractions[index]).all(axis=1))[0])

        # on the plane of the phase, without the element it holds most of
        own, level = x[here], f[here]
        n = len(own)
        k = int(own.argmax())
        rest = [i for i in range(n) if i != k]
        others = np.arange(len(x)) != here
        ratio = x[others, k] / own[k]
        a = x[others][:, rest] - ratio[:, None] * own[rest]
        c = f[others] - ratio * level
        low = np.array([level / own[i] - 1 if own[i] > 0 else lowest for i in rest])
        y = _cut(a, c, low)
        found = np.empty((len(y), n))
        found[:, rest] = y
        found[:, k] = (level - y @ own[rest]) / own[k]

        absent = np.flatnonzero(own == 0)
        bounds = np.eye(n)[absent]
        vertices, coexisting, bounded = [], [], []
        for mu in found:
            if any(np.abs(mu - other).max() <= _SAME for other in vertices):
                continue
            tight = np.flatnonzero(np.abs(x @ mu - f) <= _TIGHT)
            cut = np.abs(mu[absent] - lowest) <= _SAME
            # solved again from the planes in one order, so that a vertex of two
            # phases comes out the same from both
            planes = np.vstack([x[tight], bounds[cut]])
            values = np.concatenate([f[tight], np.full(int(cut.sum()), lowest)])
            chosen = _independent(planes)
            vertices.append(np.linalg.solve(planes[chosen], values[chosen]) + 0.0)
            coexisting.append(
                tuple(sorted(itertools.chain.from_iterable(entries[i] for i in tight)))
            )
            bounded.append(not cut.any())
        if not vertices:
            raise InvalidParameter(f"lowest = {lowest:g} eV lies above the region")
        relative = np.array(vertices)
        by = np.lexsort(np.round(relative, 6).T[::-1])
        relative = relative[by]
        return StabilityRegion(
            phase=name,
            phases=tuple(entries[here]),
            elements=self.elements,
            fractions=own.copy(),
            vertices=relative + self.references,
            relative=relative,
            coexisting=tuple(coexisting[i] for i in by),
            bounded=np.array(bounded)[by],
            lowest=lowest,
        )


def _number(value: object, what: str) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise InvalidParameter(f"{what} needs numbers, not {value!r}") from None


def _counts(composition: object, what: str) -> dict[str, float]:
    """The atoms of each element of a composition, without those of none."""
    if not isinstance(composition, Mapping):
        raise InvalidParameter(f"{what} is a mapping from element to number of atoms")
    counts = {str(e): _number(v, what) for e, v in composition.items()}
    _elements.atomic_numbers(counts)
    if not all(math.isfinite(v) and v >= 0 for v in counts.values()):
        raise InvalidParameter(f"{what} needs finite numbers of atoms, none negative")
    counts = {e: v for e, v in counts.items() if v > 0}
    if not counts:
        raise InvalidParameter(f"{what} has no atoms")
    return counts


def _entry(name: str, value: object) -> tuple[dict[str, float], float]:
    """The atoms of each element and the total energy of an entry."""
    if isinstance(value, System):
        if "element" not in value.table.columns or value.info.get("energy") is None:
            raise MissingProperty(
                f"the system {name!r} needs an element column and info['energy']"
            )
        symbols, numbers = np.unique(
            value.table["element"].cast(str).to_numpy(), return_counts=True
        )
        composition = {str(e): int(k) for e, k in zip(symbols, numbers)}
        energy = value.info["energy"]
    elif isinstance(value, tuple | list) and len(value) == 2:
        composition, energy = value
    else:
        raise InvalidParameter(
            f"entry {name!r} is a System or a pair of a composition and its energy"
        )
    counts = _counts(composition, f"the composition of {name!r}")
    energy = _number(energy, f"the energy of {name!r}")
    if not math.isfinite(energy):
        raise InvalidParameter(f"the energy of {name!r} must be finite")
    return counts, energy


def phase_stability(
    entries: Mapping[str, System | tuple[Mapping[str, float], float]],
) -> PhaseStability:
    """Which phases of any number of elements are stable at 0 K, how far the
    others lie above the convex hull, and into what they decompose.

    All energies must come from the same method with the same settings.

    Parameters
    ----------
    entries : mapping of str to System or (mapping of str to float64, float64)
        For each name, a System with an ``element`` column and its total energy
        in eV as ``info["energy"]``, or a pair of the number of atoms of each
        element and the energy in eV of that many atoms. Every element needs at
        least one entry of the pure element.

    Returns
    -------
    PhaseStability
        The energies above the hull, the decompositions, and through
        ``stability_region`` the chemical potentials of each stable phase.

    Raises
    ------
    InvalidParameter
        For no entries, an invalid entry, composition or energy, or an element
        without an entry of the pure element.
    MissingProperty
        For a System without ``element`` or ``info["energy"]``.
    """
    if not entries:
        raise InvalidParameter("phase stability needs entries")
    names = tuple(str(name) for name in entries)
    parsed = [_entry(str(name), value) for name, value in entries.items()]
    elements = tuple(sorted(set().union(*(counts for counts, _ in parsed))))
    atoms = np.array([[counts.get(e, 0.0) for e in elements] for counts, _ in parsed])
    total = atoms.sum(axis=1)
    fractions = atoms / total[:, None]
    # compositions equal but for rounding are made equal
    _, first, group = np.unique(
        np.round(fractions, 9), axis=0, return_index=True, return_inverse=True
    )
    fractions = fractions[first[group.ravel()]]
    energy = np.array([value for _, value in parsed]) / total

    pure = fractions == 1.0
    missing = [e for k, e in enumerate(elements) if not pure[:, k].any()]
    if missing:
        raise InvalidParameter(
            f"no entry of pure {', '.join(missing)}: the hull needs the energy of "
            "each pure element"
        )
    references = np.array([energy[pure[:, k]].min() for k in range(len(elements))])
    formation = energy - fractions @ references
    formation[pure.any(axis=1)] = (energy - pure @ references)[pure.any(axis=1)]

    order, group, refs = _canonical(fractions, formation, names)
    x, f = fractions[order], formation[order]
    sorted_names = [names[i] for i in order]
    count, n = x.shape
    # a facet of the hull found once holds for every composition on it
    bases: list[list[int]] = []
    inverses = np.empty((0, n, n))
    potentials = np.empty((0, n))
    above = np.empty(count)
    parts: list[dict[str, float]] = []
    for i in range(count):
        weights = np.einsum("j,fjk->fk", x[i], inverses)
        on = np.flatnonzero((weights >= -_COST).all(axis=1))
        if len(on):
            basis, mu, share = bases[on[0]], potentials[on[0]], weights[on[0]]
        else:
            basis, share, mu = _lp(x, f, refs, x[i])
            bases.append(basis)
            inverses = np.concatenate([inverses, np.linalg.inv(x[basis])[None]])
            potentials = np.concatenate([potentials, mu[None]])
        above[i] = f[i] - x[i] @ mu
        if above[i] <= _STABLE:
            above[i] = 0.0
            parts.append({sorted_names[i]: 1.0})
        else:
            parts.append(_decomposed(sorted_names, basis, share))
    stable = above == 0.0

    without = above.copy()
    for g in np.unique(group[stable]):
        members = group == g
        here = x[members][0]
        if (here == 1.0).any():
            continue
        _, _, mu = _lp(x, f, refs, here, skip=members)
        without[members] = f[members] - here @ mu

    back = np.argsort(order)
    return PhaseStability(
        elements=elements,
        names=names,
        fractions=fractions,
        energy=energy,
        references=references,
        formation_energy=formation,
        above_hull=above[back],
        without_composition=without[back],
        stable=stable[back],
        decompositions=tuple(parts[i] for i in back),
    )
