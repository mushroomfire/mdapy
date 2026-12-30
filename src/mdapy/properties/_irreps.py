# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The irreducible representations of the phonons at a wave vector: how the
modes of one frequency turn into each other under the symmetry operations of
the crystal that keep the wave vector."""

from dataclasses import dataclass

import numpy as np

from mdapy import units
from mdapy.analysis._symmetry import (
    _TOLERANCE,
    _dataset,
    _different,
    _operations,
    _rounded,
)
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter

# the frequency in THz of an eigenvalue of 1 eV/(Å² amu) of a dynamical matrix
_THZ = 1 / (2 * np.pi * np.sqrt(units.AMU_A2_PER_PS2_TO_EV))
# a rotation by 2π/n: the order n of a proper rotation by its trace
_ORDER = {3: 1, -1: 2, 0: 3, 1: 4, 2: 6}


@dataclass(frozen=True)
class PhononIrreps(Result):
    """The irreducible representations of the phonons at a wave vector, those
    of its little group, the G symmetry operations of the crystal that keep it.

    Attributes
    ----------
    q : numpy.ndarray
        (3,) float64 the wave vector in units of the reciprocal lattice vectors
        of the cell.
    point_group : str
        The Hermann–Mauguin symbol of the rotations of the little group, such
        as "m-3m".
    rotations : numpy.ndarray
        (G, 3, 3) float64 the rotations of the little group, acting on
        Cartesian column vectors.
    translations : numpy.ndarray
        (G, 3) float64 their translations in Å: operation g moves the point r
        to ``rotations[g] @ r + translations[g]``.
    frequencies : numpy.ndarray
        (I,) float64 the frequency in THz of the modes of each representation,
        ascending; imaginary ones as negative.
    dimensions : numpy.ndarray
        (I,) int64 the number of modes of each.
    first : numpy.ndarray
        (I,) int64 the first of these modes in the order of
        ``Phonons.frequencies``; the others follow it.
    characters : numpy.ndarray
        (I, G) complex128 the character of each representation for each
        operation, with the phases of the translations.
    labels : tuple of str or None
        The Mulliken label of each representation at Γ, such as "T1u"; None at
        other wave vectors.
    infrared, raman : numpy.ndarray or None
        (I,) bool whether symmetry lets infrared light excite the modes of
        each representation, and whether it lets light scatter from them, at
        Γ; False for the translations of the crystal. None at other wave
        vectors.
    """

    q: np.ndarray
    point_group: str
    rotations: np.ndarray
    translations: np.ndarray
    frequencies: np.ndarray
    dimensions: np.ndarray
    first: np.ndarray
    characters: np.ndarray
    labels: tuple[str, ...] | None
    infrared: np.ndarray | None
    raman: np.ndarray | None


def _axis(proper: np.ndarray) -> tuple[int, ...]:
    """The axis of a proper rotation of integers, in lowest terms, the first
    nonzero index positive; zeros for the identity."""
    order = _ORDER[int(np.trace(proper))]
    if order == 1:
        return (0, 0, 0)
    # the sum of the powers projects on the axis
    total = sum(np.linalg.matrix_power(proper, k) for k in range(order))
    column = total[:, np.abs(total).sum(axis=0).argmax()]
    column = column // np.gcd.reduce(column)
    return tuple(int(x) for x in column * np.sign(column[np.flatnonzero(column)[0]]))


class _Labels:
    """The Mulliken labels of the representations of a point group with real
    characters, its rotations (G, 3, 3) integers in the axes of the standard
    setting of the International Tables: A and B for one mode, by the sign
    under the main axis, E for two, T for three; g and u by the inversion;
    1 and 2, or B1 to B3, by the axes across the main one, or by the mirrors
    that hold it; ' and '' by the mirror across it."""

    def __init__(self, rotations: np.ndarray):
        # each operation: whether it turns, the order of its rotation, the axis
        kinds = []
        for w in rotations:
            sign = round(np.linalg.det(w))
            kinds.append((sign, _ORDER[int(np.trace(sign * w))], _axis(sign * w)))
        self.kinds = kinds
        self.cubic = sum(k[:2] == (1, 3) for k in kinds) == 8
        self.hexagonal = any(order in (3, 6) for _, order, _ in kinds)
        # the main axis: the first of these that the group holds
        self.main = next(
            (
                g
                for kind in ((1, 6), (1, 4), (-1, 4), (1, 3), (1, 2))
                for g, k in enumerate(kinds)
                if k[:2] == kind
            ),
            None,
        )
        axis = None if self.main is None else kinds[self.main][2]
        self.inversion = self.__find(-1, lambda order, _: order == 1)
        self.across = self.__find(
            -1, lambda order, a: order == 2 and (axis is None or a == axis)
        )
        # the two-fold axes across the main one, else the mirrors that hold it
        self.second = [
            g for g, k in enumerate(kinds) if k[:2] == (1, 2) and k[2] != axis
        ] or [g for g, k in enumerate(kinds) if k[:2] == (-1, 2) and k[2] != axis]

    def __find(self, sign: int, wanted) -> int | None:
        for g, (s, order, axis) in enumerate(self.kinds):
            if s == sign and wanted(order, axis):
                return g
        return None

    def __along_a(self, axis: tuple[int, ...]) -> bool:
        """Whether an axis is one of the vectors a of the cell across c."""
        return axis in ((1, 0, 0), (0, 1, 0)) or self.hexagonal and axis == (1, 1, 0)

    def __one_or_two(self, letter: str, characters: np.ndarray) -> str:
        kinds = self.kinds
        if not self.second:
            return ""
        two_fold = kinds[self.main][:2] == (1, 2)
        if two_fold and kinds[self.second[0]][0] == 1:
            # three two-fold axes: named by the one that keeps the sign
            if letter == "A":
                return ""
            named = {(0, 0, 1): "1", (0, 1, 0): "2", (1, 0, 0): "3"}
            axes = [self.main, *self.second]
            kept = next(g for g in axes if characters[g] > 0)
            return named[kinds[kept][2]]

        # of two classes the axes along a, and the mirrors across a; of the
        # mirrors of mm2 the one across b, x-z
        def first(axis: tuple[int, ...]) -> bool:
            return axis == (0, 1, 0) if two_fold else self.__along_a(axis)

        decides = next((g for g in self.second if first(kinds[g][2])), self.second[0])
        return "1" if characters[decides] > 0 else "2"

    def label(self, characters: np.ndarray) -> str:
        """The label of the representation of characters (G,)."""
        dimension = round(characters[[k[:2] == (1, 1) for k in self.kinds]][0])
        number = ""
        if self.cubic:
            letter = {1: "A", 2: "E", 3: "T"}[dimension]
            four = next((g for g, k in enumerate(self.kinds) if k[1] == 4), None)
            if letter != "E" and four is not None:
                # of a proper four-fold rotation where there is one
                proper = [g for g, k in enumerate(self.kinds) if k[:2] == (1, 4)]
                number = "1" if characters[(proper or [four])[0]] > 0 else "2"
        elif dimension == 2:
            letter = "E"
            if self.kinds[self.main][:2] == (1, 6):
                number = "1" if characters[self.main] > 0 else "2"
        else:
            letter = "A"
            if self.main is not None:
                axes = [self.main]
                if self.kinds[self.main][:2] == (1, 2):  # all three alike
                    axes += [g for g in self.second if self.kinds[g][0] == 1]
                letter = "A" if min(characters[axes]) > 0 else "B"
                number = self.__one_or_two(letter, characters)
        if self.inversion is not None:
            parity = "g" if characters[self.inversion] > 0 else "u"
        elif self.across is not None and not self.cubic:
            parity = "'" if characters[self.across] > 0 else "''"
        else:
            parity = ""
        return letter + number + parity


def _split(matrices: np.ndarray, real: bool) -> list[np.ndarray]:
    """The irreducible parts of a representation of unitary matrices (G, d, d):
    a basis (d, m) of each, from the eigenspaces of a random Hermitian matrix
    averaged over the group. With real matrices, those over real numbers."""
    d = matrices.shape[1]
    if d == 1:
        return [np.eye(1)]
    rng = np.random.default_rng(0)
    a = rng.normal(size=(d, d)) + (0 if real else 1j * rng.normal(size=(d, d)))
    a = a + a.conj().T
    mean = (matrices.conj().transpose(0, 2, 1) @ a @ matrices).mean(axis=0)
    values, vectors = np.linalg.eigh(mean)
    apart = np.flatnonzero(np.diff(values) > 1e-6 * np.abs(a).max()) + 1
    return np.split(vectors, apart, axis=1)


def _irreps(
    cell: System,
    q: np.ndarray,
    dynamical: np.ndarray,
    masses: np.ndarray,
    scale: float,
) -> PhononIrreps:
    """The representations of the modes of the dynamical matrix (3n, 3n) of a
    periodic cell at the wave vector q (3,), zero for Γ. Scale is the size of
    the eigenvalues of the crystal, at any wave vector."""
    import spglib  # loaded when used, so importing MDAPY stays quick

    operations = _operations(cell, _TOLERANCE, masses)
    same = (operations.rotations == np.eye(3, dtype=np.int64)).all(axis=(1, 2))
    if same.sum() > 1:
        raise InvalidParameter(
            "irreducible representations need the primitive cell of the crystal: "
            "see primitive_cell"
        )
    # q is a row of indices: a rotation takes it to q times its inverse
    turned = q @ operations.rotations - q
    kept = np.flatnonzero((np.abs(turned - np.round(turned)) < 1e-5).all(axis=1))
    rotations = operations.rotations[kept]
    fractional = cell.box.to_fractional(cell["positions"])
    n = len(cell)
    # each operation on the polarization vectors, whose phases are those of
    # the places of the atoms: atom a at r goes to the place of atom b at r'
    matrices = np.zeros((len(kept), 3 * n, 3 * n), dtype=complex)
    for g, k in enumerate(kept):
        images = fractional @ rotations[g].T + operations.translations[k]
        phases = np.exp(2j * np.pi * (fractional - images) @ q)
        for a, b in enumerate(operations.atoms[k]):
            matrices[g, 3 * b : 3 * b + 3, 3 * a : 3 * a + 3] = (
                phases[a] * operations.cartesian[k]
            )
    gamma = not q.any()
    if gamma:
        matrices, dynamical = matrices.real, dynamical.real
    # the finite differences break the symmetry a little
    dynamical = np.mean([m @ dynamical @ m.conj().T for m in matrices], axis=0)
    values, vectors = np.linalg.eigh(dynamical)
    # not of the largest one here: at Γ a crystal of one atom has only zeros
    apart = np.flatnonzero(np.diff(values) > 1e-9 * scale) + 1
    if gamma:
        setting = _dataset(cell, _TOLERANCE, _different(cell, _rounded(masses)))
        to_standard = np.asarray(setting.transformation_matrix)
        standard = to_standard @ rotations @ np.linalg.inv(to_standard)
        names = _Labels(np.round(standard).astype(int))
        moving = np.sqrt(np.repeat(masses, 3) / masses.sum())
        shifts = moving[:, None] * np.tile(np.eye(3), (n, 1))
    rows = []
    for modes in np.split(np.arange(3 * n), apart):
        basis = vectors[:, modes]
        within = basis.conj().T @ matrices @ basis
        found = []
        for part in _split(within, gamma):
            characters = np.einsum("ia,gij,ja->g", part.conj(), within, part)
            label, translation = "", False
            if gamma:
                label = names.label(characters)
                over = np.abs(shifts.T @ basis @ part) ** 2
                translation = over.sum() > 0.5 * part.shape[1]
            found.append((part.shape[1], label, characters, translation))
        found.sort(key=lambda row: row[:2])
        frequency = values[modes].mean()
        frequency = np.sign(frequency) * np.sqrt(abs(frequency)) * _THZ
        rows += [(frequency, *row) for row in found]
    dimensions = np.array([row[1] for row in rows], dtype=np.int64)
    characters = np.array([row[3] for row in rows], dtype=complex)
    cartesian = operations.cartesian[kept]
    infrared = raman = None
    if gamma:
        vector = np.trace(cartesian, axis1=1, axis2=2)
        squares = np.trace(cartesian @ cartesian, axis1=1, axis2=2)
        fixed = np.array([row[4] for row in rows], dtype=bool)
        shared = characters.real @ np.stack([vector, (vector**2 + squares) / 2], 1)
        infrared, raman = ((shared / len(kept) > 0.5) & ~fixed[:, None]).T
    origin = cell.box.origin
    symbol = spglib.get_pointgroup(rotations)
    return PhononIrreps(
        q=np.array(q),
        point_group=symbol[0].strip(),
        rotations=cartesian,
        translations=operations.translations[kept] @ cell.box.matrix
        + origin
        - cartesian @ origin,
        frequencies=np.array([row[0] for row in rows]),
        dimensions=dimensions,
        first=np.cumsum(dimensions) - dimensions,
        characters=characters,
        labels=tuple(row[2] for row in rows) if gamma else None,
        infrared=infrared,
        raman=raman,
    )
