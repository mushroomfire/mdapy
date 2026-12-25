# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The space group of a crystal, found by spglib."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter


def _kinds(system: System) -> np.ndarray:
    """(N,) an integer for each kind of atom: by element, else by type."""
    table = system.table
    for name in ("element", "type"):
        if name in table.columns:
            column = table[name].cast(pl.String)
            return column.rank("dense").to_numpy().astype(np.int64)
    return np.zeros(len(system), dtype=np.int64)


# moments closer than this in Bohr magnetons, and masses in amu, are the same
_SAME = 1e-4


def _moments(system: System) -> np.ndarray | None:
    """(N,) or (N, 3) the magnetic moments of the column ``magmoms``, alike to
    ``_SAME``; None without moments."""
    if "magmoms" not in system.table.columns:
        return None
    moments = np.asarray(system["magmoms"], dtype=float)
    moments = np.round(moments / _SAME) + 0.0  # no negative zero
    return moments if moments.any() else None


def _with_moments(system: System, calculator: object) -> System:
    """The system with the moments that the calculator holds, such as
    ``DFT(magmoms=...)``, as its column ``magmoms``: numbers, or vectors where
    their direction counts. The system itself for a calculator without any."""
    for part in getattr(calculator, "calculators", (calculator,)):
        first = getattr(part, "_first_moments", None)
        moments = None if first is None else first(system)
        if moments is not None:
            return system.with_columns(magmoms=moments)
    return system


def _different(system: System, *more: np.ndarray | None) -> np.ndarray:
    """(N,) an integer for each kind of atom, as ``_kinds``, with those of
    different moments, and of different values of the arrays of more, apart."""
    n = len(system)
    values = [_kinds(system), _moments(system), *more]
    columns = np.column_stack([v.reshape(n, -1) for v in values if v is not None])
    return np.unique(columns, axis=0, return_inverse=True)[1].reshape(-1)


def _turnable(system: System) -> bool:
    """Whether a rotation of the crystal may keep its energy: moments that are
    vectors would have to turn with it, which leaves the energy the same only
    without a field, an axis or a handedness of the spins, so none is taken."""
    moments = _moments(system)
    return moments is None or moments.ndim == 1


@dataclass(frozen=True)
class _Operations:
    """The symmetry operations of a crystal in the units of its cell: atom
    i goes to atom ``atoms[k, i]`` of the cell moved by ``shifts[k, i]``."""

    rotations: np.ndarray  # (K, 3, 3) integer, on fractional columns
    translations: np.ndarray  # (K, 3) fractional
    cartesian: np.ndarray  # (K, 3, 3) on Cartesian columns
    atoms: np.ndarray  # (K, N)
    shifts: np.ndarray  # (K, N, 3) integer


def _dataset(system: System, tolerance: float, kinds: np.ndarray):
    """The symmetry dataset of spglib for a periodic crystal of atoms of kinds
    (N,)."""
    box = system.box
    cell = (box.matrix, box.to_fractional(system["positions"]), kinds)
    import spglib  # loaded when used, so importing MDAPY stays quick

    # it gives None or raises, as a setting of its own says, which phonopy changes
    try:
        dataset = spglib.get_symmetry_dataset(cell, symprec=tolerance)
    except spglib.SpglibError:
        dataset = None
    if dataset is None:
        raise InvalidParameter(
            f"spglib finds no symmetry of these atoms at a tolerance of {tolerance} Å: "
            "atoms may overlap"
        )
    return dataset


def _operations(
    system: System, tolerance: float, masses: np.ndarray | None = None
) -> _Operations:
    """The symmetry operations of a periodic crystal that keep the moments of
    the atoms, and masses (N,) if given, with the atom each takes each atom
    to; for cells of a few hundred atoms."""
    dataset = _dataset(system, tolerance, _different(system, _rounded(masses)))
    rotations = np.asarray(dataset.rotations, dtype=np.int64)
    translations = np.asarray(dataset.translations, dtype=float)
    if not _turnable(system):
        kept = (rotations == np.eye(3, dtype=np.int64)).all(axis=(1, 2))
        rotations, translations = rotations[kept], translations[kept]
    lattice = system.box.matrix.T  # vectors as columns
    cartesian = lattice @ rotations @ np.linalg.inv(lattice)
    fractional = system.box.to_fractional(system["positions"])
    n = len(system)
    atoms = np.zeros((len(rotations), n), dtype=np.int64)
    shifts = np.zeros((len(rotations), n, 3), dtype=np.int64)
    for k, (rotation, translation) in enumerate(zip(rotations, translations)):
        images = fractional @ rotation.T + translation
        apart = images[:, None, :] - fractional[None, :, :]  # (N, N, 3)
        off = np.linalg.norm((apart - np.round(apart)) @ lattice.T, axis=2)
        atoms[k] = np.argmin(off, axis=1)
        shifts[k] = np.round(apart[np.arange(n), atoms[k]]).astype(np.int64)
    return _Operations(rotations, translations, cartesian, atoms, shifts)


# atoms closer than this in Å are images of each other
_TOLERANCE = 1e-5


def _wanted(symmetry: bool | None) -> bool:
    """Whether to use symmetry: when asked for (True), or by default (None)."""
    return True if symmetry is None else bool(symmetry)


def _rounded(masses: np.ndarray | None) -> np.ndarray | None:
    return None if masses is None else np.round(np.asarray(masses) / _SAME)


def _symmetry(
    system: System, symmetry: bool | None, *, masses: np.ndarray | None = None
) -> _Operations | None:
    """The symmetry operations of a cell when ``_wanted``, or None: those that
    take each atom to one of the same moment, and of the same mass where the
    masses (N,), which the motion of the atoms depends on, are given."""
    return _operations(system, _TOLERANCE, masses) if _wanted(symmetry) else None


def _keeping(rotations: np.ndarray, *matrices: np.ndarray) -> np.ndarray:
    """(K,) whether each rotation, in the units of the cell, maps onto
    itself the lattice of each integer matrix, whose rows times the vectors
    of the cell are its vectors, such as a supercell."""
    keep = np.ones(len(rotations), dtype=bool)
    for matrix in matrices:
        vectors = np.asarray(matrix, dtype=float).T
        mapped = np.linalg.inv(vectors) @ rotations @ vectors
        keep &= (np.abs(mapped - np.round(mapped)) < 1e-8).all(axis=(1, 2))
    return keep


def _rotations(
    system: System,
    symmetry: bool | None,
    *matrices: np.ndarray,
    masses: np.ndarray | None = None,
) -> np.ndarray:
    """(K, 3, 3) the distinct rotations on Cartesian columns of the symmetry
    operations of a cell, as ``_symmetry`` takes them, that keep the lattices
    of the matrices; the identity alone without symmetry. The rotations alone, from
    the dataset: mapping the atoms, as ``_operations`` does, would take
    seconds for a cell of a few hundred atoms with its many translations."""
    if not _wanted(symmetry) or not _turnable(system):
        return np.eye(3)[None]
    dataset = _dataset(system, _TOLERANCE, _different(system, _rounded(masses)))
    rotations = np.asarray(dataset.rotations, dtype=np.int64)
    keep = np.flatnonzero(_keeping(rotations, *matrices))
    _, first = np.unique(rotations[keep], axis=0, return_index=True)
    lattice = system.box.matrix.T  # vectors as columns
    return (lattice @ rotations @ np.linalg.inv(lattice))[keep[np.sort(first)]]


# spglib searches the translations of a cell pair by pair: minutes for
# 100,000 atoms, where a unit cell takes milliseconds
_MAX_ATOMS = 2000


@dataclass(frozen=True)
class SpaceGroupResult(Result):
    """The space group of a crystal.

    Attributes
    ----------
    number : int32
        The number of the space group in the International Tables, 1 to 230.
    symbol : str
        Its Hermann–Mauguin symbol, such as "Fm-3m".
    rotations : numpy.ndarray
        (K, 3, 3) float64, the rotations of the K symmetry operations, acting on
        Cartesian column vectors.
    translations : numpy.ndarray
        (K, 3) float64, their translations in Å: operation k moves the point r to
        ``rotations[k] @ r + translations[k]``.
    equivalent : numpy.ndarray
        (N,) int64 the first atom that symmetry makes each atom equivalent
        to.
    """

    number: int
    symbol: str
    rotations: np.ndarray
    translations: np.ndarray
    equivalent: np.ndarray


class SpaceGroup:
    """The space group of a crystal, its symmetry operations and the atoms
    they make equivalent, found by spglib.

    Parameters
    ----------
    tolerance : float64, optional
        Distance in Å within which atoms count as images of each other.
        Default 1e-5.
    """

    def __init__(self, *, tolerance: float = 1e-5):
        if not tolerance > 0:
            raise InvalidParameter(f"tolerance must be positive, not {tolerance!r}")
        self.tolerance = float(tolerance)

    def compute(self, system: System) -> SpaceGroupResult:
        """The space group of a crystal.

        Parameters
        ----------
        system : System
            The cell of the crystal, periodic in every direction, of at most
            2000 atoms; atoms of different elements, or else of different
            types, are different; magnetic moments and masses do not count.

        Returns
        -------
        SpaceGroupResult
            The space group, its operations and the equivalent atoms.

        Raises
        ------
        InvalidParameter
            If the box is not periodic, or there are no atoms or more than
            2000.
        """
        if not system.box.pbc.all() or len(system) == 0:
            raise InvalidParameter(
                "the space group needs a box periodic in every direction with atoms"
            )
        if len(system) > _MAX_ATOMS:
            raise InvalidParameter(
                f"the space group is for cells of up to {_MAX_ATOMS} atoms, not "
                f"{len(system)}: give a unit cell of the crystal"
            )
        dataset = _dataset(system, self.tolerance, _kinds(system))
        lattice = system.box.matrix.T
        origin = system.box.origin
        rotations = lattice @ np.asarray(dataset.rotations) @ np.linalg.inv(lattice)
        translations = (
            np.asarray(dataset.translations) @ lattice.T
            + origin
            - np.einsum("kab,b->ka", rotations, origin)
        )
        return SpaceGroupResult(
            number=int(dataset.number),
            symbol=str(dataset.international),
            rotations=rotations,
            translations=translations,
            equivalent=np.asarray(dataset.equivalent_atoms, dtype=np.int64),
        )

    def __repr__(self) -> str:
        return f"SpaceGroup(tolerance={self.tolerance!r})"
