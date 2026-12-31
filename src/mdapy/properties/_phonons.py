# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Harmonic phonons from the forces on displaced atoms."""

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy import units
from mdapy._core import neighbor as _search
from mdapy.analysis._symmetry import (
    _different,
    _keeping,
    _Operations,
    _rotations,
    _symmetry,
    _with_moments,
)
from mdapy.calculators._base import Calculator
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import get_num_threads
from mdapy.elements import atomic_masses
from mdapy.errors import FileFormatError, InvalidParameter
from mdapy.neighbor import NeighborList
from mdapy.properties import _paths
from mdapy.properties._gaussian import _expanded, _Gaussian
from mdapy.properties._irreps import PhononIrreps, _irreps
from mdapy.properties._mode_parts import ModeParts, _parts
from mdapy.properties._sheets import _in_periodic_box, _is_sheet
from mdapy.properties._unfolding import (
    UnfoldedPhonons,
    _elements,
    _shared,
    _sites,
    _supercell_of,
    _weights,
)

# the frequency in THz of an eigenvalue of 1 eV/(Å² amu) of a dynamical matrix
_THZ = 1 / (2 * np.pi * np.sqrt(units.AMU_A2_PER_PS2_TO_EV))
# modes below this frequency in THz, the translations, carry no heat
_LOWEST = 1e-3
# frequencies below this in THz are a crystal that is not stable
_IMAGINARY = -1e-2
# frequencies closer than this in THz are taken as equal
_DEGENERATE = 1e-3
# modes of a frequency closer than this in THz to another share their group
# velocities, and those below it have none, as in phonopy
_SAME_VELOCITY = 1e-4
# modes whose eigenvalues of the dynamical matrix are closer than this in
# eV/(Å² amu) share their Grüneisen parameters, as in phonopy
_SAME_EIGENVALUE = 1e-4
# a direction in which the derivative of the dynamical matrix sets apart the
# modes of equal frequency, as phonopy's
_APART = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)


def _read_only(*arrays: np.ndarray | None) -> None:
    for array in arrays:
        if array is not None:
            array.flags.writeable = False


@dataclass(frozen=True)
class BandStructure:
    """Phonon frequencies along a path through the Brillouin zone.

    Attributes
    ----------
    q : numpy.ndarray
        (P, 3) float64 wave vectors in units of the reciprocal lattice vectors of
        the cell.
    distances : numpy.ndarray
        (P,) float64 distance of each wave vector along the path, in 1/Å.
    frequencies : numpy.ndarray
        (P, 3n) float64 frequencies in THz, ascending at each wave vector, or each
        column a branch when connected; imaginary ones as negative.
    labels : tuple of (float64, str)
        The distance and the label of each special point; two points that
        meet at a break of the path share a label such as "U|K".
    parts : ModeParts or None
        What moves in each mode, in the order of ``frequencies``, when asked for.
    """

    q: np.ndarray
    distances: np.ndarray
    frequencies: np.ndarray
    labels: tuple[tuple[float, str], ...]
    parts: ModeParts | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _read_only(self.q, self.distances, self.frequencies)

    def write(self, path: str | os.PathLike) -> None:
        """Writes the band structure in the format of phonopy's band.dat:
        the distances of the ends of the lines in 1/Å without the factor 2π,
        then each branch, line by line.

        Parameters
        ----------
        path : str or path-like
            The file.
        """
        starts = np.flatnonzero(np.diff(self.distances) == 0) + 1
        lines = np.split(np.arange(len(self.distances)), starts)
        x = self.distances / (2 * np.pi)
        ends = [d / (2 * np.pi) for d, _ in self.labels]
        if len(ends) != len(lines) + 1:
            ends = [x[lines[0][0]]] + [x[line[-1]] for line in lines]
        with open(path, "w") as f:
            f.write("# End points of segments: \n")
            f.write("#  " + "".join(f" {e:.8f}" for e in ends) + " \n")
            for branch in self.frequencies.T:
                for line in lines:
                    for k in line:
                        f.write(f"{x[k]:f} {branch[k]:f}\n")
                    f.write("\n")
                f.write("\n")


@dataclass(frozen=True)
class PhononDOS:
    """The phonon density of states per atom.

    Attributes
    ----------
    frequencies : numpy.ndarray
        (F,) float64 frequencies in THz.
    dos : numpy.ndarray
        (F,) float64 states per THz per atom; it integrates to 3.
    projected : numpy.ndarray or None
        (F, n) float64, the density of states of each atom of the cell, each
        integrating to 3, whose mean is ``dos``; when asked for.
    """

    frequencies: np.ndarray
    dos: np.ndarray
    projected: np.ndarray | None = None

    def __post_init__(self):
        _read_only(self.frequencies, self.dos, self.projected)


@dataclass(frozen=True)
class ThermalProperties:
    """Harmonic thermodynamic properties of the vibrations, per atom.

    Attributes
    ----------
    temperatures : numpy.ndarray
        (T,) float64 temperatures in K.
    free_energy : numpy.ndarray
        (T,) float64 Helmholtz free energy of the vibrations in eV, with the zero
        point energy.
    energy : numpy.ndarray
        (T,) float64 energy of the vibrations in eV, with the zero point energy.
    entropy : numpy.ndarray
        (T,) float64 entropy in eV/K.
    heat_capacity : numpy.ndarray
        (T,) float64 heat capacity at constant volume in eV/K.
    """

    temperatures: np.ndarray
    free_energy: np.ndarray
    energy: np.ndarray
    entropy: np.ndarray
    heat_capacity: np.ndarray

    def __post_init__(self):
        _read_only(
            self.temperatures,
            self.free_energy,
            self.energy,
            self.entropy,
            self.heat_capacity,
        )


def read_band_structure(path: str | os.PathLike) -> BandStructure:
    """A band structure from a file in the format of phonopy's band.dat.

    Parameters
    ----------
    path : str or path-like
        The file, such as one phonopy wrote from a calculation with VASP.

    Returns
    -------
    BandStructure
        The distances, in 1/Å with the factor 2π, and the frequencies; the
        wave vectors are not in the file and are NaN, and the special points
        at the ends of the lines have no names.

    Raises
    ------
    FileFormatError
        If the file is not in that format.
    """
    with open(path) as f:
        lines = f.read().splitlines()
    try:
        ends = np.array(lines[1].lstrip("#").split(), dtype=float)
        # the branches, each ended by two blank lines
        branches, rows, blank = [], [], 0
        for line in lines[2:]:
            if line.strip():
                rows.append(line.split())
                blank = 0
                continue
            blank += 1
            if blank == 2 and rows:
                branches.append(np.array(rows, dtype=float))
                rows = []
        if rows:
            branches.append(np.array(rows, dtype=float))
        data = np.stack([b[:, 1] for b in branches], axis=1)
        distances = branches[0][:, 0]
    except (IndexError, ValueError):
        raise FileFormatError("not a band.dat of phonopy", str(path)) from None
    scale = 2 * np.pi
    return BandStructure(
        q=np.full((len(distances), 3), np.nan),
        distances=distances * scale,
        frequencies=data,
        labels=tuple((float(e) * scale, "") for e in ends),
    )


def _flat(values: np.ndarray) -> np.ndarray:
    """Complex values as float64 pairs, for the kernels."""
    return np.ascontiguousarray(values, dtype=complex).view(np.float64)


def _masses(system: System) -> np.ndarray:
    if "mass" in system.table.columns:
        return system["mass"].astype(float)
    if "element" in system.table.columns:
        return atomic_masses(system.table["element"].cast(pl.String).to_list())
    raise InvalidParameter(
        "the frequencies need the mass of every atom: an element or a mass column"
    )


def _kinds(system: System) -> np.ndarray:
    """The kind of each atom: atoms of one kind have the same element, type
    and mass, where the system has them."""
    columns = [c for c in ("element", "type", "mass") if c in system.table.columns]
    if not columns:
        return np.zeros(len(system), dtype=np.int64)
    values = np.column_stack(
        [system.table[c].to_physical().to_numpy().astype(float) for c in columns]
    )
    return np.unique(values, axis=0, return_inverse=True)[1].reshape(-1)


def _without_moments(system: System) -> System:
    """The crystal of the atoms, whose lattice names a path of wave vectors."""
    return system.drop("magmoms") if "magmoms" in system.table.columns else system


def _sections(
    cell: System, path: str | Sequence[Sequence[tuple[str, ArrayLike]]]
) -> list[list[tuple[str, np.ndarray]]]:
    """The sections of a path through the Brillouin zone of a cell, as
    ``Phonons.band_structure`` takes it; of a standard path of a sheet those
    in its plane, cut where they leave it."""
    if not isinstance(path, str):
        return _paths.given_path(path)
    sheet = _is_sheet(cell.box, "phonons")
    if path == "auto":
        periodic = _in_periodic_box(cell) if sheet else cell
        sections = _paths.auto_path(periodic, _kinds(periodic))
    else:
        sections = _paths.standard_path(
            cell.box.matrix, primitive_cell(_without_moments(cell)).box.matrix, path
        )
    if not sheet:
        return sections
    kept = []
    for section in sections:
        piece = []
        for point in [*section, None]:
            if point is not None and abs(point[1][2]) < 1e-9:
                piece.append(point)
                continue
            if len(piece) > 1:
                kept.append(piece)
            piece = []
    return kept


def _directions(q: np.ndarray, points: int) -> np.ndarray:
    """(P, 3) the direction of the line of the path that each wave vector is on,
    from which a polar crystal approaches Γ; each line holds points of them."""
    lines = q.reshape(-1, points, 3)
    return np.repeat(lines[:, -1] - lines[:, 0], points, axis=0)


def _lattice_basis(rows: np.ndarray) -> np.ndarray:
    """A basis of the lattice that the integer rows generate: their Hermite
    normal form, by integer row reduction."""
    rows = [[int(x) for x in row] for row in rows]
    basis = []
    for column in range(3):
        while True:
            live = [r for r in rows if r[column] != 0]
            if len(live) <= 1:
                break
            pivot = min(live, key=lambda r: abs(r[column]))
            for r in live:
                if r is not pivot:
                    factor = r[column] // pivot[column]
                    for c in range(3):
                        r[c] -= factor * pivot[c]
        pivot = next(r for r in rows if r[column] != 0)
        rows = [r for r in rows if r is not pivot]
        basis.append(pivot)
    return np.array(basis, dtype=float)


def _reduced(vectors: np.ndarray) -> np.ndarray:
    """Short, nearly orthogonal vectors of the same lattice (LLL), right-handed."""
    b = np.array(vectors, dtype=float)

    def orthogonalized():
        star, mu = b.copy(), np.zeros((3, 3))
        for i in range(3):
            for j in range(i):
                mu[i, j] = b[i] @ star[j] / (star[j] @ star[j])
                star[i] -= mu[i, j] * star[j]
        return star, mu

    k = 1
    while k < 3:
        for j in range(k - 1, -1, -1):
            _, mu = orthogonalized()
            b[k] -= np.round(mu[k, j]) * b[j]
        star, mu = orthogonalized()
        if star[k] @ star[k] >= (0.75 - mu[k, k - 1] ** 2) * (
            star[k - 1] @ star[k - 1]
        ):
            k += 1
        else:
            b[[k - 1, k]] = b[[k, k - 1]]
            k = max(k - 1, 1)
    if np.linalg.det(b) < 0:
        b[2] = -b[2]
    return b


def _translations(system: System, tolerance: float) -> tuple[np.ndarray, list]:
    """The translations that map the crystal onto itself, the cell's own
    lattice vectors aside: (m, 3) vectors in Å, the first zero, and for each
    the atom that each atom goes to."""
    box = system.box
    positions, _ = box.wrap(system["positions"])
    positions = np.ascontiguousarray(positions)
    kinds = _different(system, _kinds(system))
    tree = _search.KdTree(
        positions,
        np.ascontiguousarray(box.matrix),
        np.ascontiguousarray(box.origin),
        np.ascontiguousarray(box.pbc),
    )
    found, maps = [np.zeros(3)], [np.arange(len(system))]
    for j in np.flatnonzero(kinds == kinds[0])[1:]:
        shift = positions[j] - positions[0]
        image, _, distance = tree.nearest(np.ascontiguousarray(positions + shift), 1)
        image = image[:, 0].astype(np.int64)
        if distance.max() < tolerance and (kinds[image] == kinds).all():
            found.append(shift)
            maps.append(image)
    return np.array(found), maps


def primitive_cell(system: System, *, tolerance: float = 1e-4) -> System:
    """The smallest periodic cell of a crystal.

    Parameters
    ----------
    system : System
        A crystal in a box periodic in every direction, or a sheet, periodic
        along two vectors in the x-y plane and not along a third along z.
        Atoms are alike when they have the same element, type, mass and
        magnetic moment (``magmoms``), where the system has these columns.
    tolerance : float64, optional
        How far, in Å, an atom may be from the image of another under a
        translation of the crystal. Default 1e-4.

    Returns
    -------
    System
        The atoms of one primitive cell, with all the columns of system, in
        a box of short lattice vectors of the crystal with the same origin,
        without the ``energy`` and ``virial`` of the info;
        system itself when its box is already primitive.

    Raises
    ------
    InvalidParameter
        If the box is neither periodic nor that of a sheet, or has no atoms.
    """
    if len(system) == 0:
        raise InvalidParameter("a primitive cell needs a periodic box with atoms")
    if _is_sheet(system.box, "primitive cells"):
        cell = primitive_cell(_in_periodic_box(system), tolerance=tolerance)
        if len(cell) == len(system):
            return system
        matrix = np.zeros((3, 3))
        matrix[:2] = cell.box.matrix[np.abs(cell.box.matrix[:, 2]) < 1e-9][:2]
        matrix[2, 2] = system.box.matrix[2, 2]
        if np.linalg.det(matrix) < 0:
            matrix[[0, 1]] = matrix[[1, 0]]
        box = Box(matrix, origin=system.box.origin, pbc=system.box.pbc)
        wrapped, _ = box.wrap(cell["positions"])
        return cell.with_box(box).with_columns(positions=wrapped)
    found, maps = _translations(system, tolerance)
    count = len(found)
    if count == 1:
        return system
    box = system.box
    # count times each translation is a vector of the lattice of the box
    fractional = found @ np.linalg.inv(box.matrix)
    integers = np.round(fractional * count)
    rows = np.vstack([count * np.eye(3), integers])
    vectors = _reduced(_lattice_basis(rows) / count @ box.matrix)
    # one atom of each set that the translations map onto each other
    first = np.min(np.stack(maps), axis=0)
    keep = np.flatnonzero(first == np.arange(len(system)))
    cell = Box(vectors, origin=box.origin)
    wrapped, _ = cell.wrap(system["positions"][keep])
    made = system.gather(keep).with_box(cell).with_columns(positions=wrapped)
    # those of all the atoms
    return made.with_info(energy=None, virial=None, entropy_term=None)


def _repeat(value: int | ArrayLike, name: str) -> np.ndarray:
    counts = np.array(value)
    if counts.ndim == 0:
        counts = np.repeat(counts, 3)
    if (
        counts.shape != (3,)
        or not np.issubdtype(counts.dtype, np.integer)
        or (counts < 1).any()
    ):
        raise InvalidParameter(
            f"{name} must be one or three positive integers, not {value!r}"
        )
    return counts.astype(int)


def _supercell_matrix(value: int | ArrayLike) -> np.ndarray:
    """(3, 3) integer matrix of a supercell: its vectors are its rows times
    the vectors of the cell."""
    array = np.array(value)
    if array.shape == (3, 3):
        if not np.issubdtype(array.dtype, np.integer) or not np.linalg.det(array) > 0.5:
            raise InvalidParameter(
                "a supercell matrix must hold integers, with a positive determinant"
            )
        return array.astype(int)
    return np.diag(_repeat(value, "supercell"))


def _lattice_points(matrix: np.ndarray) -> np.ndarray:
    """(S, 3) the lattice vectors of the cell, in its units, that reach the S
    cells of a supercell: zero first, then ordered by the first, the second
    and the third; for a diagonal matrix, the third varies fastest."""
    corners = (
        np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ matrix
    )
    axes = [
        np.arange(lo, hi + 1)
        for lo, hi in zip(corners.min(axis=0), corners.max(axis=0))
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    fractional = grid @ np.linalg.inv(matrix)
    inside = ((fractional > -1e-9) & (fractional < 1 - 1e-9)).all(axis=1)
    points = grid[inside]
    # the cell itself first
    origin = np.flatnonzero((points == 0).all(axis=1))
    return np.concatenate([points[origin], np.delete(points, origin, axis=0)])


def _cell_of(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """The index in ``_lattice_points(matrix)`` of the cell that each lattice
    point, in units of the cell, is a copy of in the supercell."""
    repeats = _lattice_points(matrix)
    fractional = points @ np.linalg.inv(matrix)
    inside = np.round((fractional - np.floor(fractional + 1e-9)) @ matrix).astype(int)
    span = np.ptp(repeats, axis=0) + 1
    low = repeats.min(axis=0)

    def key(p: np.ndarray) -> np.ndarray:
        return ((p[..., 0] - low[0]) * span[1] + p[..., 1] - low[1]) * span[2] + (
            p[..., 2] - low[2]
        )

    table = np.full(int(np.prod(span)), -1, dtype=np.int64)
    table[key(repeats)] = np.arange(len(repeats))
    return table[key(inside)]


def _translated(cell: System, matrix: np.ndarray) -> np.ndarray:
    """(S, N) the atom of the supercell that each atom is, moved by each
    cell of the supercell."""
    n = len(cell)
    points = _lattice_points(matrix)
    moved = _cell_of(points[:, None, :] + points[None, :, :], matrix)
    atom = np.arange(n * len(points))
    return moved[:, atom // n] * n + atom % n


def _widths(matrix: np.ndarray) -> np.ndarray:
    """The distances between opposite faces of a box of these vectors."""
    areas = np.linalg.norm(np.cross(matrix[[1, 2, 0]], matrix[[2, 0, 1]]), axis=1)
    return abs(np.linalg.det(matrix)) / areas


class _Crossing(NamedTuple):
    """A pair of atoms on both sides of the cutoff over cells: its shortest
    length and the cell of it, its longest and the cell of that, and the
    cell in which it is nearest the cutoff with the pair there in Å."""

    short: float
    near: int
    long: float
    far: int
    closest: int
    vector: tuple[float, float, float]


def _crossing(
    cells: Sequence[System], cutoff: float, displacement: float
) -> _Crossing | None:
    """A pair of atoms whose length, give or take the displacement of the
    force constants, is on both sides of the cutoff over the cells; None if
    every pair keeps one side. The cells hold the same atoms in the same
    order, each a deformation of the first with the atoms moved by less than
    half the box."""
    first = cells[0]
    # far enough to see in the first cell every pair within the cutoff of any
    stretch = max(
        np.linalg.norm(np.linalg.solve(c.box.matrix, first.box.matrix), 2)
        for c in cells
    )
    pairs = NeighborList.build(first, (cutoff + displacement) * stretch * 1.05 + 0.5)
    i, j, shifts = pairs.i, pairs.j, pairs.shifts
    start = first.box.to_fractional(first["positions"])
    shortest = np.full(len(i), np.inf)
    longest = np.zeros(len(i))
    near = np.zeros(len(i), dtype=np.int64)
    far = np.zeros(len(i), dtype=np.int64)
    for k, cell in enumerate(cells):
        moved = cell.box.to_fractional(cell["positions"]) - start
        s = start + moved - np.round(moved)  # each atom on the side of the first
        lengths = np.linalg.norm((s[j] - s[i] + shifts) @ cell.box.matrix, axis=1)
        near = np.where(lengths < shortest, k, near)
        far = np.where(lengths > longest, k, far)
        shortest = np.minimum(shortest, lengths)
        longest = np.maximum(longest, lengths)
    inside = cutoff - (shortest - displacement)
    outside = longest + displacement - cutoff
    across = np.flatnonzero((inside > 0) & (outside >= 0))
    if len(across) == 0:
        return None
    p = across[np.argmax(np.minimum(inside, outside)[across])]
    vectors = []
    for cell in cells:
        moved = (
            cell.box.to_fractional(cell["positions"][[i[p], j[p]]])
            - start[[i[p], j[p]]]
        )
        ends = start[[i[p], j[p]]] + moved - np.round(moved)
        vectors.append((ends[1] - ends[0] + shifts[p]) @ cell.box.matrix)
    closest = int(np.argmin([abs(np.linalg.norm(v) - cutoff) for v in vectors]))
    return _Crossing(
        float(shortest[p]),
        int(near[p]),
        float(longest[p]),
        int(far[p]),
        closest,
        tuple(float(x) for x in vectors[closest]),
    )


#: The largest jump of the free energy where a pair of atoms crosses the
#: cutoff, as a part of its change over an eighth of the range of the
#: volumes or over the strain, that the quasi-harmonic results tolerate:
#: above it they depend on where the cells fall about the crossing by
#: percents or more.
_JUMP = 0.02


def _cutoff_jump(
    cell: System,
    vector: Sequence[float],
    calculator: Calculator,
    supercell: int | ArrayLike | None,
    displacement: float,
    symmetry: bool | None,
    temperature: float,
    mesh: int | ArrayLike,
    step: float,
) -> tuple[float, float, float]:
    """Where the pair vector of cell reaches the cutoff as the cell is scaled
    uniformly (a sheet in its plane): how much the static energy and the
    free energy of the vibrations at temperature jump, per atom, and the
    second difference of the static energy per atom over scalings by step,
    the mean of those on either side of the cutoff, all in eV. The static
    energy comes from 1e-4 Å inside and outside the cutoff, extrapolated
    linearly to it; the vibrations from the pair 2, 3 and 4 displacements
    inside and outside, quadratically."""
    sheet = _is_sheet(cell.box, "phonons")
    v = np.asarray(vector, dtype=float)
    cutoff = calculator.cutoff
    n = len(cell)

    def scale(length: float) -> float:  # that puts the pair at length
        if sheet:
            return float(np.sqrt((length**2 - v[2] ** 2) / (v[0] ** 2 + v[1] ** 2)))
        return float(length / np.linalg.norm(v))

    def scaled(s: float) -> System:
        box = cell.box
        factors = np.array([s, s, 1.0]) if sheet else np.full(3, s)
        matrix = box.matrix * factors[:, None] if sheet else box.matrix * s
        positions = box.origin + (cell["positions"] - box.origin) * factors
        return cell.with_box(Box(matrix, origin=box.origin, pbc=box.pbc)).with_columns(
            positions=positions
        )

    def energy(s: float) -> float:
        return calculator.compute(scaled(s), ["energy"]).energy / n

    def vibrations(s: float) -> float:
        properties = _phonons(scaled(s), calculator, supercell, displacement, symmetry)
        return float(properties.thermal([temperature], mesh=mesh).free_energy[0])

    small = 1e-4
    e = {k: energy(scale(cutoff + k * small)) for k in (-2, -1, 1, 2)}
    static = (2 * e[1] - e[2]) - (2 * e[-1] - e[-2])
    f = {k: vibrations(scale(cutoff + k * displacement)) for k in (-4, -3, -2, 2, 3, 4)}
    vibration = (6 * f[2] - 8 * f[3] + 3 * f[4]) - (6 * f[-2] - 8 * f[-3] + 3 * f[-4])
    # on either side, three cells that keep the pair there
    seconds = []
    for side in (-1, 1):
        s = scale(cutoff + side * small)
        e0, e1, e2 = (energy(s * (1 + side * step) ** k) for k in (0, 1, 2))
        seconds.append(abs(e0 - 2 * e1 + e2))
    return abs(static), abs(vibration), float(np.mean(seconds))


def _default_supercell(cell: np.ndarray, reach: float) -> np.ndarray:
    """The supercell nearest a cube that is at least reach thick in every
    direction: of the supercells round(edge inv(cell)) for edges from reach
    to twice reach, the fewest cells among those as near a cube, by the
    thinnest width over the edge of a cube of the same volume, as 0.95 of
    the nearest."""
    if (_widths(cell) >= reach - 1e-9).all():
        return np.eye(3, dtype=int)
    inverse = np.linalg.inv(cell)
    found = {}
    edge = reach
    while edge < 2 * reach + np.linalg.norm(cell, axis=1).max():
        matrix = np.round(edge * inverse).astype(int)
        size = round(np.linalg.det(matrix))
        if size > 0 and (_widths(matrix @ cell) >= reach - 1e-9).all():
            box = matrix @ cell
            cubic = _widths(box).min() / abs(np.linalg.det(box)) ** (1 / 3)
            found[matrix.tobytes()] = (size, cubic, matrix)
        edge *= 1.01
    candidates = list(found.values())
    best = max(c[1] for c in candidates)
    return min((c for c in candidates if c[1] >= 0.95 * best), key=lambda c: c[0])[2]


def _default_sheet_supercell(cell: np.ndarray, reach: float) -> np.ndarray:
    """The supercell of a sheet nearest a square that is at least reach wide
    across the plane: as ``_default_supercell``, in two dimensions."""

    def widths(vectors: np.ndarray) -> np.ndarray:
        return abs(np.linalg.det(vectors)) / np.linalg.norm(vectors[[1, 0]], axis=1)

    plane = cell[:2, :2]
    inverse = np.linalg.inv(plane)
    found = {}
    edge = reach
    while edge < 2 * reach + np.linalg.norm(plane, axis=1).max():
        matrix = np.round(edge * inverse).astype(int)
        size = round(np.linalg.det(matrix))
        if size > 0 and (widths(matrix @ plane) >= reach - 1e-9).all():
            box = matrix @ plane
            square = widths(box).min() / abs(np.linalg.det(box)) ** 0.5
            found[matrix.tobytes()] = (size, square, matrix)
        edge *= 1.01
    candidates = list(found.values())
    best = max(c[1] for c in candidates)
    chosen = min((c for c in candidates if c[1] >= 0.95 * best), key=lambda c: c[0])[2]
    matrix = np.eye(3, dtype=int)
    matrix[:2, :2] = chosen
    return matrix


def _mesh_counts(mesh: int | ArrayLike, sheet: bool) -> np.ndarray:
    """(3,) the numbers of wave vectors of a mesh, one integer meaning the
    plane of a sheet."""
    if sheet and np.ndim(mesh) == 0:
        return _repeat((mesh, mesh, 1), "mesh")
    counts = _repeat(mesh, "mesh")
    if sheet and counts[2] != 1:
        raise InvalidParameter("the mesh of a sheet has one wave vector along z")
    return counts


def _sheet_supercell(value: int | ArrayLike) -> np.ndarray:
    """(3, 3) integer matrix of a supercell of a sheet, repeated in its plane
    only: one integer repeats along both vectors of the plane."""
    array = np.array(value)
    if array.ndim == 0:
        array = np.array([array, array, 1])
    matrix = _supercell_matrix(array)
    if (matrix[2] != (0, 0, 1)).any() or (matrix[:2, 2] != 0).any():
        raise InvalidParameter("a supercell of a sheet repeats along its plane only")
    return matrix


def _mesh(mesh: int | ArrayLike) -> np.ndarray:
    """(K, 3) wave vectors of a mesh through Γ, in units of the reciprocal
    lattice vectors, in the order of the indices of the third vector first."""
    counts = _repeat(mesh, "mesh")
    axes = [np.arange(n) / n for n in counts]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def _tetrahedra(counts: np.ndarray, reciprocal: np.ndarray) -> np.ndarray:
    """(6K, 4) mesh points at the corners of the tetrahedra that fill the
    mesh: six in each of its cells, around its shortest main diagonal."""
    n1, n2, n3 = counts
    step = reciprocal / counts[:, None]
    starts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    signs = 1 - 2 * starts
    lengths = [np.linalg.norm(s @ step) for s in signs]
    start, sign = starts[np.argmin(lengths)], signs[np.argmin(lengths)]
    corners = []
    for a, b in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)):
        first = start.copy()
        second = first.copy()
        second[a] += sign[a]
        third = second.copy()
        third[b] += sign[b]
        corners.append([first, second, third, start + sign])
    corners = np.array(corners)  # (6, 4, 3)
    cells = np.stack(
        np.meshgrid(np.arange(n1), np.arange(n2), np.arange(n3), indexing="ij"), -1
    ).reshape(-1, 1, 1, 3)
    points = (cells + corners) % counts
    flat = (points[..., 0] * n2 + points[..., 1]) * n3 + points[..., 2]
    return flat.reshape(-1, 4)


def _tetrahedron_dos(corners: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """(T, F) density of states of each tetrahedron of a band, with the
    (T, 4) values at its corners, each integrating to 1."""
    e = np.sort(corners, axis=1)
    return _tetrahedron_density(*(e[:, k : k + 1] for k in range(4)), grid[None, :])


def _tetrahedron_density(e1, e2, e3, e4, x):
    """The density of states at x of tetrahedra with the ascending values
    e1 <= e2 <= e3 <= e4 at their corners, each integrating to 1; the
    arrays broadcast together."""

    def safe(value):
        return np.where(value == 0, 1.0, value)

    rising = 3 * (x - e1) ** 2 / safe((e2 - e1) * (e3 - e1) * (e4 - e1))
    middle = (
        3 * (e2 - e1)
        + 6 * (x - e2)
        - 3 * (e3 - e1 + e4 - e2) * (x - e2) ** 2 / safe((e3 - e2) * (e4 - e2))
    ) / safe((e3 - e1) * (e4 - e1))
    falling = 3 * (e4 - x) ** 2 / safe((e4 - e1) * (e4 - e2) * (e4 - e3))
    return np.select(
        [(e1 < x) & (x < e2), (e2 <= x) & (x < e3), (e3 <= x) & (x < e4)],
        [rising, middle, falling],
        0.0,
    )


def _groups(frequencies: np.ndarray, tolerance: float) -> list[np.ndarray]:
    """The sets of two or more ascending frequencies within tolerance of
    the next."""
    apart = np.flatnonzero(np.diff(frequencies) > tolerance) + 1
    return [g for g in np.split(np.arange(len(frequencies)), apart) if len(g) > 1]


def _aligned(vectors: np.ndarray) -> np.ndarray:
    """(m, M) the same space as the orthonormal columns vectors (M, m), as rows
    that do not depend on the choice of them: the projections of the axes that
    lie most in it, one after the other, each with its component along its
    axis real and positive."""
    left = vectors @ vectors.conj().T
    rows = []
    for _ in range(vectors.shape[1]):
        size = np.diag(left).real
        axis = int(np.flatnonzero(size > (1 - 1e-6) * size.max())[0])
        row = left[:, axis] / np.sqrt(size[axis])
        rows.append(row)
        left = left - np.outer(row, row.conj())
    return np.array(rows)


def _repeating(q: np.ndarray) -> np.ndarray:
    """(3,) the fewest repeats of the cell along its vectors after which the
    waves of the wave vectors q (K, 3) come back to where they began."""
    repeats = [1, 1, 1]
    for wave in q:
        for axis, x in enumerate(wave):
            fraction = Fraction(float(x)).limit_denominator(24)
            if abs(float(fraction) - x) > 1e-5:
                raise InvalidParameter(
                    f"no supercell of up to 24 cells along a vector repeats the wave "
                    f"vector {tuple(float(v) for v in wave)}: give the supercell"
                )
            repeats[axis] = int(np.lcm(repeats[axis], fraction.denominator))
    return np.array(repeats)


def _assigned(overlap: np.ndarray) -> np.ndarray:
    """The mode of each branch, the largest overlaps first, each mode once."""
    count = len(overlap)
    mode = np.full(count, -1)
    taken = np.zeros(count, dtype=bool)
    for flat in np.argsort(-overlap, axis=None, kind="stable"):
        branch, m = divmod(int(flat), count)
        if mode[branch] < 0 and not taken[m]:
            mode[branch], taken[m] = m, True
    return mode


def _connected(
    frequencies: np.ndarray, vectors: np.ndarray, starts: list[int], tolerance: float
) -> np.ndarray:
    """The mode of each branch (K, 3n) along a path, followed from point
    to point by the overlap of its polarization vectors; within a set of
    equal frequencies the vectors mix, so a branch takes the vector of their
    space nearest the one it had, and branches that come out of such a set at the start of a
    section are matched as one."""
    count, branches = frequencies.shape
    flat = vectors.reshape(count, branches, -1)
    out = np.tile(np.arange(branches), (count, 1))
    ends = starts[1:] + [count]
    for start, end in zip(starts, ends):
        reference = flat[start].copy()
        loose = _groups(frequencies[start], tolerance)  # branches matched as one
        for k in range(start + 1, end):
            overlap = np.abs(reference.conj() @ flat[k].T) ** 2
            for group in loose:
                overlap[group] = overlap[group].sum(axis=0)
            mode = _assigned(overlap)
            for group in loose:
                mode[group] = sorted(mode[group], key=lambda m: frequencies[k, m])
            out[k] = mode
            equal = _groups(frequencies[k], tolerance)
            before = reference
            reference = flat[k, mode]
            for group in equal:
                # the vectors of these branches turned into the space of the set,
                # each as near as it can stay to what it was
                here = np.isin(mode, group)
                space = flat[k, group]
                left, _, right = np.linalg.svd(before[here] @ space.conj().T)
                reference[here] = left @ right @ space
            was_loose = np.zeros(branches, dtype=bool)
            for group in loose:
                was_loose[group] = True
            loose = [
                np.flatnonzero(np.isin(mode, group) & was_loose) for group in equal
            ]
            loose = [g for g in loose if len(g) > 1]
    return out


# the non-analytic correction of polar crystals as phonopy's default (Gonze
# and Lee): e^2 / (4 pi eps0) in eV Å (phonopy's Hartree times Bohr), about
# this many reciprocal lattice vectors in the sum, the Gaussian of the largest
# of them, and the Cartesian wave vector (without 2 pi, 1/Å) below which q is
# Gamma
_NAC_FACTOR = 14.39965172592227
_NAC_G_POINTS = 300
_NAC_EXP_CUTOFF = 1e-10
_NAC_GAMMA = 1e-5


class _Dipoles:
    """The dipole-dipole part of the dynamical matrix of a polar crystal, the
    sum over reciprocal lattice vectors G in a sphere of q + G = K,
    Z_i.K K.Z_j / (K eps K) exp(-K eps K / 4 Lambda^2) exp(2 pi i G.(r_i -
    r_j)), less its sum over j at q = 0 on the diagonal, times e^2 4 pi /
    (4 pi eps0 Omega): phonopy's default method "gonze" (with_full_terms
    False). Cartesian wave vectors here are without 2 pi, in 1/Å; the term
    of K = 0 is that of the direction given, d d / (d eps d), or zero.

    Of a sheet (sheet True, the third vector of the cell along z, its
    height), that of a sheet of area A as Quantum ESPRESSO's matdyn.x with
    loto_2d (Sohier et al. 2017): G in the plane, in a circle, K = q + G in
    the plane, Z_i.K K.Z_j / (|K| eps_2D(K)) exp(-|K|^2 / 4 Lambda^2) with
    eps_2D(K) = 1 + 2 pi K.r.K / |K| (K without 2 pi), r = (eps - 1) c / 2
    of the in-plane block of the dielectric tensor of the periodic cell of
    height c, times e^2 4 pi^2 / (4 pi eps0 A); the term of K = 0 is zero,
    without a splitting at Γ."""

    def __init__(
        self,
        cell: np.ndarray,
        fractional: np.ndarray,
        born: np.ndarray,
        epsilon: np.ndarray,
        sheet: bool = False,
    ):
        self.born = born
        self.epsilon = epsilon
        self.sheet = sheet
        self.reciprocal = np.linalg.inv(cell).T  # rows, without 2 pi
        if sheet:
            area = abs(np.linalg.det(cell[:2, :2]))
            self.factor = _NAC_FACTOR * 4 * np.pi**2 / area
            # the screening length of the sheet, Å
            self.screening = np.zeros((3, 3))
            self.screening[:2, :2] = 0.5 * cell[2, 2] * (epsilon[:2, :2] - np.eye(2))
            cutoff = np.sqrt(_NAC_G_POINTS / (np.pi * area))
            self.Lambda = np.sqrt(-(cutoff**2) / 4 / np.log(_NAC_EXP_CUTOFF))
            reach = int(np.ceil(cutoff * np.linalg.norm(cell[:2], axis=1).max())) + 1
            grid = np.stack(
                np.meshgrid(*[np.arange(-reach, reach + 1)] * 2, [0], indexing="ij"),
                -1,
            )
        else:
            volume = abs(np.linalg.det(cell))
            self.factor = _NAC_FACTOR * 4 * np.pi / volume
            cutoff = (3 * _NAC_G_POINTS / (4 * np.pi) / volume) ** (1 / 3)
            self.Lambda = np.sqrt(
                -(cutoff**2) * np.trace(epsilon) / 3 / 4 / np.log(_NAC_EXP_CUTOFF)
            )
            reach = int(np.ceil(cutoff * np.linalg.norm(cell, axis=1).max())) + 1
            grid = np.stack(
                np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"), -1
            )
        g = grid.reshape(-1, 3) @ self.reciprocal
        self.g = g[(g**2).sum(axis=1) < cutoff**2]
        along = 2 * np.pi * (self.g @ (fractional @ cell).T)
        self.phase = np.exp(1j * (along[:, :, None] - along[:, None, :]))  # (G, n, n)
        total = self.__sum(np.zeros(3), None).sum(axis=2)
        self.drift = 0.5 * (total + total.conj().transpose(0, 2, 1))  # (n, 3, 3)

    def __parts(self, q_cart: np.ndarray, direction: np.ndarray | None):
        """K K g(K) of each G and its K, the derivatives of g by K (G, 3),
        and which K are zero."""
        k = self.g + q_cart
        if self.sheet:  # nothing along the height of a sheet
            k[:, 2] = 0.0
        size = np.linalg.norm(k, axis=1)
        zero = size < _NAC_GAMMA
        g = np.zeros(len(k))
        slope = np.zeros((len(k), 3))
        if self.sheet:
            # g = exp(-|K|^2 / 4 L^2) / u, u = |K| + 2 pi K.r.K
            u = size + 2 * np.pi * np.einsum("ga,ab,gb->g", k, self.screening, k)
            g[~zero] = np.exp(-(size[~zero] ** 2) / (4 * self.Lambda**2)) / u[~zero]
            slope[~zero] = g[~zero, None] * (
                -k[~zero] / (2 * self.Lambda**2)
                - (k[~zero] / size[~zero, None] + 4 * np.pi * k[~zero] @ self.screening)
                / u[~zero, None]
            )
        else:
            # g = exp(-s / 4 L^2) / s, s = K eps K, d s / d K = 2 eps K
            s = np.einsum("ga,ab,gb->g", k, self.epsilon, k)
            g[~zero] = np.exp(-s[~zero] / (4 * self.Lambda**2)) / s[~zero]
            slope[~zero] = (-g[~zero] * (1 / (4 * self.Lambda**2) + 1 / s[~zero]))[
                :, None
            ] * (2 * k[~zero] @ self.epsilon)
        kk = k[:, :, None] * k[:, None, :] * g[:, None, None]
        if direction is not None and zero.any() and not self.sheet:
            kk[zero] = np.outer(direction, direction) / (
                direction @ self.epsilon @ direction
            )
        return k, slope, g, zero, kk

    def __sum(self, q_cart: np.ndarray, direction: np.ndarray | None) -> np.ndarray:
        kk = self.__parts(q_cart, direction)[4]
        return np.einsum("imk,gmn,jnl,gij->ikjl", self.born, kk, self.born, self.phase)

    def matrix(
        self, q: np.ndarray, masses: np.ndarray, direction: np.ndarray | None = None
    ) -> np.ndarray:
        """(3n, 3n) mass-weighted term at the fractional q, eV/(Å² amu)."""
        n = len(masses)
        dd = self.__sum(
            q @ self.reciprocal,
            None if direction is None else direction @ self.reciprocal,
        )
        dd[np.arange(n), :, np.arange(n), :] -= self.drift
        dd *= self.factor
        dd /= np.sqrt(np.outer(masses, masses))[:, None, :, None]
        return dd.reshape(3 * n, 3 * n)

    def derivatives(self, q: np.ndarray, masses: np.ndarray) -> np.ndarray:
        """(3, 3n, 3n) its derivatives by the Cartesian wave vector with 2 pi,
        eV Å/(Å² amu); away from K = 0."""
        n = len(masses)
        k, slope, g, zero, _ = self.__parts(q @ self.reciprocal, None)
        out = np.zeros((3, 3 * n, 3 * n), dtype=complex)
        eye = np.eye(3)
        # a sheet: nothing changes along its height
        for c in range(2 if self.sheet else 3):
            # d (K_m K_n g) / d K_c
            dkk = (
                eye[:, c][None, :, None] * k[:, None, :]
                + k[:, :, None] * eye[:, c][None, None, :]
            ) * g[:, None, None]
            dkk += k[:, :, None] * k[:, None, :] * slope[:, c, None, None]
            dkk[zero] = 0.0
            dd = np.einsum(
                "imk,gmn,jnl,gij->ikjl", self.born, dkk, self.born, self.phase
            )
            dd *= self.factor / (2 * np.pi)
            dd /= np.sqrt(np.outer(masses, masses))[:, None, :, None]
            out[c] = dd.reshape(3 * n, 3 * n)
        return out


def _commensurate(cell: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """(S, 3) the wave vectors of the cell that the supercell matrix repeats,
    each moved to the first Brillouin zone by phonopy's rule: q - rint(q),
    then the first of q + s, s in (0, 1, -1) cubed, of the smallest length
    within 0.01 of the shortest reciprocal vector squared."""
    q = _lattice_points(matrix.T) @ np.linalg.inv(matrix).T
    q = np.where(q > 1 - 1e-15, q - 1, q)
    q = q - np.rint(q)
    order = (0, 1, -1)
    shifts = np.array([[i, j, k] for i in order for j in order for k in order])
    reciprocal = np.linalg.inv(cell).T
    tolerance = 0.01 * (reciprocal**2).sum(axis=1).min()
    out = []
    for point in q:
        every = point + shifts
        squared = ((every @ reciprocal) ** 2).sum(axis=1)
        out.append(every[np.flatnonzero(squared < squared.min() + tolerance)[0]])
    return np.array(out)


class Phonons:
    """Harmonic phonons of a crystal from its force constants.

    Made by ``phonons``. Wave vectors are in units of the reciprocal
    lattice vectors of the cell: q = (h, k, l) is h b1 + k b2 + l b3 with
    a_i · b_j = 2π δ_ij.

    Attributes
    ----------
    cell : System
        The crystal whose vibrations these are.
    supercell : numpy.ndarray
        (3, 3) int64 matrix of the supercell in which the force constants
        were found: its vectors are the rows of the matrix times the vectors
        of the cell.
    force_constants : numpy.ndarray
        (n, n S, 3, 3) float64 second derivatives of the energy in eV/Å² with
        respect to the positions of each atom of the cell and of each atom
        of the supercell, which holds S cells, each with the atoms of the
        cell in their order, the first cell that of the cell itself.
    epsilon : numpy.ndarray or None
        (3, 3) float64 the high-frequency dielectric tensor of a polar
        crystal, with ``born_charges``; None without the non-analytic
        correction (``with_dielectric``).
    born_charges : numpy.ndarray or None
        (n, 3, 3) float64 the Born effective charge of each atom in e, the
        field along the rows and the force along the columns.
    """

    def __init__(
        self,
        cell: System,
        supercell: np.ndarray,
        force_constants: np.ndarray,
        masses: np.ndarray,
        reference: System | None = None,
        *,
        dielectric: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        # reference: the same atoms in the same order, whose geometry picks
        # the periodic images that the force constants of each pair go to;
        # strained copies of a crystal take the unstrained one, so that
        # their frequencies change smoothly with the strain
        self.cell = cell
        self.supercell = np.array(supercell, dtype=int)
        self.supercell.flags.writeable = False
        self.force_constants = force_constants
        self.force_constants.flags.writeable = False
        n = len(cell)
        matrix = cell.box.matrix
        repeats = _lattice_points(self.supercell)
        self.__sheet = _is_sheet(cell.box, "phonons")
        # a sheet has no images along its third vector
        third = np.arange(1) if self.__sheet else np.arange(-2, 3)
        grid = np.stack(
            np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), third, indexing="ij"), -1
        )

        def to_atoms(geometry: System, a: int) -> np.ndarray:
            """(M, 3) the vectors from atom a to each atom of the supercell."""
            box, positions = geometry.box.matrix, geometry["positions"]
            atoms = ((repeats @ box)[:, None, :] + positions[None]).reshape(-1, 3)
            return atoms - positions[a]

        def images(geometry: System, a: int, nearest: np.ndarray) -> np.ndarray:
            """(M, I, 3) the vectors from atom a to the I images of each atom
            of the supercell, around the image given by nearest."""
            big = self.supercell @ geometry.box.matrix
            shifts = grid.reshape(-1, 3) @ big
            return (to_atoms(geometry, a) + nearest @ big)[:, None, :] + shifts[None]

        # each pair at its shortest distances in the supercell, shared
        # equally among the images that are as short
        first, second, vectors, weights = [], [], [], []
        for a in range(n):
            # atoms may be any number of periods away from each other
            nearest = -np.round(
                to_atoms(cell, a) @ np.linalg.inv(self.supercell @ matrix)
            )
            if self.__sheet:
                nearest[:, 2] = 0.0  # no images along the height of a sheet
            here = images(cell, a, nearest)
            chosen = here if reference is None else images(reference, a, nearest)
            lengths = np.linalg.norm(chosen, axis=2)
            shortest = lengths.min(axis=1, keepdims=True)
            near = lengths < shortest + 1e-5 * (1.0 + shortest)
            j, s = np.nonzero(near)
            first.append(np.full(len(j), a))
            second.append(j)
            vectors.append(here[j, s])
            weights.append(1.0 / near.sum(axis=1)[j])
        self.__a = np.concatenate(first)
        self.__j = np.concatenate(second)
        self.__vectors = np.concatenate(vectors)
        self.__weights = np.concatenate(weights)
        self.__constants = force_constants[self.__a, self.__j].reshape(-1, 9)
        # the pairs in the order of the two atoms of the cell, and where those
        # of each two start
        block = self.__a * n + self.__j % n
        self.__order = np.argsort(block, kind="stable")
        self.__blocks, self.__starts = np.unique(block[self.__order], return_index=True)
        self.__masses = masses
        self.__reciprocal = 2 * np.pi * np.linalg.inv(matrix).T
        self.__reference = reference
        # the non-analytic correction: the short-range force constants, those
        # less the dipole-dipole term at the wave vectors of the supercell
        self.epsilon = self.born_charges = None
        self.__dipoles = self.__short = None
        if dielectric is not None:
            epsilon, born = (np.array(x, dtype=float) for x in dielectric)
            if epsilon.shape != (3, 3) or born.shape != (n, 3, 3):
                raise InvalidParameter(
                    f"epsilon is (3, 3) and born_charges ({n}, 3, 3)"
                )
            _read_only(epsilon, born)
            self.epsilon, self.born_charges = epsilon, born
            self.__dipoles = _Dipoles(
                matrix,
                cell["positions"] @ np.linalg.inv(matrix),
                born,
                epsilon,
                sheet=self.__sheet,
            )
            commensurate = _commensurate(matrix, self.supercell)
            short = np.zeros_like(force_constants)
            root = np.sqrt(masses[self.__a] * masses[self.__j % n])
            for q_c in commensurate:
                d = self.__fourier(q_c[None], self.__constants)[
                    0
                ] - self.__dipoles.matrix(q_c, masses)
                blocks = d.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)[
                    self.__a, self.__j % n
                ]
                phase = self.__weights * np.exp(
                    -1j * (q_c @ self.__reciprocal) @ self.__vectors.T
                )
                np.add.at(
                    short,
                    (self.__a, self.__j),
                    (blocks * (phase * root)[:, None, None]).real / len(commensurate),
                )
            self.__short = short[self.__a, self.__j].reshape(-1, 9)

    def __repr__(self) -> str:
        cells = round(np.linalg.det(self.supercell))
        atoms = f"{len(self.cell)} atom" + ("s" if len(self.cell) > 1 else "")
        return f"Phonons({atoms}, supercell of {cells} cells)"

    def __wave_vectors(self, q: ArrayLike) -> tuple[np.ndarray, bool]:
        q = np.asarray(q, dtype=float)
        single = q.ndim == 1
        q = np.atleast_2d(q)
        if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
            raise InvalidParameter("q must be a wave vector or (K, 3) wave vectors")
        return q, single

    def with_dielectric(self, epsilon: ArrayLike, born_charges: ArrayLike) -> "Phonons":
        """These phonons of a polar crystal with the non-analytic correction:
        the long-range dipole-dipole forces of the Born effective charges
        screened by the dielectric tensor, which split the longitudinal from
        the transverse optical modes near Γ, as phonopy's default (Gonze and
        Lee). Of a sheet, those of a sheet screened by itself alone, which
        split them by an amount that grows from zero at Γ, as Quantum
        ESPRESSO's matdyn.x with loto_2d (Sohier et al.).

        Parameters
        ----------
        epsilon : array_like of float64
            (3, 3) the high-frequency dielectric tensor, such as
            ``DielectricResponse.epsilon``; of a sheet, that of the sheet in
            a box periodic in every direction whose third vector is that of
            the box of the sheet, of which the components in the plane
            count.
        born_charges : array_like of float64
            (n, 3, 3) the Born effective charge of each atom of the cell, in
            its order, in e, the field along the rows, such as
            ``DielectricResponse.born_charges``; of a sheet, those of the
            field in the plane count.

        Returns
        -------
        Phonons
            The same force constants with the correction.

        Raises
        ------
        InvalidParameter
            For tensors of other shapes.
        """
        return Phonons(self.cell, self.supercell, self.force_constants, self.__masses, self.__reference,
                       dielectric=(np.asarray(epsilon), np.asarray(born_charges)))  # fmt: skip

    def __fourier(self, q: np.ndarray, constants: np.ndarray) -> np.ndarray:
        """(K, 3n, 3n) the Hermitian Fourier sum of the force constants of the
        pairs, mass-weighted, eV/(Å² amu)."""
        return self.__hermitian(q, self.__weights[None], constants)[:, 0]

    def __hermitian(
        self, q: np.ndarray, factors: np.ndarray, constants: np.ndarray
    ) -> np.ndarray:
        """(K, X, 3n, 3n) the Hermitian Fourier sums of the force constants of
        the pairs times each of the factors (X, pairs), mass-weighted."""
        n = len(self.cell)
        order = self.__order
        masses = np.sqrt(self.__masses[self.__a] * self.__masses[self.__j % n])
        values = (constants / masses[:, None])[order].T  # (9, pairs)
        across = (q @ self.__reciprocal) @ self.__vectors[order].T
        phase = np.exp(1j * across)
        out = np.zeros((len(q), len(factors), n * n, 9), dtype=complex)
        for x, factor in enumerate(factors):
            weighted = phase * factor[order]
            for axes in range(9):
                out[:, x, self.__blocks, axes] = np.add.reduceat(
                    weighted * values[axes], self.__starts, axis=1
                )
        matrices = (
            out.reshape(len(q), len(factors), n, n, 3, 3)
            .transpose(0, 1, 2, 4, 3, 5)
            .reshape(len(q), len(factors), 3 * n, 3 * n)
        )
        return 0.5 * (matrices + matrices.conj().transpose(0, 1, 3, 2))

    def __dynamical(
        self, q: np.ndarray, directions: np.ndarray | None = None
    ) -> np.ndarray:
        """(K, 3n, 3n) dynamical matrices in eV/(Å² amu); of a polar crystal
        with the non-analytic correction, at Γ that of the direction of each
        wave vector given (K, 3), none without one."""
        if self.__dipoles is None:
            return self.__fourier(q, self.__constants)
        out = self.__fourier(q, self.__short)
        reciprocal = self.__reciprocal / (2 * np.pi)
        for k in range(len(q)):
            direction = None if directions is None else directions[k]
            decides = q[k] if direction is None else direction
            if (
                np.linalg.norm(decides @ reciprocal) < _NAC_GAMMA
            ):  # Γ without a direction
                out[k] = self.__fourier(q[k : k + 1], self.__constants)[0]
            else:
                out[k] += self.__dipoles.matrix(q[k], self.__masses, direction)
        return out

    def __derivatives(self, q: np.ndarray) -> np.ndarray:
        """(K, 3, 3n, 3n) derivatives of the dynamical matrices with respect
        to the Cartesian wave vector, in eV Å/(Å² amu)."""
        if self.__dipoles is None:
            return self.__derivatives_of(q, self.__constants)
        # of the short-range constants and the dipoles
        out = self.__derivatives_of(q, self.__short)
        for k in range(len(q)):
            out[k] += self.__dipoles.derivatives(q[k], self.__masses)
        return out

    def __derivatives_of(self, q: np.ndarray, constants: np.ndarray) -> np.ndarray:
        """(K, 3, 3n, 3n) the derivatives of the Fourier sum of constants."""
        factors = 1j * self.__vectors.T * self.__weights
        return self.__hermitian(q, factors, constants)

    def __solve(
        self,
        q: np.ndarray,
        vectors: bool,
        chunk: int = 256,
        directions: np.ndarray | None = None,
    ):
        n = len(self.cell)
        frequencies = np.zeros((len(q), 3 * n))
        modes = np.zeros((len(q), 3 * n, 3 * n), dtype=complex) if vectors else None

        def solve(start: int) -> None:
            part = slice(start, start + chunk)
            matrices = self.__dynamical(
                q[part], None if directions is None else directions[part]
            )
            if vectors:
                values, eigen = np.linalg.eigh(matrices)
                modes[part] = eigen.transpose(0, 2, 1)
            else:
                values = np.linalg.eigvalsh(matrices)
            frequencies[part] = np.sign(values) * np.sqrt(np.abs(values)) * _THZ

        starts = range(0, len(q), chunk)
        if len(starts) > 1 and n <= 20:  # NumPy gives large matrices threads
            with ThreadPoolExecutor(get_num_threads()) as pool:
                list(pool.map(solve, starts))
        else:
            list(map(solve, starts))
        return frequencies, modes.reshape(len(q), 3 * n, n, 3) if vectors else None

    @staticmethod
    def __toward(direction: ArrayLike | None, q: np.ndarray) -> np.ndarray | None:
        """The direction from which each wave vector is approached."""
        if direction is None:
            return None
        return np.broadcast_to(np.asarray(direction, dtype=float), q.shape)

    def frequencies(
        self, q: ArrayLike, *, direction: ArrayLike | None = None
    ) -> np.ndarray:
        """Phonon frequencies at wave vectors.

        Parameters
        ----------
        q : array_like of float64
            A wave vector or (K, 3) wave vectors, in units of the reciprocal
            lattice vectors of the cell.
        direction : array_like of float64, optional
            (3,) the direction from which Γ is approached, in units of the
            reciprocal lattice vectors: with the non-analytic correction, the
            longitudinal optical modes at Γ along it. Default none: the
            transverse ones alone at Γ.

        Returns
        -------
        numpy.ndarray
            (3n,) or (K, 3n) float64 frequencies in THz, ascending; imaginary ones
            as negative.
        """
        q, single = self.__wave_vectors(q)
        directions = self.__toward(direction, q)
        frequencies, _ = self.__solve(q, vectors=False, directions=directions)
        return frequencies[0] if single else frequencies

    def modes(
        self, q: ArrayLike, *, direction: ArrayLike | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Phonon frequencies and polarization vectors at wave vectors.

        Parameters
        ----------
        q : array_like of float64
            A wave vector or (K, 3) wave vectors, in units of the reciprocal
            lattice vectors of the cell.
        direction : array_like of float64, optional
            (3,) the direction from which Γ is approached, as in
            ``frequencies``.

        Returns
        -------
        frequencies : numpy.ndarray
            (3n,) or (K, 3n) float64 frequencies in THz, ascending.
        vectors : numpy.ndarray
            (3n, n, 3) or (K, 3n, n, 3) complex128 polarization vector of each
            mode, normalized over the atoms of the cell; atom b of the cell
            in the cell at R moves along its vector divided by the square
            root of its mass, times exp(i q · (R + r_b)).
        """
        q, single = self.__wave_vectors(q)
        directions = self.__toward(direction, q)
        frequencies, vectors = self.__solve(q, vectors=True, directions=directions)
        if single:
            return frequencies[0], vectors[0]
        return frequencies, vectors

    def infrared_intensities(self, born_charges: ArrayLike) -> np.ndarray:
        """Infrared intensities of the modes at Γ, those that light excites.

        Parameters
        ----------
        born_charges : array_like of float64
            (n, 3, 3) the Born effective charge of each atom of the cell, in
            its order, in e, the field along the rows, such as
            ``DielectricResponse.born_charges``.

        Returns
        -------
        numpy.ndarray
            (3n,) float64 the squared length of the change of the dipole of
            the cell along each normal coordinate, in e²/amu, the modes in
            the order of ``frequencies([0, 0, 0])``; of modes of one
            frequency their sum counts.

        Raises
        ------
        InvalidParameter
            For charges of another shape.
        """
        born = np.asarray(born_charges, dtype=float)
        n = len(self.cell)
        if born.shape != (n, 3, 3) or not np.isfinite(born).all():
            raise InvalidParameter(f"born_charges is ({n}, 3, 3)")
        _, vectors = self.modes([0.0, 0.0, 0.0])
        moving = vectors / np.sqrt(self.__masses)[:, None]
        dipoles = np.einsum("axg,mag->mx", born, moving)
        return (np.abs(dipoles) ** 2).sum(axis=1)

    def group_velocities(
        self, q: ArrayLike, *, symmetry: bool | None = None
    ) -> np.ndarray:
        """Group velocities of the phonons at wave vectors.

        Parameters
        ----------
        q : array_like of float64
            A wave vector or (K, 3) wave vectors, in units of the reciprocal
            lattice vectors of the cell.
        symmetry : bool, optional
            Average the velocities over the rotations of the crystal, found
            by spglib, that keep each wave vector. Default None, which means
            True.

        Returns
        -------
        numpy.ndarray
            (3n, 3) or (K, 3n, 3) float64 Cartesian group velocity of each
            mode in Å/ps, the modes in the order of ``frequencies``; zero for
            modes below 1e-4 THz.

        Raises
        ------
        InvalidParameter
            For wave vectors that are not three numbers each.
        """
        q, single = self.__wave_vectors(q)
        n3 = 3 * len(self.cell)
        out = np.zeros((len(q), n3, 3))
        chunk = max(1, 1_000_000 // n3**2)
        for start in range(0, len(q), chunk):
            part = slice(start, start + chunk)
            frequencies, vectors = self.__solve(q[part], vectors=True)
            out[part] = self._velocities(
                q[part], frequencies, vectors.reshape(-1, n3, n3), symmetry
            )[0]
        return out[0] if single else out

    def _velocities(
        self,
        q: np.ndarray,
        frequencies: np.ndarray,
        vectors: np.ndarray,
        symmetry: bool | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """(K, 3n, 3) the group velocities of the modes at wave vectors
        (K, 3), of frequencies (K, 3n) in THz and polarization vectors (K,
        3n, 3n), and (K, 3, 3n, 3n) the derivative by the Cartesian wave
        vector of the square root of the dynamical matrix between them, both
        in Å/ps; zero for modes without a frequency."""
        e = vectors[:, None]
        between = np.zeros((len(q), 3, *frequencies.shape[1:] * 2), dtype=complex)
        chunk = max(1, 1_000_000 // frequencies.shape[1] ** 2)
        for start in range(0, len(q), chunk):
            part = slice(start, start + chunk)
            moved = self.__derivatives(q[part]) @ e[part].transpose(0, 1, 3, 2)
            between[part] = e[part].conj() @ moved
        velocities = np.einsum("kxmm->kmx", between).real.copy()
        same = np.diff(frequencies, axis=1) < _SAME_VELOCITY
        for k in np.flatnonzero(same.any(axis=1)):
            for modes in np.split(np.arange(same.shape[1] + 1), np.flatnonzero(~same[k]) + 1):  # fmt: skip
                if len(modes) == 1:
                    continue
                # modes of one frequency: the basis in which the derivative
                # along a direction of no symmetry is diagonal
                block = between[k][:, modes[:, None], modes]
                _, turn = np.linalg.eigh(np.tensordot(_APART, block, 1))
                velocities[k, modes] = np.einsum(
                    "im,xij,jm->mx", turn.conj(), block, turn
                ).real
        # v = dω/dk = 2π dν/dk, with ν = c sqrt(λ)
        moving = frequencies > _SAME_VELOCITY
        halves = np.where(moving, frequencies, np.inf)
        velocities *= np.pi * _THZ**2 / halves[..., None]
        cell = _in_periodic_box(self.cell) if self.__sheet else self.cell
        rotations = _rotations(cell, symmetry, masses=self.__masses)
        if len(rotations) > 1:
            inverse = np.linalg.inv(self.__reciprocal)
            for k, wave in enumerate((q - np.round(q)) @ self.__reciprocal):
                # the rotations that keep the wave vector, not moved back by a
                # reciprocal lattice vector
                moves = np.abs((rotations @ wave - wave) @ inverse).max(axis=1)
                velocities[k] = velocities[k] @ rotations[moves < 1e-5].mean(axis=0).T
        sums = halves[:, :, None] + halves[:, None, :]
        return velocities, 2 * np.pi * _THZ**2 * between / sums[:, None]

    def gruneisen(
        self, q: ArrayLike, *, smaller: "Phonons", larger: "Phonons"
    ) -> np.ndarray:
        """Mode Grüneisen parameters: how the frequency of each mode changes
        with the volume, from the phonons of the crystal at a smaller and a
        larger volume.

        Parameters
        ----------
        q : array_like of float64
            A wave vector or (K, 3) wave vectors, in units of the reciprocal
            lattice vectors of the cell.
        smaller, larger : Phonons
            The phonons of the same crystal, its atoms in the same order, in a
            cell of a smaller and of a larger volume, such as from ``phonons``
            of the cell scaled by a little.

        Returns
        -------
        numpy.ndarray
            (3n,) or (K, 3n) float64 mode Grüneisen parameters, -(V/ω) dω/dV,
            of the modes of these phonons in the order of ``frequencies``;
            NaN for modes below 1e-3 THz, the translations.

        Raises
        ------
        InvalidParameter
            For wave vectors that are not three numbers each, or phonons of
            another number of atoms, or whose volumes are not smaller and
            larger than that of these.
        """
        q, single = self.__wave_vectors(q)
        volume = abs(np.linalg.det(self.cell.box.matrix))
        low = abs(np.linalg.det(smaller.cell.box.matrix))
        high = abs(np.linalg.det(larger.cell.box.matrix))
        if len(smaller.cell) != len(self.cell) or len(larger.cell) != len(self.cell):
            raise InvalidParameter(
                "the phonons at other volumes must be of the same atoms"
            )
        if not low < volume < high:
            raise InvalidParameter(
                f"the volumes must be smaller and larger than {volume:.6g} Å³, "
                f"not {low:.6g} and {high:.6g}"
            )
        n3 = 3 * len(self.cell)
        out = np.zeros((len(q), n3))
        for start in range(0, len(q), 512):
            chunk = q[start : start + 512]
            values, vectors = np.linalg.eigh(self.__dynamical(chunk))
            change = larger.__dynamical(chunk) - smaller.__dynamical(chunk)
            frequencies = np.sign(values) * np.sqrt(np.abs(values)) * _THZ
            for k in range(len(chunk)):
                # modes of nearly one frequency, as phonopy takes them: their
                # eigenvalues closer than 1e-4 eV/(Å² amu); the basis in which
                # the change is diagonal
                apart = np.flatnonzero(np.diff(values[k]) >= _SAME_EIGENVALUE) + 1
                for modes in np.split(np.arange(n3), apart):
                    e = vectors[k][:, modes]
                    out[start + k, modes] = np.linalg.eigvalsh(
                        e.conj().T @ change[k] @ e
                    )
            moving = frequencies > _LOWEST
            out[start : start + len(chunk)] = np.where(
                moving,
                -out[start : start + len(chunk)]
                * volume
                / (high - low)
                / (2 * np.where(moving, values, 1.0)),
                np.nan,
            )
        return out[0] if single else out

    def __mesh_counts(self, mesh: int | ArrayLike) -> np.ndarray:
        return _mesh_counts(mesh, self.__sheet)

    def band_structure(
        self,
        path: str | Sequence[Sequence[tuple[str, ArrayLike]]],
        *,
        points: int = 51,
        connected: bool = False,
        parts: bool = False,
    ) -> BandStructure:
        """Phonon frequencies along a path through the Brillouin zone.

        Parameters
        ----------
        path : str or sequence of sequences of (str, array_like)
            "auto" for the standard path of the crystal by its symmetry,
            from seekpath; "sc", "fcc", "bcc" or "hexagonal" for the standard
            path of that lattice, the cell having the axes of its
            conventional cell along x, y and z, or a along x and c along z;
            or the sections of a path, each a sequence of labeled wave
            vectors in units of the reciprocal lattice vectors of the cell,
            joined by straight lines.
        points : int32, optional
            Number of wave vectors on each line, its ends included.
            Default 51.
        connected : bool, optional
            Follow each branch along the path by its polarization vector, so
            that branches that cross stay apart; otherwise the frequencies
            are ascending at each wave vector. Default False.
        parts : bool, optional
            Also find what moves in each mode, as ``mode_parts``. Default False.

        Returns
        -------
        BandStructure
            The wave vectors, their distances along the path, the
            frequencies, the labels of the special points and the parts.
        """
        q, distances, labels, starts = _paths.sample(
            _sections(self.cell, path), points, self.__reciprocal
        )
        directions = _directions(q, int(points))
        moving = self.__parts(q, directions) if parts else None
        if connected:
            frequencies, vectors = self.__solve(q, vectors=True, directions=directions)
            order = _connected(frequencies, vectors, starts, _DEGENERATE)
            frequencies = np.take_along_axis(frequencies, order, axis=1)
            if moving is not None:
                moving = ModeParts(
                    frequencies=frequencies,
                    projected=np.take_along_axis(
                        moving.projected, order[:, :, None], axis=1
                    ),
                    longitudinal=np.take_along_axis(moving.longitudinal, order, axis=1),
                    participation_ratio=np.take_along_axis(
                        moving.participation_ratio, order, axis=1
                    ),
                    elements=moving.elements,
                )
        elif moving is not None:
            frequencies = moving.frequencies
        else:
            frequencies, _ = self.__solve(q, vectors=False, directions=directions)
        return BandStructure(
            q=q,
            distances=distances,
            frequencies=frequencies,
            labels=labels,
            parts=moving,
        )

    def mode_parts(self, q: ArrayLike) -> ModeParts:
        """What moves in each mode at wave vectors: the part of each atom, how
        far the mode is longitudinal, and the fraction of the atoms that take
        part, by which the localized modes of a defect or a glass stand out.

        Parameters
        ----------
        q : array_like of float64
            A wave vector or (K, 3) wave vectors, in units of the reciprocal
            lattice vectors of the cell. The direction of a wave is that of the
            wave vector as given, also outside the first Brillouin zone.

        Returns
        -------
        ModeParts
            The parts of the modes, in the order of ``frequencies(q)``.
        """
        q, single = self.__wave_vectors(q)
        parts = self.__parts(q, None)
        if not single:
            return parts
        return ModeParts(
            frequencies=parts.frequencies[0],
            projected=parts.projected[0],
            longitudinal=parts.longitudinal[0],
            participation_ratio=parts.participation_ratio[0],
            elements=parts.elements,
        )

    def __parts(self, q: np.ndarray, directions: np.ndarray | None) -> ModeParts:
        n = len(self.cell)
        frequencies = np.empty((len(q), 3 * n))
        projected = np.empty((len(q), 3 * n, n))
        longitudinal, ratio = np.empty((2, len(q), 3 * n))
        # a few at a time: the vectors of a large cell take much memory
        chunk = max(1, 2**22 // (3 * n) ** 2)
        for start in range(0, len(q), chunk):
            here = slice(start, start + chunk)
            frequencies[here], vectors = self.__solve(
                q[here],
                vectors=True,
                directions=None if directions is None else directions[here],
            )
            projected[here], longitudinal[here], ratio[here] = _parts(
                q[here], q[here] @ self.__reciprocal, frequencies[here], vectors
            )
        names = None
        if "element" in self.cell.table.columns:
            names = tuple(self.cell.table["element"].cast(pl.String).to_list())
        return ModeParts(
            frequencies=frequencies,
            projected=projected,
            longitudinal=longitudinal,
            participation_ratio=ratio,
            elements=names,
        )

    def unfold(
        self,
        primitive: System,
        path: str | Sequence[Sequence[tuple[str, ArrayLike]]],
        *,
        points: int = 51,
    ) -> UnfoldedPhonons:
        """The phonons of a supercell, such as an alloy or a crystal with a
        defect, unfolded onto a path through the Brillouin zone of a primitive
        cell: at each wave vector of the path every mode of the supercell,
        weighed by the part of it that has the translational symmetry of the
        primitive cell at that wave vector.

        Parameters
        ----------
        primitive : System
            The primitive cell, whose lattice vectors the box of ``cell`` is an
            integer combination of, with its atoms on the sites of the ideal
            crystal; its elements and masses do not count but for "auto". Each
            atom of ``cell`` belongs to the site it is nearest, wherever the
            crystal as a whole lies.
        path : str or sequence of sequences of (str, array_like)
            As ``band_structure``, in the primitive cell: "auto", "sc",
            "fcc", "bcc" or "hexagonal", or the sections of a path in units
            of its reciprocal lattice vectors.
        points : int32, optional
            Number of wave vectors on each line, its ends included.
            Default 51.

        Returns
        -------
        UnfoldedPhonons
            The wave vectors, their distances, the frequencies of the
            supercell, their spectral weights, the part of each element and the
            labels of the special points.

        Raises
        ------
        InvalidParameter
            For a primitive cell without atoms or of which the box of ``cell``
            is not a supercell, two atoms nearest the same site, a path as
            ``band_structure`` refuses it, or fewer than 2 points.
        """
        if len(primitive) == 0:
            raise InvalidParameter("the primitive cell has no atoms")
        if _is_sheet(primitive.box, "phonons") != self.__sheet:
            raise InvalidParameter("the primitive cell of a sheet must be a sheet")
        whole = _supercell_of(self.cell, primitive)
        base = primitive.box.matrix
        site, off = _sites(self.cell, primitive, whole, _reduced(base))
        elements, kind = _elements(self.cell)
        reciprocal = 2 * np.pi * np.linalg.inv(base).T
        q, distances, labels, _ = _paths.sample(
            _sections(primitive, path), points, reciprocal
        )
        directions = _directions(q, int(points)) @ whole.T
        phases = np.exp(1j * (q @ reciprocal) @ off.T)
        cells = round(abs(np.linalg.det(whole)))
        modes = 3 * len(self.cell)
        frequencies = np.empty((len(q), modes))
        weights = np.empty((len(q), modes, kind.max() + 1))
        # a few at a time: the vectors of a large cell take much memory
        chunk = max(1, 2**22 // modes**2)
        for start in range(0, len(q), chunk):
            here = slice(start, start + chunk)
            frequencies[here], vectors = self.__solve(
                q[here] @ whole.T, vectors=True, directions=directions[here]
            )
            weights[here] = _weights(vectors, phases[here], site, kind, cells)
        for k in range(len(q)):
            weights[k] = _shared(frequencies[k], weights[k])
        return UnfoldedPhonons(
            q=q,
            distances=distances,
            frequencies=frequencies,
            weights=weights.sum(axis=2),
            projected=weights[:, :, : len(elements)],
            elements=elements,
            labels=labels,
        )

    def irreps(self, q: ArrayLike) -> PhononIrreps:
        """The irreducible representations of the modes at a wave vector: how
        many modes have each frequency by symmetry and how they turn into each
        other under the operations that keep the wave vector; at Γ also their
        Mulliken labels and which of them light can excite or scatter from.

        Parameters
        ----------
        q : array_like of float64
            (3,) a wave vector in units of the reciprocal lattice vectors of
            the cell.

        Returns
        -------
        PhononIrreps
            The representations in the order of their frequencies, those of the
            dynamical matrix averaged over the operations.

        Raises
        ------
        InvalidParameter
            For a wave vector that is not three numbers, or a cell that is not
            primitive.
        """
        q, single = self.__wave_vectors(q)
        if not single:
            raise InvalidParameter("irreps takes one wave vector")
        if np.abs(q - np.round(q)).max() < 1e-5:  # Γ
            q = np.zeros((1, 3))
        cell = _in_periodic_box(self.cell) if self.__sheet else self.cell
        scale = np.abs(self.force_constants).max() / self.__masses.min()
        return _irreps(cell, q[0], self.__dynamical(q)[0], self.__masses, scale)

    def displace(
        self,
        q: ArrayLike,
        mode: int | ArrayLike,
        amplitude: float | ArrayLike,
        *,
        phase: float | ArrayLike = 0.0,
        supercell: int | ArrayLike | None = None,
    ) -> System:
        """A supercell with its atoms displaced along a mode, or along the sum
        of several.

        Parameters
        ----------
        q : array_like of float64
            (3,) the wave vector of the mode, or (K, 3) those of K modes, in
            units of the reciprocal lattice vectors of the cell.
        mode : int32 or array_like
            The mode, or K of them, by its place in ``frequencies(q)``, from 0.
        amplitude : float64 or array_like
            How far in Å the atom that moves most along the mode goes from its
            place; one number, or one for each mode.
        phase : float64 or array_like, optional
            The phase of the wave in radians, one number or one for each mode;
            from 0 to 2π it goes through one period of the vibration, the wave
            running against the wave vector, and from 0 to -2π along it.
            Default 0.
        supercell : int32 or array_like, optional
            As that of ``phonons``. Default the fewest repeats of the cell along
            each of its vectors, up to 24, that hold whole waves.

        Returns
        -------
        System
            The supercell, its atoms cell by cell in the order of ``cell`` with
            all its columns, and how far each is from its place in the column
            ``displacement``, (N, 3) float64 in Å.

        Raises
        ------
        InvalidParameter
            For wave vectors that are not three numbers each, a mode that is
            not an integer from 0 to 3n - 1, amplitudes or phases that are not
            finite, numbers of them that do not match, or a supercell that does
            not hold whole waves.
        """
        q, _ = self.__wave_vectors(q)
        mode = np.asarray(mode)
        n = len(self.cell)
        if (
            not np.issubdtype(mode.dtype, np.integer)
            or mode.size == 0
            or not ((mode >= 0) & (mode < 3 * n)).all()
        ):
            raise InvalidParameter(f"mode must be an integer from 0 to {3 * n - 1}")
        try:
            amplitude = np.asarray(amplitude, dtype=float)
            phase = np.asarray(phase, dtype=float)
            count = np.broadcast_shapes(
                (len(q),), mode.shape, amplitude.shape, phase.shape
            )
            q = np.broadcast_to(q, (*count, 3))
        except ValueError:
            raise InvalidParameter(
                "q, mode, amplitude and phase must be of one mode or of the same "
                "number of modes"
            ) from None
        if not np.isfinite(amplitude).all() or not np.isfinite(phase).all():
            raise InvalidParameter("amplitude and phase must be finite")
        mode, amplitude, phase = (
            np.broadcast_to(x, count) for x in (mode, amplitude, phase)
        )
        if supercell is None:
            supercell = _repeating(q)
        matrix = (_sheet_supercell if self.__sheet else _supercell_matrix)(supercell)
        waves = q @ matrix.T
        if np.abs(waves - np.round(waves)).max() > 1e-4:
            raise InvalidParameter("the supercell does not hold whole waves of q")
        repeats = _lattice_points(matrix)
        moved = np.zeros((len(repeats), n, 3))
        for wave, m, size, angle in zip(q, mode, amplitude, phase):
            along = self.__pattern(wave, int(m))
            # the largest displacement of each atom over a period, half the long
            # axis of its ellipse
            squared = (np.abs(along) ** 2).sum(axis=1)
            reach = np.sqrt((squared + np.abs((along**2).sum(axis=1))) / 2)
            turn = np.exp(1j * (2 * np.pi * repeats @ wave + angle))
            moved += size / reach.max() * (turn[:, None, None] * along).real
        made = _supercell(self.cell, matrix)
        moved = moved.reshape(-1, 3)
        return made.with_columns(
            positions=made["positions"] + moved, displacement=moved
        )

    def thermal_supercells(
        self,
        temperature: float,
        *,
        count: int = 1,
        quantum: bool = True,
        seed: int | None = None,
    ) -> list[System]:
        """Supercells with the atoms displaced at random as in the harmonic
        crystal at a temperature, in the supercell of the force constants.

        Parameters
        ----------
        temperature : float64
            Temperature in K; 0 for the zero point motion alone.
        count : int32, optional
            The number of random patterns, each giving two supercells: the
            displacements and their opposites. Default 1.
        quantum : bool, optional
            Quantum statistics, or classical ones when False. Default True.
        seed : int64, optional
            Seed of the random displacements. Default None, a new one each time.

        Returns
        -------
        list of System
            The supercells, with the columns of the cell, the atoms of each cell
            of the supercell in the order of the cell. The center of the atoms
            does not move.

        Raises
        ------
        InvalidParameter
            For a negative temperature, or 0 K with classical statistics, a
            count that is not a positive integer, a supercell of one atom, or
            imaginary frequencies at the wave vectors of the supercell.
        """
        if not (np.isfinite(temperature) and temperature >= 0):
            raise InvalidParameter(
                f"temperature must not be negative, not {temperature!r}"
            )
        if temperature == 0 and not quantum:
            raise InvalidParameter("classical atoms do not move at 0 K")
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 1
        ):
            raise InvalidParameter(f"count must be a positive integer, not {count!r}")
        big = _supercell(self.cell, self.supercell)
        if len(big) < 2:
            raise InvalidParameter("the supercell must hold two atoms or more")
        moved = _translated(self.cell, self.supercell)
        density = _Gaussian(
            _expanded(self.force_constants, moved),
            np.tile(self.__masses, len(moved)),
            float(temperature),
            bool(quantum),
        )
        if not density.stable:
            raise InvalidParameter(
                f"imaginary frequencies down to {density.frequencies[0]:.3g} THz: the "
                "atoms of an unstable harmonic crystal have no places"
            )
        moves = density.draw(np.random.default_rng(seed), int(count))
        return [big.with_columns(positions=big["positions"] + move) for move in moves]

    def __pattern(self, q: np.ndarray, mode: int) -> np.ndarray:
        """(n, 3) complex displacements of the atoms of the first cell in a mode,
        those of the cell at R turned by exp(i q · R): of modes of one frequency
        those of ``_aligned``, and real where the wave is its own opposite."""
        n = len(self.cell)
        places = np.repeat(self.cell["positions"], 3, axis=0)
        phases = np.exp(1j * places @ (q @ self.__reciprocal))
        matrix = phases[:, None] * self.__dynamical(q[None])[0] * phases.conj()
        if np.abs(2 * q - np.round(2 * q)).max() < 1e-9:
            matrix = matrix.real
        values, vectors = np.linalg.eigh(matrix)
        frequencies = np.sign(values) * np.sqrt(np.abs(values)) * _THZ
        group = np.cumsum(np.concatenate([[0], np.diff(frequencies) > _DEGENERATE]))
        same = np.flatnonzero(group == group[mode])
        vector = _aligned(vectors[:, same])[mode - same[0]]
        return vector.reshape(n, 3) / np.sqrt(self.__masses)[:, None]

    def __on_mesh(self, mesh, vectors: bool, stable: bool):
        q = _mesh(mesh)
        frequencies, modes = self.__solve(q, vectors=vectors)
        lowest = frequencies.min()
        if stable and lowest < _IMAGINARY:
            raise InvalidParameter(
                f"imaginary frequencies down to {lowest:.3g} THz: the crystal is "
                f"not stable, or the supercell is too small"
            )
        return q, frequencies, modes

    def dos(
        self,
        mesh: int | ArrayLike = 20,
        *,
        frequencies: ArrayLike | None = None,
        sigma: float | None = None,
        projected: bool = False,
    ) -> PhononDOS:
        """The phonon density of states, by the tetrahedron method or with
        Gaussians.

        Parameters
        ----------
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of
            a mesh through Γ. Default 20.
        frequencies : array_like of float64, optional
            The frequencies in THz at which to give the density. Default 501
            from 0, or a little below the lowest imaginary frequency, to a
            little above the highest.
        sigma : float64, optional
            Width in THz of a Gaussian for each mode; by default the
            tetrahedron method.
        projected : bool, optional
            Also give the part of each atom of the cell. Default False.

        Returns
        -------
        PhononDOS
            The frequencies and the density of states per atom.

        Raises
        ------
        InvalidParameter
            For a mesh or a sigma that is not positive.
        """
        if sigma is not None and not sigma > 0:
            raise InvalidParameter(f"sigma must be positive, not {sigma!r}")
        counts = self.__mesh_counts(mesh)
        _, values, modes = self.__on_mesh(counts, vectors=projected, stable=False)
        if frequencies is None:
            low = min(0.0, 1.05 * values.min() if values.min() < _IMAGINARY else 0.0)
            grid = np.linspace(low, 1.05 * values.max(), 501)
        else:
            grid = np.asarray(frequencies, dtype=float).reshape(-1)
        n = len(self.cell)
        weights = None
        if projected:
            weights = (np.abs(modes) ** 2).sum(axis=3)  # (K, 3n, n)
        dos = np.zeros(len(grid))
        parts = np.zeros((len(grid), n)) if projected else None
        if sigma is not None:
            for k in range(len(values)):
                g = np.exp(-0.5 * ((grid[:, None] - values[k][None]) / sigma) ** 2)
                g /= sigma * np.sqrt(2 * np.pi)
                dos += g.sum(axis=1)
                if projected:
                    parts += g @ weights[k]
            count = len(values)
        else:
            tetrahedra = _tetrahedra(counts, self.__reciprocal)
            for band in range(3 * n):
                for start in range(0, len(tetrahedra), 4096):
                    corners = tetrahedra[start : start + 4096]
                    g = _tetrahedron_dos(values[corners, band], grid)
                    dos += g.sum(axis=0)
                    if projected:
                        parts += g.T @ weights[corners, band].mean(axis=1)
            count = len(tetrahedra)
        return PhononDOS(
            frequencies=grid,
            dos=dos / (count * n),
            projected=None if parts is None else parts / count,
        )

    def thermal_displacements(
        self, temperatures: ArrayLike, *, mesh: int | ArrayLike = 20
    ) -> np.ndarray:
        """The thermal displacements of the atoms of the cell: the mean of the
        products of their displacements along each pair of axes, by sums over
        the modes on a mesh.

        Parameters
        ----------
        temperatures : array_like of float64
            Temperatures in K, not negative.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of
            a mesh through Γ. Default 20.

        Returns
        -------
        numpy.ndarray
            (T, n, 3, 3) float64 mean products of the displacements of each
            atom along x, y and z, in Å², with the zero point motion; the
            diagonal is the mean square displacement along each axis. Modes
            below 1e-3 THz, the translations of the crystal, are left out.

        Raises
        ------
        InvalidParameter
            For a negative temperature, a mesh that is not positive, or
            imaginary frequencies on the mesh.
        """
        temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
        if temperatures.ndim != 1 or not (temperatures >= 0).all():
            raise InvalidParameter("temperatures must not be negative")
        _, values, vectors = self.__on_mesh(
            self.__mesh_counts(mesh), vectors=True, stable=True
        )
        moving = values > _LOWEST
        omega = 2 * np.pi * np.where(moving, values, 1.0)  # rad/ps
        quanta = units.PLANCK * np.where(moving, values, 1.0)  # eV
        hbar = units.PLANCK / (2 * np.pi)  # eV ps
        n = len(self.cell)
        out = np.zeros((len(temperatures), n, 3, 3))
        # e e* of each mode and atom: (K, 3n, n, 3, 3)
        products = np.einsum("kmax,kmay->kmaxy", vectors, vectors.conj()).real
        for t, temperature in enumerate(temperatures):
            if temperature > 0:
                # 1/(e^x - 1), without overflow where x is large
                x = quanta / (units.BOLTZMANN * temperature)
                occupation = np.exp(-x) / -np.expm1(-x)
            else:
                occupation = np.zeros_like(quanta)
            # hbar (n + 1/2) / omega, in eV ps², per mass in amu: Å² from
            # the factor of eV in amu Å²/ps²
            weight = np.where(moving, hbar * (occupation + 0.5) / omega, 0.0)
            out[t] = np.einsum("km,kmaxy->axy", weight, products)
        out /= len(values) * self.__masses[None, :, None, None]
        return out / units.AMU_A2_PER_PS2_TO_EV

    def thermal(
        self, temperatures: ArrayLike, *, mesh: int | ArrayLike = 20
    ) -> ThermalProperties:
        """Harmonic thermodynamic properties of the vibrations, by sums over
        the modes on a mesh.

        Parameters
        ----------
        temperatures : array_like of float64
            Temperatures in K, not negative.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of
            a mesh through Γ. Default 20.

        Returns
        -------
        ThermalProperties
            Free energy, energy, entropy and heat capacity per atom; modes
            below 1e-3 THz, the translations of the crystal, are left out.

        Raises
        ------
        InvalidParameter
            For a negative temperature, a mesh that is not positive, or
            imaginary frequencies on the mesh.
        """
        temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
        if temperatures.ndim != 1 or not (temperatures >= 0).all():
            raise InvalidParameter("temperatures must not be negative")
        _, values, _ = self.__on_mesh(
            self.__mesh_counts(mesh), vectors=False, stable=True
        )
        quanta = units.PLANCK * values[values > _LOWEST]  # eV
        count = values.size / (3 * len(self.cell))  # wave vectors per atom
        kt = units.BOLTZMANN * temperatures
        free, energy, entropy, capacity = [], [], [], []
        for t in kt:
            if t == 0:
                free.append(0.5 * quanta.sum())
                energy.append(0.5 * quanta.sum())
                entropy.append(0.0)
                capacity.append(0.0)
                continue
            x = quanta / t
            occupation = 1.0 / np.expm1(x)
            free.append((0.5 * quanta + t * np.log(-np.expm1(-x))).sum())
            energy.append((quanta * (0.5 + occupation)).sum())
            entropy.append(
                units.BOLTZMANN * (x * occupation - np.log(-np.expm1(-x))).sum()
            )
            capacity.append(
                units.BOLTZMANN * (x**2 * occupation * (1 + occupation)).sum()
            )
        scale = 1.0 / (count * len(self.cell))
        return ThermalProperties(
            temperatures=temperatures,
            free_energy=np.array(free) * scale,
            energy=np.array(energy) * scale,
            entropy=np.array(entropy) * scale,
            heat_capacity=np.array(capacity) * scale,
        )


def _supercell(cell: System, matrix: np.ndarray) -> System:
    repeats = _lattice_points(matrix)
    positions = (repeats @ cell.box.matrix)[:, None, :] + cell["positions"][None]
    table = pl.concat([cell.table] * len(repeats)).with_columns(
        pl.Series("positions", positions.reshape(-1, 3), dtype=pl.Array(pl.Float64, 3))
    )
    box = Box(matrix @ cell.box.matrix, origin=cell.box.origin, pbc=cell.box.pbc)
    return System(table=table, box=box)


def _kept(
    operations: _Operations | None, matrix: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The rotations, Cartesian rotations, atoms and shifts of the symmetry
    operations that map the supercell onto itself, the only ones that relate
    its force constants; the identity alone without operations."""
    if operations is None:
        return (
            np.eye(3, dtype=np.int64)[None],
            np.eye(3)[None],
            np.arange(n)[None],
            np.zeros((1, n, 3), dtype=np.int64),
        )
    keep = _keeping(operations.rotations, matrix)
    return (
        operations.rotations[keep],
        operations.cartesian[keep],
        operations.atoms[keep],
        operations.shifts[keep],
    )


def _moves(
    cartesian: np.ndarray, atoms: np.ndarray
) -> list[tuple[int, np.ndarray, list[int], list[int]]]:
    """The moves of finite displacements: for one atom a of each set of
    atoms that the operations make equivalent, the operations that keep it
    in place, the fewest axes whose images under them span space, and for
    each axis an operation of them that turns it around, or -1 where none
    does and a moves by minus the displacement too."""

    def rank(vectors: list) -> int:
        return int(np.linalg.matrix_rank(np.array(vectors), tol=1e-6)) if vectors else 0

    moves = []
    done = np.zeros(atoms.shape[1], dtype=bool)
    for a in range(atoms.shape[1]):
        if done[a]:
            continue
        site = np.flatnonzero(atoms[:, a] == a)
        # the axes to move along: each adds directions to the span of the others
        axes, span = [], []
        for alpha in range(3):
            images = list(cartesian[site, :, alpha])
            if rank(span + images) > rank(span):
                axes.append(alpha)
                span += images
        flips = []
        for alpha in axes:
            flip = [k for k in site if cartesian[k, alpha, alpha] < -1 + 1e-6]
            flips.append(int(flip[0]) if flip else -1)
        moves.append((a, site, axes, flips))
        done[np.unique(atoms[:, a])] = True
    return moves


def _displaced_forces(
    cell: System,
    calculator: Calculator,
    matrix: np.ndarray,
    displacement: float,
    operations: _Operations | None = None,
) -> np.ndarray:
    """(n, n S, 3, 3) force constants by central differences of the forces
    on the atoms of the supercell. Without symmetry operations each atom of
    the first cell moves along x, y and z by plus and minus displacement.
    With them, one atom of each set of equivalent atoms moves, along the
    fewest axes whose images under the operations that keep it in place
    span space, and only by plus displacement where such an operation turns
    the axis around; the forces of the other moves are images of these."""
    big = _supercell(cell, matrix)
    positions = big["positions"]
    n, size = len(cell), len(big)
    rotations, cartesian, atoms, shifts = _kept(operations, matrix, n)
    repeats = _lattice_points(matrix)
    found = {tuple(r): k for k, r in enumerate(repeats.tolist())}
    inverse = np.linalg.inv(matrix)

    def image(k: int, a: int) -> np.ndarray:
        """(n S,) the atom of the supercell that operation k takes each atom
        to, the image of atom a moved back into the first cell."""
        lattice = (repeats @ rotations[k].T)[:, None, :] + shifts[k] - shifts[k, a]
        fractional = lattice.reshape(-1, 3) @ inverse
        inside = np.round((fractional - np.floor(fractional + 1e-9)) @ matrix)
        cells = np.array([found[tuple(r)] for r in inside.astype(int).tolist()])
        return cells * n + np.tile(atoms[k], len(repeats))

    def forces(a: int, alpha: int, sign: float) -> np.ndarray:
        moved = positions.copy()
        moved[a, alpha] += sign * displacement
        return calculator.compute(big.with_columns(positions=moved), ("forces",)).forces

    constants = np.zeros((n, size, 3, 3))
    for a, site, axes, flips in _moves(cartesian, atoms):
        directions, responses = [], []
        for alpha, flip in zip(axes, flips):
            plus = forces(a, alpha, 1.0)
            if flip >= 0:
                minus = np.empty_like(plus)
                minus[image(flip, a)] = plus @ cartesian[flip].T
            else:
                minus = forces(a, alpha, -1.0)
            response = -(plus - minus) / (2 * displacement)  # row alpha of each 3 x 3
            for k in site:
                directions.append(cartesian[k, :, alpha])
                moved = np.empty_like(response)
                moved[image(k, a)] = response @ cartesian[k].T
                responses.append(moved)
        constants[a] = np.einsum(
            "am,mjb->jab", np.linalg.pinv(np.array(directions)), np.array(responses)
        )
        # the atoms equivalent to a: images of its force constants
        for b in np.unique(atoms[:, a]):
            if b != a:
                k = np.flatnonzero(atoms[:, a] == b)[0]
                rotation = cartesian[k]
                constants[b, image(k, a)] = rotation @ constants[a] @ rotation.T
    return constants


def _symmetrized(constants: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Force constants made symmetric in the two atoms and summing to zero
    over the atoms of the supercell, so that a translation costs nothing."""
    n = constants.shape[0]
    repeats = _lattice_points(matrix)
    # the pair (b in cell L, a in cell 0) is the pair (a in cell -L, b in cell 0)
    fractional = -repeats @ np.linalg.inv(matrix)
    opposite = np.round((fractional - np.floor(fractional + 1e-9)) @ matrix).astype(int)
    found = {tuple(r): k for k, r in enumerate(repeats.tolist())}
    index = np.array([found[tuple(r)] for r in opposite.tolist()])
    j = np.arange(constants.shape[1])
    other = index[j // n][None, :] * n + np.arange(n)[:, None]  # (n, M)
    partner = j % n
    constants = constants.copy()
    for _ in range(10):
        transposed = constants[partner[None, :], other].transpose(0, 1, 3, 2)
        constants = 0.5 * (constants + transposed)
        constants[np.arange(n), np.arange(n)] -= constants.sum(axis=1)
    return constants


def phonons(
    system: System,
    calculator: Calculator,
    *,
    supercell: int | ArrayLike | None = None,
    displacement: float = 0.01,
    symmetry: bool | None = None,
) -> Phonons:
    """Harmonic phonons of a crystal, from the forces on atoms displaced in
    a supercell.

    Parameters
    ----------
    system : System
        The cell of the crystal, periodic in every direction, or of a sheet,
        periodic along two vectors in the x-y plane and not along a third
        along z, with atoms at rest (relax it first); best its primitive
        cell. Each atom needs an element or a mass.
    calculator : Calculator
        Computes the forces.
    supercell : int32 or array_like, optional
        Repeats of the cell along its vectors, one or three, or a (3, 3)
        integer matrix whose rows times the vectors of the cell are the
        vectors of the supercell; a sheet repeats along its plane only, and
        one integer means both of its vectors. Default the supercell nearest
        a cube that is at least twice the cutoff of the calculator thick in
        every direction, nearest a square across the plane for a sheet.
    displacement : float64, optional
        Displacement of the atoms in Å. Default 0.01.
    symmetry : bool, optional
        Move only the atoms and along the directions that the symmetry of
        the cell, found by spglib, does not relate to others. Default None,
        which means True.

    Returns
    -------
    Phonons
        The force constants, which give frequencies, polarization vectors,
        band structures, densities of states and thermal properties.

    Raises
    ------
    InvalidParameter
        If the box is neither periodic nor that of a sheet, there are no
        atoms, an atom has no mass, the calculator does not compute forces,
        the supercell is not
        positive integers or a matrix of them with a positive determinant,
        the displacement is not positive, or symmetry is True without
        spglib.
    """
    return _phonons(system, calculator, supercell, displacement, symmetry)


def _phonons(
    system: System,
    calculator: Calculator,
    supercell: int | ArrayLike | None,
    displacement: float,
    symmetry: bool | None,
    reference: System | None = None,
) -> Phonons:
    """The phonons of ``phonons``, the periodic images of the force
    constants picked by the geometry of reference."""
    if len(system) == 0:
        raise InvalidParameter(
            "phonons need a box periodic in every direction with atoms"
        )
    sheet = _is_sheet(system.box, "phonons")
    if not displacement > 0:
        raise InvalidParameter(f"displacement must be positive, not {displacement!r}")
    if "forces" not in calculator.implemented:
        raise InvalidParameter(f"{type(calculator).__name__} does not compute forces")
    masses = _masses(system)
    # the cell with the moments that the calculator holds
    cell = _with_moments(system, calculator)
    if supercell is None:
        choose = _default_sheet_supercell if sheet else _default_supercell
        matrix = choose(system.box.matrix, 2 * calculator.cutoff)
    else:
        matrix = _sheet_supercell(supercell) if sheet else _supercell_matrix(supercell)
    operations = _symmetry(_in_periodic_box(cell) if sheet else cell, symmetry)
    constants = _displaced_forces(system, calculator, matrix, displacement, operations)
    return Phonons(
        cell, matrix, _symmetrized(constants, matrix), masses, reference=reference
    )
