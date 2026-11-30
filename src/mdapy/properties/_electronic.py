# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electronic structure of a crystal from the DFT calculator: the bands
along a path through the Brillouin zone and the density of states, at the
density of the self-consistent field."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy.calculators._base import Calculator
from mdapy.core.box import Box
from mdapy.core.mesh import TriangleMesh
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties import _paths
from mdapy.properties._phonons import (
    _kinds,
    _mesh,
    _read_only,
    _repeat,
    _tetrahedra,
    _tetrahedron_density,
    primitive_cell,
)

# the largest distance in 1/Å (with 2 pi) between neighbours of the default
# mesh of the density of states along each reciprocal lattice vector
_SPACING = 0.15
# number of energies of the density of states by default
_ENERGIES = 1001
# the largest number of pairs of a tetrahedron and an energy inside it at a
# time
_PAIRS = 1 << 21


@dataclass(frozen=True)
class ElectronicBandStructure:
    """The energies of the electrons along a path through the Brillouin zone.

    Attributes
    ----------
    k : numpy.ndarray
        (P, 3) float64 wave vectors in units of the reciprocal lattice vectors
        of the cell.
    distances : numpy.ndarray
        (P,) float64 distance of each wave vector along the path, in 1/Å.
    energies : numpy.ndarray
        (S, P, B) float64 energies in eV relative to ``fermi``, ascending at
        each wave vector; S = 2 with spin, up then down, else 1.
    fermi : float64
        The Fermi level of the self-consistent field in eV; with fixed
        occupations its highest occupied level. ``energies + fermi`` are the
        eigenvalues.
    labels : tuple of (float64, str)
        The distance and the label of each special point; two points that
        meet at a break of the path share a label such as "U|K".
    """

    k: np.ndarray
    distances: np.ndarray
    energies: np.ndarray
    fermi: float
    labels: tuple[tuple[float, str], ...]

    def __post_init__(self):
        _read_only(self.k, self.distances, self.energies)


@dataclass(frozen=True)
class ElectronicDOS:
    """The electronic density of states of the cell.

    Attributes
    ----------
    energies : numpy.ndarray
        (F,) float64 energies in eV relative to ``fermi``.
    dos : numpy.ndarray
        (S, F) float64 states per eV of the cell; S = 2 with spin, up then
        down, else 1 with both spins together. Below the Fermi level it
        integrates to the number of electrons, to the accuracy of the mesh.
    fermi : float64
        The Fermi level of the self-consistent field in eV; with fixed
        occupations its highest occupied level.
    mesh : numpy.ndarray
        (3,) int32 number of wave vectors along each reciprocal lattice
        vector.
    """

    energies: np.ndarray
    dos: np.ndarray
    fermi: float
    mesh: np.ndarray

    def __post_init__(self):
        _read_only(self.energies, self.dos, self.mesh)


@dataclass(frozen=True)
class VolumetricField(Result):
    """A field on the grid of the DFT over the box.

    Attributes
    ----------
    values : numpy.ndarray
        (n1, n2, n3) float64 values, ``values[i, j, k]`` at the point
        origin + (i / n1) a + (j / n2) b + (k / n3) c of the box of vectors
        a, b and c.
    box : Box
        The box the grid divides, periodic along a, b and c.
    unit : str
        The unit of the values.
    """

    values: np.ndarray
    box: Box
    unit: str

    def integral(self) -> float:
        """The integral of the field over the box: the mean of its values
        times the volume, in the unit times Å³ (electrons of a density)."""
        return float(self.values.mean() * self.box.volume)

    def isosurface(self, level: float) -> TriangleMesh:
        """The surface where the field crosses a level.

        Parameters
        ----------
        level : float64
            The value of the field on the surface, in its unit.

        Returns
        -------
        TriangleMesh
            The triangles of the surface in the box, across its periodic
            boundaries, their normals pointing to lower values.

        Raises
        ------
        InvalidParameter
            For a level that is not finite.
        """
        from mdapy.analysis import isosurface

        # isosurface takes the values at the centers of the cells of a grid:
        # those of this one are at their corners, half a cell lower
        counts = np.array(self.values.shape, dtype=float)
        half = 0.5 * (self.box.matrix / counts[:, None]).sum(axis=0)
        cells = Box(self.box.matrix, origin=self.box.origin - half, pbc=True)
        return isosurface(self.values, cells, level)

    def planar_average(self, axis: int | str = 2) -> tuple[np.ndarray, np.ndarray]:
        """The field averaged over each plane of the grid that the other two
        box vectors span, along one box vector.

        Parameters
        ----------
        axis : int32 or str, optional
            The box vector along which, 0, 1, 2 or x, y, z. Default z.

        Returns
        -------
        tuple of numpy.ndarray
            (n,) float64 the distance of each plane from the origin across
            the planes, in Å, and (n,) float64 the mean of the field on it.

        Raises
        ------
        InvalidParameter
            For an axis that is not 0, 1, 2, x, y or z.
        """
        from mdapy.build._defects import _axis

        k = _axis(axis)
        values = self.values.mean(axis=tuple(a for a in range(3) if a != k))
        normal = np.linalg.inv(self.box.matrix).T[k]
        spacing = 1.0 / float(np.linalg.norm(normal)) / len(values)
        return np.arange(len(values)) * spacing, values


class ElectronicStructure:
    """The electronic structure of a crystal at the density of its
    self-consistent field.

    Made by ``electronic_structure``. Wave vectors are in units of the
    reciprocal lattice vectors of the cell: k = (h, k, l) is h b1 + k b2 +
    l b3 with a_i · b_j = 2π δ_ij.

    Attributes
    ----------
    system : System
        The crystal.
    fermi : float64
        The Fermi level of the self-consistent field in eV; with fixed
        occupations its highest occupied level.
    spins : int32
        2 with spin, else 1.
    bands : int32
        Number of bands of the self-consistent field at each wave vector.
    """

    def __init__(self, system: System, calculator: Calculator):
        from mdapy.calculators._dft.calculator import DFT

        if not isinstance(calculator, DFT):
            raise InvalidParameter(
                f"the electronic structure needs the calculator DFT, not {calculator!r}"
            )
        self.__calculator = calculator
        self.__fixed = calculator._fixed_density(system)
        self.system = system
        self.fermi = float(self.__fixed["fermi"])
        self.spins = int(self.__fixed["spins"])
        self.bands = int(self.__fixed["bands"])

    def __repr__(self) -> str:
        atoms = f"{len(self.system)} atom" + ("s" if len(self.system) > 1 else "")
        return f"ElectronicStructure({atoms}, {self.spins} spin, {self.bands} bands)"

    def energies(self, k: ArrayLike, *, bands: int | None = None) -> np.ndarray:
        """The energies of the electrons at wave vectors.

        Parameters
        ----------
        k : array_like of float64
            (K, 3) wave vectors, or one (3,).
        bands : int32, optional
            Number of bands, from the lowest. Default that of the
            self-consistent field.

        Returns
        -------
        numpy.ndarray
            (S, K, B) float64 energies in eV relative to ``fermi``, ascending
            at each wave vector; (S, B) for one wave vector.

        Raises
        ------
        InvalidParameter
            For wave vectors that do not have 3 values, or bands that are
            not positive.
        CalculationFailed
            If a band does not converge.
        """
        k = np.asarray(k, dtype=float)
        single = k.ndim == 1
        k = np.atleast_2d(k)
        if k.ndim != 2 or k.shape[1] != 3 or len(k) == 0:
            raise InvalidParameter("wave vectors must be (K, 3) or (3,)")
        if bands is not None and int(bands) < 1:
            raise InvalidParameter(f"bands must be at least 1, not {bands!r}")
        e = self.__calculator._bands(self.__fixed, k, bands) - self.fermi
        return e[:, 0] if single else e

    def band_structure(
        self,
        path: str | Sequence[Sequence[tuple[str, ArrayLike]]],
        *,
        points: int = 51,
        bands: int | None = None,
    ) -> ElectronicBandStructure:
        """The energies of the electrons along a path through the Brillouin
        zone.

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
        bands : int32, optional
            Number of bands, from the lowest. Default that of the
            self-consistent field.

        Returns
        -------
        ElectronicBandStructure
            The wave vectors, their distances along the path, the energies
            relative to the Fermi level, the Fermi level and the labels of
            the special points.

        Raises
        ------
        ImportError
            For path "auto" without seekpath.
        InvalidParameter
            For a path that is none of these, fewer than 2 points, or bands
            that are not positive.
        CalculationFailed
            If a band does not converge.
        """
        if path == "auto":
            sections = _paths.auto_path(self.system, _kinds(self.system))
        elif isinstance(path, str):
            sections = _paths.standard_path(
                self.system.box.matrix, primitive_cell(self.system).box.matrix, path
            )
        else:
            sections = _paths.given_path(path)
        k, distances, labels, _ = _paths.sample(
            sections, points, self.__fixed["reciprocal"]
        )
        return ElectronicBandStructure(
            k=k,
            distances=distances,
            energies=self.energies(k, bands=bands),
            fermi=self.fermi,
            labels=labels,
        )

    def density(self) -> VolumetricField:
        """The density of the valence electrons of the self-consistent field,
        both spins, with the augmentation charges of ultrasoft and PAW
        pseudopotentials.

        Returns
        -------
        VolumetricField
            Electrons per Å³ on the grid of the density; its integral is the
            number of valence electrons.
        """
        from mdapy.calculators._dft.calculator import BOHR

        rho = np.asarray(self.__fixed["density"])
        total = rho.sum(axis=0) if self.spins == 2 else rho
        return self.__field(total / BOHR**3, "e/Å^3")

    def magnetization(self) -> VolumetricField:
        """The magnetization density, spin up less spin down, of the
        self-consistent field.

        Returns
        -------
        VolumetricField
            Bohr magnetons per Å³ on the grid of the density; its integral is
            the magnetization of the cell.

        Raises
        ------
        InvalidParameter
            For a field without spin.
        """
        if self.spins != 2:
            raise InvalidParameter("the field has no spin: DFT(magmoms=...) gives one")
        from mdapy.calculators._dft.calculator import BOHR

        rho = np.asarray(self.__fixed["density"])
        return self.__field((rho[0] - rho[1]) / BOHR**3, "muB/Å^3")

    def electrostatic_potential(self) -> VolumetricField:
        """The electrostatic potential energy of an electron in the
        self-consistent field: the Hartree potential of the valence electrons
        and the local part of the pseudopotentials, the potential that the
        eigenvalues and the Fermi level are measured in, without exchange and
        correlation; with the dipole correction of the calculator, its
        sawtooth too.

        Returns
        -------
        VolumetricField
            eV on the grid of the density, of the zero of the eigenvalues:
            the Hartree potential averages to zero over the cell.
        """
        from mdapy.calculators._dft import dipole as dipoles
        from mdapy.calculators._dft import loader, scf
        from mdapy.calculators._dft.calculator import HARTREE

        fixed = self.__fixed
        cell = np.asarray(fixed["cell"], dtype=float)
        grid = tuple(fixed["grid"])
        _dft = loader.module()
        miller, _, _, _ = _dft.sphere(
            cell, [0.0, 0.0, 0.0], fixed["density_cutoff"], grid
        )
        local_f = np.ascontiguousarray(
            scf.form_factors(cell, fixed["pseudos"], miller)[0]
        )
        kinds = np.ascontiguousarray(fixed["kinds"], dtype=np.int32)
        local = _dft.structure_sum(
            np.ascontiguousarray(miller, dtype=np.int32),
            np.ascontiguousarray(fixed["positions"], dtype=float),
            kinds, np.ones(len(kinds)), local_f,
        )  # fmt: skip
        rho = np.asarray(fixed["density"])
        total = rho.sum(axis=0) if self.spins == 2 else rho
        index = tuple(np.mod(miller, grid).T)
        components = np.fft.fftn(total)[index] / total.size
        g2 = np.square(miller @ (2 * math.pi * np.linalg.inv(cell).T)).sum(axis=1)
        hartree = np.zeros(len(miller), dtype=complex)
        hartree[g2 > 0] = 4 * math.pi * components[g2 > 0] / g2[g2 > 0]
        box = np.zeros(grid, dtype=complex)
        box[index] = hartree + local
        potential = np.fft.ifftn(box).real * box.size
        if fixed["dipole"] is not None:
            axis, start, width = fixed["dipole"]
            charges = [fixed["pseudos"][k].valence for k in kinds]
            ions = dipoles.ions(fixed["positions"], charges, axis, start, width)
            field = dipoles.field_of(total, cell, axis, start, width, ions)
            potential += dipoles.potential(cell, grid, axis, start, width, field)
        return self.__field(potential * HARTREE, "eV")

    def work_function(self, axis: int | str | None = None) -> np.ndarray:
        """The work function of a slab: the energy from the Fermi level up to
        the vacuum level, the electrostatic potential energy of an electron in
        the vacuum.

        Parameters
        ----------
        axis : int32 or str, optional
            The box vector across the vacuum, 0, 1, 2 or x, y, z. Default
            that of the calculator's ``dipole_correction``, else z.

        Returns
        -------
        numpy.ndarray
            (2,) float64 in eV: of the upper surface of the slab in the cell,
            facing the vacuum along the axis vector, and of the lower one.
            With the dipole correction, from the vacuum levels on the two
            sides of the jump of its sawtooth; without it, from the planar
            average of the potential in the middle of the widest gap between
            the atoms, the same for both.

        Raises
        ------
        InvalidParameter
            For an axis that is not 0, 1, 2, x, y or z, or another than that
            of the dipole correction.
        """
        from mdapy.build._defects import _axis
        from mdapy.calculators._dft import dipole as dipoles

        fixed = self.__fixed
        if axis is not None:
            axis = _axis(axis)
        if fixed["dipole"] is not None:
            along, start, width = fixed["dipole"]
            if axis is not None and axis != along:
                raise InvalidParameter(
                    f"the dipole correction is along the axis {along}, not {axis}"
                )
            # the planes of the grid next to the jump, on either side of it
            _, values = self.electrostatic_potential().planar_average(along)
            n = len(values)
            upper = values[math.floor(start * n + 1e-9) % n]
            lower = values[math.ceil((start + width) * n - 1e-9) % n]
        else:
            along = 2 if axis is None else axis
            start, width, _ = dipoles.region(fixed["cell"], fixed["positions"], along)
            # the plane of the grid nearest the middle of the gap, for both
            _, values = self.electrostatic_potential().planar_average(along)
            n = len(values)
            upper = lower = values[round((start + 0.5 * width) * n) % n]
        return np.array([upper, lower]) - self.fermi

    def __field(self, values: np.ndarray, unit: str) -> VolumetricField:
        return VolumetricField(
            values=np.ascontiguousarray(values, dtype=float),
            box=Box(self.system.box.matrix, origin=self.system.box.origin, pbc=True),
            unit=unit,
        )

    def dos(
        self,
        mesh: int | ArrayLike | None = None,
        *,
        energies: ArrayLike | None = None,
        sigma: float | None = None,
        bands: int | None = None,
    ) -> ElectronicDOS:
        """The electronic density of states, from the energies on a mesh of
        wave vectors, by the linear tetrahedron method or with Gaussians.

        Parameters
        ----------
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of
            a mesh through Γ. Default the fewest that leave at most
            0.15 1/Å between neighbours along each.
        energies : array_like of float64, optional
            The energies in eV relative to the Fermi level at which to give
            the density. Default 1001 from 0.5 eV (and 3 sigma) below the
            lowest band to the lowest energy of the highest band, above which
            states are missing.
        sigma : float64, optional
            Width in eV of a Gaussian for each state; by default the linear
            tetrahedron method.
        bands : int32, optional
            Number of bands, from the lowest. Default that of the
            self-consistent field.

        Returns
        -------
        ElectronicDOS
            The energies relative to the Fermi level, the density of states
            of the cell, the Fermi level and the mesh.

        Raises
        ------
        InvalidParameter
            For a mesh that is not one or three positive integers, or a
            sigma or bands that are not positive.
        CalculationFailed
            If a band does not converge.
        """
        from mdapy.calculators._dft import symmetry as symmetries

        if sigma is not None and not sigma > 0:
            raise InvalidParameter(f"sigma must be positive, not {sigma!r}")
        fixed = self.__fixed
        reciprocal = fixed["reciprocal"]
        if mesh is None:
            lengths = np.linalg.norm(reciprocal, axis=1)
            counts = np.maximum(1, np.ceil(lengths / _SPACING - 1e-9)).astype(int)
        else:
            counts = _repeat(mesh, "mesh")
        k = _mesh(counts)
        # the wave vectors that the operations of the field, or -1, relate
        # have the same energies: those of one of each star are solved
        rotations = np.eye(3, dtype=np.int32)[None]
        if fixed["symmetric"]:
            rotations = symmetries.operations(
                fixed["cell"], fixed["positions"], fixed["kinds"], fixed["moments"]
            ).rotations
        first, where = np.unique(symmetries.stars(k, rotations), return_inverse=True)
        e = self.energies(k[first], bands=bands)
        if energies is None:
            margin = 0.5 + (0.0 if sigma is None else 3 * sigma)
            grid = np.linspace(e.min() - margin, e[..., -1].min(), _ENERGIES)
        else:
            grid = np.asarray(energies, dtype=float).reshape(-1)
        if sigma is None:
            dos = _tetrahedron_sum(e[:, where], counts, reciprocal, grid)
        else:
            dos = _gaussian_sum(e, np.bincount(where) / len(k), grid, float(sigma))
        # without spin each state holds two electrons
        return ElectronicDOS(
            energies=grid,
            dos=dos * (2 / self.spins),
            fermi=self.fermi,
            mesh=counts.astype(np.int32),
        )


def _tetrahedron_sum(
    energies: np.ndarray, counts: np.ndarray, reciprocal: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    """(S, F) density of states of energies (S, K, B) on the mesh of counts
    (in the order of _mesh) at the energies grid (F,), ascending: of each
    band the mean of those of the tetrahedra of the mesh, summed over the
    bands; each band integrates to 1."""
    tetrahedra = _tetrahedra(counts, reciprocal)
    out = np.zeros((len(energies), len(grid)))
    # the energies of the grid inside each tetrahedron alone, at most about
    # _PAIRS pairs at a time
    for s, values in enumerate(energies):
        corners = np.sort(values[tetrahedra], axis=1).transpose(0, 2, 1).reshape(-1, 4)
        low = np.searchsorted(grid, corners[:, 0], side="right")
        width = np.maximum(np.searchsorted(grid, corners[:, 3], side="left") - low, 0)
        ends = np.cumsum(width)
        if len(ends) == 0 or ends[-1] == 0:
            continue
        cuts = np.searchsorted(ends, np.arange(_PAIRS, ends[-1], _PAIRS), side="right")
        bounds = np.unique(np.concatenate([[0], cuts, [len(corners)]]))
        for start, stop in zip(bounds[:-1], bounds[1:]):
            w = width[start:stop]
            row = np.repeat(np.arange(start, stop), w)
            offset = np.arange(len(row)) - np.repeat(np.cumsum(w) - w, w)
            index = low[row] + offset
            value = _tetrahedron_density(
                *(corners[row, j] for j in range(4)), grid[index]
            )
            out[s] += np.bincount(index, weights=value, minlength=len(grid))
    return out / len(tetrahedra)


def _gaussian_sum(
    energies: np.ndarray, weights: np.ndarray, grid: np.ndarray, sigma: float
) -> np.ndarray:
    """(S, F) density of states of energies (S, K, B) at wave vectors of
    weights (K,) adding up to one, at the energies grid (F,): a Gaussian of
    width sigma for each state, summed over the bands."""
    out = np.zeros((len(energies), len(grid)))
    for s, values in enumerate(energies):
        for k, w in enumerate(weights):
            x = (grid[None, :] - values[k][:, None]) / sigma
            out[s] += w * np.exp(-0.5 * x * x).sum(axis=0)
    return out / (sigma * math.sqrt(2 * math.pi))


def electronic_structure(system: System, calculator: Calculator) -> ElectronicStructure:
    """The electronic structure of a crystal: its self-consistent field, of
    which the bands at any wave vectors then follow.

    Parameters
    ----------
    system : System
        Periodic along a, b and c, with an ``element`` column.
    calculator : Calculator
        The calculator ``DFT``.

    Returns
    -------
    ElectronicStructure
        The state of the self-consistent field, with ``band_structure``
        and ``dos``.

    Raises
    ------
    InvalidParameter
        For another calculator, a ``DFT`` with DFT+U or with a communicator
        of several processes, or a system it does not take.
    CalculationFailed
        If the self-consistent field does not converge.
    """
    return ElectronicStructure(system, calculator)
