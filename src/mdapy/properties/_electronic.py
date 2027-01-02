# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electronic structure of a crystal from the DFT calculator: the bands
along a path through the Brillouin zone and the density of states, at the
density of the self-consistent field."""

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.analysis._symmetry import _symmetry
from mdapy.calculators._base import Calculator
from mdapy.core._together import together
from mdapy.core.box import Box
from mdapy.core.mesh import TriangleMesh
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties import (
    _bonding,
    _dynamical,
    _electron_phonon,
    _paths,
    _tunneling,
)
from mdapy.properties._bonding import CrystalOrbitalPopulations
from mdapy.properties._electron_phonon import ElectronPhononCoupling
from mdapy.properties._energy_loss import EnergyLoss
from mdapy.properties._field_gradients import FieldGradients, _field_gradients
from mdapy.properties._gw import (
    QuasiparticleBandStructure,
    QuasiparticleEnergies,
)
from mdapy.properties._hot_electrons import (
    _LEAST,
    HotElectrons,
    _cold_fermi,
    _coupling,
    _coupling_si,
    _occupation,
    _Short,
)
from mdapy.properties._hyperfine import HyperfineTensors, _hyperfine
from mdapy.properties._optics import (
    _FILLED,
    _NEEDS_DAMPING,
    DielectricFunction,
    _dielectric_function,
)
from mdapy.properties._phonons import (
    Phonons,
    _kinds,
    _masses,
    _mesh,
    _read_only,
    _repeat,
    _symmetrized,
    _tetrahedra,
    _tetrahedron_density,
    _without_moments,
    primitive_cell,
)
from mdapy.properties._rpa import RPAEnergy
from mdapy.properties._tunneling import TunnelingScan
from mdapy.properties._zero_field import ZeroFieldSplitting, _occupied, _spin_spin
from mdapy.transform._periodic import replicate

if TYPE_CHECKING:
    from mdapy.analysis.microscopy import BondingPotential

# the largest distance in 1/Å (with 2 pi) between neighbours of the default
# mesh of the density of states along each reciprocal lattice vector
_SPACING = 0.15
# that of the thermal properties of the electrons, whose integrals over the
# Fermi surface converge slowly: 4 % of the free energy of aluminium at the
# spacing of the density of states, 0.3 % at this one
_THERMAL_SPACING = 0.05
# the same of a dielectric function: the free carriers of aluminium within 1 %
_OPTICAL_SPACING = 0.08
# that of the energy loss at a finite momentum: a plasmon of aluminium within
# 0.02 eV
_LOSS_SPACING = 0.1
# its largest spacing in 1/Å times the momentum in 1/Å for each eV of the
# broadening: the energy of a transition then changes by at most four half
# widths from one wave vector to the next, and the loss of aluminium at 0.8 and
# 2 1/Å is right within 2 %; twice as far apart, within 10 %
_LOSS_STEP = 0.5
# that of the dielectric response, whose sums over the occupied bands converge
# sooner: 9 x 9 x 9 for silicon
_DIELECTRIC_SPACING = 0.25
# 1/Å between the wave vectors of the pairs of states of the electron-phonon
# coupling
_COUPLING_SPACING = 0.2
# eV below the Fermi level: a band that ends there is full
_WELL_BELOW = 5.0
# number of energies of the density of states by default
_ENERGIES = 1001
# the largest number of pairs of a tetrahedron and an energy inside it at a
# time
_PAIRS = 1 << 21
# the thermal properties of the electrons: their integrals over the energies
# reach this many kT beyond the Fermi level and the chemical potential, where
# the occupations are within e^-20 of 1 or 0
_REACH = 20.0
# the points of those integrals per kT, at most this far apart in eV, and the
# spacing in eV of the density of states they take
_PER_KT = 100
_FINEST = 1e-3
_DOS_STEP = 2e-3
# more bands, by this factor, when those of the self-consistent field do not
# reach far enough above the Fermi level, at most this many times
_MORE_BANDS = 1.5
_BAND_TRIES = 6
# the bands of the populations of pairs per pseudo-orbital function: their
# nearest-neighbour integrals of silicon and diamond within 0.3 % of those of
# twice as many, those of iron and copper within 1 % at 1.5
_BANDS_PER_FUNCTION = 4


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
        each wave vector; S = 2 with collinear spin, up then down, else 1.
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
        (S, F) float64 states per eV of the cell; S = 2 with collinear spin,
        up then down, else 1 with both spins together. Below the Fermi level it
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
class ElectronicThermalProperties:
    """Thermodynamic properties of the electrons excited across the Fermi
    level at a fixed density of states, per atom.

    Attributes
    ----------
    temperatures : numpy.ndarray
        (T,) float64 temperatures in K.
    free_energy : numpy.ndarray
        (T,) float64 Helmholtz free energy of the excitations in eV, 0 at 0 K.
    energy : numpy.ndarray
        (T,) float64 energy of the excitations in eV, 0 at 0 K.
    entropy : numpy.ndarray
        (T,) float64 entropy in eV/K.
    heat_capacity : numpy.ndarray
        (T,) float64 heat capacity at constant volume in eV/K.
    chemical_potential : numpy.ndarray
        (T,) float64 chemical potential of the electrons in eV relative to
        the Fermi level of the self-consistent field.
    """

    temperatures: np.ndarray
    free_energy: np.ndarray
    energy: np.ndarray
    entropy: np.ndarray
    heat_capacity: np.ndarray
    chemical_potential: np.ndarray

    def __post_init__(self):
        _read_only(
            self.temperatures,
            self.free_energy,
            self.energy,
            self.entropy,
            self.heat_capacity,
            self.chemical_potential,
        )


@dataclass(frozen=True)
class UnfoldedBandStructure(Result):
    """The energies of the electrons of a supercell along a path through the
    Brillouin zone of a primitive cell, each with its spectral weight there.

    Attributes
    ----------
    k : numpy.ndarray
        (P, 3) float64 wave vectors in units of the reciprocal lattice vectors
        of the primitive cell.
    distances : numpy.ndarray
        (P,) float64 distance of each wave vector along the path, in 1/Å.
    energies : numpy.ndarray
        (S, P, B) float64 energies of the supercell in eV relative to
        ``fermi``, ascending at each wave vector; S = 2 with collinear spin.
    weights : numpy.ndarray
        (S, P, B) float64 the spectral weight of each state at the wave
        vector, from 0 to 1: the part of it with the translational symmetry
        of the primitive cell at that wave vector.
    fermi : float64
        The Fermi level of the self-consistent field in eV.
    labels : tuple of (float64, str)
        The distance and the label of each special point.
    """

    k: np.ndarray
    distances: np.ndarray
    energies: np.ndarray
    weights: np.ndarray
    fermi: float
    labels: tuple[tuple[float, str], ...]

    def spectral(self, energies: ArrayLike, sigma: float = 0.05) -> np.ndarray:
        """The spectral function: the weight of the states near each energy at
        each wave vector.

        Parameters
        ----------
        energies : array_like of float64
            (F,) energies in eV relative to the Fermi level.
        sigma : float64, optional
            Width in eV of a Gaussian for each state. Default 0.05.

        Returns
        -------
        numpy.ndarray
            (S, P, F) float64 weights per eV.

        Raises
        ------
        InvalidParameter
            For a sigma that is not positive.
        """
        if not sigma > 0:
            raise InvalidParameter(f"sigma must be positive, not {sigma!r}")
        grid = np.asarray(energies, dtype=float).reshape(-1)
        x = (grid[None, None, None, :] - self.energies[..., None]) / sigma
        g = np.exp(-0.5 * x * x) / (sigma * math.sqrt(2 * math.pi))
        return (self.weights[..., None] * g).sum(axis=2)


@dataclass(frozen=True)
class ProjectedDOS(Result):
    """The electronic density of states of the cell projected on the
    pseudo-orbitals of its atoms, made orthonormal as Löwdin did.

    Attributes
    ----------
    energies : numpy.ndarray
        (F,) float64 energies in eV relative to ``fermi``.
    dos : numpy.ndarray
        (S, F) float64 the whole density of states per eV of the cell; S = 2
        with collinear spin, up then down, else 1 with both spins together.
    projected : numpy.ndarray
        (S, C, F) float64 the density of each channel of ``channels`` per eV.
    channels : tuple of (int32, str, int32)
        The atom, the label of its pseudo-orbital (such as "3D", of a fully
        relativistic pseudopotential with j, such as "5D5/2") and its
        angular momentum l of each channel, all m of it together.
    spilling : float64
        The mean over the states of the part of each outside the
        pseudo-orbitals, from 0; ``dos`` less the sum of ``projected``.
    fermi : float64
        The Fermi level of the self-consistent field in eV.
    mesh : numpy.ndarray
        (3,) int32 number of wave vectors along each reciprocal lattice
        vector.
    """

    energies: np.ndarray
    dos: np.ndarray
    projected: np.ndarray
    channels: tuple[tuple[int, str, int], ...]
    spilling: float
    fermi: float
    mesh: np.ndarray


@dataclass(frozen=True)
class DielectricResponse(Result):
    """The response of the electrons of an insulator to a homogeneous
    electric field, by density-functional perturbation theory.

    Attributes
    ----------
    epsilon : numpy.ndarray
        (3, 3) float64 the high-frequency dielectric tensor, of the electrons
        with the ions fixed: the polarization along the rows, the field along
        the columns.
    born_charges : numpy.ndarray
        (N, 3, 3) float64 the Born effective charge of each atom in e, the
        derivative of the force on it by the field: the field along the rows,
        the force along the columns.
    mesh : numpy.ndarray
        (3,) int32 wave vectors of the mesh along each reciprocal lattice
        vector.
    """

    epsilon: np.ndarray
    born_charges: np.ndarray
    mesh: np.ndarray

    def __post_init__(self):
        _read_only(self.epsilon, self.born_charges, self.mesh)

    def columns(self) -> dict[str, np.ndarray]:
        """The column ``born_charges``."""
        return {"born_charges": self.born_charges}


@dataclass(frozen=True)
class MeshError(Result):
    """The error of the energy of a self-consistent field from its mesh of
    wave vectors, at the potential of the field.

    Attributes
    ----------
    correction : float64
        The energy in eV per atom to add to that of the field for the mesh
        ``denser``: the band free energy on it less that on the mesh of the
        field, both at the potential of the field.
    mesh : numpy.ndarray
        (3,) int32 wave vectors of the mesh of the field along each
        reciprocal lattice vector.
    denser : numpy.ndarray
        (3,) int32 those of the denser mesh.
    """

    correction: float
    mesh: np.ndarray
    denser: np.ndarray

    def __post_init__(self):
        _read_only(self.mesh, self.denser)

    def __gone(self, name: str) -> None:
        warnings.warn(
            f"MeshError.{name} is deprecated and goes in MDAPY 2.6: the bands are exact "
            "now, without a model whose sizes could be compared",
            DeprecationWarning,
            stacklevel=3,
        )

    @property
    def uncertainty(self) -> float:
        """float64 nan. Deprecated since 2.4: the change of the correction
        between two sizes of a model of the bands, which are exact now."""
        self.__gone("uncertainty")
        return math.nan

    @property
    def corrections(self) -> np.ndarray:
        """(2,) float64 ``correction`` twice, eV per atom. Deprecated since
        2.4."""
        self.__gone("corrections")
        return np.full(2, self.correction)

    @property
    def ranks(self) -> np.ndarray:
        """(2,) int32 zeros. Deprecated since 2.4: the sizes of the model."""
        self.__gone("ranks")
        return np.zeros(2, dtype=np.int32)


@dataclass(frozen=True)
class MagneticAnisotropy(Result):
    """The energy of magnetic anisotropy by the force theorem: the band free
    energy of spinors with spin-orbit coupling in the potential of a
    collinear self-consistent field, its magnetization turned along each
    direction.

    Attributes
    ----------
    directions : numpy.ndarray
        (D, 3) float64 unit vectors of the magnetization, Cartesian.
    energies : numpy.ndarray
        (D,) float64 the band free energy along each direction less that
        along the first, eV per cell.
    band_energies : numpy.ndarray
        (D,) float64 the sum of the occupations times the eigenvalues along
        each direction, eV per cell (Quantum ESPRESSO's eband).
    fermi : numpy.ndarray
        (D,) float64 the Fermi level along each direction in eV.
    kpoints : numpy.ndarray
        (D,) int32 the wave vectors solved along each direction, those of the
        mesh that its magnetic group does not relate.
    mesh : numpy.ndarray
        (3,) int32 wave vectors along each reciprocal lattice vector.
    """

    directions: np.ndarray
    energies: np.ndarray
    band_energies: np.ndarray
    fermi: np.ndarray
    kpoints: np.ndarray
    mesh: np.ndarray

    def __post_init__(self):
        _read_only(self.directions, self.energies, self.band_energies, self.fermi,
                   self.kpoints, self.mesh)  # fmt: skip


@dataclass(frozen=True)
class OrbitalPopulations(Result):
    """The electrons of the pseudo-orbitals of the atoms in the
    self-consistent field, as Löwdin counted them.

    Attributes
    ----------
    channels : tuple of (int32, str, int32)
        The atom, the label of its pseudo-orbital and its angular momentum l
        of each channel; of a fully relativistic pseudopotential the label
        with j, such as "5D5/2".
    populations : numpy.ndarray
        (C,) float64 the electrons of each channel, both spins.
    moments : numpy.ndarray or None
        (C,) float64 with collinear spin the electrons up less down of each
        channel, in Bohr magnetons; (C, 3) float64 of magnetized spinors on
        scalar-relativistic pseudo-orbitals, the vector of each channel;
        None otherwise.
    spilling : float64
        The mean over the occupied states of the part of each outside the
        pseudo-orbitals.
    atoms : int32
        The number of atoms N.
    """

    channels: tuple[tuple[int, str, int], ...]
    populations: np.ndarray
    moments: np.ndarray | None
    spilling: float
    atoms: int

    def of_atoms(self) -> np.ndarray:
        """(N,) float64 the electrons of each atom, its channels together."""
        return self.__summed(self.populations)

    def columns(self) -> dict[str, np.ndarray]:
        """The electrons of each atom, ``lowdin_electrons``, and with spin its
        moment, ``lowdin_moment``, its channels together."""
        out = {"lowdin_electrons": self.of_atoms()}
        if self.moments is not None:
            out["lowdin_moment"] = self.__summed(self.moments)
        return out

    def __summed(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros((self.atoms, *values.shape[1:]))
        np.add.at(out, [a for a, _, _ in self.channels], values)
        return out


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

    def at(self, positions: ArrayLike, width: float = 0.5) -> np.ndarray:
        """The field at points, averaged around each with a Gaussian.

        Parameters
        ----------
        positions : array_like
            (P, 3) float64 points in Å, such as those of the atoms.
        width : float64, optional
            The standard deviation of the Gaussian along each axis in Å; 0
            for the field itself. Default 0.5.

        Returns
        -------
        numpy.ndarray
            (P,) float64 the averages, in the unit of the field.

        Raises
        ------
        InvalidParameter
            For points that are not (P, 3) finite values, or a width that is
            negative or not finite.
        """
        points = np.asarray(positions, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise InvalidParameter("positions are (P, 3) finite values in Å")
        if not 0 <= width < math.inf:
            raise InvalidParameter(f"width must be 0 or more, not {width!r}")
        # the Fourier series of the field, each wave taken down by the Gaussian
        counts = self.values.shape
        waves = [np.fft.fftfreq(n, 1.0 / n) for n in counts]
        reciprocal = 2 * math.pi * np.linalg.inv(self.box.matrix).T
        g = np.stack(np.meshgrid(*waves, indexing="ij"), axis=-1) @ reciprocal
        series = np.fft.fftn(self.values) / self.values.size
        series *= np.exp(-0.5 * width**2 * np.einsum("...a,...a->...", g, g))
        x = self.box.to_fractional(points)
        a, b, c = (np.exp(2j * math.pi * np.outer(m, s)) for m, s in zip(waves, x.T))
        out = np.einsum("ijp,jp->ip", series @ c, b)
        return np.einsum("ip,ip->p", out, a).real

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


@dataclass(frozen=True)
class BaderResult(Result):
    """Bader's partition of the valence density among the atoms.

    Attributes
    ----------
    charges : numpy.ndarray
        (N,) float64 the valence of each atom less the electrons of its
        basin, elementary charges.
    volumes : numpy.ndarray
        (N,) float64 the volume of each basin in Å³.
    moments : numpy.ndarray or None
        With spin, (N,) float64 the magnetization of each basin in Bohr
        magnetons, of magnetized spinors (N, 3) float64 its vector; None
        without.
    nonnuclear : numpy.ndarray
        (A, 3) float64 positions in Å of the maxima farther than 0.53 Å from
        every atom, whose basins went to the nearest atom; empty for none.
    vacuum_electrons : float64
        The electrons where the density is below the vacuum, in no basin.
    vacuum_volume : float64
        The volume of the vacuum in Å³.
    """

    charges: np.ndarray
    volumes: np.ndarray
    moments: np.ndarray | None
    nonnuclear: np.ndarray
    vacuum_electrons: float
    vacuum_volume: float

    def columns(self) -> dict[str, np.ndarray]:
        """``bader_charge``, ``bader_volume`` and with spin ``bader_moment``."""
        out = {"bader_charge": self.charges, "bader_volume": self.volumes}
        if self.moments is not None:
            out["bader_moment"] = self.moments
        return out


def _warn_apart(counts: np.ndarray, repeats: np.ndarray, level: int) -> None:
    """Warn, at the caller level frames up, that the wave vectors (3,) counts
    of the electrons of a metal do not hold those of the phonons of a
    supercell (3,) repeats."""
    if (counts % repeats).any():
        warnings.warn(
            f"the k-points of the electrons, {tuple(counts.tolist())}, are not a "
            f"multiple of the supercell {tuple(repeats.tolist())}: the phonons take "
            "the electrons on two different meshes, k and k + q, whose difference "
            "can turn frequencies imaginary",
            stacklevel=level,
        )


def _of_repeats(
    record: dict[str, Any], atoms: int, counts: np.ndarray
) -> dict[str, Any]:
    """The record of a labelled field of a cell of so many atoms as that of
    its repeats: the mesh, the bands and the moments given to atoms are those
    of the supercell, and the label says under "cell" what was computed."""
    copies, record = int(np.prod(counts)), dict(record)
    given, label = dict(record["arguments"]), dict(record["hessian"])
    label["cell"] = {
        "atoms": atoms,
        "repeats": counts.tolist(),
        **{name: given[name] for name in ("kpoints", "bands", "magmoms")},
    }
    mesh = (np.asarray(given["kpoints"], dtype=int) // counts).tolist()
    given.update(kpoints=mesh, bands=given["bands"] * copies)
    if isinstance(given["magmoms"], (list, tuple)):  # of each atom, not of elements
        given["magmoms"] = list(given["magmoms"]) * copies
    label["kpoints"] = mesh
    return {**record, "arguments": given, "hessian": label}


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
        2 with collinear spin, else 1.
    spinors : bool
        Whether the bands are spinors, of spin-orbit coupling or noncollinear
        magmoms: one set, each band holding one electron.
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
        self.system = system
        self.__responsive = False  # whether the field is converged for a response
        self.__take(calculator._fixed_density(system))

    def __take(self, fixed: dict[str, Any]) -> None:
        """The field of the structure: what ``_fixed_density`` returns."""
        self.__fixed = fixed
        self.fermi = float(self.__fixed["fermi"])
        self.spinors = int(self.__fixed["spins"]) == 4
        self.spins = 2 if int(self.__fixed["spins"]) == 2 else 1
        self.bands = int(self.__fixed["bands"])
        # the electrons of a state; magnetized spinors break time reversal, the
        # energies of k and -k then differ
        self.__occupancy = 1.0 if self.spinors else 2.0 / self.spins
        self.__magnetized = self.spinors and self.__fixed["moments"] is not None
        self.__reversal = not self.__magnetized

    def __converge(self) -> dict[str, Any]:
        """The field, converged as a response needs it, which the structure
        keeps from then on."""
        if not self.__responsive:
            self.__take(self.__calculator._response_density(self.system, self.__fixed))
            self.__responsive = True
        return self.__fixed

    def __repr__(self) -> str:
        atoms = f"{len(self.system)} atom" + ("s" if len(self.system) > 1 else "")
        kind = "spinors" if self.spinors else f"{self.spins} spin"
        return f"ElectronicStructure({atoms}, {kind}, {self.bands} bands)"

    def __total(self, values: np.ndarray) -> np.ndarray:
        """The total of a field of the electrons: of both spins, of spinors
        its charge."""
        values = np.asarray(values)
        if self.spins == 2:
            return values.sum(axis=0)
        return values[0] if self.spinors and values.ndim == 4 else values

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
        InvalidParameter
            For a path that is none of these, fewer than 2 points, or bands
            that are not positive.
        CalculationFailed
            If a band does not converge.
        """
        k, distances, labels, _ = self.__sampled(path, points)
        return ElectronicBandStructure(
            k=k,
            distances=distances,
            energies=self.energies(k, bands=bands),
            fermi=self.fermi,
            labels=labels,
        )

    def __sampled(self, path: Any, points: int) -> tuple:
        """_paths.sample of a path as band_structure takes it."""
        if path == "auto":
            sections = _paths.auto_path(self.system, _kinds(self.system))
        elif isinstance(path, str):
            sections = _paths.standard_path(
                self.system.box.matrix,
                primitive_cell(_without_moments(self.system)).box.matrix,
                path,
            )
        else:
            sections = _paths.given_path(path)
        return _paths.sample(sections, points, self.__fixed["reciprocal"])

    def __projected(self, k: np.ndarray, bands: int | None, spin: bool = False):
        """The energies (S, K, B) relative to the Fermi level at k-points k,
        the weights (S, K, B, C) of each state in the channels and their sums
        (S, K, B) over all functions, which fall short of 1 by the spilling,
        the channels, and with spin, of magnetized spinors on
        scalar-relativistic pseudo-orbitals, the spin (S, K, B, C, 3) of each
        state in each channel (None otherwise)."""
        from mdapy.calculators._dft import projections

        fixed = self.__fixed
        kinds, pseudos = fixed["kinds"], fixed["pseudos"]
        channels, summed = _channels(kinds, pseudos, self.spinors)
        count = self.bands if bands is None else int(bands)
        parts = np.zeros((self.spins, len(k), count, len(channels)))
        totals = np.zeros((self.spins, len(k), count))
        vectors = None
        if spin and self.__magnetized and not any(pp.spin_orbit for pp in pseudos):
            vectors = np.zeros((self.spins, len(k), count, len(channels), 3))

        def on_pass(first: int, state) -> None:
            for j in range(first, len(k)):
                for s in range(self.spins):
                    try:
                        miller, psi = state.bands(s, j - first)
                    except ValueError:  # the k-points of the next pass
                        return
                    a = projections.amplitudes(
                        psi[:count], miller, k[j], fixed["cell"], fixed["positions"],
                        kinds, pseudos,
                    )  # fmt: skip
                    w = np.abs(a) ** 2
                    parts[s, j] = w @ summed
                    totals[s, j] = w.sum(axis=1)
                    if vectors is not None:
                        vectors[s, j] = projections.moments(a, kinds, pseudos)

        shared = (parts, totals) if vectors is None else (parts, totals, vectors)
        e = (
            self.__calculator._bands(fixed, k, bands, on_pass=on_pass, shared=shared)
            - self.fermi
        )
        return (
            e,
            _degenerate_mean(e, parts),
            _degenerate_mean(e, totals),
            channels,
            None if vectors is None else _degenerate_mean(e, vectors),
        )

    def __operations(self):
        """The operations of the field: of spinors those of the magnetic group
        of the moments as vectors, numbers along z."""
        from mdapy.calculators._dft import symmetry as symmetries

        fixed = self.__fixed
        moments = fixed["moments"]
        if self.spinors and moments is not None and np.ndim(moments) == 1:
            moments = np.outer(np.asarray(moments, dtype=float), [0.0, 0.0, 1.0])
        return symmetries.operations(
            fixed["cell"], fixed["positions"], fixed["kinds"], moments
        )

    def __permutations(self, channels) -> tuple[np.ndarray, np.ndarray]:
        """The rotations of the field's operations (the identity alone
        without them) and, for each, the channel of each channel's atom
        moved by it: (R, 3, 3) int32 and (R, C) int64."""
        from mdapy.calculators._dft import symmetry as symmetries

        fixed = self.__fixed
        # the channels of spinors (spin along z, or j) mix under the spin
        # rotations of the magnetic group: their k-points are all solved
        if not fixed["symmetric"] or self.spinors:
            ops = symmetries.identity(len(fixed["kinds"]))
        else:
            ops = self.__operations()
        index = {(a, label): i for i, (a, label, _) in enumerate(channels)}
        moved = np.array([
            [index[int(atoms[a]), label] for a, label, _ in channels] for atoms in ops.atoms
        ])  # fmt: skip
        return ops.rotations, moved

    def unfold(
        self,
        primitive: System,
        path: str | Sequence[Sequence[tuple[str, ArrayLike]]],
        *,
        points: int = 51,
        bands: int | None = None,
    ) -> UnfoldedBandStructure:
        """The bands of a supercell, such as an alloy or a crystal with a
        defect, unfolded onto a path through the Brillouin zone of a primitive
        cell: at each wave vector of the path every state of the supercell,
        weighed by the part of it that has the translational symmetry of the
        primitive cell at that wave vector.

        Parameters
        ----------
        primitive : System
            The primitive cell, whose lattice vectors the box of the system is
            an integer combination of, such as ``primitive_cell`` of the
            crystal without its defect.
        path : str or sequence of sequences of (str, array_like)
            As ``band_structure``, in the primitive cell: "auto", "sc",
            "fcc", "bcc" or "hexagonal", or the sections of a path in units
            of its reciprocal lattice vectors.
        points : int32, optional
            Number of wave vectors on each line, its ends included.
            Default 51.
        bands : int32, optional
            Number of bands of the supercell, from the lowest. Default that of
            the self-consistent field.

        Returns
        -------
        UnfoldedBandStructure
            The wave vectors, their distances, the energies of the supercell
            relative to the Fermi level, their spectral weights, the Fermi
            level and the labels of the special points.

        Raises
        ------
        InvalidParameter
            For a box that is not a supercell of the primitive cell, a path as
            ``band_structure`` refuses it, fewer than 2 points or bands that
            are not positive.
        CalculationFailed
            If a band does not converge.
        """
        cell = self.system.box.matrix
        base = primitive.box.matrix
        matrix = cell @ np.linalg.inv(base)
        whole = np.round(matrix)
        if (
            not np.allclose(matrix, whole, atol=1e-5)
            or round(abs(np.linalg.det(whole))) < 1
        ):
            raise InvalidParameter("the box is not a supercell of the primitive cell")
        if path == "auto":
            sections = _paths.auto_path(primitive, _kinds(primitive))
        elif isinstance(path, str):
            sections = _paths.standard_path(
                base, primitive_cell(_without_moments(primitive)).box.matrix, path
            )
        else:
            sections = _paths.given_path(path)
        reciprocal = 2 * math.pi * np.linalg.inv(base).T
        k, distances, labels, _ = _paths.sample(sections, points, reciprocal)
        # the wave vectors in units of the reciprocal vectors of the supercell
        kpoints = k @ whole.T
        inverse = np.linalg.inv(whole)
        count = self.bands if bands is None else int(bands)
        if count < 1:
            raise InvalidParameter(f"bands must be at least 1, not {bands!r}")
        weights = np.zeros((self.spins, len(k), count))

        def on_pass(first: int, state) -> None:
            for j in range(first, len(k)):
                for s in range(self.spins):
                    try:
                        miller, psi = state.bands(s, j - first)
                    except ValueError:  # the wave vectors of the next pass
                        return
                    weights[s, j] = _unfolded(
                        psi[:count], miller, kpoints[j], k[j], inverse
                    )

        e = (
            self.__calculator._bands(
                self.__fixed, kpoints, count, on_pass=on_pass, shared=(weights,)
            )
            - self.fermi
        )
        return UnfoldedBandStructure(
            k=k,
            distances=distances,
            energies=e,
            weights=_degenerate_mean(e, weights),
            fermi=self.fermi,
            labels=labels,
        )

    def projected_dos(
        self,
        mesh: int | ArrayLike | None = None,
        *,
        energies: ArrayLike | None = None,
        sigma: float | None = None,
        bands: int | None = None,
    ) -> ProjectedDOS:
        """The density of states projected on the pseudo-orbitals of the
        atoms, made orthonormal as Löwdin did, as ``dos`` gives the whole.

        Parameters
        ----------
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of
            a mesh through Γ. Default the fewest that leave at most
            0.15 1/Å between neighbours along each.
        energies : array_like of float64, optional
            The energies in eV relative to the Fermi level at which to give
            the density. Default as ``dos``.
        sigma : float64, optional
            Width in eV of a Gaussian for each state; by default the linear
            tetrahedron method.
        bands : int32, optional
            Number of bands, from the lowest. Default that of the
            self-consistent field.

        Returns
        -------
        ProjectedDOS
            The energies, the whole density, the density of each channel,
            the channels, the spilling, the Fermi level and the mesh.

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
        if bands is not None and int(bands) < 1:
            raise InvalidParameter(f"bands must be at least 1, not {bands!r}")
        reciprocal = self.__fixed["reciprocal"]
        if mesh is None:
            lengths = np.linalg.norm(reciprocal, axis=1)
            counts = np.maximum(1, np.ceil(lengths / _SPACING - 1e-9)).astype(int)
        else:
            counts = _repeat(mesh, "mesh")
        k = _mesh(counts)
        channels, _ = _channels(
            self.__fixed["kinds"], self.__fixed["pseudos"], self.spinors
        )
        rotations, moved = self.__permutations(channels)
        owner, operation, _ = symmetries.star_operations(k, rotations, self.__reversal)
        first, where = np.unique(owner, return_inverse=True)
        e, parts, totals, channels, _ = self.__projected(k[first], bands)
        # a k-point R^T k of the star (or its opposite) has the weights of
        # the atoms that the operation moves onto them
        full = np.take_along_axis(
            parts[:, where], moved[operation][None, :, None, :], axis=3
        )
        if energies is None:
            margin = 0.5 + (0.0 if sigma is None else 3 * sigma)
            grid = np.linspace(e.min() - margin, e[..., -1].min(), _ENERGIES)
        else:
            grid = np.asarray(energies, dtype=float).reshape(-1)
        weights = np.bincount(where) / len(k)
        if sigma is None:
            whole = _tetrahedron_sum(e[:, where], counts, reciprocal, grid)
            projected = _tetrahedron_sum(e[:, where], counts, reciprocal, grid, full)
        else:
            whole = _gaussian_sum(e, weights, grid, float(sigma))
            projected = _gaussian_sum(e[:, where], np.full(len(k), 1 / len(k)), grid,
                                      float(sigma), full)  # fmt: skip
        spilling = float(1.0 - np.tensordot(weights, totals.mean(axis=(0, 2)), 1))
        return ProjectedDOS(
            energies=grid,
            dos=whole * self.__occupancy,
            projected=projected * self.__occupancy,
            channels=tuple(channels),
            spilling=spilling,
            fermi=self.fermi,
            mesh=counts.astype(np.int32),
        )

    def cohp(
        self,
        cutoff: float,
        mesh: int | ArrayLike | None = None,
        *,
        energies: ArrayLike | None = None,
        sigma: float | None = None,
        bands: int | None = None,
    ) -> CrystalOrbitalPopulations:
        """The crystal orbital Hamilton and overlap populations (COHP and
        COOP) of the pairs of atoms closer than a cutoff, on the
        pseudo-orbitals of the atoms made orthonormal as Löwdin did.

        Parameters
        ----------
        cutoff : float64
            The largest distance of a pair in Å.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of
            a mesh through Γ. Default the fewest that leave at most
            0.15 1/Å between neighbours along each and make a supercell of
            the cell thicker than four times the cutoff.
        energies : array_like of float64, optional
            The energies in eV relative to the Fermi level at which to give
            the populations. Default as ``dos``.
        sigma : float64, optional
            Width in eV of a Gaussian for each state of the curves; by
            default the linear tetrahedron method. The integrals take the
            tetrahedra always.
        bands : int32, optional
            Number of bands solved at each wave vector, more than the
            number of pseudo-orbital functions of the cell; the states below
            the lowest energy of the last band over the mesh are taken.
            Default four times the number of functions.

        Returns
        -------
        CrystalOrbitalPopulations
            The energies, the pairs and their distances, the COHP and COOP
            of each pair and their integrals up to the Fermi level, the
            spilling of the occupied states, the completeness of the bands, the
            Fermi level and the mesh.

        Raises
        ------
        InvalidParameter
            For bands of spinors, a cutoff, sigma or bands that are not
            positive, fewer bands than functions, no pair within the cutoff,
            or a mesh that is not one or three positive integers, or whose
            supercell is not thicker than twice the cutoff.
        CalculationFailed
            If a band does not converge, or the bands do not hold every
            pseudo-orbital.
        """
        from mdapy.calculators._dft import projections
        from mdapy.calculators._dft import symmetry as symmetries

        if self.spinors:
            raise InvalidParameter("cohp takes no spinors")
        if self.__fixed.get("excited"):
            raise InvalidParameter(
                "cohp takes no excited state: its integrals fill every band up to the "
                "Fermi level"
            )
        if not cutoff > 0:
            raise InvalidParameter(f"cutoff must be positive, not {cutoff!r}")
        if sigma is not None and not sigma > 0:
            raise InvalidParameter(f"sigma must be positive, not {sigma!r}")
        fixed = self.__fixed
        kinds, pseudos = fixed["kinds"], fixed["pseudos"]
        labels = projections.labels(kinds, pseudos)
        functions = len(labels)
        count = _BANDS_PER_FUNCTION * functions if bands is None else int(bands)
        if count <= functions:
            raise InvalidParameter(
                f"bands must be more than the {functions} functions of the "
                f"pseudo-orbitals, not {bands!r}"
            )
        reciprocal = fixed["reciprocal"]
        thickness = self.system.box.thickness
        if mesh is None:
            lengths = np.linalg.norm(reciprocal, axis=1)
            counts = np.maximum.reduce([
                np.ones(3, dtype=int),
                np.ceil(lengths / _SPACING - 1e-9).astype(int),
                np.floor(4 * cutoff / thickness).astype(int) + 1,
            ])  # fmt: skip
        else:
            counts = _repeat(mesh, "mesh")
            if not (counts * thickness > 2 * cutoff).all():
                raise InvalidParameter(
                    f"the mesh {counts.tolist()} makes a supercell thinner than "
                    f"twice the cutoff, {2 * cutoff:g} Å: its pairs and their images "
                    "would mix"
                )
        pairs, distances = _bonding._pairs(self.system, cutoff)
        if not len(pairs):
            raise InvalidParameter(f"no pair of atoms is closer than {cutoff:g} Å")
        # the cells of the pairs between the atoms as the field placed them
        moved = np.round(
            self.system.box.to_fractional(self.system["positions"]) - fixed["positions"]
        ).astype(int)
        shifted = pairs[:, 2:] + moved[pairs[:, 1]] - moved[pairs[:, 0]]
        inner = np.concatenate([pairs[:, :2], shifted], axis=1)
        cells = np.unique(shifted, axis=0)
        rows = [
            np.array([f for f, (a, *_) in enumerate(labels) if a == atom])
            for atom in range(len(kinds))
        ]
        k = _mesh(counts)
        # time reversal alone: the bands of -k are those of k conjugated
        identity = np.eye(3, dtype=np.int32)[None]
        owner, _, sign = symmetries.star_operations(k, identity, True)
        first, where = np.unique(owner, return_inverse=True)
        solved = k[first]
        shape = (self.spins, len(solved), count, functions)
        amplitudes = np.zeros(shape, dtype=complex)
        overlaps = np.zeros((self.spins, len(solved), functions, functions), complex)

        def on_pass(start: int, state) -> None:
            for j in range(start, len(solved)):
                for s in range(self.spins):
                    try:
                        miller, psi = state.bands(s, j - start)
                    except ValueError:  # the k-points of the next pass
                        return
                    amplitudes[s, j], overlaps[s, j] = projections.amplitudes(
                        psi[:count], miller, solved[j], fixed["cell"], fixed["positions"],
                        kinds, pseudos, overlap=True,
                    )  # fmt: skip

        e = (
            self.__calculator._bands(
                fixed, solved, count, on_pass=on_pass, shared=(amplitudes, overlaps)
            )
            - self.fermi
        )
        reversed_ = (sign < 0)[:, None, None]
        e = e[:, where]
        # the states below the lowest top of the bands, the same at every
        # wave vector, so that no degenerate set is cut in two
        top = e[..., -1].min()
        kept = (e < top - 1e-6)[..., None]
        cohp_parts = np.zeros((self.spins, len(k), count, len(pairs)))
        coop_parts = np.zeros_like(cohp_parts)
        totals = np.zeros((self.spins, len(k), count))
        least = 1.0
        for s in range(self.spins):
            a = np.where(reversed_, np.conj(amplitudes[s, where]), amplitudes[s, where])
            o = np.where(reversed_, np.conj(overlaps[s, where]), overlaps[s, where])
            totals[s] = (np.abs(a) ** 2).sum(axis=2)
            a = a * kept[s]
            u = np.zeros_like(a)
            for j in range(len(k)):
                u[j], smallest = _bonding._orthonormal(a[j])
                least = min(least, smallest)
            h = _bonding._in_cells(_bonding._hamiltonians(u, e[s]), k, cells)
            cohp_parts[s] = _bonding._pair_weights(u, k, inner, cells, h, rows)
            # the coefficients of the pseudo-orbitals, C = O^-1/2 U
            values, vectors = np.linalg.eigh(o)
            roots = np.einsum(
                "kfg,kg,khg->kfh", vectors, 1 / np.sqrt(values), np.conj(vectors)
            )
            c = np.einsum("kfg,kbg->kbf", roots, u)
            coop_parts[s] = _bonding._pair_weights(
                c, k, inner, cells, _bonding._in_cells(o, k, cells), rows
            )
        cohp_parts = _degenerate_mean(e, cohp_parts)
        coop_parts = _degenerate_mean(e, coop_parts)
        if energies is None:
            margin = 0.5 + (0.0 if sigma is None else 3 * sigma)
            grid = np.linspace(e.min() - margin, top, _ENERGIES)
        else:
            grid = np.asarray(energies, dtype=float).reshape(-1)
        both = (cohp_parts, coop_parts)
        if sigma is None:
            curves = [_tetrahedron_sum(e, counts, reciprocal, grid, p) for p in both]
        else:
            equal = np.full(len(k), 1 / len(k))
            curves = [_gaussian_sum(e, equal, grid, float(sigma), p) for p in both]
        # up to the Fermi level by the tetrahedra whatever the curves: a
        # Gaussian would count half of the states at the top of the valence
        # bands where the occupations are fixed
        tetrahedra = _tetrahedra(counts, reciprocal)
        integrals = [_bonding._tetrahedron_integral(e, tetrahedra, p) for p in both]
        if fixed["symmetric"]:
            # the pairs that the operations of the field carry onto each other
            # share their mean, which the tetrahedra of a metal, cut along one
            # diagonal, and a mesh of unequal counts would set apart
            ops = self.__operations()
            classes = _bonding._classes(
                inner, fixed["positions"], ops.rotations, ops.translations, ops.atoms
            )
            curves = [_bonding._class_mean(c, classes) for c in curves]
            integrals = [_bonding._class_mean(i, classes) for i in integrals]
        # the spilling of the occupied states, the part of them that the
        # pseudo-orbitals miss
        held, filled = (
            _bonding._tetrahedron_integral(e, tetrahedra, p[..., None]).sum()
            for p in (totals, np.ones_like(totals))
        )
        occupancy = self.__occupancy
        return CrystalOrbitalPopulations(
            energies=grid,
            pairs=pairs.astype(np.int32),
            distances=distances,
            cohp=curves[0] * occupancy,
            coop=curves[1] * occupancy,
            icohp=integrals[0] * occupancy,
            icoop=integrals[1] * occupancy,
            spilling=float(1.0 - held / filled),
            completeness=least,
            fermi=self.fermi,
            mesh=counts.astype(np.int32),
        )

    def populations(self) -> OrbitalPopulations:
        """The electrons of the pseudo-orbitals of the atoms, as Löwdin
        counted them: the occupied states of the self-consistent field on its
        k-points, projected on the pseudo-orbitals made orthonormal.

        Returns
        -------
        OrbitalPopulations
            The channels, the electrons of each, with spin the moment of
            each, and the spilling of the occupied states.

        Raises
        ------
        CalculationFailed
            If a band does not converge.
        """
        fixed = self.__fixed
        occupations = fixed["occupations"]
        e, parts, totals, channels, vectors = self.__projected(
            fixed["kpoints"], occupations.shape[2], spin=True
        )
        _, moved = self.__permutations(channels)
        # each spin's electrons in each channel, over the k-points of the
        # field; with its symmetry its k-points are one of each star, and the
        # average over the operations moves each atom's share to the others
        held = np.einsum("k,skb,skbc->sc", fixed["weights"], occupations, parts)
        held = held[:, moved].mean(axis=1) * self.__occupancy
        moments = held[0] - held[1] if self.spins == 2 else None
        if vectors is not None:  # spinors, without symmetry
            moments = np.einsum(
                "k,skb,skbcx->cx", fixed["weights"], occupations, vectors
            )
        filled = np.einsum("k,skb->", fixed["weights"], occupations)
        spilling = float(
            1.0
            - np.einsum("k,skb,skb->", fixed["weights"], occupations, totals) / filled
        )
        return OrbitalPopulations(
            channels=tuple(channels),
            populations=held.sum(axis=0),
            moments=moments,
            spilling=spilling,
            atoms=len(self.system),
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

        return self.__field(self.__total(self.__fixed["density"]) / BOHR**3, "e/Å^3")

    def magnetization(self, direction: ArrayLike | None = None) -> VolumetricField:
        """The magnetization density of the self-consistent field: spin up less
        spin down, or of noncollinear spins its component along a direction.

        Parameters
        ----------
        direction : array_like of float64, optional
            (3,) the Cartesian direction of the component, of noncollinear
            spins only. Default that of the magnetization of the cell, z where
            it is zero.

        Returns
        -------
        VolumetricField
            Bohr magnetons per Å³ on the grid of the density; its integral is
            the magnetization of the cell, of noncollinear spins along the
            direction.

        Raises
        ------
        InvalidParameter
            For a field without magnetization, a direction of collinear spins
            or a direction of zero length.
        """
        from mdapy.calculators._dft.calculator import BOHR

        rho = np.asarray(self.__fixed["density"])
        if self.spins == 2:
            if direction is not None:
                raise InvalidParameter("collinear spins have no direction to choose")
            return self.__field((rho[0] - rho[1]) / BOHR**3, "muB/Å^3")
        if not self.__magnetized:
            what = "magnetization" if self.spinors else "spin"
            raise InvalidParameter(
                f"the field has no {what}: DFT(magmoms=...) gives one"
            )
        if direction is None:
            whole = rho[1:].reshape(3, -1).sum(axis=1)
            size = np.linalg.norm(whole)
            unit = (
                whole / size
                if size > 1e-8 * rho[0].sum()
                else np.array([0.0, 0.0, 1.0])
            )
        else:
            unit = np.asarray(direction, dtype=float).reshape(3)
            if not np.linalg.norm(unit) > 0:
                raise InvalidParameter("the direction must not be zero")
            unit = unit / np.linalg.norm(unit)
        return self.__field(np.tensordot(unit, rho[1:], 1) / BOHR**3, "muB/Å^3")

    def dielectric(self, mesh: int | ArrayLike | None = None) -> DielectricResponse:
        """The high-frequency dielectric tensor and the Born effective charges
        of an insulator, by density-functional perturbation theory: the
        response of the bands of the self-consistent field to a homogeneous
        electric field, on a mesh of wave vectors through Γ.

        Parameters
        ----------
        mesh : int32 or array_like, optional
            Wave vectors along each reciprocal lattice vector, one count or
            (3,) int32. Default the same count along the three vectors, the
            fewest with at most 0.25 1/Å between neighbours.

        Returns
        -------
        DielectricResponse
            epsilon_inf (3, 3), the Born effective charges (N, 3, 3) in e and
            the mesh.

        Raises
        ------
        InvalidParameter
            For a mesh that is not positive, or with the settings the
            response does not take yet (spinors, r2SCAN, HSE06, DFT+U,
            constrained moments, a total magnetization, the dipole
            correction), or for an excited state or a cell with a charge.
        CalculationFailed
            For a metal, or if a band or the response does not converge.
        """
        fixed = self.__fixed
        self.__calculator._check_response(fixed, "dielectric")
        if mesh is None:
            # the same count along the three vectors: the mesh of q / n of the
            # reciprocal lattice, whatever basis the cell has, keeps its symmetry
            lengths = np.linalg.norm(fixed["reciprocal"], axis=1)
            count = max(1, int(np.ceil(lengths.max() / _DIELECTRIC_SPACING - 1e-9)))
            counts = np.full(3, count)
        else:
            counts = _repeat(mesh, "mesh")
        epsilon, born = self.__calculator._dielectric(self.__converge(), counts)
        return DielectricResponse(
            epsilon=epsilon, born_charges=born, mesh=np.asarray(counts, dtype=np.int32)
        )

    def dielectric_function(
        self,
        energies: ArrayLike | None = None,
        *,
        mesh: int | ArrayLike | None = None,
        bands: int | None = None,
        sigma: float | None = None,
        damping: float | None = None,
        scissors: float = 0.0,
    ) -> DielectricFunction:
        """The dielectric function at the frequencies of light, of independent
        electrons in the bands of the self-consistent field: the transitions
        between them and, of a metal, its free carriers, at the
        ``electron_temperature`` of the calculator, else at 0 K.

        Parameters
        ----------
        energies : array_like of float64, optional
            (W,) photon energies in eV, positive. Default 0.01 to 20 eV in
            steps of 0.01.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of
            a mesh through Γ. Default the fewest that leave at most
            0.08 1/Å between neighbours along each.
        bands : int32, optional
            Number of bands, from the lowest. Default as many as the highest
            photon energy and the temperature need.
        sigma : float64, optional
            Width in eV of a Gaussian for each transition; by default the
            linear tetrahedron method.
        damping : float64, optional
            The energy ħ/τ in eV of the damping of the free carriers, needed
            for a metal and without effect on an insulator.
        scissors : float64, optional
            Energy in eV by which the empty bands of an insulator are
            raised, the positions between the bands unchanged. Default 0.

        Returns
        -------
        DielectricFunction
            The photon energies, the dielectric tensor at each, its static
            limit without the free carriers, their squared plasma frequency,
            the mesh and the number of bands.

        Raises
        ------
        InvalidParameter
            For energies, a sigma, a damping, a mesh or bands that are not
            positive, scissors that are negative or given for a metal or with
            an electron temperature, a metal without damping, bands too flat
            for the tetrahedra without sigma, or with r2SCAN, HSE06, a
            functional of the electron temperature, spinors, constrained
            moments, a total magnetization, the dipole correction, DFT+U on
            ultrasoft or PAW pseudopotentials, an excited state or a cell
            with a charge.
        CalculationFailed
            If a band does not converge, or if the bands do not reach the
            highest photon energy.
        """
        from mdapy.calculators._dft import symmetry as symmetries

        fixed = self.__fixed
        self.__calculator._check_response(fixed, "dielectric_function")
        photons = (
            0.01 * np.arange(1, 2001)
            if energies is None
            else np.atleast_1d(np.asarray(energies, dtype=float))
        )
        if photons.ndim != 1 or photons.size == 0 or not (
            np.isfinite(photons).all() and photons.min() > 0
        ):  # fmt: skip
            raise InvalidParameter("energies must be positive, (W,) in eV")
        for name, value in (("sigma", sigma), ("damping", damping)):
            if value is not None and not (np.isfinite(value) and value > 0):
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
        if not (np.isfinite(scissors) and scissors >= 0):
            raise InvalidParameter(f"scissors must not be negative, not {scissors!r}")
        if bands is not None and int(bands) < 1:
            raise InvalidParameter(f"bands must be at least 1, not {bands!r}")
        # another number of bands that hold more than half at some wave
        # vectors: a metal, before its bands are solved
        held = (fixed["occupations"] > 0.5 * fixed["occupations"].max()).sum(axis=2)
        if damping is None and (held != held[:, :1]).any():
            raise InvalidParameter(_NEEDS_DAMPING)
        reciprocal = fixed["reciprocal"]
        if mesh is None:
            lengths = np.linalg.norm(reciprocal, axis=1)
            counts = np.maximum(1, np.ceil(lengths / _OPTICAL_SPACING - 1e-9))
            counts = counts.astype(np.int64)
        else:
            counts = np.asarray(_repeat(mesh, "mesh"), dtype=np.int64)
        k = _mesh(counts)
        rotations = np.eye(3, dtype=np.int32)[None]
        if fixed["symmetric"]:
            rotations = self.__operations().k_rotations()
        owner, operation, _ = symmetries.star_operations(k, rotations, self.__reversal)
        first, where = np.unique(owner, return_inverse=True)
        # k' = R^T k in fractions of the rows of the reciprocal lattice
        turned = (
            reciprocal.T @ np.swapaxes(rotations, 1, 2) @ np.linalg.inv(reciprocal.T)
        )
        temperature = self.__calculator.electron_temperature
        kt = 0.0 if temperature is None else units.BOLTZMANN * temperature
        reach = float(photons.max()) - scissors + _FILLED * kt
        count = self.bands if bands is None else int(bands)
        if bands is None:  # at the corners of the mesh, where few are enough
            corners = np.indices((2, 2, 2)).reshape(3, -1).T / 2.0
            for _ in range(_BAND_TRIES):
                top = float(self.energies(corners, bands=count)[..., -1].min())
                if top >= reach:
                    break
                count = self.__more_bands(count, top, reach)
        electrons = sum(fixed["pseudos"][i].valence for i in fixed["kinds"])
        for _ in range(_BAND_TRIES if bands is None else 1):
            e, velocities = self.__calculator._velocities(fixed, k[first], count)
            e = e - self.fermi
            try:
                return _dielectric_function(
                    photons, e, velocities, where, turned[operation], counts,
                    reciprocal, electrons, self.__occupancy, operations=turned, kt=kt,
                    sigma=sigma, damping=damping, scissors=float(scissors),
                )  # fmt: skip
            except _Short:
                top = float(e[..., -1].min())
                used, count = count, self.__more_bands(count, top, reach)
        raise CalculationFailed(
            f"{used} bands reach {top:.4g} eV above the Fermi level, not the highest "
            f"photon energy of {photons.max():g} eV above the states that are filled: "
            "give more bands or lower energies"
        )

    def energy_loss(
        self,
        q: ArrayLike,
        energies: ArrayLike | None = None,
        *,
        mesh: int | ArrayLike | None = None,
        broadening: float = 0.5,
        kernel: str = "adiabatic",
        cutoff: float = 80.0,
    ) -> EnergyLoss:
        """The energy loss of fast electrons or X-rays to the valence electrons
        at finite momentum transfers, from all bands of the self-consistent
        field, at the ``electron_temperature`` of the calculator when it has one.

        Parameters
        ----------
        q : array_like of float64
            (3,) or (Q, 3) momentum transfers in 1/Å, Cartesian, with the factor
            2π; not zero. They may lie outside the first Brillouin zone.
        energies : array_like of float64, optional
            (W,) energy losses in eV, positive. Default 0.05 to 50 eV in steps
            of 0.05.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of a
            mesh through Γ. Default about the fewest that leave at most 0.1 1/Å
            between neighbours and join ``q``.
        broadening : float64, optional
            Half width at half maximum in eV of the Lorentzian of each
            transition. Default 0.5.
        kernel : {"adiabatic", "rpa"}, optional
            How the electrons respond to each other: by the Coulomb interaction
            and the change of the exchange-correlation potential of the
            functional, or by the Coulomb interaction alone. Default
            "adiabatic".
        cutoff : float64, optional
            Largest kinetic energy in eV of the plane waves of the response, at
            most ``encut``. Default 80.

        Returns
        -------
        EnergyLoss
            The inverse dielectric function at each momentum transfer and
            energy, from which the loss function, the plasmon energies and the
            dynamic structure factor follow.

        Raises
        ------
        InvalidParameter
            For a momentum transfer of zero or beyond ``cutoff``, energies, a
            broadening, a cutoff or a mesh that are not positive, a cutoff above
            ``encut``, another kernel, a cell that does not fit the GPU, a
            density that vanishes somewhere with the adiabatic kernel, or with
            the smearing of Methfessel and Paxton or of Marzari and Vanderbilt,
            r2SCAN, HSE06, a functional of the electron temperature, spinors,
            constrained moments, a total magnetization, the dipole correction,
            DFT+U, an excited state or a cell with a charge. Also for an
            ultrasoft or PAW pseudopotential whose overlap is not positive for
            all plane waves of ``encut``.

        Warns
        -----
        UserWarning
            If the mesh is too coarse for ``broadening``, or for a momentum
            transfer shorter than two of its steps.
        """
        fixed, calculator = self.__fixed, self.__calculator
        calculator._check_response(fixed, "energy_loss")
        waves = np.atleast_2d(np.asarray(q, dtype=float))
        if waves.ndim != 2 or waves.shape[1] != 3 or not np.isfinite(waves).all():
            raise InvalidParameter("q must be (3,) or (Q, 3) in 1/Å")
        if not len(waves) or np.linalg.norm(waves, axis=1).min() < 1e-3:
            raise InvalidParameter(
                "q must not be zero: dielectric_function(...).energy_loss is the loss "
                "of a small momentum"
            )
        losses = (
            0.05 * np.arange(1, 1001)
            if energies is None
            else np.atleast_1d(np.array(energies, dtype=float))
        )
        if losses.ndim != 1 or losses.size == 0 or not (
            np.isfinite(losses).all() and losses.min() > 0
        ):  # fmt: skip
            raise InvalidParameter("energies must be positive, (W,) in eV")
        if not (np.isfinite(broadening) and broadening > 0):
            raise InvalidParameter(f"broadening must be positive, not {broadening!r}")
        if kernel not in ("adiabatic", "rpa"):
            raise InvalidParameter(
                f'kernel must be "adiabatic" or "rpa", not {kernel!r}'
            )
        if not 0 < cutoff <= calculator.encut * (1 + 1e-9):
            raise InvalidParameter(
                "cutoff must be positive and at most encut, "
                f"{calculator.encut:g} eV, not {cutoff!r}"
            )
        reciprocal = fixed["reciprocal"]
        fractions = waves @ np.linalg.inv(reciprocal)
        if mesh is None:
            from mdapy.calculators._dft import energy_loss

            counts = energy_loss.mesh_of(
                fixed, fractions, np.linalg.norm(reciprocal, axis=1), _LOSS_SPACING
            )
        else:
            counts = np.asarray(_repeat(mesh, "mesh"), dtype=np.int64)
        lengths = np.linalg.norm(waves, axis=1)
        spacing = float((np.linalg.norm(reciprocal, axis=1) / counts).max())
        if lengths.min() < 2 * spacing * (1 - 1e-9):
            warnings.warn(
                f"a momentum transfer of {lengths.min():.3g} 1/Å is shorter than two "
                f"steps of the mesh, each {spacing:.3g} 1/Å: use a denser mesh, or "
                "dielectric_function(...).energy_loss for a small momentum",
                UserWarning,
                stacklevel=2,
            )
        widest = _LOSS_STEP * broadening / lengths.max()
        if spacing > widest * (1 + 1e-9):
            warnings.warn(
                f"the mesh is coarse for a broadening of {broadening:g} eV at "
                f"{lengths.max():.3g} 1/Å, where single transitions may show as false "
                f"peaks: use at most {widest:.2g} 1/Å between the wave vectors, or "
                f"a broadening of {broadening * spacing / widest:.2g} eV",
                UserWarning,
                stacklevel=2,
            )
        inverse, electrons = calculator._energy_loss(
            fixed, counts, fractions, losses,
            float(broadening), float(cutoff), kernel == "adiabatic",
        )  # fmt: skip
        return EnergyLoss(
            q=np.array(waves),
            energies=losses,
            inverse_epsilon=inverse,
            f_sum=electrons,
            volume=float(self.system.box.volume),
            temperature=float(calculator.electron_temperature or 0.0),
            broadening=float(broadening),
            mesh=counts.astype(np.int32),
        )

    def rpa(
        self,
        mesh: int | ArrayLike | None = None,
        *,
        exchange_mesh: int | ArrayLike | None = None,
        cutoff: float | None = None,
        frequencies: int = 16,
    ) -> RPAEnergy:
        """The energy with exact exchange and the correlation energy of the
        random-phase approximation, both of the bands of the self-consistent
        field, all those of its plane waves.

        Parameters
        ----------
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, one
            count or (3,) int32, of a mesh through Γ. Default that of the
            self-consistent field.
        exchange_mesh : int32 or array_like, optional
            The same of the exact exchange of an insulator. Default twice
            ``mesh``; a metal takes ``mesh`` alone.
        cutoff : float64, optional
            Largest kinetic energy in eV of the plane waves of the response,
            at most two thirds of ``encut``. Default half of ``encut``.
        frequencies : int32, optional
            Number of imaginary frequencies. Default 16.

        Returns
        -------
        RPAEnergy
            The energy and its parts, the correlation energy for each cutoff,
            and the dielectric tensor at the imaginary frequencies.

        Raises
        ------
        InvalidParameter
            For a mesh, a cutoff or frequencies that are not positive, a
            cutoff above two thirds of ``encut``, an ``exchange_mesh`` of a
            metal, a cell that does not fit the GPU, a metal with the smearing
            of Methfessel and Paxton or of Marzari and Vanderbilt, or with
            ultrasoft or PAW pseudopotentials, r2SCAN, HSE06, an electron
            temperature, spinors, constrained moments, a total magnetization,
            the dipole correction, DFT+U, an excited state or a cell with a
            charge.
        """
        fixed = self.__fixed
        calculator = self.__calculator
        calculator._check_response(fixed, "rpa")
        counts = fixed["mesh"] if mesh is None else _repeat(mesh, "mesh")
        if exchange_mesh is not None:
            exchange_mesh = _repeat(exchange_mesh, "exchange_mesh")
        if int(frequencies) < 1:
            raise InvalidParameter(
                f"frequencies must be at least 1, not {frequencies!r}"
            )
        found = calculator._rpa(fixed, counts, exchange_mesh, cutoff, int(frequencies))
        replaced = found["exchange"] + found["correlation"] - found["semilocal"]
        return RPAEnergy(
            # with half of -TS: what is left changes least with the smearing
            energy=fixed["energy"] - 0.5 * fixed["entropy"] + replaced,
            entropy_term=fixed["entropy"],
            plasma_frequency=found["plasma"],
            **{
                name: found[name]
                for name in (
                    "error", "exchange", "correlation", "semilocal", "cutoffs",
                    "correlations", "frequencies", "dielectric", "mesh",
                    "exchange_mesh", "bands",
                )
            },
        )  # fmt: skip

    def gw(
        self,
        kpoints: ArrayLike | None = None,
        bands: ArrayLike | None = None,
        *,
        mesh: int | ArrayLike | None = None,
        cutoff: float | None = None,
    ) -> QuasiparticleEnergies:
        """The quasiparticle energies of a crystal with a gap in the one-shot GW
        approximation, on the bands of the self-consistent field, all those of its
        plane waves.

        Parameters
        ----------
        kpoints : array_like, optional
            (K, 3) float64 or one of (3,) wave vectors, fractions of the
            reciprocal lattice vectors. Default those of ``mesh`` that no
            symmetry of the crystal relates; others take longer.
        bands : array_like, optional
            (2,) int32 the first and the last band, counted from 0. Default the
            four highest occupied and the four lowest empty ones.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, one
            count or (3,) int32, of a mesh through Γ for the response and the
            screened interaction. Default that of the self-consistent field.
        cutoff : float64, optional
            Largest kinetic energy in eV of the plane waves of the response,
            at most two thirds of ``encut``. Default half of ``encut``.

        Returns
        -------
        QuasiparticleEnergies
            The energies, their parts and their uncertainty.

        Warns
        -----
        UserWarning
            For energies beside the gap that are doubtful: less than 0.6 of the
            state is in the quasiparticle, or the equation has several
            solutions.

        Raises
        ------
        InvalidParameter
            For a metal, wave vectors, bands or a
            cutoff that there are not, a cell that does not fit the GPU, a
            pseudopotential with d or f electrons but not the others of their
            shell, or with ultrasoft or PAW pseudopotentials, r2SCAN, HSE06,
            an electron temperature, spinors, constrained moments, a total
            magnetization, the dipole correction, DFT+U, an excited state or
            a cell with a charge.
        """
        return QuasiparticleEnergies(
            **self.__quasiparticles(kpoints, bands, mesh, cutoff)
        )

    def gw_band_structure(
        self,
        path: str | Sequence[Sequence[tuple[str, ArrayLike]]],
        *,
        points: int = 11,
        bands: ArrayLike | None = None,
        mesh: int | ArrayLike | None = None,
        cutoff: float | None = None,
    ) -> QuasiparticleBandStructure:
        """The quasiparticle energies of ``gw`` along a path through the
        Brillouin zone, each of its wave vectors computed.

        Parameters
        ----------
        path : str or sequence of sequences of (str, array_like)
            As of ``band_structure``.
        points : int32, optional
            Number of wave vectors on each line, its ends included.
            Default 11.
        bands, mesh, cutoff : optional
            As of ``gw``.

        Returns
        -------
        QuasiparticleBandStructure
            The energies of ``gw`` at the wave vectors of the path, their
            distances along it and the labels of the special points.

        Warns
        -----
        UserWarning
            As ``gw``.

        Raises
        ------
        InvalidParameter
            For a path that is none of these, fewer than 2 points, or what
            ``gw`` refuses.
        """
        k, distances, labels, _ = self.__sampled(path, points)
        # a wave vector that the path meets twice is computed once
        _, first, place = np.unique(
            np.rint(k * 1e8).astype(np.int64),
            axis=0, return_index=True, return_inverse=True,
        )  # fmt: skip
        place = place.ravel()
        found = self.__quasiparticles(k[first], bands, mesh, cutoff)
        for name, value in found.items():
            if isinstance(value, np.ndarray) and value.ndim == 3:
                found[name] = value[:, place]
        found["kpoints"] = k
        found["_tables"] = tuple(tuple(x[p] for p in place) for x in found["_tables"])
        return QuasiparticleBandStructure(**found, distances=distances, labels=labels)

    def __quasiparticles(
        self, kpoints: Any, bands: Any, mesh: Any, cutoff: float | None
    ) -> dict[str, Any]:
        """The attributes of ``QuasiparticleEnergies``, and its warning."""
        fixed = self.__fixed
        calculator = self.__calculator
        calculator._check_response(fixed, "gw")
        counts = fixed["mesh"] if mesh is None else _repeat(mesh, "mesh")
        if kpoints is not None:
            kpoints = np.atleast_2d(np.asarray(kpoints, dtype=float))
            if kpoints.ndim != 2 or kpoints.shape[1] != 3 or len(kpoints) == 0:
                raise InvalidParameter("kpoints are (K, 3) wave vectors")
        if bands is not None:
            found = np.asarray(bands)
            if found.shape != (2,) or (found != np.rint(found)).any():
                raise InvalidParameter("bands are the first and the last band")
            bands = (int(found[0]), int(found[1]))
        found = calculator._gw(fixed, counts, kpoints, bands, cutoff)
        told = found["told"]
        if told:
            _, k, band = told[0]
            least = float(found["renormalization"].min())
            warnings.warn(
                f"{len(told)} of {found['energies'].size} energies are doubtful, "
                f"the first of band {band} at "
                f"{np.round(found['kpoints'][k], 4).tolist()}: less than 0.6 of the "
                f"state is in the quasiparticle (the least is {least:.2f}), or the "
                "equation has several solutions. self_energy shows them; a finer "
                "mesh may change them",
                stacklevel=3,
            )
        fermi = self.fermi
        return {
            "energies": found["energies"] - fermi,
            "kohn_sham": found["kohn_sham"] - fermi,
            "occupied": found["held"],
            "fermi": fermi,
            "_tables": tuple(
                tuple(tuple((e - fermi, x) for e, x in k) for k in of_spin)
                for of_spin in found["tables"]
            ),
            **{
                name: found[name]
                for name in (
                    "errors", "exchange", "correlation", "semilocal",
                    "renormalization", "doubtful", "kpoints", "bands", "mesh",
                    "cutoffs", "dielectric",
                )
            },
        }  # fmt: skip

    def __more_bands(self, bands: int, top: float, reach: float) -> int:
        """More bands than bands, whose highest ends at top eV from the Fermi
        level, to reach reach eV: half as many more, or those of free
        electrons up to there, counted from the highest band down, and a
        tenth."""
        from mdapy.calculators._dft.calculator import _FREE_STATES

        states = _FREE_STATES * self.system.box.volume
        states *= 2.0 if self.spinors else 1.0
        depth = (bands / states) ** (2.0 / 3.0)
        return max(
            math.ceil(_MORE_BANDS * bands),
            math.ceil(1.1 * states * (depth + max(reach - top, 0.0)) ** 1.5),
        )

    def phonons(
        self,
        supercell: int | ArrayLike,
        *,
        mesh: int | ArrayLike | None = None,
        symmetry: bool | None = None,
    ) -> Phonons:
        """Harmonic phonons by density-functional perturbation theory: the
        response of the bands of the self-consistent field to displacements
        of the atoms at each wave vector that a supercell repeats, without
        building the supercell.

        Parameters
        ----------
        supercell : int32 or array_like
            Repeats of the cell along its vectors, one count or (3,) int32:
            the dynamical matrices are found at the wave vectors (i / n1,
            j / n2, k / n3), and their Fourier sum gives the force constants
            of this supercell, as displaced atoms in it would.
        mesh : int32 or array_like, optional
            Wave vectors of the electrons along each reciprocal lattice
            vector, one count or (3,) int32, on a mesh through Γ. Default the
            mesh of the self-consistent field.
        symmetry : bool, optional
            Use the symmetry of the crystal, found by spglib, and time
            reversal: the dynamical matrices only at the wave vectors they do
            not relate to others, each from the wave vectors of the electrons
            and the atoms that the operations keeping it do not relate (with
            ultrasoft pseudopotentials or PAW datasets from all of them).
            Default None, which means True.

        Returns
        -------
        Phonons
            The force constants, made symmetric and summing to zero over the
            atoms, which give frequencies, band structures, densities of
            states and thermal properties. For a polar crystal add the
            non-analytic correction with ``with_dielectric``.

        Raises
        ------
        InvalidParameter
            For a supercell or mesh that is not positive integers, a box
            that is not periodic in every direction, an atom without a mass,
            or with the settings the response does not take yet (spinors,
            r2SCAN, HSE06, DFT+U, constrained moments, a total
            magnetization, the dipole correction), or for an excited state
            or a cell with a charge.
        CalculationFailed
            If a band or the response does not converge.
        """
        return self.__respond(supercell, mesh, symmetry)[0]

    def __crystal(self) -> System:
        """The cell with the first moments of its field, collinear, as its column
        ``magmoms``."""
        if self.spins != 2:
            return _without_moments(self.system)
        moments = np.asarray(self.__fixed["moments"], dtype=float)
        return _without_moments(self.system).with_columns(magmoms=moments)

    def __respond(
        self,
        supercell: int | ArrayLike,
        mesh: int | ArrayLike | None,
        symmetry: bool | None,
        tensors: Any = None,
        radii: np.ndarray | None = None,
        raw: bool = False,
    ) -> tuple[Phonons, Any]:
        """``phonons``, and with a callable tensors a (3 N, 3 N) matrix of
        each wave vector of the supercell that turns as the dynamical matrix
        does, (Q, 3 N, 3 N) complex in the order of ``_dynamical.mesh_points``,
        else None: tensors(place, count, index, q, potential) gives that of
        the wave vector q, the place-th of count that the symmetry does not
        relate and the index-th of the mesh, from the change of the potential
        that the calculator's ``_dynamical`` keeps. With raw, instead of the
        matrices of tensors: the force constants as the response gives them,
        without the sum rule (``_dynamical.force_constants``); with radii (N,)
        float64 in bohr, of two spins, the changes of the moments of smooth
        spheres of these inner radii (``_dynamical.moment_constants``) in Bohr
        magnetons/Å, else None; the largest part of points where a density
        crosses zero, eV/Å²; and the number of displacements solved."""
        fixed = self.__fixed
        self.__calculator._check_response(fixed, "phonons")
        if not self.system.box.pbc.all():
            raise InvalidParameter(
                "phonons by perturbation theory need a box periodic in every direction"
            )
        repeats = _repeat(supercell, "supercell")
        counts = (
            np.asarray(fixed["mesh"], dtype=int)
            if mesh is None
            else _repeat(mesh, "mesh")
        )
        # electron_phonon, which gives tensors, has warned before its bands
        if tensors is None and self.__calculator.smearing != "fixed":
            _warn_apart(counts, repeats, 4)
        masses = _masses(self.system)
        fractions = np.asarray(fixed["positions"], dtype=float)
        # the operations that take every atom to one of the same first moment, and
        # of the same mass for tensors, which hold the masses
        crystal = self.__crystal()
        operations = _symmetry(
            crystal, symmetry, masses=None if tensors is None else masses
        )
        rotations, cartesian, atoms = (
            (np.eye(3, dtype=int)[None], np.eye(3)[None], np.arange(len(fractions))[None])
            if operations is None
            else (operations.rotations, operations.cartesian, operations.atoms)
        )  # fmt: skip
        fixed = self.__converge()
        points = _dynamical.mesh_points(repeats)
        # of several processes each takes the wave vectors of its turn, on its GPU
        comm = self.__calculator.comm
        size, rank = (1, 0) if comm is None else (comm.Get_size(), comm.Get_rank())
        known, failure, coupled = {}, None, {}
        turned: dict[int, list] = {}  # the changes of the moments
        crossings, solved = [0.0], 0
        first = _dynamical.irreducible(repeats, rotations)

        def response(place: int, index: int, q: np.ndarray, **given: Any) -> np.ndarray:
            if raw:
                nonlocal solved
                matrix, change, crossing = self.__calculator._dynamical(
                    fixed, counts, q, raw=True, radii=radii, **given
                )
                columns = given.get("atoms", np.arange(len(fractions)))
                if change is not None:
                    turned.setdefault(int(index), []).append((change, columns))
                crossings.append(crossing)
                solved += 3 * len(columns)
                return matrix
            if tensors is None:
                return self.__calculator._dynamical(fixed, counts, q, **given)
            matrix, potential = self.__calculator._dynamical(
                fixed, counts, q, keep=True, **given
            )
            coupled[int(index)] = tensors(place, len(first), int(index), q, potential)
            return matrix

        with together(comm):
            for place, index in enumerate(first):
                if place % size != rank:
                    continue
                q = points[index] - np.rint(points[index])
                try:
                    if operations is None:
                        known[int(index)] = response(place, index, q)
                        continue
                    # the operations that keep q, and the grid of the density: the
                    # displacements of the atoms they do not relate, on the wave
                    # vectors of the electrons they do not
                    group, reversals = _dynamical.small_group(
                        q, counts, rotations, operations.translations, fixed["grid"]
                    )
                    known[int(index)] = [
                        (
                            response(
                                place, index, q,
                                **({} if tensors else {"atoms": moved}),
                                operations=(
                                    rotations[group[keeping]],
                                    operations.translations[group[keeping]],
                                    reversals[keeping],
                                ),
                            ),
                            moved,
                        )
                        for moved, keeping in _dynamical.unrelated_atoms(
                            atoms[group], together=tensors is not None
                        )
                    ]  # fmt: skip
                except (CalculationFailed, InvalidParameter) as error:
                    if size == 1:
                        raise
                    failure = f"{type(error).__name__}: {error}"
                    break
        if size > 1:  # the failure of any process fails them all
            failure = next((f for f in comm.allgather(failure) if f), None)
            if failure is not None:
                kind, _, message = failure.partition(": ")
                raise (InvalidParameter if kind == "InvalidParameter" else CalculationFailed)(message)  # fmt: skip
            known = {i: m for part in comm.allgather(known) for i, m in part.items()}
            coupled = {i: m for part in comm.allgather(coupled) for i, m in part.items()}  # fmt: skip
        matrices = _dynamical.complete(
            repeats, fractions, rotations, cartesian, atoms, known
        )
        matrix = np.diag(repeats)
        constants = _dynamical.force_constants(repeats, matrices)
        whole_mesh: Any = None
        if raw:
            changes = None
            if radii is not None:
                changes = _dynamical.moment_constants(
                    repeats,
                    _dynamical.complete_moments(
                        repeats, fractions, rotations, cartesian, atoms, turned
                    ),
                )
            whole_mesh = constants, changes, max(crossings), solved
        if tensors is not None:
            whole_mesh = _dynamical.complete(
                repeats, fractions, rotations, cartesian, atoms, coupled
            )
        return (
            Phonons(crystal, matrix, _symmetrized(constants, matrix), masses),
            whole_mesh,
        )

    def hessian(self, supercell: int | ArrayLike) -> System:
        """The crystal repeated, as a labelled frame for the training of a
        potential: what ``DFT(hessian=True)`` gives for the supercell, from
        the responses of the cell at the wave vectors that the supercell
        repeats, without building its field.

        Parameters
        ----------
        supercell : int32 or array_like
            Repeats of the cell along its vectors, one count or (3,) int32.
            The mesh of the field along each vector must be a multiple of
            them, so that it is a mesh of the supercell.

        Returns
        -------
        System
            The cell repeated as ``mdapy.transform.replicate`` does, with the
            columns and the ``info`` of a result of the DFT: the energy and
            the virial in eV, the moments in Bohr magnetons and the settings
            those of the supercell; ``hessian``, ``hessian_projected`` and with collinear
            spins ``moment_response`` as ``DFT(hessian=True)`` gives them.

        Raises
        ------
        InvalidParameter
            For a supercell that is not positive integers or does not divide
            the mesh, a box that is not periodic in every direction, and what
            ``DFT(hessian=True)`` refuses.
        CalculationFailed
            If the field, a band or the response does not converge.
        """
        calculator, counts = self.__calculator, _repeat(supercell, "supercell")
        calculator._check_response(self.__fixed, "hessian")
        mesh = np.asarray(self.__fixed["mesh"], dtype=int)
        if (mesh % counts).any():
            raise InvalidParameter(
                f"the mesh of the field, {tuple(mesh.tolist())}, must be a multiple of the "
                f"supercell {tuple(counts.tolist())}: give kpoints to DFT"
            )
        n, copies = len(self.system), int(np.prod(counts))
        # the copies as replicate puts them, the first repeat the fastest
        cells = np.indices(tuple(counts[::-1])).reshape(3, -1).T[:, ::-1]
        apart = np.mod(cells[None] - cells[:, None], counts)  # from first to second
        place = (apart[..., 0] * counts[1] + apart[..., 1]) * counts[2] + apart[..., 2]

        def spread(blocks: np.ndarray) -> np.ndarray:
            """(n, n S, ...) of the first cell to (S, n, S, n, ...) of all."""
            whole = blocks.reshape(n, copies, n, *blocks.shape[2:])[:, place]
            return np.moveaxis(whole, 0, 1)

        def unfolded(radii: np.ndarray | None) -> tuple:
            _, (constants, changes, crossing, solved) = self.__respond(
                counts, None, None, radii=radii, raw=True
            )
            size = 3 * n * copies
            matrix = spread(constants).transpose(0, 1, 4, 2, 3, 5).reshape(size, size)
            if changes is not None:
                changes = spread(changes).reshape(n * copies, size)
            return matrix, changes, crossing, {
                "method": "perturbation theory, unfolded from the wave vectors of the cell",
                "irreducible_displacements": solved,
            }  # fmt: skip

        result = calculator._repeated_label(self.system, self.__converge(), unfolded)
        info = {
            name: result.info[name] * copies
            for name in ("magnetization", "absolute_magnetization")
            if name in result.info
        }
        if result.entropy_term is not None:
            info["entropy_term"] = result.entropy_term * copies
        if "moment_response" not in result.info:
            info["moment_response"] = None  # of an older label of the system
        info["dft"] = _of_repeats(result.info["dft"], n, counts)
        return replicate(result.attach(self.system), counts).with_info(
            energy=result.energy * copies, virial=result.virial * copies, **info
        )

    def electron_phonon(
        self,
        supercell: int | ArrayLike,
        *,
        mesh: int | ArrayLike | None = None,
        temperature: float = 20000.0,
        sigma: float | None = None,
        symmetry: bool | None = None,
    ) -> ElectronPhononCoupling:
        """The coupling of the electrons of a metal to its phonons by
        density-functional perturbation theory: the elements of the
        first-order potentials between the states of equal energy, their
        spectral function at the Fermi level, and the electron-phonon
        coupling of the two-temperature model at any temperature of the
        electrons up to a highest.

        Parameters
        ----------
        supercell : int32 or array_like
            Repeats of the cell along its vectors, one count or (3,) int32,
            whose wave vectors are those of the phonons, as in ``phonons``.
        mesh : int32 or array_like, optional
            Wave vectors of the electrons along each reciprocal lattice
            vector, one count or (3,) int32, of the sums over pairs of states;
            the mesh starts off Γ, elsewhere for each phonon. The density of
            states takes twice as many. Default the fewest that leave at most
            0.2 1/Å between neighbours along each.
        temperature : float64, optional
            The highest temperature of the electrons in K that the bands
            reach. Default 20000.
        sigma : float64, optional
            Width in eV of the Gaussian exp(-(e / sigma)²) that stands for
            each of the two delta functions of the energies. Default a width
            for each pair of states, the change of their energies over a step
            of the mesh.
        symmetry : bool, optional
            As in ``phonons``. Default None, which means True.

        Returns
        -------
        ElectronPhononCoupling
            The phonons with the coupling of each, the coupling constant and
            moment, the spectral function, and the coupling at temperatures
            of the electrons with its table for ``TwoTemperature``.

        Raises
        ------
        InvalidParameter
            For an insulator (``smearing="fixed"``, or no states at the Fermi
            level), spin, ultrasoft pseudopotentials or PAW datasets, a
            supercell, mesh, temperature or sigma that is not positive, or
            what ``phonons`` refuses.
        CalculationFailed
            If a band or the response does not converge.
        """
        fixed = self.__fixed
        self.__calculator._check_response(fixed, "electron_phonon")
        if self.__calculator.smearing == "fixed":
            raise InvalidParameter(
                "the electron-phonon coupling is that of a metal, with states at its "
                "Fermi level: not with smearing='fixed'"
            )
        if np.ndim(temperature) or not 0 < temperature < np.inf:
            raise InvalidParameter(f"temperature must be positive, not {temperature!r}")
        if sigma is not None and not (np.ndim(sigma) == 0 and 0 < sigma < np.inf):
            raise InvalidParameter(f"sigma must be positive, not {sigma!r}")
        repeats = _repeat(supercell, "supercell")
        _warn_apart(np.asarray(fixed["mesh"], dtype=int), repeats, 3)
        if mesh is None:
            lengths = np.linalg.norm(fixed["reciprocal"], axis=1)
            counts = np.maximum(3, np.ceil(lengths / _COUPLING_SPACING - 1e-9)).astype(int)  # fmt: skip
        else:
            counts = _repeat(mesh, "mesh")

        fixed = self.__converge()

        # the density of states, its energies from the level that holds the
        # electrons on its own mesh, and how far the bands must reach
        shift = self.__level(2 * counts)

        def reached(energies: np.ndarray, density: np.ndarray) -> tuple:
            energies = energies - shift
            potential = _thermal(energies, density, np.array([float(temperature)]))[3]
            return energies, density, float(potential[0])

        dos_energies, dos, potential = self._excitations(
            float(temperature), 2 * counts, reached
        )
        at_fermi = float(np.interp(0.0, dos_energies, dos, left=0.0))
        if not at_fermi > 0:
            raise InvalidParameter(
                "the density of states is zero at the Fermi level: the "
                "electron-phonon coupling is that of a metal"
            )
        kt = units.BOLTZMANN * float(temperature)
        top = max(potential, 0.0) + (_LEAST + 1.0) * kt
        below = dos_energies <= top
        states = float(np.trapezoid(dos[below], dos_energies[below])) / 2.0
        masses = _masses(self.system)
        starts = _electron_phonon.offsets(int(np.prod(repeats)))
        base = _mesh(counts)
        inverse_masses = np.repeat(_electron_phonon._HBAR2 / (2.0 * masses), 3)
        # at q = 0, the border of the cell of a wave vector of the phonons in
        # steps of the mesh of the electrons: of balls of their volumes
        ratio = float(np.prod(counts) / np.prod(repeats)) ** (1.0 / 3.0)
        ball = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0) * ratio
        grid = _electron_phonon._STEP * np.arange(
            math.floor(float(dos_energies[0]) / _electron_phonon._STEP),
            math.ceil(top / _electron_phonon._STEP) + 1,
        )
        rows: dict[int, np.ndarray] = {}
        bands = max(self.bands, math.ceil(1.1 * states) + 1)

        def tensors(place, count, index, q, screened):
            nonlocal bands
            k = base + starts[place] / counts
            while True:
                first, second, elements = self.__calculator._coupling_elements(
                    fixed, k, q, screened, bands
                )
                first, second = (x - self.fermi - shift for x in (first, second))
                if min(first[:, -1].min(), second[:, -1].min()) >= top:
                    break
                bands += max(2, bands // 5)
            apart, middle = _electron_phonon.widths(
                _electron_phonon.slopes(first, counts),
                _electron_phonon.slopes(second, counts),
                sigma, 0.0 if q.any() else ball,
            )  # fmt: skip
            if not q.any():
                elements = _electron_phonon.without_translations(elements, masses)
            squares = np.einsum(
                "p,kpnm->knm", inverse_masses, elements.real**2 + elements.imag**2
            )
            rows[index] = _electron_phonon.strength(
                first, second, squares, apart, middle, grid
            )
            return _electron_phonon.fermi_tensor(first, second, elements, apart, middle)

        phonons, whole = self.__respond(supercell, None, symmetry, tensors)
        comm = self.__calculator.comm
        if comm is not None and comm.Get_size() > 1:
            rows = {i: r for part in comm.allgather(rows) for i, r in part.items()}
        # each wave vector stands for its star
        points = _dynamical.mesh_points(repeats)
        operations = _symmetry(self.__crystal(), symmetry, masses=masses)
        rotations = np.eye(3, dtype=int)[None] if operations is None else operations.rotations  # fmt: skip
        stars = _dynamical.stars(repeats, rotations)
        strengths = sum(np.mean(stars == i) * row for i, row in rows.items())
        modes = [
            _electron_phonon.mode_couplings(
                tensor,
                _dynamical.from_force_constants(repeats, phonons.force_constants, q),
                masses, 0.5 * at_fermi,
            )
            for q, tensor in zip(points, whole)
        ]  # fmt: skip
        return ElectronPhononCoupling(
            phonons=phonons, wave_vectors=points,
            frequencies=np.array([f for f, _ in modes]),
            mode_couplings=np.array([c for _, c in modes]),
            fermi_density=at_fermi, energies=grid, strengths=strengths,
            dos_energies=dos_energies, dos=dos,
            volume=float(self.system.box.volume), mesh=counts.astype(np.int32),
        )  # fmt: skip

    def __level(self, mesh: np.ndarray) -> float:
        """The energy in eV from the Fermi level of the field up to which the
        density of states of a mesh holds the electrons."""
        counts, e, where = self.__on_mesh(mesh, None)
        electrons = sum(
            self.__fixed["pseudos"][k].valence for k in self.__fixed["kinds"]
        )
        # the bands that end well below hold two electrons each, however narrow
        full = int((e.max(axis=(0, 1)) < -_WELL_BELOW).sum())
        e = e[..., full:]
        grid = _DOS_STEP * np.arange(
            np.floor((e.min() - 0.1) / _DOS_STEP), np.floor(e[..., -1].min() / _DOS_STEP) + 1
        )  # fmt: skip
        density = self.__dos(counts, e, where, grid, None).dos.sum(axis=0)
        held = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]))])
        return float(np.interp(electrons - 2.0 * full, _DOS_STEP * held, grid))

    def mesh_error(self, fold: int = 2) -> MeshError:
        """The error of the energy of the self-consistent field from its mesh
        of wave vectors: the band free energy at its potential on a mesh fold
        times denser less that on its own, every band converged. What the
        denser mesh changes in the density is left out.

        Parameters
        ----------
        fold : int32, optional
            How much denser along each reciprocal lattice vector the mesh
            compared is. Default 2.

        Returns
        -------
        MeshError
            The correction of the energy per atom and the two meshes.

        Raises
        ------
        InvalidParameter
            For a fold below 2, HSE06, constrained moments, a fixed total
            moment or an excitation.
        CalculationFailed
            If a band does not converge.
        """
        r = self.__calculator._mesh_error(self.__fixed, fold)
        return MeshError(
            correction=float(r["correction"]), mesh=r["mesh"], denser=r["denser"]
        )

    def magnetic_anisotropy(
        self, directions: ArrayLike, *, mesh: int | ArrayLike | None = None
    ) -> MagneticAnisotropy:
        """The energy of magnetic anisotropy by the force theorem, as Quantum
        ESPRESSO's lforcet: the magnetization of the collinear self-consistent
        field turned along each direction at every point, spin-orbit coupling
        added through the fully relativistic pseudopotentials, and the band
        free energy of the spinors of one pass at that density. Their
        differences are those of the total energy to first order in the
        change of the density.

        Parameters
        ----------
        directions : array_like
            (D, 3) float64 Cartesian directions of the magnetization, of any
            length but zero, or (3,) one.
        mesh : int32 or array_like, optional
            Wave vectors along each reciprocal lattice vector, one count or
            (3,) int32, on a mesh through Γ. Default that of the
            self-consistent field; anisotropies of micro- to millielectronvolts
            need dense ones.

        Returns
        -------
        MagneticAnisotropy
            The band free energy along each direction less that along the
            first, the band energies, the Fermi levels, the wave vectors
            solved and the mesh.

        Raises
        ------
        InvalidParameter
            For directions that are not (D, 3) or (3,), or of zero length, a
            mesh that is not positive, a field without collinear spin, without
            fully relativistic pseudopotentials, or with ultrasoft or PAW
            ones, DFT+U or HSE06.
        CalculationFailed
            If a band does not converge.
        """
        axes = np.asarray(directions, dtype=float)
        if axes.shape == (3,):
            axes = axes[None]
        if axes.ndim != 2 or axes.shape[1] != 3 or len(axes) == 0:
            raise InvalidParameter("directions must be (D, 3) or (3,)")
        lengths = np.linalg.norm(axes, axis=1)
        if not (lengths > 0).all() or not np.isfinite(lengths).all():
            raise InvalidParameter("every direction must be finite and not zero")
        axes = axes / lengths[:, None]
        counts = (
            np.asarray(self.__fixed["mesh"], dtype=int)
            if mesh is None
            else _repeat(mesh, "mesh")
        )
        rows = self.__calculator._force_theorem(self.__fixed, axes, counts)
        free = np.array([r["band"] + r["entropy"] for r in rows])
        return MagneticAnisotropy(
            directions=axes,
            energies=free - free[0],
            band_energies=np.array([r["band"] for r in rows]),
            fermi=np.array([r["fermi"] for r in rows]),
            kpoints=np.array([r["kpoints"] for r in rows], dtype=np.int32),
            mesh=np.asarray(counts, dtype=np.int32),
        )

    def kinetic_energy_density(self) -> VolumetricField:
        """The kinetic energy density of the valence electrons of the
        self-consistent field, (1/2) sum_b f_b |grad psi_b|^2 over its bands,
        both spins, of the pseudo-wavefunctions.

        Returns
        -------
        VolumetricField
            eV per Å³ on the grid of the density; its integral is the kinetic
            energy of the bands.
        """
        from mdapy.calculators._dft.calculator import BOHR, HARTREE

        total = self.__total(self.__fixed["kinetic_density"])
        return self.__field(total * HARTREE / BOHR**3, "eV/Å^3")

    def elf(self) -> VolumetricField:
        """The electron localization function of Becke and Edgecombe, in the
        form of Savin et al., of the valence electrons: 1 / (1 + chi^2), with
        chi = (tau - tau_W + 5e-6) / tau_TF, tau the kinetic energy density of
        the bands, tau_W = |grad n|^2 / (8 n) that of a single orbital (von
        Weizsäcker) and tau_TF = (3/10) (3 pi^2)^(2/3) n^(5/3) that of the
        uniform gas (Thomas and Fermi), in hartree atomic units; with spin, the
        sums of tau_W and tau_TF of each spin, tau_TF of a spin (3/10) (6
        pi^2)^(2/3) n_s^(5/3). Of magnetized spinors the spins are those along
        the magnetization m at each point, (n +- |m|) / 2, and tau_W the least
        kinetic energy density of spinors of the density and magnetization
        and their gradients there (_spinor_weizsaecker), the collinear one
        where m keeps its direction. The small 5e-6 is Quantum ESPRESSO's, of
        whose pp.x (plot_num 8) this is the field without spinors; zero where
        a density is not positive.

        Returns
        -------
        VolumetricField
            Values from 0 to 1 on the grid of the density: near 1 where the
            electrons pair, as in bonds and lone pairs, 1/2 in the uniform gas.
        """
        from mdapy.calculators._dft import loader

        fixed = self.__fixed
        cell = np.asarray(fixed["cell"], dtype=float)
        grid = tuple(fixed["grid"])
        rho = np.asarray(fixed["density"])
        total_tau = self.__total(fixed["kinetic_density"])
        # the gradients of densities from their components on the sphere
        miller, _, _, _ = loader.module().sphere(
            cell, [0.0, 0.0, 0.0], fixed["density_cutoff"], grid
        )
        index = tuple(np.mod(miller, grid).T)
        g = miller @ (2 * math.pi * np.linalg.inv(cell).T)

        def gradient(field: np.ndarray) -> np.ndarray:
            components = np.fft.fftn(field)[index]
            out = np.empty((3, *grid))
            for d in range(3):
                box = np.zeros(grid, dtype=complex)
                box[index] = 1j * g[:, d] * components
                out[d] = np.fft.ifftn(box).real
            return out

        if self.__magnetized:
            magnetization = rho[1:4]
            weizsaecker, up, down = _spinor_weizsaecker(
                rho[0],
                gradient(rho[0]),
                magnetization,
                np.stack([gradient(c) for c in magnetization]),
            )
            spins = np.stack([up, down])
            positive = np.all(spins > 1e-30, axis=0)
        else:
            spins = rho if self.spins == 2 else self.__total(rho)[None]
            positive = np.all(spins > 1e-30, axis=0)
            weizsaecker = np.zeros(grid)
            for n in spins:
                safe = np.where(positive, n, 1.0)
                square = (gradient(n) ** 2).sum(axis=0)
                weizsaecker += np.where(positive, square / (8 * safe), 0.0)
        uniform = np.zeros(grid)
        factor = 0.3 * (3 * math.pi**2 * (2 if len(spins) == 2 else 1)) ** (2 / 3)
        for n in spins:
            uniform += factor * np.where(positive, n, 0.0) ** (5 / 3)
        chi = (total_tau - weizsaecker + 5e-6) / np.where(positive, uniform, 1.0)
        return self.__field(np.where(positive, 1.0 / (1.0 + chi**2), 0.0), "")

    def __window(
        self,
        edges: tuple[float, float, float],
        counts: np.ndarray,
        keeping: Any = None,
        **passes: Any,
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
        """The states of a window of energies (low, high, width) in eV from
        the Fermi level, on a mesh of wave vectors: the operations that reduce
        it, those of the field or the part that keeping (a function of them)
        picks, the irreducible wave vectors and their weights, and their
        energies (S, K, B) in eV from the Fermi level. passes, on_pass,
        on_result and shared of ``_bands``, are functions of the weights and
        of the number of bands; the arrays of shared start from zero with
        each number of bands."""
        from mdapy.calculators._dft import symmetry as symmetries
        from mdapy.calculators._dft.calculator import HARTREE

        fixed = self.__fixed
        group = symmetries.identity(len(fixed["kinds"]))
        if fixed["symmetric"]:
            group = self.__operations()
        if keeping is not None:
            group = symmetries.part(group, keeping(group))
        group = symmetries.on_mesh(group, counts, np.zeros(3))
        k, weights = symmetries.irreducible(
            _mesh(counts), group.k_rotations(), self.__reversal
        )
        low, high, width = edges
        reach = max(low, high) + _tunneling._REACH * width
        level = self.fermi
        window = ((low + level) / HARTREE, (high + level) / HARTREE, width / HARTREE)
        shared = passes.pop("shared")
        count = self.bands
        for _ in range(_BAND_TRIES):
            for array in shared:
                array[...] = 0.0
            e = self.__calculator._bands(
                fixed, k, count, symmetry=group, weights=weights, shared=shared,
                extra={"window": window},
                **{name: made(weights, count) for name, made in passes.items()},
            ) - self.fermi  # fmt: skip
            top = float(e[..., -1].min())
            if top > reach:
                return group, k, weights, e
            used, count = count, self.__more_bands(count, top, reach)
        raise CalculationFailed(
            f"{used} bands reach {top:.4g} eV above the Fermi level, not the end of the "
            f"window at {reach:.4g} eV"
        )

    def __width(self, sigma: float | None) -> float:
        """The width in eV of the edges of a window: by default that of the
        smearing of the field."""
        if sigma is None:
            fixed = self.__calculator.smearing == "fixed"
            return 0.0 if fixed else float(self.__calculator.sigma)
        if not 0.0 <= float(sigma) < math.inf:
            raise InvalidParameter(f"sigma must be 0 or more, not {sigma!r}")
        return float(sigma)

    def local_dos(
        self,
        low: float,
        high: float,
        *,
        mesh: int | ArrayLike | None = None,
        sigma: float | None = None,
    ) -> VolumetricField:
        """The local density of states between two energies: the density of
        the electrons that would fill the states there, and no others.

        Parameters
        ----------
        low, high : float64
            The energies in eV relative to ``fermi``.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of a
            mesh through Γ. Default the fewest that leave at most 0.15 1/Å
            between neighbours along each.
        sigma : float64, optional
            Width in eV of the edges of the window, steps of Gaussian smearing;
            0 for sharp ones. Default that of the smearing of the calculator,
            0 with fixed occupations.

        Returns
        -------
        VolumetricField
            e/Å³ on the grid of the density, both spins, with the augmentation
            charges of ultrasoft and PAW pseudopotentials; its integral is the
            number of states of the cell in the window.

        Raises
        ------
        InvalidParameter
            For energies that are not finite or not in order, a sigma that is
            negative, a mesh that is not one or three positive integers, or
            with constrained moments.
        CalculationFailed
            If a band does not converge, or the bands do not reach high.
        """
        from mdapy.calculators._dft.calculator import BOHR

        if not -math.inf < float(low) < float(high) < math.inf:
            raise InvalidParameter(f"low must be below high, not {low!r} and {high!r}")
        edges = _tunneling._edges(float(low), float(high), self.__width(sigma))
        total = np.zeros(np.shape(self.__fixed["density"]))

        def on_result(weights, _):
            def add(first: int, r: dict[str, Any]) -> None:
                part = weights[first : first + len(r["kpoints"])].sum()
                total[...] += part * np.asarray(r["density"])

            return add

        self.__window(edges, self.__counts(mesh), on_result=on_result, shared=(total,))
        return self.__field(self.__total(total) / BOHR**3, "e/Å^3")

    def stm(
        self,
        bias: float,
        *,
        side: str = "upper",
        mesh: int | ArrayLike | None = None,
        sigma: float | None = None,
        axis: int | str | None = None,
    ) -> TunnelingScan:
        """What a scanning tunneling microscope sees of a slab, in the
        approximation of Tersoff and Hamann: the density of the states between
        the Fermi level and the bias in the vacuum above a surface.

        Parameters
        ----------
        bias : float64
            The voltage of the sample in V: positive for the empty states up
            to this energy above the Fermi level, negative for the filled ones.
        side : str, optional
            The surface: ``"upper"``, which faces the vacuum along the box vector
            across it, or ``"lower"``. Default ``"upper"``.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of a
            mesh through Γ; one integer is that of both along the surface.
            Default the fewest that leave at most 0.15 1/Å between neighbours
            along the surface, and one across it.
        sigma : float64, optional
            Width in eV of the two edges of the window, as for ``local_dos``.
        axis : int32 or str, optional
            The box vector across the vacuum, as for ``work_function``.

        Returns
        -------
        TunnelingScan
            The density above the surface, from 1.5 Å (or the radius of the
            largest core) to 10 Å above its topmost atom, which
            gives images at constant height and at constant current.

        Raises
        ------
        InvalidParameter
            For a bias of zero, one that reaches the vacuum level or holds no
            state, another side, a sigma that is negative, a mesh that is not
            one or three positive integers, an axis that ``work_function``
            refuses, less vacuum than 5 Å, or with a charge, a fixed total
            moment, an excited state, constrained moments or HSE06.
        CalculationFailed
            If a band does not converge, or the bands do not reach the bias.
        """
        from mdapy.build._defects import _axis
        from mdapy.calculators._dft import dipole as dipoles
        from mdapy.calculators._dft import scf
        from mdapy.calculators._dft.calculator import BOHR, HARTREE

        fixed = self.__fixed
        if not (math.isfinite(bias) and bias != 0.0):
            raise InvalidParameter(f"bias must be a voltage other than 0, not {bias!r}")
        if side not in ("upper", "lower"):
            raise InvalidParameter(f'side must be "upper" or "lower", not {side!r}')
        functional = self.__calculator.functional or scf.functional_of(fixed["pseudos"])
        refused = {
            "total_magnetization, whose spins have a Fermi level each":
                fixed["total_magnetization"] is not None,
            "excitation": fixed["excited"],
            'functional="hse", whose exchange of the bands is no potential in the vacuum':
                functional == "hse",
        }  # fmt: skip
        for name, given in refused.items():
            if given:
                raise InvalidParameter(f"stm does not take {name}")
        if fixed["dipole"] is not None:
            along = int(fixed["dipole"][0])
        else:
            along = 2 if axis is None else _axis(axis)
        cell = np.asarray(fixed["cell"], dtype=float)
        fractions = np.asarray(fixed["positions"], dtype=float)
        start, jump, gap = dipoles.region(cell, fractions, along)
        end = 0.5 * gap
        if fixed["dipole"] is not None:
            end -= 0.5 * jump * dipoles.plane_distance(cell, along)
        if gap * BOHR < _tunneling._LEAST_VACUUM:
            raise InvalidParameter(f"{gap * BOHR:.1f} Å of vacuum hold no tip")
        if gap * BOHR < _tunneling._VACUUM:
            warnings.warn(
                f"the other surface is {gap * BOHR:.1f} Å away: leave "
                f"{_tunneling._VACUUM:g} Å or more",
                UserWarning,
                stacklevel=2,
            )
        phi = float(self.work_function(axis)[0 if side == "upper" else 1])
        width = self.__width(sigma)
        if bias >= phi:
            raise InvalidParameter(
                f"a bias of {bias:g} V reaches the vacuum level, {phi:.2f} eV above the "
                "Fermi level: its states do not decay"
            )
        surface = _tunneling._side(
            cell, fractions, along, side, (self.fermi + phi) / HARTREE
        )
        if mesh is None or np.ndim(mesh) == 0:
            counts = self.__counts(mesh)
            counts[along] = 1
        else:
            counts = self.__counts(mesh)
        heights = _tunneling._heights(
            BOHR * max(fixed["pseudos"][k].core_radius for k in fixed["kinds"])
        )
        edges = _tunneling._edges(min(bias, 0.0), max(bias, 0.0), width)
        widest = np.ceil(
            math.sqrt(2 * self.__calculator.encut / HARTREE)
            * np.linalg.norm(cell[list(surface.along)], axis=1) / (2 * math.pi)
        ) + 1  # fmt: skip
        vectors = cell[list(surface.along)] * BOHR
        shape = _tunneling._points(vectors, widest)
        sets = 4 if self.spinors else self.spins
        density = np.zeros((sets, len(heights), *shape))
        means, states = np.zeros(2), np.zeros(1)
        vacuum = _tunneling._Vacuum(surface, heights, shape, means)
        kept: dict[str, Any] = {}

        def on_pass(*_):
            return lambda first, state: kept.update(state=state)

        def on_result(weights, count):
            def add(first: int, r: dict[str, Any]) -> None:
                k = np.asarray(r["kpoints"])
                e = np.asarray(r["eigenvalues"]).reshape(self.spins, len(k), -1)
                e = e[..., :count]
                if (
                    e[..., -1].min() * HARTREE - self.fermi
                    <= edges[1] + _tunneling._REACH * width
                ):
                    return  # too few bands: this pass is made again
                planes = np.asarray(r["potential"]).reshape(-1, *fixed["grid"])
                planes = planes.mean(axis=tuple(1 + a for a in surface.along))
                fields, turn = _tunneling._fields(surface, planes, end)
                for s in range(self.spins):
                    for j in range(len(k)):
                        f = _tunneling._weights(e[s, j] * HARTREE - self.fermi, edges)
                        f *= self.__occupancy * weights[first + j]
                        held = f > 1e-12
                        states[0] += f.sum()
                        if not held.any():
                            continue
                        miller, bands = kept["state"].bands(s, j)
                        vacuum.add(
                            np.asarray(bands)[:count][held], np.asarray(miller), k[j],
                            e[s, j][held], f[held], fields[s], turn,
                            density if self.spinors else density[s : s + 1],
                        )  # fmt: skip

            return add

        group, *_ = self.__window(
            edges, counts,
            lambda all_: _tunneling._keeping(all_, along, surface.normal),
            on_pass=on_pass, on_result=on_result, shared=(density, means, states),
        )  # fmt: skip
        if states[0] < 1e-8:
            raise InvalidParameter(
                f"no state between the Fermi level and {bias:g} eV: take a larger bias"
            )
        _tunneling._check(means)
        if self.spins == 2:
            density = np.stack([density[0] + density[1], density[0] - density[1]])
        elif self.spinors and not self.__magnetized:
            density = density[:1].copy()
        _tunneling._symmetric(density, group, surface.along)
        np.maximum(density[0], 0.0, out=density[0])
        return TunnelingScan(
            density=density / BOHR**3, heights=heights, vectors=vectors,
            bias=float(bias), side=side, sigma=width, mesh=counts.astype(np.int32),
            work_function=phi,
        )  # fmt: skip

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
        total = self.__total(fixed["density"])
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

    def bonding_potential(
        self, *, orientation: Sequence[Sequence[int]] | None = None
    ) -> "BondingPotential":
        """What the bonds of the crystal change in its electrostatic potential for
        the electrons of a microscope: the density of the self-consistent field
        less that of free atoms. True free atoms take the place of those of the
        pseudopotentials, with the functional and the configuration of the files
        (PBE for r2SCAN and HSE06), so that the cores are those of the scattering
        factors of ``mdapy.analysis.microscopy``.

        Parameters
        ----------
        orientation : sequence of three directions, optional
            The directions of the crystal along x, y and z of the sample in the
            microscope, as for ``build_crystal``. Default the crystal lies in the
            sample as in the cell.

        Returns
        -------
        BondingPotential
            For ``TransmissionMicroscopy``, ``ConvergentBeamDiffraction`` and
            ``ScanningMicroscopy``, and the structure factors.

        Raises
        ------
        InvalidParameter
            For an excited state or a cell with a charge, or a pseudopotential whose
            free atom is not that of its configuration.
        """
        from mdapy.analysis.microscopy import BondingPotential
        from mdapy.calculators._dft.calculator import BOHR
        from mdapy.properties._deformation import deformation

        fixed = self.__fixed
        if fixed.get("excited"):
            raise InvalidParameter(
                "bonding_potential takes no excited state: a sample in a microscope "
                "is in its ground state"
            )
        if fixed["charge"] != 0.0:
            raise InvalidParameter(
                "no bonding potential of a charged cell: with its uniform background "
                "the density is not that of a sample"
            )
        change = deformation(fixed, self.__total(fixed["density"]))
        return BondingPotential(
            self.system,
            self.__field(change / BOHR**3, "e/Å^3"),
            orientation=orientation,
        )

    def bader(self) -> BaderResult:
        """Bader's partition of the valence density among the atoms, by the
        weight method of Yu and Trinkle on the grid of the density: the
        basins of the maxima of the valence density with the partial core
        charges of the pseudopotentials, which put a maximum at each nucleus.

        Returns
        -------
        BaderResult
            The charge, the volume and with spin the moment of each atom, the
            maxima away from the atoms, and the vacuum, where the density
            with the cores is below 1e-3 e/Å³.
        """
        from mdapy.calculators._dft import bader, loader, scf
        from mdapy.calculators._dft.calculator import BOHR

        fixed = self.__fixed
        cell = np.asarray(fixed["cell"], dtype=float)
        miller, _, _, _ = loader.module().sphere(
            cell, [0.0, 0.0, 0.0], fixed["density_cutoff"], tuple(fixed["grid"])
        )
        found = bader.analyze(
            fixed["density"], cell, fixed["positions"], fixed["kinds"],
            np.array([pp.valence for pp in fixed["pseudos"]], dtype=float),
            miller, scf.form_factors(cell, fixed["pseudos"], miller)[1],
        )  # fmt: skip
        return BaderResult(
            charges=found["charges"],
            volumes=found["volumes"] * BOHR**3,
            moments=found["moments"],
            nonnuclear=np.asarray(found["nonnuclear"]).reshape(-1, 3) @ cell * BOHR,
            vacuum_electrons=found["vacuum_electrons"],
            vacuum_volume=found["vacuum_volume"] * BOHR**3,
        )

    def field_gradients(
        self, isotopes: Mapping[str, str | float] | None = None
    ) -> FieldGradients:
        """The electric field gradients at the nuclei, which split the levels of
        nuclei with a quadrupole moment: what nuclear magnetic and quadrupole
        resonance and Mössbauer spectra measure. They follow from the density of
        the self-consistent field, with the all-electron orbitals of the PAW
        datasets inside the spheres.

        Parameters
        ----------
        isotopes : mapping of str to str or float64, optional
            By element the isotope of its nuclei, such as ``{"Cu": "65Cu"}``, or
            their quadrupole moment in barn. Default the most abundant isotope
            with a quadrupole moment of each element, such as 14N, 17O, 27Al and
            63Cu, and for iron and tin the excited states of the Mössbauer lines
            of 57Fe and 119Sn.

        Returns
        -------
        FieldGradients
            The tensor at each nucleus in V/Å², its principal values and axes, the
            asymmetry, the coupling constant C_Q in MHz and the splitting of the
            Mössbauer line in mm/s.

        Raises
        ------
        InvalidParameter
            With a pseudopotential that is no PAW dataset, or for an unknown isotope
            or a moment that is not finite.
        """
        fixed = self.__fixed
        elements = [fixed["pseudos"][k].element for k in fixed["kinds"]]
        return _field_gradients(fixed, elements, isotopes)

    def hyperfine(
        self, isotopes: Mapping[str, str | float] | None = None
    ) -> HyperfineTensors:
        """The magnetic hyperfine tensors of the nuclei of a defect or a
        molecule with a spin, from the spin density of the self-consistent
        field: the Fermi contact and the dipolar interaction, with the
        all-electron orbitals of the PAW datasets inside the spheres and the
        spin polarization of the frozen cores.

        Parameters
        ----------
        isotopes : mapping of str to str or float64, optional
            By element the isotope of its nuclei, such as ``{"N": "15N"}``, or
            their g factor. Default the most abundant isotope with a spin of each
            element: 1H, 13C, 14N, 17O, 29Si.

        Returns
        -------
        HyperfineTensors
            The tensor A of S · A · I of each nucleus in MHz, its isotropic and
            dipolar parts, that of the core, the principal values and axes.

        Raises
        ------
        InvalidParameter
            For a field without collinear spin or of less than half an unpaired
            electron, with a pseudopotential that is no PAW dataset, of r2SCAN,
            for an unknown isotope, or an element without one.
        CalculationFailed
            When the spin density of the core of an element does not converge.
        """
        from mdapy.calculators._dft import scf

        fixed = self.__fixed
        functional = self.__calculator.functional or scf.functional_of(fixed["pseudos"])
        elements = [fixed["pseudos"][k].element for k in fixed["kinds"]]
        return _hyperfine(fixed, elements, functional, isotopes)

    def zero_field_splitting(self) -> ZeroFieldSplitting:
        """The zero-field splitting of the high spin of a defect or a molecule
        by the magnetic dipolar interaction of its electrons, to first order
        in the occupied orbitals of the self-consistent field at Γ. Each
        electron meets those within half the thickness of the box, none of
        the images of the others; the part of spin-orbit coupling, of second
        order, is not in it.

        Returns
        -------
        ZeroFieldSplitting
            The tensor D of S · D · S in MHz, its D and E, the principal axes,
            the tensor of the unpaired electrons alone, the spin and the
            expectation value of S².

        Raises
        ------
        InvalidParameter
            For a field without collinear spin, on other k-points than Γ, with
            ultrasoft or PAW pseudopotentials, with bands partly filled, or of
            a spin below 1.
        CalculationFailed
            If a band does not converge.
        """
        from mdapy.calculators._dft.calculator import BOHR

        fixed = self.__fixed
        occupied = _occupied(fixed)
        orbitals = []

        def on_pass(_: int, state) -> None:
            for spin, held in enumerate(occupied):
                miller, psi = state.bands(spin, 0)
                orbitals.append((np.asarray(psi)[held], np.asarray(miller)))

        # no empty bands, which converge the slowest
        count = 1 + int(np.concatenate(occupied).max())
        self.__calculator._bands(fixed, np.zeros((1, 3)), count, on_pass=on_pass)
        (up, miller), (down, _) = orbitals
        return _spin_spin(up, down, miller, np.asarray(fixed["cell"]) * BOHR)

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
            of the dipole correction, or for a cell with a charge.
        """
        from mdapy.build._defects import _axis
        from mdapy.calculators._dft import dipole as dipoles

        fixed = self.__fixed
        if fixed["charge"] != 0.0:
            raise InvalidParameter(
                "no work function of a charged cell: with its uniform background "
                "the potential has no level in the vacuum"
            )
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
        if sigma is not None and not sigma > 0:
            raise InvalidParameter(f"sigma must be positive, not {sigma!r}")
        counts, e, where = self.__on_mesh(mesh, bands)
        if energies is None:
            margin = 0.5 + (0.0 if sigma is None else 3 * sigma)
            grid = np.linspace(e.min() - margin, e[..., -1].min(), _ENERGIES)
        else:
            grid = np.asarray(energies, dtype=float).reshape(-1)
        return self.__dos(counts, e, where, grid, sigma)

    def __counts(
        self, mesh: int | ArrayLike | None, spacing: float = _SPACING
    ) -> np.ndarray:
        """(3,) the counts of a mesh, by default the fewest with at most spacing
        1/Å between neighbours."""
        if mesh is not None:
            return _repeat(mesh, "mesh")
        lengths = np.linalg.norm(self.__fixed["reciprocal"], axis=1)
        return np.maximum(1, np.ceil(lengths / spacing - 1e-9)).astype(int)

    def __on_mesh(
        self, mesh: int | ArrayLike | None, bands: int | None, spacing: float = _SPACING
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The counts of the mesh, by default the fewest with at most spacing
        1/Å between neighbours, the energies (S, K', B) of one wave vector of
        each star of the mesh, and the star of each wave vector (K,)."""
        from mdapy.calculators._dft import symmetry as symmetries

        fixed = self.__fixed
        counts = self.__counts(mesh, spacing)
        k = _mesh(counts)
        # the wave vectors that the operations of the field, or -1, relate
        # have the same energies: those of one of each star are solved
        rotations = np.eye(3, dtype=np.int32)[None]
        if fixed["symmetric"]:  # of magnetized spinors tau R
            rotations = self.__operations().k_rotations()
        first, where = np.unique(
            symmetries.stars(k, rotations, self.__reversal), return_inverse=True
        )
        return counts, self.energies(k[first], bands=bands), where

    def __dos(self, counts, e, where, grid, sigma) -> ElectronicDOS:
        if sigma is None:
            dos = _tetrahedron_sum(
                e[:, where], counts, self.__fixed["reciprocal"], grid
            )
        else:
            dos = _gaussian_sum(e, np.bincount(where) / len(where), grid, float(sigma))
        # without spin each state holds two electrons, a spinor one
        return ElectronicDOS(
            energies=grid,
            dos=dos * self.__occupancy,
            fermi=self.fermi,
            mesh=counts.astype(np.int32),
        )

    def thermal(
        self, temperatures: ArrayLike, *, mesh: int | ArrayLike | None = None
    ) -> ElectronicThermalProperties:
        """Thermodynamic properties of the electrons excited across the Fermi
        level, at the density of states of the self-consistent field, which
        the temperature does not change, by the linear tetrahedron method.

        Parameters
        ----------
        temperatures : array_like of float64
            Temperatures in K, not negative.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of
            a mesh through Γ, as in ``dos``. Default the fewest that leave at
            most 0.05 1/Å between neighbours along each.

        Returns
        -------
        ElectronicThermalProperties
            Per atom, at each temperature: the free energy, the energy, the
            entropy and the heat capacity of the excitations, and the
            chemical potential that keeps the number of electrons.

        Raises
        ------
        InvalidParameter
            For a negative temperature, a mesh that is not one or three
            positive integers, or a calculator with ``total_magnetization``.
        CalculationFailed
            If a band does not converge, or if the bands do not reach 20 kT
            above the chemical potential at the highest temperature.
        """
        self.__calculator._one_level("the thermal properties take the electrons")
        temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
        if temperatures.ndim != 1 or not (temperatures >= 0).all():
            raise InvalidParameter("temperatures must not be negative")
        values = self._excitations(
            float(temperatures.max(initial=0.0)),
            mesh,
            lambda energies, density: _thermal(energies, density, temperatures),
        )
        n = len(self.system)
        energy, entropy, capacity, potential = values
        return ElectronicThermalProperties(
            temperatures=temperatures,
            free_energy=(energy - temperatures * entropy) / n,
            energy=energy / n,
            entropy=entropy / n,
            heat_capacity=capacity / n,
            chemical_potential=potential,
        )

    def _excitations(
        self, temperature: float, mesh: int | ArrayLike | None, kernel: Any
    ) -> Any:
        """What a kernel makes of the density of states by the linear
        tetrahedron method on the mesh of ``thermal``, with more bands while
        it finds them too few.

        Parameters
        ----------
        temperature : float64
            The highest temperature in K: the density reaches from the
            deepest states it excites to the top of the bands.
        mesh : int32 or array_like or None
            As in ``thermal``.
        kernel : callable
            Called with the energies (F,) float64 in eV relative to the
            Fermi level, ascending, and the density of states (F,) float64 of
            both spins in states per eV of the cell; it raises ``_Short``
            where the density ends too low.

        Returns
        -------
        object
            What the kernel returns.

        Raises
        ------
        CalculationFailed
            If a band does not converge, or the kernel still raises
            ``_Short`` with the most bands.
        """
        reach = _REACH * units.BOLTZMANN * temperature
        bands = self.bands
        for _ in range(_BAND_TRIES):
            counts, e, where = self.__on_mesh(mesh, bands, _THERMAL_SPACING)
            # from below the deepest states the temperatures reach to the
            # lowest energy of the highest band, above which states are missing
            low = max(-reach - 1.0, float(e.min()) - 0.5)
            grid = _DOS_STEP * np.arange(
                np.floor(low / _DOS_STEP), np.floor(e[..., -1].min() / _DOS_STEP) + 1
            )
            dos = self.__dos(counts, e, where, grid, None)
            try:
                return kernel(dos.energies, dos.dos.sum(axis=0))
            except _Short:
                bands = self.__more_bands(bands, float(e[..., -1].min()), reach)
        raise CalculationFailed(
            f"{bands} bands do not reach {_REACH:g} kT above the chemical "
            f"potential at {temperature:g} K"
        )


# eV: bands of a k-point closer than this are one degenerate set
_DEGENERATE = 1e-5


def _spinor_weizsaecker(
    n: np.ndarray, grad_n: np.ndarray, m: np.ndarray, grad_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The least kinetic energy density of spinor orbitals whose spin density
    matrix (n + m . sigma) / 2 and its gradient are those given at each point,
    the von Weizsäcker term of spinors: sum over the two spins along m, n+- =
    (n +- |m|) / 2, of |grad n+-|^2 / (8 n+-), and (sum_a |grad m_a|^2 -
    |grad |m||^2) / (8 n) of the turning of m, zero where m keeps its
    direction; grad |m| = (m . grad m) / |m|, zero where m is. n (...), grad_n
    (3, ...), m (3, ...), grad_m (3, 3, ...) of the component of m first, in
    hartree atomic units. Returns it and n+, n-; zero where a density is not
    positive."""
    size = np.sqrt((m**2).sum(axis=0))
    nonzero = size > 0.0
    grad_size = np.where(
        nonzero,
        np.einsum("a...,ai...->i...", m, grad_m) / np.where(nonzero, size, 1.0),
        0.0,
    )
    out = np.zeros(np.shape(n))
    halves = []
    for sign in (1.0, -1.0):
        part = 0.5 * (n + sign * size)
        square = (0.25 * (grad_n + sign * grad_size) ** 2).sum(axis=0)
        positive = part > 1e-30
        out += np.where(positive, square / (8 * np.where(positive, part, 1.0)), 0.0)
        halves.append(part)
    turning = (grad_m**2).sum(axis=(0, 1)) - (grad_size**2).sum(axis=0)
    positive = n > 1e-30
    out += np.where(positive, turning / (8 * np.where(positive, n, 1.0)), 0.0)
    return out, halves[0], halves[1]


def _thermal(
    energies: np.ndarray, density: np.ndarray, temperatures: np.ndarray
) -> np.ndarray:
    """(4, T): the energy (eV, 0 at 0 K), the entropy (eV/K), the heat
    capacity (eV/K) and the chemical potential (eV) of electrons of the
    density of states density (F,), states per eV at energies (F,) in eV
    relative to the Fermi level, ascending, which the temperature does not
    change, at temperatures (T,) in K. Below energies[0] there are no states
    to excite; above energies[-1] none are known, and a temperature that
    reaches there raises _Short."""
    out = np.zeros((4, len(temperatures)))
    top = float(energies[-1])
    for i, t in enumerate(temperatures):
        if t == 0:
            continue
        kt = units.BOLTZMANN * float(t)
        step = min(kt / _PER_KT, _FINEST)

        def grid(mu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # nodes on multiples of the step, the Fermi level one of them
            low = min(0.0, mu) - _REACH * kt
            high = max(0.0, mu) + _REACH * kt
            if high > top:
                raise _Short
            e = step * np.arange(np.floor(low / step), np.ceil(high / step) + 1)
            filled = np.where(e < 0, 1.0, np.where(e > 0, 0.0, 0.5))
            return e, np.interp(e, energies, density, left=0.0), filled

        def excess(mu: float) -> float:
            e, g, filled = grid(mu)
            return float(np.trapezoid(g * (_occupation((e - mu) / kt) - filled), e))

        # the chemical potential that keeps the number of electrons, by
        # bisection: the excess grows with it
        low, high = -kt, kt
        while excess(low) > 0:
            low -= 2 * (high - low)
        while excess(high) < 0:
            high += 2 * (high - low)
        while high - low > 1e-12 * kt:
            middle = 0.5 * (low + high)
            if excess(middle) < 0:
                low = middle
            else:
                high = middle
        mu = 0.5 * (low + high)
        e, g, filled = grid(mu)
        x = (e - mu) / kt
        f = _occupation(x)
        # the integrand of the energy bends at the Fermi level, a node: the
        # trapezoids miss step^2 / 12 times the change of its slope there
        energy = np.trapezoid(g * e * (f - filled), e) + step * step / 12 * float(
            np.interp(0.0, energies, density, left=0.0)
        )
        a = np.abs(x)
        entropy = units.BOLTZMANN * np.trapezoid(
            g * (np.log1p(np.exp(-a)) + a * _occupation(a)), e
        )
        # w = -df/de; the chemical potential moves with T to keep the number
        w = f * _occupation(-x) / kt
        states = np.trapezoid(g * w, e)
        slope = -np.trapezoid(g * w * (e - mu), e) / (t * states) if states > 0 else 0.0
        capacity = np.trapezoid(g * (e - mu) * w * ((e - mu) / t + slope), e)
        out[:, i] = energy, entropy, capacity, mu
    return out


def _degenerate_mean(energies: np.ndarray, values: np.ndarray) -> np.ndarray:
    """values (S, K, B, ...) of the bands of energies (S, K, B), ascending,
    each replaced by their mean over its degenerate set, whose split among the
    bands of the set the eigensolver chooses at random."""
    out = np.array(values, dtype=float)
    for s in range(energies.shape[0]):
        for k in range(energies.shape[1]):
            e = energies[s, k]
            starts = np.flatnonzero(np.concatenate([[True], np.diff(e) > _DEGENERATE]))
            for first, last in zip(starts, np.append(starts[1:], len(e))):
                if last - first > 1:
                    out[s, k, first:last] = out[s, k, first:last].mean(axis=0)
    return out


def _unfolded(
    psi: np.ndarray,
    miller: np.ndarray,
    kpoint: np.ndarray,
    k: np.ndarray,
    inverse: np.ndarray,
) -> np.ndarray:
    """(B,) the spectral weights at the wave vector k of the primitive cell
    (fractions of its reciprocal vectors) of the bands psi (B, n), or (B, 2,
    n) of spinors, of a
    supercell at kpoint (fractions of its own), on the plane waves of Miller
    indices miller (n, 3): of each band the share of |c|^2 on the plane waves
    kpoint + G that differ from k by a reciprocal vector of the primitive cell,
    inverse the inverse of the integer matrix of the supercell, M^-1."""
    q = (np.asarray(miller, dtype=float) + kpoint) @ inverse.T - k
    keep = (np.abs(q - np.round(q)) < 1e-6).all(axis=1)
    squared = np.abs(psi) ** 2
    if squared.ndim == 3:  # spinors, both components
        squared = squared.sum(axis=1)
    return squared[:, keep].sum(axis=1) / squared.sum(axis=1)


def _channels(kinds, pseudos, spinors: bool = False) -> tuple[list, np.ndarray]:
    """The channels (atom, label, l) of the pseudo-orbitals of the atoms, and
    (F, C) the sum over m (and the spin) of the functions of
    projections.labels into them; the label of an orbital of a fully
    relativistic pseudopotential with its j, such as "5D5/2"."""
    from mdapy.calculators._dft import projections

    labels = projections.labels(kinds, pseudos, spinors)
    channels = list(dict.fromkeys((a, o) for a, o, _, _ in labels))
    index = {c: i for i, c in enumerate(channels)}
    summed = np.zeros((len(labels), len(channels)))
    for f, (a, o, _, _) in enumerate(labels):
        summed[f, index[a, o]] = 1.0
    named = []
    for a, o in channels:
        orbital = pseudos[kinds[a]].orbitals[o]
        label = orbital.label
        if orbital.total_angular is not None:
            label += f"{round(2 * orbital.total_angular)}/2"
        named.append((int(a), label, int(orbital.angular)))
    return named, summed


def _tetrahedron_sum(
    energies: np.ndarray,
    counts: np.ndarray,
    reciprocal: np.ndarray,
    grid: np.ndarray,
    parts: np.ndarray | None = None,
) -> np.ndarray:
    """(S, F) density of states of energies (S, K, B) on the mesh of counts
    (in the order of _mesh) at the energies grid (F,), ascending: of each
    band the mean of those of the tetrahedra of the mesh, summed over the
    bands; each band integrates to 1. With parts (S, K, B, C), the weights of
    each state in C channels, (S, C, F): each tetrahedron of a band weighed by
    the mean of the weights at its corners."""
    tetrahedra = _tetrahedra(counts, reciprocal)
    channels = None if parts is None else parts.shape[-1]
    shape = (
        (len(energies), len(grid))
        if parts is None
        else (len(energies), channels, len(grid))
    )
    out = np.zeros(shape)
    # the energies of the grid inside each tetrahedron alone, at most about
    # _PAIRS pairs at a time
    for s, values in enumerate(energies):
        corners = np.sort(values[tetrahedra], axis=1).transpose(0, 2, 1).reshape(-1, 4)
        if parts is not None:
            weights = parts[s][tetrahedra].mean(axis=1).reshape(-1, channels)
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
            if parts is None:
                out[s] += np.bincount(index, weights=value, minlength=len(grid))
            else:
                for c in range(channels):
                    out[s, c] += np.bincount(
                        index, weights=value * weights[row, c], minlength=len(grid)
                    )
    return out / len(tetrahedra)


def _gaussian_sum(
    energies: np.ndarray,
    weights: np.ndarray,
    grid: np.ndarray,
    sigma: float,
    parts: np.ndarray | None = None,
) -> np.ndarray:
    """(S, F) density of states of energies (S, K, B) at wave vectors of
    weights (K,) adding up to one, at the energies grid (F,): a Gaussian of
    width sigma for each state, summed over the bands. With parts (S, K, B,
    C), the weights of each state in C channels, (S, C, F)."""
    shape = (
        (len(energies), len(grid))
        if parts is None
        else (len(energies), parts.shape[-1], len(grid))
    )
    out = np.zeros(shape)
    for s, values in enumerate(energies):
        for k, w in enumerate(weights):
            x = (grid[None, :] - values[k][:, None]) / sigma
            g = np.exp(-0.5 * x * x)
            out[s] += w * (g.sum(axis=0) if parts is None else parts[s, k].T @ g)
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
        For another calculator, or a system it does not take.
    CalculationFailed
        If the self-consistent field does not converge.
    """
    return ElectronicStructure(system, calculator)


# hot_electrons: the methods; the least temperature in K of the
# self-consistent one, below which the Fermi-Dirac occupations need meshes
# far denser than a field takes; the relative step of the temperature of the
# central differences of its heat capacity; and k_B T in eV below which the
# levels of one k-point are too few to be a density of states
_HOT_METHODS = ("self-consistent", "fixed-dos")
_HOT_LEAST = 1000.0
_HOT_STEP = 0.02
_HOT_GAMMA = 0.2
_HOT_PROPERTIES = ("energy", "forces", "virial")


def _hot_field(calculator: Any, system: System) -> dict[str, Any]:
    """A field of the DFT calculator with its stress: the free energy F and
    T S in eV of the cell, the Fermi level in eV, the pressure in GPa, the
    magnetization in Bohr magnetons (of spinors its length) or None, and the
    bands."""
    result = calculator.compute(system, _HOT_PROPERTIES)
    last = calculator.last
    moment = last.get("magnetization")
    return {
        "free": float(result.energy),
        "heat": -float(last["entropy"]),
        "fermi": float(last["fermi"]),
        "pressure": float(np.trace(result.virial))
        / (3.0 * system.box.volume)
        * units.EV_PER_A3_TO_GPA,
        "moment": None if moment is None else float(np.linalg.norm(moment)),
        "bands": int(last["bands"]),
    }


def hot_electrons(
    system: System,
    dft: Calculator,
    temperatures: ArrayLike,
    *,
    method: str = "self-consistent",
    coupling_moment: float | None = None,
    mesh: int | ArrayLike | None = None,
) -> HotElectrons:
    """The electrons of a crystal at temperatures of their own, its atoms
    fixed: their free energy, energy, entropy, heat capacity, chemical
    potential and pressure, and the electron-phonon coupling, for the
    two-temperature model.

    Parameters
    ----------
    system : System
        Periodic along a, b and c, with an ``element`` column.
    dft : Calculator
        The calculator ``DFT`` of the ground state, without an
        ``electron_temperature``.
    temperatures : array_like of float64
        The temperatures of the electrons in K, positive; with
        ``"self-consistent"`` from 1000 K to 113 769 K.
    method : str, optional
        ``"self-consistent"``: a self-consistent field with Fermi-Dirac
        occupations at each temperature, and two more beside it for the heat
        capacity. ``"fixed-dos"``: the density of states of the ground state
        at every temperature. Default ``"self-consistent"``.
    coupling_moment : float64, optional
        The second moment of the electron-phonon spectral function, λ⟨ω²⟩
        times ħ², in meV², positive: with it the coupling is computed.
        Default None.
    mesh : int32 or array_like, optional
        Number of wave vectors along each reciprocal lattice vector of the
        mesh of the densities of states, as in ``ElectronicStructure.thermal``.
        Default the fewest that leave at most 0.05 1/Å between neighbours
        along each.

    Returns
    -------
    HotElectrons
        Per atom at each temperature, and with ``"self-consistent"`` the
        same at the density of states of the ground state as ``fixed_dos``.

    Warns
    -----
    UserWarning
        With ``"self-consistent"``, for a field of one k-point below 2321 K
        (k_B T of 0.2 eV), whose levels are too few there.

    Raises
    ------
    InvalidParameter
        For another calculator or one with an ``electron_temperature`` or a
        ``total_magnetization``, a method that is not one of the two, temperatures that are not
        positive or, with ``"self-consistent"``, below 1000 K or above
        113 769 K, a
        ``coupling_moment`` that is not positive, or one with fixed
        occupations or a density of states that is zero at the Fermi level,
        or a system
        or a mesh the electronic structure does not take.
    CalculationFailed
        If a self-consistent field or a band does not converge, or the bands
        do not reach far enough above the chemical potential.
    """
    from mdapy.calculators._dft.calculator import DFT

    if not isinstance(dft, DFT):
        raise InvalidParameter(f"hot_electrons needs the calculator DFT, not {dft!r}")
    if dft.electron_temperature is not None:
        raise InvalidParameter(
            "dft is the calculator of the ground state: without electron_temperature"
        )
    dft._one_level("the properties of hot electrons take the electrons")
    if method not in _HOT_METHODS:
        raise InvalidParameter(
            f"method must be one of {list(_HOT_METHODS)}, not {method!r}"
        )
    temperatures = np.atleast_1d(np.array(temperatures, dtype=float))
    if (
        temperatures.ndim != 1
        or not len(temperatures)
        or not (np.isfinite(temperatures).all() and (temperatures > 0).all())
    ):
        raise InvalidParameter("temperatures must be positive")
    if coupling_moment is not None and not (
        np.ndim(coupling_moment) == 0
        and np.isfinite(coupling_moment)
        and coupling_moment > 0
    ):
        raise InvalidParameter(
            f"coupling_moment must be positive, in meV², not {coupling_moment!r}"
        )
    if coupling_moment is not None and dft.smearing == "fixed":
        raise InvalidParameter(
            "the coupling is that of a metal, with states at its Fermi level: not "
            "with smearing='fixed'"
        )
    consistent = method == "self-consistent"
    if consistent and temperatures.min() < _HOT_LEAST:
        raise InvalidParameter(
            f"the self-consistent method starts at {_HOT_LEAST:g} K, where the "
            "Fermi-Dirac occupations no longer need a mesh far denser than that of "
            "the field: method='fixed-dos' is the one for lower temperatures"
        )
    if consistent:
        from mdapy.calculators._dft.calculator import _HOT_CUT, _electron_sigma

        most = _HOT_CUT / units.BOLTZMANN / (1.0 + _HOT_STEP)
        if temperatures.max() > most:
            raise InvalidParameter(
                f"the self-consistent method reaches {math.floor(most)} K, whose fields "
                f"{_HOT_STEP:.0%} above it are at k_B T of {_HOT_CUT:g} eV, not "
                f"{temperatures.max():g} K"
            )
        for t in temperatures:
            _electron_sigma(float(t))  # the warning above 5 eV
    n, volume = len(system), float(system.box.volume)
    structure = ElectronicStructure(system, dft)
    cold = _hot_field(dft, system) if consistent else None

    def at_fixed_dos(energies: np.ndarray, density: np.ndarray) -> tuple:
        values = _thermal(energies, density, temperatures)
        if coupling_moment is None:
            return values, None
        return values, _coupling(energies, density, temperatures, values[3], 0.0)

    values, integral = structure._excitations(
        float(temperatures.max()), mesh, at_fixed_dos
    )
    energy, entropy, capacity, potential = values
    fixed = HotElectrons(
        method="fixed-dos",
        temperatures=temperatures.copy(),
        free_energy=(energy - temperatures * entropy) / n,
        energy=energy / n,
        entropy=entropy / n,
        heat_capacity=capacity / n,
        chemical_potential=potential,
        volume=volume / n,
        coupling=None
        if integral is None
        else _coupling_si(integral, coupling_moment, volume),
    )
    if not consistent:
        return fixed
    # the energy of the ground state without its smearing: the mean of its
    # energy and its free energy, which differ by T S
    zero = cold["free"] + 0.5 * cold["heat"]
    rows = []
    with warnings.catch_warnings():
        # not for the fields 2 % above; and moments that the heat takes are
        # a result here, ``magnetization``, not a field gone wrong
        warnings.filterwarnings("ignore", message="an electron temperature of .* above")
        warnings.filterwarnings("ignore", message="the magnetic moments are gone")
        for t in temperatures:
            kt = units.BOLTZMANN * float(t)
            # the hottest of the three first: its bands hold the other two
            above, below = t * (1.0 + _HOT_STEP), t * (1.0 - _HOT_STEP)
            work = dft._heated(above)
            up = _hot_field(work, system)
            work._reheat(t, up["bands"])
            at = _hot_field(work, system)
            if int(np.prod(work.last["kpoints"])) == 1 and kt < _HOT_GAMMA:
                warnings.warn(
                    f"one k-point at {t:g} K: its levels are further apart than k_B T, "
                    "and the heat capacity is that of a few levels, not of a density "
                    "of states",
                    stacklevel=2,
                )
            at["coupling"] = math.nan
            if coupling_moment is not None:
                # the density of states of this field, its energies from its
                # chemical potential, and the Fermi level it has at zero temperature

                def at_this_field(energies: np.ndarray, density: np.ndarray) -> float:
                    fermi = _cold_fermi(energies, density, kt)
                    return float(
                        _coupling(energies, density, np.array([t]), np.zeros(1), fermi)[
                            0
                        ]
                    )

                # a calculator that starts cold: the kinetic energy density that
                # the electronic structure asks for does not start from a state
                field = dft._heated(t)
                field.restart, field.bands = False, up["bands"]
                integral = ElectronicStructure(system, field)._excitations(
                    float(t), mesh, at_this_field
                )
                at["coupling"] = float(_coupling_si(integral, coupling_moment, volume))
            work._reheat(below, up["bands"])
            down = _hot_field(work, system)
            energies = (up["free"] + up["heat"], down["free"] + down["heat"])
            entropies = (up["heat"] / above, down["heat"] / below)
            width = 2.0 * _HOT_STEP * t
            at["capacity"] = (energies[0] - energies[1]) / width
            from_entropy = t * (entropies[0] - entropies[1]) / width
            at["consistency"] = abs(at["capacity"] - from_entropy) / abs(at["capacity"])
            rows.append(at)

    def column(name: str) -> np.ndarray:
        return np.array([row[name] for row in rows], dtype=float)

    free, heat = column("free"), column("heat")
    return HotElectrons(
        method="self-consistent",
        temperatures=temperatures.copy(),
        free_energy=(free - zero) / n,
        energy=(free + heat - zero) / n,
        entropy=heat / temperatures / n,
        heat_capacity=column("capacity") / n,
        chemical_potential=column("fermi") - cold["fermi"],
        volume=volume / n,
        pressure=column("pressure"),
        electronic_pressure=column("pressure") - cold["pressure"],
        coupling=None if coupling_moment is None else column("coupling"),
        consistency=column("consistency"),
        magnetization=None if rows[0]["moment"] is None else column("moment"),
        bands=np.array([row["bands"] for row in rows], dtype=np.int32),
        fixed_dos=fixed,
    )
