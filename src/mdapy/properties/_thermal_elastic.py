# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Elastic constants at finite temperature in the quasi-harmonic
approximation."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from mdapy import units
from mdapy.analysis._symmetry import _rotations, _with_moments
from mdapy.calculators._base import Calculator, in_double
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._phonons import (
    _JUMP,
    _crossing,
    _cutoff_jump,
    _default_supercell,
    _masses,
    _phonons,
    _supercell_matrix,
)
from mdapy.properties._quasi_harmonic import QuasiHarmonicResult, _near, _with_one_mesh
from mdapy.simulation import _minimize

# Voigt order xx, yy, zz, yz, xz, xy
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_METHODS = ("quasi-harmonic", "quasi-static")


@dataclass(frozen=True)
class ThermalElasticResult(Result):
    """Elastic constants of a crystal against temperature.

    Attributes
    ----------
    temperatures : numpy.ndarray
        (T,) float64 temperatures in K.
    isothermal : numpy.ndarray
        (T, 6, 6) float64 isothermal elastic constants in GPa, in Voigt order xx,
        yy, zz, yz, xz, xy.
    adiabatic : numpy.ndarray
        (T, 6, 6) float64 adiabatic elastic constants in GPa.
    method : str
        "quasi-harmonic" or "quasi-static".
    """

    temperatures: np.ndarray
    isothermal: np.ndarray
    adiabatic: np.ndarray
    method: str


def _strain(voigt: np.ndarray) -> np.ndarray:
    """The Lagrangian strain tensor of a Voigt vector, shears engineering."""
    eta = np.zeros((3, 3))
    for k, (a, b) in enumerate(_PAIRS):
        eta[a, b] = eta[b, a] = voigt[k] if a == b else voigt[k] / 2
    return eta


def _deformed(cell: System, voigt: np.ndarray) -> System:
    """The cell under the deformation sqrt(1 + 2 eta) of a Lagrangian strain."""
    values, vectors = np.linalg.eigh(np.eye(3) + 2 * _strain(voigt))
    deformation = vectors @ np.diag(np.sqrt(values)) @ vectors.T
    box = cell.box
    origin = box.origin
    return cell.with_box(
        Box(box.matrix @ deformation.T, origin=origin, pbc=box.pbc)
    ).with_columns(positions=origin + (cell["positions"] - origin) @ deformation.T)


def _stencil(h: float) -> list[np.ndarray]:
    """The strains of central differences of second derivatives."""
    points = [np.zeros(6)]
    for i in range(6):
        for sign in (1, -1):
            points.append(sign * h * np.eye(6)[i])
    for i, j in combinations(range(6), 2):
        for si in (1, -1):
            for sj in (1, -1):
                points.append(h * (si * np.eye(6)[i] + sj * np.eye(6)[j]))
    return points


def _key(voigt: np.ndarray, h: float) -> bytes:
    """The key of a strain of the stencil of step h."""
    return np.round(voigt / h).astype(int).tobytes()


def _hessian(values: dict[bytes, np.ndarray], h: float) -> np.ndarray:
    """(6, 6, ...) second derivatives from the values at the stencil."""

    def at(*terms):
        v = np.zeros(6)
        for k, s in terms:
            v[k] += s * h
        return values[_key(v, h)]

    zero = at()
    hessian = np.zeros((6, 6) + np.shape(zero))
    for i in range(6):
        hessian[i, i] = (at((i, 1)) - 2 * zero + at((i, -1))) / h**2
    for i, j in combinations(range(6), 2):
        hessian[i, j] = hessian[j, i] = (
            at((i, 1), (j, 1))
            - at((i, 1), (j, -1))
            - at((i, -1), (j, 1))
            + at((i, -1), (j, -1))
        ) / (4 * h**2)
    return hessian


def _birch(constants: np.ndarray, pressure: float) -> np.ndarray:
    """The stress-strain coefficients of a crystal under hydrostatic
    pressure from its elastic constants, both in Voigt order."""
    stress = -pressure * np.eye(3)
    delta = np.eye(3)
    out = constants.copy()
    for p, (i, j) in enumerate(_PAIRS):
        for q, (k, m) in enumerate(_PAIRS):
            out[..., p, q] += 0.5 * (
                stress[i, k] * delta[j, m]
                + stress[j, k] * delta[i, m]
                + stress[i, m] * delta[j, k]
                + stress[j, m] * delta[i, k]
                - 2 * stress[i, j] * delta[k, m]
            )
    return out


def thermal_elastic_constants(
    qha: QuasiHarmonicResult,
    calculator: Calculator,
    *,
    method: str = "quasi-harmonic",
    strain: float = 5e-3,
    supercell=None,
    mesh=20,
    displacement: float = 0.01,
    max_force: float = 1e-6,
    max_steps: int = 5000,
    symmetry: bool | None = None,
) -> ThermalElasticResult:
    """Isothermal and adiabatic elastic constants of a crystal at the
    temperatures of a quasi-harmonic calculation.

    Parameters
    ----------
    qha : QuasiHarmonicResult
        The quasi-harmonic calculation of the crystal, with its cells; the
        cells around the volumes of its temperatures are strained.
    calculator : Calculator
        Computes energies and forces, as in the quasi-harmonic calculation.
    method : {"quasi-harmonic", "quasi-static"}, optional
        Second derivatives with respect to strain of the static energy and
        the free energy of the vibrations, from phonons of strained cells,
        or of the static energy alone, at the volume of each temperature.
        Default "quasi-harmonic".
    strain : float64, optional
        Magnitude of the Lagrangian strains of the finite differences.
        Default 5e-3.
    supercell, mesh, displacement : optional
        Of the phonons of the strained cells, as in ``phonons`` and
        ``Phonons.thermal``.
    max_force : float64, optional
        Convergence of the relaxation of the positions in each strained
        cell in eV/Å. Default 1e-6.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default 5000.
    symmetry : bool, optional
        Compute one of each set of strains that the symmetry operations of
        the cells, found by spglib, make from each other, and use symmetry
        in the phonons too: True, False, or by default whenever spglib is
        installed.

    Returns
    -------
    ThermalElasticResult
        The isothermal and adiabatic elastic constants at each temperature.

    Raises
    ------
    InvalidParameter
        For an unknown method, a strain that is not positive, a result
        without cells, a relaxation that does not converge, a pair of atoms
        that reaches the cutoff of the calculator between the strained cells
        of the quasi-harmonic method, or imaginary frequencies in a strained
        cell.
    """
    if method not in _METHODS:
        raise InvalidParameter(f"method must be one of {_METHODS}, not {method!r}")
    if not strain > 0:
        raise InvalidParameter(f"strain must be positive, not {strain!r}")
    if not qha.cells:
        raise InvalidParameter("the quasi-harmonic result has no cells")
    calculator = in_double(calculator)  # for second differences of the energy
    temperatures = qha.temperatures
    n = len(qha.cells[0])
    # the cells of the grid around the volumes of the temperatures, with two more
    # below and one above, and four at least
    first = max(int(np.searchsorted(qha.volumes, qha.volume.min())) - 3, 0)
    last = min(
        int(np.searchsorted(qha.volumes, qha.volume.max())) + 2, len(qha.volumes)
    )
    while last - first < min(4, len(qha.volumes)):
        first, last = max(first - 1, 0), min(last + 1, len(qha.volumes))
    cells = qha.cells[first:last]
    volumes = qha.volumes[first:last]  # per atom
    stencil = _stencil(strain)
    keys = {_key(voigt, strain) for voigt in stencil}
    # one mesh of k-points for all where the volumes are near each other: the
    # constants of the cells are fitted over their volumes
    middle = len(cells) // 2
    together = _near(volumes / volumes[middle])
    # per cell: its supercell, the calculator of its strained supercells, and
    # each strained cell with its strains
    plans = []
    for cell in cells:
        # the strained cells keep the supercell and the periodic images of
        # the cell, so that their free energies change smoothly with strain
        matrix = supercell
        if matrix is None:
            matrix = _default_supercell(cell.box.matrix, 2 * calculator.cutoff)
        anchor = cells[middle] if together else cell
        of_cells, of_supercells = _with_one_mesh(calculator, anchor, matrix)
        # strains related by the rotations that keep the supercell and the
        # mesh of the phonons have the same free energy
        lattices = []
        if method == "quasi-harmonic":
            lattices = [_supercell_matrix(matrix), np.diag(np.broadcast_to(mesh, 3))]
        rotations = _rotations(
            _with_moments(cell, calculator), symmetry, *lattices, masses=_masses(cell)
        )
        strained, found = [], set()
        for voigt in stencil:
            if _key(voigt, strain) in found:
                continue
            relaxed = _minimize.relaxed(
                _deformed(cell, voigt),
                of_cells,
                max_force=max_force,
                max_steps=max_steps,
            )
            if not relaxed.converged:
                raise InvalidParameter(
                    f"a strained cell did not relax within {max_steps} steps"
                )
            # the strains that a rotation of the crystal makes from this one
            images = []
            for rotation in rotations:
                eta = rotation @ _strain(voigt) @ rotation.T
                image = np.array([eta[a, b] * (1 if a == b else 2) for a, b in _PAIRS])
                key = _key(image, strain)
                if key in keys and np.allclose(
                    image / strain, np.round(image / strain), atol=1e-6
                ):
                    images.append(key)
            found.update(images)
            strained.append((relaxed, images))
        plans.append((cell, matrix, of_supercells, strained))
    # where a pair of atoms crosses the cutoff the free energy jumps: by
    # nothing for potentials smooth there, enough for others to distort the
    # second derivatives, which are then refused
    every = [(r.system, matrix) for _, matrix, _, s in plans for r, _ in s]
    if method == "quasi-harmonic" and (
        crossing := _crossing([c for c, _ in every], calculator.cutoff, displacement)
    ):
        cell, matrix = every[crossing.closest]
        static, vibration, change = _cutoff_jump(
            cell,
            crossing.vector,
            calculator,
            matrix,
            displacement,
            symmetry,
            float(temperatures.max()),
            mesh,
            strain,
        )
        jump = static + vibration
        if jump > _JUMP * change:
            raise InvalidParameter(
                f"a pair of atoms crosses the cutoff of the calculator, "
                f"{calculator.cutoff:.4g} Å, between the strained cells: it is "
                f"{crossing.short:.4f} Å apart in one and {crossing.long:.4f} Å in "
                f"another. The free energy at {temperatures.max():g} K jumps there "
                f"by {jump:.2g} eV per atom, {jump / change:.0%} of its change over "
                f"the strain of {strain:g}, more than the {_JUMP:.0%} that the "
                "second derivatives tolerate: the potential is not smooth at its "
                "cutoff. Use a potential smooth at its cutoff, or a strain under "
                "which the pair keeps one side of it"
            )
    curvatures = []  # per cell: (6, 6, T) in eV/Å³
    for cell, matrix, of_supercells, strained in plans:
        values = {}
        for relaxed, images in strained:
            free = np.full(len(temperatures), relaxed.energy)
            if method == "quasi-harmonic":
                vibrations = _phonons(
                    relaxed.system,
                    of_supercells,
                    matrix,
                    displacement,
                    symmetry,
                    reference=cell,
                ).thermal(temperatures, mesh=mesh)
                free = free + n * vibrations.free_energy
            for key in images:
                values[key] = free
        curvatures.append(_hessian(values, strain) / cell.box.volume)
    curvatures = np.array(curvatures)  # (V, 6, 6, T)
    degree = min(3, len(volumes) - 1)
    isothermal = np.zeros((len(temperatures), 6, 6))
    for k, volume in enumerate(qha.volume):
        for i in range(6):
            for j in range(6):
                c = np.polynomial.polynomial.polyfit(
                    volumes, curvatures[:, i, j, k], degree
                )
                isothermal[k, i, j] = np.polynomial.polynomial.polyval(volume, c)
    pressure = qha.pressure * units.GPA_TO_EV_PER_A3
    isothermal = _birch(isothermal, pressure)
    # the thermal expansion tensor, from the cells against volume
    matrices = np.array([c.box.matrix for c in cells])
    fits = [
        np.polynomial.polynomial.polyfit(volumes, matrices[:, a, b], degree)
        for a in range(3)
        for b in range(3)
    ]
    adiabatic = isothermal.copy()
    for k, (t, volume) in enumerate(zip(temperatures, qha.volume)):
        if t == 0:
            continue
        h = np.array(
            [np.polynomial.polynomial.polyval(volume, f) for f in fits]
        ).reshape(3, 3)
        dh = np.array(
            [
                np.polynomial.polynomial.polyval(
                    volume, np.polynomial.polynomial.polyder(f)
                )
                for f in fits
            ]
        ).reshape(3, 3)
        rate = dh.T @ np.linalg.inv(h.T)  # d(strain)/dV
        rate = 0.5 * (rate + rate.T) * qha.thermal_expansion[k] * volume  # per K
        alpha = np.array([rate[a, b] * (1 if a == b else 2) for a, b in _PAIRS])
        bulk = qha.bulk_modulus[k] * units.GPA_TO_EV_PER_A3
        capacity = (
            qha.heat_capacity[k] - t * volume * bulk * qha.thermal_expansion[k] ** 2
        )
        coupling = isothermal[k] @ alpha
        adiabatic[k] += t * volume * np.outer(coupling, coupling) / capacity
    return ThermalElasticResult(
        temperatures=temperatures,
        isothermal=isothermal * units.EV_PER_A3_TO_GPA,
        adiabatic=adiabatic * units.EV_PER_A3_TO_GPA,
        method=method,
    )
