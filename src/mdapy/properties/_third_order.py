# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Elastic constants of third order from the stress under finite strains."""

from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from mdapy.analysis._symmetry import _rotations, _with_moments
from mdapy.calculators._base import Calculator, for_small_strains
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._elastic import (
    _ORTHONORMAL,
    _PAIRS,
    _VOIGT,
    _check_calculator,
    _relaxed_stress,
    _voigt,
)
from mdapy.properties._thermal_elastic import _birch, _deformed, _strain

# (6, 3, 3) the unit tensors of the six numbers that hold a symmetric tensor
# and its norm: xx, yy, zz and √2 times yz, xz, xy
_UNITS = np.array([_strain(v) for v in np.diag(1 / _ORTHONORMAL)])
# strained cells are added until the noise of a second difference of the stress
# is in no constant more than this many times
_NOISE = 2.0
# a stress that differs from a hydrostatic one by more than this part of the
# largest elastic constant has no pressure derivative
_HYDROSTATIC = 1e-3


def _invariant(rotations: np.ndarray, order: int) -> np.ndarray:
    """(M, 6, ..., 6) an orthonormal basis of the elastic constants of an order
    that are the same under every permutation of their indices and under every
    rotation (K, 6, 6)."""
    size = 6**order
    mean = np.zeros((size, size))
    for rotation in rotations:
        product = rotation
        for _ in range(order - 1):
            product = np.kron(product, rotation)
        mean += product
    mean /= len(rotations)
    index = np.arange(size).reshape((6,) * order)
    every = list(permutations(range(order)))
    symmetrizer = np.zeros((size, size))
    for axes in every:
        symmetrizer[np.arange(size), index.transpose(axes).ravel()] += 1 / len(every)
    # the two commute, so the product is the projection onto what both keep
    values, vectors = np.linalg.eigh(symmetrizer @ mean @ symmetrizer)
    return vectors[:, values > 0.5].T.reshape((-1,) + (6,) * order)


class _Fit:
    """Constants of one order from the least squares of what a set of
    directions measures of them, (n, 6) at a time."""

    def __init__(self, rotations: np.ndarray, directions: np.ndarray, order: int):
        self.__basis = _invariant(rotations, order)
        # (direction, 6, M): what each direction measures of each of the basis
        terms = "mij,nj->nim" if order == 2 else "mijk,nj,nk->nim"
        self.designs = np.einsum(
            terms, self.__basis, *[directions] * (order - 1), optimize=True
        )
        voigt = _ORTHONORMAL
        for _ in range(order - 1):
            voigt = np.multiply.outer(voigt, _ORTHONORMAL)
        self.__voigt = voigt

    def start(self) -> np.ndarray:
        """The normal matrix without any direction, just not singular."""
        return 1e-4 * np.eye(len(self.__basis))

    def noise(self, normal: np.ndarray) -> np.ndarray:
        """The noise of every constant over that of what is measured."""
        variance = np.einsum(
            "m...,mn,n...->...", self.__basis, np.linalg.inv(normal), self.__basis
        )
        return np.sqrt(variance) * self.__voigt

    def solve(self, chosen: list[int], measured: np.ndarray) -> np.ndarray:
        """The constants in Voigt order from (n, 6) numbers of the chosen
        directions."""
        a = self.designs[chosen].reshape(-1, len(self.__basis))
        x = np.linalg.lstsq(a, measured.ravel(), rcond=None)[0]
        return np.tensordot(x, self.__basis, axes=1) * self.__voigt


def _candidates() -> np.ndarray:
    """(36, 6) the directions of strain to choose from, of norm 1: each
    component, and each two with either sign."""
    eye = np.eye(6)
    pairs = [
        (eye[j] + sign * eye[k]) * np.sqrt(0.5)
        for j, k in combinations(range(6), 2)
        for sign in (1, -1)
    ]
    return np.array([*eye, *pairs])


def _chosen(second: _Fit, third: _Fit, costs: np.ndarray) -> list[int]:
    """The indices of the directions whose strained cells fix every constant, each the one
    that lowers the noise the most for the cells it costs."""
    normals = second.start(), third.start()

    def spread(a: np.ndarray, b: np.ndarray) -> float:
        return float((second.noise(a) ** 2).mean() + (third.noise(b) ** 2).mean())

    chosen: list[int] = []
    while max(second.noise(normals[0]).max(), third.noise(normals[1]).max()) > _NOISE:
        now = spread(*normals)
        options = [
            (normals[0] + a.T @ a, normals[1] + b.T @ b)
            for a, b in zip(second.designs, third.designs)
        ]
        gains = [np.log(now / spread(*o)) / c for o, c in zip(options, costs)]
        best = int(np.argmax(np.round(gains, 9)))  # the first of equal ones
        chosen.append(best)
        normals = options[best]
    return chosen


@dataclass(frozen=True)
class ThirdOrderElasticResult(Result):
    """Elastic constants of second and third order of a crystal.

    Attributes
    ----------
    second : numpy.ndarray
        (6, 6) float64 elastic constants of second order in GPa, in Voigt order
        xx, yy, zz, yz, xz, xy: the second derivatives of the energy per volume
        with respect to the Lagrangian strain.
    third : numpy.ndarray
        (6, 6, 6) float64 elastic constants of third order in GPa: the third
        derivatives.
    second_errors : numpy.ndarray
        (6, 6) float64, how far those of second order are, in GPa, from what the
        smaller strain alone gives.
    third_errors : numpy.ndarray
        (6, 6, 6) float64, the same of third order.
    stress : numpy.ndarray
        (3, 3) float64 stress of the crystal in GPa, zero if it is relaxed.
    cells : int32
        The number of cells computed, strained and not.
    """

    second: np.ndarray
    third: np.ndarray
    second_errors: np.ndarray
    third_errors: np.ndarray
    stress: np.ndarray
    cells: int

    def __at_rest(self) -> tuple[np.ndarray, float]:
        """The stress-strain coefficients and the pressure of the crystal."""
        pressure = -np.trace(self.stress) / 3
        shear = np.abs(self.stress + pressure * np.eye(3)).max()
        if shear > _HYDROSTATIC * np.abs(self.second).max():
            raise InvalidParameter(
                "the derivatives with respect to pressure need a crystal at rest or "
                f"under hydrostatic pressure, and the stress of this one differs by "
                f"{shear:.3g} GPa from that: relax its box first"
            )
        return _birch(self.second, pressure), pressure

    def pressure_derivatives(self) -> np.ndarray:
        """The derivatives of the elastic constants with respect to pressure.

        Returns
        -------
        numpy.ndarray
            (6, 6) float64 derivatives, without unit, of the constants that
            ``elastic_constants`` returns for the crystal under pressure.

        Raises
        ------
        InvalidParameter
            If the crystal is under a stress that is not hydrostatic.
        """
        birch, _ = self.__at_rest()
        rate = -np.linalg.solve(birch, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])  # per GPa
        e = _strain(rate)
        c = self.second[_VOIGT[:, :, None, None], _VOIGT[None, None, :, :]]
        change = (
            (self.third @ rate)[_VOIGT[:, :, None, None], _VOIGT[None, None, :, :]]
            - np.trace(e) * c
            + np.einsum("ia,ajkl->ijkl", e, c)
            + np.einsum("ja,iakl->ijkl", e, c)
            + np.einsum("ka,ijal->ijkl", e, c)
            + np.einsum("la,ijka->ijkl", e, c)
        )
        lagrangian = np.array(
            [[change[i, j, k, m] for k, m in _PAIRS] for i, j in _PAIRS]
        )
        return _birch(lagrangian, 1.0)

    def bulk_modulus_derivative(self) -> float:
        """The derivative of the bulk modulus with respect to pressure, without
        unit: the B' of an equation of state.

        Raises
        ------
        InvalidParameter
            If the crystal is under a stress that is not hydrostatic.
        """
        birch, _ = self.__at_rest()
        strain = np.linalg.solve(birch, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        compressibility = strain[:3].sum()
        return float(strain @ self.pressure_derivatives() @ strain / compressibility**2)


def third_order_elastic_constants(
    system: System,
    calculator: Calculator,
    *,
    strain: float = 0.02,
    relax: bool = True,
    max_force: float = 1e-4,
    max_steps: int = 5000,
    symmetry: bool | None = None,
) -> ThirdOrderElasticResult:
    """Elastic constants of second and third order from the stress under
    finite strains.

    Parameters
    ----------
    system : System
        The crystal, periodic in every direction. Relax its box first with
        ``minimize(..., cell="full")``.
    calculator : Calculator
        Computes the virial, and energies and forces to relax the positions.
    strain : float64, optional
        The larger of the two sizes of the Lagrangian strains, as the norm of the
        strain tensor; the other one is half as large. Default 0.02.
    relax : bool, optional
        Relax the positions under each strain. Default True.
    max_force : float64, optional
        Convergence of each relaxation in eV/Å: the largest force left, or
        1e-4 of the largest force the strain makes, whichever is smaller,
        but no less than 1e-3 of max_force. Default 1e-4.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default 5000.
    symmetry : bool, optional
        Use the symmetry operations of the crystal, found by spglib: the
        constants obey them, and fewer strains are computed. Default None,
        which means True.

    Returns
    -------
    ThirdOrderElasticResult
        The (6, 6) and (6, 6, 6) elastic constants in GPa, with estimates of
        their errors.

    Raises
    ------
    InvalidParameter
        If the box is not periodic in every direction, the strain is not
        between 0 and 0.2, the calculator has no virial, or a relaxation does
        not converge.
    """
    if not system.box.pbc.all():
        raise InvalidParameter(
            "elastic constants of third order need a crystal periodic in every "
            "direction"
        )
    if not 0 < strain <= 0.2:
        raise InvalidParameter(f"strain must be between 0 and 0.2, not {strain!r}")
    _check_calculator(calculator, relax)
    calculator = for_small_strains(calculator, system)
    rotations = _rotations(_with_moments(system, calculator), symmetry)
    # as rotations of the six numbers of a symmetric tensor
    turns = np.einsum(
        "pab,kac,kbd,qcd->kpq", _UNITS, rotations, rotations, _UNITS, optimize=True
    )
    candidates = _candidates()
    # a rotation that turns a direction into its opposite saves half its cells
    opposite = np.abs(turns @ candidates.T + candidates.T).max(axis=1) < 1e-6  # (K, n)
    second = _Fit(turns, candidates, 2)
    third = _Fit(turns, candidates, 3)
    chosen = _chosen(second, third, np.where(opposite.any(axis=0), 1, 2))

    def stress(direction: np.ndarray, size: float) -> np.ndarray:
        """The six numbers of the second Piola-Kirchhoff stress in GPa."""
        eta = size * np.tensordot(direction, _UNITS, axes=1)
        strained = _deformed(system, _voigt(eta) / _ORTHONORMAL**2)
        cauchy = _relaxed_stress(
            strained,
            calculator,
            f"a strain of {size:g}",
            relax=relax,
            max_force=max_force,
            max_steps=max_steps,
        )
        values, vectors = np.linalg.eigh(np.eye(3) + 2 * eta)
        inverse = vectors @ np.diag(values**-0.5) @ vectors.T
        piola = np.sqrt(values.prod()) * inverse @ cauchy @ inverse
        return np.einsum("pab,ab->p", _UNITS, piola)

    first = _relaxed_stress(
        system,
        calculator,
        "no strain",
        relax=relax,
        max_force=max_force,
        max_steps=max_steps,
        tolerance=0.01 * max_force,  # its stress is in every second difference
    )
    at_rest = np.einsum("pab,ab->p", _UNITS, first)
    cells = 1
    # the first and second differences at half the strain and at the strain
    odd = np.zeros((2, len(chosen), 6))
    even = np.zeros((2, len(chosen), 6))
    for i, k in enumerate(chosen):
        for m, size in enumerate((strain / 2, strain)):
            plus = stress(candidates[k], size)
            cells += 1
            if opposite[:, k].any():
                minus = turns[np.argmax(opposite[:, k])] @ plus
            else:
                minus = stress(-candidates[k], size)
                cells += 1
            odd[m, i] = (plus - minus) / (2 * size)
            even[m, i] = (plus + minus - 2 * at_rest) / size**2
    # what the differences leave out grows with the square of the strain
    c2, c3 = (
        fit.solve(chosen, (4 * d[0] - d[1]) / 3)
        for fit, d in ((second, odd), (third, even))
    )
    return ThirdOrderElasticResult(
        second=c2,
        third=c3,
        second_errors=np.abs(c2 - second.solve(chosen, odd[0])),
        third_errors=np.abs(c3 - third.solve(chosen, even[0])),
        stress=np.array(first),
        cells=cells,
    )
