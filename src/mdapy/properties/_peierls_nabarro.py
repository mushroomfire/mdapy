# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Peierls-Nabarro model of a planar dislocation core, in the
semidiscrete variational form of Bulatov and Kaxiras."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.analysis._dislocation_core import _burgers_vector, _width
from mdapy.build._anisotropic import StraightDislocation, rotated, stiffness
from mdapy.build._defects import _axis
from mdapy.core.result import Result
from mdapy.errors import InvalidParameter
from mdapy.properties._defect_energies import (
    GammaSurfaceResult,
    StackingFaultResult,
    _fourier,
)

_J_PER_M2 = 1 / units.GPA_A_TO_N_PER_M  # in GPa Å

# The dislocation repeats along x after this many distances between its
# partials and half-widths: the splitting is within 1 % of that of one alone.
_PARTIALS, _HALF_WIDTHS = 18, 80
_ROWS = 2000  # the most rows of atoms, for matrices of 1 GB at the most
_POSITIONS = 24  # positions of the center over one period of the lattice
_NEWTON = 60  # steps of Newton's method


@dataclass(frozen=True)
class PeierlsNabarroResult(Result):
    """A dislocation core in the Peierls-Nabarro model.

    Attributes
    ----------
    x : numpy.ndarray
        (M,) float64 position in Å of each row of atoms across the line, along the
        normal of the plane times the line, 0 at the center of the core.
    disregistry : numpy.ndarray
        (M, 3) float64 displacement in Å of the plane above relative to that below,
        from 0 to the Burgers vector.
    burgers : numpy.ndarray
        (3,) float64 Burgers vector in Å.
    width : float64
        The distance in Å between the places where a quarter and three
        quarters of the Burgers vector are reached: twice the half-width of a
        compact core, the distance between the partials of a split one.
    misfit_energy : float64
        The energy of the misfit across the glide plane in eV/Å.
    position : numpy.ndarray or None
        (Q,) float64 positions in Å of the center over one period of the lattice.
    stress : numpy.ndarray or None
        (Q,) float64 shear stress in GPa along the Burgers vector that holds the
        dislocation at each position.
    peierls_energy : float64 or None
        The Peierls energy in eV/Å, the barrier between two positions of
        lowest energy. An order of magnitude only: it depends on the form in
        which the elastic energy is made discrete.
    peierls_stress : float64 or None
        The Peierls stress in GPa, the largest of stress in size. An order of
        magnitude only, as the energy.
    """

    x: np.ndarray
    disregistry: np.ndarray
    burgers: np.ndarray
    width: float
    misfit_energy: float
    position: np.ndarray | None = None
    stress: np.ndarray | None = None
    peierls_energy: float | None = None
    peierls_stress: float | None = None


class _Misfit:
    """The misfit energy per area (GPa Å) of slips in the basis (c, 3) of the
    directions free to slip, and its derivatives."""

    def __init__(self, vectors: np.ndarray, energy: np.ndarray, basis: np.ndarray):
        waves, weights = _fourier(vectors, energy * _J_PER_M2)
        large = np.abs(weights) > 1e-12 * np.abs(weights).max()
        self.waves, self.weights = waves[large] @ basis.T, weights[large]

    def __call__(self, slips: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = self.waves
        terms = np.exp(1j * (slips @ q.T)) * self.weights
        return (
            terms.sum(axis=1).real,
            (1j * terms @ q).real,
            -np.einsum("nw,wi,wj->nij", terms, q, q).real,
        )


def _kernel(rows: int, spacing: float) -> np.ndarray:
    """(rows, rows) the elastic energy of disregistries linear between rows
    of atoms, repeated after rows: u A u spacing / 4 for a unit factor. In
    Fourier space |k|, summed over the waves alike on the rows."""
    k = 2 * np.pi * np.fft.fftfreq(rows, spacing)
    total = np.zeros(rows)
    for m in range(-200, 201):
        q = k + 2 * np.pi * m / spacing
        total += np.abs(q) * np.sinc(q * spacing / (2 * np.pi)) ** 4
    first = np.fft.ifft(total).real
    index = np.arange(rows)
    return first[(index[:, None] - index) % rows]


class _Core:
    """The equations of a dislocation that repeats after rows of atoms."""

    def __init__(self, misfit, factor, burgers, spacing, start, rows):
        self.misfit, self.spacing, self.start = misfit, spacing, start
        self.size = float(np.linalg.norm(burgers))
        self.along = burgers / self.size
        self.x = (np.arange(rows) - rows // 2) * spacing
        self.elastic = np.kron(_kernel(rows, spacing) / 2, factor)
        # the even slope, whose elastic energy the period leaves out
        self.even = (self.x / (rows * spacing) + 0.5)[:, None] * burgers
        self.burgers = burgers

    def energy(self, slips: np.ndarray) -> float:
        """The energy per length in GPa Å², up to a constant."""
        bent = (slips - self.even).ravel()
        misfit = self.misfit(slips)[0].sum()
        return self.spacing * float(misfit + bent @ self.elastic @ bent / 2)

    def held(self, slips: np.ndarray, position: float) -> tuple[np.ndarray, float]:
        """The slips of equilibrium with the center at position, by Newton's
        method from slips, and the stress along the Burgers vector it takes."""
        rows, c = slips.shape
        guide = self.start(self.x - position) @ self.along
        weight = np.gradient(guide, self.x)
        weight /= weight.sum()
        condition = np.kron(weight, self.along)
        pull = np.tile(self.along, rows)
        stress = 0.0
        for _ in range(_NEWTON):
            _, slope, curvature = self.misfit(slips)
            force = slope.ravel() + self.elastic @ (slips - self.even).ravel()
            matrix = np.zeros((rows * c + 1, rows * c + 1))
            matrix[:-1, :-1] = self.elastic
            for i in range(c):
                for j in range(c):
                    place = np.arange(rows) * c
                    matrix[place + i, place + j] += curvature[:, i, j]
            matrix[:-1, -1] = -pull
            matrix[-1, :-1] = condition
            left = np.append(
                force - stress * pull,
                condition @ slips.ravel() - weight @ guide,
            )
            step = -np.linalg.solve(matrix, left)
            size = np.abs(step[:-1]).max()
            part = min(1.0, 0.1 * self.size / size) if size > 0 else 1.0
            slips = slips + part * step[:-1].reshape(rows, c)
            stress += part * step[-1]
            if size < 1e-9 * self.size:
                return slips, float(stress)
        raise _Lost

    def moved(self, slips, begin, end, depth=4):
        """held at end, from the slips held at begin, by halves where one
        step does not arrive or jumps."""
        try:
            found, stress = self.held(slips, end)
            if np.abs(found - slips).max() < 0.5 * self.size:
                return found, stress
        except (_Lost, np.linalg.LinAlgError):
            pass
        if depth == 0:
            raise _Lost
        middle = (begin + end) / 2
        slips, _ = self.moved(slips, begin, middle, depth - 1)
        return self.moved(slips, middle, end, depth - 1)


class _Lost(Exception):
    """No equilibrium was found."""


def _start(misfit: _Misfit, factor: np.ndarray, burgers: np.ndarray):
    """The disregistry to start from, a function of x, and the length after
    which the dislocation repeats: two partials where the plane has a stacking
    fault half way along the Burgers vector, else one core that passes where
    the energy half way is lowest."""
    size = np.linalg.norm(burgers)
    along = burgers / size
    half = burgers / 2
    if len(burgers) == 2:
        across = np.array([-along[1], along[0]])
        # downhill across the Burgers vector
        steps = np.linspace(-0.5, 0.5, 201) * size
        energies = misfit(half + steps[:, None] * across)[0]
        k = 100
        while 0 < k < 200 and min(energies[k - 1], energies[k + 1]) < energies[k]:
            k += 1 if energies[k + 1] < energies[k - 1] else -1
        half = half + steps[k] * across
    # to the stacking fault near it, if there is one
    fault = half
    for _ in range(50):
        _, slope, curvature = misfit(fault[None])
        if np.linalg.eigvalsh(curvature[0]).min() <= 0:
            break
        step = -np.linalg.solve(curvature[0], slope[0])
        fault = fault + step
        if np.abs(step).max() < 1e-10 * size:
            break
    value, _, curvature = misfit(fault[None])
    barrier = float(misfit(half[None])[0][0])
    split = (
        np.linalg.eigvalsh(curvature[0]).min() > 0
        and np.linalg.norm(fault - half) < 0.1 * size
    )
    strength = burgers @ factor @ burgers
    if split:
        first, second = fault, burgers - fault
        if not value[0] > 0:
            raise InvalidParameter(
                "the stacking fault has no positive energy: the partials do not "
                "stay at a distance"
            )
        apart = max(float(first @ factor @ second), 0.0) / (2 * np.pi * value[0])
        # each partial over a barrier: the highest energy on its way
        way = np.linspace(0, 1, 101)[:, None] * first
        top = max(float(misfit(way)[0].max() - value[0]), 0.1 * float(value[0]))
        spread = float(first @ factor @ first) / (4 * np.pi**2 * top)
    else:
        first, second, apart = half, burgers - half, 0.0
        spread = strength / (4 * np.pi**2 * barrier)

    def profile(x: np.ndarray) -> np.ndarray:
        steps = [
            np.arctan((x + side * apart / 2) / spread) / np.pi + 0.5 for side in (1, -1)
        ]
        if split:
            return steps[0][:, None] * first + steps[1][:, None] * second
        f = steps[0][:, None]
        return f * burgers + 4 * f * (1 - f) * (half - burgers / 2)

    return profile, _PARTIALS * apart + _HALF_WIDTHS * spread


def peierls_nabarro(
    fault: GammaSurfaceResult | StackingFaultResult,
    burgers: ArrayLike,
    line: ArrayLike,
    elastic: ArrayLike,
    spacing: float,
    *,
    orientation: ArrayLike | None = None,
    axis: int | str = 2,
    peierls: bool = True,
) -> PeierlsNabarroResult:
    """The core of a straight dislocation spread over its glide plane, from the
    energy of slip and the elastic constants, in the Peierls-Nabarro model.

    The Peierls energy and stress are orders of magnitude, good to compare
    materials and characters, not to give a number: they depend on the form in
    which the elastic energy is made discrete. The disregistry and the width
    hardly do.

    Parameters
    ----------
    fault : GammaSurfaceResult or StackingFaultResult
        The energy of slip: the gamma surface of the plane, which lets the
        dislocation split into partials, or the curve along the Burgers vector
        over a whole period, along which alone it then slips.
    burgers : array_like
        (3,) float64 Burgers vector in Å, a period of fault, in the axes of the
        crystal of fault.
    line : array_like
        (3,) float64 direction of the line in the plane, in the same axes.
    elastic : array_like of float64
        Elastic constants in GPa: (C11, C12, C44) of a cubic crystal or the
        (6, 6) Voigt matrix.
    spacing : float64
        The distance in Å between the rows of atoms along the line in one plane
        of atoms.
    orientation : array_like, optional
        The directions, in the axes of elastic, along x, y and z of the crystal
        of fault, orthogonal. Default the same axes.
    axis : int32 or str, optional
        The Cartesian axis normal to the plane, as for fault. Default z.
    peierls : bool, optional
        Move the dislocation over one period of the lattice, for the Peierls
        energy and stress. Default True.

    Returns
    -------
    PeierlsNabarroResult
        The disregistry of the core, its width and energy, and the stress that
        moves it.

    Raises
    ------
    InvalidParameter
        For a Burgers vector or line out of the plane, a Burgers vector that is
        not a period of fault, a stacking fault of no positive energy, or a
        core that is not found.
    """
    b = _burgers_vector(burgers)
    normal = np.eye(3)[_axis(axis)]
    t = np.asarray(line, dtype=float)
    if t.shape != (3,) or not np.linalg.norm(t) > 0:
        raise InvalidParameter("line must be a nonzero vector of three numbers")
    t = t / np.linalg.norm(t)
    size = float(np.linalg.norm(b))
    if abs(b @ normal) > 1e-6 * size or abs(t @ normal) > 1e-6:
        raise InvalidParameter("burgers and line must lie in the plane of the fault")
    if not spacing > 0:
        raise InvalidParameter(f"spacing must be positive, not {spacing!r}")
    if isinstance(fault, GammaSurfaceResult):
        vectors, energy = np.asarray(fault.vectors), np.asarray(fault.energy)
        if np.abs(vectors @ normal).max() > 1e-6 * size:
            raise InvalidParameter("axis must be normal to the plane of the fault")
        basis = np.stack([np.cross(normal, t), t])
        waves = np.linalg.solve(vectors @ basis.T @ basis @ vectors.T, vectors @ b)
    elif isinstance(fault, StackingFaultResult):
        vectors = np.asarray(fault.displacement)[-1:]
        curve = np.asarray(fault.energy)
        if abs(curve[-1] - curve[0]) > 1e-2 * np.abs(curve).max():
            raise InvalidParameter("the curve of fault must span a whole period")
        energy = curve[:-1]
        basis = b[None] / size
        waves = vectors @ b / (vectors[0] @ vectors[0])
    else:
        raise InvalidParameter(
            "fault must be a GammaSurfaceResult or a StackingFaultResult, "
            f"not {type(fault).__name__}"
        )
    misfit = _Misfit(vectors, energy, basis)
    own = basis @ b
    if (
        np.linalg.norm(waves @ vectors - b) > 1e-3 * size
        or abs(misfit(own[None])[0][0] - misfit(0 * own[None])[0][0])
        > 1e-2 * np.ptp(energy) * _J_PER_M2
    ):
        raise InvalidParameter("burgers must be a period of the fault")
    axes = np.eye(3) if orientation is None else np.asarray(orientation, dtype=float)
    if axes.shape != (3, 3):
        raise InvalidParameter("orientation must be three directions")
    axes = axes / np.linalg.norm(axes, axis=1)[:, None]
    if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6):
        raise InvalidParameter("orientation must be orthogonal")
    frame = np.stack([np.cross(normal, t), normal, t])
    medium = StraightDislocation(rotated(stiffness(elastic), frame @ axes))
    turned = basis @ frame.T
    factor = turned @ medium.energy_factor() @ turned.T

    start, period = _start(misfit, factor, own)
    rows = 2 * int(np.ceil(period / spacing / 2))
    if rows > _ROWS:
        raise InvalidParameter(
            f"the core is too wide for its rows of atoms: {rows} would be "
            f"needed, at most {_ROWS} are taken"
        )
    core = _Core(misfit, factor, own, float(spacing), start, rows)
    places = np.arange(_POSITIONS + 1) * core.spacing / _POSITIONS
    if not peierls:
        places = places[[0, _POSITIONS // 2]]
    found, stresses = [], []
    slips, before = start(core.x), 0.0
    try:
        for place in places:
            slips, stress = (
                core.moved(slips, before, place) if found else core.held(slips, place)
            )
            found.append(slips)
            stresses.append(stress)
            before = place
    except (_Lost, np.linalg.LinAlgError):
        advice = (
            "; take peierls=False for the core alone"
            if found
            else "; a finer spacing is easier, or fault has too few points"
        )
        raise InvalidParameter(
            "no equilibrium of the core was found on its way between two rows "
            f"of atoms{advice}"
        ) from None
    energies = np.array([core.energy(s) for s in found])
    best = int(np.argmin(energies))
    slips, x = found[best], core.x - places[best]
    disregistry = slips @ basis
    curve = {}
    if peierls:
        curve = {
            "position": places,
            "stress": np.array(stresses),
            "peierls_energy": float(np.ptp(energies)) * units.GPA_TO_EV_PER_A3,
            "peierls_stress": float(np.abs(stresses).max()),
        }
    return PeierlsNabarroResult(
        x=x,
        disregistry=disregistry,
        burgers=b.copy(),
        width=_width(x, disregistry, b),
        misfit_energy=core.spacing
        * float(misfit(slips)[0].sum())
        * units.GPA_TO_EV_PER_A3,
        **curve,
    )
