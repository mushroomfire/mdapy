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
_STEPS = 16  # the least number of steps of the path over one period of the lattice
_LONGEST_PATH = 1000  # the most
_NEWTON = 200  # the most steps of Newton's method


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
        (Q,) float64 position in Å of the center on its way to the next row of
        atoms, from 0 to the spacing.
    stress : numpy.ndarray or None
        (Q,) float64 shear stress in GPa along the Burgers vector that holds the
        dislocation at each position; a positive one drives it to positive
        positions.
    peierls_energy : float64 or None
        The Peierls energy in eV/Å, the barrier to the next row of atoms
        without stress. An order of magnitude only: it depends on the form in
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
        self.factor, self.size = factor, float(np.linalg.norm(burgers))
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

    def slope(self, slips: np.ndarray) -> np.ndarray:
        """The derivative of the energy per spacing, one number per freedom."""
        return (
            self.misfit(slips)[1].ravel() + self.elastic @ (slips - self.even).ravel()
        )

    def curvature(self, slips: np.ndarray) -> np.ndarray:
        """The second derivatives, as slope the first."""
        matrix = self.elastic.copy()
        rows, c = slips.shape
        place = np.arange(rows) * c
        curved = self.misfit(slips)[2]
        for i in range(c):
            for j in range(c):
                matrix[place + i, place + j] += curved[:, i, j]
        return matrix

    def center(self, slips: np.ndarray, stress: float = 0.0) -> float:
        """Where the slip would step at once from none to the whole Burgers
        vector for the same sum over the rows, less the even slip that a
        stress gives them all."""
        even = np.zeros((1, slips.shape[1]))
        for _ in range(20 if stress else 0):
            _, slope, curvature = self.misfit(even)
            even = even - np.linalg.solve(curvature[0], slope[0] - stress * self.along)
        slipped = ((slips - even) @ self.along).sum() / self.size
        return float(self.x[-1] + self.spacing / 2 - slipped * self.spacing)

    def misfit_energy(self, slips: np.ndarray) -> float:
        """The misfit energy per length of one dislocation alone: over one
        repeat, and what its tails, that fall as 1 / x, would have beyond."""
        force = self.factor @ self.burgers
        curvature = self.misfit(0 * slips[:1])[2][0]
        tails = force @ np.linalg.solve(curvature, force)
        within = self.spacing * float(self.misfit(slips)[0].sum())
        return within + float(tails) / (8 * len(slips) * self.spacing)

    def relaxed(self, slips: np.ndarray) -> np.ndarray:
        """The energy minimum downhill from slips, by Newton's method with
        the curvature raised where it is not positive."""
        unit = np.eye(slips.size)
        stiff = np.abs(np.diag(self.elastic)).max()
        energy, raised = self.energy(slips), 1e-10
        for _ in range(_NEWTON):
            slope, curvature = self.slope(slips), self.curvature(slips)
            still = np.abs(slope).max() < 1e-10 * stiff * self.size
            if still:
                lowest, ways = np.linalg.eigh(curvature)
                if lowest[0] > -1e-8 * stiff:
                    return slips
                # a saddle point: down from it on one side
                slips = slips + 0.05 * self.size * ways[:, 0].reshape(slips.shape)
                energy = self.energy(slips)
                continue
            while True:
                try:
                    np.linalg.cholesky(curvature + raised * stiff * unit)
                    step = -np.linalg.solve(curvature + raised * stiff * unit, slope)
                    size = np.abs(step).max()
                    step *= min(1.0, 0.2 * self.size / size)
                    found = slips + step.reshape(slips.shape)
                    lower = self.energy(found)
                    if lower <= energy + 1e-9 * stiff * self.size**2 * self.spacing:
                        break
                except np.linalg.LinAlgError:
                    pass
                raised *= 10
                if raised > 1e3:
                    raise _Lost
            slips, energy, raised = found, lower, max(raised / 10, 1e-10)
        raise _Lost

    def path(self, slips: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """The centers and stresses of the equilibria under stress from slips to
        the same one row further, one after the other, and the energy of the
        highest without stress above that of slips. They are
        followed by their arc length: in a narrow core one row of atoms after
        the other slips, and the stress rises and falls with each."""
        rows, c = slips.shape
        pull = np.tile(self.along, rows)
        unit = np.abs(np.diag(self.elastic)).max()  # of the stress
        end = np.vstack([slips[-1] - self.burgers, slips[:-1]]).ravel()
        now = np.append(slips.ravel(), 0.0)
        end = np.append(end, 0.0)
        way = end - now
        longest = np.linalg.norm(way) / _STEPS

        def bordered(point, way):
            matrix = np.empty((len(point), len(point)))
            matrix[:-1, :-1] = self.curvature(point[:-1].reshape(rows, c))
            matrix[:-1, -1] = -pull * unit
            matrix[-1] = way
            return matrix

        last = np.append(np.zeros(len(now) - 1), 1.0)
        way = np.linalg.solve(bordered(now, way / np.linalg.norm(way)), last)
        way /= np.linalg.norm(way)
        length, points = longest, [now]
        for _ in range(_LONGEST_PATH):
            ahead = (end - now) @ way
            if 0 < ahead <= length and np.linalg.norm(end - now) < 1.5 * length:
                points.append(end)
                break
            guess = now + length * way
            found = None
            for _ in range(8):
                matrix = bordered(guess, way)
                left = self.slope(guess[:-1].reshape(rows, c)) - guess[-1] * unit * pull
                step = -np.linalg.solve(matrix, np.append(left, 0.0))
                guess = guess + step
                if np.linalg.norm(guess - now) > 2 * length:
                    break
                if np.abs(step).max() < 1e-9 * self.size:
                    found = guess
                    break
            if found is not None:
                turned = np.linalg.solve(bordered(found, way), last)
                turned /= np.linalg.norm(turned)
                if turned @ way < 0.9:
                    found = None
            if found is None:
                length /= 2
                if length < 1e-4 * longest:
                    raise _Lost
                continue
            now, way, length = found, turned, min(1.5 * length, longest)
            points.append(now)
        else:
            raise _Lost
        shapes = [p[:-1].reshape(rows, c) for p in points]
        stresses = np.array([-p[-1] * unit for p in points])
        energies = np.array([self.energy(p) for p in shapes])
        # without stress between two points whose stresses differ in sign: the
        # energy of the one less the work from there
        moves = np.diff([self.center(p) for p in shapes])
        first, last = stresses[:-1], stresses[1:]
        k = np.flatnonzero(first * last < 0)
        part = first[k] / (first[k] - last[k])
        free = energies[k] + self.size * first[k] * part * moves[k] / 2
        return (
            np.array([self.center(p, -t) for p, t in zip(shapes, stresses)]),
            stresses,
            float(free.max(initial=energies[0]) - energies[0]),
        )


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
    elif isinstance(fault, StackingFaultResult):
        vectors = np.asarray(fault.displacement)[-1:]
        curve = np.asarray(fault.energy)
        if abs(curve[-1] - curve[0]) > 1e-2 * np.abs(curve).max():
            raise InvalidParameter("the curve of fault must span a whole period")
        energy = curve[:-1]
        basis = b[None] / size
        times = float(b @ vectors[0] / (vectors[0] @ vectors[0]))
        if np.linalg.norm(times * vectors[0] - b) > 1e-3 * size:
            raise InvalidParameter("burgers must lie along the curve of fault")
    else:
        raise InvalidParameter(
            "fault must be a GammaSurfaceResult or a StackingFaultResult, "
            f"not {type(fault).__name__}"
        )
    misfit = _Misfit(vectors, energy, basis)
    own = basis @ b
    ends = misfit(np.stack([0 * own, own]))[0]
    if abs(ends[1] - ends[0]) > 1e-2 * np.ptp(energy) * _J_PER_M2:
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
    try:
        # the center on a row of atoms, and between two
        cores = [core.relaxed(start(core.x - x)) for x in (0.0, core.spacing / 2)]
    except (_Lost, np.linalg.LinAlgError):
        raise InvalidParameter(
            "no equilibrium of the core was found: fault may have too few points, "
            "or not belong to elastic"
        ) from None
    slips = min(cores, key=core.energy)
    center = core.center(slips)
    disregistry = slips @ basis
    x = core.x - center
    curve = {}
    if peierls:
        try:
            positions, stresses, barrier = core.path(slips)
        except (_Lost, np.linalg.LinAlgError):
            raise InvalidParameter(
                "the way of the core to the next row of atoms was not found; take "
                "peierls=False for the core alone"
            ) from None
        curve = {
            "position": positions - center,
            "stress": stresses,
            "peierls_energy": barrier * units.GPA_TO_EV_PER_A3,
            "peierls_stress": float(np.abs(stresses).max()),
        }
    return PeierlsNabarroResult(
        x=x,
        disregistry=disregistry,
        burgers=b.copy(),
        width=_width(x, disregistry, b),
        misfit_energy=core.misfit_energy(slips) * units.GPA_TO_EV_PER_A3,
        **curve,
    )
