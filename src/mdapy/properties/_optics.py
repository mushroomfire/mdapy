# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The frequency-dependent dielectric function of independent electrons, from
the energies and the matrix elements of the velocity on a mesh of wave
vectors: the transitions between the bands, and the free carriers."""

import math
from dataclasses import dataclass

import numpy as np

from mdapy import units
from mdapy._core import analysis as _analysis
from mdapy.core.result import Result
from mdapy.errors import InvalidParameter
from mdapy.properties._hot_electrons import _occupation, _Short
from mdapy.properties._phonons import _tetrahedra

# e^2 / (4 pi eps0) in eV Å, CODATA 2022
_COULOMB = 27.211386245981 * 0.529177210544
_HBAR_SI = units.PLANCK_SI / (2 * math.pi)
_EPSILON0_SI = units.ELEMENTARY_CHARGE / (4 * math.pi * _COULOMB * 1e-10)
_LIGHT_SI = 299792458.0

# eV: bands of a wave vector closer than this are one degenerate set, whose
# velocity belongs to the free carriers
_DEGENERATE = 1e-5
# eV, the step of the line through the spectrum
_STEP = 0.01
# the integrals of -df/de reach this many kT from the chemical potential;
# states _FILLED kT above it hold less than 1e-5 of an electron
_REACH = 20.0
_FILLED = 11.5
# widths of a Gaussian that the line reaches beyond the last transition
_WIDTHS = 6.0
_NEEDS_DAMPING = (
    "a metal needs damping, the energy ħ/τ in eV that its free carriers lose their "
    "momentum with, which these bands do not give: 0.03 to 0.08 eV fit the measured "
    "spectra of Ag, Al, Au, Cr, Cu, Ni, Pt, Ti and W at room temperature (Rakić et "
    "al. 1998); it grows with the temperature"
)
# eV^2, a squared plasma frequency taken as that of an insulator
_NO_CARRIERS = 1e-6
# the share of the transitions that the points of the line may miss
_MISSED = 0.05
# off-diagonal elements over the diagonal above which x, y, z are no principal
# axes
_TILTED = 1e-3
# points of the line for each energy, taken at a time
_BLOCK = 1 << 20
# the components of a symmetric tensor, in this order
_ROWS = np.array([0, 1, 2, 1, 0, 0])
_COLUMNS = np.array([0, 1, 2, 2, 2, 1])


@dataclass(frozen=True)
class DielectricFunction(Result):
    """The dielectric function of a crystal at the frequencies of light, of
    independent electrons.

    Attributes
    ----------
    energies : numpy.ndarray
        (W,) float64 photon energies in eV.
    epsilon : numpy.ndarray
        (W, 3, 3) complex128 the dielectric tensor at each energy, of the
        transitions between bands and of the free carriers. A positive
        imaginary part absorbs.
    epsilon_static : numpy.ndarray
        (3, 3) float64 the part of the transitions between bands at zero
        frequency, a sum over the mesh.
    plasma_frequency : numpy.ndarray
        (3, 3) float64 the square of the plasma frequency of the free
        carriers times ħ², in eV²; zero of an insulator.
    mesh : numpy.ndarray
        (3,) int32 wave vectors of the mesh along each reciprocal lattice
        vector.
    bands : int32
        Number of bands, from the lowest.
    """

    energies: np.ndarray
    epsilon: np.ndarray
    epsilon_static: np.ndarray
    plasma_frequency: np.ndarray
    mesh: np.ndarray
    bands: int

    @property
    def conductivity(self) -> np.ndarray:
        """(W, 3, 3) complex128 the optical conductivity in S/m."""
        frequencies = self.energies * units.ELEMENTARY_CHARGE / _HBAR_SI
        return (
            -1j * _EPSILON0_SI * frequencies[:, None, None] * (self.epsilon - np.eye(3))
        )

    @property
    def energy_loss(self) -> np.ndarray:
        """(W, 3) float64 the energy-loss function of a small momentum along
        x, y and z."""
        return -np.imag(1.0 / np.einsum("waa->wa", self.epsilon))

    @property
    def refractive_index(self) -> np.ndarray:
        """(W, 3) complex128 the refractive index of light polarized along x,
        y and z, the extinction coefficient its imaginary part. Raises
        InvalidParameter if x, y and z are not principal axes."""
        diagonal = np.einsum("waa->wa", self.epsilon)
        size = np.abs(diagonal).max(axis=1)
        off = np.abs(self.epsilon - diagonal[:, :, None] * np.eye(3)).max(axis=(1, 2))
        if (off > _TILTED * size).any():
            raise InvalidParameter(
                "x, y and z are not principal axes of the dielectric tensor "
                f"(off-diagonal elements up to {(off / size).max():.2g} of the "
                "diagonal): turn the crystal so that its axes lie along them"
            )
        # the root of a positive imaginary part, for rounding may make it -0
        return np.sqrt(diagonal.real + 1j * np.abs(diagonal.imag))

    @property
    def reflectivity(self) -> np.ndarray:
        """(W, 3) float64 the share of the intensity that a surface to vacuum
        reflects at normal incidence, of light polarized along x, y and z.
        Raises InvalidParameter if they are not principal axes."""
        n = self.refractive_index
        return np.abs((n - 1.0) / (n + 1.0)) ** 2

    @property
    def absorption(self) -> np.ndarray:
        """(W, 3) float64 the absorption coefficient of the intensity in 1/m,
        of light polarized along x, y and z. Raises InvalidParameter if they
        are not principal axes."""
        wave = self.energies * units.ELEMENTARY_CHARGE / (_HBAR_SI * _LIGHT_SI)
        return 2.0 * wave[:, None] * self.refractive_index.imag


def _turns(rotations: np.ndarray) -> np.ndarray:
    """(K, 6, 6) matrices that turn the six components of a symmetric tensor
    by the rotations (K, 3, 3), R T R^T."""
    left = rotations[:, _ROWS]  # (K, 6, 3)
    right = rotations[:, _COLUMNS]
    out = left[:, :, _ROWS] * right[:, :, _COLUMNS]
    twice = _ROWS != _COLUMNS
    out[:, :, twice] += (left[:, :, _COLUMNS] * right[:, :, _ROWS])[:, :, twice]
    return out


def _tensor(components: np.ndarray) -> np.ndarray:
    """(..., 3, 3) symmetric tensors of their six components (..., 6)."""
    out = np.empty((*components.shape[:-1], 3, 3), dtype=components.dtype)
    out[..., _ROWS, _COLUMNS] = components
    out[..., _COLUMNS, _ROWS] = components
    return out


def _surfaces(
    values: np.ndarray,
    parts: np.ndarray,
    tetrahedra: np.ndarray,
    start: float,
    count: int,
    step: float = _STEP,
) -> np.ndarray:
    """(F, C) integrals of parts (K, C) over the surfaces where values (K,)
    of a mesh are start + i step, i < F = count, as a density per unit of
    value: both linear in each of the tetrahedra (T, 4) of the mesh. The
    integral over all values is the mean of parts."""
    return _analysis.level_surfaces(
        np.ascontiguousarray(values),
        np.ascontiguousarray(parts),
        tetrahedra,
        start,
        step,
        count,
    ).reshape(count, parts.shape[1])


def _chemical_potential(
    energies: np.ndarray,
    where: np.ndarray,
    tetrahedra: np.ndarray,
    electrons: float,
    kt: float,
) -> tuple[float, bool]:
    """The chemical potential in eV of electrons, a number of states of the
    bands energies (S, K, B) of which where (N,) names one for each point of
    the mesh, at kt (eV, or 0), and whether a gap parts the full bands from
    the empty ones at 0 K. The states of a metal are counted by tetrahedra,
    those of an insulator one by one."""
    counts = np.bincount(where, minlength=energies.shape[1])
    order = np.argsort(energies, axis=None)
    ascending = energies.ravel()[order]
    held = np.cumsum(
        np.broadcast_to(counts[None, :, None], energies.shape).ravel()[order]
    )
    wanted = electrons * len(where)
    last = min(int(np.searchsorted(held, wanted - 1e-6)), len(held) - 1)
    first = min(int(np.searchsorted(held, wanted + 1e-6)), len(held) - 1)
    top, bottom = ascending[last], ascending[first]
    middle = 0.5 * (top + bottom)
    lowest, highest = energies.min(axis=1), energies.max(axis=1)
    gapped = bool(bottom > top and ((highest <= top) | (lowest >= bottom)).all())
    if gapped and kt == 0:
        return float(middle), True

    if gapped:
        # what is above the gap against what is missing below: the difference
        # of two small numbers, so counted from the gap
        above = energies > middle

        def excess(mu: float) -> float:
            x = (energies - mu) / kt
            moved = np.where(above, _occupation(x), -_occupation(-x))
            return float((moved.sum(axis=(0, 2)) * counts).sum())

    else:
        # bands far below hold all they can; of the others the density of
        # states, to which the ends of the line belong
        step = _STEP if kt == 0 else min(_STEP, 0.25 * kt)
        margin = 1.0 + _REACH * kt
        full = highest < middle - 2 * margin
        grid = np.arange(
            lowest[~full].min() - step, min(middle + 2 * margin, highest.max()), step
        )
        ones = np.ones((len(where), 1))
        density = sum(
            _surfaces(
                energies[s, where, b], ones, tetrahedra, grid[0], len(grid), step
            )[:, 0]
            for s, b in zip(*np.nonzero(~full))
        )
        missing = electrons - full.sum()
        if kt == 0:
            below = np.concatenate(
                [[0.0], np.cumsum(0.5 * step * (density[1:] + density[:-1]))]
            )
            return float(np.interp(missing, below, grid)), False

        def excess(mu: float) -> float:
            f = _occupation((grid - mu) / kt)
            return float(np.trapezoid(density * f, grid)) - missing

    width = max(kt, 0.1)
    low, high = middle - width, middle + width
    while excess(low) > 0:
        low -= 2 * (high - low)
    while excess(high) < 0:
        high += 2 * (high - low)
    for _ in range(100):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if excess(middle) < 0 else (low, middle)
    return 0.5 * (low + high), gapped


def _kramers_kronig(
    nodes: np.ndarray, values: np.ndarray, energies: np.ndarray
) -> np.ndarray:
    """(W, C) real part minus one of a dielectric function at energies (W,)
    whose imaginary part, odd in the energy, is the line through values (F, C)
    at the ascending nodes (F,), zero at the first and the last: the principal
    value of its integral, exact."""
    slopes = np.diff(values, axis=0) / np.diff(nodes)[:, None]
    bends = np.diff(slopes, axis=0, prepend=0.0, append=0.0)
    out = np.empty((len(energies), values.shape[1]))

    def primitive(t):
        size = np.abs(t)
        return t * np.log(np.where(size == 0, 1.0, size))

    rows = max(1, _BLOCK // len(nodes))
    for start in range(0, len(energies), rows):
        w = energies[start : start + rows, None]
        out[start : start + rows] = (
            primitive(nodes - w) + primitive(nodes + w)
        ) @ bends
    return out / math.pi


def _same_set(energies: np.ndarray) -> np.ndarray:
    """(S, K, B) numbers of the degenerate sets of ascending energies."""
    return np.cumsum(
        np.diff(energies, axis=2, prepend=energies[..., :1]) > _DEGENERATE, axis=2
    )


def _products(sets: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """(K, 6, B, B) products of the velocities (K, 3, B, B) of each pair of
    bands, each the mean over the degenerate sets (K, B) of the two, whose
    split among the bands the eigensolver chooses at random."""
    out = (velocities[:, _ROWS] * velocities[:, _COLUMNS].conj()).real
    mixed = np.flatnonzero((np.diff(sets, axis=1) == 0).any(axis=1))
    same = (sets[mixed, :, None] == sets[mixed, None, :]).astype(float)
    mean = (same / same.sum(axis=2, keepdims=True))[:, None]
    out[mixed] = mean @ out[mixed] @ mean
    return out


def _free_carriers(
    energies: np.ndarray,
    sets: np.ndarray,
    products: np.ndarray,
    where: np.ndarray,
    turns: np.ndarray,
    tetrahedra: np.ndarray,
    mu: float,
    kt: float,
) -> np.ndarray:
    """(6,) integral over the Fermi surface, with -df/de at kt (eV, or 0), of
    the products (K, 6, B, B) of the velocities of the bands energies (K, B)
    of one spin, per state and eV. The bands of a degenerate set share the
    sum over its elements."""
    if kt == 0:
        grid, weight, step = np.array([mu]), np.ones(1), _STEP
    else:
        step = min(_STEP, 0.25 * kt)
        count = math.ceil(_REACH * kt / step)
        grid = mu + step * np.arange(-count, count + 1)
        f = _occupation((grid - mu) / kt)
        weight = step * f * (1.0 - f) / kt
    out = np.zeros(6)
    for b, e in enumerate(energies.T):
        if e.max() <= grid[0] or e.min() >= grid[-1]:
            continue
        size = (sets == sets[:, b : b + 1]).sum(axis=1)
        parts = np.einsum(
            "kcd,kd->kc", turns, (products[:, :, b, b] * size[:, None])[where]
        )
        out += weight @ _surfaces(e[where], parts, tetrahedra, grid[0], len(grid), step)
    return out


def _dielectric_function(
    photons: np.ndarray,
    energies: np.ndarray,
    velocities: np.ndarray,
    where: np.ndarray,
    rotations: np.ndarray,
    counts: np.ndarray,
    reciprocal: np.ndarray,
    electrons: float,
    occupancy: float,
    *,
    operations: np.ndarray | None = None,
    kt: float = 0.0,
    sigma: float | None = None,
    damping: float | None = None,
    scissors: float = 0.0,
) -> DielectricFunction:
    """The dielectric function of independent electrons.

    Parameters
    ----------
    photons : numpy.ndarray
        (W,) float64 the energies in eV at which to give it, positive.
    energies : numpy.ndarray
        (S, K, B) float64 the bands in eV, ascending, of each spin at one
        wave vector of each star of the mesh.
    velocities : numpy.ndarray
        (S, K, 3, B, B) complex128 the matrix elements of the velocity times
        ħ between them, in eV Å.
    where : numpy.ndarray
        (N,) int64 the star of each wave vector of the mesh.
    rotations : numpy.ndarray
        (N, 3, 3) float64 the Cartesian rotation that brings the wave vector
        of its star onto each one of the mesh, up to its sign.
    counts, reciprocal : numpy.ndarray
        (3,) int64 the mesh, (3, 3) float64 the reciprocal lattice vectors in
        1/Å.
    electrons, occupancy : float64
        The electrons of the cell, and those that one state holds.
    operations : numpy.ndarray, optional
        (O, 3, 3) float64 the Cartesian rotations of the crystal: the result is
        the mean over them, which the tetrahedra, all cut along the same
        diagonal of the mesh, do not keep by themselves.
    kt, sigma, damping, scissors : float64
        In eV: the temperature of the electrons, the width of a Gaussian for
        each transition (None for tetrahedra), the damping of the free
        carriers and the shift of the empty bands.

    Returns
    -------
    DielectricFunction
        The result.

    Raises
    ------
    InvalidParameter
        For a metal without a damping or with scissors, or if the tetrahedra
        are too narrow for the line.
    _Short
        If the bands do not reach the photon energies or the temperature.
    """
    volume = (2.0 * math.pi) ** 3 / abs(np.linalg.det(reciprocal))
    tetrahedra = _tetrahedra(counts, reciprocal)
    turns = _turns(rotations)
    group = np.eye(6) if operations is None else _turns(operations).mean(axis=0)
    mu, gapped = _chemical_potential(
        energies, where, tetrahedra, electrons / occupancy, kt
    )
    if scissors and not (gapped and kt == 0):
        raise InvalidParameter(
            "scissors shift the empty bands of an insulator at 0 K; these bands "
            + ("are at a temperature" if gapped else "have no gap")
        )
    # every transition below the highest band less the highest filled state is
    # among the bands
    ceiling = energies[..., -1].min()
    filled = energies[energies <= mu].max() if kt == 0 else mu + _FILLED * kt
    if ceiling - filled + scissors < photons.max():
        raise _Short
    unit = 4.0 * math.pi * _COULOMB / volume * occupancy
    sets = _same_set(energies)
    products = [_products(*given) for given in zip(sets, velocities)]
    plasma = np.zeros(6)
    if not (gapped and kt == 0):
        for given in zip(energies, sets, products):
            plasma += _free_carriers(*given, where, turns, tetrahedra, mu, kt)
    plasma = unit * group @ plasma
    if plasma[:3].max() < _NO_CARRIERS:
        plasma = np.zeros(6)
    if plasma.any() and damping is None:
        raise InvalidParameter(_NEEDS_DAMPING)

    f = (energies < mu).astype(float) if kt == 0 else _occupation((energies - mu) / kt)
    weights = np.bincount(where, minlength=energies.shape[1]) / len(where)
    # the mean over a star of the matrices that turn a tensor
    mean = np.zeros((energies.shape[1], 6, 6))
    np.add.at(mean, where, turns)
    mean /= np.bincount(where, minlength=len(mean))[:, None, None]
    widest = float((energies[..., -1] - energies[..., 0]).max())
    reach = widest + (0.0 if sigma is None else _WIDTHS * sigma)
    nodes = _STEP * np.arange(math.ceil(reach / _STEP) + 2)
    line = np.zeros((len(nodes), 6))
    static = np.zeros(6)
    total = 0.0
    for s, n in np.ndindex(energies.shape[0], energies.shape[2] - 1):
        apart = energies[s, :, n + 1 :] - energies[s, :, n : n + 1]  # (K, M)
        moved = f[s, :, n : n + 1] - f[s, :, n + 1 :]
        moved = np.where(sets[s, :, n + 1 :] == sets[s, :, n : n + 1], 0.0, moved)
        if not moved.any():
            continue
        parts = products[s][:, :, n, n + 1 :] * moved[:, None]  # (K, 6, M)
        far = np.where(moved == 0.0, 1.0, apart)
        turned = np.einsum("kcd,kdm,k->kmc", mean, parts, weights)
        static += 2.0 * np.einsum("kmc,km->c", turned, 1 / (far**2 * (far + scissors)))
        if sigma is not None:
            # odd in the energy, as the spectrum is
            turned = turned / far[..., None] ** 2
            for k, m in zip(*np.nonzero(moved)):
                shape = np.exp(-0.5 * ((nodes - apart[k, m]) / sigma) ** 2) - np.exp(
                    -0.5 * ((nodes + apart[k, m]) / sigma) ** 2
                )
                line += shape[:, None] * turned[k, m]
            continue
        total += turned[..., :3].sum()
        for m in np.flatnonzero(moved.any(axis=0)):
            full = np.einsum("kcd,kd->kc", turns, parts[where, :, m])
            line += _surfaces(apart[where, m], full, tetrahedra, 0.0, len(nodes))
    if sigma is None:
        found = _STEP * line[:, :3].sum()
        if abs(found - total) > _MISSED * total:
            raise InvalidParameter(
                f"the bands are so flat on the mesh {tuple(int(c) for c in counts)} "
                "that the tetrahedra miss their transitions; give sigma, the width "
                "of a Gaussian for each"
            )
        line[1:] /= nodes[1:, None] ** 2
    else:
        line /= sigma * math.sqrt(2.0 * math.pi)
    line = math.pi * unit * line @ group.T
    static = group @ static
    # odd, so zero at zero energy, and after the last transition
    line[0] = line[-1] = 0.0
    if scissors:
        nodes = np.concatenate([[0.0], nodes + scissors])
        line = np.concatenate([np.zeros((1, 6)), line])
    real = _kramers_kronig(nodes, line, photons)
    imaginary = np.stack([np.interp(photons, nodes, y) for y in line.T], axis=1)
    epsilon = _tensor(real + 1j * imaginary) + np.eye(3)
    if plasma.any():
        drude = 1.0 / (photons * (photons + 1j * float(damping)))
        epsilon = epsilon - drude[:, None, None] * _tensor(plasma)
    return DielectricFunction(
        energies=np.array(photons, dtype=float),
        epsilon=epsilon,
        epsilon_static=np.eye(3) + unit * _tensor(static),
        plasma_frequency=_tensor(plasma),
        mesh=np.asarray(counts, dtype=np.int32),
        bands=energies.shape[2],
    )
