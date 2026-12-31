# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The self energy of phonons from the scattering of three of them, the bubble
diagram of the third order force constants: line widths, shifts and spectral
functions at any wave vector."""

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy._core import analysis as _scattering
from mdapy.analysis._symmetry import _rotations
from mdapy.core.result import Result
from mdapy.core.threads import CancelToken, _native_token
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.properties import _paths
from mdapy.properties._boltzmann import _degenerate_means
from mdapy.properties._conductivity import (
    _AMU,
    _HBAR,
    _KB,
    _checked,
    _cubic,
    _irreducible,
    _rate_scale,
    _tetrahedron_star,
    _triplets,
)
from mdapy.properties._force_constants import ForceConstants
from mdapy.properties._phonons import (
    _SAME_VELOCITY,
    Phonons,
    _directions,
    _flat,
    _masses,
    _mesh_counts,
    _sections,
)
from mdapy.properties._sheets import _in_periodic_box, _is_sheet

# a wave vector this near to a point of the mesh, in units of the reciprocal
# lattice vectors, is that point
_ON_MESH = 1e-8
# the default step of the grid is the highest frequency over this, and with
# Gaussians no more than this part of their width
_STEPS = 200
_PART_OF_SIGMA = 0.2
# the frequencies transformed at once, which keeps the memory small
_AT_ONCE = 256


@dataclass(frozen=True)
class PhononLineShapes(Result):
    """The self energy Δ - iΓ of phonons by their scattering in threes, the
    bubble diagram, at each temperature and wave vector: what broadens and
    shifts the line of each mode.

    Attributes
    ----------
    temperatures : numpy.ndarray
        (T,) float64 temperatures in K.
    q : numpy.ndarray
        (Q, 3) float64 wave vectors in units of the reciprocal lattice vectors
        of the cell.
    frequencies : numpy.ndarray
        (Q, 3n) float64 harmonic frequencies in THz, ascending at each wave
        vector.
    gamma : numpy.ndarray
        (T, Q, 3n) float64 Γ of each mode at its harmonic frequency in THz,
        half the full width of its line at half of the height; as that of
        ``ThermalConductivity``.
    shift_bubble : numpy.ndarray
        (T, Q, 3n) float64 Δ of each mode at its harmonic frequency in THz:
        the shift of its line by the bubble alone.
    grid : numpy.ndarray
        (F,) float64 frequencies in THz from zero, equally spaced, to above
        the highest at which Γ is not zero.
    self_energy : numpy.ndarray
        (T, Q, 3n, F) complex128 the self energy Δ - iΓ of each mode by the
        bubble at each frequency of ``grid`` in THz.
    distances : numpy.ndarray or None
        (Q,) float64 distance of each wave vector along the path in 1/Å; None
        for wave vectors given by ``q``.
    labels : tuple of (float64, str)
        The distance and the label of each special point of the path.
    """

    temperatures: np.ndarray
    q: np.ndarray
    frequencies: np.ndarray
    gamma: np.ndarray
    shift_bubble: np.ndarray
    grid: np.ndarray
    self_energy: np.ndarray
    distances: np.ndarray | None = None
    labels: tuple[tuple[float, str], ...] = ()

    def __repr__(self) -> str:
        return (
            f"PhononLineShapes({len(self.temperatures)} temperatures, "
            f"{len(self.q)} wave vectors)"
        )

    def spectral(
        self, frequencies: ArrayLike | None = None, *, broadening: float = 0.0
    ) -> np.ndarray:
        """The spectral function of each mode, whose integral from zero to
        infinity is one.

        Parameters
        ----------
        frequencies : array_like of float64, optional
            (M,) frequencies in THz. Default ``grid``.
        broadening : float64, optional
            Half the full width in THz at half of the height of a Lorentzian
            that the spectral function is convolved with, such as the
            resolution of an instrument. Default 0.

        Returns
        -------
        numpy.ndarray
            (T, Q, 3n, M) float64 the spectral function per THz; zero for
            modes of zero or imaginary frequency.

        Raises
        ------
        InvalidParameter
            If the frequencies are not a list of numbers or the broadening is
            negative.
        """
        at = np.array(self.grid if frequencies is None else frequencies, dtype=float)
        if at.ndim != 1 or not np.isfinite(at).all():
            raise InvalidParameter("frequencies must be a list of numbers")
        if not 0 <= broadening < np.inf:
            raise InvalidParameter(
                f"broadening must not be negative, not {broadening!r}"
            )
        live = self.frequencies > _SAME_VELOCITY
        own = np.where(live, self.frequencies, 1.0)
        soft = live & (own + 2 * self.self_energy[..., 0].real < 0)
        if soft.any():
            warnings.warn(
                f"the shift of {np.count_nonzero(soft.any(axis=0))} modes at zero "
                "frequency makes them unstable: their spectral functions do not "
                "integrate to one, and need the shift of the fourth order",
                stacklevel=2,
            )
        z = at + 1j * broadening
        energy = _transformed(self.grid, -self.self_energy.imag, z)
        own = own[:, :, None]
        below = z**2 - own**2 - 2 * own * energy
        apart = below != 0
        value = -2 / np.pi * (z / np.where(apart, below, 1.0)).imag
        return np.where(live[:, :, None] & apart, value, 0.0)


def _transform(step: float, count: int, z: np.ndarray) -> np.ndarray:
    """(M, count) complex128 the matrix that turns Γ at the frequencies 0,
    step, 2 step, ... into the self energy Δ - iΓ at frequencies z, real or in
    the upper half of the complex plane: the Kramers-Kronig transform
    -1/π ∫ Γ(x) / (x - z) dx of the straight lines through Γ, odd in x and zero
    beyond the grid, without any other approximation."""
    # the integral of a triangle over 1 / (x - z) is the second difference of
    # u log u, u the distance from z in steps, below the real axis
    nodes = np.arange(-count, count + 1)
    real = nodes - (z.real / step)[:, None]
    imaginary = np.broadcast_to(-(z.imag / step)[:, None], real.shape)
    size = np.hypot(real, imaginary)
    logarithm = np.log(np.where(size > 0, size, 1.0)) + 1j * np.arctan2(
        np.where(imaginary == 0, -0.0, imaginary), real
    )
    triangles = np.diff((real + 1j * imaginary) * logarithm, 2, axis=1)
    out = triangles[:, count - 1 :].copy()
    out[:, 1:] -= triangles[:, count - 2 :: -1]
    out[:, 0] = 0.0  # Γ is odd
    return -out / np.pi


def _transformed(grid: np.ndarray, gamma: np.ndarray, z: np.ndarray) -> np.ndarray:
    """(..., M) complex128 the self energy at frequencies z of Γ (..., F) on a
    grid, by ``_transform``, a part of the frequencies at a time."""
    out = np.empty((*gamma.shape[:-1], len(z)), complex)
    for start in range(0, len(z), _AT_ONCE):
        part = slice(start, start + _AT_ONCE)
        out[..., part] = gamma @ _transform(grid[1], len(grid), z[part]).T
    return out


class _Mesh:
    """The phonons of the mesh of q', what every wave vector q shares."""

    def __init__(self, constants, phonons, mesh, symmetry):
        cell = constants.cell
        self.phonons = phonons
        self.sheet = _is_sheet(cell.box, "phonons")
        self.counts = _mesh_counts(mesh, self.sheet)
        masses = _masses(cell)
        self.reciprocal = 2 * np.pi * np.linalg.inv(cell.box.matrix).T
        self.__sites = cell.box.to_fractional(cell["positions"])
        self.__roots = np.sqrt(masses * _AMU)
        self.modes = 3 * len(cell)
        periodic = _in_periodic_box(cell) if self.sheet else cell
        self.q, first, self.rotations, self.images = _irreducible(
            self.counts, self.reciprocal, _rotations(periodic, symmetry, masses=masses)
        )
        self.steps = np.round(self.q * self.counts).astype(np.int64)
        frequencies, vectors = phonons.modes(self.q)
        # to the last bit, as in thermal_conductivity
        self.frequencies = frequencies[first]
        self.vectors = self.periodic(self.q, vectors)

    def periodic(self, q: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """(K, 3n, 3n) polarization vectors at wave vectors over the square
        roots of the masses, with the phases of the places of the atoms, which
        make them periodic in q."""
        phases = np.exp(2j * np.pi * q @ self.__sites.T) / self.__roots
        return (vectors * phases[:, None, :, None]).reshape(-1, self.modes, self.modes)

    def index(self, steps: np.ndarray) -> np.ndarray:
        """The index of points of the mesh by their steps from its origin."""
        a, b, c = np.moveaxis(steps % self.counts, -1, 0)
        return (a * self.counts[1] + b) * self.counts[2] + c

    def pairs(self, q: np.ndarray, direction: np.ndarray | None) -> tuple:
        """The frequencies and the vectors of q; the pairs q', q'' that differ
        by symmetry: the indices of q' and of q'', how many each stands for,
        the vectors at each; and the frequencies of the mesh of q''."""
        steps = q * self.counts
        near = np.round(steps)
        images = self.images
        directed = None
        if direction is not None and np.abs(q).max() < _ON_MESH:
            levels, vectors = self.phonons.modes(q, direction=direction)
            if not np.allclose(levels, self.frequencies[0], atol=_SAME_VELOCITY):
                # the longitudinal modes along the direction, which only the
                # rotations that keep it keep
                along = direction @ self.reciprocal
                turned = self.rotations @ along
                size = 1e-6 * np.linalg.norm(along)
                keeps = [np.abs(turned - s * along).max(axis=1) < size for s in (1, -1)]
                images = images[keeps[0] | keeps[1]]
                directed = levels, self.periodic(q[None], vectors[None])[0]
        if np.abs(near - steps).max() < _ON_MESH * self.counts.max():
            here = int(self.index(near.astype(np.int64)))
            second, third, times = _triplets(here, self.steps, self.counts, images)
            own = directed or (self.frequencies[here], self.vectors[here])
            return (*own, second, third, times, self.vectors[third], self.frequencies)
        # q'' = q - q' is on the mesh through q; under the rotations that keep
        # q, up to a vector of the reciprocal lattice, q' and q'' turn together
        moved = q @ (
            self.reciprocal
            @ self.rotations.transpose(0, 2, 1)
            @ np.linalg.inv(self.reciprocal)
        )
        apart = moved - q
        kept = images[np.abs(apart - np.round(apart)).max(axis=1) < 1e-6]
        # images are of the rotation of points of the mesh by whole vectors
        second, inverse, times = np.unique(
            kept.min(axis=0), return_inverse=True, return_counts=True
        )
        other = q - self.q[second]
        found, vectors = self.phonons.modes(other)
        frequencies = np.empty_like(self.frequencies)
        opposite = self.index(-self.steps)
        frequencies[opposite] = found[inverse]
        # q itself is the first, q' = 0
        return (
            found[0],
            self.periodic(q[None], vectors[:1])[0],
            second,
            opposite[second],
            times.astype(float),
            self.periodic(other, vectors),
            frequencies,
        )


def line_shapes(
    constants: ForceConstants,
    temperatures: ArrayLike,
    *,
    mesh: int | ArrayLike,
    q: ArrayLike | None = None,
    path: str | Sequence[Sequence[tuple[str, ArrayLike]]] | None = None,
    points: int = 51,
    step: float | None = None,
    sigma: float | None = None,
    phonons: Phonons | None = None,
    symmetry: bool | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> PhononLineShapes:
    """The widths, the shifts and the shapes of the lines of the phonons of a
    crystal by their scattering in threes, the bubble diagram of the third
    order force constants, at any wave vectors.

    Parameters
    ----------
    constants : ForceConstants
        Second and third order force constants of a crystal periodic in every
        direction, or of a sheet, periodic along two vectors in the x-y plane
        and not along a third along z; each atom with an element or a mass.
        Such as those of
        ``force_constants`` with ``cutoff_third``.
    temperatures : array_like of float64
        Temperatures in K, zero or positive.
    mesh : int32 or array_like
        Number of wave vectors along each reciprocal lattice vector, of a
        mesh through Γ, of the phonons that those at ``q`` scatter with; one
        integer means the plane of a sheet, whose third is 1.
    q : array_like of float64, optional
        A wave vector or (Q, 3) wave vectors, in units of the reciprocal
        lattice vectors of the cell, on the mesh or not. Either these or a
        ``path``.
    path : str or sequence of sequences of (str, array_like), optional
        A path through the Brillouin zone, as ``Phonons.band_structure``.
    points : int32, optional
        Number of wave vectors on each line of the path, its ends included.
        Default 51.
    step : float64, optional
        Spacing in THz of the frequencies at which the imaginary part is
        computed and between which it is taken as straight; default the
        highest frequency of the mesh over 200, and no more than a fifth of
        ``sigma``.
    sigma : float64, optional
        Width in THz of a Gaussian that stands for the conservation of
        energy in each scattering; by default the linear tetrahedron method,
        as in ``thermal_conductivity``.
    phonons : Phonons, optional
        Phonons of the same cell to take in place of those of the second
        order force constants, such as those of a polar crystal,
        ``constants.phonons().with_dielectric(epsilon, born_charges)``.
    symmetry : bool, optional
        Compute only the scatterings that differ by the symmetry of the
        crystal, found by spglib. Default None, which means True.
    progress : callable, optional
        Called as ``progress(done, total)`` with the number of wave vectors
        computed.
    cancel : CancelToken, optional
        Stops the calculation, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    PhononLineShapes
        The half widths and the shifts of the modes at each wave vector and
        temperature, and their self energies on a grid of frequencies, from
        which its method ``spectral`` computes the shapes of the lines.

    Raises
    ------
    InvalidParameter
        If the force constants have no third order, the box is neither
        periodic in every direction nor that of a sheet, an atom has no mass,
        a temperature is negative, the mesh is not positive integers or has
        more than one wave vector across a sheet, both or none of q and path are
        given or they are not wave vectors, step or sigma is not positive, or
        the phonons are those of another cell.
    Cancelled
        If cancelled.
    """
    phonons = _checked(constants, phonons, "the line shape of phonons")
    temperatures = np.atleast_1d(np.array(temperatures, dtype=float))
    if temperatures.ndim != 1 or not (temperatures >= 0).all():
        raise InvalidParameter("temperatures must not be negative")
    for name, value in (("sigma", sigma), ("step", step)):
        if value is not None and not value > 0:
            raise InvalidParameter(f"{name} must be positive, not {value!r}")
    if (q is None) == (path is None):
        raise InvalidParameter("give either q or path")
    distances, labels, directions = None, (), None
    if path is None:
        q = np.atleast_2d(np.array(q, dtype=float))
        if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
            raise InvalidParameter("q must be a wave vector or (Q, 3) wave vectors")
    around = _Mesh(constants, phonons, mesh, symmetry)
    if path is not None:
        q, distances, labels, _ = _paths.sample(
            _sections(constants.cell, path), points, around.reciprocal
        )
        directions = _directions(q, int(points))
    if step is None:
        step = around.frequencies.max() / _STEPS
        if sigma is not None:
            step = min(step, _PART_OF_SIGMA * sigma)

    bonds, terms = _cubic(constants)
    star = {"star_steps": None, "corners": None, "star_times": None, "same": 0.0}
    if sigma is None:
        star = _tetrahedron_star(
            around.counts, around.reciprocal, around.rotations, around.sheet
        )
        del star["counts"]
        star["star_steps"], star["star_times"] = star.pop("steps"), star.pop("times")
    with np.errstate(divide="ignore"):
        thermal = _HBAR * 2 * np.pi * 1e12 / (_KB * temperatures)
    scale = _rate_scale(len(around.q))

    def compute(q: np.ndarray, direction: np.ndarray | None) -> tuple:
        """Of one wave vector: the frequencies (3n,), Γ at them (T, 3n) and Γ
        on the grid (T, 3n, F)."""
        own, vectors, second, third, times, third_vectors, frequencies = around.pairs(
            q, direction
        )
        folded = _scattering.fold_constants_at(
            around.counts, **bonds, **terms, q=q, vectors=_flat(vectors)
        )
        top = around.frequencies.max() + frequencies.max() + 8 * (sigma or 0.0)
        count = int(np.ceil(top / step)) + 2
        rates = _scattering.three_phonon_spectrum(
            around.frequencies,
            frequencies,
            second,
            third,
            times,
            _flat(around.vectors[second]),
            _flat(third_vectors),
            _SAME_VELOCITY,
            around.counts,
            **bonds,
            folded=folded,
            step=step,
            count=count,
            levels=own,
            thermal=thermal,
            degenerate=_SAME_VELOCITY,
            width=sigma or 0.0,
            **star,
            cancel=_native_token(cancel),
        )
        live = own > _SAME_VELOCITY
        rates *= scale * (live / np.where(live, own, 1.0))[:, None]
        # modes of one frequency share their self energy
        rates = np.einsum("lm,tmf->tlf", _degenerate_means(own[None])[0], rates)
        rates[..., 0] = 0.0  # it is odd
        gamma = np.einsum("tll->tl", rates[..., count:])
        return own, gamma, rates[..., :count]

    done, known = [], {}
    for k in range(len(q)):
        if progress is not None:
            progress(k, len(q))
        if cancel is not None and cancel.cancelled:
            raise Cancelled("the line shapes were cancelled")
        # the ends of two lines of a path are one wave vector
        direction = None if directions is None else directions[k]
        key = tuple(np.round(q[k], 10) + 0.0)
        if direction is not None and not any(key):
            key += tuple(np.round(direction, 10))
        if key not in known:
            known[key] = compute(q[k], direction)
        done.append(known[key])
    if progress is not None:
        progress(len(q), len(q))

    count = max(rates.shape[2] for _, _, rates in done)
    grid = step * np.arange(count)
    frequencies = np.array([own for own, _, _ in done])
    imaginary = np.zeros((len(temperatures), *frequencies.shape, count))
    shift = np.empty((len(temperatures), *frequencies.shape))
    for k, (own, _, rates) in enumerate(done):
        imaginary[:, k, :, : rates.shape[2]] = rates
        shift[:, k] = np.einsum(
            "tlf,lf->tl", imaginary[:, k], _transform(step, count, own).real
        )
    return PhononLineShapes(
        temperatures=temperatures,
        q=q,
        frequencies=frequencies,
        gamma=np.stack([gamma for _, gamma, _ in done], axis=1),
        shift_bubble=shift,
        grid=grid,
        self_energy=_transformed(grid, imaginary, grid),
        distances=distances,
        labels=labels,
    )
