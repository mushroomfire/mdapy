# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Images of the scanning tunneling microscope in the approximation of Tersoff
and Hamann (Phys. Rev. B 31, 805 (1985)): the density, at the tip, of the states
between the Fermi level and the bias.

With q the part of k + G along the surface, a state is a sum of a_q(z) exp(i q . r).
The plane waves of a cutoff leave a noise in a_q that does not decay, which
spoils the corrugation a few Å above the surface. From a plane near the atoms on
each a_q is continued instead: there the potential depends on the height alone,
U(z), and

    a_q'' = K a_q,    K = q^2 + 2 (U - E),

whose decaying solution follows from L = -a'/a, integrated inward from sqrt(K)
at the vacuum level. Atomic units inside, Å and eV outside."""

import math
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy.core.result import Result
from mdapy.core.threads import get_num_threads
from mdapy.errors import InvalidParameter

# Å above the topmost atom: the plane from which the states are continued. At
# 2 Å the potential still changes along the surface of aluminium, at 3 Å the
# noise of a low cutoff is larger
_PLANE = 2.5
# the lowest and highest heights of a scan in Å and the step between them
_LOWEST, _HIGHEST, _STEP = 1.5, 10.0, 0.1
# Å between the points along the surface at most
_POINTS = 0.1
# Å of the steps of the continuation
_FINE = 0.05
# Å above the topmost atom where the plane waves themselves and the continued
# states are compared, and the part by which their means may differ
_COMPARED, _APART = 3.0, 0.2
# Å of vacuum that leave the two surfaces alone
_VACUUM = 10.0
# Å of vacuum below which no height is free of both
_LEAST_VACUUM = 5.0
# widths of a Gaussian edge beyond which a state counts no more
_REACH = 4.0
# by how much (eV) the edges of a sharp window are raised, so that the level
# of the edge itself, known to less than this, is below it
_EDGE = 1e-5
# bytes of the components of the states worked on together
_MEMORY = 2.5e8


@dataclass(frozen=True)
class TunnelingImage(Result):
    """An image of the scanning tunneling microscope of one cell of a surface.

    Attributes
    ----------
    values : numpy.ndarray
        (n1, n2) float64, at the points (i / n1) a + (j / n2) b along the surface:
        the density at a constant height in e/Å³, or the height of the tip
        above the topmost atom in Å at a constant current, NaN where the tip
        would go below the lowest height of the scan.
    vectors : numpy.ndarray
        (2, 3) float64 the vectors a and b of the cell of the surface in Å.
    unit : str
        ``"e/Å^3"`` or ``"Å"``.
    height : float64
        The height of the tip in Å, or the one whose mean density is ``level``;
        NaN for a level given as a density.
    level : float64
        The density in e/Å³ at the tip: the mean of the image at a constant
        height, and that which the tip follows at a constant current.
    bias : float64
        The voltage of the sample in V.
    """

    values: np.ndarray
    vectors: np.ndarray
    unit: str
    height: float
    level: float
    bias: float


@dataclass(frozen=True)
class TunnelingScan(Result):
    """The density of the states between the Fermi level and a bias in the
    vacuum above a surface, from which images of the scanning tunneling
    microscope follow.

    Attributes
    ----------
    density : numpy.ndarray
        (C, Z, n1, n2) float64 in e/Å³: the density of the states, C = 1, then
        with collinear spins their magnetization, spin up minus spin down, C =
        2, or of magnetized spinors its components along x, y and z, C = 4.
    heights : numpy.ndarray
        (Z,) float64 the heights in Å above the topmost atom.
    vectors : numpy.ndarray
        (2, 3) float64 the vectors a and b of the cell of the surface in Å; the
        points are (i / n1) a + (j / n2) b plus the height along the normal.
    bias : float64
        The voltage of the sample in V: positive for its empty states.
    side : str
        ``"upper"`` or ``"lower"``.
    sigma : float64
        The width of the edges of the window in eV.
    mesh : numpy.ndarray
        (3,) int32 the numbers of wave vectors along the reciprocal vectors.
    work_function : float64
        The work function of this side in eV.
    """

    density: np.ndarray
    heights: np.ndarray
    vectors: np.ndarray
    bias: float
    side: str
    sigma: float
    mesh: np.ndarray
    work_function: float

    def __seen(self, polarization: float | ArrayLike | None) -> np.ndarray:
        """(Z, n1, n2) what a tip of a polarization sees: n + P . m."""
        if polarization is None:
            return self.density[0]
        p = np.asarray(polarization, dtype=float)
        components = len(self.density) - 1
        if components == 0:
            raise InvalidParameter("the states have no magnetization: no polarization")
        if p.shape != (() if components == 1 else (3,)):
            what = "a number" if components == 1 else "a vector (3,)"
            raise InvalidParameter(f"the polarization of these spins is {what}")
        if not np.linalg.norm(p) <= 1.0 + 1e-12:
            raise InvalidParameter("the polarization is at most 1")
        seen = self.density[0] + np.tensordot(np.atleast_1d(p), self.density[1:], 1)
        return np.maximum(seen, 0.0)

    def __at(self, seen: np.ndarray, height: float) -> np.ndarray:
        """(n1, n2) the values at a height, their logarithm linear between two."""
        h = float(height)
        low, high = self.heights[0], self.heights[-1]
        if not low - 1e-9 <= h <= high + 1e-9:
            raise InvalidParameter(
                f"the height must be from {low:.1f} to {high:.1f} Å, not {height!r}"
            )
        i = int(np.clip(np.searchsorted(self.heights, h) - 1, 0, len(seen) - 2))
        x = (h - self.heights[i]) / (self.heights[i + 1] - self.heights[i])
        below, above = np.log(np.maximum(seen[i : i + 2], 1e-300))
        return np.exp(below + x * (above - below))

    def constant_height(
        self, height: float, *, polarization: float | ArrayLike | None = None
    ) -> TunnelingImage:
        """The image of a tip at one height, which the current follows.

        Parameters
        ----------
        height : float64
            Å above the topmost atom.
        polarization : float64 or array_like, optional
            Of a magnetic tip, the polarization of its electrons, from -1 to 1
            along the axis of collinear spins (1 sees twice the density of spin
            up), or of spinors a vector (3,) of length 1 or less. Default a tip
            without spin.

        Returns
        -------
        TunnelingImage
            The density at the tip in e/Å³.

        Raises
        ------
        InvalidParameter
            For a height outside the scan, or a polarization that is larger
            than 1, of the wrong shape, or given without spin.
        """
        values = self.__at(self.__seen(polarization), height)
        return TunnelingImage(
            values=values, vectors=self.vectors, unit="e/Å^3", height=float(height),
            level=float(values.mean()), bias=self.bias,
        )  # fmt: skip

    def constant_current(
        self,
        height: float | None = None,
        *,
        density: float | None = None,
        polarization: float | ArrayLike | None = None,
    ) -> TunnelingImage:
        """The image of a tip that keeps the current: the surface of one
        density, met from outside.

        Parameters
        ----------
        height : float64, optional
            Å above the topmost atom: the tip follows the mean density there.
        density : float64, optional
            The density in e/Å³ that the tip follows, instead of ``height``.
        polarization : float64 or array_like, optional
            As for ``constant_height``.

        Returns
        -------
        TunnelingImage
            The height of the tip in Å above the topmost atom; NaN where
            the density is reached at no height of the scan.

        Raises
        ------
        InvalidParameter
            For neither or both of height and density, a density that is not
            positive, reached nowhere or beyond the highest height of the
            scan, and as ``constant_height``.
        """
        if (height is None) == (density is None):
            raise InvalidParameter("give a height or a density")
        seen = self.__seen(polarization)
        if density is None:
            level = float(self.__at(seen, height).mean())
        elif not 0.0 < float(density) < math.inf:
            raise InvalidParameter(f"the density must be positive, not {density!r}")
        else:
            level = float(density)
        reached = seen >= level
        if reached[-1].any():
            raise InvalidParameter(
                f"a density of {level:.3g} e/Å³ is reached above {self.heights[-1]:.1f} Å: "
                "take a lower height"
            )
        if not reached.any():
            raise InvalidParameter(
                f"a density of {level:.3g} e/Å³ is reached at no height of the scan"
            )
        last = len(seen) - 1 - np.argmax(reached[::-1], axis=0)  # the outermost
        found = reached.any(axis=0)
        last = np.where(found, last, 0)
        pick = np.indices(last.shape)
        below = np.log(np.maximum(seen[last, pick[0], pick[1]], 1e-300))
        above = np.log(np.maximum(seen[last + 1, pick[0], pick[1]], 1e-300))
        step = np.where(found, below - above, 1.0)
        x = (below - math.log(level)) / step
        values = self.heights[last] + x * (self.heights[last + 1] - self.heights[last])
        return TunnelingImage(
            values=np.where(found, values, np.nan), vectors=self.vectors, unit="Å",
            height=math.nan if height is None else float(height),
            level=level, bias=self.bias,
        )  # fmt: skip


def _edges(low: float, high: float, sigma: float) -> tuple[float, float, float]:
    """The energies and the width of a window in eV as the kernels take it: the
    edges of a sharp one (low, high] raised by the accuracy of a level."""
    return (low + _EDGE, high + _EDGE, 0.0) if sigma == 0.0 else (low, high, sigma)


def _weights(energies: np.ndarray, window: tuple[float, float, float]) -> np.ndarray:
    """The part of each state in a window of ``_edges``, as ScfOptions::window."""
    low, high, width = window
    if width == 0.0:
        return ((energies > low) & (energies <= high)).astype(float)
    step = np.vectorize(math.erfc, otypes=[float])
    return 0.5 * np.abs(
        step((energies - high) / width) - step((energies - low) / width)
    )


def _points(vectors: np.ndarray, widest: np.ndarray) -> tuple[int, int]:
    """The numbers of points along the two vectors (Å) of the surface: at most
    _POINTS apart and enough for densities of waves of indices up to widest."""
    out = []
    for vector, index in zip(vectors, widest):
        n = max(math.ceil(np.linalg.norm(vector) / _POINTS - 1e-9), 4 * int(index) + 1)
        while True:
            rest = n
            for factor in (2, 3, 5):
                while rest % factor == 0:
                    rest //= factor
            if rest == 1:
                break
            n += 1
        out.append(n)
    return out[0], out[1]


@dataclass(frozen=True)
class _Side:
    """One surface of a slab, in atomic units: the cell (rows), the box vector
    across the vacuum and the two along the surface, the unit normal toward that
    vector, the direction outward (1 or -1 along it), the coordinate of the
    topmost atom along the normal and the vacuum level."""

    cell: np.ndarray
    axis: int
    along: tuple[int, int]
    normal: np.ndarray
    outward: int
    top: float
    level: float


def _side(
    cell: np.ndarray, fractions: np.ndarray, axis: int, side: str, level: float
) -> _Side:
    """The upper or lower surface of a slab: atoms at fractions of a cell (rows,
    bohr), the vacuum in the widest gap along the axis, its level in hartree."""
    from mdapy.calculators._dft import dipole as dipoles

    normal = dipoles.normal(cell, axis)
    period = dipoles.plane_distance(cell, axis)
    start, width, gap = dipoles.region(cell, fractions, axis)
    outward = 1 if side == "upper" else -1
    surface = start + 0.5 * width - outward * 0.5 * gap / period
    apart = np.asarray(fractions)[:, axis] - surface
    atom = int(np.argmin(np.abs(apart - np.round(apart))))
    along = tuple(i for i in range(3) if i != axis)
    return _Side(
        cell, axis, along, normal, outward, float(fractions[atom, axis] * period), level
    )


def _heights(core: float) -> np.ndarray:
    """The heights of a scan in Å, multiples of _STEP from _LOWEST or a larger
    core on, _PLANE always among them."""
    first = math.ceil(max(_LOWEST, min(core, _PLANE)) / _STEP - 1e-9)
    return np.arange(first, round(_HIGHEST / _STEP) + 1) * _STEP


def _fields(
    side: _Side, planes: np.ndarray, end: float
) -> tuple[list[Callable], np.ndarray | None]:
    """The potential in the vacuum for the states of each spin, from the means of
    the potential of the bands over the planes of the grid: (1, n), of two spins
    (2, n), or of spinors V, Bx, By and Bz (4, n), whose states part into those
    along and against B at the plane of the continuation, with its spinors."""
    from mdapy.calculators._dft.calculator import BOHR

    if len(planes) < 4:
        return [_profile(side, p[None], end) for p in planes], None
    flat = _Side(
        side.cell, side.axis, side.along, side.normal, side.outward, side.top, 0
    )
    field = _profile(flat, planes[1:], math.inf)(np.array([_PLANE / BOHR]))[:, 0]
    unit, turn = _turned(field)
    along = unit @ planes[1:]
    both = np.stack([planes[0] + along, planes[0] - along])
    return [_profile(side, both, end)], turn


def _profile(side: _Side, planes: np.ndarray, end: float) -> Callable:
    """U(distance) of each row of planes, the means (S, n) of potentials over
    the planes of the grid along the axis of a side: linear between the planes
    and the vacuum level beyond the distance end."""
    count = planes.shape[1]
    period = float(side.cell[side.axis] @ side.normal)

    def at(distances: np.ndarray) -> np.ndarray:
        x = (side.top + side.outward * np.asarray(distances)) / period * count
        i = np.floor(x).astype(int)
        part = x - i
        inside = (1 - part) * planes[:, i % count] + part * planes[:, (i + 1) % count]
        return np.where(np.asarray(distances) < end, inside, side.level)

    return at


def _decay(
    square: np.ndarray,
    energies: np.ndarray,
    potential: np.ndarray,
    step: float,
    kept: np.ndarray,
) -> np.ndarray:
    """ln(a(0) / a(z)) of the decaying solutions of a'' = (q^2 + 2 (U - E)) a.

    square (Q,) are the q^2, energies (B,), potential (F,) the mean of U
    in each of F steps outward, constant beyond at its last value, kept (Z,) the
    increasing indices of the ends of steps, 0 the start: (Z, B, Q)."""
    base = square[None, :] - 2.0 * energies[:, None]
    kappa = np.sqrt(np.maximum(base + 2.0 * potential[-1], 1e-8))
    total = np.zeros_like(base)
    found = np.empty((len(kept), *base.shape))
    place = len(kept) - 1
    for i in range(len(potential), -1, -1):
        while place >= 0 and kept[place] == i:
            found[place] = total
            place -= 1
        if i == 0:
            break
        x = (base + 2.0 * potential[i - 1]) * step * step
        root = np.sqrt(np.abs(x))
        up = x >= 0
        cosine = np.where(up, np.cosh(np.minimum(root, 300.0)), np.cos(root))
        sine = np.where(up, np.sinh(np.minimum(root, 300.0)), np.sin(root))
        sine = step * np.where(root > 1e-8, sine / np.maximum(root, 1e-300), 1.0)
        # the barrier constant in the step: a and -a' at its start from its end
        growth = cosine + kappa * sine
        kappa = (kappa * cosine + x / (step * step) * sine) / growth
        total = total + np.log(np.maximum(growth, 1e-300))
    return total - found


def _turned(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The unit vector of a field (3,), z for none, and the spinors up and
    down along it in columns, (2, 2) complex."""
    size = float(np.linalg.norm(field))
    unit = field / size if size > 1e-10 else np.array([0.0, 0.0, 1.0])
    half = 0.5 * math.acos(min(1.0, max(-1.0, unit[2])))
    phase = np.exp(1j * math.atan2(unit[1], unit[0]))
    c, s = math.cos(half), math.sin(half)
    return unit, np.array([[c, -s], [s * phase, c * phase]])


def _lines(
    coefficients: np.ndarray, miller: np.ndarray, side: _Side, k: np.ndarray
) -> tuple[np.ndarray, np.ndarray, Callable[[float], np.ndarray]]:
    """Of bands (B, W) of plane waves miller (W, 3) at k (fractions): the
    indices (Q, 2) of the waves along the surface, their q^2 (Q,) and the
    function that sums each over the waves across it at a distance above the
    topmost atom, (B, Q)."""
    reciprocal = 2.0 * math.pi * np.linalg.inv(side.cell).T
    order = np.lexsort(
        (miller[:, side.axis], miller[:, side.along[1]], miller[:, side.along[0]])
    )
    sorted_ = miller[order]
    flat = sorted_[:, side.along]
    first = np.flatnonzero(np.r_[True, (np.diff(flat, axis=0) != 0).any(axis=1)])
    waves = (sorted_ + k) @ reciprocal
    across = waves @ side.normal
    lateral = waves[first] - across[first, None] * side.normal
    held = coefficients[:, order]

    def at(distance: float) -> np.ndarray:
        phases = np.exp(1j * across * (side.top + side.outward * distance))
        return np.add.reduceat(held * phases, first, axis=1)

    return flat[first], (lateral**2).sum(axis=1), at


class _Vacuum:
    """Adds up the density of states above a surface."""

    def __init__(
        self,
        side: _Side,
        heights: np.ndarray,
        shape: tuple[int, int],
        means: np.ndarray,
    ):
        from mdapy.calculators._dft.calculator import BOHR

        self.__side, self.__heights, self.__shape = side, heights / BOHR, shape
        self.__plane = _PLANE / BOHR
        self.__bohr = BOHR
        # the heights up to the plane, of the plane waves themselves
        self.__direct = int((heights <= _PLANE + 1e-9).sum())
        # adds to means the densities at _COMPARED of the plane waves and of the
        # continued states
        self.__means = means

    def add(
        self,
        bands: np.ndarray,
        miller: np.ndarray,
        k: np.ndarray,
        energies: np.ndarray,
        weights: np.ndarray,
        potential: Callable[[np.ndarray], np.ndarray],
        turn: np.ndarray | None,
        out: np.ndarray,
    ) -> None:
        """Adds the density of the states bands (B, W), or of spinors (B, 2, W), of
        weights (B,) in electrons to out, (C, Z, n1, n2) of ``_densities``. Their
        potential is that of ``_profile``, of spinors along and against the field
        whose spinors turn holds in columns."""
        side, heights = self.__side, self.__heights
        spinor = bands.ndim == 3
        area = float(np.linalg.norm(np.cross(*side.cell[list(side.along)])))
        volume = area * abs(float(side.cell[side.axis] @ side.normal))
        # the steps of the continuation from the plane to the highest height
        fine = round(_STEP / _FINE)
        step = _STEP / fine / self.__bohr
        count = fine * round((_HIGHEST - _PLANE) / _STEP)
        u = potential(self.__plane + step * (np.arange(count) + 0.5))
        kept = np.round((heights[self.__direct :] - self.__plane) / step).astype(int)
        compared = int(np.argmin(np.abs(heights - _COMPARED / self.__bohr)))
        components = 2 if spinor else 1
        waves = len(np.unique(miller[:, side.along], axis=0))
        # the exponents of a state, and the boxes of each thread
        each = 16.0 * components * (
            waves * len(kept) + 2 * get_num_threads() * math.prod(self.__shape)
        )  # fmt: skip
        block = max(1, int(_MEMORY // each))
        for start in range(0, len(bands), block):
            part = slice(start, start + block)
            e, f = energies[part], weights[part] / volume
            given = bands[part].reshape(-1, bands.shape[-1])
            index, square, at = _lines(given, miller, side, k)
            at_plane = self.__spins(at(self.__plane), components)
            if turn is not None:
                at_plane = np.einsum("st,bsq->btq", turn.conj(), at_plane)
            fall = self.__falls(square, e, u, step, kept)
            there = self.__spins(at(_COMPARED / self.__bohr), components)
            self.__means += [
                np.einsum("b,bsq->", f, np.abs(a) ** 2)
                for a in (there, at_plane * np.exp(-fall[compared - self.__direct]))
            ]

            def image(
                z: int, f=f, at=at, at_plane=at_plane, fall=fall, index=index
            ) -> None:
                if z < self.__direct:
                    a = self.__spins(at(heights[z]), components)
                else:
                    a = at_plane * np.exp(-fall[z - self.__direct])
                    if turn is not None:
                        a = np.einsum("st,btq->bsq", turn, a)
                n1, n2 = self.__shape
                boxes = np.zeros((*a.shape[:2], n1, n2), dtype=complex)
                boxes[:, :, index[:, 0] % n1, index[:, 1] % n2] = a
                waves = np.fft.ifft2(boxes) * (n1 * n2)
                out[:, z] += _densities(waves, f)

            with ThreadPoolExecutor(get_num_threads()) as pool:
                list(pool.map(image, range(len(heights))))

    @staticmethod
    def __falls(
        square: np.ndarray, e: np.ndarray, u: np.ndarray, step: float, kept: np.ndarray
    ) -> np.ndarray:
        """(Z, B, components, Q) of ``_decay`` in each potential of u."""
        parts = np.array_split(square, min(get_num_threads(), len(square)))
        with ThreadPoolExecutor(len(parts)) as pool:
            return np.stack([
                np.concatenate(
                    list(pool.map(lambda q, v=v: _decay(q, e, v, step, kept), parts)),
                    axis=2,
                )
                for v in u
            ], axis=2)  # fmt: skip

    @staticmethod
    def __spins(a: np.ndarray, components: int) -> np.ndarray:
        return a.reshape(-1, components, a.shape[-1])


def _densities(waves: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(1, n1, n2) the density of states waves (B, 1, n1, n2) of weights (B,), or
    of spinors (B, 2, n1, n2) the density and the magnetization (4, n1, n2)."""
    sizes = np.einsum("b,bsij->sij", weights, np.abs(waves) ** 2)
    if waves.shape[1] == 1:
        return sizes
    cross = np.einsum("b,bij,bij->ij", weights, waves[:, 0].conj(), waves[:, 1])
    return np.stack(
        [sizes[0] + sizes[1], 2 * cross.real, 2 * cross.imag, sizes[0] - sizes[1]]
    )


def _keeping(operations: Any, axis: int, normal: np.ndarray) -> np.ndarray:
    """(R,) bool, whether each operation of a Symmetry keeps the heights above a
    surface of this normal."""
    shifts = operations.translations[:, axis]
    return (np.abs(operations.cartesian @ normal - normal).max(axis=1) < 1e-6) & (
        np.abs(shifts - np.round(shifts)) < 1e-6
    )


def _symmetric(density: np.ndarray, operations: Any, along: tuple[int, int]) -> None:
    """Makes the density (C, Z, n1, n2) of irreducible k-points symmetric in
    place, under operations that keep the heights: each component a scalar for
    C < 4, of 4 the last three an axial vector."""
    if len(operations) == 1:
        return
    vectors = len(density) == 4
    # m' = tau det(C) C m
    axial = np.transpose(operations.axial(), (0, 2, 1)) if vectors else None
    picked = np.ix_(along, along)
    keys = [r[picked].ravel() for r in operations.rotations]
    if vectors:
        keys = [np.r_[key, np.round(a.ravel(), 6) + 0.0] for key, a in zip(keys, axial)]
    # a supercell has many translations, which only pick waves: the sum over
    # them is that of each wave whole or nothing, then one operation of each kind
    _, first, kind = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    kind = kind.reshape(-1)
    n = np.array(density.shape[2:])
    index = np.stack(np.meshgrid(*[np.fft.fftfreq(m, 1 / m) for m in n], indexing="ij"))
    index = np.round(index).astype(int).reshape(2, -1)
    identity = operations.cartesian - np.eye(3)
    same = kind[int(np.argmin(np.abs(identity).max(axis=(1, 2)) + _turns(axial)))]
    shifts = operations.translations[:, list(along)]
    picks = np.exp(-2j * math.pi * (shifts[kind == same] @ index)).mean(axis=0)
    kept = np.abs(picks) > 0.5
    # the waves whose images are all on the grid: the others, of no weight
    # above a surface, are left out
    rotated = [operations.rotations[i][picked].T @ index for i in first]
    for m in rotated:
        kept &= (2 * np.abs(m) < n[:, None]).all(axis=0)
    kept = np.flatnonzero(kept)
    moved = [(m[0, kept] % n[0]) * n[1] + m[1, kept] % n[1] for m in rotated]
    phases = [np.exp(-2j * math.pi * (shifts[i] @ index[:, kept])) for i in first]

    def one(z: int) -> None:
        waves = np.fft.fft2(density[:, z]).reshape(len(density), -1)
        out = np.zeros_like(waves)
        for i, where, phase in zip(first, moved, phases):
            image = waves[:, where] * phase
            if vectors:
                image[1:] = axial[i] @ image[1:]
            out[:, kept] += image
        out = out.reshape(-1, *n) / len(first)
        density[:, z] = np.fft.ifft2(out).real

    with ThreadPoolExecutor(get_num_threads()) as pool:
        list(pool.map(one, range(density.shape[1])))


def _turns(axial: np.ndarray | None) -> np.ndarray | float:
    """How far each matrix of an axial vector is from leaving it alone."""
    return 0.0 if axial is None else np.abs(axial - np.eye(3)).max(axis=(1, 2))


def _check(means: np.ndarray) -> None:
    """Warns where the plane waves are far from the continued states."""
    if abs(means[0] - means[1]) > _APART * means[1]:
        warnings.warn(
            f"{_COMPARED:g} Å above the surface the plane waves give "
            f"{means[0] / means[1]:.2f} times the density of the states continued from "
            f"{_PLANE:g} Å: raise encut, or leave more vacuum",
            UserWarning,
            stacklevel=4,
        )
