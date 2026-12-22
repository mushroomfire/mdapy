# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The zero-field splitting of a high spin from the magnetic dipolar interaction
of its electrons, in the Slater determinant of the orbitals of both spins:

    D_ab = C / (2 S (2S - 1)) sum_(n<m) l_n l_m int int K_ab(r - r')
           [ |n(r)|^2 |m(r')|^2 - n*(r) m(r) m*(r') n(r') ],

K_ab = (delta_ab r^2 - 3 r_a r_b) / r^5 and C = (mu_0 / 4 pi) (g mu_B)^2, over
the natural orbitals of the spin density matrix, of eigenvalues l. Of the
occupied orbitals themselves, l_n l_m is 1 for equal spins and -1 for opposite
ones; the sum depends on the spin density matrix alone, and in its natural
orbitals the many pairs of nearly the same orbital up and down drop out."""

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import units
from mdapy.core.result import Result
from mdapy.core.threads import get_num_threads
from mdapy.errors import InvalidParameter

# the g factor of the free electron (its size)
_G = 2.00231930436
# (mu_0 / 4 pi) (g mu_B)^2 / h in MHz Å^3; mu_0 / 4 pi is 1e-7 T^2 m^3 / J
_DIPOLAR = (
    1e-7
    * (_G * units.BOHR_MAGNETON * units.ELEMENTARY_CHARGE) ** 2
    / units.PLANCK_SI
    * 1e30
    / 1e6
)
# the least product of the eigenvalues of two natural orbitals that count
_LEAST = 1e-5
# how far an occupation may be from 0 or 1
_FILLED = 1e-3
# bytes of the orbitals on the grid held at a time, twice
_MEMORY = 5e8


@dataclass(frozen=True)
class ZeroFieldSplitting(Result):
    """The zero-field splitting of a high spin by the magnetic dipolar
    interaction of its electrons, of the spin Hamiltonian S · D · S.

    Attributes
    ----------
    tensor : numpy.ndarray
        (3, 3) float64 the tensor D in MHz, symmetric and of trace zero, of the
        determinant of all occupied orbitals.
    D : float64
        3/2 of the principal value of the largest size, that along z, in MHz.
    E : float64
        Half the difference of the principal values along x and y in MHz, of
        the sign of ``D`` and at most a third of its size.
    axes : numpy.ndarray
        (3, 3) float64 the principal axes x, y and z, unit vectors in rows,
        right-handed.
    unpaired : numpy.ndarray
        (3, 3) float64 the tensor in MHz of the unpaired electrons alone,
        without the spin polarization of the others.
    spin : float64
        The spin S, half the number of unpaired electrons.
    spin_squared : float64
        The expectation value of S² in the determinant; what it has above
        S (S + 1) is its contamination by higher spins.
    """

    tensor: np.ndarray
    D: float
    E: float
    axes: np.ndarray
    unpaired: np.ndarray
    spin: float
    spin_squared: float


def _occupied(fixed: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The occupied bands at Gamma of spin up and down of a self-consistent field
    (the state of DFT._fixed_density); InvalidParameter for a field that has no
    zero-field splitting here."""
    if int(fixed["spins"]) != 2:
        raise InvalidParameter(
            "the zero-field splitting takes collinear spins: DFT(magmoms=...) of "
            "numbers or DFT(total_magnetization=...), without spin_orbit"
        )
    if any(pp.ultrasoft or pp.paw is not None for pp in fixed["pseudos"]):
        raise InvalidParameter(
            "the zero-field splitting takes norm-conserving pseudopotentials: the "
            "smooth orbitals of ultrasoft and PAW ones lack the charge near the atoms"
        )
    k = np.asarray(fixed["kpoints"], dtype=float).reshape(-1, 3)
    if len(k) != 1 or np.abs(k).max() > 1e-12:
        raise InvalidParameter(
            f"the zero-field splitting takes Γ alone, not {len(k)} k-points: "
            "DFT(kpoints=(1, 1, 1))"
        )
    held = np.asarray(fixed["occupations"], dtype=float)[:, 0]
    if np.abs(held - np.round(held)).max() > _FILLED:
        raise InvalidParameter(
            "the zero-field splitting takes bands that are full or empty: use "
            'smearing="fixed" with total_magnetization, or a smaller sigma'
        )
    up, down = (np.flatnonzero(h > 0.5) for h in held)
    if abs(len(up) - len(down)) < 2:
        raise InvalidParameter(
            f"{len(up)} electrons of spin up and {len(down)} down: a spin below 1 has "
            "no zero-field splitting"
        )
    return up, down


def _principal(tensor: np.ndarray) -> tuple[float, float, np.ndarray]:
    """D, E and the principal axes in rows of a symmetric tensor of trace
    zero, |D_z| >= |D_y| >= |D_x|."""
    values, vectors = np.linalg.eigh(tensor)
    order = np.argsort(np.abs(values), kind="stable")
    x, y, z = values[order]
    axes = vectors.T[order]
    if np.linalg.det(axes) < 0:
        axes[0] *= -1
    return float(1.5 * z), float(0.5 * (x - y)), axes


def _natural(up: np.ndarray, down: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The natural orbitals of the spin density matrix of orthonormal orbitals
    up (U, G) and down (D, G), U >= D, their eigenvalues, first the U - D
    unpaired ones of eigenvalue 1, then those of each pair of an orbital up
    and one down at an angle, +- its sine; and the sum of the squares of
    the sines."""
    count = len(down)
    left, _, right = np.linalg.svd(up.conj() @ down.T)
    # the pairs, up[k] and down[k] of a real positive overlap, the others zero
    up = left.T @ up
    down = right.conj() @ down
    # up = c first + t second, down = c first - t second
    second = 0.5 * (up[:count] - down)
    t = np.linalg.norm(second, axis=1)
    first = 0.5 * (up[:count] + down)
    c = np.linalg.norm(first, axis=1)
    sines = 2 * c * t
    kept = sines >= _LEAST
    first = first[kept] / c[kept, None]
    second = second[kept] / t[kept, None]
    orbitals = np.concatenate(
        [up[count:], (first + second) / math.sqrt(2), (first - second) / math.sqrt(2)]
    )
    values = np.concatenate([np.ones(len(up) - count), sines[kept], -sines[kept]])
    return orbitals, values, float(np.square(sines).sum())


def _good_size(least: int) -> int:
    """The least product of powers of 2, 3 and 5 from a number on."""
    n = least
    while True:
        rest = n
        for p in (2, 3, 5):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return n
        n += 1


def _kernel(shape: tuple[int, ...], cell: np.ndarray, periodic: bool) -> np.ndarray:
    """The Fourier transform of K_ab on the grid, (6, points), of xx, yy, zz,
    yz, xz, xy: 4 pi (G_a G_b / G^2 - delta_ab / 3) times that of the cut at
    half the least thickness of the cell R, 1 - 3 j_1(G R) / (G R), which
    leaves an electron its neighbours within R and none of their images. With
    periodic the sum over all images, without the term of G = 0."""
    reciprocal = 2 * math.pi * np.linalg.inv(cell).T
    counts = np.meshgrid(*[np.fft.fftfreq(n, 1 / n) for n in shape], indexing="ij")
    g = np.tensordot(reciprocal.T, np.stack(counts), 1).reshape(3, -1)
    square = np.square(g).sum(axis=0)
    square[0] = 1.0
    scale = 4 * math.pi / square
    if not periodic:
        x = np.sqrt(square) * math.pi / np.linalg.norm(reciprocal, axis=1).max()
        scale *= 1 - 3 * (np.sin(x) - x * np.cos(x)) / x**3
    scale[0] = 0.0
    third = square / 3
    return scale * np.stack([g[0] ** 2 - third, g[1] ** 2 - third, g[2] ** 2 - third,
                             g[1] * g[2], g[0] * g[2], g[0] * g[1]])  # fmt: skip


def _pair_weights(
    orbitals: np.ndarray, values: np.ndarray, miller: np.ndarray, shape: tuple[int, ...]
) -> np.ndarray:
    """sum_(n<m) l_n l_m (Re n_n* n_m - |rho_nm|^2) at each G on the grid, n_n(G)
    the transform of |n(r)|^2 and rho_nm(G) that of n*(r) m(r); of the second,
    the pairs of |l_n l_m| >= _LEAST."""
    # the largest eigenvalues first: most blocks then have no pair that counts
    order = np.argsort(-np.abs(values), kind="stable")
    orbitals, values = orbitals[order], values[order]
    points = math.prod(shape)
    index = tuple(np.mod(miller, shape).T)
    size = max(1, int(_MEMORY // (16 * points)))
    blocks = [range(i, min(i + size, len(values))) for i in range(0, len(values), size)]
    threads = get_num_threads()
    total = np.zeros(shape)
    density = np.zeros(shape)

    def boxes(block: range) -> np.ndarray:
        """The orbitals on the grid, so that the transform of a product of two
        is the integral of it over the cell."""
        out = np.zeros((len(block), *shape), dtype=complex)
        out[(slice(None), *index)] = orbitals[block.start : block.stop]

        def fill(box: np.ndarray) -> None:
            box[...] = np.fft.ifftn(box) * math.sqrt(points)

        list(pool.map(fill, out))
        return out

    def transformed(jobs: list) -> np.ndarray:
        """The sum of w |transform of a* b|^2 over jobs (a, b, w)."""
        out = np.zeros(shape)
        for a, b, weight in jobs:
            product = np.fft.fftn(a.conj() * b)
            out += weight * (product.real**2 + product.imag**2)
        return out

    with ThreadPoolExecutor(threads) as pool:
        for i, block in enumerate(blocks):
            first = boxes(block)
            density += np.tensordot(
                values[block.start : block.stop], np.abs(first) ** 2, 1
            )
            for other in blocks[i:]:
                if (
                    other is not block
                    and abs(values[block.start] * values[other.start]) < _LEAST
                ):
                    break
                second = first if other is block else boxes(other)
                # n = m takes from the direct part what an orbital has with itself
                jobs = [
                    (
                        first[n - block.start],
                        second[m - other.start],
                        (0.5 if n == m else 1.0) * values[n] * values[m],
                    )
                    for n, m in itertools.product(block, other)
                    if n == m or (n < m and abs(values[n] * values[m]) >= _LEAST)
                ]
                for part in pool.map(
                    transformed, [jobs[t::threads] for t in range(threads)]
                ):
                    total -= part
    return total + 0.5 * np.abs(np.fft.fftn(density)) ** 2


def _spin_spin(
    up: np.ndarray,
    down: np.ndarray,
    miller: np.ndarray,
    cell: np.ndarray,
    *,
    periodic: bool = False,
) -> ZeroFieldSplitting:
    """The zero-field splitting of a determinant at Gamma.

    Parameters
    ----------
    up, down : numpy.ndarray
        (U, G) and (D, G) complex128 the coefficients of the plane waves of
        the occupied orbitals of each spin, orthonormal, their numbers
        apart by 2 or more.
    miller : numpy.ndarray
        (G, 3) int32 the plane waves, in reciprocal lattice vectors.
    cell : numpy.ndarray
        (3, 3) float64 the lattice vectors in rows in Å.
    periodic : bool, optional
        Whether each electron meets the images of the others too (the sum over
        the lattice without its term of G = 0), as other programs have it.
        Default False: the electrons within half the thickness of the cell.
    """
    if len(up) < len(down):
        up, down = down, up
    unpaired = len(up) - len(down)
    spin = 0.5 * unpaired
    orbitals, values, contamination = _natural(up, down)
    # products of two orbitals reach twice as far as an orbital
    shape = tuple(_good_size(4 * int(n) + 1) for n in np.abs(miller).max(axis=0))
    kernel = _kernel(shape, cell, periodic)
    scale = _DIPOLAR / (2 * spin * (2 * spin - 1)) / abs(np.linalg.det(cell))

    def tensor(weights: np.ndarray) -> np.ndarray:
        xx, yy, zz, yz, xz, xy = scale * kernel @ weights.reshape(-1)
        return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])

    alone = _pair_weights(orbitals[:unpaired], values[:unpaired], miller, shape)
    total = tensor(_pair_weights(orbitals, values, miller, shape))
    d, e, axes = _principal(total)
    return ZeroFieldSplitting(
        tensor=total,
        D=d,
        E=e,
        axes=axes,
        unpaired=tensor(alone),
        spin=spin,
        spin_squared=spin * (spin + 1) + contamination,
    )
