# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dipole correction of a slab (Bengtsson), as Quantum ESPRESSO's
dipfield: a sawtooth potential along one cell vector cancels the field of the
dipoles of the periodic images in the vacuum, its jump in the middle of the
vacuum. The GPU adds it to the potential of each density; here are its
region, the sum over the ions, their forces, its strain derivative and the
sawtooth on a grid, in hartree atomic units."""

import math

import numpy as np

# the part of the cell where the sawtooth falls back, as Quantum ESPRESSO's
# eopreg, at most a third of the vacuum
WIDTH = 0.1


def saw(x, start: float, width: float) -> np.ndarray:
    """Quantum ESPRESSO's saw of fractions x: rising with slope 1 from
    -(1 - width)/2 to (1 - width)/2 but in [start, start + width) of the
    period 1, where it falls back."""
    y = np.mod(np.asarray(x, dtype=float) - start, 1.0)
    return np.where(
        y <= width,
        (0.5 - y / width) * (1.0 - width),
        (-0.5 + (y - width) / (1.0 - width)) * (1.0 - width),
    )


def plane_distance(cell: np.ndarray, axis: int) -> float:
    """The distance between the lattice planes of the two other cell vectors
    (rows of cell)."""
    b = np.linalg.inv(np.asarray(cell, dtype=float)).T[axis]
    return float(1.0 / np.linalg.norm(b))


def region(
    cell: np.ndarray, fractions: np.ndarray, axis: int
) -> tuple[float, float, float]:
    """(start, width, gap) of the jump of the sawtooth: in the middle of the
    widest gap between the atoms along the axis (fractions of the cell),
    WIDTH of the cell or a third of the gap when that is less; gap is the
    width of that gap across the lattice planes, in the units of cell."""
    x = np.sort(np.mod(np.asarray(fractions, dtype=float)[:, axis], 1.0))
    gaps = np.diff(np.append(x, x[0] + 1.0))
    i = int(np.argmax(gaps))
    gap = float(gaps[i])
    width = min(WIDTH, gap / 3.0)
    start = float(np.mod(x[i] + 0.5 * (gap - width), 1.0))
    return start, width, gap * plane_distance(cell, axis)


def ions(fractions, charges, axis: int, start: float, width: float) -> float:
    """sum_I Z_I saw(x_I)."""
    x = np.asarray(fractions, dtype=float)[:, axis]
    return float(np.dot(np.asarray(charges, dtype=float), saw(x, start, width)))


def normal(cell: np.ndarray, axis: int) -> np.ndarray:
    """The unit normal of the lattice planes of the two other cell vectors,
    toward the axis vector."""
    b = np.linalg.inv(np.asarray(cell, dtype=float)).T[axis]
    return b / np.linalg.norm(b)


def forces(cell, charges, axis: int, field: float) -> np.ndarray:
    """(N, 3) the force of the field on the ions, -Z E along the normal."""
    return -field * np.outer(np.asarray(charges, dtype=float), normal(cell, axis))


def strain_derivative(cell, axis: int, field: float) -> np.ndarray:
    """(3, 3) dE_dip/d epsilon at fixed fractions of the charges: E_dip (2 n
    n - 1), E_dip = Omega E^2 / (8 pi), the dipole per area fixed and the
    distance of the planes over their area changing with the strain."""
    volume = abs(float(np.linalg.det(np.asarray(cell, dtype=float))))
    energy = volume * field * field / (8.0 * math.pi)
    n = normal(cell, axis)
    return energy * (2.0 * np.outer(n, n) - np.eye(3))


def potential(cell, grid, axis: int, start: float, width: float, field: float):
    """(n1, n2, n3) V_dip = -E d saw(x) on the grid."""
    along = np.arange(grid[axis]) / grid[axis]
    line = -field * plane_distance(cell, axis) * saw(along, start, width)
    shape = [1, 1, 1]
    shape[axis] = grid[axis]
    return np.broadcast_to(line.reshape(shape), tuple(grid)).copy()


def field_of(density, cell, axis: int, start: float, width: float, ions_sum: float):
    """E = 4 pi p / Omega of a density (n1, n2, n3) of all electrons, per
    bohr^3, p = (ions_sum - int rho saw) d."""
    rho = np.asarray(density, dtype=float)
    volume = abs(float(np.linalg.det(np.asarray(cell, dtype=float))))
    along = saw(np.arange(rho.shape[axis]) / rho.shape[axis], start, width)
    profile = rho.sum(axis=tuple(a for a in range(3) if a != axis))
    electrons = float(np.dot(profile, along)) * volume / rho.size
    p = (ions_sum - electrons) * plane_distance(cell, axis)
    return 4.0 * math.pi * p / volume
