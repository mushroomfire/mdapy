# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The atoms and moments of a spin spiral, or of a spin wave at an instant."""

import numpy as np
from numpy.typing import ArrayLike

from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._phonons import (
    _lattice_points,
    _repeating,
    _supercell,
    _supercell_matrix,
)


def spiral_supercell(
    system: System,
    q: ArrayLike,
    *,
    phase: float = 0.0,
    supercell: int | ArrayLike | None = None,
) -> System:
    """A supercell with the moments of a spin spiral: those of the cell at the
    lattice vector R are those of ``system`` turned about z, counterclockwise
    seen from +z, by 2π q · R, as those of ``DFT(spin_spiral=q)``.

    Parameters
    ----------
    system : System
        The cell at the origin, with its moments in the column ``magmoms``,
        (N, 3) float64: normal to z for a flat spiral, tilted for a cone.
    q : array_like of float64
        (3,) the wave vector in units of the reciprocal lattice vectors of
        the cell.
    phase : float64, optional
        An angle in radians by which all moments are turned about z as well.
        Default 0.
    supercell : int32 or array_like, optional
        How often to repeat the cell along its vectors, one or three integers, or
        a (3, 3) int32 matrix. Default the fewest repeats of the cell along each
        of its vectors, up to 24, that hold whole waves.

    Returns
    -------
    System
        The supercell, its atoms cell by cell in the order of ``system`` with all
        its columns.

    Raises
    ------
    InvalidParameter
        For a system without moments as vectors, a wave vector that is not three
        finite numbers, a phase that is not finite, or a supercell that does not
        hold whole waves.
    """
    if "magmoms" not in system.table.columns or system["magmoms"].shape[1:] != (3,):
        raise InvalidParameter(
            "a spin spiral turns the moments of the column magmoms, (N, 3) float64"
        )
    q = np.asarray(q, dtype=float)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise InvalidParameter("q must be three finite numbers")
    if not np.isfinite(phase):
        raise InvalidParameter(f"phase must be finite, not {phase!r}")
    matrix = _supercell_matrix(_repeating(q[None]) if supercell is None else supercell)
    waves = matrix @ q
    if np.abs(waves - np.round(waves)).max() > 1e-4:
        raise InvalidParameter("the supercell does not hold whole waves of q")
    angle = np.repeat(2 * np.pi * _lattice_points(matrix) @ q + phase, len(system))
    made = _supercell(system, matrix)
    x, y, z = made["magmoms"].astype(float).T
    c, s = np.cos(angle), np.sin(angle)
    return made.with_columns(magmoms=np.column_stack([c * x - s * y, s * x + c * y, z]))
