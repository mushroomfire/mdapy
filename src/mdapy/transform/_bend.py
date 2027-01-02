# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Bending and twisting a system, without relaxing it."""

from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.transform._affine import VECTORS

_AXES = {"x": 0, "y": 1, "z": 2, 0: 0, 1: 1, 2: 2}


def _direction(name: str, value: int | str) -> int:
    if not isinstance(value, (int, str, np.integer)) or value not in _AXES:
        raise InvalidParameter(f"{name} must be x, y, z or 0, 1, 2, not {value!r}")
    return _AXES[value]


def _degrees(angle: float) -> float:
    value = np.asarray(angle)
    if value.ndim or value.dtype.kind not in "iuf" or not np.isfinite(value):
        raise InvalidParameter(f"angle must be a finite number, not {angle!r}")
    return float(value)


def _straight(box: Box, directions: Sequence[int]) -> None:
    """Refuse a box whose vectors of these directions are not along x, y, z."""
    matrix = box.matrix
    slack = 1e-8 * np.abs(matrix).max()
    for k in directions:
        off = np.delete(np.arange(3), k)
        if max(np.abs(matrix[k, off]).max(), np.abs(matrix[off, k]).max()) > slack:
            raise InvalidParameter(
                f"the box vector of {'xyz'[k]} must lie along {'xyz'[k]} and the "
                "others normal to it; see mdapy.transform.orthogonal_cell"
            )


def _turned(system: System, names: Sequence[str], rotations: np.ndarray) -> dict:
    """The columns of vectors of the system, each atom's turned by its own
    (3, 3) rotation."""
    columns = {}
    table = system.table
    for name in names:
        if name not in table.columns:
            continue
        dtype = table.schema[name]
        if not (isinstance(dtype, pl.Array) and dtype.shape == (3,)):
            raise InvalidParameter(
                f"column {name!r} is not a vector of three numbers but {dtype}"
            )
        values = np.array(system[name], dtype=float)
        columns[name] = np.einsum("nij,nj->ni", rotations, values)
    return columns


def _rotations(i: int, j: int, angles: np.ndarray) -> np.ndarray:
    """(N, 3, 3) rotations that turn the axis i toward the axis j."""
    r = np.tile(np.eye(3), (len(angles), 1, 1))
    r[:, i, i] = r[:, j, j] = np.cos(angles)
    r[:, j, i] = np.sin(angles)
    r[:, i, j] = -r[:, j, i]
    return r


def _no_images(system: System, columns: dict, directions: Sequence[int]) -> None:
    """Set the image flags of the directions that are no longer periodic to 0."""
    if "image" in system.table.columns:
        image = system["image"].copy()
        image[:, list(directions)] = 0
        columns["image"] = image


def bend(
    system: System,
    angle: float,
    *,
    along: int | str = "x",
    axis: int | str = "y",
    neutral: float | None = None,
    vacuum: float = 10.0,
    vectors: Sequence[str] = VECTORS,
) -> System:
    """The system bent into an arc of a cylinder, such as a sheet rolled into
    a tube, without relaxation.

    The box length along ``along`` becomes an arc of the angle ``angle`` on
    the neutral plane. Distances along the arc on that plane are kept, and
    those at a height h above it are stretched by 1 - h/R, R being the radius
    of curvature, the length divided by the angle.

    Parameters
    ----------
    system : System
        The atoms, in a box with vectors along x, y and z.
    angle : float64
        Angle of the arc in degrees, from -360 to 360. A positive angle bends
        the ends toward the positive thickness direction, the third one
        besides along and axis.
    along : int32 or str, optional
        The direction that is bent, x, y, z or 0, 1, 2. Default x.
    axis : int32 or str, optional
        The direction of the axis of the cylinder, another one than along.
        Default y.
    neutral : float64, optional
        The neutral plane, as a coordinate in Å along the thickness
        direction. Default midway between the lowest and highest atom.
    vacuum : float64, optional
        The new box is this much wider than the atoms along along and the
        thickness direction, in Å. Default 10.
    vectors : sequence of str, optional
        The columns of vectors, of three components, that turn with the atoms,
        where the system has them. Default ``velocities``, ``forces`` and
        ``displacement``.

    Returns
    -------
    System
        The bent atoms in a new box, periodic only along axis where the
        system was. The other columns, the topology and the info are kept,
        image flags along the two bent directions set to 0. For an angle of
        0, the system itself.

    Raises
    ------
    InvalidParameter
        If the angle is not a finite number within 360 degrees, along and
        axis are not two different directions, the box vectors are not along
        x, y and z, an atom lies at or beyond the center of curvature, atoms
        would meet at a full circle without periodicity, or vacuum is not
        positive.
    """
    turn = _degrees(angle)
    if abs(turn) > 360:
        raise InvalidParameter(f"angle must be from -360 to 360, not {angle!r}")
    s, a = _direction("along", along), _direction("axis", axis)
    if s == a:
        raise InvalidParameter("axis must be another direction than along")
    d = 3 - s - a
    if not (vacuum > 0 and np.isfinite(vacuum)):
        raise InvalidParameter(f"vacuum must be positive, not {vacuum!r}")
    box = system.box
    _straight(box, range(3))
    if not len(system):
        raise InvalidParameter("the system has no atoms")
    if turn == 0:
        return system
    positions = np.array(system["positions"], dtype=float)
    length = abs(box.matrix[s, s])
    low = box.origin[s] + min(box.matrix[s, s], 0.0)
    x = positions[:, s]
    if box.pbc[s]:  # each atom in the box, one a rounding error below its end too
        x = x - np.floor((x - low) / length + 1e-9) * length
    elif np.ptp(x) * abs(turn) >= 360 * length * (1 - 1e-9):
        raise InvalidParameter(
            "the ends of the atoms would meet; bend a periodic system into a "
            "full circle, or take an angle below 360"
        )
    height = positions[:, d]
    h0 = (height.min() + height.max()) / 2 if neutral is None else float(neutral)
    radius = length / np.radians(turn)  # signed
    inner = 1 - (height - h0) / radius
    if not np.all(inner > 0):
        raise InvalidParameter(
            f"the radius of curvature, {abs(radius):.4g} Å, must be larger than the "
            "distance of every atom from the neutral plane toward the center"
        )
    middle = low + length / 2
    phi = (x - middle) / radius
    r = radius * inner
    positions[:, s] = middle + r * np.sin(phi)
    positions[:, d] = h0 + radius - r * np.cos(phi)
    columns = {"positions": positions}
    columns.update(_turned(system, vectors, _rotations(s, d, phi)))
    _no_images(system, columns, (s, d))
    matrix = np.diag(np.diag(box.matrix))
    origin = box.origin.copy()
    for k in (s, d):
        bottom, top = positions[:, k].min(), positions[:, k].max()
        matrix[k, k] = top - bottom + vacuum
        origin[k] = bottom - vacuum / 2
    pbc = np.zeros(3, dtype=bool)
    pbc[a] = box.pbc[a]
    return system.with_columns(**columns).with_box(Box(matrix, origin=origin, pbc=pbc))


def twist(
    system: System,
    angle: float,
    *,
    axis: int | str = "z",
    center: ArrayLike | None = None,
    vectors: Sequence[str] = VECTORS,
) -> System:
    """The system twisted about an axis, each cross-section turned by an angle
    proportional to its height, without relaxation.

    An atom at the height z above the bottom of the box turns by
    ``angle * z / L``, L being the box length along the axis, counterclockwise
    seen from the end of the axis. The shear strain at a distance r from the
    axis is the angle in radians times r / L.

    Parameters
    ----------
    system : System
        The atoms, in a box whose vector along the axis is normal to the
        other two.
    angle : float64
        Total angle over the box length, in degrees; may exceed 360.
    axis : int32 or str, optional
        The axis, x, y, z or 0, 1, 2. Default z.
    center : array_like, optional
        (3,) float64 point in Å that the axis goes through; its component
        along the axis does not matter. Default the mean position of the
        atoms.
    vectors : sequence of str, optional
        The columns of vectors, of three components, that turn with the atoms,
        where the system has them. Default ``velocities``, ``forces`` and
        ``displacement``.

    Returns
    -------
    System
        The twisted atoms; the box vectors are kept. For an angle other than
        0, the box is no longer periodic across the axis, and stays periodic
        along it only if the angle is a multiple of 360. Then, and for 0,
        the atoms are not wrapped; else those along a periodic axis are
        wrapped first. The other columns, the topology and the info are kept,
        image flags along directions no longer periodic set to 0.

    Raises
    ------
    InvalidParameter
        If the angle is not a finite number, the axis is not x, y or z, the
        box vector along it is not normal to the others, or center is not 3
        finite numbers.
    """
    turn = _degrees(angle)
    k = _direction("axis", axis)
    box = system.box
    _straight(box, (k,))
    if center is None:
        if not len(system):
            raise InvalidParameter("the system has no atoms")
        point = np.array(system["positions"], dtype=float).mean(axis=0)
    else:
        point = np.asarray(center, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise InvalidParameter(f"center must be 3 finite numbers, not {center!r}")
    if turn == 0:
        return system
    positions = np.array(system["positions"], dtype=float)
    length = abs(box.matrix[k, k])
    low = box.origin[k] + min(box.matrix[k, k], 0.0)
    whole = abs(turn / 360 - round(turn / 360)) < 1e-12
    pbc = np.zeros(3, dtype=bool)
    pbc[k] = box.pbc[k] and whole
    height = positions[:, k]
    if box.pbc[k] and not whole:
        height = height - np.floor((height - low) / length + 1e-9) * length
        positions[:, k] = height
    i, j = (k + 1) % 3, (k + 2) % 3
    rotations = _rotations(i, j, np.radians(turn) * (height - low) / length)
    relative = positions - point
    relative[:, k] = 0.0
    turned = np.einsum("nij,nj->ni", rotations, relative)
    positions[:, i] = point[i] + turned[:, i]
    positions[:, j] = point[j] + turned[:, j]
    columns = {"positions": positions}
    columns.update(_turned(system, vectors, rotations))
    _no_images(system, columns, np.flatnonzero(~pbc))
    return system.with_columns(**columns).with_box(
        Box(box.matrix, origin=box.origin, pbc=pbc)
    )
