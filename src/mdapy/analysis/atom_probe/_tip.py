# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The tip of an atom probe, cut out of a crystal."""

import math

import numpy as np

from mdapy.analysis.atom_probe._checks import number
from mdapy.analysis.microscopy._specimen import specimen
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.transform import replicate

# across the tip, of the box that is repeated
_COPIES = 6


def cut_tip(
    system: System,
    direction: tuple[float, float, float],
    radius: float,
    length: float,
    *,
    shank_angle: float = 0.0,
    center: tuple[float, float, float] | None = None,
) -> System:
    """A tip for an atom probe: a hemisphere on a cone, cut out of a system and
    turned so that a direction of it points along z, to the detector.

    Parameters
    ----------
    system : System
        The atoms. A periodic system is repeated as far as the tip reaches.
    direction : tuple of float64
        The Cartesian direction of the system that becomes the axis z of the
        tip.
    radius : float64
        The radius of the hemisphere in Å.
    length : float64
        The length of the tip in Å with the hemisphere, at least ``radius``.
    shank_angle : float64, optional
        The angle between the axis and the side of the cone in degrees, from 0
        to below 45. Default 0, a cylinder.
    center : tuple of float64, optional
        The point of the system in Å that becomes the center of the hemisphere.
        Default the center of the box.

    Returns
    -------
    System
        The atoms of the tip with their columns, in a box that is not periodic.
        The apex is at the origin and the tip below it. The x axis is the first
        box vector of the system that is not along ``direction``, made
        perpendicular to it. Vectors of atoms, such as velocities, are not
        turned. The entry ``shank_angle`` of ``info`` holds that angle.

    Raises
    ------
    InvalidParameter
        For a direction that is none, a radius that is not positive, a length
        below the radius, an angle out of range, or a tip without atoms.
    """
    radius = number(radius, "radius", above=0)
    length = number(length, "length", least=radius)
    angle = number(shank_angle, "shank_angle", least=0, below=45)
    slope = math.tan(math.radians(angle))
    half = radius + (length - radius) * slope + 1.0
    if center is None:
        middle = system.box.origin + 0.5 * np.asarray(system.box.matrix).sum(axis=0)
    else:
        middle = np.asarray(center, dtype=np.float64)
        if middle.shape != (3,) or not np.isfinite(middle).all():
            raise InvalidParameter(f"center must be a point, not {center!r}")
    axis = np.asarray(direction, dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not axis.any():
        raise InvalidParameter("direction must be three finite numbers, not all zero")
    # the middle of the block on the axis, the center of the hemisphere radius below
    # its top; a little higher for the atoms at the apex
    lift = 0.5
    up = radius + lift - 0.5 * (length + lift)
    # copies of a small box first, as specimen goes over them one by one
    size = max(2 * half, length + lift) / _COPIES
    counts = np.ceil(size / system.box.thickness).astype(int)
    system = replicate(system, np.where(system.box.pbc, np.maximum(counts, 1), 1))
    block = specimen(
        system,
        tuple(axis),
        (2 * half, 2 * half, length + lift),
        center=tuple(middle + up * axis / np.linalg.norm(axis)),
    )
    places = block["positions"] - (half, half, length)
    z, across = places[:, 2], np.hypot(places[:, 0], places[:, 1])
    below = z < -radius
    side = np.where(
        below,
        across <= radius - (z + radius) * slope + 1e-6,
        np.hypot(across, z + radius) <= radius + 1e-6,
    )
    chosen = np.flatnonzero(side & (z >= -length - 1e-6))
    if not len(chosen):
        raise InvalidParameter("the tip holds no atoms")
    places = places[chosen]
    return System(
        table=block.gather(chosen).table,
        box=Box.enclosing(places),
        info={"shank_angle": angle},
    ).with_columns(positions=places)
