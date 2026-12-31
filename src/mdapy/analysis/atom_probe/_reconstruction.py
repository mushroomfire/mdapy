# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The volume that the hits on the detector came from, and the loss and noise of
an instrument on a known structure."""

import math
from collections.abc import Mapping

import numpy as np

from mdapy.analysis.atom_probe._checks import number, per_atom
from mdapy.analysis.atom_probe._hits import DetectorHits
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter

_FORMS = ("wide", "small-angle")


def reconstruct(
    hits: DetectorHits,
    *,
    atomic_volume: float | Mapping[str, float],
    compression: float,
    radius: float | None = None,
    shank_angle: float | None = None,
    field_factor: float | None = None,
    evaporation_field: float | None = None,
    efficiency: float = 1.0,
    half_angle: float | None = None,
    form: str = "wide",
) -> System:
    """The places of the detected ions in the sample, by projection from a point
    behind the center of a spherical cap that moves down as the ions leave.

    Give the radius of the cap with ``radius``, with ``radius`` at the first ion
    and ``shank_angle``, or with ``field_factor`` and ``evaporation_field`` from
    the voltages of the hits.

    Parameters
    ----------
    hits : DetectorHits
        The ions in the order in which they left. Those not detected are left
        out.
    atomic_volume : float64 or dict
        The volume of an atom in the sample in Å³, one or a value for each
        element.
    compression : float64
        The image compression factor, from 1, a projection from the center of
        the cap, to 2, one from the opposite side of its sphere.
    radius : float64, optional
        The radius of the cap in Å.
    shank_angle : float64, optional
        The angle between the axis and the side of the tip in degrees, from 0 to
        below 45, by which the radius grows with the depth.
    field_factor : float64, optional
        The factor k in the field V / (k R) of a cap of the radius R at the
        voltage V.
    evaporation_field : float64, optional
        The field in V/Å at which the ions leave.
    efficiency : float64, optional
        The part of the ions that the detector records, those outside its edge
        not counted. Default 1.
    half_angle : float64, optional
        The angle between the axis and the direction of an ion at the edge of
        the detector, a circle, in degrees. Default that of the outermost ion.
    form : str, optional
        "wide" for the projection at any angle, "small-angle" for places across
        the axis that are in proportion to those on the detector. Default
        "wide".

    Returns
    -------
    System
        The atoms in Å in the order of the ions, the first cap with its apex at
        the origin and the sample below it, in a box that is not periodic, with
        the columns ``element``, ``voltage`` and ``atom`` as far as the hits
        have them.

    Raises
    ------
    InvalidParameter
        Without detected ions, for no or more than one way to the radius, a
        compression outside 1 to 2, ions outside ``half_angle``, an edge of the
        detector that no place on the cap reaches, and numbers out of range.
    """
    seen = np.flatnonzero(hits.detected)
    if not len(seen):
        raise InvalidParameter("no ion was detected")
    elements = None if hits.element is None else hits.element[seen]
    volume = per_atom(atomic_volume, elements, len(seen), "atomic_volume")
    compression = number(compression, "compression", least=1, most=2)
    efficiency = number(efficiency, "efficiency", above=0, most=1)
    if form not in _FORMS:
        raise InvalidParameter(f"form is one of {', '.join(_FORMS)}, not {form!r}")
    by_field = field_factor is not None or evaporation_field is not None
    if by_field == (radius is not None) or (by_field and shank_angle is not None):
        raise InvalidParameter(
            "give radius, or radius with shank_angle, or field_factor with "
            "evaporation_field"
        )

    # tangents: of the direction, and of the edge of the detector
    x, y = hits.x[seen] / hits.flight_length, hits.y[seen] / hits.flight_length
    off = np.hypot(x, y)
    if half_angle is None:
        edge = float(off.max())
        if edge == 0:
            raise InvalidParameter("give half_angle: all ions are on the axis")
    else:
        edge = math.tan(
            math.radians(number(half_angle, "half_angle", above=0, below=90))
        )
        if off.max() > edge * (1 + 1e-9):
            raise InvalidParameter(
                f"{int((off > edge).sum())} ions are outside half_angle: leave them out "
                "with hits[mask]"
            )

    def on_cap(tangent: np.ndarray) -> np.ndarray:
        """The sine of the angle on the cap that is seen in a direction."""
        if form == "small-angle":
            return compression * tangent
        seen_at = np.arctan(tangent)
        return np.sin(seen_at + np.arcsin((compression - 1) * np.sin(seen_at)))

    if form == "small-angle" and compression * edge >= 1:
        raise InvalidParameter(
            "the edge of the detector is beyond the cap in the small-angle form: use "
            "the wide form or fewer ions"
        )
    if form == "wide":
        at_edge = math.atan(edge)
        if at_edge + math.asin((compression - 1) * math.sin(at_edge)) >= 0.5 * math.pi:
            raise InvalidParameter(
                "the edge of the detector is seen beyond the side of the cap: use a "
                "smaller half_angle or fewer ions"
            )
    sine = on_cap(off)
    rim = float(on_cap(np.array(edge)))
    # over the square of the radius: the area of the cap across the axis, and what
    # its surface is larger
    across = math.pi * rim**2
    more = 2 * math.pi * (1 - math.sqrt(1 - rim**2)) - across
    if by_field:
        if field_factor is None or evaporation_field is None:
            raise InvalidParameter("field_factor and evaporation_field go together")
        if hits.voltage is None:
            raise InvalidParameter(
                "the radius from a field needs the voltages of the hits"
            )
        factor = number(field_factor, "field_factor", above=0)
        field = number(evaporation_field, "evaporation_field", above=0)
        r = 1000.0 * hits.voltage[seen] / (factor * field)
        depth = np.cumsum(
            volume / (efficiency * across * r**2)
            + more / across * np.diff(r, prepend=r[:1])
        )
    else:
        start = number(radius, "radius", above=0)
        swept = np.cumsum(volume) / efficiency
        growth = 0.0
        if shank_angle is not None:
            slant = math.sin(
                math.radians(number(shank_angle, "shank_angle", least=0, below=45))
            )
            growth = slant / (1 - slant)
        if growth == 0:
            r = np.full(len(seen), start)
            depth = swept / (across * start**2)
        else:
            area = across - growth * more
            if area <= 0:
                raise InvalidParameter(
                    "the cap grows faster than it moves down over this field of view: "
                    "use a smaller shank_angle or half_angle"
                )
            r = np.cbrt(start**3 + 3 * growth * swept / area)
            depth = (r - start) / growth
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(off > 0, r * sine / off, 0.0)
    below = r * sine**2 / (1 + np.sqrt(1 - sine**2))
    places = np.stack([scale * x, scale * y, -depth - below], axis=1)
    columns = {
        name: value[seen]
        for name in ("voltage", "atom")
        if (value := getattr(hits, name)) is not None
    }
    system = System(positions=places, elements=elements, box=Box.enclosing(places))
    return system.with_columns(**columns) if columns else system


def degrade(
    system: System,
    *,
    efficiency: float = 1.0,
    lateral: float = 0.0,
    depth: float = 0.0,
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
    seed: int = 0,
) -> System:
    """A structure as an atom probe would give it back at best: some atoms are
    missing, the others are displaced at random.

    Parameters
    ----------
    system : System
        The atoms.
    efficiency : float64, optional
        The probability with which an atom is kept. Default 1.
    lateral : float64, optional
        The standard deviation of the displacements along each of two axes
        across ``direction`` in Å. Default 0.
    depth : float64, optional
        The standard deviation of the displacements along ``direction`` in Å.
        Default 0.
    direction : tuple of float64, optional
        The axis of the tip in the system. Default z.
    seed : int64, optional
        The seed of the random numbers. Default 0.

    Returns
    -------
    System
        The atoms that are left, with their columns but ``image``, and the column
        ``atom``, int64 the index in ``system``, in the same box, back inside it along
        periodic directions.

    Raises
    ------
    InvalidParameter
        For an efficiency outside 0 to 1, a negative deviation or a direction
        that is none.
    """
    efficiency = number(efficiency, "efficiency", above=0, most=1)
    lateral = number(lateral, "lateral", least=0)
    depth = number(depth, "depth", least=0)
    axis = np.asarray(direction, dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not axis.any():
        raise InvalidParameter("direction must be three finite numbers, not all zero")
    axis = axis / np.linalg.norm(axis)
    rng = np.random.default_rng(seed)
    kept = np.flatnonzero(rng.random(len(system)) < efficiency)
    # lateral noise along all three axes, with its part along the axis replaced
    noise = lateral * rng.standard_normal((len(kept), 3))
    along = depth * rng.standard_normal(len(kept))
    noise += np.outer(along - noise @ axis, axis)
    places = system["positions"][kept] + noise
    box = system.box
    if box.pbc.any() and len(kept):
        fractional = box.to_fractional(places)
        places -= (np.floor(fractional) * box.pbc) @ np.asarray(box.matrix)
    left = system.gather(kept)
    if "image" in left.table.columns:
        left = left.drop("image")
    return left.with_columns(positions=places, atom=kept)
