# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The sample before the beam: its orientation, its planes of atoms and the
grids of the electron wave."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy.build._crystal import _directions
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter, MissingProperty

# how far two directions may be from parallel or perpendicular
_STRAIGHT = 1e-6


def _unit(direction: Any, name: str) -> np.ndarray:
    """A direction as a unit vector."""
    axis = np.asarray(direction, dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not axis.any():
        raise InvalidParameter(f"{name} must be three finite numbers, not all zero")
    return axis / np.linalg.norm(axis)


def _across(vectors: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """The axes x and y of an image as ``ElectronDiffraction`` has them: the
    first of the vectors not along the zone axis, made perpendicular to it, and
    the zone axis crossed with it."""
    for v in vectors:
        u = v - (v @ zone) * zone
        if np.linalg.norm(u) > _STRAIGHT * np.linalg.norm(v):
            break
    u = u / np.linalg.norm(u)
    return np.array([u, np.cross(zone, u)])


def _turn(matrix: np.ndarray, orientation: Any) -> np.ndarray:
    """(3, 3) the rotation of the crystal from its cell into the sample."""
    if orientation is None:
        return np.eye(3)
    vectors = _directions(orientation, True) @ matrix
    # the first along x and the second in the xy plane, as build_crystal has them
    x = vectors[0] / np.linalg.norm(vectors[0])
    y = vectors[1] - (vectors[1] @ x) * x
    if not np.linalg.norm(y) > 1e-6 * np.linalg.norm(vectors[1]):
        raise InvalidParameter("the directions of orientation must differ")
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    if not vectors[2] @ z > 0:
        raise InvalidParameter("orientation must be right-handed")
    return np.array([x, y, z])


@dataclass(frozen=True)
class _View:
    """The box as the beam sees it."""

    axes: np.ndarray  # (2, 3) x and y of the image
    zone: np.ndarray  # (3,) towards the source
    corner: np.ndarray  # (2,) the smallest x and y of the box in Å
    size: tuple[float, float]  # Å
    top: float  # of the sample along the zone axis
    thickness: float  # of the sample
    height: float  # of the box
    periodic: bool  # along the beam

    @classmethod
    def of(cls, frames: list[System], direction: Any) -> "_View":
        """The sample is the box when it is periodic along the beam, otherwise what
        the atoms of all the frames extend over."""
        box = frames[0].box
        zone = _unit(direction, "zone_axis")
        matrix = np.asarray(box.matrix, dtype=np.float64)
        lengths = np.linalg.norm(matrix, axis=1)
        # the vectors of the box across the beam; the third may be oblique
        across = np.flatnonzero(np.abs(matrix @ zone) < _STRAIGHT * lengths)
        a, b = matrix[across] if len(across) == 2 else (zone, zone)
        if abs(a @ b) > _STRAIGHT * np.linalg.norm(a) * np.linalg.norm(b):
            raise InvalidParameter(
                "the beam needs two vectors of the box across it, at right angles, "
                f"which the zone axis {tuple(np.round(zone, 4).tolist())} has not: cut "
                "a block along it with mdapy.analysis.microscopy.specimen"
            )
        axes = _across(matrix[across], zone)
        beam = 3 - across.sum()
        height = matrix[beam] @ zone
        base = axes @ box.origin
        top, thickness = float(box.origin @ zone + max(height, 0.0)), float(abs(height))
        if not box.pbc[beam]:
            heights = [frame["positions"] @ zone for frame in frames if len(frame)]
            if heights:
                top = float(max(h.max() for h in heights))
                thickness = top - float(min(h.min() for h in heights))
        return cls(
            axes=axes,
            zone=zone,
            # y may run against the second vector
            corner=base + np.minimum([axes[0] @ a, axes[1] @ b], 0.0),
            size=(float(np.linalg.norm(a)), float(np.linalg.norm(b))),
            top=top,
            thickness=thickness,
            height=float(abs(height)),
            periodic=bool(box.pbc[beam]),
        )

    def place(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x and y (N, 2) from the corner and the depth (N,) below the entrance
        surface of each atom, in Å."""
        xy = positions @ self.axes.T - self.corner
        depth = self.top - positions @ self.zone
        if self.periodic:
            slack = 1e-6 * self.thickness
            outside = (depth < -slack) | (depth > self.thickness + slack)
            depth[outside] %= self.thickness
        # a displacement may take an atom of a surface a little out of the sample
        return xy, np.clip(depth, 0.0, self.thickness)


def _frames(system: System | Iterable[System]) -> list[System]:
    """The frames of a calculation, alike in their box."""
    frames = [system] if isinstance(system, System) else list(system)
    if not frames:
        raise InvalidParameter("no frames")
    for frame in frames:
        if not isinstance(frame, System):
            raise InvalidParameter(f"a frame must be a System, not {type(frame)}")
        if "element" not in frame.table.columns:
            raise MissingProperty("electron microscopy needs an element column")
        first = frames[0].box
        if not (
            np.allclose(frame.box.matrix, first.matrix, rtol=0, atol=1e-8)
            and np.array_equal(frame.box.pbc, first.pbc)
        ):
            raise InvalidParameter(
                "the frames must have the same box, as in a simulation at constant "
                "volume: their intensities are averaged"
            )
    return frames


def _spreads(vibrations: Any, system: System) -> np.ndarray:
    """(N,) float64 the standard deviation of the displacement of each atom along
    an axis in Å."""
    symbols = system["element"]
    if isinstance(vibrations, Mapping):
        missing = sorted(set(symbols.tolist()) - set(vibrations))
        if missing:
            raise InvalidParameter(f"vibrations have no value for {missing}")
        values = np.array([vibrations[e] for e in symbols], dtype=np.float64)
    else:
        values = np.asarray(vibrations, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(len(system), float(values))
    if (
        values.shape != (len(system),)
        or not (np.isfinite(values) & (values >= 0)).all()
    ):
        raise InvalidParameter(
            "vibrations must be mean square displacements in Å², finite and at least "
            "0: one number, one of each element, or one of each atom"
        )
    return np.sqrt(values / 3.0)


def _samples(
    frames: list[System], vibrations: Any, samples: int, seed: int
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """The positions (N, 3) and the elements (N,) of each arrangement of the
    atoms: the frames, or samples of each with random displacements."""
    rng = np.random.default_rng(seed)
    for frame in frames:
        positions = np.asarray(frame["positions"], dtype=np.float64)
        symbols = frame["element"]
        if vibrations is None:
            yield positions, symbols
            continue
        spread = _spreads(vibrations, frame)[:, None]
        for _ in range(samples):
            yield positions + spread * rng.standard_normal(positions.shape), symbols


def specimen(
    system: System,
    zone_axis: tuple[float, float, float],
    size: tuple[float, float, float],
    *,
    center: tuple[float, float, float] | None = None,
) -> System:
    """A block of a system, turned so that a direction of it lies along z, for a
    beam along that direction.

    Parameters
    ----------
    system : System
        The atoms. A periodic system is repeated as far as the block reaches.
    zone_axis : tuple of float64
        The Cartesian direction that becomes z.
    size : tuple of float64
        The width, the height and the thickness of the block in Å, along x, y
        and z.
    center : tuple of float64, optional
        The point of the system in the middle of the block in Å. Default the
        center of the box.

    Returns
    -------
    System
        The atoms in the block, with their columns, in an orthogonal box periodic
        in x and y, without the global information of the system. Its x axis is the first box vector of the system that is not
        along the zone axis, made perpendicular to it. Vectors of atoms, such as
        velocities, are not turned. The crystal does not continue across the
        edges of the block: leave a margin of some Å around what is looked at.

    Raises
    ------
    InvalidParameter
        For a zone axis that is no direction, a size not above 0, or a block
        without atoms.
    """
    zone = _unit(zone_axis, "zone_axis")
    extent = np.asarray(size, dtype=np.float64)
    if extent.shape != (3,) or not (np.isfinite(extent) & (extent > 0)).all():
        raise InvalidParameter(f"size must be three positive lengths, not {size!r}")
    box = system.box
    matrix = np.asarray(box.matrix, dtype=np.float64)
    axes = np.vstack([_across(matrix, zone), zone])
    middle = box.origin + 0.5 * matrix.sum(axis=0)
    if center is not None:
        middle = np.asarray(center, dtype=np.float64)
        if middle.shape != (3,) or not np.isfinite(middle).all():
            raise InvalidParameter(f"center must be a point, not {center!r}")
    # the copies of the box that the sphere around the block reaches
    inverse = np.linalg.inv(matrix)
    fractional = (np.asarray(system["positions"]) - box.origin) @ inverse
    if len(system):
        fractional[:, box.pbc] %= 1.0
    at = (middle - box.origin) @ inverse
    reach = 0.5 * np.linalg.norm(extent) * np.linalg.norm(inverse, axis=0)
    ranges = [
        range(math.floor(at[i] - reach[i]) - 1, math.ceil(at[i] + reach[i]) + 1)
        if box.pbc[i]
        else range(1)
        for i in range(3)
    ]
    indices, places = [], []
    for i in ranges[0]:
        for j in ranges[1]:
            for k in ranges[2]:
                x = (fractional + (i, j, k)) @ matrix + box.origin - middle
                x = x @ axes.T + 0.5 * extent
                inside = np.flatnonzero(
                    ((x >= -1e-9) & (x < extent - 1e-9)).all(axis=1)
                )
                indices.append(inside)
                places.append(x[inside])
    chosen = np.concatenate(indices)
    if not len(chosen):
        raise InvalidParameter("the block holds no atoms")
    # a copy of the box may hold an atom again: a table takes it, gather does not
    table = system.table[chosen]
    block = System(
        table=table.drop("image", strict=False),
        box=Box(np.diag(extent), pbc=(True, True, False)),
    )
    if "id" in table.columns:
        block = block.with_columns(id=np.arange(1, len(chosen) + 1))
    return block.with_columns(positions=np.concatenate(places))
