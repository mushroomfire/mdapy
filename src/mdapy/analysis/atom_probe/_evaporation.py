# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Atoms that leave a tip one after the other in its field, and their flight to
the detector."""

import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy import _core
from mdapy.analysis.atom_probe._checks import number, per_atom
from mdapy.analysis.atom_probe._hits import DetectorHits
from mdapy.calculators import _gpu
from mdapy.core.system import System
from mdapy.core.threads import CancelToken, _native_token
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.neighbor import NeighborList

# eV / K
_BOLTZMANN = 8.617333262e-5
# lengths in distances of nearest neighbors: the first shell (between the second
# shells of bcc, 1.155, and of fcc, 1.414), the atoms around that make the normal,
# the charges solved again when an atom leaves, the lower end that stays, and the
# rings of the shank
_SHELL = 1.3
_AROUND = 2.55
_REACH = 5.66
_STAYS = 5.66
_RING = 2.8
# an atom of the first surface is so far from the center of the atoms around it
_EXPOSED = 0.25
# the area of an atom in the closest-packed plane, in squares of that distance
_AREA = math.sqrt(3) / 2
# where the flight ends, in lengths of the shank, or of a tip without one
_FAR = 30.0
_FAR_ALONE = 300.0
_TOLERANCE = 1e-5


@dataclass(frozen=True)
class _Start:
    """The distribution of the energy with which an ion starts."""

    mean: float = 0.0
    spread: float = 0.0

    def __post_init__(self) -> None:
        number(self.mean, "mean", least=0)
        number(self.spread, "spread", least=0)


@dataclass(frozen=True)
class Lateral(_Start):
    """An ion starts with an energy along the surface, in a random direction.

    Parameters
    ----------
    mean, spread : float64
        The mean and the standard deviation in eV of a normal distribution of
        the energy, of which the part below 0 is cut off. Default 0.
    """


@dataclass(frozen=True)
class RollUp(_Start):
    """An atom first rolls onto its neighbor with the largest charge and leaves
    from there, with an energy along the surface in the direction in which it
    rolled.

    Parameters
    ----------
    mean, spread : float64
        The mean and the standard deviation in eV of a normal distribution of
        the energy, of which the part below 0 is cut off. Default 0, the change
        of place alone.
    """


def _rings(
    center: np.ndarray, radius: float, slope: float, length: float, ring: float
) -> tuple[np.ndarray, np.ndarray]:
    """Elements of charge on the cone below a circle: their positions (E, 3) and
    areas (E,), in rings whose height grows with the distance from the circle."""
    places, areas = [], []
    depth = 0.0
    while depth < length:
        near = radius + depth * slope
        height = max(ring, 0.25 * depth)
        if depth < 20 * near:
            height = min(height, near)
        middle = depth + 0.5 * height
        r = radius + middle * slope
        count = max(6, round(2 * math.pi * r / max(ring, min(height, r))))
        angle = 2 * math.pi * (np.arange(count) + 0.5 * (len(places) % 2)) / count
        ring_at = [r * np.cos(angle), r * np.sin(angle), np.full(count, -middle)]
        places.append(center + np.stack(ring_at, axis=1))
        areas.append(np.full(count, 2 * math.pi * r * height / count))
        depth += height
    return np.concatenate(places), np.concatenate(areas)


def _whole(value: object, name: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InvalidParameter(f"{name} must be an integer, not {value!r}")
    if not least <= value < 2**63:
        raise InvalidParameter(f"{name} must be at least {least}, not {value!r}")
    return int(value)


def evaporate(
    tip: System,
    evaporation_fields: Mapping[str, float] | ArrayLike,
    count: int,
    *,
    charge_states: Mapping[str, float] | ArrayLike = 1,
    emission: Lateral | RollUp | None = None,
    voltage: float | None = None,
    temperature: float = 0.0,
    barrier: float = 1.0,
    shank: float | None = 60.0,
    shank_angle: float | None = None,
    half_angle: float = 45.0,
    flight_length: float = 100.0,
    fixed: ArrayLike | None = None,
    cutoff: float | None = None,
    coordination: int | None = None,
    seed: int = 0,
    device: str = "cpu",
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> DetectorHits:
    """The atoms that leave a tip one after the other when the voltage rises, and
    where they hit the detector.

    The tip is a conductor. The atom whose field is largest compared with its
    evaporation field leaves, and the charges of the surface follow.

    Parameters
    ----------
    tip : System
        The atoms, one connected piece in a box that is not periodic, with the
        axis along z and the apex up, as from ``cut_tip``.
    evaporation_fields : dict or array_like
        The field in V/Å at which an atom leaves: a value for each element, or
        (N,) float64 one for each atom.
    count : int64
        How many ions leave; fewer do when the atoms run out. With 0 only the
        field of the tip is computed.
    charge_states : dict or array_like, optional
        The charge of the ions in e: a number, one for each element, or (N,)
        float64. It matters only with the energy of an ``emission``. Default 1.
    emission : Lateral or RollUp, optional
        How an ion starts. None for a start at rest from the site of the atom.
    voltage : float64, optional
        The voltage in kV that turns the energy of an ``emission`` into an
        angle. None for the voltage at which each ion leaves.
    temperature : float64, optional
        The temperature in K. Above 0 the atoms leave in a random order, by
        their rates at the present voltage. Default 0, the largest field first.
    barrier : float64, optional
        The barrier without a field in eV, for the rates. Default 1.
    shank : float64, optional
        The length of the cone that continues the tip below its atoms, in radii
        of its lower end. None for no cone, a free particle. Default 60.
    shank_angle : float64, optional
        The angle between the axis and the side of this cone in degrees.
        Default the one of ``cut_tip``.
    half_angle : float64, optional
        The largest angle between the axis and the direction of a detected ion
        in degrees, below 90. Default 45.
    flight_length : float64, optional
        The distance to the detector in mm. Default 100.
    fixed : array_like, optional
        (N,) bool the atoms that never leave. Default the lowest ones, over 5.66
        distances of nearest neighbors.
    cutoff : float64, optional
        The distance in Å below which two atoms are neighbors. Default 1.3
        times the median distance of nearest neighbors, between the first two
        shells of fcc and hcp, and with the second shell of bcc.
    coordination : int64, optional
        The neighbors of an atom inside. Default the most common number.
    seed : int64, optional
        The seed of the random numbers. Default 0.
    device : str, optional
        "cpu", or "cuda" for a GPU of NVIDIA or AMD. Default "cpu".
    progress : callable, optional
        Called as ``progress(done, count)``.
    cancel : CancelToken, optional
        Stops the calculation.

    Returns
    -------
    DetectorHits
        The ions in their order. ``detected`` is False outside ``half_angle``.
        ``remaining`` is the tip that is left, with the columns ``atom``, int64
        the index in ``tip``, and ``surface_field``, float64 the field above
        each atom of the surface in V/Å at the voltage at which the next one
        leaves, NaN inside and at the lower end.

    Raises
    ------
    InvalidParameter
        For a periodic box, a tip that is not one piece, an element without an
        evaporation field, a shank without an angle, no atom that may leave,
        an unknown device, and numbers out of range.
    CalculationFailed
        If the charges do not converge.
    Cancelled
        If ``cancel`` was used.
    MemoryError
        If the charges do not fit into the memory of the GPU.

    Warns
    -----
    UserWarning
        If the tip is used up, so that atoms that may not leave have the
        highest field, or if ions fell back onto the tip.
    """
    n = len(tip)
    if n < 2:
        raise InvalidParameter("a tip has two atoms or more")
    if tip.box.pbc.any():
        raise InvalidParameter(
            "the box of a tip is not periodic: cut one out with "
            "mdapy.analysis.atom_probe.cut_tip"
        )
    if device not in _gpu.DEVICES:
        raise InvalidParameter(
            f"device is one of {', '.join(_gpu.DEVICES)}, not {device!r}"
        )
    count, seed = _whole(count, "count", 0), _whole(seed, "seed", 0)
    places = np.ascontiguousarray(tip["positions"])
    elements = tip["element"] if "element" in tip.table.columns else None
    fields = per_atom(evaporation_fields, elements, n, "evaporation_fields")
    states = per_atom(charge_states, elements, n, "charge_states")
    if emission is not None and not isinstance(emission, (Lateral, RollUp)):
        raise InvalidParameter(f"emission is a Lateral or a RollUp, not {emission!r}")
    start = _Start() if emission is None else emission
    if voltage is not None:
        number(voltage, "voltage", above=0)
    number(temperature, "temperature", least=0)
    number(barrier, "barrier", above=0)
    number(half_angle, "half_angle", above=0, below=90)
    number(flight_length, "flight_length", above=0)
    distance = float(
        np.median(NeighborList.build(tip, num_neighbors=1, cancel=cancel).distances)
    )
    cutoff = _SHELL * distance if cutoff is None else number(cutoff, "cutoff", above=0)
    if coordination is not None:
        coordination = _whole(coordination, "coordination", 1)
    height = places[:, 2] - places[:, 2].min()
    if fixed is None:
        stays = height < _STAYS * distance
    else:
        stays = np.array(fixed)
        if stays.shape != (n,) or stays.dtype != bool:
            raise InvalidParameter(f"fixed is a mask of the {n} atoms")
    if stays.all():
        raise InvalidParameter("no atom of the tip may leave: all are fixed")

    end = np.zeros(n, dtype=bool)
    rings, areas = np.zeros((0, 3)), np.zeros(0)
    if shank is None:
        far = _FAR_ALONE * float(np.ptp(places, axis=0).max())
    else:
        number(shank, "shank", above=0)
        if shank_angle is None:
            if "shank_angle" not in tip.info:
                raise InvalidParameter(
                    "give the shank_angle of the tip in degrees, or shank=None for a "
                    "tip that ends where its atoms end"
                )
            shank_angle = tip.info["shank_angle"]
        angle = number(shank_angle, "shank_angle", least=0, below=45)
        # the shank goes on from the lower end, whose atoms carry no charge
        foot = places[height < 2 * cutoff]
        middle = 0.5 * (foot[:, :2].min(axis=0) + foot[:, :2].max(axis=0))
        radius = float(np.hypot(*(foot[:, :2] - middle).T).max())
        end = height < cutoff
        rings, areas = _rings(
            np.array([*middle, places[:, 2].min() + cutoff]),
            radius,
            math.tan(math.radians(angle)),
            shank * radius,
            _RING * distance,
        )
        far = _FAR * shank * radius
    arguments = dict(
        positions=places,
        inverse_fields=1.0 / fields,
        ion_charges=states,
        fixed=stays,
        end=end,
        shell=cutoff,
        around=max(_AROUND * distance, cutoff),
        reach=_REACH * distance,
        exposed=_EXPOSED * distance,
        coordination=coordination or 0,
        area=_AREA * distance**2,
        element_positions=rings,
        element_areas=areas,
        steepness=barrier / (_BOLTZMANN * temperature) if temperature > 0 else 0.0,
        emission=0 if emission is None else 1 if isinstance(emission, Lateral) else 2,
        energy=float(start.mean),
        spread=float(start.spread),
        distance=distance,
        voltage=0.0 if voltage is None else 1000.0 * voltage,
        seed=seed,
        center=places[int(np.argmax(places[:, 2]))],
        far=far,
        tolerance=_TOLERANCE,
        ions=count,
    )

    def report(done: int, most: int) -> None:
        if progress is not None:
            progress(done, most)
        if cancel is not None and cancel.cancelled:
            raise Cancelled("the calculation was cancelled")

    if device == "cpu":
        run = _core.analysis.field_evaporation
        out = run(**arguments, progress=progress, cancel=_native_token(cancel))
    else:
        out = _gpu.cuda().field_evaporation(
            **arguments,
            progress=None if progress is None and cancel is None else report,
        )
    atoms, directions, ratios, first_fixed, converged, surface, _, unit_fields = out
    if not converged:
        raise CalculationFailed(
            "the charges of the tip did not converge: some atoms may be much closer "
            "to each other than neighbors are"
        )
    directions = directions.reshape(-1, 3)
    lost = np.isnan(directions[:, 0])
    if lost.any():
        warnings.warn(
            f"{int(lost.sum())} of {len(atoms)} ions fell back onto the tip, the first "
            f"after {int(np.argmax(lost))} others: they count as not detected",
            stacklevel=2,
        )
    if shank is not None and first_fixed >= 0:
        warnings.warn(
            f"the tip is used up: from ion {first_fixed} on, atoms that may not leave "
            "have the highest field; use a longer tip or fewer ions",
            stacklevel=2,
        )
    along = np.where(directions[:, 2] > 0, directions[:, 2], np.nan)
    left = np.ones(n, dtype=bool)
    left[atoms] = False
    above = np.full(n, np.nan)
    above[surface] = unit_fields
    free = surface[~stays[surface]]
    if len(free):
        above /= (above[free] / fields[free]).max()
    keep = np.flatnonzero(left)
    remaining = tip.gather(keep).with_columns(atom=keep, surface_field=above[keep])
    return DetectorHits(
        x=flight_length * directions[:, 0] / along,
        y=flight_length * directions[:, 1] / along,
        flight_length=flight_length,
        element=None if elements is None else elements[atoms],
        voltage=1e-3 / ratios,
        detected=along >= math.cos(math.radians(half_angle)),
        direction=directions,
        atom=atoms,
        site=places[atoms],
        remaining=remaining,
    )
