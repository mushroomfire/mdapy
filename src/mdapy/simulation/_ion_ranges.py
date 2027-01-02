# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The flights of fast ions into a target, in the recoil interaction approximation: each
atom near the ion feels the ion and no other atom (Nordlund 1995; Beardmore and
Grønbech-Jensen 1998). The kernel in src/cpp/ions follows the ions; this module turns
the structures, the repulsion and the stopping into its tables, in a frame whose x axis
is the first vector of the box and whose z axis, the depth, points into the target."""

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mdapy import _core, units
from mdapy.calculators import _gpu
from mdapy.calculators._pair import (
    _E2,
    _ZBL_EXPONENTS,
    _ZBL_LENGTH,
    _ZBL_POWER,
    _ZBL_WEIGHTS,
)
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import CancelToken, _native_token
from mdapy.elements import atomic_masses, atomic_numbers
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty
from mdapy.properties._deformation import BOHR
from mdapy.simulation._controls import ElectronicStopping
from mdapy.simulation._log import _Log, _machine, _on_gpu

_HBAR = units.PLANCK / (2 * math.pi)  # eV ps
_BOHR_VELOCITY = _E2 / _HBAR  # Å/ps
_LEAST_ENERGY = 1000.0  # eV; below it the approximation puts ions too deep
_LONGEST_CUTOFF = 4.0  # Å
# eV, of the repulsion at its cutoff; 1 eV puts ions 1 to 2 % deeper
_CUTOFF_ENERGY = 0.3
_INTERVALS = 2048  # of the repulsion
_DENSITIES = 1600  # of the density of an atom
_SAMPLES = 2**16  # points for means over a layer
_BATCH = 1000  # ions between two lines of the log
_BATCH_GPU = 2**20  # which needs many at once
_FATES = ("stopped", "reflected", "transmitted", "unfinished")
_COLUMNS = (
    ("ions", "{:d}", 10),
    ("mean_depth", "{:.3f}", 14),
    ("error", "{:.3f}", 10),
    ("reflected", "{:.5f}", 12),
    ("transmitted", "{:.5f}", 13),
)
LINDHARD_SCHARFF = "lindhard-scharff"


def _number(name: str, value: Any, *, zero: bool = False) -> float:
    try:
        number = math.nan if isinstance(value, (bool, str)) else float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not (math.isfinite(number) and (number >= 0 if zero else number > 0)):
        least = "a number of at least 0" if zero else "a positive number"
        raise InvalidParameter(f"{name} must be {least}, not {value!r}")
    return number


def _whole(name: str, value: Any, least: int) -> int:
    good = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if not good or not least <= value < 2**63:
        raise InvalidParameter(
            f"{name} must be an integer of at least {least}, not {value!r}"
        )
    return int(value)


def _pair_of_arrays(name: str, values: Any, least: int) -> tuple[np.ndarray, ...]:
    """Two finite arrays of the same length, of at least ``least`` numbers."""
    try:
        first, second = (np.array(a, dtype=float) for a in values)
    except (TypeError, ValueError):
        first = second = np.empty(0)
    if (
        first.ndim != 1
        or first.shape != second.shape
        or len(first) < least
        or not (np.isfinite(first).all() and np.isfinite(second).all())
    ):
        raise InvalidParameter(
            f"{name} must be two arrays of the same length, of {least} or more numbers"
        )
    return first, second


def debye_displacement(
    element: str, debye_temperature: float, temperature: float
) -> float:
    """The thermal displacement of the atoms of a crystal in the Debye model,
    with the zero point motion.

    Parameters
    ----------
    element : str
        The element of the atoms.
    debye_temperature : float64
        The Debye temperature of the crystal in K, positive.
    temperature : float64
        The temperature in K, not negative.

    Returns
    -------
    float64
        The root mean square displacement along one axis, in Å.

    Raises
    ------
    InvalidParameter
        For an unknown element or an invalid temperature.
    """
    mass = float(atomic_masses([element])[0]) * units.AMU_A2_PER_PS2_TO_EV
    debye = _number("debye_temperature", debye_temperature)
    temperature = _number("temperature", temperature, zero=True)
    share = 0.0
    if temperature > 0:
        end = debye / temperature
        nodes, weights = np.polynomial.legendre.leggauss(64)
        # beyond 60 the function x / (exp(x) - 1) adds nothing
        x = 0.5 * min(end, 60.0) * (nodes + 1)
        share = 0.5 * min(end, 60.0) * float(weights @ (x / np.expm1(x))) / end**2
    return math.sqrt(3 * _HBAR**2 / (mass * units.BOLTZMANN * debye) * (0.25 + share))


@dataclass(frozen=True)
class Layer:
    """A layer of the target of ``ion_ranges``.

    Parameters
    ----------
    atoms : System or sequence of System
        The structure, with an ``element`` column, whose first two box vectors
        lie in the surface and are periodic. With several, such as frames of
        a simulation, each ion meets one of them at random.
    thickness : float64, optional
        In Å: the structure is repeated along its third vector and cut there.
        Default None: without end if that vector is periodic, else the
        structure once, from its first to its last atom. Only the last layer
        may be without thickness.
    stopping : optional
        The electronic stopping in this layer, as ``ion_ranges`` takes it.
        Default None, that of the call.
    displacements : mapping, optional
        The thermal displacements in this layer, as ``ion_ranges`` takes them.
        Default None, those of the call.
    shift_images : bool, optional
        Move each image of the structure along the depth sideways at random,
        another way for each ion; for an amorphous structure, whose images in
        line would make channels. Default False.
    """

    atoms: Any
    thickness: float | None = None
    stopping: Any = None
    displacements: Any = None
    shift_images: bool = False

    def __post_init__(self):
        frames = (self.atoms,) if isinstance(self.atoms, System) else self.atoms
        if (
            not isinstance(frames, Sequence)
            or not frames
            or not all(isinstance(frame, System) for frame in frames)
        ):
            raise InvalidParameter(
                "the atoms of a layer must be a System or a sequence of them, not "
                f"{type(self.atoms).__name__}"
            )
        object.__setattr__(self, "atoms", tuple(frames))
        for frame in frames:
            if not len(frame):
                raise InvalidParameter("a layer needs atoms")
            if "element" not in frame.table.columns:
                raise MissingProperty("the atoms of a layer need an element column")
            if not frame.box.pbc[:2].all():
                raise InvalidParameter(
                    "a layer must be periodic along its first two vectors: give a "
                    "wire or a particle a wide box that is periodic there"
                )
        if len({bool(frame.box.pbc[2]) for frame in frames}) > 1:
            raise InvalidParameter("the structures of a layer differ in periodicity")
        if self.thickness is not None:
            _number("thickness", self.thickness)
            if not self.repeated:
                raise InvalidParameter(
                    "thickness needs a structure that is periodic along its third "
                    "vector"
                )
        if self.shift_images and not self.repeated:
            raise InvalidParameter(
                "shift_images needs a structure that is periodic along its third vector"
            )

    @property
    def repeated(self) -> bool:
        """Whether the structure repeats along the depth."""
        return bool(self.atoms[0].box.pbc[2])


def _layers(target: Any) -> tuple[Layer, ...]:
    if isinstance(target, System):
        layers: tuple = (Layer(target),)
    elif isinstance(target, Layer):
        layers = (target,)
    elif isinstance(target, Sequence) and target:
        if all(isinstance(part, System) for part in target):
            layers = (Layer(target),)
        else:
            layers = tuple(target)
    else:
        layers = ()
    if not layers or not all(isinstance(layer, Layer) for layer in layers):
        raise InvalidParameter(
            "target must be a System, a sequence of them or a sequence of Layer"
        )
    if len(layers) > 16:
        raise InvalidParameter("target must have at most 16 layers")
    for layer in layers[:-1]:
        if layer.thickness is None:
            raise InvalidParameter("every layer but the last needs a thickness")
    return layers


def _axes(box: Any) -> np.ndarray:
    """(3, 3) the unit vectors of the frame of the depth as rows."""
    a, b, c = box.matrix
    x = a / np.linalg.norm(a)
    z = np.cross(a, b)
    z /= np.linalg.norm(z)
    if z @ c < 0:
        z = -z
    return np.array([x, np.cross(z, x), z])


def _cut(places: np.ndarray) -> float:
    """Where a structure repeated along the depth begins, a fraction of its third
    vector: in the middle of a wide gap between its atoms, the one at the face of the
    box or the next before it."""
    heights = np.sort(places % 1.0)
    gaps = np.diff(heights, append=heights[0] + 1.0)
    middles = heights + 0.5 * gaps
    middles -= np.where(middles > 0.5, 1.0, 0.0)
    middles = middles[gaps > 0.5 * gaps.max()]
    before = middles[middles < 0.25 * gaps.max()]
    return float(before.max() if len(before) else middles.min())


def _frame(system: System, kinds: dict[str, int]) -> tuple:
    """The cell, the fractional places of the atoms, from 0 along the depth, and their
    kinds."""
    box = system.box
    cell = box.matrix @ _axes(box).T
    cell[0, 1:] = cell[1, 2] = 0.0
    places = box.to_fractional(system["positions"])
    up = np.linalg.inv(cell)[2] * cell[2, 2]  # along the depth only
    if box.pbc[2]:
        places -= _cut(places[:, 2]) * up
        places[:, 2] %= 1.0
    else:
        places -= places[:, 2].min() * up
    places[:, :2] %= 1.0
    names, which = np.unique(system["element"], return_inverse=True)
    return cell, places, np.array([kinds[e] for e in names], np.int32)[which]


def _roots(displacements: Any, axes: np.ndarray, kinds: dict, here: set) -> np.ndarray:
    """(K, 3, 3) a root of the mean products of the displacements of each kind."""
    roots = np.zeros((len(kinds), 3, 3))
    if displacements is None:
        return roots
    if not isinstance(displacements, Mapping):
        raise InvalidParameter(
            "displacements must map each element to its displacement, or be None"
        )
    for element in here:
        if element not in displacements:
            raise InvalidParameter(f"displacements has no value for {element}")
        value = np.asarray(displacements[element], dtype=float)
        if value.shape == ():
            value = np.eye(3) * _number(f"the displacement of {element}", value, zero=True) ** 2  # fmt: skip
        if (
            value.shape != (3, 3)
            or not np.isfinite(value).all()
            or not np.allclose(value, value.T, atol=1e-9)
        ):
            raise InvalidParameter(
                f"the displacement of {element} must be a length in Å or a symmetric "
                "(3, 3) matrix in Å²"
            )
        squares, vectors = np.linalg.eigh(axes @ value @ axes.T)
        if squares[0] < -1e-9:
            raise InvalidParameter(
                f"the matrix of the displacement of {element} is not positive"
            )
        roots[kinds[element]] = vectors * np.sqrt(np.maximum(squares, 0.0))
    return roots


def _slopes(x: np.ndarray, y: np.ndarray, at: np.ndarray) -> tuple:
    """The values and the slopes of a smooth curve through points at other places."""
    slope = np.gradient(y, x, edge_order=2)
    i = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
    h = x[i + 1] - x[i]
    t = (at - x[i]) / h
    rise = y[i + 1] - y[i]
    left, right = slope[i] * h, slope[i + 1] * h
    square, cube = 3 * rise - 2 * left - right, left + right - 2 * rise
    value = y[i] + t * (left + t * (square + t * cube))
    return value, (left + t * (2 * square + 3 * t * cube)) / h


def _screening(charges: tuple[float, float], given: Any, name: str) -> tuple:
    """A function for the screening and its slope at distances, and the largest one."""
    if given is None:
        scale = sum(z**_ZBL_POWER for z in charges) / _ZBL_LENGTH
        weights, rates = np.array(_ZBL_WEIGHTS), np.array(_ZBL_EXPONENTS) * scale
    else:
        weights, rates = _pair_of_arrays(f"the repulsion of {name}", given, 3)
        if len(weights) > 3:
            r, energy = weights, rates
            if r[0] <= 0 or (np.diff(r) <= 0).any() or (energy < 0).any():
                raise InvalidParameter(
                    f"the repulsion of {name} needs rising distances and energies that "
                    "are not negative"
                )
            x = np.append(0.0, r)
            y = np.append(1.0, energy * r / (charges[0] * charges[1] * _E2))
            return (lambda at: _slopes(x, y, at)), float(r[-1])
        if abs(weights.sum() - 1) > 0.02 or (rates <= 0).any():
            raise InvalidParameter(
                f"the three numbers a of {name} must add up to 1, and the numbers b "
                "must be positive"
            )

    def curve(at: np.ndarray) -> tuple:
        terms = weights * np.exp(-np.multiply.outer(at, rates))
        return terms.sum(-1), -(terms @ rates)

    return curve, _LONGEST_CUTOFF


def _repulsions(ion: str, kinds: dict[str, int], repulsion: Any) -> dict:
    """The tables of the repulsion of the ion and each kind for the kernel."""
    if repulsion is not None and not isinstance(repulsion, Mapping):
        raise InvalidParameter(
            "repulsion must map pairs of elements to their repulsion, or be None"
        )
    given = {frozenset(pair): value for pair, value in (repulsion or {}).items()}
    first = float(atomic_numbers([ion])[0])
    out: dict[str, list] = {
        k: [] for k in ("coefficients", "charges", "shifts", "slopes", "cutoffs")
    }
    for element in kinds:
        second = float(atomic_numbers([element])[0])
        curve, last = _screening(
            (first, second),
            given.pop(frozenset((ion, element)), None),
            f"{ion}-{element}",
        )
        charge = first * second * _E2
        r = np.linspace(0.0, min(last, _LONGEST_CUTOFF), 4001)[1:]
        strong = np.flatnonzero(charge * curve(r)[0] / r > _CUTOFF_ENERGY)
        cutoff = (
            float(r[min(strong[-1] + 1, len(r) - 1)]) if len(strong) else float(r[0])
        )
        knots = np.linspace(0.0, cutoff, _INTERVALS + 1)
        y, slope = curve(knots)
        slope *= cutoff / _INTERVALS
        rise = np.diff(y)
        left, right = slope[:-1], slope[1:]
        out["coefficients"].append(
            np.stack(
                [y[:-1], left, 3 * rise - 2 * left - right, left + right - 2 * rise], -1
            )
        )
        energy = charge * y[-1] / cutoff
        force = charge * (y[-1] / cutoff - slope[-1] * _INTERVALS / cutoff) / cutoff
        out["charges"].append(charge)
        out["shifts"].append(-energy - force * cutoff)
        out["slopes"].append(force)
        out["cutoffs"].append(cutoff)
    if given:
        pair = "-".join(sorted(next(iter(given))))
        raise InvalidParameter(f"repulsion has the pair {pair}, which does not occur")
    return {name: np.array(values) for name, values in out.items()}


def _local(local: Any, kinds: dict[str, int]) -> dict:
    """The law of the local stopping and the densities of the free atoms."""
    law: dict[str, Any] = {
        "power": None,
        "densities": np.empty(0),
        "factors": np.empty(0),
        "electrons": np.empty((0, 0)),
    }
    if local is None:
        return law
    if isinstance(local, (bool, int, float, str, np.number)):
        law["power"] = _number("local", local)
    else:
        places, factors = _pair_of_arrays("local", local, 2)
        rising = (np.diff(places) > 0).all() and places[0] > 0
        if not rising or (factors < 0).any() or not factors.any():
            raise InvalidParameter(
                "local needs rising positive densities and factors that are not "
                "negative"
            )
        law.update(power=1.0, densities=places, factors=factors)
    from mdapy.properties._free_atoms import free_atom

    r = np.linspace(0.0, _core.ions.density_reach, _DENSITIES + 1)
    r[0] = 0.5 * r[1]
    law["electrons"] = np.array(
        [free_atom(element).at(r / BOHR)[0] / BOHR**3 for element in kinds]
    )
    return law


def _lindhard_scharff(ion: str, elements: Mapping[str, float]) -> float:
    """The stopping power of Lindhard and Scharff in eV/Å at the Bohr velocity, in matter
    with so many atoms of each element per Å³."""
    first = float(atomic_numbers([ion])[0])
    total = 0.0
    for element, density in elements.items():
        second = float(atomic_numbers([element])[0])
        screened = (first ** (2 / 3) + second ** (2 / 3)) ** 1.5
        total += density * first ** (7 / 6) * second / screened
    return 8 * math.pi * _E2 * BOHR * total


def _stopping(
    stopping: Any, ion: str, mass: float, most: float, densities: Any
) -> tuple:
    """The energies and the stopping powers of the ion in a layer. densities() are the
    atoms of each element per Å³."""
    if isinstance(stopping, str):
        if stopping != LINDHARD_SCHARFF:
            raise InvalidParameter(
                f'stopping must be tables or "{LINDHARD_SCHARFF}", not {stopping!r}'
            )
        speed = math.sqrt(2 * most / (mass * units.AMU_A2_PER_PS2_TO_EV))
        limit = float(atomic_numbers([ion])[0]) ** (2 / 3) * _BOHR_VELOCITY
        if speed > limit:
            highest = most * (limit / speed) ** 2
            raise InvalidParameter(
                f"the stopping of Lindhard and Scharff holds for {ion} up to "
                f"{highest:.4g} eV, not at {most:.4g} eV: give a table"
            )
        power = _lindhard_scharff(ion, densities()) * speed / _BOHR_VELOCITY
        return np.array([most]), np.array([power])
    if not isinstance(stopping, ElectronicStopping):
        stopping = ElectronicStopping(stopping)
    if ion not in stopping.stopping:
        raise InvalidParameter(f"stopping has no table for {ion}")
    if most > stopping.energies[-1]:
        raise InvalidParameter(
            f"the stopping table ends at {stopping.energies[-1]:.6g} eV, below the "
            f"energy of the ions, {most:.6g} eV"
        )
    return np.array(stopping.energies), np.array(stopping.stopping[ion])


def _join(sums: np.ndarray | None, width: float, new: np.ndarray, wide: float) -> tuple:
    """The sum of two tables (groups, bins, 2) whose bins may differ in width by powers
    of two."""
    if sums is None:
        return new, wide

    def widened(table: np.ndarray, times: int) -> np.ndarray:
        bins = -(-table.shape[1] // times)
        padded = np.zeros((len(table), bins * times, 2))
        padded[:, : table.shape[1]] = table
        return padded.reshape(len(table), bins, times, 2).sum(2)

    both = max(width, wide)
    parts = [widened(t, round(both / w)) for t, w in ((sums, width), (new, wide))]
    out = np.zeros((len(new), max(p.shape[1] for p in parts), 2))
    for part in parts:
        out[:, : part.shape[1]] += part
    return out, both


@dataclass(frozen=True)
class IonRanges(Result):
    """Where ions stopped and where their energy went.

    The axes are those of the surface: x along the first vector of the box of
    the first layer, z, the depth, into the target. A mean is over the ions
    that stopped in the target.

    Attributes
    ----------
    ions : polars.DataFrame
        A row for each ion: ``fate`` (``"stopped"``, ``"reflected"``,
        ``"transmitted"`` or, after 2e7 steps, ``"unfinished"``), ``x`` and ``y`` in
        Å from where it entered, ``depth`` in Å, ``energy`` in eV at the end,
        ``direction``, (3,) float64, at the end, ``electronic`` and
        ``nuclear``, the energy in eV given to electrons and to atoms, and
        ``path`` in Å.
    recoils : polars.DataFrame
        A row for each atom that got at least the threshold: ``ion``, its row
        in ``ions``; ``layer`` and ``atom``, the indices of the layer and of
        the atom in its structure; ``element``; ``x``, ``y`` and ``depth`` in
        Å of its site; ``energy`` in eV and ``direction``.
    energies : numpy.ndarray
        (C,) float64 energies of the ions at the start in eV.
    thickness : float64
        Of the target in Å; infinite for one without end.
    worst_violation : float64
        The largest difference between the energy of an ion at the start and
        where it went, over that energy.
    mean_violation : float64
        The mean of that difference.
    loss_width : float64
        Width of the bins of ``losses`` in Å.
    losses : numpy.ndarray
        (G, B, 2) float64 energy in eV given to electrons and to atoms in each
        bin of the depth, summed over each of G groups of the ions.
    """

    ions: pl.DataFrame
    recoils: pl.DataFrame
    energies: np.ndarray
    thickness: float
    worst_violation: float
    mean_violation: float
    loss_width: float
    losses: np.ndarray

    def __len__(self) -> int:
        return len(self.ions)

    def __part(self, fate: str) -> float:
        return float((self.ions["fate"] == fate).mean())

    @property
    def reflected(self) -> float:
        """The part of the ions that left through the surface."""
        return self.__part("reflected")

    @property
    def transmitted(self) -> float:
        """The part of the ions that went through the target."""
        return self.__part("transmitted")

    def __stopped(self, column: str) -> np.ndarray:
        return self.ions.filter(pl.col("fate") == "stopped")[column].to_numpy()

    @property
    def mean_depth(self) -> float:
        """The mean depth in Å, NaN if no ion stopped."""
        depth = self.__stopped("depth")
        return float(depth.mean()) if len(depth) else math.nan

    @property
    def mean_depth_error(self) -> float:
        """The standard error of the mean depth in Å."""
        count = len(self.__stopped("depth"))
        return self.straggle / math.sqrt(count) if count else math.nan

    @property
    def straggle(self) -> float:
        """The standard deviation of the depth in Å."""
        depth = self.__stopped("depth")
        return float(depth.std(ddof=1)) if len(depth) > 1 else math.nan

    @property
    def lateral_straggle(self) -> float:
        """The standard deviation in Å of the places along an axis of the
        surface, the root mean square of those along x and y."""
        x, y = self.__stopped("x"), self.__stopped("y")
        if len(x) < 2:
            return math.nan
        return math.sqrt(0.5 * (x.var(ddof=1) + y.var(ddof=1)))

    def profile(self, bins: Any = 100) -> pl.DataFrame:
        """What happened at each depth, for one ion on average.

        Parameters
        ----------
        bins : int32 or array_like, optional
            The number of even bins from the surface to the deepest place
            reached, or the rising edges of the bins in Å. Default 100.

        Returns
        -------
        polars.DataFrame
            A row for each bin: ``depth``, its middle in Å; ``stopped``, the
            part of the ions that stopped there per Å, which times the ions
            per area is their concentration; ``electronic`` and ``nuclear``,
            the energy in eV/Å given to electrons and to atoms; and the
            standard errors ``stopped_error``, ``electronic_error`` and
            ``nuclear_error``.

        Raises
        ------
        InvalidParameter
            For bins that are not a positive number or rising edges.
        """
        # an ion that stopped above the first atoms counts at the surface
        here = np.maximum(self.__stopped("depth"), 0.0)
        if np.ndim(bins) == 0:
            deepest = self.loss_width * self.losses.shape[1]
            edges = np.linspace(0.0, deepest, _whole("bins", bins, 1) + 1)
        else:
            edges = np.array(bins, dtype=float)
            if edges.ndim != 1 or len(edges) < 2 or not (np.diff(edges) > 0).all():
                raise InvalidParameter("bins must be a number or rising edges")
        count, width = len(self), np.diff(edges)
        part = np.histogram(here, edges)[0] / count
        # the sums up to each edge, linear within the bins of the kernel
        places = self.loss_width * np.arange(self.losses.shape[1] + 1)
        sums = np.cumsum(np.pad(self.losses, ((0, 0), (1, 0), (0, 0))), axis=1)
        groups = len(sums)
        each = np.array(
            [[np.interp(edges, places, s[:, k]) for s in sums] for k in range(2)]
        )
        each = np.diff(each, axis=-1) / width  # (2, groups, bins)
        members = np.bincount(np.arange(count) % groups, minlength=groups)[:, None]
        mean = each.sum(1) / count
        # of the mean of groups with `members` ions each
        apart = ((each - members * mean[:, None]) ** 2).sum(1)
        filled = int((members > 0).sum())
        error = np.sqrt(apart * filled / max(filled - 1, 1)) / count
        if filled < 2:
            error[:] = math.nan
        return pl.DataFrame(
            {
                "depth": 0.5 * (edges[1:] + edges[:-1]),
                "stopped": part / width,
                "stopped_error": np.sqrt(part * (1 - part) / count) / width,
                "electronic": mean[0],
                "electronic_error": error[0],
                "nuclear": mean[1],
                "nuclear_error": error[1],
            }
        )


class _Target:
    """The target as the kernel takes it."""

    def __init__(
        self,
        layers: tuple[Layer, ...],
        ion: str,
        mass: float,
        most: float,
        stopping: Any,
        displacements: Any,
        local: Any,
        repulsion: Any,
        seed: int,
        token: Any,
        device: str = "cpu",
    ):
        names = [np.unique(f["element"]) for layer in layers for f in layer.atoms]
        self.elements = [str(name) for name in np.unique(np.concatenate(names))]
        kinds = {element: k for k, element in enumerate(self.elements)}
        masses = atomic_masses(self.elements)
        parts = []
        for layer in layers:
            frames = [_frame(frame, kinds) for frame in layer.atoms]
            cell = frames[0][0]
            if not all(np.allclose(frame[0], cell, rtol=1e-6) for frame in frames):
                raise InvalidParameter(
                    "the structures of a layer must have the same box"
                )
            thickness = math.inf
            if not layer.repeated:  # once, as high as the highest
                extent = max(float(frame[1][:, 2].max()) for frame in frames)
                for frame in frames:
                    frame[1][:, 2] /= max(extent, 1e-300)
                cell = cell * np.array([[1.0], [1.0], [extent]])
                thickness = float(cell[2, 2])
                if thickness < 1.0:
                    raise InvalidParameter(
                        "the film is a single plane of atoms, whose thickness is not "
                        "known: give a periodic structure and a thickness"
                    )
            if layer.thickness is not None:
                thickness = float(layer.thickness)
            here = {self.elements[k] for frame in frames for k in np.unique(frame[2])}
            own = layer.displacements
            parts.append(
                {
                    "cell": cell.ravel(),
                    "frames": [list(frame[1:]) for frame in frames],
                    "roots": _roots(
                        displacements if own is None else own,
                        _axes(layer.atoms[0].box), kinds, here,
                    ).ravel(),
                    "thickness": thickness,
                    "repeated": layer.repeated,
                    "shifted": bool(layer.shift_images),
                    "energies": np.ones(1),
                    "stopping": np.ones(1),
                    "norm": 1.0,
                }
            )  # fmt: skip
        self.cell = parts[0]["cell"].reshape(3, 3)
        self.thickness = sum(part["thickness"] for part in parts)
        options = dict(
            _repulsions(ion, kinds, repulsion),
            **_local(local, kinds),
            masses=masses * units.AMU_A2_PER_PS2_TO_EV,
            ion_mass=mass * units.AMU_A2_PER_PS2_TO_EV,
        )
        self.cutoff = float(options["cutoffs"].max())
        kernel = _core.ions.Target(layers=parts, **options)
        for index, (layer, part) in enumerate(zip(layers, parts)):
            table = stopping if layer.stopping is None else layer.stopping
            matter = 1.0
            if local is not None or isinstance(table, str):
                matter, part["norm"] = kernel.mean_factor(index, _SAMPLES, seed, token)

            def densities(part=part, matter=matter):
                volume = abs(np.linalg.det(part["cell"].reshape(3, 3))) * matter
                every = np.concatenate([frame[1] for frame in part["frames"]])
                counts = np.bincount(every, minlength=len(kinds)) / len(part["frames"])
                return dict(zip(self.elements, counts / volume))

            part["energies"], part["stopping"] = _stopping(
                table, ion, mass, most, densities
            )
        self.device = device
        make = _core.ions.Target if device == "cpu" else _gpu.cuda().IonTarget
        self.kernel = make(layers=parts, **options)


def _starts(
    target: _Target, count: int, direction: Any, divergence: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """(C, 3) the places and the directions of the ions at the start."""
    try:
        angles = np.array(direction, dtype=float)
    except (TypeError, ValueError):
        angles = np.zeros(0)
    if angles.shape == (2,):
        angles = np.tile(angles, (count, 1))
    if angles.shape != (count, 2) or not (
        np.isfinite(angles).all() and ((angles[:, 0] >= 0) & (angles[:, 0] < 90)).all()
    ):
        raise InvalidParameter(
            "direction must be the tilt, from 0 to below 90, and the twist in degrees, "
            f"one pair or one of each ion, not {direction!r}"
        )
    draw = np.random.Generator(np.random.Philox(key=[seed, 0]))
    positions = draw.random((count, 2)) @ target.cell[:2]
    # far enough to feel nothing
    positions[:, 2] = -target.cutoff
    tilt, twist = np.radians(angles).T
    none = np.zeros(count)
    beam = np.column_stack(
        [np.sin(tilt) * np.cos(twist), np.sin(tilt) * np.sin(twist), np.cos(tilt)]
    )
    across = np.column_stack(
        [np.cos(tilt) * np.cos(twist), np.cos(tilt) * np.sin(twist), -np.sin(tilt)]
    )
    sideways = np.column_stack([-np.sin(twist), np.cos(twist), none])
    apart = np.tan(math.radians(divergence) * draw.normal(size=(count, 2)))
    directions = beam + apart[:, :1] * across + apart[:, 1:] * sideways
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    if (directions[:, 2] <= 0).any():
        raise InvalidParameter(
            "with this tilt and divergence some ions fly away from the surface"
        )
    return positions, directions


def ion_ranges(
    target: Any,
    ion: str,
    energy: Any,
    count: int,
    *,
    stopping: Any,
    displacements: Any,
    direction: Any = (0.0, 0.0),
    divergence: float = 0.0,
    local: Any = None,
    repulsion: Any = None,
    mass: float | None = None,
    recoil_threshold: float = 10.0,
    seed: int = 0,
    device: str = "cpu",
    log: Any = None,
    progress: Any = None,
    cancel: CancelToken | None = None,
) -> IonRanges:
    """Shoot ions into a target one by one and follow each until it stops or
    leaves. Every ion meets an undamaged target.

    Parameters
    ----------
    target : System, Layer or sequence
        The atoms, with an ``element`` column, whose first two box vectors lie
        in the surface. The ions come from the side where the third vector
        begins. A box periodic along that vector stands for a crystal without
        end, another for a film. A sequence of System is a set of frames, of
        which each ion meets one at random; a sequence of Layer is a stack
        from the surface down.
    ion : str
        The element of the ions.
    energy : float64 or array_like
        Kinetic energy in eV, one or (C,) one of each ion.
    count : int64
        Number of ions.
    stopping : mapping, ElectronicStopping or "lindhard-scharff"
        The electronic stopping of the ion in the target: for its element
        (energies, values), the energies in eV, rising, and the stopping
        powers in eV/Å, as ``ElectronicStopping`` takes them; linear in
        between and proportional to the velocity below the first energy. Or
        the formula of Lindhard and Scharff by its name.
    displacements : mapping or None
        For each element of the target the root mean square thermal
        displacement along one axis in Å, or the (3, 3) mean products of the
        displacements along the axes of the box in Å². None for atoms that
        are where they are, such as those of thermal frames.
    direction : tuple of float64 or array_like, optional
        The angle of the beam from the normal of the surface and its turn
        about it from the first box vector, in degrees, or (C, 2) those of
        each ion. Default (0, 0).
    divergence : float64, optional
        Standard deviation in degrees of the angle of an ion from the beam
        along each of two directions. Default 0.
    local : float64 or tuple, optional
        Let the stopping depend on the density of the electrons at the ion,
        with the same mean over the target: a power of the density, or
        (densities, factors), the densities in 1/Å³. Default None, the same
        everywhere.
    repulsion : mapping, optional
        For pairs of elements such as ``("B", "Si")``: (a, b), three numbers
        each, for the energy Z1 Z2 e² / r times the sum of a exp(-b r), b in
        1/Å; or (distances, energies), a table of four or more in Å and eV.
        Default None, for all pairs that of Ziegler, Biersack and Littmark.
    mass : float64, optional
        Mass of the ion in amu. Default that of its element.
    recoil_threshold : float64, optional
        The least energy in eV of an atom listed in ``recoils``. Default 10.
    seed : int64, optional
        Seed of the random numbers, not negative. Default 0.
    device : {"cpu", "cuda"}, optional
        Where the ions fly: on the processor, or on the GPU, NVIDIA's or
        AMD's, which is for many thousands of them. Default "cpu".
    log : str, os.PathLike or stream, optional
        Writes a line for each batch of ions, of at least 1000 and on the GPU
        of a million, to this file, which it overwrites, or to this stream.
        Default None, writing none.
    progress : callable, optional
        Called as ``progress(done, total)`` with the ions.
    cancel : CancelToken, optional
        Stops the run, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    IonRanges
        The ions, the atoms they hit, and profiles along the depth.

    Raises
    ------
    InvalidParameter
        For invalid options, a target that is not periodic along the surface,
        an energy beyond the stopping table or the limit of the formula, or
        ``device="cuda"`` without a GPU.
    MissingProperty
        If atoms have no element.
    Cancelled
        If cancelled.

    Warns
    -----
    UserWarning
        For an energy below 1000 eV.
    """
    layers = _layers(target)
    atomic_masses([ion])  # an element
    count = _whole("count", count, 1)
    energies = np.array(energy, dtype=float)
    if energies.ndim == 0:
        energies = np.full(count, float(energies))
    if energies.shape != (count,) or not (np.isfinite(energies) & (energies > 0)).all():
        raise InvalidParameter("energy must be positive, one value or one of each ion")
    if energies.min() < _LEAST_ENERGY:
        warnings.warn(
            f"below {_LEAST_ENERGY:g} eV the ions go too deep, as the atoms do not hold "
            "each other here: use MolecularDynamics with set_pka",
            stacklevel=2,
        )
    mass = float(atomic_masses([ion])[0]) if mass is None else _number("mass", mass)
    divergence = _number("divergence", divergence, zero=True)
    threshold = _number("recoil_threshold", recoil_threshold, zero=True)
    seed = _whole("seed", seed, 0)
    _gpu.resolve(device, "double")
    if device == "cuda":
        _gpu.cuda()  # refuses before any work where there is no GPU
    token = _native_token(cancel)
    made = _Target(
        layers, ion, mass, float(energies.max()), stopping, displacements, local,
        repulsion, seed, token, device,
    )  # fmt: skip
    positions, directions = _starts(made, count, direction, divergence, seed)
    writer = _Log(log)
    try:
        writer.title(f"ranges of {count} ions of {ion}")
        writer.comment(
            _on_gpu(made) or _machine(),
            f"energy {energies.min():g} to {energies.max():g} eV",
        )
        writer.columns(_COLUMNS)
        return _fly(
            made,
            positions,
            directions,
            energies,
            threshold,
            seed,
            writer,
            progress,
            token,
        )
    finally:
        writer.close()


def _fly(
    target: _Target,
    positions: np.ndarray,
    directions: np.ndarray,
    energies: np.ndarray,
    threshold: float,
    seed: int,
    writer: _Log,
    progress: Any,
    token: Any,
) -> IonRanges:
    count = len(energies)
    batch = max(_BATCH if target.device == "cpu" else _BATCH_GPU, -(-count // 100))
    numbers, fates, recoils, origins = [], [], [], []
    losses, width = None, 0.0
    sums = np.zeros(3)  # of stopped ions, their depths and the squares
    for first in range(0, count, batch):
        here = slice(first, first + batch)

        def shown(done, _, first=first):
            if progress is not None:
                progress(first + done, count)
            if token is not None and token.cancelled:
                raise Cancelled("the flights were cancelled")

        ends, fate, hit, origin, wide, new = target.kernel.run(
            seed=seed, first=first, positions=positions[here],
            directions=directions[here], energies=energies[here], threshold=threshold,
            progress=shown, cancel=token,
        )  # fmt: skip
        ends[:, :2] -= positions[here, :2]
        hit[:, :2] -= positions[origin[:, 0], :2]
        for store, values in zip(
            (numbers, fates, recoils, origins), (ends, fate, hit, origin)
        ):
            store.append(values)
        losses, width = _join(losses, width, new, wide)
        depth = ends[fate == 0, 2]
        sums += len(depth), depth.sum(), (depth**2).sum()
        stopped = max(sums[0], 1.0)
        mean = sums[1] / stopped
        every = np.concatenate(fates)
        writer.row(
            len(every), mean, math.sqrt(max(sums[2] / stopped - mean**2, 0.0) / stopped),
            float((every == 1).mean()), float((every == 2).mean()),
        )  # fmt: skip
    ends, fate = np.concatenate(numbers), np.concatenate(fates)
    hit, origin = np.concatenate(recoils), np.concatenate(origins)
    vector = pl.Array(pl.Float64, 3)
    ions = pl.DataFrame(
        {
            "fate": pl.Series(np.array(_FATES)[fate], dtype=pl.Enum(_FATES)),
            "x": ends[:, 0],
            "y": ends[:, 1],
            "depth": ends[:, 2],
            "energy": ends[:, 6],
            "direction": pl.Series(ends[:, 3:6], dtype=vector),
            "electronic": ends[:, 7],
            "nuclear": ends[:, 8],
            "path": ends[:, 9],
        }
    )
    names = np.array(target.elements)
    atoms = pl.DataFrame(
        {
            "ion": origin[:, 0],
            "layer": origin[:, 1],
            "atom": origin[:, 2],
            "element": pl.Series(names[origin[:, 3]], dtype=pl.String),
            "x": hit[:, 0],
            "y": hit[:, 1],
            "depth": hit[:, 2],
            "energy": hit[:, 6],
            "direction": pl.Series(hit[:, 3:6], dtype=vector),
        }
    )
    return IonRanges(
        ions=ions,
        recoils=atoms,
        energies=energies,
        thickness=target.thickness,
        worst_violation=float(ends[:, 10].max()),
        mean_violation=float(ends[:, 10].mean()),
        loss_width=width,
        losses=losses,
    )
