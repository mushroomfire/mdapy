# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The lifetime of a positron among atoms: its ground state in the potential of
superposed free atoms, and the rate at which it annihilates there."""

import functools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy import _core
from mdapy.calculators import _gpu
from mdapy.calculators._dft.calculator import BOHR, HARTREE
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import CancelToken, _native_token
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.properties._electronic import VolumetricField
from mdapy.properties._free_atoms import free_atom

# pi r_e^2 c with the classical radius of the electron, 1/ns times bohr^3: the
# rate in electrons of one density, half of them of the right spin
_RATE = 50.469704
# the enhancement and correlation of each functional: the number the kernel knows
# it by, and the factor of the gradient
_FUNCTIONALS = {
    "qmc-gga": (2, 0.063),
    "qmc": (2, 0.0),
    "ap-gga": (1, 0.22),
    "ap": (1, 0.0),
    "bn-gga": (0, 0.22),
    "bn": (0, 0.0),
}
# the tables of the atoms by the square root of the distance
_POINTS = 1024
# electrons per bohr^3 below which an atom ends
_LEAST = 1e-7
# the part of the spacing of the grid below which a nucleus is no nearer: without
# it the lifetime depends on whether a point lies on a nucleus
_NEAREST = 0.3
_STEPS = 1000
# of the residual in hartree, and in single precision at least this part of the
# kinetic energy of the shortest waves of the grid
_TOLERANCE = 1e-5
_ROUNDING = 1.5e-7
# Å from the wall of a region to the end of its box
_MARGIN = 0.5
# a slab of the box without atoms, wider than this in Å, is vacuum if this part of
# the positron is there
_EMPTY = 8.0
_THERE = 0.05


@dataclass(frozen=True, eq=False, repr=False)
class PositronLifetimeResult(Result):
    """The ground state of a positron among atoms and how fast it annihilates.

    Attributes
    ----------
    lifetime : float64
        The lifetime in ps.
    rate : float64
        The annihilation rate in 1/ns, 1000 over the lifetime.
    core : float64
        The part of the rate with electrons of the cores.
    elements : dict
        The part of the rate with the electrons of each element, by its
        symbol; the parts add up to 1.
    atoms : numpy.ndarray
        (N,) float64 the part of the rate with the electrons of each atom;
        the parts add up to 1.
    density : VolumetricField
        The density of the positron in Å⁻³, on a grid over the box, or over a
        cube around the region; its integral is 1.
    energy : float64
        The energy of the state in eV, from the potential far from a free
        atom: of use only to compare states of one calculation.
    functional : str
        The functional of the enhancement and the correlation.
    """

    lifetime: float
    rate: float
    core: float
    elements: dict[str, float]
    atoms: np.ndarray
    density: VolumetricField
    energy: float
    functional: str

    def columns(self) -> dict[str, np.ndarray]:
        """The part of the rate of each atom as the column ``annihilation``."""
        return {"annihilation": self.atoms}

    def __repr__(self) -> str:
        parts = ", ".join(f"{e} {100 * p:.1f} %" for e, p in self.elements.items())
        return (
            f"PositronLifetimeResult({self.lifetime:.1f} ps, {self.functional}: {parts}; "
            f"core {100 * self.core:.1f} %)"
        )


@functools.lru_cache(maxsize=None)
def _table(element: str, step: float) -> tuple[np.ndarray, float]:
    """The columns of the kernel for an element, with the derivatives by the
    index of the row, and the radius in bohr where the atom ends."""
    atom = free_atom(element)
    cutoff = atom.reach(_LEAST)
    # two more rows on either side for the derivatives; the functions of the root
    # of the distance go on evenly below 0
    roots = np.abs(np.arange(-2, _POINTS + 2) * step)
    radii = np.clip(roots**2, atom.r[0], atom.r[-1])
    values = np.empty((_POINTS, 6))
    for column, f in enumerate(atom.at(radii)):
        values[:, 2 * column] = f[2:-2]
        values[:, 2 * column + 1] = (8 * (f[3:-1] - f[1:-3]) - (f[4:] - f[:-4])) / 12
    return values, cutoff


def _tables(elements: tuple[str, ...]) -> tuple[np.ndarray, float, np.ndarray]:
    longest = max(free_atom(e).reach(_LEAST) for e in elements)
    # a few steps for all elements, that the tables are used again
    step = math.sqrt(math.ceil(longest / 4) * 4.0) / (_POINTS - 2)
    tables, cutoffs = zip(*(_table(e, step) for e in elements))
    return np.stack(tables), step, np.array(cutoffs)


def _count(least: float) -> int:
    """The smallest multiple of 4 not below least of the factors 2, 3, 5 and 7."""
    n = 4 * max(1, math.ceil(least / 4 - 1e-9))
    while True:
        k = n
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return n
        n += 4


def _positive(value: object, name: str) -> float:
    ok = isinstance(value, (int, float, np.integer, np.floating))
    if not ok or isinstance(value, bool) or not 0 < value < math.inf:
        raise InvalidParameter(f"{name} must be positive, not {value!r}")
    return float(value)


def _region(value: object, box: Box) -> tuple[np.ndarray, float]:
    try:
        center, radius = value  # type: ignore[misc]
        center = np.asarray(center, dtype=float)
    except (TypeError, ValueError):
        center, radius = np.zeros(0), 0.0
    if center.shape != (3,) or not np.isfinite(center).all():
        raise InvalidParameter(
            f"region is a point (3,) and a radius in Å, not {value!r}"
        )
    return center, _positive(radius, "the radius of region")


def _images_within(
    system: System, low: np.ndarray, high: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The atoms and their periodic images between two corners: the positions
    and the index of the atom of each."""
    box = system.box
    corners = np.array(
        [[(low, high)[(i >> d) & 1][d] for d in range(3)] for i in range(8)]
    )
    reach = box.to_fractional(corners)
    places = system["positions"]
    own = box.to_fractional(places)
    ranges = [
        range(
            math.floor(reach[:, d].min() - own[:, d].max()),
            math.ceil(reach[:, d].max() - own[:, d].min()) + 1,
        )
        if box.pbc[d] and len(own)
        else range(1)
        for d in range(3)
    ]
    found, which = [], []
    for i in ranges[0]:
        for j in ranges[1]:
            for k in ranges[2]:
                shifted = places + np.array([i, j, k]) @ box.matrix
                inside = np.flatnonzero(((shifted > low) & (shifted < high)).all(1))
                found.append(shifted[inside])
                which.append(inside)
    return np.concatenate(found), np.concatenate(which)


def _in_vacuum(system: System, field: VolumetricField) -> bool:
    """Whether a good part of the positron is in a slab of the box across which
    there are no atoms."""
    box = system.box
    places = system["positions"]
    fractions = box.to_fractional(places) % 1.0
    thickness = box.thickness
    for d in range(3):
        f = np.sort(fractions[:, d])
        gaps = np.diff(np.append(f, f[0] + 1.0))
        widest = int(np.argmax(gaps))
        if gaps[widest] * thickness[d] < _EMPTY:
            continue
        along = field.values.mean(tuple(k for k in range(3) if k != d))
        # from 2 Å off the atoms on either side
        rim = 2.0 / thickness[d]
        past = (np.arange(len(along)) / len(along) - f[widest] - rim) % 1.0
        if along[past < gaps[widest] - 2 * rim].sum() > _THERE * along.sum():
            return True
    return False


def positron_lifetime(
    system: System,
    *,
    functional: str = "qmc-gga",
    high_frequency_dielectric: float | None = None,
    region: tuple[ArrayLike, float] | None = None,
    spacing: float = 0.25,
    device: str = "cpu",
    precision: str = "mixed",
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> PositronLifetimeResult:
    """The lifetime of a positron in its ground state among the atoms of a
    system, with the electrons and the potential of superposed free atoms.

    The state is that of the least energy in the whole system: in a crystal it
    spreads over all of it, with an open volume it lies in the deepest trap.

    Parameters
    ----------
    system : System
        The atoms, with the column ``element`` (H to Lr), in a box periodic
        along its three vectors unless ``region`` is given.
    functional : str, optional
        The enhancement of the electron density at the positron and the energy
        of their correlation: "qmc-gga", of quantum Monte Carlo, with the
        gradient correction fitted to it, "qmc" without that correction;
        "ap-gga" of Arponen and Pajanne with the gradient correction of
        Barbiellini, "ap" without; "bn" of Boronski and Nieminen, "bn-gga"
        with that gradient correction. Default "qmc-gga".
    high_frequency_dielectric : float64, optional
        The dielectric constant of a semiconductor or insulator from its
        electrons alone, which weakens the last term of the enhancement of
        "bn" and "bn-gga"; not for the others. None for a metal.
    region : tuple, optional
        A point (3,) and a radius in Å: the positron is held in this sphere,
        to look at one trap of several. The sphere may reach over periodic
        boundaries. None for the whole box.
    spacing : float64, optional
        The largest distance of the points of the grid in Å. Default 0.25.
    device : str, optional
        "cpu", or "cuda" for a GPU of NVIDIA or AMD. Default "cpu".
    precision : str, optional
        "mixed" finds the state in single precision, "double" in double; the
        potential and the rate are in double precision in both. Default
        "mixed".
    progress : callable, optional
        Called as ``progress(done, most)`` after each step towards the state.
    cancel : CancelToken, optional
        Stops the calculation.

    Returns
    -------
    PositronLifetimeResult
        The lifetime, the parts of the atoms, elements and cores in the
        annihilation, and the density of the positron.

    Raises
    ------
    InvalidParameter
        For a system without the column ``element``, without atoms, with an
        element beyond Lr, or not periodic without ``region``; for an unknown
        functional, device or precision; for a dielectric constant below 1 or
        with a functional that has none; for a spacing or region out of
        range.
    CalculationFailed
        If the state does not converge.
    Cancelled
        If ``cancel`` was used.
    MemoryError
        If the grid does not fit into the memory of the GPU.

    Warns
    -----
    UserWarning
        If a good part of the positron is in a vacuum across the box, where
        free atoms do not describe it.
    """
    if functional not in _FUNCTIONALS:
        raise InvalidParameter(
            f"functional is one of {', '.join(_FUNCTIONALS)}, not {functional!r}"
        )
    form, gradient = _FUNCTIONALS[functional]
    screening = 1.0
    if high_frequency_dielectric is not None:
        value = _positive(high_frequency_dielectric, "high_frequency_dielectric")
        if form != 0:
            raise InvalidParameter(
                f"{functional} takes no high_frequency_dielectric; bn and bn-gga do"
            )
        if value < 1:
            raise InvalidParameter(
                f"high_frequency_dielectric is at least 1, not {value!r}"
            )
        screening = 1 - 1 / value
    if device not in _gpu.DEVICES:
        raise InvalidParameter(
            f"device is one of {', '.join(_gpu.DEVICES)}, not {device!r}"
        )
    if precision not in _gpu.PRECISIONS:
        raise InvalidParameter(
            f"precision is one of {', '.join(_gpu.PRECISIONS)}, not {precision!r}"
        )
    spacing = _positive(spacing, "spacing")
    if "element" not in system.table.columns:
        raise InvalidParameter("the system needs the column element")
    if len(system) == 0:
        raise InvalidParameter("the system has no atoms")
    box = system.box
    symbols = np.asarray(system["element"], dtype=str)
    elements, kinds = np.unique(symbols, return_inverse=True)
    tables, step, cutoffs = _tables(tuple(str(e) for e in elements))
    center, radius = np.zeros(3), 0.0
    if region is None:
        if not box.pbc.all():
            raise InvalidParameter(
                "the box must be periodic along its three vectors; give region to "
                "hold the positron in a sphere"
            )
        places = system["positions"]
        which = np.arange(len(system))
        grid = box
    else:
        center, radius = _region(region, box)
        half = radius + _MARGIN
        reach = half + cutoffs.max() * BOHR
        places, which = _images_within(system, center - reach, center + reach)
        if len(places) == 0:
            raise InvalidParameter("no atoms in or near region")
        grid = Box(2 * half * np.eye(3), origin=center - half)
    lengths = np.linalg.norm(grid.matrix, axis=1)
    counts = np.array([_count(x / spacing) for x in lengths], dtype=np.int32)
    token = _native_token(cancel)
    tolerance = _TOLERANCE
    if precision == "mixed":
        shortest = 0.5 * math.pi**2 * ((counts * BOHR / lengths) ** 2).sum()
        tolerance = max(tolerance, _ROUNDING * float(shortest))

    def report(done: int, most: int) -> None:
        if progress is not None:
            progress(done, most)
        if cancel is not None and cancel.cancelled:
            raise Cancelled("the calculation was cancelled")

    arguments = dict(
        counts=counts,
        cell=np.ascontiguousarray(grid.matrix) / BOHR,
        positions=np.ascontiguousarray((places - grid.origin) / BOHR),
        kinds=kinds[which].astype(np.int32),
        tables=tables,
        step=step,
        cutoffs=cutoffs,
        form=form,
        gradient=gradient,
        screening=screening,
        nearest=_NEAREST * float((lengths / counts).max()) / BOHR,
        center=(center - grid.origin) / BOHR,
        radius=radius / BOHR,
        images=region is None,
        tolerance=tolerance,
        steps=_STEPS,
        single=precision == "mixed",
    )
    if device == "cpu":
        run = _core.analysis.positron_state
        out = run(**arguments, progress=progress, cancel=token)
    else:
        out = _gpu.cuda().positron_state(
            **arguments,
            progress=None if progress is None and cancel is None else report,
        )
    density, shares, energy, residual, _, converged = out
    if not converged:
        raise CalculationFailed(
            f"the state of the positron did not converge: its residual stays at "
            f"{residual * HARTREE:.2g} eV"
        )
    rates = np.bincount(which, weights=shares[:, 0], minlength=len(system))
    total = float(rates.sum())
    atoms = rates / total
    by_element = np.bincount(kinds, weights=atoms)
    density /= BOHR**3
    field = VolumetricField(density, grid, "1/Å³")
    if region is None and _in_vacuum(system, field):
        warnings.warn(
            "much of the positron is in the vacuum of the box, where superposed "
            "free atoms do not describe it: use a region inside the material",
            stacklevel=2,
        )
    rate = _RATE * total
    return PositronLifetimeResult(
        lifetime=1000 / rate,
        rate=rate,
        core=float(shares[:, 1].sum()) / total,
        elements={str(e): float(p) for e, p in zip(elements, by_element)},
        atoms=atoms,
        density=field,
        energy=energy * HARTREE,
        functional=functional,
    )


@dataclass(frozen=True, eq=False, repr=False)
class PositronTrappingResult(Result):
    """The lifetime spectrum of positrons that defects trap: the number of
    those alive falls as Σ I exp(-t / τ).

    Attributes
    ----------
    lifetimes : numpy.ndarray
        (K + 1,) float64 the lifetimes τ in ps: of the positrons in the bulk,
        shortened by the trapping, then of each trap.
    intensities : numpy.ndarray
        (K + 1,) float64 the intensities I, of sum 1.
    mean : float64
        The mean lifetime in ps.
    trapped : numpy.ndarray
        (K,) float64 the part of the positrons that annihilates in each trap.
    """

    lifetimes: np.ndarray
    intensities: np.ndarray
    mean: float
    trapped: np.ndarray

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{t:.1f} ps {100 * i:.1f} %"
            for t, i in zip(self.lifetimes, self.intensities)
        )
        return f"PositronTrappingResult({parts}; mean {self.mean:.1f} ps)"


def positron_trapping(
    bulk: float, traps: ArrayLike, rates: ArrayLike
) -> PositronTrappingResult:
    """The lifetime spectrum by the standard trapping model: positrons start
    free in the bulk, traps capture them at constant rates and never let them
    go.

    Parameters
    ----------
    bulk : float64
        The lifetime in the bulk without traps in ps.
    traps : array_like
        (K,) float64 the lifetime in each kind of trap in ps.
    rates : array_like
        (K,) float64 the trapping rate of each kind in 1/ns: its specific
        trapping rate times its concentration.

    Returns
    -------
    PositronTrappingResult
        The lifetimes, the intensities and their mean.

    Raises
    ------
    InvalidParameter
        For lifetimes that are not positive, negative rates, numbers of traps
        and rates that differ, or a trap whose lifetime is that of the first
        component, where the two do not separate.
    """
    bulk = _positive(bulk, "bulk")
    times = np.atleast_1d(np.asarray(traps, dtype=float))
    capture = np.atleast_1d(np.asarray(rates, dtype=float))
    if times.ndim != 1 or not (np.isfinite(times) & (times > 0)).all():
        raise InvalidParameter("traps are positive lifetimes in ps")
    if capture.shape != times.shape:
        raise InvalidParameter(f"{len(times)} traps need as many rates")
    if not (np.isfinite(capture) & (capture >= 0)).all():
        raise InvalidParameter("rates are 0 or more, in 1/ns")
    first = 1000 / bulk + capture.sum()
    apart = first - 1000 / times
    if (np.abs(apart) < 1e-9 * first).any():
        raise InvalidParameter(
            f"a trap has the lifetime of the first component, {1000 / first:.4g} ps"
        )
    intensities = capture / apart
    trapped = capture / first
    return PositronTrappingResult(
        lifetimes=np.append(1000 / first, times),
        intensities=np.append(1 - intensities.sum(), intensities),
        mean=float((1000 + capture @ times) / first),
        trapped=trapped,
    )
