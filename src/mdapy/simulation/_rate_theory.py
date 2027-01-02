# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Cluster dynamics, the mean-field rate theory of vacancies, interstitials and their
clusters in one place of a crystal under irradiation or during annealing.

Inside, sizes carry a sign: +n for n interstitials, -n for n vacancies. Every reaction
of a mobile cluster m with a cluster x follows one rule with the energies of formation F,

    K / Omega [c_m c_x - c_(m+x) exp(-(F_m + F_x - F_(m+x)) / kT)] / (1 + delta_mx),

so that recombination, absorption and emission keep detailed balance. Large sizes form
classes with two unknowns each, the number of clusters and the first moment of their sizes
(Golubov, Ovcharenko, Barashev and Singh 2001, here for mobile clusters of any size). The
kernel in src/cpp/rate_theory goes through the time; this module computes which reactions
there are and how fast."""

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy import _core, units
from mdapy.core.result import Result
from mdapy.core.threads import CancelToken, _native_token
from mdapy.errors import CalculationFailed, InvalidParameter

_KINDS = ("vacancies", "interstitials")
_PER_PS = 1e12  # 1/ps in 1/s
_MAX_CLASSES = 100_000
_MAX_STEPS = 200_000
_TIMES = 60  # saved in a stage unless the times are given
_LOST = 1e-3  # part of the defects in clusters that may outgrow the largest size
_NEGATIVE = 5e-3  # part of the clusters that may be negative before a warning


def _number(name: str, value: Any, *, zero: bool = False) -> float:
    good = (
        not isinstance(value, bool)
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(value)
        and (value >= 0 if zero else value > 0)
    )
    if not good:
        least = "a number of at least 0" if zero else "a positive number"
        raise InvalidParameter(f"{name} must be {least}, not {value!r}")
    return float(value)


def _array(name: str, values: Any) -> np.ndarray:
    try:
        out = np.array(values, np.float64, ndmin=1)
    except (TypeError, ValueError):
        out = np.empty((0, 0))
    if out.ndim != 1 or not np.isfinite(out).all():
        raise InvalidParameter(f"{name} must be finite numbers, not {values!r}")
    out.flags.writeable = False
    return out


def capillary_law(
    surface_energy: float, volume: float
) -> Callable[[np.ndarray], np.ndarray]:
    """The energy of a spherical void from the energy of its surface, to continue a table
    of energies as the ``law`` of ``DefectClusters``.

    Parameters
    ----------
    surface_energy : float64
        Energy of the surface in J/m², as
        ``mdapy.properties.defects.surface_energy`` returns it, averaged over the
        surfaces of the void.
    volume : float64
        Volume of an atom in Å³.

    Returns
    -------
    callable
        ``law(sizes)``, the energies in eV of voids of (K,) float64 numbers of vacancies.
    """
    gamma = _number("surface_energy", surface_energy) / units.EV_PER_A2_TO_J_PER_M2
    area = (36 * np.pi) ** (1 / 3) * _number("volume", volume) ** (2 / 3)

    def law(sizes: np.ndarray) -> np.ndarray:
        return gamma * area * sizes ** (2 / 3)

    return law


def loop_law(
    shear_modulus: float,
    poisson_ratio: float,
    burgers: float,
    volume: float,
    core_radius: float,
    *,
    fault_energy: float = 0.0,
) -> Callable[[np.ndarray], np.ndarray]:
    """The energy of a circular prismatic dislocation loop in an isotropic elastic crystal,
    to continue a table of energies as the ``law`` of ``DefectClusters``.

    Parameters
    ----------
    shear_modulus : float64
        Shear modulus in GPa.
    poisson_ratio : float64
        Poisson's ratio, above -1 and below 0.5.
    burgers : float64
        Length of the Burgers vector in Å.
    volume : float64
        Volume of an atom in Å³.
    core_radius : float64
        Cutoff radius of the core in Å. It can be fitted to computed energies of loops.
    fault_energy : float64, optional
        Energy of the stacking fault inside the loop in J/m². Default 0, a perfect loop.

    Returns
    -------
    callable
        ``law(sizes)``, the energies in eV of loops of (K,) float64 numbers of defects.
    """
    mu = _number("shear_modulus", shear_modulus) * units.GPA_TO_EV_PER_A3
    b, omega = _number("burgers", burgers), _number("volume", volume)
    core = _number("core_radius", core_radius)
    fault = _number("fault_energy", fault_energy, zero=True)
    fault /= units.EV_PER_A2_TO_J_PER_M2
    nu = float(poisson_ratio)
    if not -1 < nu < 0.5:
        raise InvalidParameter(
            f"poisson_ratio must lie between -1 and 0.5, not {poisson_ratio!r}"
        )

    def law(sizes: np.ndarray) -> np.ndarray:
        radius = np.sqrt(sizes * omega / (np.pi * b))
        line = mu * b**2 / (4 * np.pi * (1 - nu)) * (np.log(4 * radius / core) - 1)
        return 2 * np.pi * radius * line + np.pi * radius**2 * fault

    return law


@dataclass(frozen=True, eq=False)
class DefectClusters:
    """The clusters of vacancies or of interstitials of ``cluster_dynamics``.

    Parameters
    ----------
    energies : array_like
        (K,) float64 formation energies in eV of the clusters of 1, 2, ..., K defects,
        from the perfect crystal. Free energies may be given instead.
    prefactors : float64 or array_like
        Prefactor of the diffusion coefficient of each mobile size in Å²/ps, or one for
        all of them. 1 Å²/ps is 1e-8 m²/s.
    barriers : array_like
        (M,) float64 migration energies in eV of the clusters of 1, ..., M defects, which
        move. Larger ones stay where they are.
    law : callable, optional
        Energies of the clusters larger than K: ``law(sizes)`` gets a (J,) float64 array
        of sizes, also between whole numbers, and returns their energies in eV. A constant
        is added so that it joins the table. Examples are ``capillary_law`` and
        ``loop_law``. Default None, where no cluster is larger than K.
    production : array_like, optional
        (J,) float64 numbers of clusters of 1, ..., J defects that one displaced atom
        leaves behind. Default none.
    shape : str, optional
        ``"sphere"`` (default) or ``"loop"``, a flat dislocation loop from 2 defects on.
    burgers : float64, optional
        Length of the Burgers vector of the loops in Å. Needed for ``"loop"``.
    efficiency : tuple of float64, optional
        Factors on the absorption of vacancies and of interstitials by clusters of 2 and
        more defects. Default (1.0, 1.0).
    largest : int64, optional
        Largest number of defects in a cluster. Default 1000000 with a ``law``, else K.
        Two mobile clusters that are larger together do not react, so that the defects
        never cluster with 1.

    Raises
    ------
    mdapy.errors.InvalidParameter
        For values that do not fit each other.
    """

    energies: ArrayLike
    prefactors: ArrayLike
    barriers: ArrayLike
    law: Callable[[np.ndarray], ArrayLike] | None = None
    production: ArrayLike = ()
    shape: str = "sphere"
    burgers: float | None = None
    efficiency: tuple[float, float] = (1.0, 1.0)
    largest: int | None = None

    def __post_init__(self):
        def put(name, value):
            object.__setattr__(self, name, value)

        energies = _array("energies", self.energies)
        barriers = _array("barriers", self.barriers)
        prefactors = _array("prefactors", self.prefactors)
        production = _array("production", self.production)
        if energies.size == 0:
            raise InvalidParameter(
                "energies must hold that of a single defect at least"
            )
        if self.law is not None and not callable(self.law):
            raise InvalidParameter(f"law must be a function or None, not {self.law!r}")
        largest = self.largest
        if largest is None:
            largest = energies.size if self.law is None else 1_000_000
        if isinstance(largest, bool) or not isinstance(largest, (int, np.integer)):
            raise InvalidParameter(f"largest must be an integer, not {self.largest!r}")
        if largest < 1 or (self.law is None and largest > energies.size):
            raise InvalidParameter(
                f"largest must lie between 1 and the {energies.size} sizes of energies, "
                f"or a law must continue them, not {largest}"
            )
        if barriers.size > largest or (
            self.law is None and barriers.size > energies.size
        ):
            raise InvalidParameter("barriers has more sizes than there are clusters")
        if (barriers < 0).any():
            raise InvalidParameter("barriers must not be negative")
        if prefactors.size == 1:
            prefactors = np.full(barriers.size, prefactors[0])
            prefactors.flags.writeable = False
        if prefactors.size != barriers.size or (prefactors <= 0).any():
            raise InvalidParameter(
                "prefactors must be one positive number, or one for each of barriers"
            )
        if production.size > largest or (production < 0).any():
            raise InvalidParameter(
                "production must hold no negative number and no size above largest"
            )
        if self.shape not in ("sphere", "loop"):
            raise InvalidParameter(
                f'shape must be "sphere" or "loop", not {self.shape!r}'
            )
        if self.shape == "loop":
            put("burgers", _number("burgers", self.burgers))
        elif self.burgers is not None:
            raise InvalidParameter('burgers is for the shape "loop"')
        put("efficiency", _two("efficiency", self.efficiency))
        put("energies", energies)
        put("barriers", barriers)
        put("prefactors", prefactors)
        put("production", production)
        put("largest", int(largest))


def _two(name: str, values: Any) -> tuple[float, float]:
    try:
        vacancies, interstitials = values
    except (TypeError, ValueError):
        raise InvalidParameter(
            f"{name} must be two numbers, for vacancies and interstitials, not {values!r}"
        ) from None
    return (
        _number(name, vacancies, zero=True),
        _number(name, interstitials, zero=True),
    )


@dataclass(frozen=True)
class Stage:
    """A part of the history of ``cluster_dynamics``: irradiation or annealing.

    Parameters
    ----------
    duration : float64
        In seconds.
    temperature : float64 or tuple of float64
        In K, or the first and the last one of a linear change.
    dose_rate : float64, optional
        Displacements per atom (dpa) in a second. Default 0, annealing.

    Raises
    ------
    mdapy.errors.InvalidParameter
        For a duration or a temperature that is not positive, or a negative dose rate.
    """

    duration: float
    temperature: float | tuple[float, float]
    dose_rate: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "duration", _number("duration", self.duration))
        rate = _number("dose_rate", self.dose_rate, zero=True)
        object.__setattr__(self, "dose_rate", rate)
        value = self.temperature
        if isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise InvalidParameter(
                    f"temperature must be a number or two of them, not {value!r}"
                )
            value = tuple(_number("temperature", t) for t in value)
        else:
            value = _number("temperature", value)
        object.__setattr__(self, "temperature", value)

    @property
    def _ends(self) -> tuple[float, float]:
        value = self.temperature
        return value if isinstance(value, tuple) else (value, value)


def _radius(clusters: DefectClusters, sizes: np.ndarray, volume: float) -> np.ndarray:
    """Radii in Å of clusters of `sizes` defects; single defects are spheres."""
    sphere = np.cbrt(3 * sizes * volume / (4 * np.pi))
    if clusters.shape == "sphere":
        return sphere
    loop = np.sqrt(sizes * volume / (np.pi * clusters.burgers))
    return np.where(sizes > 1.5, loop, sphere)


def _torus_capacity(radius: np.ndarray, tube: float) -> np.ndarray:
    """Capacity of a torus: the radius of the sphere that absorbs as much. A fit to
    boundary elements within 3e-4, exact for a point and for a thin ring."""
    a, b, c = 0.59749671, 1.3804242, 0.2151563
    x = radius / tube
    top = np.pi * x * (1 + b * x + 8 / np.pi * c * x**2)
    return np.pi * radius / np.log1p(top / (1 + a * x + c * x**2))


def _by_kind(sizes: np.ndarray, kinds: dict, values: Callable) -> np.ndarray:
    """values(clusters, sizes without sign) for each part of signed sizes, 0 for 0."""
    out = np.zeros(sizes.shape)
    for sign, clusters in kinds.items():
        here = sizes * sign > 0.25
        if clusters is not None and here.any():
            out[here] = values(clusters, np.abs(sizes[here]))
    return out


def _energies(clusters: DefectClusters, sizes: np.ndarray) -> np.ndarray:
    count = clusters.energies.size
    out = np.empty(sizes.shape)
    small = sizes <= count
    out[small] = clusters.energies[np.rint(sizes[small]).astype(np.int64) - 1]
    if not small.all():
        joined = np.append(sizes[~small], float(count))
        values = clusters.law(joined)
        try:
            values = np.asarray(values, np.float64)
        except (TypeError, ValueError):
            raise InvalidParameter(f"law must return numbers, not {values!r}") from None
        if values.shape != joined.shape or not np.isfinite(values).all():
            raise InvalidParameter(
                "law must return a finite energy for each of the sizes it gets"
            )
        out[~small] = clusters.energies[-1] + values[:-1] - values[-1]
    return out


class _Model:
    """The classes of sizes and the kernel of a set of parameters."""

    def __init__(
        self,
        vacancies: DefectClusters | None,
        interstitials: DefectClusters | None,
        *,
        volume: float,
        contact: float,
        recombination_distance: float,
        dislocation_density: float,
        dislocation_efficiency: tuple[float, float],
        grain_size: float | None,
        thickness: float | None,
        group_width: float,
    ):
        self.kinds = {-1: vacancies, 1: interstitials}
        self.volume, self.contact = volume, contact
        self.recombination_distance = recombination_distance
        present = {s: c for s, c in self.kinds.items() if c is not None}
        mobile = np.array(
            [-n for n in range(vacancies.barriers.size if vacancies else 0, 0, -1)]
            + list(range(1, (interstitials.barriers.size if interstitials else 0) + 1)),
            np.int64,
        )
        if mobile.size == 0:
            raise InvalidParameter("no cluster is mobile: give barriers")
        most = int(np.abs(mobile).max())
        edges = {
            s: _edges(c.largest, 4 * most + 12, group_width) for s, c in present.items()
        }
        low, high = [], []
        if -1 in edges:
            low.append(-edges[-1][1:][::-1])
            high.append(-(edges[-1][:-1] + 1)[::-1])
        if 1 in edges:
            low.append(edges[1][:-1] + 1)
            high.append(edges[1][1:])
        self.low, self.high = np.concatenate(low), np.concatenate(high)
        if self.low.size > _MAX_CLASSES:
            raise InvalidParameter(
                f"group_width {group_width} gives {self.low.size} classes of sizes, more "
                f"than {_MAX_CLASSES}: take a wider one or a smaller largest"
            )
        self.middle = self.low + (self.high - self.low) / 2
        self.count = (self.high - self.low + 1).astype(np.float64)
        self.deviation = np.sqrt((self.count**2 - 1) / 12)
        self.mobile = mobile
        self.still = ~np.isin(self.low, mobile)

        one = [c for m in mobile for c in [self.kinds[int(np.sign(m))]]]
        size = np.abs(mobile) - 1
        nodes = _core.rate_theory.reaction_nodes(self.low, self.high, mobile)
        node_mobile, node_from, node_to, node_size, node_weight = nodes
        pairs = self._pairs()
        production = np.zeros(self.low.size)
        for sign, clusters in present.items():
            made = np.arange(1, clusters.production.size + 1)
            where = self.find(sign * made)
            if (self.count[where] > 1).any():
                raise InvalidParameter(
                    "production goes to sizes that are grouped: its largest may be "
                    f"{4 * most + 12}"
                )
            production[where] = clusters.production
        energy = self.energy(mobile.astype(np.float64))
        if (energy <= 0).any():
            raise InvalidParameter(
                "the energies of mobile clusters must be positive: the perfect crystal "
                "would fill with them"
            )
        steps = mobile[node_mobile]
        absorption = np.empty(node_size.size)
        for m in mobile:
            here = steps == m
            absorption[here] = self.absorption(node_size[here], int(m))
        self.kernel = _core.rate_theory.RateEquations(
            low=self.low,
            high=self.high,
            mobile=mobile,
            prefactor=np.array([c.prefactors[i] for c, i in zip(one, size)]) * _PER_PS,
            barrier=np.array([c.barriers[i] for c, i in zip(one, size)]),
            energy=energy,
            line=dislocation_density
            * np.where(mobile < 0, *dislocation_efficiency).astype(np.float64),
            node_mobile=node_mobile,
            node_from=node_from,
            node_to=node_to,
            node_size=node_size,
            node_weight=node_weight,
            node_absorption=absorption,
            node_energy=self._released(
                steps.astype(np.float64), node_size, node_to >= -1
            ),
            **pairs,
            production=production,
            thickness=thickness or 0.0,
            radius=(grain_size or 0.0) / 2,
        )

    def find(self, sizes: np.ndarray) -> np.ndarray:
        """The class of each signed size, which must be there."""
        return np.searchsorted(self.low, sizes, side="right") - 1

    def energy(self, sizes: np.ndarray) -> np.ndarray:
        return _by_kind(sizes, self.kinds, _energies)

    def _released(self, mobile, sizes, back) -> np.ndarray:
        """Energy to take the mobile cluster out of what the two become."""
        out = np.zeros(sizes.size)
        m, x = mobile[back], sizes[back]
        out[back] = self.energy(m) + self.energy(x) - self.energy(m + x)
        return out

    def absorption(self, sizes: np.ndarray, m: int) -> np.ndarray:
        """4 pi times the capacity of clusters for the mobile size m, per atomic volume,
        in 1/Å²."""
        moving = np.cbrt(3 * abs(m) * self.volume / (4 * np.pi)) + self.contact

        def capacity(clusters, n):
            radius = _radius(clusters, n, self.volume)
            if clusters.shape == "sphere":
                return radius + moving
            ring = _torus_capacity(np.where(n > 1.5, radius, 1.0), moving)
            return np.where(n > 1.5, ring, radius + moving)

        out = _by_kind(sizes, self.kinds, capacity)
        # opposite defects closer than this recombine by themselves
        out = np.where(sizes * m < 0, np.maximum(out, self.recombination_distance), out)
        factor = _by_kind(
            sizes,
            self.kinds,
            lambda c, n: np.where(n > 1.5, c.efficiency[0 if m < 0 else 1], 1.0),
        )
        return 4 * np.pi * out * factor / self.volume

    def _pairs(self) -> dict[str, np.ndarray]:
        """The reactions of two mobile clusters."""
        first, second = np.triu_indices(self.mobile.size)
        a, b = self.mobile[first], self.mobile[second]
        # two whose sum is larger than any cluster do not react
        keep = (a + b >= min(self.low[0], 0)) & (a + b <= max(self.high[-1], 0))
        first, second, a, b = first[keep], second[keep], a[keep], b[keep]
        x, y = a.astype(np.float64), b.astype(np.float64)
        absorbed = [
            np.array(
                [self.absorption(q[i : i + 1], int(m))[0] for i, m in enumerate(p)]
            )
            for p, q in ((a, y), (b, x))
        ]
        return {
            "pair_first": first.astype(np.int32),
            "pair_second": second.astype(np.int32),
            "pair_to": np.where(a + b == 0, -1, self.find(a + b)).astype(np.int32),
            "pair_first_absorption": absorbed[0].astype(np.float64),
            "pair_second_absorption": absorbed[1].astype(np.float64),
            "pair_energy": self._released(x, y, np.ones(x.size, bool)),
        }


def _edges(largest: int, singles: int, width: float) -> np.ndarray:
    """The last size of each class from 0: single sizes up to `singles`, then classes a
    `width` of their size wide."""
    edges = [0]
    while edges[-1] < largest and len(edges) <= _MAX_CLASSES + 1:
        n = edges[-1]
        step = 1 if n < singles else max(1, int(width * n))
        edges.append(min(n + step, largest))
    return np.array(edges, np.int64)


@dataclass(frozen=True)
class RateTheoryResult(Result):
    """The outcome of ``cluster_dynamics``. Concentrations are per atom of the crystal.
    The sizes form C classes: one size each for small clusters, several for large ones.

    Attributes
    ----------
    times : numpy.ndarray
        (T,) float64 times in s. The first is the start.
    doses : numpy.ndarray
        (T,) float64 doses in dpa.
    temperatures : numpy.ndarray
        (T,) float64 temperatures in K.
    smallest : numpy.ndarray
        (C,) int64 first size of each class, rising: n interstitials are n, n vacancies
        are -n.
    largest : numpy.ndarray
        (C,) int64 last size of each class.
    numbers : numpy.ndarray
        (T, C) float64 clusters of each class per atom.
    contents : numpy.ndarray
        (T, C) float64 vacancies or interstitials in the clusters of each class per atom.
    produced, absorbed, outgrown : numpy.ndarray
        (T, 2) float64 vacancies and interstitials per atom from the start: made by the
        irradiation, lost at the dislocations and surfaces (below 0 where these
        emitted more), and in clusters that outgrew the largest size.
    negative_share : numpy.ndarray
        (T,) float64 part of the immobile clusters whose number is negative, an error of
        classes that are too wide.
    vacancies, interstitials : DefectClusters or None
        The clusters that were given.
    volume : float64
        Volume of an atom in Å³.
    """

    times: np.ndarray
    doses: np.ndarray
    temperatures: np.ndarray
    smallest: np.ndarray
    largest: np.ndarray
    numbers: np.ndarray
    contents: np.ndarray
    produced: np.ndarray
    absorbed: np.ndarray
    outgrown: np.ndarray
    negative_share: np.ndarray
    vacancies: DefectClusters | None
    interstitials: DefectClusters | None
    volume: float

    def _part(self, kind: str, minimum: int) -> tuple[DefectClusters, ...]:
        """The clusters of a kind, their classes, and the numbers and contents from a
        size on: (T, K) both."""
        if kind not in _KINDS:
            raise InvalidParameter(f"kind must be one of {_KINDS}, not {kind!r}")
        if (
            isinstance(minimum, bool)
            or not isinstance(minimum, (int, np.integer))
            or minimum < 1
        ):
            raise InvalidParameter(
                f"minimum must be an integer of at least 1, not {minimum!r}"
            )
        clusters = getattr(self, kind)
        if clusters is None:
            raise InvalidParameter(f"the run had no {kind}")
        sign = -1 if kind == "vacancies" else 1
        here = self.smallest * sign > 0
        ends = np.sort(np.abs(np.stack([self.smallest, self.largest]))[:, here], axis=0)
        order = np.argsort(ends[0])
        low, high = ends[:, order]
        numbers = self.numbers[:, here][:, order].copy()
        contents = self.contents[:, here][:, order].copy()
        cut = (low < minimum) & (high >= minimum)
        for k in np.flatnonzero(cut):  # part of a class, linear in the size
            n, middle = high[k] - low[k] + 1, (low[k] + high[k]) / 2
            slope = (contents[:, k] - middle * numbers[:, k]) / (n * (n**2 - 1) / 12)
            x = np.arange(minimum, high[k] + 1)
            each = numbers[:, k, None] / n + slope[:, None] * (x - middle)
            numbers[:, k], contents[:, k] = each.sum(1), each @ x
        gone = high < minimum
        numbers[:, gone] = contents[:, gone] = 0.0
        return clusters, low, high, numbers, contents

    def density(self, kind: str, minimum: int = 1) -> np.ndarray:
        """Clusters of a kind per volume.

        Parameters
        ----------
        kind : str
            ``"vacancies"`` or ``"interstitials"``.
        minimum : int64, optional
            Smallest size counted, such as that of a cluster a microscope can see.
            Default 1.

        Returns
        -------
        numpy.ndarray
            (T,) float64 in 1/Å³.
        """
        return self._part(kind, minimum)[3].sum(axis=1) / self.volume

    def swelling(self, minimum: int = 2) -> np.ndarray:
        """The volume of the clusters of vacancies over that of the crystal.

        Parameters
        ----------
        minimum : int64, optional
            Smallest size counted. Default 2.

        Returns
        -------
        numpy.ndarray
            (T,) float64, 0.01 for 1 %.
        """
        return self._part("vacancies", minimum)[4].sum(axis=1)

    def mean_radius(self, kind: str, minimum: int = 2) -> np.ndarray:
        """The mean radius of the clusters of a kind.

        Parameters
        ----------
        kind : str
            ``"vacancies"`` or ``"interstitials"``.
        minimum : int64, optional
            Smallest size counted. Default 2.

        Returns
        -------
        numpy.ndarray
            (T,) float64 in Å, NaN where there is no such cluster.
        """
        clusters, low, high, numbers, contents = self._part(kind, minimum)
        # linear between the ends of a class
        low, high = np.maximum(low, minimum), np.maximum(high, minimum)
        radii = _radius(clusters, low, self.volume)
        slope = (_radius(clusters, high, self.volume) - radii) / np.maximum(
            high - low, 1
        )
        total = numbers.sum(axis=1)
        mean = np.full(total.size, np.nan)
        summed = numbers @ (radii - slope * low) + contents @ slope
        return np.divide(summed, total, out=mean, where=total > 0)

    def distribution(self, kind: str, index: int = -1) -> tuple[np.ndarray, np.ndarray]:
        """How the radii of the clusters of a kind are distributed at one time.

        Parameters
        ----------
        kind : str
            ``"vacancies"`` or ``"interstitials"``.
        index : int64, optional
            Index into ``times``. Default -1, the end.

        Returns
        -------
        tuple of numpy.ndarray
            (K,) float64 radii in Å of the classes from 2 defects on, and (K,) float64
            clusters per volume and per Å of the radius, in 1/Å⁴.
        """
        clusters, low, high, numbers, _ = self._part(kind, 2)
        low, high, numbers = low[1:], high[1:], numbers[index, 1:]
        edges = _radius(
            clusters, np.append(low - 0.5, high[-1:] + 0.5) + 1e-9, self.volume
        )
        if clusters.shape == "loop" and edges.size:  # the lower edge of the first loop
            edges[0] = np.sqrt(1.5 * self.volume / (np.pi * clusters.burgers))
        radii = _radius(clusters, (low + high) / 2, self.volume)
        return radii, numbers / np.diff(edges) / self.volume if low.size else numbers


def _initial(initial: Any, model: _Model) -> np.ndarray:
    """(C, 2) the number and the moment of each class at the start."""
    state = np.zeros((model.low.size, 2))
    if initial is None:
        return state
    if isinstance(initial, RateTheoryResult):
        if not (
            np.array_equal(initial.smallest, model.low)
            and np.array_equal(initial.largest, model.high)
        ):
            raise InvalidParameter(
                "initial is a result with other classes of sizes: give the same largest, "
                "number of barriers and group_width"
            )
        state[:, 0] = initial.numbers[-1]
        content = np.sign(model.middle) * initial.contents[-1]
        wide = model.count > 1
        state[wide, 1] = (content - model.middle * state[:, 0])[wide]
        state[wide, 1] /= model.deviation[wide]
        return state
    if not isinstance(initial, Mapping):
        raise InvalidParameter(
            "initial must be concentrations by signed size or a RateTheoryResult, not "
            f"{type(initial).__name__}"
        )
    for size, value in initial.items():
        known = isinstance(size, (int, np.integer)) and not isinstance(size, bool)
        if not known or size == 0 or not model.low[0] <= size <= model.high[-1]:
            raise InvalidParameter(
                "the sizes of initial must be whole numbers, n for interstitials and -n "
                f"for vacancies, up to the largest clusters, not {size!r}"
            )
        value = _number(f"initial[{size}]", value, zero=True)
        k = int(model.find(np.array([size]))[0])
        state[k, 0] += value
        if model.count[k] > 1:
            state[k, 1] += value * (size - model.middle[k]) / model.deviation[k]
    return state


def _saved_times(stages: Sequence[Stage], times: ArrayLike | None) -> list[np.ndarray]:
    """The times to save in each stage from its start; the last is its end."""
    out = []
    if times is not None:
        times = _array("times", times)
        total = sum(stage.duration for stage in stages)
        if (np.diff(times) <= 0).any() or (
            times.size and not (0 < times[0] and times[-1] <= total * (1 + 1e-12))
        ):
            raise InvalidParameter(
                f"times must rise from above 0 to at most the {total} s of the stages"
            )
    start = 0.0
    for stage in stages:
        if times is not None:
            here = times - start
            here = here[(here > 0) & (here < stage.duration * (1 - 1e-12))]
        elif stage._ends[0] == stage._ends[1]:
            here = np.geomspace(1e-6 * stage.duration, stage.duration, _TIMES)[:-1]
        else:
            here = np.linspace(0, stage.duration, _TIMES + 1)[1:-1]
        out.append(np.append(here, stage.duration))
        start += stage.duration
    return out


def _history(vacancies: Any, interstitials: Any, stages: Any) -> list[Stage]:
    """The stages as a list, once they and the clusters are of the right kind."""
    for name, value in zip(_KINDS, (vacancies, interstitials)):
        if value is not None and not isinstance(value, DefectClusters):
            raise InvalidParameter(f"{name} must be a DefectClusters or None")
    stages = [stages] if isinstance(stages, Stage) else list(stages)
    if not stages or not all(isinstance(stage, Stage) for stage in stages):
        raise InvalidParameter("stages must be a Stage or a sequence of them")
    return stages


def _check_production(
    vacancies: DefectClusters | None, interstitials: DefectClusters | None
) -> None:
    made = [
        0.0
        if clusters is None
        else float(clusters.production @ np.arange(1, clusters.production.size + 1))
        for clusters in (vacancies, interstitials)
    ]
    if max(made) == 0 or abs(made[0] - made[1]) > 1e-3 * max(made):
        raise InvalidParameter(
            "production must leave as many vacancies as interstitials for each "
            f"displaced atom, and some, not {made[0]:g} and {made[1]:g}"
        )


def cluster_dynamics(
    vacancies: DefectClusters | None,
    interstitials: DefectClusters | None,
    stages: Stage | Sequence[Stage],
    *,
    volume: float,
    contact: float = 0.0,
    recombination_distance: float = 0.0,
    dislocation_density: float = 0.0,
    dislocation_efficiency: tuple[float, float] = (1.0, 1.0),
    grain_size: float | None = None,
    thickness: float | None = None,
    initial: Mapping[int, float] | RateTheoryResult | None = None,
    times: ArrayLike | None = None,
    tolerance: float = 1e-4,
    group_width: float = 0.03,
    progress: Callable[[int, int], Any] | None = None,
    cancel: CancelToken | None = None,
) -> RateTheoryResult:
    """Follow clusters of vacancies and interstitials under irradiation or during
    annealing, in the mean field of all others.

    Parameters
    ----------
    vacancies : DefectClusters or None
        Vacancies and their clusters, None for none.
    interstitials : DefectClusters or None
        Interstitials and their clusters, None for none.
    stages : Stage or sequence of Stage
        Duration, temperature and dose rate of each part of the history.
    volume : float64
        Volume of an atom in Å³.
    contact : float64, optional
        Distance in Å between the surfaces of two clusters at which they react.
        Default 0.
    recombination_distance : float64, optional
        Distance in Å within which a vacancy and an interstitial recombine by themselves,
        the least distance of reaction between opposite clusters. Default 0.
    dislocation_density : float64, optional
        Length of dislocations per volume in 1/Å²; 1e14 m⁻² is 1e-6. Default 0.
    dislocation_efficiency : tuple of float64, optional
        Efficiency with which dislocations absorb vacancies and interstitials.
        Default (1.0, 1.0).
    grain_size : float64, optional
        Diameter in Å of the grain whose boundary absorbs defects. Default none.
    thickness : float64, optional
        Thickness in Å of the foil whose two surfaces absorb defects. Default none.
    initial : mapping of int64 to float64, or RateTheoryResult, optional
        Clusters per atom at the start by signed size, such as ``{-1: 1e-5}`` for
        vacancies, or a former result to go on from. Default the perfect crystal.
    times : array_like, optional
        (T,) float64 times in s from the start at which the state is kept, besides
        the start and the end of each stage. Default 60 in each stage, from a millionth of
        its duration in equal ratios, or in equal steps where the temperature changes.
    tolerance : float64, optional
        Relative error that a step in time may make. Default 1e-4.
    group_width : float64, optional
        Width of the classes of large clusters over their size. Default 0.03.
    progress : callable, optional
        Called as ``progress(done, total)`` with the thousandths of the stages.
    cancel : CancelToken, optional
        Stops the run, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    RateTheoryResult
        Concentrations of the clusters at each time.

    Raises
    ------
    mdapy.errors.InvalidParameter
        For values that do not fit each other.
    mdapy.errors.CalculationFailed
        If clusters outgrow their largest size, or the steps in time become too many or
        too small.
    mdapy.errors.Cancelled
        If cancelled.

    Warns
    -----
    UserWarning
        If the classes are so wide that numbers of clusters become negative.
    """
    stages = _history(vacancies, interstitials, stages)
    if any(stage.dose_rate for stage in stages):
        _check_production(vacancies, interstitials)
    for name, value in (("grain_size", grain_size), ("thickness", thickness)):
        if value is not None:
            _number(name, value)
    width = _number("group_width", group_width)
    tolerance = _number("tolerance", tolerance)
    if width > 1 or tolerance > 0.1:
        raise InvalidParameter(
            f"group_width must be at most 1 and tolerance at most 0.1, not {group_width!r} "
            f"and {tolerance!r}"
        )
    saved = _saved_times(stages, times)
    volume = _number("volume", volume)
    model = _Model(
        vacancies,
        interstitials,
        volume=volume,
        contact=_number("contact", contact, zero=True),
        recombination_distance=_number(
            "recombination_distance", recombination_distance, zero=True
        ),
        dislocation_density=_number(
            "dislocation_density", dislocation_density, zero=True
        ),
        dislocation_efficiency=_two("dislocation_efficiency", dislocation_efficiency),
        grain_size=grain_size,
        thickness=thickness,
        group_width=width,
    )
    state = _initial(initial, model)
    most = [0.0, 0.0]
    token = _native_token(cancel)

    accounts = np.zeros(6)
    rows = [np.concatenate([state.ravel(), accounts])[None]]
    clock, dose, temperature = [np.zeros(1)], [np.zeros(1)], [stages[0]._ends[:1]]
    for index, (stage, here) in enumerate(zip(stages, saved)):
        shown = None
        if progress is not None:

            def shown(done, total, index=index):
                progress(index * total + done, len(stages) * total)

        state, accounts, table, outcome, reached, steps, _ = model.kernel.run(
            state=state,
            accounts=accounts,
            duration=stage.duration,
            temperatures=stage._ends,
            dose_rate=stage.dose_rate,
            times=here,
            tolerance=tolerance,
            max_steps=_MAX_STEPS,
            progress=shown,
            cancel=token,
        )
        if outcome:
            what = (
                f"more than {_MAX_STEPS} steps are needed"
                if outcome == 1
                else "the steps in time became too small"
            )
            raise CalculationFailed(
                f"{what}: stage {index + 1} stopped at {reached:.6g} s of "
                f"{stage.duration:.6g} s. Check energies and barriers for values that "
                "make a cluster unstable, or try another tolerance or group_width"
            )
        rows.append(table)
        clock.append(clock[-1][-1] + here)
        dose.append(dose[-1][-1] + stage.dose_rate * here)
        first, last = stage._ends
        temperature.append(first + (last - first) * (here / stage.duration))
        # the content of each kind, and what left it beyond the largest size
        part = table[:, :-6].reshape(len(table), -1, 2)
        part = np.abs(model.middle * part[:, :, 0] + model.deviation * part[:, :, 1])
        for k, kind in enumerate(_KINDS):
            here = part[:, model.low < 0] if k == 0 else part[:, model.low > 0]
            most[k] = max(
                most[k], (here.sum(axis=1) + np.abs(table[:, 4 - 6 + k])).max()
            )
            if accounts[4 + k] > _LOST * most[k]:
                raise CalculationFailed(
                    f"clusters of {kind} outgrew the largest size in stage {index + 1}, "
                    f"with more than {_LOST:g} of what they hold: give a larger largest"
                )
    table = np.concatenate(rows)
    states = table[:, :-6].reshape(len(table), -1, 2)
    numbers = states[:, :, 0].copy()
    still = numbers[:, model.still]
    amount = np.abs(still).sum(axis=1)
    share = np.divide(
        np.maximum(-still, 0).sum(axis=1),
        amount,
        out=np.zeros(len(table)),
        where=amount > 0,
    )
    if share.max() > _NEGATIVE:
        warnings.warn(
            f"{share.max():.1%} of the clusters have a negative number: the classes of "
            f"large sizes are too wide. Give a group_width below {width:g}",
            UserWarning,
            stacklevel=2,
        )
    sign = np.sign(model.middle)
    return RateTheoryResult(
        times=np.concatenate(clock),
        doses=np.concatenate(dose),
        temperatures=np.concatenate(temperature),
        smallest=model.low,
        largest=model.high,
        numbers=numbers,
        contents=sign * (model.middle * numbers + model.deviation * states[:, :, 1]),
        produced=table[:, -6:-4].copy(),
        absorbed=table[:, -4:-2].copy(),
        outgrown=table[:, -2:].copy(),
        negative_share=share,
        vacancies=vacancies,
        interstitials=interstitials,
        volume=volume,
    )
