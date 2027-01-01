# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Phases of an alloy of two elements in equilibrium, from molecular dynamics
with changes of element at constant pressure.

Everything is per atom: b = 1/kT, x the fraction of B, mu the chemical potential
of B minus that of A with the part of the masses, h the enthalpy and g the free
energy. With m = b mu and f = b (g - mu x),

    df = h db - x dm,

and two phases are in equilibrium where their f are equal at one b and one m.

The f of a phase starts from a perfect crystal of known free energy g0 and
fraction x0, at a mu where only the fraction c of the atoms differs from it:
f = b (g0 - mu x0) - c, the wrong atoms a dilute gas (the low-temperature
expansion of van de Walle and Asta, Modelling Simul. Mater. Sci. Eng. 10, 521
(2002)). From there mu is integrated over x. Along the temperature, two phases
in equilibrium are followed by their difference of f (_Path)."""

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.calculators._base import Calculator
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.elements import SYMBOLS
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.properties._free_energy import FreeEnergyResult, _Progress
from mdapy.properties._virtual_change import chemical_potential_difference
from mdapy.simulation._controls import ChangeElements
from mdapy.simulation._dynamics import MolecularDynamics
from mdapy.simulation.monte_carlo._kmc import _count, _positive
from mdapy.simulation.monte_carlo._semi_grand import _check_potential

_BAROSTATS = ("iso", "aniso", "tri")
# fewer atoms than this hold no phase
_FEWEST = 100
# the fraction of wrong atoms aimed at in a pure crystal, the next lower ones
# where there come more than are allowed, and the most that are: the next order
# is then about 2e-3 kT, and 4e-4 kT at 0.3 % (an ordered lattice gas, every state);
# where all come in pairs, which count twice, it is half of their number
_DILUTE = (4e-3, 1e-3, 2.5e-4)
_MOST_UNLIKE = 0.01
# the least distance of a fraction asked for from that of the crystal
_NEAREST = 0.01
# a fraction held misses its target by more than this: the guess of the chemical
# potential is corrected and the alloy equilibrated again, so many times at most
_MISSED, _CORRECTIONS = 2e-3, 5
# a held fraction with fewer atoms than this of an element has a slope that is
# off by more than about 2 meV, as it is exact for large systems only
_SCARCE = 10
# of the changes drawn each time, for each atom
_SHARE = 5
# steps between records of the energy, frames for the mean places, and blocks for
# the errors
_RECORD, _FRAMES, _BLOCKS = 10, 40, 10
# a crystal is lost when the mean places of its atoms have moved by more than this
# part of the nearest distance (root mean square, without the drift), or when its
# cell has changed its shape by more than this. Measured: crystals that stay have less
# than 0.04 and 0.01 up to near their melting, bcc ones that turn into fcc or hcp more
# than 0.11 and, in a box that can, 0.09
_MOVED, _SHEARED = 0.08, 0.05
# two phases closer than this many errors of their distance are one
_ONE_PHASE = 5.0
# points between two compositions, to solve for the equilibrium
_FINE = 400


class _Ideal:
    """The mixing of atoms that do not feel each other on the places of a crystal: a
    share x0 of them costs half the gap to take A, the others as much to take B (all
    in kT). In a crystal of one element this is the ideal solution. In an ordered
    one m jumps by the gap at x0, over a width of the few atoms in wrong places; what
    is left of m is smooth there."""

    def __init__(self, x0: float, gap: float):
        self.x0, self.half = x0, 0.5 * gap

    def _u(self, x: Any) -> Any:
        """exp(m), of x0 u / (u + 1/w) + (1 - x0) u / (u + w) = x."""
        w = math.exp(self.half)
        p = x * (w + 1.0 / w) - self.x0 * w - (1.0 - self.x0) / w
        root = np.sqrt(p * p + 4.0 * x * (1.0 - x))
        with np.errstate(divide="ignore"):
            return np.where(
                p > 0.0, 0.5 * (root + p) / (1.0 - x), 2.0 * x / (root + np.abs(p))
            )

    def slope(self, x: Any) -> Any:
        """m, the derivative of energy."""
        return np.log(self._u(x))

    def stiff(self, x: Any) -> Any:
        """dm/dx."""
        u, w = self._u(x), math.exp(self.half)
        one, two = u * w / (1.0 + u * w), u / (u + w)
        return 1.0 / (self.x0 * one * (1.0 - one) + (1.0 - self.x0) * two * (1.0 - two))

    def energy(self, x: Any) -> Any:
        u, w = self._u(x), math.exp(self.half)
        return (
            x * np.log(u)
            - self.x0 * np.log1p(u * w)
            - (1.0 - self.x0) * np.log1p(u / w)
        )


@dataclass(frozen=True)
class AlloyCoexistence(Result):
    """Two phases of an alloy in equilibrium at one temperature, from
    ``AlloyFreeEnergy.crossing``. The two are in the order of that call.

    Attributes
    ----------
    elements : tuple of str
        The two elements; a fraction is that of the second.
    temperature : float64
        The temperature in K.
    pressure : float64
        The pressure in GPa.
    chemical_potential : float64
        The chemical potential of the second element minus that of the first in
        eV, the same in both phases.
    chemical_potential_error : float64
        Its standard error in eV.
    fractions : numpy.ndarray
        (2,) float64, the fraction of each phase.
    fraction_errors : numpy.ndarray
        (2,) float64, their standard errors.
    systems : tuple of System
        Atoms of each phase, of the run at the nearest composition.
    crystals : tuple of System
        The perfect crystal from which each phase started.
    """

    elements: tuple[str, str]
    temperature: float
    pressure: float
    chemical_potential: float
    chemical_potential_error: float
    fractions: np.ndarray
    fraction_errors: np.ndarray
    systems: tuple[System, System]
    crystals: tuple[System, System]


@dataclass(frozen=True)
class AlloyFreeEnergy(Result):
    """The free energy per atom of one phase of an alloy against its
    composition, at one temperature, from ``alloy_free_energy``. The first
    point is next to the perfect crystal, the others are in the order of the
    fractions asked for.

    Attributes
    ----------
    elements : tuple of str
        The two elements; a fraction is that of the second.
    temperature : float64
        The temperature in K.
    pressure : float64
        The pressure in GPa.
    fractions : numpy.ndarray
        (P,) float64, the mean fraction at each point.
    chemical_potentials : numpy.ndarray
        (P,) float64, the chemical potential of the second element minus that of
        the first in eV.
    chemical_potential_errors : numpy.ndarray
        (P,) float64, their standard errors; at the first point, where the
        chemical potential is set, that of the fraction as one of it.
    free_energy : numpy.ndarray
        (P,) float64, the free energy in eV, with the mixing of the elements.
    free_energy_errors : numpy.ndarray
        (P,) float64, their standard errors.
    enthalpy : numpy.ndarray
        (P,) float64, the enthalpy in eV.
    unlike : float64
        The fraction of atoms at the first point that are of another element
        than in the perfect crystal.
    exchange_energy : float64
        The free energy in eV to put two atoms of an ordered crystal, one of each
        element, in each other's places, without the entropy of where they are.
        0 for a crystal of one element.
    crystal : System
        The perfect crystal.
    systems : tuple of System
        The atoms at the end of the run of each point.
    """

    elements: tuple[str, str]
    temperature: float
    pressure: float
    fractions: np.ndarray
    chemical_potentials: np.ndarray
    chemical_potential_errors: np.ndarray
    free_energy: np.ndarray
    free_energy_errors: np.ndarray
    enthalpy: np.ndarray
    unlike: float
    exchange_energy: float
    crystal: System
    systems: tuple[System, ...]

    def crossing(self, other: "AlloyFreeEnergy") -> AlloyCoexistence:
        """Where this phase and another are in equilibrium: the common tangent
        of their free energies.

        Parameters
        ----------
        other : AlloyFreeEnergy
            The other phase, of the same elements at the same temperature and
            pressure. It may have the same lattice, as on the other side of a
            miscibility gap.

        Returns
        -------
        AlloyCoexistence
            The chemical potential and the two fractions. Where the phases are
            in equilibrium at several, that of the lowest chemical potential.

        Raises
        ------
        InvalidParameter
            If the elements, temperatures or pressures differ, or if the
            compositions computed do not reach the equilibrium; the message
            tells which phase to compute further.
        """
        if not isinstance(other, AlloyFreeEnergy):
            raise InvalidParameter("the other phase must be an AlloyFreeEnergy")
        for name in ("elements", "temperature", "pressure"):
            if getattr(self, name) != getattr(other, name):
                raise InvalidParameter(f"the two phases must have the same {name}")
        kt = units.BOLTZMANN * self.temperature
        curves = [_Curve.of(phase) for phase in (self, other)]
        m, places = _equal(curves, kt)
        gaps = [c.at(m) for c in curves]
        x = np.array([g[0] for g in gaps])
        errors = [
            np.interp(v, *_sorted(p.fractions, p.free_energy_errors))
            for v, p in zip(x, (self, other))
        ]
        error = math.hypot(*errors) / abs(x[1] - x[0])
        # the fraction at this chemical potential: by the noise of the curve there
        # and by that of the chemical potential
        local = [
            np.interp(v, *_sorted(p.fractions, p.chemical_potential_errors))
            for v, p in zip(x, (self, other))
        ]
        spread = np.array(
            [g[2] * math.hypot(error, e) / kt for g, e in zip(gaps, local)]
        )
        return AlloyCoexistence(
            elements=self.elements,
            temperature=self.temperature,
            pressure=self.pressure,
            chemical_potential=float(m * kt),
            chemical_potential_error=float(error),
            fractions=x,
            fraction_errors=spread,
            systems=tuple(p.systems[k] for p, k in zip((self, other), places)),
            crystals=(self.crystal, other.crystal),
        )


@dataclass(frozen=True)
class AlloyPhaseBoundary(Result):
    """Two phases of an alloy in equilibrium along the temperature, from
    ``follow_phase_boundary``.

    Attributes
    ----------
    elements : tuple of str
        The two elements; a fraction is that of the second.
    pressure : float64
        The pressure in GPa.
    temperatures : numpy.ndarray
        (T,) float64, the temperatures in K that were reached.
    chemical_potentials : numpy.ndarray
        (T,) float64, the chemical potential of the second element minus that of
        the first in eV.
    chemical_potential_errors : numpy.ndarray
        (T,) float64, their standard errors.
    fractions : numpy.ndarray
        (T, 2) float64, the fraction of each phase.
    fraction_errors : numpy.ndarray
        (T, 2) float64, their standard errors.
    enthalpies : numpy.ndarray
        (T, 2) float64, the enthalpy of each phase in eV per atom.
    corrections : numpy.ndarray
        (T,) float64, by how much the chemical potential in eV differs from that
        of the run, which was predicted from the temperatures before.
    systems : tuple of System
        The atoms of each phase at the end.
    """

    elements: tuple[str, str]
    pressure: float
    temperatures: np.ndarray
    chemical_potentials: np.ndarray
    chemical_potential_errors: np.ndarray
    fractions: np.ndarray
    fraction_errors: np.ndarray
    enthalpies: np.ndarray
    corrections: np.ndarray
    systems: tuple[System, System]


def _sorted(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x)
    return x[order], y[order]


class _Curve:
    """m and f of a phase over its fraction: between two points the slope of g
    without that of the ideal mixing (_Ideal) is a straight line. From a crystal of one
    element it also goes on from the first point to the pure element, where that
    part of the slope stays and f is that of the dilute gas."""

    def __init__(self, x: np.ndarray, m: np.ndarray, f: np.ndarray, ideal: _Ideal):
        excess = m - ideal.slope(x)
        xs, ms, fs, chi, near = [], [], [], [], []
        x0 = ideal.x0
        if x0 in (0.0, 1.0):
            side = 1.0 if x0 == 0.0 else -1.0
            few = abs(x[0] - x0) * np.geomspace(1e-9, 1.0, _FINE + 1)[:-1]
            here = side * (np.log(few) - np.log1p(-few)) + excess[0]
            xs.append(x0 + side * few)
            ms.append(here)
            fs.append(f[0] + abs(x[0] - x0) - few - (here - m[0]) * x0)
            chi.append(1.0 / few)
            near.append(np.zeros(_FINE, dtype=int))
        for i in range(len(x) - 1):
            part = np.linspace(x[i], x[i + 1], _FINE + 1)
            slope = (excess[i + 1] - excess[i]) / (x[i + 1] - x[i])
            away = part - x[i]
            here = ideal.slope(part) + excess[i] + slope * away
            g = (
                f[i]
                + m[i] * x[i]
                + ideal.energy(part)
                - ideal.energy(x[i])
                + (excess[i] + 0.5 * slope * away) * away
            )
            xs.append(part)
            ms.append(here)
            fs.append(g - here * part)
            chi.append(ideal.stiff(part) + slope)
            near.append(np.where(away * 2 <= x[i + 1] - x[i], i, i + 1))
        self.x, self.m, self.f = (np.concatenate(v) for v in (xs, ms, fs))
        stiff, self.near = np.concatenate(chi), np.concatenate(near)
        # the part that is stable against demixing, from the crystal on
        stop = np.flatnonzero(stiff <= 0.0)
        self.unstable = len(stop) > 0
        order = np.arange(stop[0] if self.unstable else len(stiff))
        if x[1] < x[0]:
            order = order[::-1]  # m rises
        self.x, self.m, self.f = self.x[order], self.m[order], self.f[order]
        self.chi, self.near = 1.0 / stiff[order], self.near[order]

    @classmethod
    def of(cls, phase: AlloyFreeEnergy) -> "_Curve":
        kt = units.BOLTZMANN * phase.temperature
        m = phase.chemical_potentials / kt
        x0 = float(_is(phase.crystal, phase.elements[1]).mean())
        return cls(
            phase.fractions,
            m,
            phase.free_energy / kt - m * phase.fractions,
            _Ideal(x0, phase.exchange_energy / kt),
        )

    def at(self, m: float) -> tuple[float, float, float]:
        """x, f and dx/dm at m."""
        return tuple(float(np.interp(m, self.m, v)) for v in (self.x, self.f, self.chi))


def _equal(curves: Sequence[_Curve], kt: float) -> tuple[float, list[int]]:
    """The lowest m at which the f of two curves are equal, and the number of the
    nearest point of each."""
    one, two = curves
    low, high = max(one.m[0], two.m[0]), min(one.m[-1], two.m[-1])
    if low < high:
        grid = np.linspace(low, high, 4 * _FINE + 1)
        gap = np.interp(grid, two.m, two.f) - np.interp(grid, one.m, one.f)
        change = np.flatnonzero(np.diff(np.sign(gap)) != 0)
        if len(change):
            k = change[0]
            m = float(
                grid[k] - gap[k] * (grid[k + 1] - grid[k]) / (gap[k + 1] - gap[k])
            )
            near = [int(c.near[np.abs(c.m - m).argmin()]) for c in curves]
            return m, near
    # none in common: where the straight lines from the ends of the curves meet
    places = []
    for end in (0, -1):
        ends = [(low, high)[end]] * 2
        if low >= high:  # the two ends that face each other
            ends = [c.m[-1] if c.m[-1] <= low else c.m[0] for c in curves]
        (x1, f1, _), (x2, f2, _) = (c.at(m) for c, m in zip(curves, ends))
        if x1 != x2:
            m = (f2 - f1 + x2 * ends[1] - x1 * ends[0]) / (x2 - x1)
            if low >= high or m < low or m > high:
                places.append((min(abs(m - low), abs(m - high)), m))
    text = "the two phases are not in equilibrium at the compositions computed"
    if places:
        m = min(places)[1]
        text += f": that would be near a chemical potential of {m * kt:.3f} eV"
        for name, c in zip(("first", "second"), curves):
            if not c.m[0] <= m <= c.m[-1]:
                text += f"; the {name} phase does not reach it" + (
                    " and demixes before"
                    if c.unstable
                    else ", give it fractions farther from its crystal"
                )
    raise InvalidParameter(text)


class _Path:
    """The equilibrium of two phases along b. Each run is at a predicted m; the
    difference D of f is integrated along the runs as they were, by trapezoids,
    and tells how far the equilibrium is from the last: m + D / Dx. So an error of
    the prediction does not add up.

    The noise: in D the values of a run count as h - r x, r = dm/db of the
    interval on either side, whose errors come from the covariance of the two."""

    def __init__(self, error: float):
        """error: of the m of the start, times the distance of the fractions."""
        self.b: list[float] = []
        self.m: list[float] = []
        self.best: list[float] = []
        self.jump: list[np.ndarray] = []  # Dh, Dx
        self.noise: list[np.ndarray] = []  # (2, 2) covariance of Dh and Dx
        self.weight: list[np.ndarray] = []  # of Dh, Dx in D
        self.D = 0.0
        self.start = error

    def next(self, b: float) -> float:
        """The m to run at, from the slopes dm/db = Dh/Dx of the last two."""
        slope = self.jump[-1][0] / self.jump[-1][1]
        if len(self.b) > 1:
            before = self.jump[-2][0] / self.jump[-2][1]
            ratio = (b - self.b[-1]) / (self.b[-1] - self.b[-2])
            slope += 0.5 * ratio * (slope - before)
        return self.best[-1] + slope * (b - self.b[-1])

    def add(self, b: float, m: float, jump: np.ndarray, noise: np.ndarray) -> None:
        """A run at b and m, which gave the jumps of h and x."""
        weight = np.zeros(2)
        if self.b:
            half = 0.5 * np.array([b - self.b[-1], -(m - self.m[-1])])
            self.D += float(half @ (self.jump[-1] + jump))
            self.weight[-1] = self.weight[-1] + half
            weight = half
        self.b.append(b)
        self.m.append(m)
        self.jump.append(jump)
        self.noise.append(noise)
        self.weight.append(weight)
        self.best.append(m + self.D / jump[1])

    @property
    def error(self) -> float:
        """The standard error of the last m."""
        variance = self.start**2 + sum(
            w @ c @ w for w, c in zip(self.weight, self.noise)
        )
        return math.sqrt(variance) / abs(self.jump[-1][1])


@dataclass
class _Point:
    """The averages of a run: m and the means of x, h and of the atoms unlike the
    perfect crystal, the covariance of the means of h and x, the error of m, and
    dx/dm from the fluctuations."""

    system: System
    m: float
    x: float
    h: float
    noise: np.ndarray
    m_error: float
    chi: float
    unlike: float
    unlike_error: float


def _block_means(values: np.ndarray) -> np.ndarray:
    return np.array([b.mean(axis=0) for b in np.array_split(values, _BLOCKS)])


def _spread(values: np.ndarray) -> float:
    """The standard error of the mean of values that follow each other."""
    return float(_block_means(values).std(ddof=1) / math.sqrt(_BLOCKS))


class _Lost(Exception):
    """A phase that is no longer the crystal it was."""


@dataclass(frozen=True)
class _Places:
    """The perfect places of a crystal, to see that it stays one."""

    fractional: np.ndarray
    cell: np.ndarray
    nearest: float

    @classmethod
    def of(cls, crystal: System) -> "_Places":
        from mdapy.neighbor import NeighborList

        # the nearest of any two atoms: within twice the radius of an atom's share
        reach = 2.0 * (crystal.box.volume / len(crystal)) ** (1 / 3)
        nearest = float(NeighborList.build(crystal, reach).distances.min())
        return cls(
            crystal.box.to_fractional(crystal["positions"]),
            crystal.box.matrix.copy(),
            nearest,
        )

    @classmethod
    def mean(cls, frames: Sequence[tuple[np.ndarray, np.ndarray]]) -> "_Places":
        """Those of the mean of a run, of a phase whose crystal is not given."""
        first = frames[0][0]
        moves = np.array([s - first for s, _ in frames])
        moves -= np.round(moves)
        cell = np.mean([c for _, c in frames], axis=0)
        places = first + moves.mean(axis=0)
        places -= np.floor(places)
        return cls.of(System(places @ cell, Box(cell)))

    def check(self, frames: Sequence[tuple[np.ndarray, np.ndarray]]) -> None:
        """Raises _Lost when the mean of these frames is another structure."""
        moves = np.array([s - self.fractional for s, _ in frames])
        moves -= np.round(moves)
        # one image of the whole crystal for all, then its drift
        first = moves[:, :1]
        moves = moves - first
        moves -= np.round(moves)
        moved = moves.mean(axis=0)
        cell = np.mean([c for _, c in frames], axis=0)
        moved = (moved - moved.mean(axis=0)) @ cell
        rms = math.sqrt((moved**2).sum(axis=1).mean()) / self.nearest
        if rms > _MOVED:
            raise _Lost(
                f"its atoms have left their places, by {rms:.2f} of the nearest "
                "distance on average"
            )
        stretch = np.linalg.svd(np.linalg.solve(self.cell, cell), compute_uv=False)
        sheared = float(np.abs(stretch / np.prod(stretch) ** (1 / 3) - 1.0).max())
        if sheared > _SHEARED:
            raise _Lost(f"its cell has changed its shape by {100 * sheared:.0f} %")


@dataclass
class _Runs:
    """How the phases are run: what all runs have in common."""

    potential: Calculator
    pair: tuple[str, str]
    pressure: float
    timestep: float
    equilibration: int
    duration: int
    every: int
    stiffness: float
    barostat: str
    seed: int
    counter: _Progress

    def __post_init__(self):
        self.runs = 0

    def dynamics(self, atoms: System, temperature: float) -> MolecularDynamics:
        """Started in its places at twice the temperature, half of which goes
        into the potential energy, or as it was before."""
        self.runs += 1
        md = MolecularDynamics(atoms, self.potential, timestep=self.timestep)
        if "velocities" not in atoms.table.columns:
            md.velocities(2 * temperature, seed=self.seed + self.runs)
        return md

    def options(self, temperature: float, controls: Any = None) -> dict[str, Any]:
        return dict(
            ensemble="npt",
            temperature=temperature,
            pressure=self.pressure,
            barostat=self.barostat,
            controls=controls,
            thermo=_RECORD,
            cancel=self.counter.cancel,
        )

    def perfect(self, crystal: System, temperature: float) -> tuple[Any, System]:
        """The virtual changes of element in the perfect crystal, and its atoms
        at the temperature."""
        with self.dynamics(crystal, temperature) as md:
            options = self.options(temperature)
            md.run(self.equilibration, **options)
            self.counter.add(self.equilibration)
            save = max(self.equilibration // 20, 1)
            with warnings.catch_warnings():
                # a guess is all that is needed
                warnings.filterwarnings(
                    "ignore", message="the chemical potential difference"
                )
                found = chemical_potential_difference(
                    md.iterate(self.equilibration, save_every=save, **options),
                    self.potential,
                    self.pair,
                    temperature,
                )
            self.counter.add(self.equilibration)
            return found, md.system

    def sample(
        self,
        atoms: System,
        temperature: float,
        mu: float,
        target: float | None = None,
        perfect: np.ndarray | None = None,
        places: _Places | None = None,
    ) -> tuple[_Point, _Places]:
        """A run at a chemical potential, free or with the fraction held near a
        target, from these atoms. perfect: (N,) bool, the atoms of B in the
        perfect crystal, to count the others. places: of the crystal, to see
        that it is not lost; without, those of the mean of this run."""
        first, second = self.pair
        n = len(atoms)
        kt = units.BOLTZMANN * temperature

        def control() -> ChangeElements:
            held = (
                {}
                if target is None
                else dict(fractions={second: target}, stiffness=self.stiffness)
            )
            return ChangeElements(
                every=self.every,
                changes=max(n // _SHARE, 1),
                chemical_potentials={first: 0.0, second: mu},
                seed=self.seed + self.runs,
                name="mc",
                **held,
            )

        with self.dynamics(atoms, temperature) as md:
            for attempt in range(_CORRECTIONS + 1):
                begun = md.step
                md.run(self.equilibration, **self.options(temperature, control()))
                self.counter.add(self.equilibration)
                if target is None or attempt == _CORRECTIONS:
                    break
                late = md.thermo.filter(
                    md.thermo["step"] > begun + self.equilibration // 2
                )
                if abs(late[f"mc_n_{second}"].mean() / n - target) < _MISSED:
                    break
                mu = float(late[f"mc_mu_{second}"].mean())
                self.counter.total += self.equilibration
            begun = md.step
            frames, unlike = [], []
            for frame in md.iterate(
                self.duration,
                save_every=max(self.duration // _FRAMES, 1),
                **self.options(temperature, control()),
            ):
                frames.append(
                    (
                        frame.box.to_fractional(frame["positions"]),
                        frame.box.matrix.copy(),
                    )
                )
                if perfect is not None:
                    unlike.append(float((_is(frame, second) != perfect).mean()))
            self.counter.add(self.duration)
            rows = md.thermo.filter(md.thermo["step"] > begun)
            last = md.system
        if places is None:
            places = _Places.mean(frames)
        places.check(frames)
        counts = rows[f"mc_n_{second}"].to_numpy() / n
        # the kinetic part by its mean, which is known: 3/2 kT of each of the N - 1
        # free atoms
        h = (
            rows["potential_energy"].to_numpy()
            + self.pressure * units.GPA_TO_EV_PER_A3 * rows["volume"].to_numpy()
        ) / n + 1.5 * kt * (n - 1) / n
        means = _block_means(np.column_stack([h, counts]))
        few = float(np.mean(unlike)) if unlike else 0.0
        slope = 1.0 / few if few else 0.0  # dm/dx of a dilute gas
        acting = None if target is None else rows[f"mc_mu_{second}"].to_numpy() / kt
        return (
            _Point(
                system=last,
                m=mu / kt if acting is None else float(acting.mean()),
                x=float(counts.mean()),
                h=float(h.mean()),
                noise=np.cov(means.T) / _BLOCKS,
                m_error=_spread(counts) * slope if acting is None else _spread(acting),
                chi=float(n * counts.var()),
                unlike=few,
                unlike_error=_spread(np.array(unlike)) if unlike else 0.0,
            ),
            places,
        )


def _is(system: System, element: str) -> np.ndarray:
    """(N,) bool, the atoms of an element."""
    return system.table["element"].to_physical().to_numpy() == SYMBOLS.index(element)


def _pair(elements: Any) -> tuple[str, str]:
    if (
        isinstance(elements, str)
        or not isinstance(elements, Sequence)
        or len(elements) != 2
        or any(e not in SYMBOLS[1:] for e in elements)
        or elements[0] == elements[1]
    ):
        raise InvalidParameter(
            f'elements must be two different ones, such as ("Cu", "Zn"), not {elements!r}'
        )
    return str(elements[0]), str(elements[1])


def _check_phase(name: str, system: Any, pair: tuple[str, str]) -> None:
    """Refuses atoms that are not a phase of the two elements in the bulk."""
    if not isinstance(system, System):
        raise InvalidParameter(f"{name} must be a System, not {system!r}")
    if "element" not in system.table.columns:
        raise MissingProperty(f"{name} needs the element column")
    if not system.box.pbc.all():
        raise InvalidParameter(f"{name} must be in a box periodic in every direction")
    if len(system) < _FEWEST:
        raise InvalidParameter(
            f"{name} must have at least {_FEWEST} atoms, not {len(system)}"
        )
    if not (_is(system, pair[0]) | _is(system, pair[1])).all():
        raise InvalidParameter(
            f"{name} must have atoms of {pair[0]} and {pair[1]} only: with a third "
            "element two phases differ in more than one composition"
        )


def _steps(name: str, time: Any, timestep: float) -> int:
    """A time in ps as a number of steps, enough of them for the blocks."""
    steps = int(round(_positive(name, time) / timestep))
    least = 2 * _BLOCKS * _RECORD
    if steps < least:
        raise InvalidParameter(f"{name} must be at least {least} steps, not {steps}")
    return steps


def _runs(
    potential: Any,
    pair: tuple[str, str],
    pressure: Any,
    timestep: Any,
    equilibration: Any,
    duration: Any,
    changes_every: Any,
    stiffness: Any,
    barostat: Any,
    seed: Any,
    progress: Any,
    cancel: Any,
) -> _Runs:
    _check_potential(potential)
    if (
        isinstance(pressure, bool)
        or not isinstance(pressure, (int, float, np.integer, np.floating))
        or not math.isfinite(pressure)
    ):
        raise InvalidParameter(f"pressure must be one number in GPa, not {pressure!r}")
    if barostat not in _BAROSTATS:
        raise InvalidParameter(
            f"barostat must be one of {_BAROSTATS}, not {barostat!r}"
        )
    timestep = _positive("timestep", timestep)
    runs = _Runs(
        potential=potential,
        pair=pair,
        pressure=float(pressure),
        timestep=timestep,
        equilibration=_steps("equilibration", equilibration, timestep),
        duration=_steps("duration", duration, timestep),
        every=_count("changes_every", changes_every, 1),
        stiffness=_positive("stiffness", stiffness),
        barostat=barostat,
        seed=_count("seed", seed, 1),
        counter=_Progress(0, progress, cancel),
    )
    if runs.every > runs.equilibration:
        raise InvalidParameter("changes_every must be less than the equilibration")
    return runs


def _reference(given: Any, temperature: float, pressure: float) -> tuple[float, float]:
    """The free energy of the perfect crystal in eV per atom, and its error."""
    if isinstance(given, FreeEnergyResult):
        if given.pressure != pressure:
            raise InvalidParameter(
                f"the free energy is at the pressure {given.pressure!r}, the alloy "
                f"at {pressure!r} GPa"
            )
        low, high = given.temperatures.min(), given.temperatures.max()
        if not low - 1e-9 <= temperature <= high + 1e-9:
            raise InvalidParameter(
                f"the free energy is known from {low:g} to {high:g} K, not at "
                f"{temperature:g} K"
            )
        value = np.interp(temperature, *_sorted(given.temperatures, given.free_energy))
        return float(value), given.error or 0.0
    if (
        isinstance(given, bool)
        or not isinstance(given, (int, float, np.integer, np.floating))
        or not math.isfinite(given)
    ):
        raise InvalidParameter(
            "free_energy must be a number in eV per atom or the result of "
            f"mdapy.properties.thermodynamics.free_energy, not {given!r}"
        )
    return float(given), 0.0


def _targets(fractions: Any, start: float) -> np.ndarray:
    """The fractions asked for, which go away from that of the crystal."""
    x = np.atleast_1d(np.asarray(fractions, dtype=float))
    if x.ndim != 1 or len(x) == 0 or not ((x > 0) & (x < 1)).all():
        raise InvalidParameter("fractions must be between 0 and 1")
    away = x - start
    steps = np.diff(np.concatenate([[start], x]))
    if not ((steps > 0).all() or (steps < 0).all()):
        raise InvalidParameter(
            f"fractions must go away from that of the crystal, {start:g}, in order "
            "and to one side: compute each side by itself"
        )
    if abs(away[0]) < _NEAREST - 1e-12:
        raise InvalidParameter(
            f"fractions must be at least {_NEAREST:g} away from that of the crystal, "
            f"{start:g}"
        )
    return x


def alloy_free_energy(
    crystal: System,
    potential: Calculator,
    temperature: float,
    fractions: ArrayLike,
    *,
    elements: Sequence[str],
    free_energy: "float | FreeEnergyResult",
    pressure: float = 0.0,
    timestep: float = 0.001,
    equilibration: float = 10.0,
    duration: float = 50.0,
    changes_every: int = 50,
    stiffness: float = 5.0,
    barostat: str = "aniso",
    seed: int = 1,
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> AlloyFreeEnergy:
    """The free energy of one phase of an alloy of two elements against its
    composition, at one temperature and pressure, from molecular dynamics in
    which the atoms change their element.

    ``free_energy`` computes the free energy of a crystal whose atoms keep their
    elements, along the temperature. This function starts from that value and
    goes along the composition, with the elements in equilibrium.

    Parameters
    ----------
    crystal : System
        The perfect crystal the phase starts from, of one element or ordered,
        relaxed, with an ``element`` column, in a box periodic in every
        direction.
    potential : EAM, NEP or MIRAP
        The potential, on the processor or on the GPU, a MIRAP without message
        layers, magnetic moments and experts.
    temperature : float64
        The temperature in K, positive.
    fractions : array_like
        (P,) float64, the fractions of the second element, from the one nearest to
        the crystal away from it, on one side.
    elements : sequence of 2 str
        The two elements. The fraction is that of the second, and the chemical
        potential is that of the second minus that of the first.
    free_energy : float64 or FreeEnergyResult
        The free energy of the crystal at this temperature and pressure in eV per
        atom, or the result of ``free_energy`` for it, without ``mixing``, whose
        error is then part of the errors.
    pressure : float64, optional
        The pressure in GPa. Default 0.
    timestep : float64, optional
        The time step in ps. Default 0.001.
    equilibration : float64, optional
        The time in ps of the equilibration of each run. Default 10.
    duration : float64, optional
        The time in ps over which each run is averaged. Default 50.
    changes_every : int32, optional
        Steps between the rounds of changes of element, in each of which one
        change for every five atoms is drawn. Default 50.
    stiffness : float64, optional
        How strongly a fraction is held in eV per atom, as in
        ``ChangeElements``. Default 5.
    barostat : {"iso", "aniso", "tri"}, optional
        How the box changes, as in ``MolecularDynamics.run``. Default "aniso".
    seed : int32, optional
        Seed of the random numbers, positive. Default 1.
    progress : callable, optional
        Called as ``progress(done, total)`` with the steps run.
    cancel : CancelToken, optional
        Stops the calculation, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    AlloyFreeEnergy
        The chemical potential and the free energy at each composition. Where
        the crystal turns into another structure on the way, the compositions
        from there on are left out, with a warning.

    Raises
    ------
    InvalidParameter
        For invalid options, a potential or a crystal that is not taken, a free
        energy of another temperature or pressure, or a crystal in which more
        than 1 % of the atoms would change their element at the start.
    MissingProperty
        If the crystal has no ``element`` column.
    CalculationFailed
        If the crystal does not stay one at the start.
    Cancelled
        If cancelled.
    """
    pair = _pair(elements)
    temperature = _positive("temperature", temperature)
    _check_phase("crystal", crystal, pair)
    perfect = _is(crystal, pair[1])
    start = float(perfect.mean())
    targets = _targets(fractions, start)
    runs = _runs(
        potential,
        pair,
        pressure,
        timestep,
        equilibration,
        duration,
        changes_every,
        stiffness,
        barostat,
        seed,
        progress,
        cancel,
    )
    known, known_error = _reference(free_energy, temperature, runs.pressure)
    runs.counter.total = 2 * runs.equilibration + (1 + len(targets)) * (
        runs.equilibration + runs.duration
    )
    kt = units.BOLTZMANN * temperature
    n = len(crystal)
    places = _Places.of(crystal)
    atoms = crystal.drop(
        *(c for c in ("velocities", "image") if c in crystal.table.columns)
    )
    try:
        first, exchange = _first_point(runs, atoms, temperature, perfect, places)
    except _Lost as lost:
        raise CalculationFailed(
            f"the crystal does not stay at {temperature:g} K: {lost}"
        ) from None
    ideal = _Ideal(start, exchange / kt)
    points = [first]
    b_g = known / kt + first.m * (first.x - start) - first.unlike
    free = [b_g]
    # the variance of g in (kT)^2: of the start, and by the weight of each m in the
    # integral
    fixed = (known_error / kt) ** 2 + first.unlike_error**2
    weights = [0.0]
    errors = [math.sqrt(fixed)]
    for target in targets:
        last = points[-1]
        guess = kt * float(last.m - ideal.slope(last.x) + ideal.slope(target))
        try:
            point, _ = runs.sample(
                last.system, temperature, guess, float(target), None, places
            )
        except _Lost as lost:
            warnings.warn(
                f"the crystal does not stay at the fraction {target:g}: {lost}; this "
                "and the following fractions are left out",
                stacklevel=2,
            )
            break
        scarce = min(point.x, 1.0 - point.x) * n
        if scarce < _SCARCE:
            warnings.warn(
                f"at the fraction {target:g} there are only {scarce:.0f} atoms of an "
                "element: take a larger crystal",
                stacklevel=2,
            )
        step = point.x - last.x
        excess = [p.m - ideal.slope(p.x) for p in (last, point)]
        b_g += float(ideal.energy(point.x) - ideal.energy(last.x))
        b_g += 0.5 * float(sum(excess)) * step
        weights[-1] += 0.5 * step
        weights.append(0.5 * step)
        points.append(point)
        free.append(b_g)
        errors.append(
            math.sqrt(
                fixed + sum((w * p.m_error) ** 2 for w, p in zip(weights, points))
            )
        )
    return AlloyFreeEnergy(
        elements=pair,
        temperature=temperature,
        pressure=runs.pressure,
        fractions=np.array([p.x for p in points]),
        chemical_potentials=kt * np.array([p.m for p in points]),
        chemical_potential_errors=kt * np.array([p.m_error for p in points]),
        free_energy=kt * np.array(free),
        free_energy_errors=kt * np.array(errors),
        enthalpy=np.array([p.h for p in points]),
        unlike=first.unlike,
        exchange_energy=exchange,
        crystal=crystal,
        systems=tuple(p.system for p in points),
    )


def _first_point(
    runs: _Runs,
    crystal: System,
    temperature: float,
    perfect: np.ndarray,
    places: _Places,
) -> tuple[_Point, float]:
    """The run next to the perfect crystal, at a chemical potential where few
    atoms change their element, and the exchange_energy of the crystal."""
    kt = units.BOLTZMANN * temperature
    found, atoms = runs.perfect(crystal, temperature)
    share = float(perfect.mean())
    if 0.0 < share < 1.0:
        # an atom of A turns with exp((mu - forward) / kT), one of B with
        # exp((backward - mu) / kT): the chemical potential of the fewest
        middle = 0.5 * (found.forward + found.backward)
        mu = middle + 0.5 * kt * math.log(share / (1.0 - share))
        half = 0.5 * (found.forward - found.backward) / kt
        expected = 2.0 * math.sqrt(share * (1.0 - share)) * math.exp(-half)
        if expected > _MOST_UNLIKE:
            raise InvalidParameter(
                f"about {100 * min(expected, 1.0):.2g} % of the atoms of the crystal "
                f"would be of the other element at {temperature:g} K, more than "
                f"{100 * _MOST_UNLIKE:g} %: start from an ordered crystal at a lower "
                "temperature, or from one of a single element"
            )
        aims, exchange = [mu], float(found.forward - found.backward)
    else:
        side = 1.0 if share == 0.0 else -1.0
        aims = [found.excess + side * kt * math.log(c / (1.0 - c)) for c in _DILUTE]
        exchange = 0.0
    for k, mu in enumerate(aims):
        if k:
            runs.counter.total += runs.equilibration + runs.duration
        point, _ = runs.sample(atoms, temperature, mu, None, perfect, places)
        if point.unlike <= _MOST_UNLIKE and 0.0 < point.x < 1.0:
            return point, exchange
    raise InvalidParameter(
        f"{100 * point.unlike:.2g} % of the atoms next to the perfect crystal are of "
        f"the other element at {temperature:g} K, where more than none and at most "
        f"{100 * _MOST_UNLIKE:g} % are needed: take a lower temperature, or a larger "
        "crystal if there are none"
    )


def follow_phase_boundary(
    coexistence: "AlloyCoexistence | tuple[System, System, float]",
    potential: Calculator,
    temperatures: ArrayLike,
    *,
    elements: Sequence[str] | None = None,
    pressure: float | None = None,
    timestep: float = 0.001,
    equilibration: float = 10.0,
    duration: float = 50.0,
    changes_every: int = 50,
    barostat: str = "aniso",
    seed: int = 1,
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> AlloyPhaseBoundary:
    """The compositions of two phases of an alloy in equilibrium along the
    temperature, from one temperature where their equilibrium is known. Both
    phases are run at each temperature, each by itself, by molecular dynamics in
    which the atoms change their element.

    The result is a line in the plane of composition and temperature. The
    ``PhaseBoundary`` of ``pressure_temperature_diagram`` is that of one element
    in the plane of pressure and temperature.

    Parameters
    ----------
    coexistence : AlloyCoexistence or (System, System, float64)
        The equilibrium at the first temperature, from
        ``AlloyFreeEnergy.crossing``. Or atoms of each phase there and the
        chemical potential of the second element minus that of the first in eV,
        taken as exact.
    potential : EAM, NEP or MIRAP
        The potential, as for ``alloy_free_energy``.
    temperatures : array_like
        (T,) float64, the temperatures in K, rising or falling. The first is that
        of the equilibrium.
    elements : sequence of 2 str, optional
        The two elements; needed with a tuple, otherwise those of the
        ``AlloyCoexistence``.
    pressure : float64, optional
        The pressure in GPa. Default that of the ``AlloyCoexistence``, or 0 with
        a tuple.
    timestep : float64, optional
        The time step in ps. Default 0.001.
    equilibration : float64, optional
        The time in ps of the equilibration of each run. Default 10.
    duration : float64, optional
        The time in ps over which each run is averaged. Default 50.
    changes_every : int32, optional
        Steps between the rounds of changes of element, in each of which one
        change for every five atoms is drawn. Default 50.
    barostat : {"iso", "aniso", "tri"}, optional
        How the box changes, as in ``MolecularDynamics.run``. Default "aniso".
    seed : int32, optional
        Seed of the random numbers, positive. Default 1.
    progress : callable, optional
        Called as ``progress(done, total)`` with the steps run.
    cancel : CancelToken, optional
        Stops the calculation, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    AlloyPhaseBoundary
        The chemical potential and the two fractions at each temperature. Where
        a phase is lost, or the two become one, it ends before, with a warning.

    Raises
    ------
    InvalidParameter
        For invalid options, phases or a potential that are not taken, or a first
        temperature or a pressure that is not that of the equilibrium.
    MissingProperty
        If a phase has no ``element`` column.
    CalculationFailed
        If a phase is lost, or the two are one, at the first temperature.
    Cancelled
        If cancelled.
    """
    wanted = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if wanted.ndim != 1 or len(wanted) == 0 or not (wanted > 0).all():
        raise InvalidParameter("temperatures must be positive")
    steps = np.diff(wanted)
    if not ((steps > 0).all() or (steps < 0).all()):
        raise InvalidParameter("temperatures must rise or fall")
    places: list[_Places | None]
    if isinstance(coexistence, AlloyCoexistence):
        known = coexistence
        if elements is not None and _pair(elements) != known.elements:
            raise InvalidParameter(
                f"the equilibrium is of {known.elements}, not of {tuple(elements)}"
            )
        if pressure is not None and pressure != known.pressure:
            raise InvalidParameter(
                f"the equilibrium is at {known.pressure:g} GPa, not at {pressure!r}"
            )
        if abs(known.temperature - wanted[0]) > 1e-9:
            raise InvalidParameter(
                f"the first temperature must be that of the equilibrium, "
                f"{known.temperature:g} K, not {wanted[0]:g} K"
            )
        pair, pressure, mu = known.elements, known.pressure, known.chemical_potential
        atoms, mu_error = list(known.systems), known.chemical_potential_error
        places = [_Places.of(c) for c in known.crystals]
    else:
        if (
            not isinstance(coexistence, tuple)
            or len(coexistence) != 3
            or isinstance(coexistence[2], bool)
            or not isinstance(coexistence[2], (int, float, np.integer, np.floating))
            or not math.isfinite(coexistence[2])
        ):
            raise InvalidParameter(
                "coexistence must be an AlloyCoexistence or a tuple of the atoms of "
                "two phases and a chemical potential in eV"
            )
        if elements is None:
            raise InvalidParameter("with a tuple, elements must be given")
        pair, atoms, mu = _pair(elements), list(coexistence[:2]), float(coexistence[2])
        mu_error, places = 0.0, [None, None]
        pressure = 0.0 if pressure is None else pressure
    for name, system in zip(("the first phase", "the second phase"), atoms):
        _check_phase(name, system, pair)
    runs = _runs(
        potential,
        pair,
        pressure,
        timestep,
        equilibration,
        duration,
        changes_every,
        1.0,  # no fraction is held
        barostat,
        seed,
        progress,
        cancel,
    )
    runs.counter.total = 2 * len(wanted) * (runs.equilibration + runs.duration)
    path: _Path | None = None
    rows = []
    for temperature in wanted:
        kt = units.BOLTZMANN * float(temperature)
        m = mu / kt if path is None else path.next(1.0 / kt)
        points, reason = [], None
        for k, name in enumerate(("first", "second")):
            try:
                point, places[k] = runs.sample(
                    atoms[k], float(temperature), m * kt, None, None, places[k]
                )
            except _Lost as lost:
                reason = f"the {name} phase does not stay: {lost}"
                break
            points.append(point)
        if reason is None:
            jump = np.array([points[1].h - points[0].h, points[1].x - points[0].x])
            noise = points[0].noise + points[1].noise
            if abs(jump[1]) <= _ONE_PHASE * math.sqrt(noise[1, 1]):
                reason = "the two phases have the same composition within the errors"
        if reason is not None:
            text = f"at {temperature:g} K {reason}"
            if path is None:
                raise CalculationFailed(text)
            warnings.warn(
                f"{text}; the boundary ends at {rows[-1][0]:g} K", stacklevel=2
            )
            break
        if path is None:
            path = _Path(mu_error / kt * abs(jump[1]))
        path.add(1.0 / kt, m, jump, noise)
        atoms = [p.system for p in points]
        shift, error = path.best[-1] - m, path.error
        rows.append(
            (
                float(temperature),
                path.best[-1] * kt,
                error * kt,
                [p.x + p.chi * shift for p in points],
                [math.hypot(math.sqrt(p.noise[1, 1]), p.chi * error) for p in points],
                [p.h for p in points],
                shift * kt,
            )
        )
    columns = [np.array(c, dtype=float) for c in zip(*rows)]
    return AlloyPhaseBoundary(
        elements=pair,
        pressure=runs.pressure,
        temperatures=columns[0],
        chemical_potentials=columns[1],
        chemical_potential_errors=columns[2],
        fractions=columns[3],
        fraction_errors=columns[4],
        enthalpies=columns[5],
        corrections=columns[6],
        systems=tuple(atoms),
    )
