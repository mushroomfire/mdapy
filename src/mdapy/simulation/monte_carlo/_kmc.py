# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Adaptive kinetic Monte Carlo (Henkelman and Jónsson 2001): the events out
of a state found by dimer searches from random displacements of the atoms
near a centre, each saddle point joined to the state and to a product by
minimizations from both of its sides, the search ended when the events found
reach a confidence (Xu and Henkelman 2008, the scheme of EON that counts the
searches which found each event), those of earlier states taken over where
they still hold (_kmc_events.py); then one event drawn by its rate in
harmonic transition state theory (Bortz, Kalos and Lebowitz 1975), the time
advancing by a random residence time. Groups of states that the walk crosses
between again and again are left in one step (_kmc_basins.py). The states of a walk are told apart
atom by atom, so that the same configuration with two atoms swapped is
another state, whose events are those of the first moved."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy.calculators._base import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation._log import _Log, _machine
from mdapy.simulation.monte_carlo._kmc_basins import _Basins
from mdapy.simulation.monte_carlo._kmc_events import EventCatalog, _Compare, _Finder

_STEP_COLUMNS = (
    ("step", "{:d}", 8),
    ("time", "{:.6e}", 14),
    ("energy", "{:.6f}", 16),
    ("barrier", "{:.6f}", 12),
    ("state", "{:d}", 7),
    ("states", "{:d}", 8),
    ("computations", "{:d}", 14),
)
# with basins: how many states were left together, and by how many events
_BASIN_COLUMNS = (("basin", "{:d}", 7), ("jumps", "{:.6g}", 13))


@dataclass(frozen=True)
class KineticMonteCarloResult(Result):
    """The outcome of ``kinetic_monte_carlo``.

    Attributes
    ----------
    system : System
        The last state, with ``energy`` in ``info``.
    times : numpy.ndarray
        (steps + 1,) float64 time at which each state was reached, in ps.
    energies : numpy.ndarray
        (steps + 1,) float64 energy of each state in eV.
    barriers : numpy.ndarray
        (steps,) float64 barrier of the event of each step in eV, with
        ``basins`` of the last one.
    events : numpy.ndarray
        (steps,) int32 row of this event in the ``events`` of the catalog of
        the state it left, ``catalogs[left[i]]``.
    states : numpy.ndarray
        (steps + 1,) int32 index of each state in ``catalogs``: a state
        visited again keeps its index.
    catalogs : tuple of EventCatalog
        The events of each distinct state visited, in the order of the first
        visits; ``catalogs[i].system`` is state i.
    computations : int64
        Number of energies and forces computed.
    left : numpy.ndarray
        (steps,) int32 index of the state that the event of each step left:
        ``states[:-1]``, but with ``basins`` the last state of the basin.
    jumps : numpy.ndarray
        (steps,) float64 number of events that each step stands for: 1, but
        with ``basins`` all those until the basin was left.
    occupation : numpy.ndarray
        (states,) float64 time spent in each of ``catalogs`` in ps, together
        the last of ``times``.
    """

    system: System
    times: np.ndarray
    energies: np.ndarray
    barriers: np.ndarray
    events: np.ndarray
    states: np.ndarray
    catalogs: tuple[EventCatalog, ...]
    computations: int
    left: np.ndarray
    jumps: np.ndarray
    occupation: np.ndarray


def _positive(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not value > 0
        or not math.isfinite(value)
    ):
        raise InvalidParameter(f"{name} must be a positive number, not {value!r}")
    return float(value)


def _count(name: str, value: Any, least: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < least
    ):
        raise InvalidParameter(
            f"{name} must be an integer of at least {least}, not {value!r}"
        )
    return int(value)


def _options(
    temperature: Any,
    confidence: Any,
    radius: Any,
    magnitude: Any,
    window: Any,
    max_barrier: Any,
    max_searches: Any,
    prefactor: Any,
    prefactor_radius: Any,
    distance: Any,
    barrier_difference: Any,
    max_force: Any,
    max_steps: Any,
    max_step: Any,
    seed: Any,
    parallel: Any,
) -> dict[str, Any]:
    confidence = _positive("confidence", confidence)
    if not confidence < 1.0:
        raise InvalidParameter(f"confidence must be below 1, not {confidence!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise InvalidParameter(f"seed must be an integer of at least 0, not {seed!r}")
    if isinstance(prefactor, str):
        if prefactor != "vineyard":
            raise InvalidParameter(
                f'prefactor must be a number in THz or "vineyard", not {prefactor!r}'
            )
    else:
        prefactor = _positive("prefactor", prefactor)
    return {
        "temperature": _positive("temperature", temperature),
        "confidence": confidence,
        "radius": _positive("radius", radius),
        "magnitude": _positive("magnitude", magnitude),
        "window": _positive("window", window),
        "max_barrier": _positive("max_barrier", max_barrier),
        "max_searches": _count("max_searches", max_searches, 1),
        "prefactor": prefactor,
        "prefactor_radius": None
        if prefactor_radius is None
        else _positive("prefactor_radius", prefactor_radius),
        "distance": _positive("distance", distance),
        "barrier_difference": _positive("barrier_difference", barrier_difference),
        "max_force": _positive("max_force", max_force),
        "max_steps": _count("max_steps", max_steps, 1),
        "max_step": _positive("max_step", max_step),
        "seed": int(seed),
        "parallel": _count("parallel", parallel, 1),
    }


def find_events(
    system: System,
    calculator: Calculator,
    *,
    temperature: float,
    confidence: float = 0.99,
    centers: Any = None,
    radius: float = 4.0,
    magnitude: float = 0.1,
    window: float = 20.0,
    max_barrier: float = 20.0,
    max_searches: int = 1000,
    prefactor: float | str = 10.0,
    prefactor_radius: float | None = None,
    distance: float = 0.1,
    barrier_difference: float = 0.01,
    max_force: float = 0.01,
    max_steps: int = 1000,
    max_step: float = 0.2,
    seed: int = 0,
    parallel: int = 1,
    log: Any = None,
) -> EventCatalog:
    """Finds the thermally activated events out of a state, each with its
    saddle point, product and rate: dimer searches from random displacements
    of the atoms near a randomly chosen centre, until the events found reach
    a confidence.

    Parameters
    ----------
    system : System
        The state, relaxed here to a minimum of the energy first; a ``mass``
        or an ``element`` column; a ``movable`` column, (N, 3) bool, keeps
        each atom still along the directions where it is False.
    calculator : Calculator
        Computes energies and forces.
    temperature : float64
        Temperature of the rates and of the window, in K.
    confidence : float64, optional
        The searches stop once the relevant events found and the searches
        that found them reach this confidence: the expected fraction of the
        relevant events found, weighted by how often a search finds each.
        Default 0.99.
    centers : numpy.ndarray or callable, optional
        (N,) bool mask of the atoms a search may centre on, or a function of
        the relaxed state that gives it. Default None: every atom free to
        move.
    radius : float64, optional
        Atoms within this distance of the centre are displaced, in Å.
        Default 4.0.
    magnitude : float64, optional
        Standard deviation of the random displacement of each of their
        coordinates, in Å. Default 0.1.
    window : float64, optional
        Events with barriers more than this many kT above the lowest are not
        relevant. Default 20.0.
    max_barrier : float64, optional
        Saddle points more than this above the state are dropped, in eV.
        Default 20.0.
    max_searches : int32, optional
        Largest number of searches. Default 1000.
    prefactor : float64 or str, optional
        Attempt frequency of every event, in THz, or ``"vineyard"`` for that
        of each relevant event in harmonic transition state theory, as
        ``mdapy.properties.transport.vineyard_rate``. Default 10.0.
    prefactor_radius : float64 or None, optional
        With ``prefactor="vineyard"``, only the atoms within this distance of
        the one that moves the farthest vibrate, the others held, in Å: an
        approximation for cells too large for all. Default None, every atom.
    distance : float64, optional
        Two configurations are the same when no atom is farther than this
        from its place in the other, in Å. Default 0.1.
    barrier_difference : float64, optional
        Two saddle points are of the same event when their energies differ
        by less than this, in eV, and they are the same configuration.
        Default 0.01.
    max_force : float64, optional
        Convergence of the dimer: the largest force on an atom, in eV/Å; the
        state and the products are relaxed to a tenth of it. Default 0.01.
    max_steps : int32, optional
        Largest number of steps of each dimer search and minimization.
        Default 1000.
    max_step : float64, optional
        Largest displacement of an atom along x, y or z in one step of the
        dimer, in Å. Default 0.2.
    seed : int32, optional
        Seed of the random centres and displacements. Default 0.
    parallel : int32, optional
        Number of searches to run side by side, each on one thread, with a
        potential of MDAPY on the processor; others compute for one at a
        time. The events do not depend on it. Default 1.
    log : str, os.PathLike or stream, optional
        Writes a row for each search to this file, which it overwrites, or
        to this stream. Default None, writing none.

    Returns
    -------
    EventCatalog
        The relaxed state and its events, with their saddle points, products
        and rates.

    Raises
    ------
    InvalidParameter
        For invalid options, a mask of another shape, centers with no atom
        free to move, or a calculator that does not compute energies and
        forces.
    MissingProperty
        If the system has neither masses nor elements.
    CalculationFailed
        If the state does not relax within ``max_steps``, or an energy or a
        force is not finite.

    Warns
    -----
    RuntimeWarning
        When the vibrations around an event give no prefactor, as at a saddle
        point with two unstable modes; it takes 10 THz.
    """
    options = _options(
        temperature,
        confidence,
        radius,
        magnitude,
        window,
        max_barrier,
        max_searches,
        prefactor,
        prefactor_radius,
        distance,
        barrier_difference,
        max_force,
        max_steps,
        max_step,
        seed,
        parallel,
    )
    _check(calculator)
    finder = _Finder(calculator, options, centers)
    return finder.find(system, (options["seed"], 1, 0), log=log)


def _check(calculator: Any) -> None:
    if not isinstance(calculator, Calculator) or not {
        "energy",
        "forces",
    } <= set(calculator.implemented):
        raise InvalidParameter("the calculator must compute energies and forces")


def _choose(rates: np.ndarray, u1: float, u2: float) -> tuple[int, float]:
    # the event of the rates drawn by u1 and the residence time drawn by u2,
    # both uniform in [0, 1)
    total = np.cumsum(rates)
    row = int(np.searchsorted(total, u1 * total[-1], side="right"))
    return min(row, len(rates) - 1), -math.log1p(-u2) / float(total[-1])


def kinetic_monte_carlo(
    system: System,
    calculator: Calculator,
    *,
    temperature: float,
    steps: int,
    confidence: float = 0.99,
    centers: Any = None,
    radius: float = 4.0,
    magnitude: float = 0.1,
    window: float = 20.0,
    max_barrier: float = 20.0,
    max_searches: int = 1000,
    prefactor: float | str = 10.0,
    prefactor_radius: float | None = None,
    distance: float = 0.1,
    barrier_difference: float = 0.01,
    max_force: float = 0.01,
    max_steps: int = 1000,
    max_step: float = 0.2,
    reuse_radius: float | None = 8.0,
    basins: int | None = None,
    seed: int = 0,
    parallel: int = 1,
    log: Any = None,
) -> KineticMonteCarloResult:
    """Runs adaptive kinetic Monte Carlo: at each step the events out of the
    state are found as ``find_events`` finds them, or taken over from earlier
    states where the surroundings are the same, one of the relevant events is
    drawn by its rate, and the time advances by a random residence time of the
    state.

    Parameters
    ----------
    system : System
        The first state, relaxed here to a minimum of the energy; a ``mass``
        or an ``element`` column; a ``movable`` column, (N, 3) bool, keeps
        each atom still along the directions where it is False.
    calculator : Calculator
        Computes energies and forces.
    temperature : float64
        Temperature in K.
    steps : int32
        Number of events to make, or with ``basins`` of basins and single
        states to leave.
    confidence, radius, magnitude, window, max_barrier, max_searches, prefactor, prefactor_radius, distance, barrier_difference, max_force, max_steps, max_step : optional
        The searches of each new state, as in ``find_events``.
    centers : numpy.ndarray or callable, optional
        (N,) bool mask of the atoms a search may centre on, the same in every
        state, or a function of each relaxed state that gives it. Default
        None: every atom free to move.
    reuse_radius : float64 or None, optional
        The searches from an atom count again in a later state around an atom
        whose surroundings, all atoms within this distance, are the same,
        also turned, mirrored or shifted; the events that they found are
        converged again there. A state that is an earlier one as a whole,
        moved or with atoms of a kind exchanged, takes over its events without
        a computation. In Å, larger than ``radius``. None searches every new
        state afresh. Default 8.0.
    basins : int32 or None, optional
        Two states are joined to a basin once the walk has crossed between
        them this many times. A step from a state of a basin leaves the whole
        basin, by an event and after a time drawn from their exact
        distribution. On joining, the states are searched further for the
        events that leave the basin. Default None, one event a step.
    seed : int32, optional
        Seed of the searches and of the draws of events and times. Default
        0.
    parallel : int32, optional
        Number of searches to run side by side, as in ``find_events``. The
        walk does not depend on it. Default 1.
    log : str, os.PathLike or stream, optional
        Writes a row for each step to this file, which it overwrites, or to
        this stream: the time, the energy, the barrier crossed, the state and
        the states known, with ``basins`` also the states left together and
        the events of the step. Default None, writing none.

    Returns
    -------
    KineticMonteCarloResult
        The states visited, their times and energies, the events crossed and
        the catalog of events of each distinct state.

    Raises
    ------
    InvalidParameter
        For invalid options, ``basins`` below 1, a ``reuse_radius`` not above
        ``radius``, a mask of another shape, centers with no atom free to
        move, or a calculator that does not compute energies and forces.
    MissingProperty
        If the system has neither masses nor elements.
    CalculationFailed
        If a state has no event within ``max_searches`` searches, the first
        state does not relax within ``max_steps``, or an energy or a force is
        not finite.
    """
    options = _options(
        temperature,
        confidence,
        radius,
        magnitude,
        window,
        max_barrier,
        max_searches,
        prefactor,
        prefactor_radius,
        distance,
        barrier_difference,
        max_force,
        max_steps,
        max_step,
        seed,
        parallel,
    )
    steps = _count("steps", steps, 0)
    if basins is not None:
        basins = _count("basins", basins, 1)
    _check(calculator)
    seed = options["seed"]
    if reuse_radius is not None:
        reuse_radius = _positive("reuse_radius", reuse_radius)
        if not reuse_radius > options["radius"]:
            raise InvalidParameter(
                f"reuse_radius {reuse_radius} Å must be larger than radius "
                f"{options['radius']} Å, or None"
            )
    finder = _Finder(calculator, options, centers, reuse_radius)
    catalogs: list[EventCatalog] = []
    groups = None if basins is None else _Basins(finder, calculator, options, basins)
    places: list[np.ndarray] = []  # the positions of the atoms of each state
    computations = 0

    def visit(system: System, last: int | None = None) -> int:
        # the index of the state, its events found when it is new; from the
        # last state, at a minimum but for the rounding of a moved one
        nonlocal computations
        if last is not None:
            if catalogs[last].searches == 0:
                system, converged, made = finder.relaxed(system)
                computations += made
                if not converged:
                    raise CalculationFailed(
                        f"a product did not relax within {options['max_steps']} steps"
                    )
            # the states with the atom that moved the farthest at its place from
            # the one that moved the least, then atom by atom
            compare = _Compare(system, calculator)
            x = np.asarray(system["positions"])
            d = system.box.minimum_image(x - places[last])
            d = np.linalg.norm(d - np.median(d, axis=0), axis=1)
            a, b = int(d.argmax()), int(d.argmin())
            apart = np.array([p[a] - p[b] for p in places]) - (x[a] - x[b])
            apart = np.linalg.norm(system.box.minimum_image(apart), axis=1)
            for i in np.flatnonzero(apart < 2.0 * options["distance"]).tolist():
                if (
                    abs(catalogs[i].energy - float(system.info["energy"]))
                    < options["barrier_difference"]
                    and compare(catalogs[i].system, system) < options["distance"]
                ):
                    return i
        catalog = finder.find(
            system, (seed, 1, len(catalogs)), relaxed=last is not None, last=last
        )
        computations += catalog.computations
        if not catalog.events["relevant"].any():
            raise CalculationFailed(
                f"no event out of state {len(catalogs)} within "
                f"{catalog.searches} searches"
            )
        catalogs.append(catalog)
        places.append(np.asarray(catalog.system["positions"]))
        return len(catalogs) - 1

    times = np.zeros(steps + 1)
    energies = np.zeros(steps + 1)
    barriers = np.zeros(steps)
    events = np.zeros(steps, dtype=np.int32)
    states = np.zeros(steps + 1, dtype=np.int32)
    left = np.zeros(steps, dtype=np.int32)
    jumps = np.ones(steps)
    occupation: dict[int, float] = {}
    writer = _Log(log)
    try:
        states[0] = visit(system)
        energies[0] = catalogs[0].energy
        if writer.on:
            writer.title("adaptive kinetic Monte Carlo")
            writer.comment(
                f"{len(system)} atoms",
                f"potential: {calculator!r}",
                f"machine: {_machine()}",
                f"temperature {options['temperature']!r} K, confidence "
                f"{options['confidence']!r}, prefactor {options['prefactor']!r} THz",
                "",
            )
            writer.columns(_STEP_COLUMNS + (() if groups is None else _BASIN_COLUMNS))
            more = () if groups is None else (1, 0.0)
            writer.row(0, 0.0, energies[0], math.nan, 0, 1, computations, *more)
        for step in range(steps):
            here = int(states[step])
            rng = np.random.default_rng([seed, 2, step])
            basin = None if groups is None else groups.of(here)
            if basin is None:
                events_here = catalogs[here].events
                relevant = np.flatnonzero(events_here["relevant"].to_numpy())
                rates = events_here["rate"].to_numpy()[relevant]
                pick, dt = _choose(rates, *rng.random(2))
                last, row = here, int(relevant[pick])
                occupation[here] = occupation.get(here, 0.0) + dt
            else:
                last, row, spent, visits = groups.leave(here, rng, _choose)
                dt, jumps[step] = float(spent.sum()), visits.sum()
                for state, time in zip(basin.states, spent.tolist()):
                    occupation[state] = occupation.get(state, 0.0) + time
            catalog = catalogs[last]
            states[step + 1] = visit(catalog.products[row], last)
            times[step + 1] = times[step] + dt
            energies[step + 1] = catalogs[states[step + 1]].energy
            barriers[step] = catalog.events["barrier"][row]
            events[step], left[step] = row, last
            if groups is not None and groups.crossed(last, int(states[step + 1])):
                catalogs[:] = [state.catalog for state in finder.states]
                computations += groups.made()
            if writer.on:
                if groups is not None:
                    more = (1 if basin is None else len(basin.states), jumps[step])
                writer.row(
                    step + 1,
                    times[step + 1],
                    energies[step + 1],
                    barriers[step],
                    int(states[step + 1]),
                    len(catalogs),
                    computations,
                    *more,
                )
    finally:
        writer.close()
    return KineticMonteCarloResult(
        system=catalogs[states[-1]].system,
        times=times,
        energies=energies,
        barriers=barriers,
        events=events,
        states=states,
        catalogs=tuple(catalogs),
        computations=computations,
        left=left,
        jumps=jumps,
        occupation=np.array([occupation.get(k, 0.0) for k in range(len(catalogs))]),
    )
