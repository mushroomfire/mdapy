# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Adaptive kinetic Monte Carlo (Henkelman and Jónsson 2001): the events out
of a state found by dimer searches from random displacements of the atoms
near a centre, each saddle point joined to the state and to a product by
minimizations from both of its sides, the search ended when the events found
reach a confidence (Xu and Henkelman 2008, the scheme of EON that counts the
searches which found each event); then one event drawn by its rate in
harmonic transition state theory with a fixed prefactor (Bortz, Kalos and
Lebowitz 1975), the time advancing by a random residence time. States are
compared atom by atom, so that the same configuration with two atoms swapped
is another state."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mdapy.calculators._base import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import _minimize
from mdapy.simulation._dimer import dimer
from mdapy.simulation._log import _Log, _machine
from mdapy.units import BOLTZMANN

# the minima are relaxed to this fraction of the largest force at the saddle
# points
_RELAX = 0.1
# each side of a saddle point is minimized from a step along the mode that
# moves no atom more than this along x, y or z, in Å
_OFFSET = 0.2

_OUTCOMES = (
    "new event",
    "known event",
    "not converged",
    "barrier out of range",
    "not connected",
)

_SEARCH_COLUMNS = (
    ("search", "{:d}", 8),
    ("event", "{:d}", 7),
    ("barrier", "{:.6f}", 12),
    ("events", "{:d}", 8),
    ("hits", "{:d}", 7),
    ("confidence", "{:.4f}", 12),
    ("computations", "{:d}", 14),
)

_STEP_COLUMNS = (
    ("step", "{:d}", 8),
    ("time", "{:.6e}", 14),
    ("energy", "{:.6f}", 16),
    ("barrier", "{:.6f}", 12),
    ("state", "{:d}", 7),
    ("states", "{:d}", 8),
    ("computations", "{:d}", 14),
)


@dataclass(frozen=True)
class EventCatalog(Result):
    """The outcome of ``find_events``: the events out of one state.

    Attributes
    ----------
    system : System
        The state: the minimum of the energy that the searches started from,
        with ``energy`` in ``info``.
    energy : float64
        Its energy in eV.
    temperature : float64
        Temperature in K of the rates and of the window.
    events : polars.DataFrame
        One row per event found, by rising barrier: ``barrier`` and
        ``reverse_barrier`` (float64, eV, from the state and from the product
        to the saddle point), ``rate`` (float64, 1/ps), ``count`` (int32,
        searches that found it) and ``relevant`` (bool, whether its barrier
        lies within the window above the lowest, the events that count in the
        confidence and that kinetic Monte Carlo draws from).
    saddles : tuple of System
        The saddle point of each event, in the order of ``events``, with
        ``energy`` in ``info``.
    products : tuple of System
        The state that each event leads to, a minimum of the energy, in the
        order of ``events``, with ``energy`` in ``info``.
    confidence : float64
        Confidence reached: the expected fraction of the relevant events
        found, weighted by how often a search finds each.
    searches : int32
        Number of searches made.
    outcomes : dict
        Number of searches of each outcome, by name: ``"new event"``,
        ``"known event"``, ``"not converged"`` (the dimer found no saddle
        point), ``"barrier out of range"`` (below 0 or above
        ``max_barrier``) and ``"not connected"`` (the saddle point does not
        lead back to the state on one side and elsewhere on the other).
    computations : int64
        Number of energies and forces computed.
    """

    system: System
    energy: float
    temperature: float
    events: pl.DataFrame
    saddles: tuple[System, ...]
    products: tuple[System, ...]
    confidence: float
    searches: int
    outcomes: dict[str, int]
    computations: int


@dataclass(frozen=True)
class KineticMonteCarloResult(Result):
    """The outcome of ``kinetic_monte_carlo``.

    Attributes
    ----------
    system : System
        The last state, with ``energy`` in ``info``.
    times : numpy.ndarray
        (steps + 1,) float64 time of each state from the first, in ps.
    energies : numpy.ndarray
        (steps + 1,) float64 energy of each state in eV.
    barriers : numpy.ndarray
        (steps,) float64 barrier of the event of each step in eV.
    events : numpy.ndarray
        (steps,) int32 row of the event of each step in the ``events`` of the
        catalog of the state it left.
    states : numpy.ndarray
        (steps + 1,) int32 index of each state in ``catalogs``: a state
        visited again keeps its index.
    catalogs : tuple of EventCatalog
        The events of each distinct state visited, in the order of the first
        visits; ``catalogs[i].system`` is state i.
    computations : int64
        Number of energies and forces computed.
    """

    system: System
    times: np.ndarray
    energies: np.ndarray
    barriers: np.ndarray
    events: np.ndarray
    states: np.ndarray
    catalogs: tuple[EventCatalog, ...]
    computations: int


def _confidence(events: int, hits: int) -> float:
    # the largest root of C = 1 - exp(-C hits / events) in [0, 1): zero
    # unless the searches hit the events found more than once on average
    if events == 0 or hits <= events:
        return 0.0
    x = hits / events
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if 1.0 - math.exp(-middle * x) > middle:
            low = middle
        else:
            high = middle
    return low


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
    distance: Any,
    barrier_difference: Any,
    max_force: Any,
    max_steps: Any,
    max_step: Any,
    seed: Any,
) -> dict[str, Any]:
    confidence = _positive("confidence", confidence)
    if not confidence < 1.0:
        raise InvalidParameter(f"confidence must be below 1, not {confidence!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise InvalidParameter(f"seed must be an integer of at least 0, not {seed!r}")
    return {
        "temperature": _positive("temperature", temperature),
        "confidence": confidence,
        "radius": _positive("radius", radius),
        "magnitude": _positive("magnitude", magnitude),
        "window": _positive("window", window),
        "max_barrier": _positive("max_barrier", max_barrier),
        "max_searches": _count("max_searches", max_searches, 1),
        "prefactor": _positive("prefactor", prefactor),
        "distance": _positive("distance", distance),
        "barrier_difference": _positive("barrier_difference", barrier_difference),
        "max_force": _positive("max_force", max_force),
        "max_steps": _count("max_steps", max_steps, 1),
        "max_step": _positive("max_step", max_step),
        "seed": int(seed),
    }


class _Compare:
    """The largest distance an atom moved between two configurations of the
    same atoms in the same box, through the periodic boundaries; with every
    atom free to move under a calculator blind to shifts, after taking away
    the shift of them all."""

    def __init__(self, system: System, calculator: Calculator):
        self.__box = system.box
        movable = (
            system.table["movable"].to_numpy().astype(bool)
            if "movable" in system.table.columns
            else np.ones((len(system), 3), dtype=bool)
        )
        self.__shifts = bool(movable.all()) and calculator._translation_invariant

    def __call__(self, a: System, b: System) -> float:
        d = self.__box.minimum_image(
            np.asarray(a["positions"]) - np.asarray(b["positions"])
        )
        if self.__shifts:
            d = d - d.mean(axis=0)
        return float(np.sqrt((d * d).sum(axis=1)).max())


def _relaxed(
    system: System, calculator: Calculator, max_force: float, max_steps: int
) -> tuple[System, bool, int]:
    m = _minimize.relaxed(
        system, calculator, max_force=_RELAX * max_force, max_steps=max_steps
    )
    return m.system, m.converged, m.steps + 1


def _search(
    system: System,
    calculator: Calculator,
    options: dict[str, Any],
    key: tuple[int, ...],
    centers: Any,
    log: Any,
    state: tuple[System, int] | None = None,
) -> EventCatalog:
    """find_events without checking its options: key seeds the random
    numbers of each search, state is the relaxed state and the computations
    it took when known."""
    computations = 0
    if state is None:
        start, converged, computations = _relaxed(
            system, calculator, options["max_force"], options["max_steps"]
        )
        if not converged:
            raise CalculationFailed(
                f"the state did not relax within {options['max_steps']} steps"
            )
    else:
        start, computations = state
    e0 = float(start.info["energy"])
    n = len(start)
    movable = (
        start.table["movable"].to_numpy().astype(bool)
        if "movable" in start.table.columns
        else np.ones((n, 3), dtype=bool)
    )
    free = movable.any(axis=1)
    if callable(centers):
        centers = centers(start)
    if centers is None:
        chosen = free
    else:
        chosen = np.asarray(centers)
        if chosen.shape != (n,) or chosen.dtype != bool:
            raise InvalidParameter(f"centers must be a ({n},) bool mask")
        chosen = chosen & free
    pool = np.flatnonzero(chosen)
    if len(pool) == 0:
        raise InvalidParameter("no atom free to move among the centers")
    compare = _Compare(start, calculator)
    positions = np.asarray(start["positions"], dtype=float)
    kt = BOLTZMANN * options["temperature"]
    needed = -math.log1p(-options["confidence"]) / options["confidence"]

    barriers: list[float] = []
    reverses: list[float] = []
    counts: list[int] = []
    saddles: list[System] = []
    products: list[System] = []
    outcomes = dict.fromkeys(_OUTCOMES, 0)

    def window() -> tuple[np.ndarray, int, int]:
        b = np.array(barriers)
        relevant = b <= b.min() + options["window"] * kt if len(b) else b > 0
        return relevant, int(relevant.sum()), int(np.array(counts)[relevant].sum())

    writer = _Log(log)
    searches = 0
    try:
        if writer.on:
            writer.title("events of a state (dimer searches)")
            writer.comment(
                f"{n} atoms, {len(pool)} centers, energy {e0!r} eV",
                f"potential: {calculator!r}",
                f"machine: {_machine()}",
                f"temperature {options['temperature']!r} K, confidence "
                f"{options['confidence']!r}, window {options['window']!r} kT",
                "",
            )
            writer.columns(_SEARCH_COLUMNS)
        while searches < options["max_searches"]:
            relevant, found, hits = window()
            if found and hits >= needed * found:
                break
            rng = np.random.default_rng([*key, searches])
            searches += 1
            center = positions[rng.choice(pool)]
            near = (
                np.linalg.norm(start.box.minimum_image(positions - center), axis=1)
                <= options["radius"]
            ) & free
            shift = np.zeros_like(positions)
            shift[near] = rng.normal(0.0, options["magnitude"], (int(near.sum()), 3))
            shift *= movable
            row, barrier = -1, math.nan
            saddle = dimer(
                start.with_columns(positions=positions + shift),
                calculator,
                mode=shift,
                max_force=options["max_force"],
                max_steps=options["max_steps"],
                max_step=options["max_step"],
            )
            computations += saddle.computations
            if not saddle.converged:
                outcome = "not converged"
            elif not 0.0 <= saddle.energy - e0 <= options["max_barrier"]:
                outcome = "barrier out of range"
            else:
                barrier = saddle.energy - e0
                step = _OFFSET * saddle.mode / np.abs(saddle.mode).max()
                ends, settled = [], True
                for sign in (1.0, -1.0):
                    end, converged, made = _relaxed(
                        saddle.system.with_columns(
                            positions=np.asarray(saddle.system["positions"])
                            + sign * step
                        ),
                        calculator,
                        options["max_force"],
                        options["max_steps"],
                    )
                    computations += made
                    settled = settled and converged
                    ends.append(end)
                back = [compare(end, start) < options["distance"] for end in ends]
                if not settled or sum(back) != 1:
                    outcome = "not connected"
                else:
                    product = ends[1] if back[0] else ends[0]
                    reverse = saddle.energy - float(product.info["energy"])
                    known = [
                        i
                        for i in range(len(barriers))
                        if abs(barriers[i] - barrier) < options["barrier_difference"]
                        and compare(saddles[i], saddle.system) < options["distance"]
                    ]
                    if known:
                        row = known[0]
                        counts[row] += 1
                        outcome = "known event"
                    else:
                        row = len(barriers)
                        barriers.append(barrier)
                        reverses.append(reverse)
                        counts.append(1)
                        saddles.append(saddle.system)
                        products.append(product)
                        outcome = "new event"
            outcomes[outcome] += 1
            if writer.on:
                relevant, found, hits = window()
                writer.row(
                    searches,
                    row,
                    barrier,
                    found,
                    hits,
                    _confidence(found, hits),
                    computations,
                )
        if writer.on:
            writer.comment(
                ", ".join(f"{k}: {v}" for k, v in outcomes.items()),
                f"{searches} searches, {writer.wall:.2f} s",
            )
    finally:
        writer.close()

    relevant, found, hits = window()
    order = np.argsort(np.array(barriers), kind="stable")
    b = np.array(barriers, dtype=np.float64)[order]
    events = pl.DataFrame(
        {
            "barrier": b,
            "reverse_barrier": np.array(reverses, dtype=np.float64)[order],
            "rate": options["prefactor"] * np.exp(-b / kt),
            "count": np.array(counts, dtype=np.int32)[order],
            "relevant": np.asarray(relevant, dtype=bool)[order],
        },
        schema={
            "barrier": pl.Float64,
            "reverse_barrier": pl.Float64,
            "rate": pl.Float64,
            "count": pl.Int32,
            "relevant": pl.Boolean,
        },
    )
    return EventCatalog(
        system=start,
        energy=e0,
        temperature=options["temperature"],
        events=events,
        saddles=tuple(saddles[i] for i in order),
        products=tuple(products[i] for i in order),
        confidence=_confidence(found, hits),
        searches=searches,
        outcomes=outcomes,
        computations=computations,
    )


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
    prefactor: float = 10.0,
    distance: float = 0.1,
    barrier_difference: float = 0.01,
    max_force: float = 0.01,
    max_steps: int = 1000,
    max_step: float = 0.2,
    seed: int = 0,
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
    prefactor : float64, optional
        Attempt frequency of every event, in THz. Default 10.0.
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
        distance,
        barrier_difference,
        max_force,
        max_steps,
        max_step,
        seed,
    )
    _check(calculator)
    return _search(system, calculator, options, (options["seed"], 1, 0), centers, log)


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
    prefactor: float = 10.0,
    distance: float = 0.1,
    barrier_difference: float = 0.01,
    max_force: float = 0.01,
    max_steps: int = 1000,
    max_step: float = 0.2,
    seed: int = 0,
    log: Any = None,
) -> KineticMonteCarloResult:
    """Runs adaptive kinetic Monte Carlo: at each step the events out of the
    state are found as ``find_events`` finds them, or taken from the first
    visit, one of the relevant events is drawn by its rate, and the time
    advances by a random residence time of the state.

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
        Number of events to make.
    confidence, radius, magnitude, window, max_barrier, max_searches, prefactor, distance, barrier_difference, max_force, max_steps, max_step : optional
        The searches of each new state, as in ``find_events``.
    centers : numpy.ndarray or callable, optional
        (N,) bool mask of the atoms a search may centre on, the same in every
        state, or a function of each relaxed state that gives it. Default
        None: every atom free to move.
    seed : int32, optional
        Seed of the searches and of the draws of events and times. Default
        0.
    log : str, os.PathLike or stream, optional
        Writes a row for each step to this file, which it overwrites, or to
        this stream: the time, the energy, the barrier crossed, the state and
        the states known. Default None, writing none.

    Returns
    -------
    KineticMonteCarloResult
        The states visited, their times and energies, the events crossed and
        the catalog of events of each distinct state.

    Raises
    ------
    InvalidParameter
        For invalid options, a mask of another shape, centers with no atom
        free to move, or a calculator that does not compute energies and
        forces.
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
        distance,
        barrier_difference,
        max_force,
        max_steps,
        max_step,
        seed,
    )
    steps = _count("steps", steps, 0)
    _check(calculator)
    seed = options["seed"]
    catalogs: list[EventCatalog] = []
    computations = 0

    def visit(state: System, relaxed: tuple[System, int] | None) -> int:
        # the index of the state, its events found when it is new
        nonlocal computations
        if relaxed is not None:
            compare = _Compare(relaxed[0], calculator)
            for i, known in enumerate(catalogs):
                if (
                    abs(known.energy - float(relaxed[0].info["energy"]))
                    < options["barrier_difference"]
                    and compare(known.system, relaxed[0]) < options["distance"]
                ):
                    return i
        catalog = _search(
            state, calculator, options, (seed, 1, len(catalogs)), centers, None, relaxed
        )
        computations += catalog.computations
        relevant = catalog.events["relevant"].to_numpy()
        if not relevant.any():
            raise CalculationFailed(
                f"no event out of state {len(catalogs)} within "
                f"{catalog.searches} searches"
            )
        catalogs.append(catalog)
        return len(catalogs) - 1

    times = np.zeros(steps + 1)
    energies = np.zeros(steps + 1)
    barriers = np.zeros(steps)
    events = np.zeros(steps, dtype=np.int32)
    states = np.zeros(steps + 1, dtype=np.int32)
    writer = _Log(log)
    try:
        states[0] = visit(system, None)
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
            writer.columns(_STEP_COLUMNS)
            writer.row(0, 0.0, energies[0], math.nan, 0, 1, computations)
        for step in range(steps):
            catalog = catalogs[states[step]]
            relevant = np.flatnonzero(catalog.events["relevant"].to_numpy())
            rates = catalog.events["rate"].to_numpy()[relevant]
            u1, u2 = np.random.default_rng([seed, 2, step]).random(2)
            pick, dt = _choose(rates, u1, u2)
            row = int(relevant[pick])
            product = catalog.products[row]
            states[step + 1] = visit(product, (product, 0))
            times[step + 1] = times[step] + dt
            energies[step + 1] = catalogs[states[step + 1]].energy
            barriers[step] = catalog.events["barrier"][row]
            events[step] = row
            if writer.on:
                writer.row(
                    step + 1,
                    times[step + 1],
                    energies[step + 1],
                    barriers[step],
                    int(states[step + 1]),
                    len(catalogs),
                    computations,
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
    )
