# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The events out of the states of a kinetic Monte Carlo: searches from
random displacements, side by side where asked, and the events of earlier
states taken over where the surroundings are the same.

Which searches of earlier states count in a new one is decided centre by
centre: those from an atom whose surroundings, every atom within a distance of
it, a rigid motion takes onto the surroundings of an atom searched before
(_kmc_matching.py). The events that they found are guesses here, each
converged again in the whole new state; a centre with a guess that does not
come back is searched afresh. The other centres are new, and searched until
they alone reach the confidence, and the centres taken over keep theirs. A
state that is an earlier one moved as a whole, atoms of a kind exchanged,
needs no computation. The idea is that of the recycling of Xu and Henkelman
(2008), with the local surroundings of the kinetic ART."""

import math
import threading
import warnings
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import polars as pl

from mdapy.calculators._base import Calculator, in_double
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import num_threads
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import _minimize
from mdapy.simulation._dimer import dimer
from mdapy.simulation._log import _Log, _machine
from mdapy.simulation.monte_carlo._kmc_matching import (
    Motion,
    Surroundings,
    covered,
    kinds,
    motions,
    paired,
    shift,
)
from mdapy.units import AMU_A2_PER_PS2_TO_EV, BOLTZMANN

# the minima are relaxed to this fraction of the largest force at the saddle
# points
_RELAX = 0.1
# each side of a saddle point is minimized from a step along the mode that
# moves no atom more than this along x, y or z, in Å
_OFFSET = 0.2
# the displacement in Å of the finite differences of the prefactors
_DIFFERENCE = 0.005
# the frequency in THz of an eigenvalue of 1 eV/(Å² amu) of a dynamical matrix
_THZ = 1.0 / (2.0 * math.pi * math.sqrt(AMU_A2_PER_PS2_TO_EV))
# the prefactor in THz of an event whose own has no value
_FIXED = 10.0
# the states whose neighbors are kept to compare others with
_KEPT = 16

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
        One row per event found, by rising barrier, after them those that a
        walk with ``basins`` found later: ``barrier`` and
        ``reverse_barrier`` (float64, eV, from the state and from the product
        to the saddle point), ``prefactor`` (float64, THz), ``rate``
        (float64, 1/ps), ``count`` (int32, searches that found it, those of
        earlier states of a walk among them) and ``relevant`` (bool, whether
        its barrier lies within the window above the lowest, the events that
        count in the confidence and that kinetic Monte Carlo draws from).
        With ``prefactor="vineyard"`` an event that is not relevant has NaN
        for its prefactor and its rate.
    saddles : sequence of System
        The saddle point of each event, in the order of ``events``, with
        ``energy`` in ``info``.
    products : sequence of System
        The state that each event leads to, a minimum of the energy, in the
        order of ``events``, with ``energy`` in ``info``.
    confidence : float64
        Confidence reached: the expected fraction of the relevant events
        found, weighted by how often a search finds each. In a walk, the
        lower of that of the centers searched in this state and that of the
        centers taken over from earlier ones.
    searches : int32
        Number of searches made in this state.
    outcomes : dict
        Number of searches of each outcome, by name: ``"new event"``,
        ``"known event"``, ``"not converged"`` (the dimer found no saddle
        point), ``"barrier out of range"`` (below 0 or above
        ``max_barrier``) and ``"not connected"`` (the saddle point does not
        lead back to the state on one side and elsewhere on the other).
    computations : int64
        Number of energies and forces computed.
    reused : int32
        Number of searches of earlier states of a walk that count here: those
        that found an event, from centers whose surroundings are the same. 0
        for ``find_events``.
    """

    system: System
    energy: float
    temperature: float
    events: pl.DataFrame
    saddles: Sequence[System]
    products: Sequence[System]
    confidence: float
    searches: int
    outcomes: dict[str, int]
    computations: int
    reused: int = 0


def _counting(barriers: np.ndarray, inside: np.ndarray, window: float) -> np.ndarray:
    """(E,) bool the events of a state of a basin that count, inside those
    that stay in it: up to the window above the lowest that leaves, above the
    lowest of all where none does."""
    leaving = barriers[~inside]
    lowest = (leaving if len(leaving) else barriers).min(initial=math.inf)
    return barriers <= lowest + window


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


class _Compare:
    """The largest distance an atom moved between two configurations of the
    same atoms in the same box, through the periodic boundaries; with every
    atom free to move under a calculator blind to shifts, after taking away
    the shift of them all."""

    def __init__(self, system: System, calculator: Calculator):
        self.__box = system.box
        self.__shifts = (
            bool(_movable(system).all()) and calculator._translation_invariant
        )

    def __call__(self, a: System, b: System) -> float:
        d = self.__box.minimum_image(
            np.asarray(a["positions"]) - np.asarray(b["positions"])
        )
        if self.__shifts:
            d = d - d.mean(axis=0)
        return float(np.sqrt((d * d).sum(axis=1)).max())


@dataclass(frozen=True)
class _Event:
    # an event out of a state: energies in eV, the direction of the dimer at
    # its saddle point, and its prefactor in THz where it is known
    barrier: float
    reverse: float
    saddle: System
    mode: np.ndarray
    product: System
    prefactor: float = math.nan
    # where its saddle point went when it was converged further, to tell it
    # from another
    closer: System | None = None


class _Events:
    """The events found out of a state, each once, with the searches that
    found them by the atom that each search was centred on."""

    def __init__(self, start: System, compare: _Compare, options: dict[str, Any]):
        self.events: list[_Event] = []
        self.hits: dict[int, Counter] = {}
        self._compare = compare
        self.__same = (options["barrier_difference"], options["distance"])
        self.__window = options["window"] * BOLTZMANN * options["temperature"]

    def row(self, event: _Event) -> int | None:
        """The row of the event, None where it is not here."""
        for row in self.__near(event):
            known = self.events[row]
            if any(
                self._compare(saddle, event.saddle) < self.__same[1]
                for saddle in (known.saddle, known.closer)
                if saddle is not None
            ):
                return row
        return None

    def doubtful(self, event: _Event) -> list[int]:
        """The rows of the events that may be this one, though their saddle
        points are apart: those of the same barrier and product."""
        return [
            row
            for row in self.__near(event)
            if self._compare(self.events[row].product, event.product) < self.__same[1]
        ]

    def __near(self, event: _Event) -> list[int]:
        return [
            row
            for row, known in enumerate(self.events)
            if abs(known.barrier - event.barrier) < self.__same[0]
        ]

    def relevant(self) -> np.ndarray:
        """(E,) bool, whether each barrier is within the window."""
        b = np.array([e.barrier for e in self.events], dtype=float)
        return b <= b.min() + self.__window if len(b) else b > 0

    def counts(self, centers: np.ndarray | None = None) -> np.ndarray:
        """(E,) int64 searches from the centers of a mask, all without one,
        that found each event."""
        out = np.zeros(len(self.events), dtype=np.int64)
        for center, rows in self.hits.items():
            if centers is None or centers[center]:
                for row, count in rows.items():
                    out[row] += count
        return out

    def found(self, centers: np.ndarray | None = None) -> tuple[int, int]:
        """The relevant events that searches from the centers found, and how
        many of these searches found one."""
        counts = self.counts(centers)[self.relevant()]
        return int((counts > 0).sum()), int(counts.sum())


class _Made(Sequence):
    """The saddle points, products or directions of a state that a rigid
    motion made of another, made when they are asked for: a long walk has many
    such states."""

    def __init__(self, count: int, make: Callable[[int], Any]):
        self.__count, self.__make = count, make

    def __len__(self) -> int:
        return self.__count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[k] for k in range(*index.indices(len(self))))
        return self.__make(range(self.__count)[index])


def _displaced(start: System, system: System) -> np.ndarray:
    return start.box.minimum_image(
        np.asarray(system["positions"]) - np.asarray(start["positions"])
    )


def _movable(system: System) -> np.ndarray:
    return (
        system.table["movable"].to_numpy().astype(bool)
        if "movable" in system.table.columns
        else np.ones((len(system), 3), dtype=bool)
    )


class _Crew:
    """Runs independent pieces of work, up to a number of them side by side
    on threads of Python, and gives their results in order: the kernels of
    MDAPY's potentials leave the interpreter free while they compute, each on
    its own thread. What one gives does not depend on the others."""

    def __init__(self, count: int):
        self.count = count

    def run(
        self, work: Callable[[Any, Callable[..., bool]], Any], items: Iterable[Any]
    ) -> Iterator[Any]:
        """work(item, stop) of each item, in their order. The pieces begun
        ahead of a result that ends the use of this iterator are dropped:
        stop(...) is then True, for the callbacks of their steps."""
        if self.count == 1:
            for item in items:
                yield work(item, lambda *_: False)
            return
        ended = threading.Event()

        def stop(*_: Any) -> bool:
            return ended.is_set()

        rest = iter(items)
        with num_threads(1), ThreadPoolExecutor(self.count) as pool:
            begun = []
            try:
                while True:
                    while len(begun) < self.count:
                        try:
                            begun.append(pool.submit(work, next(rest), stop))
                        except StopIteration:
                            break
                    if not begun:
                        return
                    yield begun.pop(0).result()
            finally:
                ended.set()
                for future in begun:
                    future.cancel()


@dataclass
class _State:
    # A state with its events: the direction of the dimer at each saddle point,
    # for each center the rows of the events that its searches found, with how
    # many found each, and the centers
    catalog: EventCatalog
    modes: Sequence
    hits: dict[int, Counter]
    pool: np.ndarray
    distances: np.ndarray | None = None  # (centers, 64), not of a moved state
    # of a state that was searched: the seed of its searches, the centers new
    # in it and those taken over, how many searches from each were made on
    # joining a basin, where the centers taken over come from and up to which
    # barrier their events were converged here on joining
    key: tuple[int, ...] = ()
    groups: tuple[np.ndarray, ...] = ()
    further: tuple[int, ...] = ()
    taken: tuple["_Taken", ...] = ()
    up_to: float = -math.inf
    # of a moved state: the state it is, the motion and the atom there of each
    origin: tuple[int, Motion, np.ndarray] | None = None


@dataclass
class _Taken:
    # centers of a new state taken over from an earlier one, by its index: the
    # atom there of each atom here, the turn of the motion, which centers, and
    # which atoms have the same surroundings
    state: int
    partner: np.ndarray
    turn: np.ndarray
    centers: np.ndarray
    whole: np.ndarray


class _Finder:
    """Finds the events of one state after another, and keeps them.

    Parameters
    ----------
    calculator : Calculator
        Computes energies and forces.
    options : dict
        The checked options of find_events.
    centers : numpy.ndarray, callable or None
        The atoms a search may centre on.
    reuse : float64 or None
        How far around an atom, in Å, its surroundings must be those of an
        atom searched before for its searches to count; None to search every
        state afresh.
    """

    def __init__(
        self,
        calculator: Calculator,
        options: dict[str, Any],
        centers: Any = None,
        reuse: float | None = None,
    ):
        self.states: list[_State] = []
        self.__calculator = calculator
        self.__options = options
        self.__centers = centers
        self.__reuse = reuse
        # calculators that do not say that they compute on several threads of
        # Python at once compute for one search at a time
        count = options["parallel"]
        several = calculator._concurrent and calculator.device == "cpu"
        self.__crew = _Crew(count if several else 1)
        self.__near: OrderedDict[int, Surroundings] = OrderedDict()
        self.__kind: np.ndarray | None = None

    # ---- the parts of a search

    def relaxed(self, system: System, stop: Any = None) -> tuple[System, bool, int]:
        """The minimum near a system, whether it converged and the
        computations it took."""
        m = _minimize.relaxed(
            system,
            self.__calculator,
            max_force=_RELAX * self.__options["max_force"],
            max_steps=self.__options["max_steps"],
            callback=stop,
        )
        return m.system, m.converged, m.steps + 1

    def __climbed(
        self,
        start: System,
        places: np.ndarray,
        mode: np.ndarray,
        stop: Any,
        tighter: float = 1.0,
    ):
        return dimer(
            start.with_columns(positions=places),
            self.__calculator,
            mode=mode,
            max_force=tighter * self.__options["max_force"],
            max_steps=self.__options["max_steps"],
            max_step=self.__options["max_step"],
            callback=stop,
        )

    def __search(
        self,
        start: System,
        compare: _Compare,
        places: np.ndarray,
        mode: np.ndarray,
        stop: Any,
    ) -> tuple[str, float, _Event | None, int]:
        """The outcome of a dimer from places: its name, "event" for one
        that found an event, the barrier, the event and the computations."""
        e0 = float(start.info["energy"])
        saddle = self.__climbed(start, places, mode, stop)
        made = saddle.computations
        if not saddle.converged:
            return "not converged", math.nan, None, made
        barrier = saddle.energy - e0
        if not 0.0 <= barrier <= self.__options["max_barrier"]:
            return "barrier out of range", math.nan, None, made
        step = _OFFSET * saddle.mode / np.abs(saddle.mode).max()
        ends, settled = [], True
        for sign in (1.0, -1.0):
            end, converged, computations = self.relaxed(
                saddle.system.with_columns(
                    positions=np.asarray(saddle.system["positions"]) + sign * step
                ),
                stop,
            )
            made += computations
            settled = settled and converged
            ends.append(end)
        back = [compare(end, start) < self.__options["distance"] for end in ends]
        if not settled or sum(back) != 1:
            return "not connected", barrier, None, made
        product = ends[1] if back[0] else ends[0]
        reverse = saddle.energy - float(product.info["energy"])
        event = _Event(barrier, reverse, saddle.system, saddle.mode, product)
        return "event", barrier, event, made

    def __add(self, events: _Events, event: _Event) -> tuple[int, bool, int]:
        """The row of an event, appended where it is new, whether it is, and
        the computations. Where the energy is flat, two searches end far apart
        on the way to one saddle point, within the same largest force. So an
        event with the barrier and the product of one that is known is
        converged further together with it, ten times each round: the two are
        one when they meet, and two when they no longer approach."""
        row, made = events.row(event), 0
        if row is not None:
            return row, False, made
        for row in events.doubtful(event):
            pair = [events.events[row], event]
            places = [e.closer or e.saddle for e in pair]
            modes = [e.mode for e in pair]
            gap, tighter = events._compare(*places), 1.0
            while True:
                tighter *= 0.1
                for k in range(2):
                    saddle = self.__climbed(
                        places[k], places[k]["positions"], modes[k], None, tighter
                    )
                    places[k], modes[k] = saddle.system, saddle.mode
                    made += saddle.computations
                before, gap = gap, events._compare(*places)
                if gap < self.__options["distance"] or gap > 0.5 * before:
                    break
            events.events[row] = replace(pair[0], closer=places[0])
            event = replace(event, closer=places[1])
            if gap < self.__options["distance"]:
                return row, False, made
        events.events.append(event)
        return len(events.events) - 1, True, made

    def __random(
        self,
        start: System,
        compare: _Compare,
        pool: np.ndarray,
        movable: np.ndarray,
        key: tuple[int, ...],
        stop: Any,
    ) -> tuple[int, tuple[str, float, _Event | None, int]]:
        """A search from a random displacement of the atoms around one of
        the atoms pool: that atom and the outcome."""
        rng = np.random.default_rng(key)
        positions = np.asarray(start["positions"], dtype=float)
        atom = int(rng.choice(pool))
        away = start.box.minimum_image(positions - positions[atom])
        near = np.linalg.norm(away, axis=1) <= self.__options["radius"]
        near &= movable.any(axis=1)
        push = np.zeros_like(positions)
        push[near] = rng.normal(0.0, self.__options["magnitude"], (int(near.sum()), 3))
        push *= movable
        return atom, self.__search(start, compare, positions + push, push, stop)

    def __again(
        self, start: System, compare: _Compare, guess: _Event, stop: Any
    ) -> tuple[_Event | None, int]:
        """An event of an earlier state converged in this one, None where the
        saddle point or the product is not near its place there, and the
        computations."""
        places = np.asarray(guess.saddle["positions"])
        saddle = self.__climbed(start, places, guess.mode, stop)
        made = saddle.computations
        e0 = float(start.info["energy"])
        barrier = saddle.energy - e0
        near = self.__options["distance"]
        if (
            saddle.converged
            and 0.0 <= barrier <= self.__options["max_barrier"]
            and compare(saddle.system, guess.saddle) < near
        ):
            product, converged, computations = self.relaxed(guess.product, stop)
            made += computations
            if converged and compare(product, guess.product) < near:
                reverse = saddle.energy - float(product.info["energy"])
                return replace(
                    guess,
                    barrier=barrier,
                    reverse=reverse,
                    saddle=saddle.system,
                    mode=saddle.mode,
                    product=product,
                ), made
        return None, made

    # ---- the events of a state

    def pool(self, start: System) -> np.ndarray:
        """(N,) bool the atoms that a search from a state may centre on."""
        n = len(start)
        free = _movable(start).any(axis=1)
        centers = self.__centers
        if callable(centers):
            centers = centers(start)
        if centers is not None:
            chosen = np.asarray(centers)
            if chosen.shape != (n,) or chosen.dtype != bool:
                raise InvalidParameter(f"centers must be a ({n},) bool mask")
            free = chosen & free
        if not free.any():
            raise InvalidParameter("no atom free to move among the centers")
        return free

    def find(
        self,
        system: System,
        key: tuple[int, ...],
        *,
        relaxed: bool = False,
        last: int | None = None,
        log: Any = None,
    ) -> EventCatalog:
        """The events out of a state, kept as the next of ``states``: key
        seeds the random numbers of its searches, relaxed tells that the
        system is at a minimum, and last is the state it was reached from."""
        options = self.__options
        start, made = system, 0
        if not relaxed:
            start, converged, made = self.relaxed(system)
            if not converged:
                raise CalculationFailed(
                    f"the state did not relax within {options['max_steps']} steps"
                )
        pool = self.pool(start)
        taken: list[_Taken] = []
        here = None
        if self.__reuse is not None:
            here = self.__surroundings(len(self.states), start)
            same = self.__moved_state(start, here, pool)
            if same is not None:
                self.states.append(self.__as_moved(start, pool, made, *same))
                return self.states[-1].catalog
            taken = self.__taken(start, here, pool, last)

        compare = _Compare(start, self.__calculator)
        movable = _movable(start)
        events = _Events(start, compare, options)
        made += self.__take_over(start, compare, events, taken)
        old = np.zeros(len(start), dtype=bool)
        for t in taken:
            old |= t.centers
        reused = int(events.counts().sum())
        new = pool & ~old
        fresh = Counter()  # searches from the new centers and from the old
        needed = -math.log1p(-options["confidence"]) / options["confidence"]
        outcomes = dict.fromkeys(_OUTCOMES, 0)

        def lacking() -> str | None:
            # the centers that need another search: the new ones until they
            # reach the confidence, then those taken over should they fall
            # short of it
            nonlocal new, old
            of_old, hits_old = events.found(old)
            if new.any():
                found, hits = events.found(new)
                # new centers without events of their own end after as many
                # searches as all the events need
                empty = found == 0 and of_old and fresh["new"] >= needed * of_old
                if not empty and not (found and hits >= needed * found):
                    return "new"
            if of_old and hits_old < needed * of_old:
                return "old"
            if not events.found()[0]:  # nothing at all: every center, from now
                new, old = new | old, np.zeros_like(old)
                return "new"
            return None

        writer = _Log(log)
        searches = 0
        try:
            if writer.on:
                writer.title("events of a state (dimer searches)")
                writer.comment(
                    f"{len(start)} atoms, {int(pool.sum())} centers, energy "
                    f"{float(start.info['energy'])!r} eV",
                    f"potential: {self.__calculator!r}",
                    f"machine: {_machine()}",
                    f"temperature {options['temperature']!r} K, confidence "
                    f"{options['confidence']!r}, window {options['window']!r} kT",
                    "",
                )
                writer.columns(_SEARCH_COLUMNS)
            while searches < options["max_searches"]:
                group = lacking()
                if group is None:
                    break
                atoms = np.flatnonzero(new if group == "new" else old)
                begun = self.__crew.run(
                    lambda k, stop, atoms=atoms: self.__random(
                        start, compare, atoms, movable, (*key, k), stop
                    ),
                    range(searches, options["max_searches"]),
                )
                for atom, outcome in begun:
                    searches += 1
                    fresh[group] += 1
                    name, barrier, event, computations = outcome
                    made += computations
                    row = -1
                    if event is not None:
                        row, first, more = self.__add(events, event)
                        made += more
                        events.hits.setdefault(atom, Counter())[row] += 1
                        name = "new event" if first else "known event"
                    outcomes[name] += 1
                    if writer.on:
                        found, hits = events.found()
                        writer.row(
                            searches,
                            row,
                            barrier,
                            found,
                            hits,
                            _confidence(found, hits),
                            made,
                        )
                    if lacking() != group:
                        begun.close()
                        break
            made += self.__prefactors(start, events)
            if writer.on:
                writer.comment(
                    ", ".join(f"{k}: {v}" for k, v in outcomes.items()),
                    f"{searches} searches, {writer.wall:.2f} s",
                )
        finally:
            writer.close()

        groups = tuple(part for part in (new, old) if part.any())
        state = self.__state(
            start, pool, events, self.__reached(events, groups), searches, outcomes,
            made, reused,
        )  # fmt: skip
        if here is not None:
            state.distances = here.distances[pool]
        state.key, state.groups, state.further = key, groups, (0,) * len(groups)
        state.taken = tuple(taken)
        self.states.append(state)
        return state.catalog

    def __reached(self, events: _Events, groups: Sequence[np.ndarray]) -> float:
        # the lowest confidence of the groups of centers; centers without
        # events have none to miss
        found = [events.found(group) for group in groups]
        return min((_confidence(*f) for f in found if f[0]), default=0.0)

    def extend(self, index: int, inside: Callable[[], np.ndarray]) -> tuple[bool, int]:
        """Searches a state on until the events that leave its basin reach
        the confidence by themselves, also among those above the window of the
        state alone: inside gives of each event at the time the state of the
        basin that it leads to, -1 for none. A moved state has the searches of
        the one that it is, and both the same events. Whether the confidence
        was reached within ``max_searches``, and the computations."""
        options = self.__options
        window = options["window"] * BOLTZMANN * options["temperature"]
        needed = -math.log1p(-options["confidence"]) / options["confidence"]
        origin = self.states[index].origin
        source = index if origin is None else origin[0]
        total = 0
        while True:
            state = self.states[source]
            catalog = state.catalog
            within = inside() >= 0
            barriers = catalog.events["barrier"].to_numpy()
            counting = _counting(barriers, within, window)
            events = self.__events_of(state)
            groups, further = list(state.groups), list(state.further)
            searches, outcomes = catalog.searches, dict(catalog.outcomes)
            taken, up_to, reused = state.taken, state.up_to, catalog.reused

            def lacking(
                counting=counting, within=within, events=events, groups=groups,
                further=further,
            ) -> int | None:  # fmt: skip
                # the first group of centers that needs another search
                inner = max(1, int((counting & within).sum()))
                for k, group in enumerate(groups):
                    counts = events.counts(group)
                    for part in (events.relevant(), counting & ~within):
                        found = int((counts[part] > 0).sum())
                        if found and counts[part].sum() < needed * found:
                            return k
                    if not found and further[k] < needed * inner:
                        return k
                return None

            # first the events that earlier states know, beyond the window of
            # this one alone
            highest = barriers[~within].min(initial=math.inf) + window
            if taken and up_to < highest:
                up_to = highest
                taken = [replace(t, centers=t.centers.copy()) for t in taken]
                before = np.any([t.centers for t in taken], axis=0)
                reused -= int(events.counts().sum())
                start = catalog.system
                made = self.__take_over(start, events._compare, events, taken, up_to)
                reused += int(events.counts().sum())
                made += self.__prefactors(start, events)
                lost = before & ~np.any(
                    [np.zeros_like(before), *(t.centers for t in taken)], axis=0
                )
                if lost.any():  # searched afresh
                    groups = [*(g & ~lost for g in groups), lost]
                    further.append(0)
            elif (group := lacking()) is None:
                made = self.__prefactors(catalog.system, events, counting)
                if made == 0:
                    return True, total
            elif searches >= options["max_searches"]:
                return False, total
            else:
                made = 0
                atoms = np.flatnonzero(groups[group])
                movable = _movable(catalog.system)
                begun = self.__crew.run(
                    lambda k, stop: self.__random(
                        catalog.system, events._compare, atoms, movable,
                        (*state.key, k), stop,
                    ),
                    range(searches, options["max_searches"]),
                )  # fmt: skip
                for atom, (name, _, event, computations) in begun:
                    searches += 1
                    further[group] += 1
                    made += computations
                    if event is not None:
                        row, first, more = self.__add(events, event)
                        made += more
                        events.hits.setdefault(atom, Counter())[row] += 1
                        name = "new event" if first else "known event"
                    outcomes[name] += 1
                    # of a new event it is not known yet where it leads
                    if len(events.events) > len(barriers) or lacking() != group:
                        begun.close()
                        break
                made += self.__prefactors(catalog.system, events)
            total += made
            grown = self.__state(
                catalog.system, state.pool, events, self.__reached(events, groups),
                searches, outcomes, catalog.computations + made, reused,
                len(barriers),
            )  # fmt: skip
            self.states[source] = replace(
                grown, distances=state.distances, key=state.key, groups=tuple(groups),
                further=tuple(further), taken=tuple(taken), up_to=up_to,
            )  # fmt: skip
            for k, other in enumerate(self.states):
                if other.origin is not None and other.origin[0] == source:
                    self.states[k] = self.__as_moved(
                        other.catalog.system, other.pool, other.catalog.computations,
                        *other.origin,
                    )  # fmt: skip

    def __events_of(self, state: _State) -> _Events:
        catalog = state.catalog
        events = _Events(
            catalog.system,
            _Compare(catalog.system, self.__calculator),
            self.__options,
        )
        names = ("barrier", "reverse_barrier", "prefactor")
        events.events = [
            _Event(barrier, reverse, saddle, mode, product, prefactor)
            for barrier, reverse, prefactor, saddle, mode, product in zip(
                *(catalog.events[name].to_list() for name in names),
                catalog.saddles,
                state.modes,
                catalog.products,
            )
        ]
        events.hits = {atom: Counter(rows) for atom, rows in state.hits.items()}
        return events

    def __state(
        self, start, pool, events, confidence, searches, outcomes, made, reused,
        known=0,
    ) -> _State:  # fmt: skip
        # the first events, known before, stay where they are
        options = self.__options
        relevant = events.relevant()
        found = events.events
        order = known + np.argsort([e.barrier for e in found[known:]], kind="stable")
        order = np.concatenate([np.arange(known), order]).astype(int)
        b = np.array([found[k].barrier for k in order], dtype=np.float64)
        prefactors = np.array([found[k].prefactor for k in order], dtype=np.float64)
        kt = BOLTZMANN * options["temperature"]
        table = pl.DataFrame(
            {
                "barrier": b,
                "reverse_barrier": np.array(
                    [found[k].reverse for k in order], dtype=np.float64
                ),
                "prefactor": prefactors,
                "rate": prefactors * np.exp(-b / kt),
                "count": events.counts()[order].astype(np.int32),
                "relevant": np.asarray(relevant, dtype=bool)[order],
            },
            schema={
                "barrier": pl.Float64,
                "reverse_barrier": pl.Float64,
                "prefactor": pl.Float64,
                "rate": pl.Float64,
                "count": pl.Int32,
                "relevant": pl.Boolean,
            },
        )
        catalog = EventCatalog(
            system=start,
            energy=float(start.info["energy"]),
            temperature=options["temperature"],
            events=table,
            saddles=tuple(found[k].saddle for k in order),
            products=tuple(found[k].product for k in order),
            confidence=confidence,
            searches=searches,
            outcomes=outcomes,
            computations=made,
            reused=reused,
        )
        place = np.empty(len(order), dtype=int)
        place[order] = np.arange(len(order))
        hits = {
            atom: Counter({int(place[row]): n for row, n in rows.items()})
            for atom, rows in events.hits.items()
        }
        return _State(catalog, tuple(found[k].mode for k in order), hits, pool)

    def __rows(self, system: System, atoms: np.ndarray) -> Iterator[np.ndarray]:
        """Of each of the atoms, (3, N, 3) float64 second derivatives of the
        energy in eV/Å², from central differences of the forces."""
        x = np.asarray(system["positions"], dtype=float)
        calculator = in_double(self.__calculator)

        def work(atom: int, stop: Any) -> np.ndarray:
            lists = _minimize._Neighbors(calculator)
            out = np.empty((3, *x.shape))
            for a in range(3):
                forces = []
                for sign in (1.0, -1.0):
                    moved = x.copy()
                    moved[atom, a] += sign * _DIFFERENCE
                    state = system.with_columns(positions=moved)
                    result = calculator.compute(
                        state, ("energy", "forces"), neighbors=lists.of(state)
                    )
                    forces.append(np.asarray(result.forces, dtype=float))
                out[a] = (forces[1] - forces[0]) / (2.0 * _DIFFERENCE)
            return out

        return self.__crew.run(work, [int(k) for k in atoms])

    def __prefactors(
        self, start: System, events: _Events, which: np.ndarray | None = None
    ) -> int:
        """Puts the prefactors of the events that lack one: the one given,
        or Vineyard's of those of a mask, the relevant ones without one, from
        every atom or those around the one that moves the farthest, the others
        held. Returns the computations."""
        given = self.__options["prefactor"]
        if given != "vineyard":
            events.events = [replace(e, prefactor=given) for e in events.events]
            return 0
        made = 0
        x = np.asarray(start["positions"], dtype=float)
        movable = _movable(start)
        root = np.sqrt(np.repeat(_minimize._masses(start), 3)).reshape(-1, 3)
        known: dict[int, np.ndarray] = {}  # the rows of the state itself
        for k in np.flatnonzero(events.relevant() if which is None else which):
            event = events.events[k]
            if not math.isnan(event.prefactor):
                continue
            d = _displaced(start, event.saddle)
            hub = np.linalg.norm(d - d.mean(axis=0), axis=1).argmax()
            away = np.linalg.norm(start.box.minimum_image(x - x[hub]), axis=1)
            atoms = np.flatnonzero(
                (away <= (self.__options["prefactor_radius"] or np.inf))
                & movable.any(axis=1)
            )
            missing = np.array([a for a in atoms if a not in known], dtype=int)
            known.update(zip(missing.tolist(), list(self.__rows(start, missing))))
            made += 6 * (len(missing) + len(atoms))
            free = movable[atoms].reshape(-1)
            scale = root[atoms].reshape(-1)[free]
            values = []
            # every atom free: without the three translations of them all
            whole = (
                len(atoms) == len(start)
                and movable.all()
                and self.__calculator._translation_invariant
            )
            for rows in (
                [known[a] for a in atoms.tolist()],
                list(self.__rows(event.saddle, atoms)),
            ):
                h = np.array(rows)[:, :, atoms].reshape(3 * len(atoms), -1)
                h = h[np.ix_(free, free)] / np.outer(scale, scale)
                h = 0.5 * (h + h.T)
                if whole:
                    t = np.tile(np.eye(3), len(atoms)) * scale
                    t /= np.linalg.norm(t, axis=1, keepdims=True)
                    keep = np.eye(len(scale)) - t.T @ t
                    h = keep @ h @ keep
                w = np.linalg.eigvalsh(h)
                if whole:
                    w = np.delete(w, np.argsort(np.abs(w))[:3])
                values.append(w)
            first, after = values
            if (first <= 0.0).any() or (after < 0.0).sum() != 1:
                warnings.warn(
                    f"the event over {event.barrier:.4f} eV has no prefactor of its "
                    f"own: {int((first <= 0.0).sum())} modes of the state and "
                    f"{int((after < 0.0).sum())} of the saddle point have negative "
                    f"curvature, not 0 and 1; it takes {_FIXED} THz",
                    RuntimeWarning,
                    stacklevel=2,
                )
                value = _FIXED
            else:
                logs = np.log(first).sum() - np.log(after[after > 0.0]).sum()
                value = _THZ * math.exp(0.5 * logs)
            events.events[k] = replace(event, prefactor=value)
        return made

    # ---- what earlier states tell of a new one

    def __surroundings(self, index: int, system: System | None = None) -> Surroundings:
        kept = self.__near
        if index in kept:
            kept.move_to_end(index)
            return kept[index]
        if system is None:
            system = self.states[index].catalog.system
        if self.__kind is None:
            self.__kind = kinds(system)
        movable = _movable(system)
        kept[index] = Surroundings(
            system, self.__kind, None if movable.all() else movable, self.__reuse
        )
        while len(kept) > _KEPT:
            kept.popitem(last=False)
        return kept[index]

    def __rarest(self, distances: np.ndarray, atoms: np.ndarray) -> tuple[int, Any]:
        # of these atoms, the one whose distances are farthest from the usual
        own = distances[atoms]
        k = int(np.abs(own - np.median(own, axis=0)).sum(axis=1).argmax())
        return int(atoms[k]), own[k]

    def __moved_state(
        self, start: System, here: Surroundings, pool: np.ndarray
    ) -> tuple[int, Motion, np.ndarray] | None:
        """An earlier state that a rigid motion takes onto this one as a
        whole, centers onto centers: its index, the motion and the atom there
        of each atom."""
        near = self.__options["distance"]
        if not self.__calculator._translation_invariant:
            return None
        energy = float(start.info["energy"])
        atom, own = None, None
        for index, state in enumerate(self.states):
            if (
                state.distances is None
                or abs(state.catalog.energy - energy)
                >= self.__options["barrier_difference"]
                or state.pool.sum() != pool.sum()
            ):
                continue
            if atom is None:
                atom, own = self.__rarest(here.distances, np.flatnonzero(pool))
            alike = np.abs(state.distances - own).max(axis=1) < 2.0 * near
            for other in np.flatnonzero(state.pool)[alike]:
                there = self.__surroundings(index)
                for motion in motions(there, int(other), here, atom, near):
                    if motion.local:
                        continue
                    partner = paired(there, here, motion, near)
                    if (partner >= 0).all() and np.array_equal(
                        state.pool[partner], pool
                    ):
                        return index, motion, partner
        return None

    def __as_moved(
        self,
        start: System,
        pool: np.ndarray,
        made: int,
        index: int,
        motion: Motion,
        partner: np.ndarray,
    ) -> _State:
        state = self.states[index]
        there, energy = state.catalog, float(start.info["energy"])
        up = energy + there.events["barrier"].to_numpy()
        down = up - there.events["reverse_barrier"].to_numpy()

        def moved(item: System, energy: float) -> System:
            d = _displaced(there.system, item)[partner] @ motion.turn
            columns = {"positions": np.asarray(start["positions"]) + d}
            # what a calculator gives each atom goes with it
            if "forces" in item.table.columns:
                forces = np.asarray(item["forces"])
                columns["forces"] = forces[partner] @ motion.turn
            if "atomic_energies" in item.table.columns:
                columns["atomic_energies"] = np.asarray(item["atomic_energies"])[
                    partner
                ]
            return start.with_columns(**columns).with_info(
                energy=float(energy), virial=None, stress=None
            )

        catalog = replace(
            there,
            system=start,
            energy=energy,
            saddles=_Made(len(up), lambda k: moved(there.saddles[k], up[k])),
            products=_Made(len(up), lambda k: moved(there.products[k], down[k])),
            searches=0,
            outcomes=dict.fromkeys(_OUTCOMES, 0),
            computations=made,
            reused=int(there.events["count"].sum()),
        )
        hits = {
            int(k): state.hits[int(partner[k])]
            for k in np.flatnonzero(pool)
            if int(partner[k]) in state.hits
        }
        modes = _Made(
            len(up), lambda k: np.asarray(state.modes[k])[partner] @ motion.turn
        )
        return _State(catalog, modes, hits, pool, origin=(index, motion, partner))

    def __taken(
        self, start: System, here: Surroundings, pool: np.ndarray, last: int | None
    ) -> list[_Taken]:
        """The centers of this state whose surroundings were searched before:
        first those where the last state is still as it was, then those that
        look like others anywhere before."""
        near = self.__options["distance"]
        invariant = self.__calculator._translation_invariant
        taken: list[_Taken] = []
        rest = pool.copy()
        if last is not None:
            state = self.states[last]
            before = self.__surroundings(last)
            d = _displaced(state.catalog.system, start)
            whole_box = invariant and here.movable is None and len(start) > 1
            by = shift(np.median(d, axis=0) if whole_box else np.zeros(3))
            partner = paired(before, here, by, near)
            whole = covered(before, here, partner)
            these = pool & whole
            these[these] = state.pool[partner[these]]
            if these.any():
                rest &= ~these
                taken.append(_Taken(last, partner, by.turn, these, whole))
        distances = here.distances
        while invariant and rest.any():
            atom, own = self.__rarest(distances, np.flatnonzero(rest))
            found = self.__like(here, atom, own, rest)
            if found is None:
                rest[atom] = False  # it is new
                continue
            taken.append(found)
            rest &= ~found.centers
        return taken

    def __like(
        self, here: Surroundings, atom: int, own: np.ndarray, rest: np.ndarray
    ) -> _Taken | None:
        """The centers among rest, atom one of them, that a rigid motion
        makes of centers of an earlier state."""
        near = self.__options["distance"]
        for index in range(len(self.states) - 1, -1, -1):
            state = self.states[index]
            if state.distances is None:
                continue
            alike = np.abs(state.distances - own).max(axis=1) < 2.0 * near
            for other in np.flatnonzero(state.pool)[alike]:
                there = self.__surroundings(index)
                for motion in motions(there, int(other), here, atom, near):
                    partner = paired(there, here, motion, near)
                    whole = covered(there, here, partner)
                    these = rest & whole
                    these[these] = state.pool[partner[these]]
                    if these[atom]:
                        return _Taken(index, partner, motion.turn, these, whole)
        return None

    def __take_over(
        self,
        start: System,
        compare: _Compare,
        events: _Events,
        taken: list[_Taken],
        up_to: float | None = None,
    ) -> int:
        """Converges here the events that the centers taken over found, or
        that happen where the surroundings are the same, and counts the
        searches of these centers; a center with an event that does not come
        back leaves ``taken``. The events are those up to the window above the
        lowest barrier, or those not yet here with barriers up to a given
        one. Returns the computations."""
        options = self.__options
        positions = np.asarray(start["positions"], dtype=float)
        guesses: list[_Event] = []
        rows: list[dict[int, int]] = []  # the guess of each row of a state
        for t in taken:
            state = self.states[t.state]
            catalog = state.catalog
            table = catalog.events
            there = t.partner >= 0
            found = set()
            for atom in np.flatnonzero(t.centers):
                found |= set(state.hits.get(int(t.partner[atom]), ()))
            of: dict[int, int] = {}
            rows.append(of)
            for row in range(len(table)):
                d = _displaced(catalog.system, catalog.saddles[row])
                if row not in found:
                    hub = np.linalg.norm(d - d.mean(axis=0), axis=1).argmax()
                    if not t.whole[t.partner == hub].any():
                        continue
                e = _displaced(catalog.system, catalog.products[row])

                def placed(vectors: np.ndarray, t=t, there=there) -> np.ndarray:
                    out = np.zeros_like(positions)
                    out[there] = vectors[t.partner[there]] @ t.turn
                    return out

                guess = _Event(
                    table["barrier"][row],
                    table["reverse_barrier"][row],
                    start.with_columns(positions=positions + placed(d)),
                    placed(np.asarray(state.modes[row])),
                    start.with_columns(positions=positions + placed(e)),
                    table["prefactor"][row],
                )
                for k, known in enumerate(guesses):
                    if (
                        abs(known.barrier - guess.barrier)
                        < options["barrier_difference"]
                        and compare(known.saddle, guess.saddle) < options["distance"]
                    ):
                        of[row] = k
                        break
                else:
                    of[row] = len(guesses)
                    guesses.append(guess)

        # the guesses within the window above the lowest barrier, those here
        # already or the guesses left
        window = options["window"] * BOLTZMANN * options["temperature"]
        made = 0
        place: dict[int, int | None] = {}
        here_before = {
            k
            for k, guess in enumerate(guesses)
            if up_to is not None and events.row(guess) is not None
        }
        while True:
            left = [
                k
                for k in range(len(guesses))
                if k not in place and k not in here_before
            ]
            highest = up_to
            if highest is None:
                known = [e.barrier for e in events.events]
                known = known or [guesses[k].barrier for k in left]
                highest = min(known, default=0.0) + window
            todo = [k for k in left if guesses[k].barrier <= highest]
            if not todo:
                break
            converged = self.__crew.run(
                lambda k, stop: self.__again(start, compare, guesses[k], stop), todo
            )
            for (event, computations), k in zip(converged, todo):
                made += computations
                if event is None:
                    place[k] = None
                    continue
                row, first, more = self.__add(events, event)
                made += more
                if first or up_to is None:
                    place[k] = row
                else:  # here before, and with it the searches that found it
                    here_before.add(k)
        for t, of in zip(taken, rows):
            for atom in np.flatnonzero(t.centers):
                hits = self.states[t.state].hits.get(int(t.partner[atom]))
                if hits is None:
                    continue
                if any(place.get(of[row], -1) is None for row in hits):
                    t.centers[atom] = False
                    events.hits.pop(int(atom), None)
                    continue
                here = Counter()
                for row, n in hits.items():
                    if of[row] in place:
                        here[place[of[row]]] += n
                if here:
                    events.hits.setdefault(int(atom), Counter()).update(here)
        taken[:] = [t for t in taken if t.centers.any()]
        return made
