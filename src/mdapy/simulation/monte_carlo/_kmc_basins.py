# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Steps of a kinetic Monte Carlo that leave a basin, a group of states which
the walk crosses between again and again, at once: the last state inside and
the time are drawn together from their exact distribution.

The draw (_Escape) is the path factorization of Athènes and Bulatov (2014),
in continuous time. The states are eliminated one after another, the present
one last; the rates left are those of the walk seen only outside the states
eliminated. Backwards, each jump of that walk is split into those that went
through the state and those that did not (binomial), the time spent in the
state is drawn for its arrivals (gamma) and the excursions from it for this
time (Poisson). Rates are only added, multiplied and divided, so that each
keeps its relative accuracy however far apart they are. Nothing is asked of
the rates, such as detailed balance.

The set may depend on the walk so far, but on nothing later: the times at
which the walk leaves it are then stopping times, and by the strong Markov
property the walk seen at them is distributed as the plain one. Here
(_Basins) two states are joined once the walk has crossed between them a
number of times, and basins that meet are merged, unless

- the searches of one of the states ended below the confidence;
- one of the states would have no way out;
- an atom would move through half the box or more among the states and where
  they lead: the minimum image between two states of the walk would no longer
  be how the atoms moved;
- there would be more than _LARGEST states.

Events count within the window above the lowest that leaves the basin, not
above the lowest of all, which is that of the jumps inside. On joining, the
searches of each state therefore go on until the events that leave the basin
reach the confidence by themselves. Of a state that has none, as many more
searches are made as its events inside need to reach the confidence, 4.65
for each at 0.99; when they still find none, it is taken to have none."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mdapy.calculators._base import Calculator
from mdapy.simulation.monte_carlo._kmc_events import _Compare, _counting, _Finder
from mdapy.units import BOLTZMANN

# the most states of a basin: eliminating them takes their number cubed
_LARGEST = 200
# counts above this are drawn from a normal distribution, or a Poisson
# distribution for a rare share of them: integers and doubles end there, and
# the width of such a count is below 1e-7 of it
_MANY = 1e15


def _poisson(rng: np.random.Generator, mean: np.ndarray) -> np.ndarray:
    many = mean > _MANY
    out = rng.poisson(np.where(many, 0.0, mean)).astype(float)
    if many.any():
        m = mean[many]
        out[many] = np.rint(m + np.sqrt(m) * rng.standard_normal(len(m)))
    return out


def _binomial(rng: np.random.Generator, n: np.ndarray, p: np.ndarray) -> np.ndarray:
    many = n > _MANY
    out = rng.binomial(np.where(many, 0.0, n).astype(np.int64), p).astype(float)
    if many.any():
        n, p = n[many], p[many]
        rare = np.minimum(p, 1.0 - p)
        mean = n * rare
        few = mean < 1e8
        k = np.rint(
            mean + np.sqrt(mean * (1.0 - rare)) * rng.standard_normal(len(mean))
        )
        k[few] = _poisson(rng, mean[few])
        out[many] = np.where(p > 0.5, n - k, k)
    return out


class _Escape:
    """The way of a walk out of a set of states.

    Parameters
    ----------
    rates : numpy.ndarray
        (N, N) float64 rates among the states, the diagonal zero.
    out : numpy.ndarray
        (N,) float64 rate of each state out of the set.
    start : int32
        The state the walk is in.
    """

    def __init__(self, rates: np.ndarray, out: np.ndarray, start: int):
        n = len(out)
        self.order = np.array([*(k for k in range(n) if k != start), start])
        q = np.column_stack([rates[np.ix_(self.order, self.order)], out[self.order]])
        # of each state, outside those eliminated before: the rate at which it
        # is left, that of excursions back to it, and for each jump among the
        # states after it the share that goes through it
        self.leaving = np.empty(n)
        self.returning = np.empty(n)
        self.through: list[np.ndarray] = []
        for k in range(n):
            self.leaving[k] = q[k, k + 1 :].sum()
            self.returning[k] = q[k, k]
            rest = q[k + 1 :, k + 1 :]
            via = np.multiply.outer(q[k + 1 :, k] / self.leaving[k], q[k, k + 1 :])
            rest += via
            self.through.append(
                np.divide(via, rest, out=np.zeros_like(via), where=rest > 0.0)
            )

    def draw(self, rng: np.random.Generator) -> tuple[int, np.ndarray, np.ndarray]:
        """The last state before the walk is out, the time spent in each
        state and the number of times each was left."""
        n = len(self.order)
        jumps = np.zeros((n, n + 1))
        jumps[n - 1, n] = 1.0
        times, visits = np.zeros(n), np.zeros(n)
        arrivals = 1.0
        for k in range(n - 1, -1, -1):
            if k < n - 1:
                rest = jumps[k + 1 :, k + 1 :]
                part = _binomial(rng, rest, self.through[k])
                rest -= part
                jumps[k + 1 :, k] = part.sum(axis=1)
                jumps[k, k + 1 :] = part.sum(axis=0)
                arrivals = part.sum()
            if arrivals > 0.0:
                times[k] = rng.standard_gamma(arrivals) / self.leaving[k]
                back = _poisson(rng, np.array([times[k] * self.returning[k]]))[0]
                jumps[k, k] = back
                visits[k] = arrivals + back
        last = int(self.order[int(np.flatnonzero(jumps[:, n])[0])])
        back = np.argsort(self.order)
        return last, times[back], visits[back]


@dataclass(frozen=True)
class _Basin:
    # the states, the rates among them, and of each the rows and the rates of
    # the events that leave
    states: tuple[int, ...]
    rates: np.ndarray
    rows: list[np.ndarray]
    leaving: list[np.ndarray]


class _Basins:
    """The basins of a walk.

    Parameters
    ----------
    finder : _Finder
        Has the events of the states.
    calculator : Calculator
        Computes energies and forces.
    options : dict
        The checked options of find_events.
    crossings : int32
        How often the walk crosses between two states until they are joined.
    """

    def __init__(
        self,
        finder: _Finder,
        calculator: Calculator,
        options: dict,
        crossings: int,
    ):
        self.__made = 0
        self.__finder = finder
        self.__calculator = calculator
        self.__options = options
        self.__crossings = crossings
        self.__crossed: Counter = Counter()
        self.__joined: dict[int, set[int]] = {}  # the links of each state
        self.__of: dict[int, _Basin] = {}
        self.__refused: set[tuple[int, ...]] = set()
        # of each event the state it leads to, and those it does not lead to
        self.__leads: dict[tuple[int, int], int] = {}
        self.__not: dict[tuple[int, int], set[int]] = {}

    def of(self, state: int) -> _Basin | None:
        """The basin of a state, None where it is in none."""
        return self.__of.get(state)

    def leave(
        self, state: int, rng: np.random.Generator, choose: Callable
    ) -> tuple[int, int, np.ndarray, np.ndarray]:
        """The way out of the basin of a state: the last state, the row of
        the event there, and the time in each state and the number of times
        each was left, in the order of the states of the basin."""
        basin = self.__of[state]
        out = np.array([r.sum() for r in basin.leaving])
        escape = _Escape(basin.rates, out, basin.states.index(state))
        last, times, visits = escape.draw(rng)
        pick = choose(basin.leaving[last], rng.random(), 0.0)[0]
        return basin.states[last], int(basin.rows[last][pick]), times, visits

    def made(self) -> int:
        """The computations since the last call."""
        made, self.__made = self.__made, 0
        return made

    def crossed(self, before: int, after: int) -> bool:
        """Counts a crossing between two states and joins them when it is
        time; whether events may have been added to the catalogs."""
        pair = (min(before, after), max(before, after))
        self.__crossed[pair] += 1
        one, other = (self.__members(k) for k in pair)
        states = tuple(sorted({*one, *other}))
        if (
            self.__crossed[pair] < self.__crossings
            or one == other
            or states in self.__refused
        ):
            return False
        a, b = pair
        self.__joined.setdefault(a, set()).add(b)
        self.__joined.setdefault(b, set()).add(a)
        basin = self.__merged(states)
        if basin is None:
            self.__refused.add(states)
            self.__joined[a].remove(b)
            self.__joined[b].remove(a)
        else:
            self.__of.update(dict.fromkeys(states, basin))
        return True

    def __members(self, state: int) -> tuple[int, ...]:
        basin = self.__of.get(state)
        return (state,) if basin is None else basin.states

    def __merged(self, states: tuple[int, ...]) -> _Basin | None:
        found = self.__finder.states
        if (
            len(states) > _LARGEST
            or any(
                found[i].catalog.confidence < self.__options["confidence"]
                for i in states
            )
            or not self.__within_half_the_box(states, [()] * len(states))
        ):
            return None
        for i in states:
            complete, made = self.__finder.extend(
                i, lambda i=i: self.__inside(i, states)
            )
            self.__made += made
            if not complete:
                return None
        n = len(states)
        window = self.__options["window"] * BOLTZMANN * self.__options["temperature"]
        rates, rows, leaving = np.zeros((n, n)), [], []
        for k, i in enumerate(states):
            inside = self.__inside(i, states)
            events = found[i].catalog.events
            counts = _counting(events["barrier"].to_numpy(), inside >= 0, window)
            rate = events["rate"].to_numpy()
            for row in np.flatnonzero(counts & (inside >= 0)):
                rates[k, states.index(inside[row])] += rate[row]
            rows.append(np.flatnonzero(counts & (inside < 0)))
            leaving.append(rate[rows[-1]])
        # every state must lead out, if through others
        out = np.array([r.sum() > 0.0 for r in leaving])
        for _ in states:
            out |= (rates[:, out] > 0.0).any(axis=1)
        if not out.all() or not self.__within_half_the_box(states, rows):
            return None
        return _Basin(states, rates, rows, leaving)

    def __inside(self, i: int, states: tuple[int, ...]) -> np.ndarray:
        """(E,) int64 of each event of state i the one of the states that it
        leads to, -1 for none."""
        found = self.__finder.states
        here = found[i].catalog
        energies = (
            here.energy
            + (here.events["barrier"] - here.events["reverse_barrier"]).to_numpy()
        )
        compare = None
        out = np.full(len(energies), -1)
        for row, energy in enumerate(energies.tolist()):
            event = (i, row)
            if event not in self.__leads:
                tried = self.__not.setdefault(event, {i})
                product = None
                for j in states:
                    if j in tried:
                        continue
                    tried.add(j)
                    other = found[j].catalog
                    if (
                        abs(other.energy - energy)
                        >= self.__options["barrier_difference"]
                    ):
                        continue
                    if product is None:
                        product = here.products[row]
                    if compare is None:
                        compare = _Compare(here.system, self.__calculator)
                    if compare(other.system, product) < self.__options["distance"]:
                        self.__leads[event] = j
                        break
            if self.__leads.get(event) in states:
                out[row] = self.__leads[event]
        return out

    def __within_half_the_box(self, states: tuple[int, ...], rows: list) -> bool:
        """Whether no atom moves through half the box or more among the
        states and the products of these rows of theirs."""
        found = self.__finder.states
        box = found[states[0]].catalog.system.box
        periodic = np.asarray(box.pbc, dtype=bool)
        if not periodic.any():
            return True
        half = 0.5 * float(np.asarray(box.thickness)[periodic].min())
        place = {i: np.asarray(found[i].catalog.system["positions"]) for i in states}
        # how each atom moved from the first state, along the links between them
        moved = {states[0]: np.zeros_like(place[states[0]])}
        left = [states[0]]
        while left:
            i = left.pop()
            for j in self.__joined[i]:
                if j not in moved:
                    moved[j] = moved[i] + box.minimum_image(place[j] - place[i])
                    left.append(j)
        low, high = moved[states[0]].copy(), moved[states[0]].copy()
        for i, leaving in zip(states, rows):
            ends = [np.zeros_like(low)]
            for row in leaving:
                product = found[i].catalog.products[row]
                ends.append(
                    box.minimum_image(np.asarray(product["positions"]) - place[i])
                )
            for end in ends:
                np.minimum(low, moved[i] + end, out=low)
                np.maximum(high, moved[i] + end, out=high)
        return bool(np.linalg.norm(high - low, axis=1).max() < half)
