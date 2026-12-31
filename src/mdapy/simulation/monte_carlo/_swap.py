# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Metropolis Monte Carlo (Metropolis et al. 1953) of swaps: two atoms of
different elements trade places, at constant composition. The kernel
(monte_carlo/swap.h) draws many swaps at once and decides those apart enough
for their energy changes to add, each on its own; the proof of detailed
balance is there."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mdapy.calculators._base import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import SYMBOLS
from mdapy.errors import (
    CalculationFailed,
    Cancelled,
    InvalidParameter,
    MissingProperty,
)
from mdapy.neighbor import NeighborList
from mdapy.simulation._log import _apart, _Log, _machine
from mdapy.simulation.monte_carlo._kmc import _count, _positive
from mdapy.units import BOLTZMANN

# what goes with an atom to its new place, of the columns of a system; and
# what was computed of the atoms before, which no longer holds
_WITH_THE_ATOM = ("element", "type", "mass", "velocities")
_COMPUTED = ("forces", "atomic_energies", "atomic_virials")

_AT_ONCE = 5000  # batches on the GPU, some tenths of a second

_COLUMNS = (
    ("drawn", "{:d}", 14),
    ("attempted", "{:d}", 14),
    ("accepted", "{:d}", 14),
    ("energy", "{:.6f}", 18),
)
_SWEEPS = ("sweeps", "{:.4f}", 14)  # with a max_distance


@dataclass(frozen=True)
class SwapMonteCarloResult(Result):
    """The outcome of ``swap_monte_carlo``.

    Attributes
    ----------
    system : System
        The atoms after the last swap, with ``energy`` in ``info``: the
        element, and the type, the mass and the velocity where the system has
        them, are those of the atom now at each place; the other columns stay
        with the place.
    records : polars.DataFrame
        The start and then one row every ``record_every`` swaps drawn:
        ``drawn``, ``attempted`` and ``accepted`` (int64, the swaps so far)
        and ``energy`` (float64, eV); with ``max_distance`` also ``sweeps``
        (float64).
    drawn : int64
        Number of swaps drawn.
    attempted : int64
        Number of swaps attempted: of those drawn, the ones that did not
        overlap an earlier one of their batch, whose energy change was
        computed. With ``max_distance``, those of two atoms with nothing to
        swap, such as two of one element, do not count.
    accepted : int64
        Number of swaps accepted.
    acceptance : float64
        ``accepted`` over ``attempted``, NaN if none was attempted.
    sweeps : float64 or None
        With ``max_distance``, how often each pair of neighbors was tried in
        the mean: the swaps drawn that did not overlap an earlier one of
        their batch, those with nothing to swap too, over the number of
        pairs. None without.
    """

    system: System
    records: pl.DataFrame
    drawn: int
    attempted: int
    accepted: int
    acceptance: float
    sweeps: float | None = None


def _mask_of(mask: Any, n: int) -> np.ndarray | None:
    if mask is None:
        return None
    out = np.asarray(mask)
    if out.dtype != bool or out.shape != (n,):
        raise InvalidParameter(f"mask must be a ({n},) bool array, one value per atom")
    return out.copy()


def _distance_of(max_distance: Any) -> float | None:
    return None if max_distance is None else _positive("max_distance", max_distance)


def _pairs_of(pairs: Any) -> tuple[tuple[str, str], ...] | None:
    """The pairs of elements, checked: each of two different ones, none twice."""
    if pairs is None:
        return None
    out: list[tuple[str, str]] = []
    if isinstance(pairs, str) or not isinstance(pairs, Sequence) or len(pairs) == 0:
        raise InvalidParameter(
            f'pairs must be pairs of elements, such as [("Cu", "Ni")], not {pairs!r}'
        )
    for pair in pairs:
        if (
            isinstance(pair, str)
            or not isinstance(pair, Sequence)
            or len(pair) != 2
            or not all(isinstance(e, str) and e in SYMBOLS for e in pair)
            or pair[0] == pair[1]
        ):
            raise InvalidParameter(f"{pair!r} is not a pair of different elements")
        if any(set(pair) == set(known) for known in out):
            raise InvalidParameter(f"the pair {pair!r} is given twice")
        out.append((pair[0], pair[1]))
    return tuple(out)


def _check_potential(calculator: Calculator, max_distance: float | None) -> None:
    """Refuses a potential that swaps do not take, or a distance beyond its
    cutoff."""
    if not hasattr(calculator, "_swap_chain"):
        raise InvalidParameter(
            "swaps need an EAM, a NEP or a MIRAP potential, not "
            f"{type(calculator).__name__}"
        )
    refused = getattr(calculator, "_no_swaps", None)
    if refused is not None:
        raise InvalidParameter(refused)
    if max_distance is not None and max_distance > calculator.cutoff:
        raise InvalidParameter(
            f"max_distance is {max_distance} Å, beyond the cutoff of the "
            f"potential, {calculator.cutoff} Å"
        )


class _Swaps:
    """The swaps of a system, which may be done in several phases: what trades
    places, and the batches drawn so far."""

    def __init__(
        self,
        calculator: Calculator,
        system: System,
        pairs: Any,
        mask: Any,
        seed: int,
        max_distance: float | None = None,
    ):
        _check_potential(calculator, max_distance)
        self.__on_gpu = getattr(calculator, "device", "cpu") == "cuda"
        if "element" not in system.table.columns:
            raise MissingProperty("swaps need the element column")
        self.__calculator = calculator
        self.__mask = _mask_of(mask, len(system))
        self.__seed = seed
        self.__max_distance = max_distance
        self.batches = 0
        self.scattered = False  # whether there may be no pair of neighbors to swap
        self.__placed: Any = None  # the chain of a run on the GPU, used again
        names = _pairs_of(pairs)
        elements = system.table["element"].to_physical().to_numpy()
        if self.__mask is not None:
            elements = elements[self.__mask]
        present = [SYMBOLS[z] for z in np.unique(elements)]
        if names is None:
            if len(present) < 2:
                raise InvalidParameter(
                    f"swaps need atoms of two elements; those that may move are {present}"
                )
            names = tuple(
                (a, b) for k, a in enumerate(present) for b in present[k + 1 :]
            )
        else:
            missing = sorted({e for pair in names for e in pair} - set(present))
            if missing:
                raise InvalidParameter(
                    f"no atom of {missing} may move; there are {present}"
                )
        species = calculator._species(system)  # the elements the potential has
        # which of its models that is, where the potential has several: the
        # chain on the GPU is made later, after other systems perhaps
        self.__model = getattr(calculator, "_swap_model", ())
        if self.__mask is not None:
            species = species[self.__mask]
        first = {
            SYMBOLS[z]: int(species[k])
            for z, k in zip(*np.unique(elements, return_index=True))
        }
        if any(first[a] == first[b] for a, b in names):
            raise InvalidParameter(
                "every atom of an average-atom potential is alike: swaps need the "
                "potential of the elements"
            )
        self.pairs = names
        self.__indices = [(first[a], first[b]) for a, b in names]

    def __getstate__(self) -> dict[str, Any]:
        """For a restart: without what is on the GPU, made again when used."""
        return self.__dict__ | {"_Swaps__placed": None}

    def chain(self, system: System, neighbors: NeighborList) -> Any:
        """The chain of the atoms as they are, from a list that holds every
        pair within the cutoff."""
        chain = self.__calculator._swap_chain(
            system,
            neighbors,
            self.__indices,
            self.__mask,
            self.__seed,
            self.__max_distance or 0.0,
        )
        return self.__checked(chain)

    def __checked(self, chain: Any) -> Any:
        if self.__max_distance is not None and chain.near == 0 and not self.scattered:
            raise InvalidParameter(
                "no two atoms that may move are closer than max_distance, "
                f"{self.__max_distance} Å"
            )
        return chain

    def chain_on_device(
        self, atoms: Any, neighbors: Any, box: tuple, species: np.ndarray
    ) -> Any:
        """The chain of the atoms of the dynamics on the GPU as they are, from
        its list; species: (N,) int32, of the atoms now."""
        if self.__placed is None:
            self.__placed = self.__calculator._swap_chain_on_device(
                *self.__model, self.__indices, self.__seed, self.__max_distance or 0.0
            )
        self.__placed.place_atoms(atoms, neighbors, *box, species, self.__mask)
        return self.__checked(self.__placed)

    def advance(
        self,
        chain: Any,
        batches: int,
        temperature: float,
        progress: Any = None,
        cancel: Any = None,
    ) -> tuple[int, int, int, float, float]:
        """The next batches of the chain: the swaps drawn, attempted and
        accepted, the sum of the energy changes in eV, and the sweeps over
        the pairs of neighbors, 0 without a max_distance."""
        first, kt = self.batches, BOLTZMANN * temperature
        self.batches += batches
        token = _native_token(cancel)
        if not self.__on_gpu:
            *counts, kept = chain.run(batches, first, kt, progress, token)
            return *counts, self.__sweeps(chain, kept)
        # the GPU takes many batches at once, and is asked to stop between them
        drawn = attempted = accepted = kept = 0
        energy = 0.0
        for start in range(0, batches, _AT_ONCE):
            if token is not None and token.cancelled:
                raise Cancelled("the swaps were cancelled")
            count = min(_AT_ONCE, batches - start)
            counts = chain.run(count, first + start, kt)
            drawn += counts[0]
            attempted += counts[1]
            accepted += counts[2]
            energy += counts[3]
            kept += counts[4]
            if progress is not None:
                progress(start + count, batches)
        return drawn, attempted, accepted, energy, self.__sweeps(chain, kept)

    def __sweeps(self, chain: Any, kept: int) -> float:
        return 0.0 if self.__max_distance is None else kept / chain.near


def _traded(table: pl.DataFrame, origin: np.ndarray) -> pl.DataFrame:
    """The table with the atoms at their new places."""
    moved = [c for c in _WITH_THE_ATOM if c in table.columns]
    return table.with_columns(table.select(moved)[origin])


def swap_monte_carlo(
    system: System,
    calculator: Calculator,
    *,
    temperature: float,
    swaps: int,
    pairs: Sequence[tuple[str, str]] | None = None,
    mask: Any = None,
    max_distance: float | None = None,
    record_every: int | None = None,
    seed: int = 0,
    log: Any = None,
    progress: Any = None,
    cancel: Any = None,
) -> SwapMonteCarloResult:
    """Metropolis Monte Carlo of the arrangement of the elements: atoms of
    different elements trade places, at constant composition and with every
    place fixed.

    Parameters
    ----------
    system : System
        The atoms, with an ``element`` column.
    calculator : EAM, NEP or MIRAP
        The potential, on the processor or on the GPU, a MIRAP without message
        layers and magnetic moments. The swaps are computed in double precision,
        those of a MIRAP on the GPU in the precision of the potential.
    temperature : float64
        Temperature in K, positive.
    swaps : int64
        Number of swaps drawn, rounded up to whole batches. Fewer are
        attempted, about half in a large system: a swap that overlaps an
        earlier one of its batch is dropped and counts for nothing.
        ``attempted`` of the result gives their number.
    pairs : sequence of (str, str), optional
        The pairs of elements that trade places, each drawn as often as any
        other. Default every two elements of the atoms that may move.
    mask : numpy.ndarray, optional
        (N,) bool, the atoms that may move. Default all.
    max_distance : float64, optional
        Only atoms closer than this, in Å, trade places, at most the cutoff
        of the potential. Every two such places are then drawn alike, also
        when their atoms have nothing to swap, and so each pair of elements
        as often as it is found there. Default None, atoms at any distance.
    record_every : int64, optional
        Records the energy every this many swaps drawn, rounded up to whole
        batches. Default as many as there are atoms that may move.
    seed : int64, optional
        Seed of the draws, not negative: the same seed, the same swaps, for
        any number of threads. Default 0.
    log : str, os.PathLike or stream, optional
        Writes each record to this file, which it overwrites, or to this
        stream. Default None, writing none.
    progress : callable, optional
        Called as ``progress(done, total)`` with the swaps drawn.
    cancel : CancelToken, optional
        Stops the run, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    SwapMonteCarloResult
        The atoms at the end, the records and the numbers of swaps.

    Raises
    ------
    InvalidParameter
        For invalid options, a potential that swaps do not take, fewer
        than two elements, a pair without atoms, or no two atoms closer than
        ``max_distance``.
    MissingProperty
        If the system has no elements.
    CalculationFailed
        If the energy is not finite.
    Cancelled
        If cancelled.
    """
    temperature = _positive("temperature", temperature)
    swaps = _count("swaps", swaps, 1)
    seed = _count("seed", seed, 0)
    if seed >= 2**64:
        raise InvalidParameter("seed must be below 2^64")
    max_distance = _distance_of(max_distance)
    move = _Swaps(calculator, system, pairs, mask, seed, max_distance)
    movable = len(system) if mask is None else int(np.count_nonzero(mask))
    every = movable if record_every is None else _count("record_every", record_every, 1)
    _apart(log, calculator)
    chain = move.chain(system, NeighborList.build(system, calculator.cutoff))
    size = chain.size
    batches, every = -(-swaps // size), -(-every // size)
    energy = chain.energy()

    def checked(energy: float) -> float:
        if not math.isfinite(energy):
            raise CalculationFailed("the energy is not finite: atoms may overlap")
        return energy

    columns = _COLUMNS if max_distance is None else (*_COLUMNS, _SWEEPS)
    rows: list[tuple] = [(0, 0, 0, checked(energy), 0.0)[: len(columns)]]
    writer = _Log(log)
    try:
        if writer.on:
            writer.title("Monte Carlo of swaps")
            writer.comment(
                f"{len(system)} atoms, {movable} of them may move",
                f"potential: {calculator!r}",
                f"machine: {_machine()}",
                f"temperature {temperature!r} K, pairs {', '.join('-'.join(p) for p in move.pairs)}, "
                f"{size} swaps a batch, seed {seed}"
                + ("" if max_distance is None else f", max_distance {max_distance} Å"),
                "",
            )
            writer.columns(columns)
            writer.row(*rows[0])
        attempted = accepted = 0
        sweeps = 0.0
        for start in range(0, batches, every):
            count = min(every, batches - start)

            def shown(done: int, _: int, start: int = start) -> None:
                progress((start + done) * size, batches * size)

            _, tried, made, _, swept = move.advance(
                chain, count, temperature, None if progress is None else shown, cancel
            )
            attempted += tried
            accepted += made
            sweeps += swept
            # computed again, not summed: the kept densities gather no rounding
            energy = checked(chain.energy())
            row = ((start + count) * size, attempted, accepted, energy, sweeps)
            rows.append(row[: len(columns)])
            writer.row(*rows[-1])
    finally:
        writer.close()
    table = system.table.drop([c for c in _COMPUTED if c in system.table.columns])
    info = {k: v for k, v in system.info.items() if k not in ("virial", "stress")}
    return SwapMonteCarloResult(
        system=System(
            table=_traded(table, chain.origin),
            box=system.box,
            info=info | {"energy": energy},
        ),
        records=pl.DataFrame(
            rows,
            schema={
                name: pl.Int64 if form == "{:d}" else pl.Float64
                for name, form, _ in columns
            },
            orient="row",
        ),
        drawn=batches * size,
        attempted=attempted,
        accepted=accepted,
        acceptance=accepted / attempted if attempted else math.nan,
        sweeps=None if max_distance is None else sweeps,
    )
