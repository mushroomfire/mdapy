# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Monte Carlo of the magnetic moments of atoms at rest, classical vectors of fixed
sizes, with the energy of a SpinHamiltonian: heat bath, over-relaxation and Metropolis
(monte_carlo/spin_moves.h, with their proofs). The spins are colored so that no two of
one color have a bond; those of a color move at once. The colors come from the bonds of
the system, whatever its box, and are the same on the processor and on the GPU."""

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mdapy import _core
from mdapy.calculators import _gpu
from mdapy.calculators._spin import SpinHamiltonian, _Terms
from mdapy.core.indices import index_dtype
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.simulation._log import _Log, _machine, _on_gpu
from mdapy.simulation.monte_carlo._kmc import _count
from mdapy.units import BOLTZMANN

# what was computed of the moments before, which no longer holds
_COMPUTED = ("forces", "mforces", "atomic_energies", "atomic_virials")
# the moves of SpinChain.run, by the rows of its counts
_MOVES = ("heat_bath", "over_relaxation", "cone", "mirror")
_ROUNDS = 2  # passes of pairs of two colors for each color in a sweep
_LEAST = 0.5  # of the effective share of the samples, below which a run warns
_TUNED = 10  # sweeps between two changes of the width of the steps of Metropolis


@dataclass(frozen=True)
class SpinMonteCarloResult(Result):
    """The outcome of ``spin_monte_carlo``.

    Attributes
    ----------
    averages : polars.DataFrame
        One row for each temperature, in the order given, all float64, each
        average followed by its standard error in a column of the same name
        with ``_error``: ``temperature`` (K, without one), ``energy`` (eV per
        moment), ``heat_capacity`` (of the moments alone, in Boltzmann
        constants per moment), ``magnetization`` (the mean size of the mean
        moment, Bohr magnetons), ``susceptibility`` (squared Bohr magnetons
        per eV and moment), ``binder`` (the cumulant of Binder) and
        ``acceptance`` (without an error). With ``sublattices`` also
        ``magnetization_L``, ``susceptibility_L`` and ``binder_L`` of the
        moments of each label L. With a ``direction`` instead: ``energy``,
        ``magnetization`` (the mean moment along the direction, Bohr
        magnetons), ``torque`` ((3,) float64, eV per moment, the torque of
        the energy on the moments), ``magnetization_L`` along the direction,
        ``acceptance``, and ``effective_share`` (without an error): the
        number of equally weighted samples worth as much as those taken,
        over their number.
    records : polars.DataFrame
        One row every ``record_every`` sweeps: ``temperature`` (float64, K),
        ``sweep`` (int64, counted at each temperature after the
        equilibration), ``energy`` (float64, eV, of the whole system) and
        ``magnetization`` ((3,) float64, the mean moment in Bohr magnetons);
        with ``sublattices`` also ``magnetization_L`` ((3,) float64), the
        mean moment of each label L, and with a ``direction`` ``torque``
        ((3,) float64, eV per moment). Those of a ``direction`` are the
        samples before their weights.
    magnetization : tuple of numpy.ndarray
        For each temperature, (F, 3) float64, the column of ``records``:
        what ``mdapy.properties.magnetism.binder_crossing`` takes.
    systems : tuple of System
        The system at the end of each temperature, its moments in
        ``magmoms`` and its ``energy`` in ``info``.
    """

    averages: pl.DataFrame
    records: pl.DataFrame
    magnetization: tuple[np.ndarray, ...]
    systems: tuple[System, ...]


def _jackknife(
    parts: np.ndarray, estimate: Callable[[np.ndarray], np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """The values (K,) that estimate makes of sums (..., S), from those of each block
    (B, S), and their standard errors: from the values with one block left out."""
    count = len(parts)
    total = parts.sum(axis=0)
    values = estimate(total)
    left = estimate(total - parts)
    away = left - left.mean(axis=0)
    return values, np.sqrt((count - 1) / count * (away * away).sum(axis=0))


def _blocks(series: np.ndarray, blocks: int) -> np.ndarray:
    """(B, S) the sums of the rows of series (F, S) over each block."""
    return np.stack([part.sum(axis=0) for part in np.array_split(series, blocks)])


def _free_estimate(count: int, groups: np.ndarray, kt: float) -> Callable:
    """What the sums of 1, e, e^2 and, for all the moments and for each group, M, M^2
    and M^4 make: the energy, the heat capacity, and of each M its mean, the
    susceptibility and the cumulant. e the energy and M the size of the mean moment,
    each per moment; count and groups: the numbers of moments."""
    numbers = np.concatenate([[count], groups]).astype(float)

    def estimate(sums: np.ndarray) -> np.ndarray:
        s = sums / sums[..., :1]
        out = [s[..., 1], count * (s[..., 2] - s[..., 1] ** 2) / kt**2]
        for k, n in enumerate(numbers):
            one, two, four = (s[..., 3 + 3 * k + a] for a in range(3))
            with np.errstate(divide="ignore", invalid="ignore"):
                cumulant = 1.0 - four / (3.0 * two * two)
            out += [one, n * (two - one * one) / kt, cumulant]
        return np.stack(out, axis=-1)

    return estimate


def _held_estimate(sums: np.ndarray) -> np.ndarray:
    """What the sums of the weights and of values times weights make: their averages;
    not numbers where no sample has a weight."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return sums[..., 1:] / sums[..., :1]


def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(3, 3) the rotation of the unit vector a to the unit vector b about the axis
    across both."""
    middle = a + b
    size = float(np.linalg.norm(middle))
    if size < 1e-8:  # half a turn about an axis across a
        middle = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
        size = float(np.linalg.norm(middle))
        return 2.0 * np.outer(middle, middle) / size**2 - np.eye(3)
    middle = middle / size
    # two half turns, about a and then about what lies between
    half = 2.0 * np.outer(middle, middle) - np.eye(3)
    return half @ (2.0 * np.outer(a, a) - np.eye(3))


def _direction_of(direction: Any) -> np.ndarray | None:
    if direction is None:
        return None
    try:
        given = np.asarray(direction, dtype=float)
    except (TypeError, ValueError):
        given = np.zeros(0)
    size = np.linalg.norm(given) if given.shape == (3,) else 0.0
    if not 0 < size < np.inf:
        raise InvalidParameter(
            f"direction must be three numbers, not all zero, not {direction!r}"
        )
    return given / size


def _labels_of(sublattices: Any, system: System, has: np.ndarray) -> tuple:
    """The labels of the sublattices, ascending, and the number of the label of each
    moment."""
    if sublattices is None:
        return (), np.zeros(int(has.sum()), dtype=np.int32)
    given = np.asarray(sublattices)
    if given.shape != (len(system),) or given.dtype.kind not in "iu":
        raise InvalidParameter(
            f"sublattices must be a ({len(system)},) array of integers, one per atom"
        )
    labels, at = np.unique(given[has], return_inverse=True)
    return tuple(int(k) for k in labels), at.astype(np.int32)


def _colored(system: System, terms: _Terms, has: np.ndarray) -> dict[str, np.ndarray]:
    """The moments of the atoms that have one, sorted by color and within a color by
    place, and their bonds, as SpinChain takes them; ``atoms`` tells which atom each is."""
    atoms = np.flatnonzero(has)
    i = np.repeat(np.arange(len(system)), np.diff(terms.offsets))
    live = terms.couplings != 0.0
    if terms.kinds is not None:
        live |= terms.table.any(axis=(1, 2))[terms.kinds]
    itself = live & (i == terms.j)
    if terms.kinds is not None and itself.any():
        # an atom and its own image: J and D make a constant, the rest would not
        own = terms.table[terms.kinds[itself]]
        if np.abs(own + own.transpose(0, 2, 1)).max() > 1e-12 * np.abs(own).max():
            raise InvalidParameter(
                "the box is so thin that an atom is its own neighbor by a tensor J that "
                "is not a number: take a larger one"
            )
    live &= ~itself
    i, j, couplings = i[live], terms.j[live], terms.couplings[live]
    kinds = None if terms.kinds is None else terms.kinds[live]
    del live
    number = np.full(len(system), -1, dtype=np.int64)
    number[atoms] = np.arange(len(atoms))

    def rows(i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        counts = np.bincount(number[i], minlength=len(atoms))
        return np.concatenate([[0], np.cumsum(counts)]), number[j].astype(index_dtype)

    offsets, neighbors = rows(i, j)
    places = np.round(np.asarray(system["positions"], dtype=float)[atoms], 6)
    order = np.lexsort(places.T).astype(np.int64)
    color = _core.calculators.color_spins(offsets, neighbors, order)
    order = order[np.argsort(color[order], kind="stable")]
    colors = np.concatenate([[0], np.cumsum(np.bincount(color))]).astype(np.int64)
    # the same bonds with the moments in their new order
    atoms = atoms[order]
    number[atoms] = np.arange(len(atoms))
    by = np.argsort(number[i], kind="stable")
    offsets, neighbors = rows(i[by], j[by])
    k = np.broadcast_to(terms.anisotropy, len(system))[atoms]
    table = np.zeros((1, 9)) if terms.table is None else terms.table.reshape(-1, 9)
    return {
        "atoms": atoms,
        "colors": colors,
        "offsets": offsets.astype(np.int64),
        "neighbors": neighbors,
        "couplings": couplings[by],
        "kinds": None if kinds is None else kinds[by],
        "table": np.ascontiguousarray(table),
        "fields": terms.fields[atoms],
        "anisotropy": np.ascontiguousarray(k) if k.any() else None,
        "axes": np.ascontiguousarray(
            np.broadcast_to(terms.axis, (len(system), 3))[atoms]
        ),
        "sizes": terms.sizes[atoms],
        "ids": atoms.astype(np.int64),
        "spins": terms.directions[atoms],
    }


class _Spins:
    """The chain of the moments of a system, the sweeps done so far, and what its
    energy leaves out."""

    def __init__(
        self,
        system: System,
        hamiltonian: SpinHamiltonian,
        sublattices: Any,
        seed: int,
        direction: np.ndarray | None = None,
    ):
        if not isinstance(hamiltonian, SpinHamiltonian):
            raise InvalidParameter(
                "spin_monte_carlo needs a SpinHamiltonian, not "
                f"{type(hamiltonian).__name__}"
            )
        terms = hamiltonian._spin_terms(system, None)
        has = terms.sizes > 0
        if not has.any():
            raise InvalidParameter("no atom has a magnetic moment")
        self.labels, groups = _labels_of(sublattices, system, has)
        parts = _colored(system, terms, has)
        self.__atoms = parts.pop("atoms")
        self.held = direction is not None
        # the kernels hold the moment along z: all is turned there, and back after
        self.__frame = np.eye(3)
        if direction is not None:
            if len(self.__atoms) < 2:
                raise InvalidParameter("a direction needs two moments or more")
            start = parts["sizes"] @ parts["spins"]
            size = float(np.linalg.norm(start))
            if size < 1e-6 * parts["sizes"].sum():
                raise InvalidParameter(
                    "the moments of the system add up to zero: with a direction they "
                    "must start with a total moment to hold along it"
                )
            turn = _turn(direction, np.array([0.0, 0.0, 1.0]))
            self.__frame = turn
            parts["spins"] = parts["spins"] @ (turn @ _turn(start / size, direction)).T
            parts["fields"] = parts["fields"] @ turn.T
            parts["axes"] = parts["axes"] @ turn.T
            tensors = turn @ parts["table"].reshape(-1, 3, 3) @ turn.T
            parts["table"] = tensors.reshape(-1, 9)
        every = np.zeros(len(system), dtype=np.int32)
        every[has] = groups
        kernels = _gpu.cuda() if hamiltonian.device == "cuda" else _core.calculators
        self.__chain = kernels.SpinChain(
            **parts,
            groups=every[self.__atoms],
            group_count=max(len(self.labels), 1),
            seed=seed,
        )
        self.__system = system
        self.__sizes = terms.sizes
        self.count = len(self.__atoms)
        self.numbers = np.bincount(groups, minlength=max(len(self.labels), 1))
        self.colors = len(parts["colors"]) - 1
        self.bonds = len(parts["neighbors"]) / self.count
        self.axis = parts["anisotropy"] is not None
        # turning every moment over changes the energy only in a field
        self.even = not parts["fields"].any()
        # the constants: the aligned moments of the offset, atoms bound to their own
        # images, and the sizes
        i = np.repeat(np.arange(len(system)), np.diff(terms.offsets))
        own = float(terms.couplings[i == terms.j].sum())
        self.__constant = hamiltonian._offset * float(terms.couplings.sum()) - own
        if any(terms.landau):
            self.__constant += float(terms.well()[0].sum())
        self.width = 1.0
        self.__sweeps = 0

    def sweep(self, sweeps: int, kt: float, over_relaxation: int) -> np.ndarray:
        """(K, 2) int64 the moves tried and accepted of each kind in more sweeps."""
        if self.held:
            counts = self.__chain.hold(
                sweeps, self.__sweeps, 1.0 / kt, self.width, _ROUNDS
            ).reshape(1, 2)
        else:
            counts = self.__chain.run(
                sweeps, self.__sweeps, 1.0 / kt, over_relaxation, self.width
            )
        self.__sweeps += sweeps
        return counts

    def tune(self, counts: np.ndarray) -> None:
        """Another width of the steps of Metropolis, for about half of them to be
        accepted; only before anything is measured."""
        tried, accepted = counts[0 if self.held else _MOVES.index("cone")]
        if tried:
            share = min(max(2.0 * accepted / tried, 0.5), 2.0)
            self.width = min(self.width * share, 2.0)

    def measure(self) -> tuple[float, np.ndarray, np.ndarray]:
        """The energy and the torque (3,) in eV, and the moment of each group, (G, 3)
        Bohr magnetons."""
        out = self.__chain.measure()
        energy = float(out[0]) + self.__constant
        if not math.isfinite(energy):
            raise CalculationFailed("the energy of the moments is not finite")
        turned = out[1:].reshape(-1, 3) @ self.__frame
        return energy, turned[0], turned[1:]

    def system(self, energy: float) -> System:
        """The system with the moments as they are."""
        magmoms = np.zeros((len(self.__system), 3))
        spins = self.__chain.spins @ self.__frame if self.held else self.__chain.spins
        magmoms[self.__atoms] = spins * self.__sizes[self.__atoms][:, None]
        table = self.__system.table
        table = table.drop([c for c in _COMPUTED if c in table.columns])
        info = {
            k: v for k, v in self.__system.info.items() if k not in ("virial", "stress")
        }
        return System(
            table=table, box=self.__system.box, info=info | {"energy": energy}
        ).with_columns(magmoms=magmoms)


def _temperatures_of(temperatures: Any) -> np.ndarray:
    try:
        given = np.atleast_1d(np.asarray(temperatures, dtype=float))
    except (TypeError, ValueError):
        given = np.zeros(0)
    if given.ndim != 1 or len(given) == 0 or not ((given > 0) & (given < np.inf)).all():
        raise InvalidParameter(
            f"temperatures must be positive numbers, in K, not {temperatures!r}"
        )
    return given


def _share(counts: np.ndarray) -> float:
    return float(counts[1]) / float(counts[0]) if counts[0] else math.nan


def spin_monte_carlo(
    system: System,
    hamiltonian: SpinHamiltonian,
    *,
    temperatures: float | Sequence[float],
    sweeps: int,
    equilibration: int | None = None,
    over_relaxation: int | None = None,
    direction: Any = None,
    sublattices: Any = None,
    record_every: int = 1,
    blocks: int = 8,
    seed: int = 0,
    log: Any = None,
    progress: Any = None,
    cancel: Any = None,
) -> SpinMonteCarloResult:
    """Monte Carlo of the directions of the magnetic moments of atoms at rest: their
    averages at one or several temperatures.

    Parameters
    ----------
    system : System
        The atoms, with their moments in the column ``magmoms``, (N, 3)
        float64 in Bohr magnetons. The directions are those the first
        temperature starts from; the sizes stay. An atom with a zero moment
        takes no part.
    hamiltonian : SpinHamiltonian
        The energy of the moments. Its ``device`` tells where the moments
        move.
    temperatures : float64 or sequence of float64
        The temperatures in K, positive. Each starts from the moments at the
        end of the one before.
    sweeps : int64
        The sweeps at each temperature that are measured, rounded up to a
        multiple of ``record_every``. In a sweep every moment is drawn from
        its heat bath, then turned ``over_relaxation`` times, then, with an
        anisotropy, moved by a step of Metropolis.
    equilibration : int64, optional
        The sweeps before them, at each temperature, which are not measured.
        Default a quarter of ``sweeps``. The steps of Metropolis and of a
        ``direction`` find their width in them: with 0 they keep a wide one.
    over_relaxation : int32, optional
        How often a sweep turns every moment by half a turn about its field,
        0 or more. Default 2; not with a ``direction``.
    direction : array_like, optional
        (3,) float64, a direction in which the sum of all moments is held
        while each of them moves: the moments then start turned together so
        that their sum lies along it, and every move is of two moments at
        once. Default None, holding nothing.
    sublattices : numpy.ndarray, optional
        (N,) int64, a label for each atom: the moment of the atoms of each
        label is measured too. Default none.
    record_every : int64, optional
        The sweeps between two measurements. Default 1.
    blocks : int32, optional
        The blocks the measurements of a temperature are cut into for the
        errors, 2 at least. Default 8.
    seed : int64, optional
        Seed of the random numbers, not negative: the same seed, the same
        moments, for any number of threads. Default 0.
    log : str, os.PathLike or stream, optional
        Writes each record to this file, which it overwrites, or to this
        stream. Default None, writing none.
    progress : callable, optional
        Called as ``progress(done, total)`` with the sweeps done, those of
        the equilibration too.
    cancel : CancelToken, optional
        Stops the run, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    SpinMonteCarloResult
        The averages with their errors, the records and the moments at the
        end of each temperature.

    Raises
    ------
    InvalidParameter
        For invalid options, another calculator, no moments, bonds that the
        system does not have, fewer measurements than blocks, a box so thin
        that an atom is its own neighbor by a tensor, or with a
        ``direction`` a single moment or moments that add up to zero.
    MissingProperty
        If the system has no ``magmoms``, or no ``type`` where the
        Hamiltonian goes by type.
    CalculationFailed
        If the energy is not finite.
    Cancelled
        If cancelled.

    Warns
    -----
    UserWarning
        If with a ``direction`` the ``effective_share`` of a temperature is
        below one half: the moments then have hardly any sum to hold, as
        above the Curie temperature, and the averages mean little.
    """
    temperatures = _temperatures_of(temperatures)
    sweeps = _count("sweeps", sweeps, 1)
    every = _count("record_every", record_every, 1)
    before = (
        sweeps // 4
        if equilibration is None
        else _count("equilibration", equilibration, 0)
    )
    along = _direction_of(direction)
    if along is not None and over_relaxation is not None:
        raise InvalidParameter("over_relaxation has no part in runs with a direction")
    turns = 2 if over_relaxation is None else over_relaxation
    turns = _count("over_relaxation", turns, 0)
    blocks = _count("blocks", blocks, 2)
    seed = _count("seed", seed, 0)
    if seed >= 2**64:
        raise InvalidParameter("seed must be below 2^64")
    frames = -(-sweeps // every)
    if frames < blocks:
        raise InvalidParameter(
            f"{frames} measurements are fewer than the {blocks} blocks of the errors"
        )
    token = _native_token(cancel)
    spins = _Spins(system, hamiltonian, sublattices, seed, along)
    total = len(temperatures) * (before + frames * every)
    done = 0

    def sweep(count: int, kt: float) -> np.ndarray:
        nonlocal done
        if token is not None and token.cancelled:
            raise Cancelled("the Monte Carlo of the moments was cancelled")
        made = spins.sweep(count, kt, turns)
        done += count
        if progress is not None:
            progress(done, total)
        return made

    names = [f"_{label}" for label in spins.labels]
    numbers = spins.numbers[:, None] if names else None
    columns: list[tuple] = [("temperature", "{:.2f}", 12), ("sweep", "{:d}", 10)]
    columns += [("energy", "{:.6f}", 18)]
    columns += [(f"m{axis}", "{:.6f}", 12) for axis in "xyz"]
    if spins.held:
        columns += [(f"t{axis}", "{:.6f}", 12) for axis in "xyz"]
        kinds: tuple[str, ...] = ("pairs",)
    else:
        kinds = _MOVES if spins.axis else ()
    columns += [(kind, "{:.3f}", 17) for kind in kinds]
    rows: list[tuple] = []
    averages: list[dict[str, float]] = []
    moments, systems = [], []
    writer = _Log(log)
    try:
        if writer.on:
            where = _on_gpu(hamiltonian)
            writer.title("Monte Carlo of magnetic moments")
            writer.comment(
                f"{spins.count} moments, {spins.bonds:.1f} bonds each, in "
                f"{spins.colors} colors",
                f"energy: {hamiltonian!r}",
                f"machine: {_machine()}" + (f"; {where}" if where else ""),
                f"{before} sweeps of equilibration and {frames * every} measured at each "
                "temperature, "
                + (
                    f"over_relaxation {turns}"
                    if along is None
                    else "the total moment along ({:.6g}, {:.6g}, {:.6g})".format(
                        *along
                    )
                )
                + f", seed {seed}",
                "energy in eV, mean moment in Bohr magnetons"
                + (", torque in eV per moment" if spins.held else "")
                + (", accepted share of each move" if kinds else ""),
                "",
            )
            writer.columns(tuple(columns))
        for temperature in temperatures:
            kt = BOLTZMANN * float(temperature)
            left = before
            while left:
                part = min(left, _TUNED if spins.held or spins.axis else every)
                spins.tune(sweep(part, kt))
                left -= part
            counts = np.zeros((1 if spins.held else len(_MOVES), 2), dtype=np.int64)
            energies, torques = np.empty(frames), np.empty((frames, 3))
            means = np.empty((frames, 1 + len(names), 3))
            for frame in range(frames):
                counts += sweep(every, kt)
                energy, torque, groups = spins.measure()
                torques[frame] = torque / spins.count
                energies[frame] = energy
                means[frame, 0] = groups.sum(axis=0) / spins.count
                if names:
                    means[frame, 1:] = groups / numbers
                writer.row(
                    float(temperature), (frame + 1) * every, energy, *means[frame, 0],
                    *(torques[frame] if spins.held else ()),
                    *(_share(made) for made in counts[: len(kinds)]),
                )  # fmt: skip
                vectors = [*means[frame], *torques[frame : frame + int(spins.held)]]
                rows.append((float(temperature), (frame + 1) * every, energy, *vectors))
            if along is None:
                row = _averages(temperature, energies, means, blocks, spins, names)
            else:
                row = _held_averages(
                    temperature, energies, means @ along, torques, blocks, spins, names
                )
            averages.append(row | {"acceptance": _share(counts.sum(axis=0))})
            moments.append(means[:, 0].copy())
            systems.append(spins.system(energies[-1]))
    finally:
        writer.close()
    for m in moments:
        m.flags.writeable = False
    vector = pl.Array(pl.Float64, 3)
    return SpinMonteCarloResult(
        averages=pl.DataFrame(
            averages,
            schema_overrides={"torque": vector, "torque_error": vector}
            if spins.held
            else None,
        ),
        records=pl.DataFrame(
            {
                "temperature": [row[0] for row in rows],
                "sweep": np.array([row[1] for row in rows], dtype=np.int64),
                "energy": [row[2] for row in rows],
            }
        ).with_columns(
            pl.Series(name, np.stack([row[3 + k] for row in rows]), dtype=vector)
            for k, name in enumerate(
                [f"magnetization{name}" for name in ("", *names)]
                + ["torque"] * spins.held
            )
        ),
        magnetization=tuple(moments),
        systems=tuple(systems),
    )


def _averages(
    temperature: float,
    energies: np.ndarray,
    means: np.ndarray,
    blocks: int,
    spins: _Spins,
    names: list[str],
) -> dict[str, float]:
    """The row of the averages of a temperature, from the energies (F,) and the mean
    moments (F, 1 + G, 3)."""
    kt = BOLTZMANN * temperature
    # the energies from their mean, whose square would leave few digits of the rest
    middle = float(energies.mean())
    e = (energies - middle) / spins.count
    size2 = np.einsum("fgi,fgi->fg", means, means)
    series = [np.ones(len(e)), e, e * e]
    for k in range(means.shape[1]):
        series += [np.sqrt(size2[:, k]), size2[:, k], size2[:, k] ** 2]
    values, errors = _jackknife(
        _blocks(np.stack(series, axis=1), blocks),
        _free_estimate(spins.count, spins.numbers if names else np.zeros(0), kt),
    )
    values[0] += middle / spins.count
    columns = ["energy", "heat_capacity"] + [
        f"{what}{name}"
        for name in ("", *names)
        for what in ("magnetization", "susceptibility", "binder")
    ]
    row = {"temperature": float(temperature)}
    for name, value, error in zip(columns, values, errors):
        row |= {name: float(value), f"{name}_error": float(error)}
    return row


def _held_averages(
    temperature: float,
    energies: np.ndarray,
    along: np.ndarray,
    torques: np.ndarray,
    blocks: int,
    spins: _Spins,
    names: list[str],
) -> dict[str, Any]:
    """The row of a temperature with the moment held, from the energies (F,), the mean
    moments along the direction (F, 1 + G) and the torques (F, 3): each sample by the
    square of its moment. One whose moment points the other way counts turned over, or
    in a field, where that is another energy, not at all."""
    if spins.even:
        along = along * np.where(along[:, :1] < 0, -1.0, 1.0)
    weights = np.maximum(along[:, 0], 0.0) ** 2
    weights = weights / max(float(weights.max()), np.finfo(float).tiny)
    square = float((weights * weights).sum())
    share = float(weights.sum()) ** 2 / (len(weights) * square) if square else 0.0
    if share < _LEAST:
        warnings.warn(
            f"at {temperature:g} K the samples are worth only {100 * share:.0f} % of their "
            "number: the moments have hardly any sum to hold along the direction, as above "
            "the Curie temperature or in an antiferromagnet, and the averages mean little",
            UserWarning,
            stacklevel=3,
        )
    middle = float(energies.mean())
    values = np.column_stack([(energies - middle) / spins.count, along, torques])
    series = np.column_stack([weights, weights[:, None] * values])
    averages, errors = _jackknife(_blocks(series, blocks), _held_estimate)
    averages[0] += middle / spins.count
    row: dict[str, Any] = {"temperature": float(temperature)}
    columns = ["energy", *(f"magnetization{name}" for name in ("", *names))]
    for name, value, error in zip(columns, averages, errors):
        row |= {name: float(value), f"{name}_error": float(error)}
    row |= {"torque": averages[-3:].tolist(), "torque_error": errors[-3:].tolist()}
    return row | {"effective_share": share}
