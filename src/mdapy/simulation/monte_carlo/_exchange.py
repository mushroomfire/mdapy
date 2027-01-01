# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Grand canonical Monte Carlo: atoms of one element, the gas, come and go at a
given chemical potential mu, all the others at their places. The states have the
weight

    zeta^n exp(-U / kT) / n!,    zeta = exp(mu / kT) / L^3,

n the atoms of the gas and L = h / sqrt(2 pi m kT) their thermal wavelength: mu
is the whole chemical potential, as of free_energy and fix gcmc of LAMMPS. The
kernel (monte_carlo/exchange.h) has the rule of a round and why it keeps the
distribution; of a potential without a kernel of its own, whole energies decide
one point after the other by the same rule."""

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from mdapy._core import calculators as _native
from mdapy.calculators._base import Calculator, _exchange_chain
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import SYMBOLS, atomic_masses
from mdapy.errors import (
    CalculationFailed,
    Cancelled,
    InvalidParameter,
    MissingProperty,
)
from mdapy.neighbor import NeighborList
from mdapy.simulation._log import _apart, _Log, _machine
from mdapy.simulation.monte_carlo._kmc import _count, _positive
from mdapy.simulation.monte_carlo._semi_grand import _mean, _of_each
from mdapy.simulation.monte_carlo._swap import _COMPUTED
from mdapy.units import AMU_A2_PER_PS2_TO_EV, BOLTZMANN, PLANCK

_STREAM = 13  # of the random numbers: kExchangeStream of the kernel
_MOST = 10**8  # trial points of a round, at most


@dataclass(frozen=True)
class GrandCanonicalMonteCarloResult(Result):
    """The outcome of ``grand_canonical_monte_carlo``.

    Attributes
    ----------
    system : System
        The atoms after the last round, those that came last, with ``energy`` in
        ``info``. Atoms that came have the mass, the type, a new ``id`` and, where
        the system has them, velocities drawn at the temperature.
    records : polars.DataFrame
        The start and then one row every ``record_every`` rounds: ``round`` and
        ``n``, the atoms of the element, ``inserted`` and ``removed``, those that
        came and went so far (all int64), and ``energy`` (float64, eV).
    element : str
        The element that comes and goes.
    temperature : float64
        The temperature in K.
    chemical_potential : float64
        The chemical potential in eV.
    atoms : float64
        The mean number of atoms of the element over the records after
        ``equilibration``.
    atoms_error : float64
        Its standard error, from ten blocks of records that follow each other;
        NaN with fewer than ten.
    insertion_acceptance : float64
        The atoms that came over the trial points, of all rounds.
    removal_acceptance : float64
        The atoms that went over those tried, of all rounds: about the share of
        the atoms of the element that a round exchanges. NaN without any.
    """

    system: System
    records: pl.DataFrame
    element: str
    temperature: float
    chemical_potential: float
    atoms: float
    atoms_error: float
    insertion_acceptance: float
    removal_acceptance: float


def _finite(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
    ):
        raise InvalidParameter(f"{name} must be a finite number, not {value!r}")
    return float(value)


def _element(value: Any) -> str:
    if not isinstance(value, str) or value not in SYMBOLS[1:]:
        raise InvalidParameter(f'element must be one, such as "H", not {value!r}')
    return value


def _wavelength(mass: float, temperature: float) -> float:
    """The thermal wavelength in Å of atoms of a mass in amu."""
    kt = BOLTZMANN * temperature
    return PLANCK / math.sqrt(2.0 * math.pi * mass * AMU_A2_PER_PS2_TO_EV * kt)


def _mass_of(system: System, element: str) -> float:
    """The mass of an element: that of its atoms in the system, if any has one."""
    if "mass" in system.table.columns:
        (mass,) = _of_each(system.table, "mass", (element,))
        if mass is not None:
            return float(mass)
    return float(atomic_masses([element])[0])


def _one_by_one(calculator: Calculator) -> str | None:
    """Why atoms of this potential come and go one after the other, with whole
    energies, or None where its kernel takes many at once."""
    if not hasattr(calculator, "_gas"):
        return f"{type(calculator).__name__} computes whole energies only"
    return getattr(calculator, "_no_element_changes", None)


def _gas_of(
    calculator: Calculator, system: System, element: str, min_distance: float
) -> Any:
    """The potential for many atoms of an element at once, as of EAM._gas, whose list
    must hold every pair closer than min_distance."""
    gas = calculator._gas(system, element)
    if min_distance > gas.cutoff:
        raise InvalidParameter(
            f"min_distance must be at most the cutoff of the potential, {gas.cutoff} "
            f"Å, not {min_distance}"
        )
    return gas


def _places(box: Box, count: int, seed: int, number: int) -> np.ndarray:
    """Points uniform in a box, (count, 3), by the seed and a number."""
    fractions = _native.trial_places(count, seed, number)
    return box.origin + fractions @ np.asarray(box.matrix)


class _Round(NamedTuple):
    """What a round did."""

    kept: np.ndarray  # (N,) bool, the atoms that stay
    came: np.ndarray  # (M, 3) float64, where atoms came
    trials: int  # trial points
    tried: int  # atoms that might have gone
    energy: float  # after it, eV
    change: float  # of the energy, eV


class _Exchanges:
    """The atoms of an element that come and go in a system, whose other atoms may
    move between the rounds: what they weigh, and the rounds done so far."""

    def __init__(
        self,
        calculator: Calculator,
        system: System,
        element: Any,
        chemical_potential: Any,
        trials: Any,
        min_distance: Any,
        seed: int,
    ):
        self.element = _element(element)
        self.chemical_potential = _finite("chemical_potential", chemical_potential)
        self.min_distance = _positive("min_distance", min_distance)
        if trials is None:
            trials = len(system)
            if trials == 0:
                raise InvalidParameter("a system without atoms needs trials")
        self.trials = _positive("trials", trials)
        if self.trials > _MOST:
            raise InvalidParameter(f"trials must be at most {_MOST}, not {trials!r}")
        if "element" not in system.table.columns:
            raise MissingProperty("atoms that come and go need the element column")
        known = calculator.elements
        if known is not None and self.element not in known:
            raise InvalidParameter(
                f"the potential has no {self.element}; it has {list(known)}"
            )
        self.__calculator = calculator
        self.slow = _one_by_one(calculator)
        if self.slow is None:
            _gas_of(calculator, system, self.element, self.min_distance)
        elif getattr(calculator, "magnetic", False):
            raise InvalidParameter("atoms with magnetic moments do not come and go")
        self.mass = _mass_of(system, self.element)
        self.seed = seed
        self.rounds = 0
        self.__held: dict[tuple, Any] = {}  # of _exchange_chain

    def __getstate__(self) -> dict[str, Any]:
        """For a restart: without what is on the GPU, made again when used."""
        return self.__dict__ | {"_Exchanges__held": {}}

    def round(
        self, system: System, temperature: float, allowed: np.ndarray | None = None
    ) -> _Round:
        """The next round among the atoms where they are. allowed: (N,) bool, the
        atoms that may go, of the element or not."""
        number, box = self.rounds, system.box
        self.rounds += 1
        n, kt = len(system), BOLTZMANN * temperature
        count = _native.trial_number(self.trials, self.seed, number)
        positions = np.vstack(
            [system["positions"], _places(box, count, self.seed, number)]
        )
        free = (system["element"] == self.element).astype(bool)
        if allowed is not None:
            free = free & allowed
        open_sides = ~np.asarray(box.pbc)
        if open_sides.any():  # no atom could come to where one left beyond a face
            inside = (system["positions"] - box.origin) @ np.linalg.inv(box.matrix)
            inside = inside[:, open_sides]
            free = free & ((inside >= 0.0) & (inside <= 1.0)).all(axis=1)
        free = np.append(free, np.ones(count, dtype=bool))
        if len(positions) == 0:
            return _Round(free, positions, 0, 0, 0.0, 0.0)
        log_ratio = (
            self.chemical_potential / kt
            - 3.0 * math.log(_wavelength(self.mass, temperature))
            - math.log(self.trials / box.volume)
        )
        by = self.__together if self.slow is None else self.__apart
        there, energy, change = by(system, positions, free, number, kt, log_ratio)
        return _Round(
            there[:n], positions[n:][there[n:]], count, int(free[:n].sum()), energy, change
        )  # fmt: skip

    def __together(
        self,
        system: System,
        positions: np.ndarray,
        free: np.ndarray,
        number: int,
        kt: float,
        log_ratio: float,
    ) -> tuple[np.ndarray, float, float]:
        """A round by the kernel: which atoms and points are there after it, the
        energy, and its change."""
        box = system.box
        gas = _gas_of(self.__calculator, system, self.element, self.min_distance)
        neighbors = NeighborList.build(System(box=box, positions=positions), gas.cutoff)
        chain = _exchange_chain(
            gas, box, positions, neighbors, free, self.seed, self.__held
        )
        before = chain.energy()
        _checked(before)
        change = chain.round(number, kt, log_ratio, self.min_distance)[4]
        return chain.species != gas.nothing, before + change, change

    def __apart(
        self,
        system: System,
        positions: np.ndarray,
        free: np.ndarray,
        number: int,
        kt: float,
        log_ratio: float,
    ) -> tuple[np.ndarray, float, float]:
        """The same with whole energies, one point after the other."""
        box, n = system.box, len(system)
        there = np.arange(len(positions)) < n
        # in one cell, since how far an atom is felt is not known
        points = _native.ExchangePoints(
            positions, np.ascontiguousarray(box.matrix), box.origin.tolist(),
            box.pbc.tolist(), math.inf, free,
        )  # fmt: skip
        neighbors = NeighborList.build(
            System(box=box, positions=positions), self.min_distance
        )
        elements = np.append(
            system["element"].astype(object), [self.element] * (len(positions) - n)
        )

        def energy_of(there: np.ndarray) -> float:
            if not there.any():
                return 0.0
            atoms = System(
                box=box, positions=positions[there], elements=elements[there]
            )
            return float(self.__calculator.compute(atoms, ("energy",)).energy)

        now = before = energy_of(there)
        _checked(before)
        for p, uniform in zip(*(a.tolist() for a in points.order(self.seed, number))):
            row = slice(neighbors.offsets[p], neighbors.offsets[p + 1])
            others = neighbors.j[row]
            if (there[others] & (others != p)).any():
                continue
            there[p] = not there[p]
            new = energy_of(there)
            rise = new - now + (-kt if there[p] else kt) * log_ratio
            if math.isfinite(new) and rise < -kt * math.log(uniform):
                now = new
            else:
                there[p] = not there[p]
        return there, now, now - before


def _rotated(y: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectors y, (N, 3), turned in the space of the atoms by the smallest rotation
    that takes the direction u to w, (N,), both of length 1."""
    along = u @ y
    both = (along + w @ y) / (1.0 + u @ w)
    return y - (u + w)[:, None] * both + 2.0 * w[:, None] * along


def _velocities(
    v: np.ndarray,
    masses: np.ndarray,
    kept: np.ndarray,
    came: np.ndarray,
    mass: float,
    free: bool,
) -> np.ndarray:
    """The velocities of the atoms kept and then of those that come, whose own, came
    (M, 3), are Gaussian. In y = sqrt(m) v a total momentum of zero is no part along
    sqrt(m), a direction that changes with the atoms: y is turned with it, before
    atoms go, with their y then left out, and after atoms come. So velocities in
    equilibrium at no total momentum stay that. Without free, of atoms some of which
    are held, whose momentum does not stay: as they are."""
    count = len(came)
    left = masses[kept]
    if not free:
        return np.concatenate([v[kept], came])
    y, new = np.sqrt(masses)[:, None] * v, math.sqrt(mass) * came
    if not kept.all():
        u = np.sqrt(masses / masses.sum())
        y = _rotated(y, u, np.where(kept, np.sqrt(masses / left.sum()), 0.0))[kept]
    now = np.append(left, np.full(count, mass))
    if count:
        y = np.concatenate([y, new])
        u = np.append(np.sqrt(left / left.sum()), np.zeros(count))
        y = _rotated(y, u, np.sqrt(now / now.sum()))
    return y / np.sqrt(now)[:, None]


def _drawn_velocities(
    count: int, mass: float, temperature: float, seed: int, number: int
) -> np.ndarray:
    """Gaussian velocities in Å/ps of the atoms that come in a round."""
    speed = math.sqrt(BOLTZMANN * temperature / (mass * AMU_A2_PER_PS2_TO_EV))
    generator = np.random.Generator(
        np.random.Philox(key=(seed, _STREAM), counter=(0, number, _STREAM, 3))
    )
    return speed * generator.standard_normal((count, 3))


def _checked(energy: float) -> None:
    if not math.isfinite(energy):
        raise CalculationFailed("the energy is not finite: atoms may overlap")


# the columns that atoms that come have values for, besides their position
_OF_NEW = ("element", "id", "type", "mass", "velocities", "movable", "image")


def _taken(system: System, doing: str) -> None:
    """Refuses columns that new atoms have no values for."""
    extra = [c for c in system.table.columns if c not in ("positions", *_OF_NEW)]
    if extra:
        raise InvalidParameter(
            f"{doing} have no values for the columns {extra}: leave them out, "
            f"system.drop({', '.join(map(repr, extra))})"
        )


class _Rows:
    """The table of atoms that come and go: their ids are never used twice, and
    they have one type, that of the element or one that no atom has."""

    def __init__(self, table: pl.DataFrame, element: str, mass: float, last: int = 0):
        """last: an id that was used, and so were those below."""
        self.__element, self.__mass = element, mass
        self.last = last
        if "id" in table.columns:
            self.last = max(last, int(table["id"].max() or 0))
        self.__type = None
        if "type" in table.columns:
            (kind,) = _of_each(table, "type", (element,))
            taken = set(table["type"].to_list())
            self.__type = kind or next(
                t for t in range(1, len(taken) + 2) if t not in taken
            )

    def after(
        self, table: pl.DataFrame, kept: np.ndarray, x: np.ndarray, v: Any = None
    ) -> pl.DataFrame:
        """The rows kept and then those of atoms at x, (M, 3), with velocities v."""
        count = len(x)
        vectors = pl.Array(pl.Float64, 3)
        values = {
            "positions": pl.Series(x, dtype=vectors),
            "element": [self.__element] * count,
            "id": np.arange(self.last + 1, self.last + count + 1),
            "type": [self.__type] * count,
            "mass": [self.__mass] * count,
            "velocities": None if v is None else pl.Series(v, dtype=vectors),
            "movable": [[True] * 3] * count,
            "image": [[0] * 3] * count,
        }
        self.last += count
        table = table.filter(kept)
        if count == 0:
            return table
        new = pl.DataFrame({c: values[c] for c in table.columns})
        return pl.concat([table, new.cast(table.schema)])


def grand_canonical_monte_carlo(
    system: System,
    calculator: Calculator,
    *,
    element: str,
    chemical_potential: float,
    temperature: float,
    rounds: int,
    trials: float | None = None,
    min_distance: float = 1.0,
    equilibration: int = 0,
    record_every: int = 1,
    seed: int = 0,
    log: Any = None,
    progress: Any = None,
    cancel: Any = None,
) -> GrandCanonicalMonteCarloResult:
    """Grand canonical Monte Carlo: atoms of one element come and go at a given
    chemical potential, and every other atom stays at its place. To let the others
    move, ``ExchangeAtoms`` does the same between the steps of molecular dynamics.

    Parameters
    ----------
    system : System
        The atoms, with an ``element`` column; those of ``element`` may go. Without
        ``velocities`` or with; other columns than ``id``, ``type``, ``mass``,
        ``movable`` and ``image`` have no value for an atom that comes and are
        refused.
    calculator : Calculator
        The potential. With an EAM, a NEP or a MIRAP without message layers and
        experts many atoms come and go at once; with any other, such as
        ``LennardJones`` or an ``Overlay``, one after the other, each with an
        energy of the whole system. Not one with magnetic moments.
    element : str
        The element that comes and goes, such as ``"H"``.
    chemical_potential : float64
        Its chemical potential in eV: the whole one, with the part of the momenta,
        and with the zero of the energy that the potential has, in which an atom
        alone may have an energy of its own. That of a gas is
        ``gas_chemical_potential``.
    temperature : float64
        Temperature in K, positive.
    rounds : int64
        Number of rounds: in each, atoms are tried at random points of the box and
        every atom of ``element`` is tried to leave.
    trials : float64, optional
        Mean number of the random points of a round. More of them exchange more
        atoms in a round, which takes longer. Default as many as there are atoms at
        the start.
    min_distance : float64, optional
        An atom closer than this to another neither comes nor goes, in Å, at most
        the cutoff of the potential. The larger it is, the less is computed, but it
        must be below any distance that atoms of ``element`` have in equilibrium.
        Default 1.0.
    equilibration : int64, optional
        Number of rounds at the start that the averages of the result leave out,
        less than ``rounds``. Default 0.
    record_every : int64, optional
        Records the number of atoms and the energy every this many rounds.
        Default 1.
    seed : int64, optional
        Seed of the random numbers, not negative: the same seed, the same atoms,
        for any number of threads. Default 0.
    log : str, os.PathLike or stream, optional
        Writes each record to this file, which it overwrites, or to this stream.
        Default None, writing none.
    progress : callable, optional
        Called as ``progress(done, total)`` with the rounds done.
    cancel : CancelToken, optional
        Stops the run, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    GrandCanonicalMonteCarloResult
        The atoms at the end, the records, and the mean number of atoms.

    Raises
    ------
    InvalidParameter
        For invalid options, an element that the potential does not have, columns
        that an atom that comes has no value for, or a potential with magnetic
        moments.
    MissingProperty
        If the system has no elements.
    CalculationFailed
        If the energy is not finite.
    Cancelled
        If cancelled.
    """
    temperature = _positive("temperature", temperature)
    rounds = _count("rounds", rounds, 1)
    equilibration = _count("equilibration", equilibration, 0)
    if equilibration >= rounds:
        raise InvalidParameter("equilibration must be less than rounds")
    every = _count("record_every", record_every, 1)
    seed = _count("seed", seed, 0)
    if seed >= 2**64:
        raise InvalidParameter("seed must be below 2^64")
    move = _Exchanges(
        calculator, system, element, chemical_potential, trials, min_distance, seed
    )
    _apart(log, calculator)
    computed = [c for c in _COMPUTED if c in system.table.columns]
    now = System(table=system.table.drop(computed), box=system.box)
    _taken(now, "atoms that come")
    table = _Rows(now.table, move.element, move.mass)
    columns = (
        ("round", "{:d}", 10),
        ("n", "{:d}", 10),
        ("inserted", "{:d}", 12),
        ("removed", "{:d}", 12),
        ("energy", "{:.6f}", 18),
    )
    token = _native_token(cancel)
    came = went = drawn = tried = 0
    rows: list[tuple] = []
    writer = _Log(log)
    try:
        if writer.on:
            writer.title("Grand canonical Monte Carlo")
            writer.comment(
                f"{len(system)} atoms, {move.element} comes and goes",
                f"potential: {calculator!r}",
                f"machine: {_machine()}",
                f"temperature {temperature!r} K, chemical potential "
                f"{move.chemical_potential!r} eV",
                f"{move.trials!r} trial points a round, atoms at least "
                f"{move.min_distance!r} Å apart, seed {seed}",
                "",
            )
            writer.columns(columns)
        for done in range(1, rounds + 1):
            if token is not None and token.cancelled:
                raise Cancelled("the Monte Carlo was cancelled")
            n = int((now["element"] == move.element).sum())
            step = move.round(now, temperature)
            if done == 1:
                rows.append((0, n, 0, 0, step.energy - step.change))
                writer.row(*rows[-1])
            new, gone = len(step.came), int((~step.kept).sum())
            came, went = came + new, went + gone
            drawn, tried = drawn + step.trials, tried + step.tried
            if new or gone:
                v = _drawn_velocities(new, move.mass, temperature, seed, done - 1)
                rows_now = table.after(now.table, step.kept, step.came, v)
                now = System(table=rows_now, box=system.box)
            if done % every == 0 or done == rounds:
                rows.append((done, n + new - gone, came, went, step.energy))
                writer.row(*rows[-1])
            if progress is not None:
                progress(done, rounds)
    finally:
        writer.close()
    records = pl.DataFrame(
        rows,
        schema={
            name: pl.Int64 if form == "{:d}" else pl.Float64
            for name, form, _ in columns
        },
        orient="row",
    )
    late = records.filter((pl.col("round") > equilibration) & (pl.col("round") > 0))
    atoms, error = _mean(late["n"].to_numpy())
    info = {k: v for k, v in system.info.items() if k not in ("virial", "stress")}
    return GrandCanonicalMonteCarloResult(
        system=System(
            table=now.table, box=now.box, info=info | {"energy": rows[-1][4]}
        ),
        records=records,
        element=move.element,
        temperature=temperature,
        chemical_potential=move.chemical_potential,
        atoms=atoms,
        atoms_error=error,
        insertion_acceptance=came / drawn if drawn else math.nan,
        removal_acceptance=went / tried if tried else math.nan,
    )
