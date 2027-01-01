# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Metropolis Monte Carlo of changes of element: atoms become of another element
at given chemical potentials, with every place fixed, the semi-grand canonical
ensemble; with target fractions, the variance-constrained one of Sadigh et al.
(Phys. Rev. B 85, 184203 (2012)). The kernel (monte_carlo/semi_grand.h) has the
rule and why it keeps the distribution

    exp(-[U - sum mu_X n_X + sum N kappa (n_X / N - t_X)^2] / kT) prod_i m_i^(3/2).

The last factor is what the momenta leave when they are integrated over: the
chemical potentials are whole ones, as those of free_energy and
chemical_potential_difference. The chain sees neither momenta nor velocities,
and _turned gives the atoms velocities of their new masses."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mdapy.calculators._base import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import ELEMENT_DTYPE, SYMBOLS, atomic_masses, atomic_numbers
from mdapy.errors import (
    CalculationFailed,
    Cancelled,
    InvalidParameter,
    MissingProperty,
)
from mdapy.neighbor import NeighborList
from mdapy.simulation._log import _apart, _Log, _machine
from mdapy.simulation.monte_carlo._kmc import _count, _positive
from mdapy.simulation.monte_carlo._swap import _AT_ONCE, _COMPUTED, _mask_of
from mdapy.units import BOLTZMANN

_BLOCKS = 10  # of records, for the errors


@dataclass(frozen=True)
class SemiGrandMonteCarloResult(Result):
    """The outcome of ``semi_grand_monte_carlo``. A place is an atom that may
    change: one that the mask allows, of an element of ``chemical_potentials``.

    Attributes
    ----------
    system : System
        The atoms after the last change, with ``energy`` in ``info``. The
        element, and the type and the mass where the system has them, are the
        new ones; velocities are those of the new masses, with the kinetic
        energy and the total momentum of zero kept; other columns stay.
    records : polars.DataFrame
        The start and then one row every ``record_every`` changes drawn:
        ``drawn``, ``attempted`` and ``accepted`` (int64, the changes so far),
        ``energy`` (float64, eV) and ``n_<element>`` (int64), the number of
        places with each element of ``chemical_potentials``; with ``fractions``
        also ``mu_<element>`` (float64, eV), the chemical potential that acts
        on each constrained element at that number.
    drawn : int64
        Number of changes drawn.
    attempted : int64
        Number of changes attempted: of those drawn, the ones that did not
        overlap an earlier one of their batch.
    accepted : int64
        Number of changes accepted.
    acceptance : float64
        ``accepted`` over ``attempted``.
    temperature : float64
        The temperature in K.
    chemical_potentials : dict of str to float64
        The chemical potentials given, in eV.
    fractions : dict of str to float64
        The mean fraction of the places with each element, over the records
        after ``equilibration``.
    fraction_errors : dict of str to float64
        Their standard errors, from ten blocks of records that follow each
        other; NaN with fewer than ten.
    measured_chemical_potentials : dict of str to float64 or None
        With ``fractions``, the chemical potential of each element at the mean
        fractions, in eV: as given for one without a constraint. Only
        differences matter. None without a constraint.
    chemical_potential_errors : dict of str to float64 or None
        Their standard errors in eV, as ``fraction_errors``; 0 for an element
        without a constraint.
    """

    system: System
    records: pl.DataFrame
    drawn: int
    attempted: int
    accepted: int
    acceptance: float
    temperature: float
    chemical_potentials: dict[str, float]
    fractions: dict[str, float]
    fraction_errors: dict[str, float]
    measured_chemical_potentials: dict[str, float] | None
    chemical_potential_errors: dict[str, float] | None


def _numbers_of(name: str, given: Any) -> dict[str, float]:
    """A finite number for each of some elements."""
    if not isinstance(given, Mapping):
        raise InvalidParameter(
            f'{name} must give a number for each element, such as {{"Cu": 0.0, '
            f'"Au": 0.5}}, not {given!r}'
        )
    out = {}
    for element, value in given.items():
        if not isinstance(element, str) or element not in SYMBOLS[1:]:
            raise InvalidParameter(f"{name} has {element!r}, which is not an element")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(value)
        ):
            raise InvalidParameter(
                f"{name} must be a finite number for {element}, not {value!r}"
            )
        out[element] = float(value)
    return out


@dataclass(frozen=True)
class _Ensemble:
    """The elements that atoms change between, what favors each, and the
    constraints: checked."""

    potentials: dict[str, float]
    fractions: dict[str, float]
    stiffness: float  # eV per atom, 0 without fractions

    @classmethod
    def of(cls, potentials: Any, fractions: Any, stiffness: Any) -> "_Ensemble":
        potentials = _numbers_of("chemical_potentials", potentials)
        if len(potentials) < 2:
            raise InvalidParameter(
                "chemical_potentials must name at least two elements, not "
                f"{list(potentials)}"
            )
        if fractions is None:
            if stiffness is not None:
                raise InvalidParameter("a stiffness needs the fractions it holds")
            return cls(potentials, {}, 0.0)
        fractions = _numbers_of("fractions", fractions)
        if stiffness is None:
            raise InvalidParameter("fractions need a stiffness, in eV per atom")
        unknown = [e for e in fractions if e not in potentials]
        if unknown or not fractions:
            raise InvalidParameter(
                f"fractions must be of elements of chemical_potentials, "
                f"{list(potentials)}, not {list(fractions)}"
            )
        if len(fractions) == len(potentials):
            raise InvalidParameter(
                "one element at least must be without a fraction: the others leave "
                "it no choice"
            )
        values = list(fractions.values())
        if min(values) < 0.0 or max(values) > 1.0 or sum(values) > 1.0 + 1e-12:
            raise InvalidParameter(
                "fractions must be from 0 to 1 and add up to 1 at most, not "
                f"{fractions}"
            )
        return cls(potentials, fractions, _positive("stiffness", stiffness))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.potentials)

    def acting(self, numbers: np.ndarray) -> dict[str, float]:
        """The chemical potential that acts on each constrained element, at the
        numbers of atoms (q,) or their means."""
        places = float(np.sum(numbers))
        return {
            e: self.potentials[e]
            - 2.0 * self.stiffness * (float(n) / places - self.fractions[e])
            for e, n in zip(self.names, numbers)
            if e in self.fractions
        }

    def __str__(self) -> str:
        text = "chemical potentials " + ", ".join(
            f"{e} {mu!r} eV" for e, mu in self.potentials.items()
        )
        if self.fractions:
            held = ", ".join(f"{e} {x!r}" for e, x in self.fractions.items())
            text += f", fractions {held} held with {self.stiffness!r} eV per atom"
        return text


def _check_potential(calculator: Calculator) -> None:
    """Refuses a potential that changes of element do not take."""
    if not hasattr(calculator, "_change_chain"):
        raise InvalidParameter(
            "changes of element need an EAM, a NEP or a MIRAP potential, not "
            f"{type(calculator).__name__}"
        )
    refused = getattr(calculator, "_no_element_changes", None)
    if refused is not None:
        raise InvalidParameter(refused)


def _of_each(table: pl.DataFrame, column: str, names: tuple[str, ...]) -> list:
    """The value of a column for each of the elements, one for all atoms of
    it, or None for an element without atoms."""
    elements = table["element"].cast(pl.String)
    out = []
    for name in names:
        values = table[column].filter(elements == name)
        if len(values) == 0:
            out.append(None)
        elif values.min() != values.max():
            raise InvalidParameter(
                f"the atoms of {name} have more than one {column}: an atom that "
                f"becomes {name} would not know which to take"
            )
        else:
            out.append(values[0])
    return out


def _turned(v: np.ndarray, masses: np.ndarray, new: np.ndarray, free: bool = True):
    """The velocities, (N, 3), of atoms of new masses: those of the old ones with
    y = sqrt(m) v turned by the smallest rotation that takes the direction of
    sqrt(m), along which y is the total momentum, to that of the new masses. So
    the kinetic energy stays, a total momentum of zero stays, and velocities in
    equilibrium are in equilibrium with the new masses. Without free, of atoms
    some of which are held, whose momentum does not stay: y as it is."""
    scale = np.sqrt(masses / new)[:, None]
    if not free:
        return v * scale
    u, w = np.sqrt(masses / masses.sum()), np.sqrt(new / new.sum())
    root = np.sqrt(masses)
    along, across = (u * root) @ v, (w * root) @ v
    both = (along + across) / (1.0 + u @ w)
    # (u + w) / sqrt(new) and w / sqrt(new), of which the second is one number
    each = 1.0 / math.sqrt(new.sum())
    return (
        v * scale - (scale / math.sqrt(masses.sum()) + each) * both + 2 * each * along
    )


class _Changes:
    """The changes of element of a system, which may be done in several phases:
    what the elements weigh, and the batches drawn so far."""

    def __init__(
        self,
        calculator: Calculator,
        system: System,
        ensemble: _Ensemble,
        mask: Any,
        seed: int,
    ):
        _check_potential(calculator)
        if "element" not in system.table.columns:
            raise MissingProperty("changes of element need the element column")
        self.__calculator = calculator
        self.__ensemble = ensemble
        self.__mask = _mask_of(mask, len(system))
        self.seed = seed
        self.batches = 0
        self.__on_gpu = getattr(calculator, "device", "cpu") == "cuda"
        # the chain of a run on the GPU, used again, and the elements it is of
        self.__placed: tuple[Any, tuple] | None = None
        table, names = system.table, ensemble.names
        elements = table["element"].cast(pl.String)
        allowed = elements.is_in(list(names)).to_numpy()
        if self.__mask is not None:
            allowed = allowed & self.__mask
        self.places = int(np.count_nonzero(allowed))
        if self.places == 0:
            raise InvalidParameter(f"no atom of {list(names)} may change its element")
        self.masses = np.array(atomic_masses(list(names)), dtype=float)
        if "mass" in table.columns:
            for k, mass in enumerate(_of_each(table, "mass", names)):
                if mass is not None:
                    self.masses[k] = mass
        self.__types: np.ndarray | None = None
        if "type" in table.columns:
            types, taken = _of_each(table, "type", names), set(table["type"].to_list())
            for k, kind in enumerate(types):
                if kind is None:
                    types[k] = next(
                        t for t in range(1, len(taken) + 2) if t not in taken
                    )
                    taken.add(types[k])
            self.__types = np.array(types)

    def numbers(self, table: pl.DataFrame) -> np.ndarray:
        """The places with each element, (Q,) int64."""
        elements = table["element"].cast(pl.String).to_numpy()
        if self.__mask is not None:
            elements = elements[self.__mask]
        names = self.__ensemble.names
        return np.array([np.count_nonzero(elements == e) for e in names])

    def chain(self, system: System, neighbors: NeighborList) -> Any:
        """The chain of the atoms as they are, from a list that holds every
        pair within the cutoff."""
        return self.__calculator._change_chain(
            system, neighbors, self.__ensemble.names, self.__mask, self.seed
        )

    def follow(self, kept: np.ndarray, came: int) -> None:
        """Atoms of other elements left, and came after the others."""
        if self.__mask is not None:
            self.__mask = np.append(self.__mask[kept], np.zeros(came, dtype=bool))

    def __getstate__(self) -> dict[str, Any]:
        """For a restart: without what is on the GPU, made again when used."""
        return self.__dict__ | {"_Changes__placed": None}

    def chain_on_device(
        self, atoms: Any, neighbors: Any, box: tuple, system: System
    ) -> Any:
        """The chain of the atoms of the dynamics on the GPU as they are, from
        its list; the system gives their elements."""
        names = self.__ensemble.names
        species, keep = self.__calculator._change_species(system, names)
        if self.__placed is None or self.__placed[1] != keep:
            self.__placed = None  # its memory first
            chain = self.__calculator._change_chain_on_device(names, self.seed, keep)
            self.__placed = chain, keep
        chain = self.__placed[0]
        chain.place_atoms(atoms, neighbors, box, species, self.__mask)
        return chain

    def advance(
        self,
        chain: Any,
        batches: int,
        temperature: float,
        progress: Any = None,
        cancel: Any = None,
    ) -> tuple[int, int, int, float]:
        """The next batches of the chain: the changes drawn, attempted and
        accepted, and the sum of the energy changes in eV."""
        first, kt = self.batches, BOLTZMANN * temperature
        self.batches += batches
        e = self.__ensemble
        gains = list(e.potentials.values()) + 1.5 * kt * np.log(self.masses)
        held = [n in e.fractions for n in e.names]
        weights = (
            gains.tolist(),
            [e.stiffness / self.places if h else 0.0 for h in held],
            [self.places * e.fractions.get(n, 0.0) for n in e.names],
        )
        token = _native_token(cancel)
        if not self.__on_gpu:
            return chain.run(batches, first, kt, *weights, progress, token)
        # the GPU takes many batches at once, and is asked to stop between them
        drawn = attempted = accepted = 0
        energy = 0.0
        for start in range(0, batches, _AT_ONCE):
            if token is not None and token.cancelled:
                raise Cancelled("the changes of element were cancelled")
            count = min(_AT_ONCE, batches - start)
            counts = chain.run(count, first + start, kt, *weights)
            drawn += counts[0]
            attempted += counts[1]
            accepted += counts[2]
            energy += counts[3]
            if progress is not None:
                progress(start + count, batches)
        return drawn, attempted, accepted, energy

    def changed(
        self, table: pl.DataFrame, chain: Any
    ) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
        """The table with the elements, types and masses that the atoms have
        now; which atoms have another element, (N,) bool; and the number in the
        ensemble of the element of these, (C,)."""
        names = self.__ensemble.names
        now = chain.members  # -1 for an element outside
        before = table["element"].to_physical().to_numpy()  # numbers: fast
        inside = now >= 0
        after = before.copy()
        after[inside] = atomic_numbers(names)[now[inside]]
        other = after != before
        which = now[other]
        symbols = pl.Series("element", SYMBOLS, dtype=ELEMENT_DTYPE)
        columns = [symbols.gather(after)]
        for name, of_each in (("mass", self.masses), ("type", self.__types)):
            if name in table.columns:
                values = table[name].to_numpy().copy()
                values[other] = of_each[which]
                columns.append(pl.Series(name, values, dtype=table.schema[name]))
        return table.with_columns(columns), other, which


def _mean(values: np.ndarray) -> tuple[float, float]:
    """The mean of values that follow each other and its standard error, from
    blocks of them; NaN from too few."""
    if len(values) < _BLOCKS:
        return float(values.mean()), math.nan
    means = np.array([b.mean() for b in np.array_split(values, _BLOCKS)])
    return float(values.mean()), float(means.std(ddof=1) / math.sqrt(_BLOCKS))


def semi_grand_monte_carlo(
    system: System,
    calculator: Calculator,
    *,
    temperature: float,
    changes: int,
    chemical_potentials: Mapping[str, float],
    fractions: Mapping[str, float] | None = None,
    stiffness: float | None = None,
    mask: Any = None,
    equilibration: int = 0,
    record_every: int | None = None,
    seed: int = 0,
    log: Any = None,
    progress: Any = None,
    cancel: Any = None,
) -> SemiGrandMonteCarloResult:
    """Metropolis Monte Carlo of the composition: atoms become of another
    element at given chemical potentials, with every place and the number of
    atoms fixed.

    Parameters
    ----------
    system : System
        The atoms, with an ``element`` column.
    calculator : EAM, NEP or MIRAP
        The potential, on the processor or on the GPU, a MIRAP without message
        layers, magnetic moments and experts. The changes are computed in double
        precision, those of a MIRAP on the GPU in the precision of the potential.
    temperature : float64
        Temperature in K, positive.
    changes : int64
        Number of changes drawn, rounded up to whole batches. Fewer are
        attempted, about half in a large system: a change that overlaps an
        earlier one of its batch is dropped.
    chemical_potentials : mapping of str to float64
        The elements that atoms change between, at least two, and the chemical
        potential of each in eV. Only differences matter, and a larger one
        gives more atoms of its element. They are whole chemical potentials,
        with the part of the masses, as ``chemical_potential_difference`` and
        ``free_energy`` compute them. Elements without atoms are allowed;
        atoms of other elements stay as they are.
    fractions : mapping of str to float64, optional
        Holds the fraction of these elements near a target, over the places
        that may change; for all elements of ``chemical_potentials`` but one
        at most. Default None, no constraint.
    stiffness : float64, optional
        How strongly the fractions are held, in eV per atom: the energy
        N * stiffness * (x - target)^2 is added for each, N the number of
        places. Needed with ``fractions``.
    mask : numpy.ndarray, optional
        (N,) bool, the atoms that may change. Default all.
    equilibration : int64, optional
        Number of changes drawn at the start that the averages of the result
        leave out, less than ``changes``. Default 0.
    record_every : int64, optional
        Records the energy and the numbers of atoms every this many changes
        drawn, rounded up to whole batches. Default as many as there are atoms
        that may change.
    seed : int64, optional
        Seed of the draws, not negative: the same seed, the same changes, for
        any number of threads. Default 0.
    log : str, os.PathLike or stream, optional
        Writes each record to this file, which it overwrites, or to this
        stream. Default None, writing none.
    progress : callable, optional
        Called as ``progress(done, total)`` with the changes drawn.
    cancel : CancelToken, optional
        Stops the run, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    SemiGrandMonteCarloResult
        The atoms at the end, the records, and the mean fractions; with a
        constraint also the chemical potentials at these.

    Raises
    ------
    InvalidParameter
        For invalid options, a potential that changes of element do not take,
        an element that the potential does not have or whose atoms have several
        masses or types, or no atom that may change.
    MissingProperty
        If the system has no elements.
    CalculationFailed
        If the energy is not finite.
    Cancelled
        If cancelled.
    """
    temperature = _positive("temperature", temperature)
    changes = _count("changes", changes, 1)
    equilibration = _count("equilibration", equilibration, 0)
    if equilibration >= changes:
        raise InvalidParameter("equilibration must be less than changes")
    seed = _count("seed", seed, 0)
    if seed >= 2**64:
        raise InvalidParameter("seed must be below 2^64")
    ensemble = _Ensemble.of(chemical_potentials, fractions, stiffness)
    move = _Changes(calculator, system, ensemble, mask, seed)
    names, places = ensemble.names, move.places
    every = places if record_every is None else _count("record_every", record_every, 1)
    _apart(log, calculator)
    chain = move.chain(system, NeighborList.build(system, calculator.cutoff))
    size = chain.size
    batches, every = -(-changes // size), -(-every // size)

    def record(drawn: int, attempted: int, accepted: int) -> tuple:
        # computed again, not summed: what is kept gathers no rounding
        energy = chain.energy()
        if not math.isfinite(energy):
            raise CalculationFailed("the energy is not finite: atoms may overlap")
        numbers = chain.numbers
        acting = ensemble.acting(numbers).values()
        return drawn, attempted, accepted, energy, *numbers.tolist(), *acting

    columns = (
        ("drawn", "{:d}", 14),
        ("attempted", "{:d}", 14),
        ("accepted", "{:d}", 14),
        ("energy", "{:.6f}", 18),
        *((f"n_{e}", "{:d}", 12) for e in names),
        *((f"mu_{e}", "{:.6f}", 14) for e in names if e in ensemble.fractions),
    )
    rows = [record(0, 0, 0)]
    writer = _Log(log)
    try:
        if writer.on:
            writer.title("Monte Carlo of changes of element")
            writer.comment(
                f"{len(system)} atoms, {places} of them may change",
                f"potential: {calculator!r}",
                f"machine: {_machine()}",
                f"temperature {temperature!r} K, {ensemble}",
                f"{size} changes a batch, seed {seed}",
                "",
            )
            writer.columns(columns)
            writer.row(*rows[0])
        attempted = accepted = 0
        for start in range(0, batches, every):
            count = min(every, batches - start)

            def shown(done: int, _: int, start: int = start) -> None:
                progress((start + done) * size, batches * size)

            _, tried, made, _ = move.advance(
                chain, count, temperature, None if progress is None else shown, cancel
            )
            attempted += tried
            accepted += made
            rows.append(record((start + count) * size, attempted, accepted))
            writer.row(*rows[-1])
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
    late = records.filter((pl.col("drawn") > equilibration) & (pl.col("drawn") > 0))
    means = {e: _mean(late[f"n_{e}"].to_numpy() / places) for e in names}
    acting = {e: _mean(late[f"mu_{e}"].to_numpy()) for e in ensemble.fractions}
    whole = {e: acting.get(e, (mu, 0.0)) for e, mu in ensemble.potentials.items()}

    old = system.table.drop([c for c in _COMPUTED if c in system.table.columns])
    table, other, which = move.changed(old, chain)
    if "velocities" in table.columns:
        masses = (
            system.table["mass"].to_numpy()
            if "mass" in table.columns
            else np.array(atomic_masses(old["element"].cast(pl.String).to_list()))
        ).astype(float)
        new = masses.copy()
        new[other] = move.masses[which]
        table = table.with_columns(
            pl.Series(
                "velocities",
                _turned(system["velocities"], masses, new),
                dtype=table.schema["velocities"],
            )
        )
    info = {k: v for k, v in system.info.items() if k not in ("virial", "stress")}
    return SemiGrandMonteCarloResult(
        system=System(table=table, box=system.box, info=info | {"energy": rows[-1][3]}),
        records=records,
        drawn=batches * size,
        attempted=attempted,
        accepted=accepted,
        acceptance=accepted / attempted,
        temperature=temperature,
        chemical_potentials=dict(ensemble.potentials),
        fractions={e: mean for e, (mean, _) in means.items()},
        fraction_errors={e: error for e, (_, error) in means.items()},
        measured_chemical_potentials=(
            {e: mean for e, (mean, _) in whole.items()} if acting else None
        ),
        chemical_potential_errors=(
            {e: error for e, (_, error) in whole.items()} if acting else None
        ),
    )
