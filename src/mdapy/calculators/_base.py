# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The calculator interface: energies, forces and virials of systems."""

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from mdapy import units
from mdapy._core import calculators as _native
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter, MissingProperty

#: Every property a calculator may compute.
PROPERTIES = frozenset(
    {"energy", "atomic_energies", "forces", "virial", "atomic_virials"}
)

#: The field on the magnetic moments, which a magnetic calculator gives besides
#: the others.
MFORCES = "mforces"

# Asked with the atomic properties by the heat flux alone, of a calculator
# whose _heat_flux is True: the atomic energies and virials that give the
# heat flux, the virials of Fan et al., PRB 92, 094301 (2015). EAM then gives
# them instead of the pair forces split in halves, and Stillinger-Weber and
# Tersoff instead of LAMMPS's shares, each term whole to its centre atom; the
# others give what they give without it.
HEAT_FLUX_TERMS = "_heat_flux_terms"
# Asked with the other properties, the virials may be left out, as MDAPY's
# dynamics asks at the steps that need no pressure; a calculator that
# computes them at no cost gives them.
WITHOUT_VIRIAL = "_without_virial"
# The same of the energies, at the steps that are not recorded.
WITHOUT_ENERGY = "_without_energy"


class _Part(NamedTuple):
    """What a calculator gives of the atoms one process of MPI owns, the first
    of its system, with ghosts of the other processes' after them
    (simulation/_domain.py): its part of the energy and the virial, NaN when
    not computed, which sum over the processes to the whole; the forces,
    energies and virials of the atoms it owns."""

    energy: float
    forces: np.ndarray
    virial: np.ndarray
    atomic_energies: np.ndarray | None
    atomic_virials: np.ndarray | None


def _reversed_part(
    energies: np.ndarray | None,
    forces: np.ndarray,
    virials: np.ndarray | None,
    properties: tuple,
    reverse: Any,
) -> _Part:
    """The part of a process of the energies, forces and virials that the
    terms of its own atoms gave every atom of its system, ghosts among them:
    the energy and the virial summed, the forces, and the energies and
    virials when asked, of the ghosts sent back to their atoms by reverse, in
    one message. energies None: not computed, and not asked of each atom."""
    each = bool(
        {"atomic_energies", "atomic_virials", HEAT_FLUX_TERMS} & set(properties)
    )
    energy = np.nan if energies is None else float(energies.sum())
    if virials is None:
        return _Part(
            energy,
            reverse(forces),
            np.full((3, 3), np.nan),
            reverse(energies) if each else None,
            None,
        )
    if each:
        n = len(energies)
        back = reverse(np.hstack([forces, energies[:, None], virials.reshape(n, 9)]))
        return _Part(
            energy,
            np.ascontiguousarray(back[:, :3]),
            virials.sum(axis=0),
            np.ascontiguousarray(back[:, 3]),
            np.ascontiguousarray(back[:, 4:]).reshape(-1, 3, 3),
        )
    return _Part(energy, reverse(forces), virials.sum(axis=0), None, None)


@dataclass(frozen=True)
class CalculatorResult(Result):
    """What a calculator computed for a system; unrequested values are None.

    Attributes
    ----------
    energy : float64 or None
        Total energy in eV.
    atomic_energies : numpy.ndarray or None
        (N,) float64 energies in eV; they sum to ``energy``.
    forces : numpy.ndarray or None
        (N, 3) float64 forces in eV/Å.
    virial : numpy.ndarray or None
        (3, 3) float64 virial in eV, positive under compression.
    atomic_virials : numpy.ndarray or None
        (N, 3, 3) float64 virials in eV; they sum to ``virial``.
    volume : float64 or None
        Volume of the box in Å³, which gives ``stress``.
    mforces : numpy.ndarray or None
        (N, 3) float64, minus the derivative of the energy with the magnetic
        moment of each atom, in eV per Bohr magneton; of a magnetic
        calculator.
    info : dict or None
        What the calculator keeps with its labels, such as the parameters of
        a DFT under ``dft``.
    per_atom : dict or None
        Other values of each atom by column name, (N,) or (N, ...) arrays,
        such as ``hirshfeld_charge`` of a DFT.
    entropy_term : float64 or None
        Minus the temperature times the entropy of the electrons in eV, which
        ``energy`` holds where it is a free energy of electrons at a
        temperature, as of a DFT with ``electron_temperature``: the internal
        energy is ``energy`` less it. None where ``energy`` holds no such term.
    """

    energy: float | None = None
    atomic_energies: np.ndarray | None = None
    forces: np.ndarray | None = None
    virial: np.ndarray | None = None
    atomic_virials: np.ndarray | None = None
    volume: float | None = None
    mforces: np.ndarray | None = None
    info: dict | None = None
    per_atom: dict | None = None
    entropy_term: float | None = None

    @property
    def stress(self) -> np.ndarray:
        """(3, 3) stress in GPa, positive under tension: -virial / volume."""
        if self.virial is None:
            raise InvalidParameter("the virial was not computed")
        if self.volume is None:
            raise InvalidParameter("the calculator did not give the volume of the box")
        return -self.virial / self.volume * units.EV_PER_A3_TO_GPA

    def columns(self) -> dict[str, np.ndarray]:
        """``forces``, ``atomic_energies``, ``atomic_virials`` and
        ``mforces``, where computed, and the entries of ``per_atom``."""
        names = ("forces", "atomic_energies", "atomic_virials", "mforces")
        out = {n: getattr(self, n) for n in names if getattr(self, n) is not None}
        out.update(self.per_atom or {})
        return out

    def attach(self, system: System) -> System:
        """The system with these values as columns and information.

        ``forces``, ``atomic_energies``, ``atomic_virials``, ``mforces`` and
        the entries of ``per_atom`` become columns; ``energy``, ``virial``,
        ``entropy_term`` and the entries of ``info`` become entries of the
        system's ``info``.
        """
        info = {
            name: getattr(self, name)
            for name in ("energy", "virial", "entropy_term")
            if getattr(self, name) is not None
        }
        info.update(self.info or {})
        return system.with_columns(**self.columns()).with_info(**info)


class Calculator(ABC):
    """Computes energies, forces and virials of systems.

    Implementations set ``cutoff``, ``elements`` and ``implemented`` and
    define ``compute``. ``mdapy.calculators.testing.check_calculator``
    tests any implementation.

    Attributes
    ----------
    cutoff : float64
        Interaction cutoff in Å; a neighbor list for ``compute`` must have
        at least this cutoff.
    elements : tuple of str or None
        Elements the calculator handles, or None for any.
    implemented : frozenset of str
        The properties ``compute`` can return, a subset of
        ``energy``, ``atomic_energies``, ``forces``, ``virial`` and
        ``atomic_virials``; of a magnetic calculator also ``mforces``.
    device : str
        Where ``compute`` runs: ``"cpu"``, or ``"cuda"`` on a GPU.
    precision : str
        ``"double"``, or ``"mixed"``: single precision for the terms of each
        pair, double for the positions and the sums.
    """

    cutoff: float
    elements: tuple[str, ...] | None = None
    implemented: frozenset[str] = PROPERTIES
    device: str = "cpu"
    precision: str = "double"
    # whether the atomic energies and virials, asked with HEAT_FLUX_TERMS,
    # give the heat flux: virials of pairwise forces split in halves, or the
    # derivatives of the energy of each atom with the positions of the others
    # (Fan et al., PRB 92, 094301 (2015)); not the virials of many-body terms
    # split among their atoms
    _heat_flux: bool = False
    # whether compute passes over the pairs of a neighbor list beyond the
    # cutoff of each pair, so that the dynamics can give it the list with its
    # skin as it is between two builds, the pairs in the same order
    _takes_wider_lists: bool = False
    # whether on the processor several threads of Python may call compute at once,
    # each computing on its own, as MDAPY's potentials do; not one with a program or
    # a state behind it
    _concurrent: bool = False
    # whether WITHOUT_ENERGY is for it, which the dynamics tells no other: a class
    # that asks another calculator and adds to its energy needs one at every step
    _leaves_energy_out: bool = False
    # whether the energy depends only on where the atoms are relative to each
    # other, not changing when all move together, as of every interaction of
    # atoms with each other; not of atoms tied to places
    _translation_invariant: bool = True

    @abstractmethod
    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: Any = None,
    ) -> CalculatorResult:
        """Computes properties of a system.

        Parameters
        ----------
        system : System
            The atoms, with the columns the calculator needs (usually
            ``element``).
        properties : iterable of str, optional
            The properties to compute; others may be computed too.
        neighbors : NeighborList, optional
            A neighbor list of this system with at least ``cutoff``; built
            when not given.

        Returns
        -------
        CalculatorResult
            At least the requested properties.

        Raises
        ------
        InvalidParameter
            If a property is not implemented, or the neighbor list does not
            fit the system.
        MissingProperty
            If the system lacks a column the calculator needs.
        """

    def _for_small_strains(self, system: System) -> "Calculator":
        """The calculator for finite differences and fits over strains of a
        system by a few per cent, of the same atoms: one whose settings do not
        change from one strained cell to the next, as the mesh of k-points of a
        DFT would. This calculator itself where nothing depends on the cell.

        Parameters
        ----------
        system : System
            The unstrained system.

        Returns
        -------
        Calculator
            The calculator for the strained cells.
        """
        return self

    # this calculator in double precision, once _in_double made it
    __double: "Calculator | None" = None

    def _in_double(self) -> "Calculator":
        """This calculator in double precision on the same device, made once and
        kept, for differences of forces and stresses that lose the digits of
        single precision: one of MDAPY's potentials on the GPU. This calculator
        itself where it is in double precision, or has no other."""
        if self.precision == "double":
            return self
        if self.__double is None:
            parts = {
                name: type(part)(part.make("double"), part.cutoff, part.make)
                for name, part in vars(self).items()
                if getattr(part, "make", None) is not None
            }
            if not parts:
                return self
            double = copy.copy(self)
            double.precision = "double"
            vars(double).update(parts)
            self.__double = double
        return self.__double

    def _check_properties(self, properties: Iterable[str]) -> frozenset[str]:
        wanted = frozenset(properties) - {
            HEAT_FLUX_TERMS,
            WITHOUT_VIRIAL,
            WITHOUT_ENERGY,
        }
        unknown = wanted - PROPERTIES - {MFORCES}
        if unknown:
            raise InvalidParameter(f"unknown properties {sorted(unknown)}")
        missing = wanted - self.implemented
        if missing:
            raise InvalidParameter(
                f"{type(self).__name__} does not compute {sorted(missing)}"
            )
        return wanted


def _element_indices(system: Any, elements: tuple[str, ...], name: str) -> np.ndarray:
    """The index in ``elements`` of each atom's element, as int32, of a
    System or of its table."""
    table = system.table if isinstance(system, System) else system
    if "element" not in table.columns:
        raise MissingProperty(f"{name} needs the element column")
    lookup = np.full(len(SYMBOLS), -1, dtype=np.int32)
    for index, element in enumerate(elements):
        lookup[SYMBOLS.index(element)] = index
    numbers = table["element"].to_physical().to_numpy()
    indices = lookup[numbers]
    if (indices < 0).any():
        missing = sorted({SYMBOLS[z] for z in numbers[indices < 0]})
        raise InvalidParameter(
            f"the potential has no parameters for {missing}; it has {list(elements)}"
        )
    return indices


def _indices_of(names: tuple[str, ...], elements: tuple[str, ...]) -> tuple[int, ...]:
    """The indices of elements among those of a potential."""
    missing = sorted(set(names) - set(elements))
    if missing:
        raise InvalidParameter(
            f"the potential has no parameters for {missing}; it has {list(elements)}"
        )
    return tuple(elements.index(name) for name in names)


def _exchanged(
    species: np.ndarray, indices: tuple[int, ...], atoms: np.ndarray
) -> np.ndarray:
    """The species, (C,) int32, that atoms of the two in indices become when each
    becomes the other."""
    first, second = indices
    return np.where(species[atoms] == first, second, first).astype(np.int32)


def _single_changes(
    system: System,
    species: np.ndarray,
    neighbors: Any,
    atoms: np.ndarray,
    to: np.ndarray,
    model: Any = None,
    chain: Any = None,
) -> np.ndarray:
    """The changes of the energy, (C,) float64, when each of the atoms alone
    becomes of the species to: of a model of the native code, or of a chain of
    swaps on the GPU without its atoms yet."""
    place = (
        species,
        np.ascontiguousarray(system["positions"]),
        np.ascontiguousarray(system.box.matrix),
    )
    with neighbors._reading():
        rows = (neighbors.offsets, neighbors.j, neighbors.shifts)
        if chain is None:
            return _native.single_changes(model, *place, *rows, atoms, to)
        chain.place(*place, *rows, None)
        return chain.changes(atoms, to)


def _changes_of(
    system: System,
    species: np.ndarray,
    neighbors: Any,
    indices: tuple[int, ...],
    mask: np.ndarray | None,
    seed: int,
    model: Any = None,
    chain: Any = None,
) -> Any:
    """The Monte Carlo of changes of element of the atoms where they are
    (simulation/monte_carlo/_semi_grand.py) between the species indices, from a
    list that holds every pair within the cutoff: of a model of the native
    code, or of a _gpu.Changes without its atoms yet."""
    place = (
        species,
        np.ascontiguousarray(system["positions"]),
        np.ascontiguousarray(system.box.matrix),
    )
    with neighbors._reading():
        rows = (neighbors.offsets, neighbors.j, neighbors.shifts)
        if chain is None:
            return _native.ChangeChain(model, *place, *rows, list(indices), mask, seed)
        chain.place(*place, *rows, mask)
        return chain


class _Gas(NamedTuple):
    """A potential for atoms of one element that come and go: with one species
    more, which is no atom (monte_carlo/nothing.h)."""

    species: np.ndarray  # of the atoms, (N,) int32
    gas: int  # the species of the atoms that come and go
    nothing: int  # that of a place without an atom
    model: Any  # of the native code, None on the GPU
    cutoff: float  # the largest of any two of its species
    # on the GPU what makes, from a seed, its swaps without pairs and atoms yet, of the
    # model with nothing
    on_device: Callable[[int], Any] | None = None
    # the elements of its model there, where it leaves out those that the atoms lack
    elements: tuple[int, ...] = ()


def _with_points(
    gas: _Gas, box: Any, positions: np.ndarray, neighbors: Any
) -> tuple[tuple, tuple]:
    """The atoms of a system and then points without an atom, at the positions
    (N + M, 3) float64: their species, places and box, and the pairs of a list of
    them all."""
    species = np.full(len(positions), gas.nothing, np.int32)
    species[: len(gas.species)] = gas.species
    place = (
        species,
        np.ascontiguousarray(positions),
        np.ascontiguousarray(box.matrix),
    )
    return place, (neighbors.offsets, neighbors.j, neighbors.shifts)


def _insertions(
    gas: _Gas, box: Any, positions: np.ndarray, neighbors: Any, those: np.ndarray
) -> np.ndarray:
    """The changes of the energy, (C,) float64, when an atom of the gas comes to
    each of those points, (C,) int64, alone; positions: as of _with_points;
    neighbors: with every pair of them within the cutoff."""
    with neighbors._reading():
        place, rows = _with_points(gas, box, positions, neighbors)
        to = np.full(len(those), gas.gas, np.int32)
        if gas.on_device is not None:
            chain = gas.on_device(0)
            chain.place(*place, *rows, None)
            return chain.changes(those, to)
        return _native.single_changes(gas.model, *place, *rows, those, to, gas.nothing)


def _exchange_chain(
    gas: _Gas,
    box: Any,
    positions: np.ndarray,
    neighbors: Any,
    movable: np.ndarray,
    seed: int,
    held: dict[tuple, Any] | None = None,
) -> Any:
    """The atoms of a system and then points where atoms of the gas may come, for
    rounds of monte_carlo/exchange.h. movable: (N + M,) bool, which of them may
    come or go; positions and neighbors: as of _insertions; held: the chain on the
    GPU by its model, for the next rounds of the seed."""
    with neighbors._reading():
        place, rows = _with_points(gas, box, positions, neighbors)
        points = (box.origin.tolist(), box.pbc.tolist(), gas.gas, movable)
        if gas.on_device is not None:
            from mdapy.calculators import _gpu

            held = {} if held is None else held
            chain = held.get(gas.elements)
            if chain is None:
                held.clear()
                chain = _gpu.cuda().ExchangeChain(gas.on_device(seed), seed)
                held[gas.elements] = chain
            chain.place(*place, *rows, *points)
            return chain
        return _native.ExchangeChain(gas.model, *place, *rows, *points, seed)


def for_small_strains(calculator: Calculator, system: System) -> Calculator:
    """The calculator for strained cells of a system, by its
    ``_for_small_strains``; a class of the user's that has the attributes of a
    Calculator without being one stays as it is.

    Parameters
    ----------
    calculator : Calculator
        The calculator.
    system : System
        The unstrained system.

    Returns
    -------
    Calculator
        The calculator for the strained cells.
    """
    own = getattr(calculator, "_for_small_strains", None)
    return calculator if own is None else own(system)


def in_double(calculator: Calculator) -> Calculator:
    """The calculator in double precision, by its ``_in_double``; a class of the
    user's without it stays as it is."""
    own = getattr(calculator, "_in_double", None)
    return calculator if own is None else own()


def for_differences(calculator: Calculator, system: System) -> Calculator:
    """The calculator for finite differences between strained cells of a system
    and for tight relaxations of them: ``for_small_strains``, in double
    precision. The dynamics of strained cells, whose noise is thermal, take
    ``for_small_strains`` alone."""
    return in_double(for_small_strains(calculator, system))
