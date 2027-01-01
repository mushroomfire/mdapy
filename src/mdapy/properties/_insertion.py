# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The chemical potential of an element from virtual insertions (Widom, J. Chem.
Phys. 39, 2808 (1963)): in configurations in equilibrium an atom is tried at random
points, and the change of the energy dU averaged. With n atoms of the element,

    F(n + 1) - F(n) = -kT ln[<V exp(-dU / kT)> / ((n + 1) L^3)],

exactly, L = h / sqrt(2 pi m kT); with the volume V in the mean it is that of G at
constant pressure. The excess here is that less kT ln((n + 1) / N), N the number of
the other atoms: the free energy of solution with one atom for each of the host as
its reference."""

import math
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import units
from mdapy.calculators._base import Calculator, _insertions
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList
from mdapy.properties._virtual_change import _FEW, _effective, _jackknife
from mdapy.simulation.monte_carlo._exchange import (
    _checked,
    _element,
    _gas_of,
    _mass_of,
    _one_by_one,
    _places,
    _wavelength,
)
from mdapy.simulation.monte_carlo._kmc import _count, _positive


@dataclass(frozen=True)
class InsertionChemicalPotential(Result):
    """The outcome of ``insertion_chemical_potential``.

    Attributes
    ----------
    element : str
        The element inserted.
    temperature : float64
        The temperature in K.
    atoms : int64
        The number of its atoms in the frames, n.
    chemical_potential : float64
        The whole chemical potential in eV, of n + 1 atoms of the element, as
        ``grand_canonical_monte_carlo`` and ``ExchangeAtoms`` take it.
    excess : float64 or None
        The chemical potential in eV without kT ln((n + 1) / N), N the number of the
        other atoms: the free energy of solution. Where the atoms of the element do
        not feel each other, the chemical potential at another number of them is
        ``excess`` plus kT times the logarithm of their number over N. None without
        other atoms.
    error : float64
        The standard error of both in eV; NaN from a single frame.
    effective : float64
        About how many of the insertions carry the average.
    changes : numpy.ndarray
        (F, T) float64, the change of the energy in eV by each insertion, in each
        frame; infinite where it is closer than ``min_distance`` to an atom.
    """

    element: str
    temperature: float
    atoms: int
    chemical_potential: float
    excess: float | None
    error: float
    effective: float
    changes: np.ndarray


def _changes_in(
    calculator: Calculator,
    system: System,
    element: str,
    points: np.ndarray,
    min_distance: float,
    slow: bool,
) -> np.ndarray:
    """The changes of the energy, (T,) float64, by an atom at each of the points."""
    n = len(system)
    gas = None if slow else _gas_of(calculator, system, element, min_distance)
    out = np.full(len(points), np.inf)
    # some points at a time, about as dense as the atoms: their list stays short
    together = max(100, n, int(0.05 * system.box.volume))
    before = None
    for first in range(0, len(points), together):
        some = points[first : first + together]
        positions = np.vstack([system["positions"], some])
        neighbors = NeighborList.build(
            System(box=system.box, positions=positions),
            min_distance if gas is None else gas.cutoff,
        )
        start, end = neighbors.offsets[n], neighbors.offsets[-1]
        near = (neighbors.distances[start:end] < min_distance) & (
            neighbors.j[start:end] < n
        )
        owners = np.repeat(np.arange(len(some)), np.diff(neighbors.offsets[n:]))
        free = np.bincount(owners[near], minlength=len(some)) == 0
        those = n + np.flatnonzero(free)
        if len(those) == 0:
            continue
        if gas is not None:
            values = _insertions(gas, system.box, positions, neighbors, those)
        else:
            elements = system["element"].tolist()

            def energy_of(x: np.ndarray, elements: list[str]) -> float:
                if len(x) == 0:
                    return 0.0
                atoms = System(box=system.box, positions=x, elements=elements)
                return float(calculator.compute(atoms, ("energy",)).energy)

            if before is None:
                before = energy_of(system["positions"], elements)
                _checked(before)
            values = [
                energy_of(positions[[*range(n), p]], [*elements, element]) - before
                for p in those
            ]
        out[first + those - n] = values
    return out


def insertion_chemical_potential(
    frames: Iterable[System],
    calculator: Calculator,
    element: str,
    temperature: float,
    *,
    trials: int | None = None,
    min_distance: float = 1.0,
    blocks: int = 10,
    seed: int = 0,
) -> InsertionChemicalPotential:
    """The chemical potential of an element in a system in equilibrium, by the
    method of Widom: in each configuration one more atom is tried at random points,
    and nothing is changed.

    Parameters
    ----------
    frames : iterable of System
        Configurations in equilibrium at the temperature, of one composition, with
        atoms of the element or without, for example from
        ``MolecularDynamics.iterate``, at constant volume or pressure. They are read
        one after the other.
    calculator : Calculator
        The potential of the configurations. With an EAM, a NEP or a MIRAP without
        message layers and experts only the surroundings of an atom are computed;
        with any other the energy of the whole system for each.
    element : str
        The element inserted, such as ``"H"``.
    temperature : float64
        The temperature in K, positive.
    trials : int64, optional
        The number of insertions tried in each frame. Default as many as there are
        atoms, at least 100.
    min_distance : float64, optional
        An insertion closer than this to an atom, in Å, counts as one of infinite
        energy, at most the cutoff of the potential. The larger, the less is
        computed, but it must be below the distances that a dissolved atom has.
        Default 1.0.
    blocks : int32, optional
        Blocks of frames that follow each other for the error, at least 2. Default
        10, at most one a frame.
    seed : int64, optional
        Seed of the random points, not negative. Default 0.

    Returns
    -------
    InsertionChemicalPotential
        The chemical potential, the free energy of solution, their error, and the
        changes of the energy.

    Raises
    ------
    InvalidParameter
        For an element that the potential does not have, no frames, frames of
        different compositions, a potential with magnetic moments, or invalid
        options.
    MissingProperty
        If a frame has no elements.
    CalculationFailed
        If no insertion has a finite energy.
    """
    temperature = _positive("temperature", temperature)
    element = _element(element)
    min_distance = _positive("min_distance", min_distance)
    blocks = _count("blocks", blocks, 2)
    seed = _count("seed", seed, 0)
    if trials is not None:
        trials = _count("trials", trials, 1)
    if isinstance(frames, System):
        raise InvalidParameter("frames must be several systems, such as [system]")
    known = calculator.elements
    if known is not None and element not in known:
        raise InvalidParameter(f"the potential has no {element}; it has {list(known)}")
    if getattr(calculator, "magnetic", False):
        raise InvalidParameter("atoms with magnetic moments are not inserted")
    slow = _one_by_one(calculator) is not None
    found, volumes = [], []
    composition: Any = None
    for number, system in enumerate(frames):
        if "element" not in system.table.columns:
            raise MissingProperty("insertions need the element column")
        counts = dict(zip(*np.unique(system["element"], return_counts=True)))
        if composition is None:
            composition, mass = counts, _mass_of(system, element)
            trials = trials or max(len(system), 100)
        elif counts != composition:
            raise InvalidParameter("the frames must have one composition")
        points = _places(system.box, trials, seed, number)
        found.append(
            _changes_in(calculator, system, element, points, min_distance, slow)
        )
        volumes.append(system.box.volume)
    if composition is None:
        raise InvalidParameter("there are no frames")
    changes, n = np.array(found), int(composition.get(element, 0))
    changes[np.isnan(changes)] = np.inf  # atoms on each other, as a far one
    if not (changes < np.inf).any():
        raise CalculationFailed(
            "no insertion has a finite energy: try more, or a smaller min_distance"
        )
    kt = units.BOLTZMANN * temperature
    # ln(V exp(-dU / kT)) of each
    weights = np.log(volumes)[:, None] - changes / kt
    length = _wavelength(mass, temperature)

    def estimate(kept: np.ndarray) -> float:
        some = weights[kept]
        most = some.max()
        if most == -np.inf:
            return math.inf
        mean = most + math.log(np.exp(some - most).mean())
        return -(mean - math.log(n + 1) - 3.0 * math.log(length))

    value = float(kt * estimate(np.ones(len(changes), dtype=bool)))
    host = sum(composition.values()) - n
    result = InsertionChemicalPotential(
        element=element,
        temperature=temperature,
        atoms=n,
        chemical_potential=value,
        excess=value - kt * math.log((n + 1) / host) if host else None,
        error=kt * _jackknife(estimate, len(changes), blocks),
        effective=_effective(-weights),
        changes=changes,
    )
    if result.effective < _FEW:
        warnings.warn(
            "the chemical potential may not be converged: only about "
            f"{result.effective:.0f} of the insertions carry the average",
            stacklevel=2,
        )
    return result
