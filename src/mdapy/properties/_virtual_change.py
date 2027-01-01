# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The difference of the chemical potentials of two elements from virtual
changes of element: in configurations of an alloy in equilibrium every atom of
one is tried as the other, and the changes of the energy dU averaged.

With N_A and N_B atoms, F(N_A - 1, N_B + 1) - F(N_A, N_B) is
-kT [ln(N_A / (N_B + 1)) + 3/2 ln(m_B / m_A) + ln <exp(-dU / kT)>], exactly, at
constant volume and, for G, at constant pressure: neither the positions nor the
number of atoms change. The first term is that of ideal mixing; the others are
the excess here. The changes from B to A give it with the opposite sign, and
both together by the acceptance ratio of Bennett (J. Comput. Phys. 22, 245
(1976)), which weighs the changes both ways reach."""

import math
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from mdapy import units
from mdapy.calculators._base import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.elements import SYMBOLS, atomic_masses
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList
from mdapy.simulation.monte_carlo._kmc import _count, _positive

# fewer effective samples of a direction than this, and it is not converged
_FEW = 100
# the ways disagree when they differ by more of their errors than this, by more
# than this energy in eV, and by more than so many kT over the number of atoms: the
# ways are those of one more and one fewer B atom, and differ by the slope of the
# excess over the fraction divided by that number even when both are exact
_ERRORS, _APART, _SLOPE = 3.0, 1e-3, 10.0


@dataclass(frozen=True)
class ChemicalPotentialDifference(Result):
    """The outcome of ``chemical_potential_difference``, for the elements A
    and B.

    Attributes
    ----------
    elements : tuple of str
        A and B.
    temperature : float64
        The temperature in K.
    fraction : float64
        The number of B atoms over that of A and B atoms.
    excess : float64
        The chemical potential of B minus that of A in eV, without the term of
        ideal mixing, from the changes both ways; of a system without one of
        the two, from the one way there is.
    error : float64
        The standard error of ``excess`` in eV; NaN from a single frame.
    forward : float64 or None
        ``excess`` from the changes of A into B alone; None without A atoms.
    backward : float64 or None
        ``excess`` from the changes of B into A alone; None without B atoms.
    forward_error, backward_error : float64 or None
        The standard errors of the two in eV.
    effective : tuple of float64
        The effective number of samples of each way: about how many of its
        changes carry the average. 0 where there is none.
    forward_changes : numpy.ndarray
        (F, A) float64, the change of the energy in eV when each A atom
        becomes B, in each frame.
    backward_changes : numpy.ndarray
        (F, B) float64, the same of each B atom that becomes A.
    """

    elements: tuple[str, str]
    temperature: float
    fraction: float
    excess: float
    error: float
    forward: float | None
    backward: float | None
    forward_error: float | None
    backward_error: float | None
    effective: tuple[float, float]
    forward_changes: np.ndarray
    backward_changes: np.ndarray


def _exponential(changes: np.ndarray) -> float:
    """-ln <exp(-u)> of changes in kT."""
    lowest = changes.min()
    return float(lowest - math.log(np.exp(lowest - changes).mean()))


def _effective(changes: np.ndarray) -> float:
    """The number of samples that would weigh alike: (sum w)^2 / sum w^2."""
    if changes.size == 0:
        return 0.0
    weights = np.exp(changes.min() - changes)
    return float(weights.sum() ** 2 / (weights**2).sum())


def _fermi(x: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(x)) without overflow."""
    return 0.5 - 0.5 * np.tanh(0.5 * x)


def _bennett(forward: np.ndarray, backward: np.ndarray) -> float:
    """The free energy change in kT that both sets of changes, in kT, agree
    on: the root of an increasing function, between bounds that close in."""
    forward, backward = forward.ravel(), backward.ravel()
    ratio = math.log(forward.size / backward.size)

    def excess_of(x: float) -> tuple[float, float]:
        one, other = _fermi(ratio + forward - x), _fermi(x + backward - ratio)
        slope = (one * (1.0 - one)).sum() + (other * (1.0 - other)).sum()
        return float(one.sum() - other.sum()), float(slope)

    x = 0.5 * (_exponential(forward) - _exponential(backward))
    low, high, step = x, x, 1.0
    while excess_of(low)[0] > 0.0:
        low, step = low - step, 2.0 * step
    step = 1.0
    while excess_of(high)[0] < 0.0:
        high, step = high + step, 2.0 * step
    for _ in range(200):
        value, slope = excess_of(x)
        if value > 0.0:
            high = x
        else:
            low = x
        following = x - value / slope if slope > 0.0 else low - 1.0
        if not low <= following <= high:
            following = 0.5 * (low + high)
        if abs(following - x) < 1e-12 * max(1.0, abs(x)):
            return following
        x = following
    return x


def _combined(forward: np.ndarray, backward: np.ndarray) -> float:
    """The free energy change in kT by the ways there are."""
    if backward.shape[1] == 0:
        return _exponential(forward)
    if forward.shape[1] == 0:
        return -_exponential(backward)
    return _bennett(forward, backward)


def _jackknife(estimate, frames: int, blocks: int) -> float:
    """The standard error of estimate(kept), kept a (F,) bool array, from
    leaving out each block of frames that follow each other."""
    blocks = min(blocks, frames)
    if blocks < 2:
        return math.nan
    block = np.arange(frames) * blocks // frames
    values = np.array([estimate(block != b) for b in range(blocks)])
    return float(math.sqrt((blocks - 1) * values.var()))


def _estimates(
    forward: np.ndarray, backward: np.ndarray, blocks: int
) -> dict[str, float | None]:
    """The free energy change of an A atom that becomes B, both ways together
    and each alone, with their errors, all in kT, from the changes (F, A) and
    (F, B) in kT."""
    frames = len(forward)
    out: dict[str, float | None] = {
        "excess": _combined(forward, backward),
        "error": _jackknife(
            lambda kept: _combined(forward[kept], backward[kept]), frames, blocks
        ),
        "forward": None,
        "forward_error": None,
        "backward": None,
        "backward_error": None,
    }
    for name, changes, sign in (
        ("forward", forward, 1.0),
        ("backward", backward, -1.0),
    ):
        if changes.shape[1]:
            out[name] = sign * _exponential(changes)
            out[f"{name}_error"] = _jackknife(
                lambda kept, changes=changes: _exponential(changes[kept]),
                frames,
                blocks,
            )
    return out


def _check_potential(calculator: Calculator) -> None:
    if not hasattr(calculator, "_element_changes"):
        raise InvalidParameter(
            "virtual changes of element need an EAM, a NEP or a MIRAP potential, "
            f"not {type(calculator).__name__}"
        )
    refused = getattr(calculator, "_no_element_changes", None)
    if refused is not None:
        raise InvalidParameter(refused)


def chemical_potential_difference(
    frames: Iterable[System],
    calculator: Calculator,
    elements: Sequence[str],
    temperature: float,
    *,
    blocks: int = 10,
) -> ChemicalPotentialDifference:
    """The chemical potential of one element minus that of another in an alloy
    of fixed composition, from its configurations in equilibrium: in each, every
    atom of either element is tried as the other, and nothing is changed.

    Parameters
    ----------
    frames : iterable of System
        Configurations of one alloy in equilibrium at the temperature, their
        elements arranged by swaps, for example from
        ``MolecularDynamics.iterate`` with ``SwapAtoms``. They are read one
        after the other.
    calculator : EAM, NEP or MIRAP
        The potential of the configurations, on the processor or on the GPU, a
        MIRAP without message layers, magnetic moments and experts. The changes
        are computed in double precision.
    elements : sequence of 2 str
        The elements A and B; the result is of B minus A. One of them may have
        no atoms.
    temperature : float64
        The temperature in K, positive.
    blocks : int32, optional
        Blocks of frames that follow each other for the errors, at least 2.
        Default 10, at most one a frame.

    Returns
    -------
    ChemicalPotentialDifference
        The difference without the term of ideal mixing, its error, and the
        changes of the energy.

    Raises
    ------
    InvalidParameter
        For a potential that is not taken, elements that are not two different
        ones or without any atom, no frames, frames of different compositions,
        or an invalid temperature or number of blocks.
    MissingProperty
        If a frame has no elements.
    CalculationFailed
        If a change of the energy is not finite.
    """
    temperature = _positive("temperature", temperature)
    blocks = _count("blocks", blocks, 2)
    _check_potential(calculator)
    if isinstance(frames, System):
        raise InvalidParameter("frames must be several systems, such as [system]")
    if (
        isinstance(elements, str)
        or len(tuple(elements)) != 2
        or any(e not in SYMBOLS for e in elements)
        or elements[0] == elements[1]
    ):
        raise InvalidParameter(
            f'elements must be two different ones, such as ("Cu", "Zn"), not {elements!r}'
        )
    pair = (str(elements[0]), str(elements[1]))
    numbers = [SYMBOLS.index(e) for e in pair]
    found: tuple[list, list] = ([], [])
    composition = None
    for system in frames:
        if "element" not in system.table.columns:
            raise MissingProperty("virtual changes of element need the element column")
        kinds = system.table["element"].to_physical().to_numpy()
        counts = np.bincount(kinds, minlength=len(SYMBOLS))
        if composition is None:
            composition = counts
            if not counts[numbers].any():
                raise InvalidParameter(f"the systems have no atom of {list(pair)}")
        elif not np.array_equal(counts, composition):
            raise InvalidParameter("the frames must have one composition")
        # every atom of the two, those of A first
        atoms = np.concatenate([np.flatnonzero(kinds == z) for z in numbers])
        changes = calculator._element_changes(
            system,
            NeighborList.build(system, calculator.cutoff),
            pair,
            atoms,
        )
        if not np.isfinite(changes).all():
            raise CalculationFailed(
                "a change of the energy is not finite: atoms may overlap"
            )
        for side, part in enumerate(np.split(changes, [counts[numbers[0]]])):
            found[side].append(part)
    if composition is None:
        raise InvalidParameter("there are no frames")
    forward, backward = (np.array(side) for side in found)
    kt = units.BOLTZMANN * temperature
    in_kt = _estimates(forward / kt, backward / kt, blocks)
    masses = atomic_masses(pair)
    # the momenta: by the standard masses of the elements, as in free_energy
    # without a mass column
    moving = 1.5 * math.log(masses[0] / masses[1])
    values = {
        name: None
        if value is None
        else kt * (value if name.endswith("error") else value + moving)
        for name, value in in_kt.items()
    }
    result = ChemicalPotentialDifference(
        elements=pair,
        temperature=temperature,
        fraction=backward.shape[1] / (forward.shape[1] + backward.shape[1]),
        effective=(_effective(forward / kt), _effective(backward / kt)),
        forward_changes=forward,
        backward_changes=backward,
        **values,
    )
    _warn(result)
    return result


def _warn(result: ChemicalPotentialDifference) -> None:
    """Tells of an average that is not to be trusted."""
    signs = []
    few = [
        f"{e:.0f} of the changes of {one} into {other}"
        for e, one, other in zip(
            result.effective, result.elements, result.elements[::-1]
        )
        if 0 < e < _FEW
    ]
    if few:
        signs.append(f"only about {' and '.join(few)} carry the average")
    if result.forward is not None and result.backward is not None:
        apart = abs(result.forward - result.backward)
        error = math.hypot(result.forward_error, result.backward_error)
        atoms = result.forward_changes.shape[1] + result.backward_changes.shape[1]
        finite = _SLOPE * units.BOLTZMANN * result.temperature / atoms
        if apart > max(_APART, finite, _ERRORS * error):
            signs.append(
                f"the two ways differ by {1e3 * apart:.1f} meV, their errors "
                f"are {1e3 * error:.1f} meV"
            )
    if signs:
        warnings.warn(
            "the chemical potential difference may not be converged: "
            + "; ".join(signs),
            stacklevel=3,
        )
