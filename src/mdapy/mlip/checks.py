# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The checks that ``mdapy.mlip.Validation`` makes of a potential: each a plain
function of a calculator and a crystal, with the unit and the tolerance of what
it gives. A check of one's own is a ``Check`` as well.

>>> from mdapy.mlip import checks
>>> [check.name for check in checks.METALS]
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from mdapy import units
from mdapy.analysis import SpaceGroup
from mdapy.build import (
    GrainBoundary,
    TwinBoundary,
    add_vacancies,
    build_crystal,
    slip,
)
from mdapy.calculators._base import for_small_strains
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.fitting import fit_eos
from mdapy.neighbor import NeighborList
from mdapy.properties._quasi_harmonic import _near
from mdapy.properties.defects import (
    grain_boundary_energy,
    interstitial_formation_energy,
    stacking_fault_energy,
    surface_energy,
    vacancy_formation_energy,
)
from mdapy.properties.elastic import elastic_constants
from mdapy.properties.phonons import phonons as _phonons_of
from mdapy.properties.phonons import primitive_cell
from mdapy.properties.thermodynamics import melting_point as _melting_point_of
from mdapy.properties.thermodynamics import quasi_harmonic as _quasi_harmonic_of
from mdapy.simulation import MolecularDynamics, _minimize, neb
from mdapy.transform import replicate

__all__ = [
    "ALLOYS",
    "METALS",
    "SEMICONDUCTORS",
    "Check",
    "Quantity",
    "approach",
    "compression",
    "dynamics",
    "elastic",
    "equation_of_state",
    "formation",
    "frames",
    "grain_boundary",
    "hugoniot",
    "interstitial",
    "melting_point",
    "phase_order",
    "phonons",
    "quasi_harmonic",
    "stacking_fault",
    "surface",
    "swap",
    "vacancy",
    "vacancy_migration",
]

# how far, in Å, an atom of a relaxed crystal may be from its place for the
# crystal to be named
_NEAR = 0.05
# the atoms of a primitive cell and the atoms of the cube of each cubic structure
# of one element, by the number of its space group
_CUBIC = {225: ("fcc", 1, 4), 229: ("bcc", 1, 2), 227: ("diamond", 2, 8)}
# the crystal directions along the three vectors of a slab, the last its normal
_SURFACES = {
    "fcc": {
        "(100)": None,
        "(110)": [(1, -1, 0), (0, 0, -1), (1, 1, 0)],
        "(111)": [(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    },
    "hcp": {"(0001)": None, "(10-10)": [(0, 1, 0), (0, 0, 1), (2, 1, 0)]},
}
_SURFACES["bcc"] = _SURFACES["fcc"]
# points of the zone, in 2π/a, or of hcp in 2π/a, 2π/(√3 a) and 2π/c; all are waves
# of a supercell of an even number of cells
_POINTS = {
    "fcc": {"X": (1, 0, 0), "L": (0.5, 0.5, 0.5)},
    "bcc": {"H": (1, 0, 0), "N": (0.5, 0.5, 0)},
    "diamond": {"Γ": (0, 0, 0), "X": (1, 0, 0), "L": (0.5, 0.5, 0.5)},
    "hcp": {"Γ": (0, 0, 0), "M": (0, 1, 0), "A": (0, 0, 0.5)},
}
# structures beside that of a crystal: about their volume per atom, as a fraction of
# that of the crystal, and their atoms in the cube of a
_BETA_TIN = 0.55  # c/a
_BETA_TIN_SITES = np.array([[0, 0, 0], [0.5, 0, 0.25], [0.5, 0.5, 0.5], [0, 0.5, 0.75]])
_OTHERS = {
    "fcc": (1.0, 4),
    "bcc": (1.0, 2),
    "hcp": (1.0, math.sqrt(2)),
    "lonsdaleite": (1.0, math.sqrt(8)),
    "beta-tin": (0.72, 4 / _BETA_TIN),
    "sc": (0.8, 1),
}
# those that a crystal is compared with, by name
_CLOSE_PACKED = {"fcc": "fcc", "bcc": "bcc", "hcp": "hcp"}
_FOURFOLD = {
    "hexagonal diamond": "lonsdaleite",
    "β-tin": "beta-tin",
    "simple cubic": "sc",
}
# a frequency in THz below which a crystal counts as unstable
_UNSTABLE = -0.1


@dataclass(frozen=True)
class Quantity:
    """A number that a check gives, or that is known of a crystal.

    Attributes
    ----------
    value : float64
        The number, in the unit of the check.
    error : float64
        Its standard error, 0 for a number without noise.
    became : str or None
        What the structure turned into, where the number is no longer that of the
        structure asked for, such as "fcc" for a bcc crystal that relaxed to fcc.
    source : str or None
        Where a known number comes from, such as a paper.
    """

    value: float
    error: float = 0.0
    became: str | None = None
    source: str | None = None

    def __post_init__(self):
        try:
            value, error = float(self.value), float(self.error)
        except (TypeError, ValueError):
            raise InvalidParameter(
                f"a quantity is a number with a standard error, not {self.value!r} "
                f"and {self.error!r}"
            ) from None
        if not error >= 0:
            raise InvalidParameter(f"error must not be negative, not {error!r}")
        for name in ("became", "source"):
            text = getattr(self, name)
            if text is not None and not (isinstance(text, str) and text):
                raise InvalidParameter(f"{name} must be a text or None, not {text!r}")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "error", error)


@dataclass(frozen=True)
class Check:
    """A check of a potential: a function, and what is asked of its results.

    ``function(calculator, crystal, **options)`` gets a calculator and a crystal
    that this calculator has relaxed at zero pressure. It gives a number, a
    ``Quantity``, or a dict of them by name; an empty dict where the check does
    not apply to the crystal. The same function is called with the potential and
    with the reference.

    Attributes
    ----------
    name : str
        The name of the check, and of its number where it gives a single one.
    function : callable
        The function.
    unit : str or dict of str to str
        The unit of the numbers, or of each by name.
    tolerance : float64, dict of str to float64, or None
        The largest error that passes, in the unit, or that of each number by
        name. None gives no verdict.
    relative : float64 or dict of str to float64
        The largest error that passes as a fraction of the reference; the larger of
        the two counts. Default 0.
    reference : str, float64, dict or None
        "compute", the default: the function with the reference calculator. A
        number: what the function must give. None: only the numbers known to the
        user. A dict of these by name, where the numbers of the function differ.
        "frames": the function gives a list of Systems, such as frames of its
        dynamics, which the calculator of the labels computes; the errors of the
        forces and energies follow.
    states : bool
        Whether the function is called at each state of the ``Validation``, which
        ``crystal.info`` holds as ``temperature`` in K, ``pressure`` in GPa and
        ``phase``, "crystal" or "liquid"; the crystal is as relaxed at rest. Default
        False.
    sign : float64 or None
        For a number whose sign tells an order, such as which of two phases is
        lower: one of the opposite sign to the reference fails even within the
        tolerance, where the reference and the error are both larger than this, in
        the unit. Default None: the sign does not count.
    options : dict
        Keyword arguments of the function: numbers, texts, Systems, None, and lists
        and dicts of them. ``max_force`` and ``max_steps`` of None become those of the
        ``Validation``, so that potential and reference relax alike.
    level : int32
        1, the default, for a property of a crystal at rest, 2 for dynamics; it only
        sorts the table.
    version : int32
        Raise it when the function gives other numbers than before, so that stored
        references are computed again. Default 1.
    """

    name: str
    function: Callable[..., Any]
    unit: str | Mapping[str, str] = ""
    tolerance: float | Mapping[str, float] | None = None
    relative: float | Mapping[str, float] = 0.0
    reference: str | float | Mapping[str, str | float | None] | None = "compute"
    sign: float | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    states: bool = False
    level: int = 1
    version: int = 1

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise InvalidParameter(f"name must be a text, not {self.name!r}")
        if not callable(self.function):
            raise InvalidParameter(
                f"function must be a function, not {self.function!r}"
            )
        for name in ("tolerance", "relative"):
            given = getattr(self, name)
            for value in given.values() if isinstance(given, Mapping) else [given]:
                if value is None and name == "tolerance":
                    continue
                if not _is_number(value) or not value >= 0:
                    raise InvalidParameter(
                        f"{name} of the check {self.name} must be a number that is not "
                        f"negative, not {value!r}"
                    )
        by_name = isinstance(self.reference, Mapping)
        for way in self.reference.values() if by_name else [self.reference]:
            known = way is None or way == "compute" or (way == "frames" and not by_name)
            if not known and not _is_number(way):
                raise InvalidParameter(
                    'reference must be "compute", "frames", a number, a dict or None, '
                    f"not {way!r}"
                )
        if self.sign is not None and not (_is_number(self.sign) and self.sign >= 0):
            raise InvalidParameter(
                f"sign must be a number that is not negative or None, not {self.sign!r}"
            )
        if not isinstance(self.options, Mapping):
            raise InvalidParameter(f"options must be a dict, not {self.options!r}")
        if not isinstance(self.states, bool):
            raise InvalidParameter("states must be True or False")
        for name in ("level", "version"):
            if not isinstance(getattr(self, name), int):
                raise InvalidParameter(f"{name} must be an integer")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


class _Lattice(NamedTuple):
    """A crystal of one element whose structure has a name: fcc, bcc, hcp or
    diamond, with one atom of it, whose columns every atom has."""

    kind: str
    a: float
    c: float | None
    atom: System

    def build(
        self,
        orientation: Sequence[Sequence[int]] | None = None,
        *,
        kind: str | None = None,
    ) -> System:
        """The cell of the structure along crystal directions; or that of
        another structure, at the volume per atom it has about."""
        a, c = self.a, self.c
        if kind is not None:
            share, per_cube = _OTHERS[kind]
            a, c = (per_cube * share * self.volume) ** (1 / 3), None
        element = str(self.atom.table["element"][0])
        if kind == "beta-tin":
            made = System(
                a * np.array([1, 1, _BETA_TIN]) * _BETA_TIN_SITES,
                Box(a * np.diag([1, 1, _BETA_TIN])),
                elements=element,
            )
        else:
            made = build_crystal(
                kind or self.kind, a, c=c, elements=element, orientation=orientation
            )
        others = [
            n
            for n in self.atom.table.columns
            if n not in ("positions", "element", "id")
        ]
        if not others:
            return made
        rows = self.atom.table.select(others)[[0] * len(made)]
        return made.with_table(made.table.hstack(rows))

    @property
    def volume(self) -> float:
        """Å³ per atom."""
        if self.kind == "hcp":
            return self.a**2 * self.c * math.sqrt(3) / 4
        return self.a**3 / {"fcc": 4, "bcc": 2, "diamond": 8}[self.kind]


def _alike(crystal: System) -> bool:
    """Whether every atom has the same values in every column but its place."""
    table = crystal.table
    for name in table.columns:
        if name in ("positions", "id"):
            continue
        values = table[name]
        if name == "element":
            values = values.cast(pl.String)
        values = np.asarray(values.to_numpy())
        if not (values == values[:1]).all():
            return False
    return True


def _group(crystal: System) -> int | None:
    """The number of the space group, None where it is not found."""
    try:
        return SpaceGroup(tolerance=_NEAR).compute(crystal).number
    except InvalidParameter:
        return None


def _lattice(crystal: System) -> _Lattice | None:
    """The named structure of a crystal, None for any other."""
    if "element" not in crystal.table.columns or not _alike(crystal):
        return None
    group = _group(crystal)
    if group not in (*_CUBIC, 194):
        return None
    cell = primitive_cell(crystal, tolerance=_NEAR)
    volume, atom = crystal.box.volume / len(crystal), crystal.gather([0])
    if group in _CUBIC:
        kind, atoms, in_cube = _CUBIC[group]
        if len(cell) != atoms:
            return None
        return _Lattice(kind, (in_cube * volume) ** (1 / 3), None, atom)
    if len(cell) != 2:
        return None
    lengths = np.linalg.norm(cell.box.matrix, axis=1)
    cosines = (cell.box.matrix @ cell.box.matrix.T) / np.outer(lengths, lengths)
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        upright = max(abs(cosines[k, i]), abs(cosines[k, j])) < 0.02
        if upright and abs(abs(cosines[i, j]) - 0.5) < 0.02:
            c = float(lengths[k])
            return _Lattice("hcp", math.sqrt(4 * volume / (math.sqrt(3) * c)), c, atom)
    return None


def _structure(crystal: System) -> str:
    """The name of a structure, or the symbol of its space group."""
    named = _lattice(crystal)
    if named is not None:
        return named.kind
    try:
        return SpaceGroup(tolerance=_NEAR).compute(crystal).symbol
    except InvalidParameter:
        return "a structure without a name"


def _moved(
    before: System,
    after: System,
    *,
    atoms: Sequence[int] | slice = slice(None),
    far: float = 0.25,
) -> str | None:
    """What to say where one of the atoms, by default any, left its place: went
    farther than a fraction of the smallest distance of two atoms, the box
    followed."""
    box = before.box
    step = after.box.to_fractional(after["positions"]) - box.to_fractional(
        before["positions"]
    )
    step[:, box.pbc] -= np.round(step[:, box.pbc])
    step = step @ box.matrix
    # from the median, which many atoms at their places set
    way = np.linalg.norm((step - np.median(step, axis=0))[atoms], axis=1).max()
    if way <= far * _closest(before):
        return None
    return f"rearranged (an atom moved {way:.2f} Å)"


def _closest(system: System) -> float:
    """The smallest distance of two atoms in Å."""
    reach = 1.5 * (system.box.volume / len(system)) ** (1 / 3)
    while True:
        distances = NeighborList.build(system, reach).distances
        if len(distances):
            return float(distances.min())
        reach *= 1.5


def _became(before: System, after: System) -> str | None:
    """What a relaxed crystal turned into, None where it is what it was."""
    was, now = _lattice(before), _structure(after)
    if was is not None:
        return None if now == was.kind else now
    change = np.linalg.solve(before.box.matrix, after.box.matrix)
    change /= abs(np.linalg.det(change)) ** (1 / 3)
    strain = 0.5 * (change + change.T) - np.eye(3)
    rearranged = _moved(before, after)
    if rearranged is None and np.abs(strain).max() < 0.05:
        return None
    return now if now != _structure(before) else rearranged or "another shape of cell"


def _relaxed(
    system: System,
    calculator: Any,
    cell: str | None,
    max_force: float,
    max_steps: int,
    max_stress: float = 0.05,
) -> System:
    """The system at rest, with its energy, only its own columns otherwise."""
    found = _minimize.relaxed(
        system,
        calculator,
        cell=cell,
        max_force=max_force,
        max_stress=max_stress,
        max_steps=max_steps,
    )
    if not found.converged:
        raise CalculationFailed(
            f"a relaxation did not converge in {found.steps} steps (largest force "
            f"{found.max_force:.3g} eV/Å)"
        )
    end = found.system
    # the moments of the system are those a computation starts from, not those
    # that the last one ended with
    return System(
        table=system.with_columns(positions=end["positions"]).table,
        box=end.box,
        info={"energy": found.energy},
    )


def _scaled(system: System, volume: float) -> System:
    """The system with its volume multiplied."""
    return system.with_box(
        Box(
            system.box.matrix * volume ** (1 / 3),
            origin=system.box.origin,
            pbc=system.box.pbc,
        ),
        scale_positions=True,
    )


def _thickness(system: System) -> np.ndarray:
    """(3,) the distances in Å of the opposite faces of the box."""
    return 1.0 / np.linalg.norm(np.linalg.inv(system.box.matrix), axis=0)


def _cell(crystal: System) -> System:
    """The crystal in the usual cell of its structure, where it has a name."""
    named = _lattice(crystal)
    return crystal if named is None else named.build()


def _symmetry(crystal: System) -> bool:
    """Whether the symmetry of the places is that of the atoms: not where their
    magnetic moments differ, which it does not see."""
    if "magmoms" not in crystal.table.columns:
        return True
    moments = crystal["magmoms"]
    return bool((moments == moments[:1]).all())


def _one_element(crystal: System) -> bool:
    return crystal.table["element"].n_unique() == 1


# -- the checks


def _phase_order(calculator, crystal, *, phases, max_force, max_steps):
    if phases is None:
        named = _lattice(crystal)
        if named is None:
            return {}
        others = _FOURFOLD if named.kind == "diamond" else _CLOSE_PACKED
        phases = {
            name: named.build(kind=kind)
            for name, kind in others.items()
            if kind != named.kind
        }
    own = _composition(crystal)
    energy = calculator.compute(crystal, ("energy",)).energy / len(crystal)
    found = {}
    for name, phase in phases.items():
        if _composition(phase) != own:
            raise InvalidParameter(
                f"the phase {name} has another composition than the crystal"
            )
        end = _relaxed(phase, calculator, "full", max_force, max_steps)
        found[name] = Quantity(
            1e3 * (end.info["energy"] / len(end) - energy), became=_became(phase, end)
        )
    return found


def _composition(system: System) -> dict[str, float]:
    counts = system.table["element"].cast(pl.String).value_counts()
    return {e: round(n / len(system), 9) for e, n in sorted(counts.rows())}


def phase_order(
    phases: Mapping[str, System] | None = None,
    *,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The energies of other structures above that of the crystal, all relaxed, in
    meV per atom. One on the other side of the crystal than with the reference fails
    whatever its error, beyond 1 meV per atom. No tolerance unless the
    ``Validation`` is given one.

    Parameters
    ----------
    phases : dict of str to System, optional
        The other structures by name, of the composition of the crystal. Default
        None: for an element in fcc, bcc or hcp, the other two; in diamond,
        hexagonal diamond, β-tin and simple cubic.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``phase_order``, whose numbers have the names of the structures.
    """
    options = {
        "phases": None if phases is None else dict(phases),
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check(
        "phase_order", _phase_order, "meV/atom", None, sign=1.0, options=options
    )


def _equation_of_state(calculator, crystal, *, range, points, max_force, max_steps):
    volumes = np.linspace(1 - range, 1 + range, points)
    if _near(volumes):  # one mesh of k-points for the energies of the fit
        calculator = for_small_strains(calculator, crystal)
    energies = [
        _relaxed(_scaled(crystal, v), calculator, None, max_force, max_steps).info[
            "energy"
        ]
        for v in volumes
    ]
    n = len(crystal)
    fit = fit_eos(volumes * crystal.box.volume / n, np.array(energies) / n)
    return {"volume": fit.v0, "bulk_modulus": fit.b0}


def equation_of_state(
    *,
    range: float = 0.06,
    points: int = 7,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The volume per atom in Å³ and the bulk modulus in GPa, from the energies of
    the crystal at volumes about its own.

    Parameters
    ----------
    range : float64, optional
        The farthest volume from that of the crystal, as a fraction of it. Default
        0.06.
    points : int32, optional
        The number of volumes, five or more. Default 7.
    max_force : float64, optional
        Convergence of the positions in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``equation_of_state``, with ``volume`` and ``bulk_modulus``.
    """
    options = {
        "range": range,
        "points": points,
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check(
        "equation_of_state",
        _equation_of_state,
        {"volume": "Å³/atom", "bulk_modulus": "GPa"},
        {"volume": 0.0, "bulk_modulus": 5.0},
        {"volume": 0.01, "bulk_modulus": 0.10},
        options=options,
    )


def _compression(calculator, crystal, *, volumes, max_force, max_steps):
    found = {}
    for v in volumes:
        end = _relaxed(_scaled(crystal, v), calculator, None, max_force, max_steps)
        virial = calculator.compute(end, ("virial",)).virial
        pressure = np.trace(virial) / (3 * end.box.volume) * units.EV_PER_A3_TO_GPA
        found[f"{100 * v:g} %"] = pressure
    return found


def compression(
    volumes: Sequence[float] = (0.9, 0.8, 0.7, 0.6),
    *,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The pressure of the crystal compressed at rest, in GPa.

    Parameters
    ----------
    volumes : sequence of float64, optional
        The volumes as fractions of that of the crystal. Default 0.9, 0.8, 0.7 and
        0.6.
    max_force : float64, optional
        Convergence of the positions in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``compression``, whose numbers have names such as "80 %".
    """
    options = {
        "volumes": [float(v) for v in volumes],
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check("compression", _compression, "GPa", 1.0, 0.05, options=options)


def _elastic(calculator, crystal, *, strain, average, max_force, max_steps):
    named = _lattice(crystal)
    constants = elastic_constants(
        crystal if named is None else named.build(),
        calculator,
        strain=strain,
        max_force=max_force,
        max_steps=max_steps,
        symmetry=_symmetry(crystal),
    ).constants
    # energy goes down under some small strain: not a crystal at rest, or a reference
    # that is not converged
    lowest = np.linalg.eigvalsh(0.5 * (constants + constants.T))[0]
    became = "unstable under a small strain" if lowest < 0 else None
    if named is None and average:
        c = constants
        found = {
            "C11": (c[0, 0] + c[1, 1] + c[2, 2]) / 3,
            "C12": (c[0, 1] + c[0, 2] + c[1, 2]) / 3,
            "C44": (c[3, 3] + c[4, 4] + c[5, 5]) / 3,
        }
    else:
        if named is None:
            pairs = [(i, j) for i in range(6) for j in range(i, 6)]
        elif named.kind == "hcp":
            pairs = [(0, 0), (0, 1), (0, 2), (2, 2), (3, 3)]
        else:
            pairs = [(0, 0), (0, 1), (3, 3)]
        found = {f"C{i + 1}{j + 1}": constants[i, j] for i, j in pairs}
    return {name: Quantity(value, became=became) for name, value in found.items()}


def elastic(
    *,
    strain: float = 0.005,
    average: bool = False,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The elastic constants in GPa: the independent ones of a cubic or hcp element
    along the axes of its cell, all 21 of another crystal as it is turned.

    Parameters
    ----------
    strain : float64, optional
        The strains applied. Default 0.005.
    average : bool, optional
        For a cell that stands for a random cubic alloy, its box along the axes of the
        cubes: C11, C12 and C44 averaged over the three axes, instead of all 21.
        Default False.
    max_force : float64, optional
        Convergence of the positions in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``elastic``, whose numbers are ``C11``, ``C12`` and so on.
    """
    options = {
        "strain": strain,
        "average": average,
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check("elastic", _elastic, "GPa", 5.0, 0.10, options=options)


def _large(cell: System, length: float) -> System:
    """The cell repeated to a thickness in every direction."""
    return replicate(cell, np.ceil(length / _thickness(cell) - 1e-6).astype(int))


def _vacancies_of_alloy(calculator, big, *, sites, max_force, max_steps):
    """The energy to take an atom out of an alloy and put it back into one of the mean
    composition: over all elements by their shares, energies that a calculator
    counts for each atom of an element cancel."""
    elements = big.table["element"].cast(pl.String).to_numpy()
    kinds, counts = np.unique(elements, return_counts=True)
    rng = np.random.default_rng(1)
    share = counts / len(big)
    of_kind = np.maximum(1, np.round(share * sites)).astype(int)
    start = _relaxed(big, calculator, None, max_force, max_steps)
    per_atom = start.info["energy"] / len(big)
    mean = spread = 0.0
    became = None
    for kind, part, count in zip(kinds, share, of_kind):
        found = []
        places = np.flatnonzero(elements == kind)
        for site in rng.choice(places, min(count, len(places)), replace=False):
            cell = add_vacancies(start, atoms=[int(site)])
            end = _relaxed(cell, calculator, None, max_force, max_steps)
            found.append(end.info["energy"] - start.info["energy"] + per_atom)
            became = became or _moved(cell, end)
        mean += part * np.mean(found)
        spread += part * np.var(found)
    return {
        "mean": Quantity(float(mean), became=became),
        "scatter": Quantity(float(np.sqrt(spread)), became=became),
    }


def _vacancy_in_diamond(calculator, big, max_force, max_steps) -> Quantity:
    """The lower of two: the neighbors as they are, on which no force acts by
    symmetry, and drawn together in two pairs, as they are in silicon."""
    perfect = _relaxed(big, calculator, None, max_force, max_steps)
    holed = add_vacancies(perfect, atoms=[0])
    step = holed.box.to_fractional(holed["positions"])
    step -= holed.box.to_fractional(perfect["positions"][:1])
    step = (step - np.round(step)) @ holed.box.matrix
    a, b, c, d = np.argsort(np.linalg.norm(step, axis=1))[:4]
    paired = holed["positions"].copy()
    for i, j in ((a, b), (c, d)):
        paired[i] += 0.1 * (step[j] - step[i])
        paired[j] -= 0.1 * (step[j] - step[i])
    ends = [
        _relaxed(start, calculator, None, max_force, max_steps)
        for start in (holed, holed.with_columns(positions=paired))
    ]
    end = min(ends, key=lambda end: end.info["energy"])
    energy = end.info["energy"] - len(end) / len(big) * perfect.info["energy"]
    return Quantity(energy, became=_moved(holed, end, far=0.4))


def _vacancy(calculator, crystal, *, length, sites, max_force, max_steps):
    if not _one_element(crystal):
        if sites is None:
            return {}
        return _vacancies_of_alloy(
            calculator,
            _large(crystal, length),
            sites=sites,
            max_force=max_force,
            max_steps=max_steps,
        )
    cell = _cell(crystal)
    big = _large(cell, length)
    named = _lattice(crystal)
    if named is not None and named.kind == "diamond":
        return {"vacancy": _vacancy_in_diamond(calculator, big, max_force, max_steps)}
    kinds = [0]
    if not _alike(cell):
        kinds = list(range(len(cell)))
    elif len(cell) <= 2000:
        kinds = np.unique(SpaceGroup(tolerance=_NEAR).compute(cell).equivalent).tolist()
    found = {}
    for site in kinds:
        result = vacancy_formation_energy(
            big, calculator, atom=site, max_force=max_force, max_steps=max_steps
        )
        name = "vacancy" if len(kinds) == 1 else f"atom {site}"
        found[name] = Quantity(
            result.energy,
            became=_moved(add_vacancies(big, atoms=[site]), result.system),
        )
    return found


def vacancy(
    *,
    length: float = 8.5,
    sites: int | None = None,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The energy to form a vacancy in an element, in eV, for each kind of site; with
    ``sites`` also in an alloy.

    Parameters
    ----------
    length : float64, optional
        The least thickness of the supercell in Å in every direction. Default 8.5,
        which gives 107 atoms in fcc aluminium and 53 in bcc tungsten.
    sites : int32, optional
        For a cell that stands for a random alloy, about how many vacancies to make,
        shared by the elements. The numbers are then ``mean``, over the elements by
        their shares, and ``scatter``, the standard deviation from site to site
        within an element. Default None: no vacancies in crystals of several
        elements.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``vacancy``; with more than one kind of site its numbers are
        named after an atom of each, such as "atom 0".
    """
    options = {
        "length": length,
        "sites": sites,
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check("vacancy", _vacancy, "eV", 0.1, options=options)


def _vacancy_migration(calculator, crystal, *, length, images, max_force, max_steps):
    named = _lattice(crystal)
    if named is None or named.kind == "diamond":
        return {}  # in diamond the ends of the path have several shapes
    big = _large(named.build(), length)
    step = big.box.to_fractional(big["positions"])
    step = (step - step[0] + 0.5) % 1.0 - 0.5
    step = step @ big.box.matrix
    far = np.linalg.norm(step, axis=1)
    if named.kind == "hcp":
        flat = np.abs(step[:, 2]) < 0.1 * named.c
        kinds = {"in the basal plane": flat, "between planes": ~flat}
    else:
        kinds = {"vacancy_migration": np.full(len(big), True)}
    found = {}
    for name, kind in kinds.items():
        atom = int(np.argmin(np.where(kind & (far > 0.1), far, np.inf)))
        moved = big["positions"].copy()
        moved[atom] = big["positions"][0]
        ends = [
            _relaxed(
                add_vacancies(s, atoms=[0]), calculator, None, max_force, max_steps
            )
            for s in (big, big.with_columns(positions=moved))
        ]
        path = neb(
            *ends, calculator, images=images, max_force=max_force, max_steps=max_steps
        )
        if not path.converged:
            raise CalculationFailed(
                f"the path did not converge in {path.steps} steps (largest force "
                f"{path.max_force:.3g} eV/Å)"
            )
        found[name] = path.barrier
    return found


def vacancy_migration(
    *,
    length: float = 8.5,
    images: int = 5,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The barrier in eV for a neighbor to jump into a vacancy of an element in fcc,
    bcc or hcp, by the nudged elastic band.

    Parameters
    ----------
    length : float64, optional
        The least thickness of the supercell in Å in every direction. Default 8.5.
    images : int32, optional
        The images between the two ends; odd, as the saddle is in the middle.
        Default 5.
    max_force : float64, optional
        Convergence of the path in eV/Å. Default None: that of the ``Validation``.
    max_steps : int32, optional
        Largest number of steps. Default None: that of the ``Validation``.

    Returns
    -------
    Check
        The check ``vacancy_migration``; of hcp with ``in the basal plane`` and
        ``between planes``.
    """
    options = {
        "length": length,
        "images": images,
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check("vacancy_migration", _vacancy_migration, "eV", 0.1, options=options)


def _interstitial(calculator, crystal, *, length, max_force, max_steps):
    named = _lattice(crystal)
    if named is None:
        return {}
    a = named.a
    big = _large(named.build(), length)
    origin = big["positions"][0]
    sites: dict[str, dict[str, Any]]
    if named.kind == "fcc":
        sites = {
            "<100> dumbbell": {"dumbbell": (1, 0, 0)},
            "octahedral": {"position": origin + (0.5 * a, 0.0, 0.0)},
        }
    elif named.kind == "bcc":
        sites = {
            "<110> dumbbell": {"dumbbell": (1, 1, 0)},
            "<111> dumbbell": {"dumbbell": (1, 1, 1)},
        }
    elif named.kind == "diamond":
        sites = {
            "<110> split": {"dumbbell": (1, 1, 0)},
            "tetrahedral": {"position": origin + 0.5 * a},
            "hexagonal": {"position": origin + 0.625 * a},
        }
    else:
        # the hole of the basal plane that has no atom above or below
        holes = [origin + (0.0, s * a / math.sqrt(3), 0.0) for s in (1, -1)]
        above = np.array([0.0, 0.0, 0.25 * named.c])
        hole = max(holes, key=lambda h: _room(big, h + above))
        sites = {
            "octahedral": {"position": hole + above},
            "basal octahedral": {"position": hole},
        }
    found = {}
    for name, site in sites.items():
        result = interstitial_formation_energy(
            big, calculator, **site, max_force=max_force, max_steps=max_steps
        )
        # those of the interstitial: its neighbors give way far without a change of
        # the site, up to 0.3 of their distance
        own = [0, -1] if "dumbbell" in site else [-1]
        # the pair of diamond leaves its place for the open channel beside it
        split = named.kind == "diamond" and "dumbbell" in site
        far = 0.17 * a / _closest(result.initial) if split else 0.2
        became = _moved(result.initial, result.system, atoms=own, far=far)
        found[name] = Quantity(result.energy, became=became)
    return found


def _room(system: System, point: np.ndarray) -> float:
    """The distance of a point from the nearest atom."""
    step = system.box.to_fractional(system["positions"] - point + system.box.origin)
    step -= np.round(step)
    return float(np.linalg.norm(step @ system.box.matrix, axis=1).min())


def interstitial(
    *,
    length: float = 8.5,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The energies to form interstitials of an element, in eV: the <100> dumbbell
    and the octahedral site of fcc, the <110> and <111> dumbbells of bcc, the
    octahedral site of hcp and that in its basal plane. With a DFT it is the
    longest check.

    Parameters
    ----------
    length : float64, optional
        The least thickness of the supercell in Å in every direction. Default 8.5,
        which gives 109 atoms in fcc aluminium.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``interstitial``, whose numbers have the names of the sites.
    """
    options = {"length": length, "max_force": max_force, "max_steps": max_steps}
    return Check("interstitial", _interstitial, "eV", 0.2, 0.05, options=options)


def _layers(cell: System, axis: int, thickness: float) -> tuple[System, np.ndarray]:
    """The cell repeated along an axis to a thickness, the faces of its box in the
    middle of the widest gap between two planes of atoms; and the heights of the
    planes, as fractions of the box."""
    fractional = cell.box.to_fractional(cell["positions"])
    height = np.sort(fractional[:, axis] % 1.0)
    gaps = np.diff(np.append(height, height[0] + 1.0))
    k = int(np.argmax(gaps))
    fractional[:, axis] = (
        fractional[:, axis] - (height[k] + 0.5 * gaps[k]) + 1e-9
    ) % 1.0 - 1e-9
    repeat = [1, 1, 1]
    repeat[axis] = math.ceil(thickness / _thickness(cell)[axis] - 1e-6)
    slab = replicate(
        cell.with_columns(positions=cell.box.to_cartesian(fractional)), repeat
    )
    planes = np.unique(np.round(slab.box.to_fractional(slab["positions"])[:, axis], 6))
    return slab, planes


def _surface(calculator, crystal, *, thickness, vacuum, max_force, max_steps):
    named = _lattice(crystal)
    if named is not None and named.kind in _SURFACES:
        cells = {
            name: (named.build(directions), 2)
            for name, directions in _SURFACES[named.kind].items()
        }
    else:
        cells = {f"across {'abc'[k]}": (crystal, k) for k in range(3)}
    found = {}
    for name, (cell, axis) in cells.items():
        slab, _ = _layers(cell, axis, thickness)
        result = surface_energy(
            slab,
            calculator,
            axis=axis,
            vacuum=vacuum,
            max_force=max_force,
            max_steps=max_steps,
        )
        start = slab.with_box(result.system.box)
        found[name] = Quantity(result.energy, became=_moved(start, result.system))
    return found


def surface(
    *,
    thickness: float = 12.0,
    vacuum: float = 15.0,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The energies of surfaces in J/m²: (100), (110) and (111) of an element in fcc
    or bcc, (0001) and (10-10) in hcp, and those across the three box vectors of
    any other crystal.

    Parameters
    ----------
    thickness : float64, optional
        The least thickness of the slabs in Å. Default 12.
    vacuum : float64, optional
        The vacuum between a slab and its image in Å. Default 15.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``surface``, whose numbers have the names of the planes, or
        "across a", "across b" and "across c".
    """
    options = {
        "thickness": thickness,
        "vacuum": vacuum,
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check("surface", _surface, "J/m²", 0.0, 0.10, options=options)


def _stacking_fault(calculator, crystal, *, points, thickness, max_force, max_steps):
    named = _lattice(crystal)
    if named is None or named.kind not in ("fcc", "bcc", "hcp"):
        return {}
    a = named.a
    if named.kind == "fcc":
        cell = named.build(_SURFACES["fcc"]["(111)"])
        vectors = [(s * a / math.sqrt(6), 0.0, 0.0) for s in (1, -1)]
    elif named.kind == "hcp":
        cell = named.build()
        vectors = [(0.0, s * a / math.sqrt(3), 0.0) for s in (1, -1)]
    else:
        cell = named.build([(1, -1, 1), (1, -1, -2), (1, 1, 0)])
        vectors = [(0.25 * math.sqrt(3) * a, 0.0, 0.0)]
    slab, planes = _layers(cell, 2, thickness)
    cut = len(planes) // 2
    height = 0.5 * (planes[cut - 1] + planes[cut])
    # of the two ways to slip, that which does not put atom over atom
    vector = max(vectors, key=lambda v: _closest(slip(slab, v, height=height)))
    energy = (
        1e3
        * stacking_fault_energy(
            slab,
            calculator,
            vector,
            points=points,
            height=height,
            max_force=max_force,
            max_steps=max_steps,
        ).energy
    )
    found = {"unstable": energy.max()}
    if named.kind != "bcc":
        found["intrinsic"] = energy[-1]
    return found


def stacking_fault(
    *,
    points: int = 6,
    thickness: float = 14.0,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The energies of faults of an element in mJ/m², its atoms relaxed along the
    normal: the largest on the way to the intrinsic fault, ``unstable``, and that
    fault, ``intrinsic``, on (111) of fcc and the basal plane of hcp; in bcc the
    largest on the way of half a Burgers vector along <111> on {110}.

    Parameters
    ----------
    points : int32, optional
        The number of slips from none to the whole one; ``unstable`` is the largest
        energy of these points. Default 6.
    thickness : float64, optional
        The least distance of a fault and its image in Å. Default 14.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``stacking_fault``.
    """
    options = {
        "points": points,
        "thickness": thickness,
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check(
        "stacking_fault", _stacking_fault, "mJ/m²", 15.0, 0.15, options=options
    )


def _phonons(calculator, crystal, *, length, displacement):
    named = _lattice(crystal)
    if named is not None:
        cell = primitive_cell(named.build())
    elif _symmetry(crystal):
        cell = primitive_cell(crystal, tolerance=1e-3)
    else:
        cell = crystal
    # even, so that the points at the faces of the zone are waves of the supercell
    repeat = 2 * np.ceil(length / _thickness(cell) / 2 - 1e-6).astype(int)
    found = _phonons_of(
        cell,
        calculator,
        supercell=repeat,
        displacement=displacement,
        symmetry=_symmetry(crystal),
    )
    waves = np.indices(repeat).reshape(3, -1).T / repeat
    lowest = float(found.frequencies(waves[1:]).min())
    unstable = "unstable (an imaginary frequency)" if lowest < _UNSTABLE else None
    numbers: dict[str, Any] = {"lowest": Quantity(lowest, became=unstable)}
    if named is None or named.kind not in _POINTS:
        numbers["highest"] = float(found.frequencies(waves).max())
        return numbers
    unit = np.full(3, 1.0 / named.a)
    if named.kind == "hcp":
        unit = np.array([1 / named.a, 1 / (math.sqrt(3) * named.a), 1 / named.c])
    for name, point in _POINTS[named.kind].items():
        q = cell.box.matrix @ (np.array(point) * unit)
        frequencies = found.frequencies(q)
        if name == "Γ":
            frequencies = np.sort(frequencies)[-3:]  # the acoustic ones are 0
        numbers[f"{name} lowest"] = float(frequencies.min())
        numbers[f"{name} highest"] = float(frequencies.max())
    return numbers


def phonons(*, length: float = 8.0, displacement: float = 0.01) -> Check:
    """Phonon frequencies in THz: the lowest and the highest at points of the zone,
    X and L of fcc, H and N of bcc, M, A and Γ (its optical modes) of hcp, and the
    lowest of all waves of the supercell; the lowest and the highest of all for
    other crystals. A crystal with an imaginary frequency, negative here, counts as
    unstable.

    Parameters
    ----------
    length : float64, optional
        The least thickness of the supercell in Å in every direction. Default 8.
    displacement : float64, optional
        The displacement of the atoms in Å. Default 0.01.

    Returns
    -------
    Check
        The check ``phonons``, whose numbers have names such as "X highest".
    """
    options = {"length": length, "displacement": displacement}
    return Check("phonons", _phonons, "THz", 0.2, 0.05, options=options)


class _Phase:
    """A crystal or its liquid at a temperature and a pressure, in molecular dynamics
    with a calculator."""

    __BLOCKS = 10

    def __init__(self, calculator, crystal, *, length, timestep, seed):
        self.__temperature = crystal.info["temperature"]
        self.__pressure = crystal.info["pressure"]
        self.__liquid = crystal.info["phase"] == "liquid"
        self.__crystal = crystal
        named = _lattice(crystal)
        cell = crystal if named is None else named.build()
        repeat = np.ceil(length / _thickness(cell) - 1e-6).astype(int)
        self.cell = replicate(cell, repeat)
        # the shape of a cubic crystal and of a liquid does not change
        cubic = self.__liquid or (named is not None and named.kind != "hcp")
        self.__barostat = "iso" if cubic else "aniso"
        self.__calculator, self.__timestep, self.__seed = calculator, timestep, seed

    def steps(self, time: float) -> int:
        """The steps of a time in ps."""
        return max(1, round(time / self.__timestep))

    def open(self, system: System) -> MolecularDynamics:
        return MolecularDynamics(system, self.__calculator, timestep=self.__timestep)

    def npt(
        self, md: MolecularDynamics, time: float, start=None, end=None, **options
    ) -> None:
        """A run from one temperature and pressure to another, those of the state if
        none are given."""
        state = (self.__temperature, self.__pressure)
        md.run(
            self.steps(time),
            ensemble="npt",
            temperature=((start or state)[0], (end or state)[0]),
            pressure=((start or state)[1], (end or state)[1]),
            barostat=self.__barostat,
            barostat_damping=0.5,
            **options,
        )

    def reached(self, md: MolecularDynamics) -> None:
        """Brings the atoms to the state: the crystal from 300 K and no pressure,
        the liquid melted at twice the temperature."""
        t = self.__temperature
        if self.__liquid:
            hot = (2 * t, self.__pressure)
            md.velocities(4 * t, seed=self.__seed)
            self.npt(md, 5.0, hot, hot)
            self.npt(md, 5.0, hot)
            self.npt(md, 5.0)
            return
        begin = min(300.0, t)
        # half of the heat goes into the potential energy
        md.velocities(2 * begin, seed=self.__seed)
        self.npt(md, 5.0, (begin, 0.0))
        self.npt(md, 5.0)

    def mean(self, values: np.ndarray) -> tuple[float, float]:
        """The mean of correlated values and its standard error, from blocks: few and
        long ones, as in a small cell even the temperature differs from one ps to the
        next."""
        blocks = np.array([b.mean() for b in np.array_split(values, 5)])
        return float(values.mean()), float(blocks.std(ddof=1) / 5**0.5)

    def drift(self, times: np.ndarray, energies: np.ndarray) -> tuple[float, float]:
        """The slope of an energy and its error, from the means of blocks."""
        t = np.array([b.mean() for b in np.array_split(times, self.__BLOCKS)])
        e = np.array([b.mean() for b in np.array_split(energies, self.__BLOCKS)])
        t = t - t.mean()
        slope = (t @ e) / (t @ t)
        rest = e - e.mean() - slope * t
        error = np.sqrt((rest @ rest) / (self.__BLOCKS - 2) / (t @ t))
        return float(slope), float(error)

    def became(self, frames: Sequence[System]) -> str | None:
        """What to say where the crystal did not stay, or the liquid is none: from the
        mean places of the atoms, which heat does not blur."""
        box = self.cell.box
        sites = box.to_fractional(self.cell["positions"])
        step = np.array([f.box.to_fractional(f["positions"]) - sites for f in frames])
        step -= np.round(step)
        step -= step.mean(axis=1, keepdims=True)
        # relative to the first frame, as an atom may be half a box from its site
        way = step - step[0]
        way -= np.round(way)
        near = _closest(self.cell)
        mean = np.linalg.norm((step[0] + way.mean(axis=0)) @ box.matrix, axis=1)
        if self.__liquid:
            if np.median(mean) <= 0.25 * near:
                return "a crystal (the atoms are at its sites)"
            path = np.linalg.norm(way[-1] @ box.matrix, axis=1)
            if np.median(path) <= 0.25 * near:
                return "a solid (most atoms stay at their places)"
            return None
        if mean.max() <= 0.25 * near:
            return None
        if np.median(mean) <= 0.25 * near:
            return f"rearranged (an atom moved {mean.max():.2f} Å)"
        return "another structure or a liquid (most atoms left their sites)"


def _dynamics(calculator, crystal, *, time, length, timestep, seed):
    phase = _Phase(calculator, crystal, length=length, timestep=timestep, seed=seed)
    n = len(phase.cell)
    with phase.open(phase.cell) as md:
        phase.reached(md)
        begun, kept = md.step, len(md.frames)
        every = max(1, phase.steps(time) // 50)
        phase.npt(md, time, thermo=10, save_every=every)
        thermo = md.thermo.filter(pl.col("step") > begun)
        volume = phase.mean(thermo["volume"].to_numpy() / n)
        became = phase.became(md.frames[kept:])
        begun = md.step
        md.run(phase.steps(10.0), ensemble="nve", thermo=10)
        thermo = md.thermo.filter(pl.col("step") > begun)
    slope = phase.drift(
        thermo["step"].to_numpy() * timestep,
        1e3 * thermo["total_energy"].to_numpy() / n,
    )
    return {
        "volume": Quantity(*volume, became=became),
        "drift": Quantity(10 * slope[0], 10 * slope[1]),
    }


def dynamics(
    *,
    time: float = 20.0,
    length: float = 12.0,
    timestep: float = 0.002,
    seed: int = 1,
    reference: str | None = None,
) -> Check:
    """Molecular dynamics at each state: whether it runs and the crystal stays, the
    mean volume per atom in Å³ at the temperature and the pressure, and the drift of
    the energy at constant energy, in meV per atom in 10 ps. The crystal is brought to the
    state from 300 K and no pressure in 5 ps, the liquid melted at twice the temperature.

    Parameters
    ----------
    time : float64, optional
        The time in ps over which the volume is averaged, after 10 ps or more to reach
        the state. Default 20.
    length : float64, optional
        The least thickness of the cell in Å in every direction. Default 12, which
        gives 108 atoms of fcc aluminium.
    timestep : float64, optional
        The time step in ps. Default 0.002.
    seed : int32, optional
        The seed of the velocities, the same for potential and reference. Default 1.
    reference : {"compute", None}, optional
        "compute" runs the same dynamics with the reference, for one that is a potential
        too. Default None: the volume is only compared with that of the user, and by
        ``frames`` with that of a DFT.

    Returns
    -------
    Check
        The check ``dynamics``, with ``volume`` and ``drift``.
    """
    options = {"time": time, "length": length, "timestep": timestep, "seed": seed}
    return Check(
        "dynamics",
        _dynamics,
        {"volume": "Å³/atom", "drift": "meV/atom"},
        {"volume": 0.0, "drift": 1.0},
        {"volume": 0.005},
        {"volume": reference, "drift": 0.0},
        options=options,
        states=True,
        level=2,
    )


def _frames(calculator, crystal, *, count, spacing, time, length, timestep, seed):
    phase = _Phase(calculator, crystal, length=length, timestep=timestep, seed=seed)
    temperature = crystal.info["temperature"]
    n = len(phase.cell)
    with phase.open(phase.cell) as md:
        phase.reached(md)
        begun, kept = md.step, len(md.frames)
        every = max(1, phase.steps(time) // 50)
        phase.npt(md, time, thermo=10, save_every=every)
        thermo = md.thermo.filter(pl.col("step") > begun)
        became = phase.became(md.frames[kept:])
        last = md.system
    if became is not None:
        raise CalculationFailed(f"at the state the structure became {became}")
    volume = float(thermo["volume"].mean())
    energy = float(thermo["total_energy"].mean())
    pressure = crystal.info["pressure"] / units.EV_PER_A3_TO_GPA

    def held(factor: float, time: float, **options) -> tuple[float, tuple[System, ...]]:
        """The mean pressure, and frames, at a volume near the mean one."""
        start = _scaled(last, factor * volume / last.box.volume)
        with phase.open(start) as md:
            md.run(phase.steps(2.0), ensemble="nvt", temperature=temperature)
            begun = md.step
            md.run(
                phase.steps(time),
                ensemble="nvt",
                temperature=temperature,
                thermo=10,
                **options,
            )
            thermo = md.thermo.filter(pl.col("step") > begun)
            return float(thermo["pressure"].mean()), md.frames

    larger, smaller = held(1.01, 8.0)[0], held(0.99, 8.0)[0]
    info = {
        "temperature": temperature,
        "pressure": crystal.info["pressure"],
        "volume": volume / n,
        "enthalpy": (energy + pressure * volume) / n,
        "bulk_modulus": (smaller - larger) / 0.02,
    }
    found = held(1.0, count * spacing, save_every=phase.steps(spacing))[1]
    return [f.with_info(**info) for f in found[-count:]]


def frames(
    *,
    count: int = 10,
    spacing: float = 1.0,
    time: float = 20.0,
    length: float = 8.5,
    timestep: float = 0.002,
    seed: int = 1,
) -> Check:
    """Frames of the potential's own dynamics at each state, which the calculator of the
    labels computes: the error of the forces in percent of their size, that of the
    energies less their mean in meV per atom, and to first order the volume per atom in Å³
    that the reference would have. With a state of the crystal and one of the liquid at the
    same temperature and pressure, also ``melting_shift``, the melting point of the
    potential less that of the reference in K.

    Parameters
    ----------
    count : int32, optional
        The number of frames of each state. Default 10.
    spacing : float64, optional
        The time in ps from one to the next. Default 1.
    time : float64, optional
        The time in ps over which the volume of the potential is averaged before.
        Default 20.
    length : float64, optional
        The least thickness of the cell in Å in every direction. Default 8.5, which
        gives 108 atoms of fcc aluminium.
    timestep : float64, optional
        The time step in ps. Default 0.002.
    seed : int32, optional
        The seed of the velocities. Default 1.

    Returns
    -------
    Check
        The check ``frames``.
    """
    options = {
        "count": count,
        "spacing": spacing,
        "time": time,
        "length": length,
        "timestep": timestep,
        "seed": seed,
    }
    return Check(
        "frames",
        _frames,
        {
            "forces": "%",
            "energy": "meV/atom",
            "volume": "Å³/atom",
            "melting_shift": "K",
        },
        {"forces": 15.0, "volume": 0.0, "melting_shift": 50.0},
        {"volume": 0.005},
        "frames",
        options=options,
        states=True,
        level=2,
    )


# -- of alloys


# the columns of the places of the atoms, which stay when two trade places
_OF_PLACES = ("positions", "id", "image", "movable")


def _swap(calculator, crystal, *, pairs, length, max_force, max_steps):
    if _one_element(crystal):
        return {}
    big = _large(crystal, length)
    elements = big.table["element"].cast(pl.String).to_numpy()
    # the neighbors of close-packed and bcc lattices at this volume, half way to the
    # next ones, so that small shifts of the atoms do not change the pairs
    reach = 1.25 * (math.sqrt(2) * big.box.volume / len(big)) ** (1 / 3)
    pairs_of = NeighborList.build(big, reach)
    # one of each two atoms of the crystal, whichever of their images are neighbors
    n = len(crystal)
    near: dict[tuple[int, int], tuple[int, int]] = {}
    for i, j in np.column_stack([pairs_of.i, pairs_of.j])[pairs_of.i < n].tolist():
        if elements[i] != elements[j]:
            near.setdefault((min(i, j % n), max(i, j % n)), (i, j))
    names = sorted(near)
    if not names:
        return {}
    chosen = np.random.default_rng(1).permutation(len(names))[:pairs]
    start = _relaxed(big, calculator, None, max_force, max_steps)
    found = {}
    for a, b in (names[k] for k in np.sort(chosen)):
        i, j = near[a, b]
        order = np.arange(len(big))
        order[[i, j]] = j, i
        # all that belongs to the atoms goes with them, as their moments
        moving = [c for c in start.table.columns if c not in _OF_PLACES]
        traded = start.with_table(
            start.table.with_columns(start.table.select(moving)[order].get_columns())
        )
        end = _relaxed(traded, calculator, None, max_force, max_steps)
        found[f"{elements[a]} {a}, {elements[b]} {b}"] = Quantity(
            end.info["energy"] - start.info["energy"], became=_moved(traded, end)
        )
    return found


def swap(
    *,
    pairs: int = 20,
    length: float = 8.5,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The change of the energy in eV when two unlike neighbors of an alloy trade
    places, on which its short-range order depends.

    Parameters
    ----------
    pairs : int32, optional
        The number of pairs, drawn at random, the same for every calculator; fewer
        where the crystal has fewer. Default 20.
    length : float64, optional
        The least thickness of the cell in Å in every direction. Default 8.5.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``swap``, whose numbers are named after the atoms, such as
        "Al 3, Cu 17".
    """
    options = {
        "pairs": pairs,
        "length": length,
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check("swap", _swap, "eV", 0.05, options=options)


def _formation(calculator, crystal, *, elements, max_force, max_steps):
    energy = calculator.compute(crystal, ("energy",)).energy / len(crystal)
    became = None
    for element, share in _composition(crystal).items():
        if element not in elements:
            raise InvalidParameter(
                f"formation needs a crystal of the element {element}"
            )
        own = elements[element]
        if _composition(own) != {element: 1.0}:
            raise InvalidParameter(f"the crystal of {element} holds other atoms")
        end = _relaxed(own, calculator, "full", max_force, max_steps)
        energy -= share * end.info["energy"] / len(end)
        if (changed := _became(own, end)) is not None:
            became = f"{element}: {changed}"
    return {"formation": Quantity(1e3 * energy, became=became)}


def formation(
    elements: Mapping[str, System],
    *,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The energy of a compound or an alloy less that of its elements, in meV per atom.
    Where the reference has it below and the potential above, or the other way round,
    it fails whatever its error, beyond 1 meV per atom. No tolerance unless the
    ``Validation`` is given one.

    Parameters
    ----------
    elements : dict of str to System
        The crystal of each element, such as ``{"Al": ..., "Cu": ...}``.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``formation``.
    """
    options = {
        "elements": dict(elements),
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check("formation", _formation, "meV/atom", None, sign=1.0, options=options)


# -- on demand


def _quasi_harmonic(
    calculator, crystal, *, temperatures, volumes, length, max_force, max_steps
):
    cell = primitive_cell(_cell(crystal), tolerance=1e-3)
    found = _quasi_harmonic_of(
        cell,
        calculator,
        temperatures,
        volumes=volumes,
        supercell=2 * np.ceil(length / _thickness(cell) / 2 - 1e-6).astype(int),
        max_force=max_force,
        max_stress=0.05,
        max_steps=max_steps,
    )
    numbers = {}
    for k, temperature in enumerate(temperatures):
        numbers[f"volume at {temperature:g} K"] = found.volume[k]
        numbers[f"expansion at {temperature:g} K"] = 1e6 * found.thermal_expansion[k]
    return numbers


def quasi_harmonic(
    temperatures: Sequence[float] = (300.0,),
    *,
    volumes: Sequence[float] | None = None,
    length: float = 8.0,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The volume per atom in Å³ and the volumetric expansion in 1e-6/K of the crystal
    at temperatures, from its phonons at several volumes.

    Parameters
    ----------
    temperatures : sequence of float64, optional
        The temperatures in K, positive. Default 300.
    volumes : sequence of float64, optional
        The volumes of the phonons as fractions of that of the crystal, five or more.
        Default None: 9 from 0.97 to 1.09.
    length : float64, optional
        The least thickness of the supercell in Å in every direction. Default 8.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``quasi_harmonic``, with numbers such as "volume at 300 K" and
        "expansion at 300 K".
    """
    temperatures = [float(t) for t in temperatures]
    options = {
        "temperatures": temperatures,
        "volumes": None if volumes is None else [float(v) for v in volumes],
        "length": length,
        "max_force": max_force,
        "max_steps": max_steps,
    }
    volumes = {f"volume at {t:g} K": 0.005 for t in temperatures}
    expansions = {f"expansion at {t:g} K": 0.15 for t in temperatures}
    return Check(
        "quasi_harmonic",
        _quasi_harmonic,
        dict.fromkeys(volumes, "Å³/atom") | dict.fromkeys(expansions, "1e-6/K"),
        None,
        volumes | expansions,
        options=options,
    )


def _grain_boundary(
    calculator, crystal, *, boundaries, thickness, max_force, max_steps
):
    found = {}
    for name, given in boundaries.items():
        kind = GrainBoundary if "sigma" in given else TwinBoundary
        # lists where the numbers were read from a file
        given = {k: tuple(v) if isinstance(v, list) else v for k, v in given.items()}
        found[name] = grain_boundary_energy(
            _cell(crystal),
            kind(**given),
            calculator,
            thickness=thickness,
            max_force=max_force,
            max_steps=max_steps,
        ).energy
    return found


def grain_boundary(
    boundaries: Mapping[str, GrainBoundary | TwinBoundary],
    *,
    thickness: float = 15.0,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The energies in J/m² of grain boundaries, each the least that a search over the
    shifts of the grains finds. The search takes tens of relaxations of some hundred
    atoms: with a DFT it is long.

    Parameters
    ----------
    boundaries : dict of str to GrainBoundary or TwinBoundary
        The boundaries by name.
    thickness : float64, optional
        The least thickness of each grain in Å. Default 15.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å. Default None: that of the
        ``Validation``.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default None: that of the
        ``Validation``.

    Returns
    -------
    Check
        The check ``grain_boundary``, whose numbers have the names of the boundaries.
    """
    names = {
        GrainBoundary: ("axis", "sigma", "plane", "angle"),
        TwinBoundary: ("plane",),
    }
    for name, given in boundaries.items():
        if type(given) not in names:
            raise InvalidParameter(
                f"the boundary {name} must be a GrainBoundary or a TwinBoundary"
            )
    options = {
        "boundaries": {
            name: {k: getattr(given, k) for k in names[type(given)]}
            for name, given in boundaries.items()
        },
        "thickness": thickness,
        "max_force": max_force,
        "max_steps": max_steps,
    }
    return Check("grain_boundary", _grain_boundary, "J/m²", 0.0, 0.1, options=options)


def _hugoniot(calculator, crystal, *, pressures, time, length, timestep, seed):
    crystal = crystal.with_info(temperature=300.0, pressure=0.0, phase="crystal")
    phase = _Phase(calculator, crystal, length=length, timestep=timestep, seed=seed)
    n = len(phase.cell)
    with phase.open(phase.cell) as md:
        phase.reached(md)
        begun = md.step
        phase.npt(md, time, thermo=10)
        thermo = md.thermo.filter(pl.col("step") > begun)
        start = (
            float(thermo["total_energy"].mean()),
            float(thermo["volume"].mean()),
            0.0,
        )
        system = md.system
    found = {}
    for pressure in pressures:
        with phase.open(system) as md:
            for t in (10.0, time):  # the first to reach the state
                begun = md.step
                md.run(
                    phase.steps(t),
                    ensemble="nphug",
                    pressure=pressure,
                    barostat="iso",
                    hugoniot=start,
                    thermostat_damping=0.1,
                    barostat_damping=1.0,
                    thermo=10,
                )
            thermo = md.thermo.filter(pl.col("step") > begun)
        found[f"volume at {pressure:g} GPa"] = Quantity(
            *phase.mean(thermo["volume"].to_numpy() / n)
        )
        found[f"temperature at {pressure:g} GPa"] = Quantity(
            *phase.mean(thermo["temperature"].to_numpy())
        )
    return found


def hugoniot(
    pressures: Sequence[float],
    *,
    time: float = 20.0,
    length: float = 12.0,
    timestep: float = 0.001,
    seed: int = 1,
    reference: str | None = None,
) -> Check:
    """The volume per atom in Å³ and the temperature in K behind shocks into the crystal
    at 300 K, compressed alike along every axis, from molecular dynamics.

    Parameters
    ----------
    pressures : sequence of float64
        The pressures behind the shocks in GPa.
    time : float64, optional
        The time in ps of each average, after 10 ps to reach the state. Default 20.
    length : float64, optional
        The least thickness of the cell in Å in every direction. Default 12.
    timestep : float64, optional
        The time step in ps. Default 0.001.
    seed : int32, optional
        The seed of the velocities. Default 1.
    reference : {"compute", None}, optional
        "compute" runs the same with the reference. Default None: the numbers are
        compared with those of the user, such as of an experiment.

    Returns
    -------
    Check
        The check ``hugoniot``, with numbers such as "volume at 50 GPa" and
        "temperature at 50 GPa".
    """
    pressures = [float(p) for p in pressures]
    options = {
        "pressures": pressures,
        "time": time,
        "length": length,
        "timestep": timestep,
        "seed": seed,
    }
    volumes = {f"volume at {p:g} GPa": 0.01 for p in pressures}
    temperatures = {f"temperature at {p:g} GPa": 0.05 for p in pressures}
    return Check(
        "hugoniot",
        _hugoniot,
        dict.fromkeys(volumes, "Å³/atom") | dict.fromkeys(temperatures, "K"),
        None,
        volumes | temperatures,
        reference,
        options=options,
        level=2,
    )


def _melting_point(calculator, crystal, **options):
    found = _melting_point_of(_cell(crystal), calculator, **options)
    return Quantity(found.temperature, found.error)


def melting_point(
    temperature: float,
    *,
    pressure: float = 0.0,
    num_atoms: int = 16000,
    coexistence: float = 500.0,
    timestep: float = 0.002,
    seed: int = 1,
    reference: str | None = None,
) -> Check:
    """The melting point in K, by the coexistence of the crystal and its liquid. It takes
    long: with an EAM of 16000 atoms about an hour on a GPU.

    Parameters
    ----------
    temperature : float64
        A first guess in K.
    pressure : float64, optional
        The pressure in GPa. Default 0.
    num_atoms : int32, optional
        About how many atoms the box holds. Default 16000.
    coexistence : float64, optional
        The time in ps of each stretch of the two phases. Default 500.
    timestep : float64, optional
        The time step in ps. Default 0.002.
    seed : int32, optional
        The seed of the random numbers. Default 1.
    reference : {"compute", None}, optional
        "compute" runs the same with the reference. Default None: the number is
        compared with that of the user.

    Returns
    -------
    Check
        The check ``melting_point``.
    """
    options = {
        "temperature": temperature,
        "pressure": pressure,
        "num_atoms": num_atoms,
        "coexistence": coexistence,
        "timestep": timestep,
        "seed": seed,
    }
    return Check(
        "melting_point",
        _melting_point,
        "K",
        50.0,
        0.0,
        reference,
        options=options,
        level=2,
    )


def _approach(calculator, crystal, *, distances, length):
    big = _large(_cell(crystal), length)
    step = big.box.to_fractional(big["positions"])
    step = (step - step[0] + 0.5) % 1.0 - 0.5
    step = step @ big.box.matrix
    far = np.linalg.norm(step, axis=1)
    atom = int(np.argmin(np.where(far > 0.1, far, np.inf)))
    energies = []
    for share in (1.0, *distances):
        moved = big["positions"].copy()
        moved[0] = moved[0] + (1.0 - share) * step[atom]
        cell = big.with_columns(positions=moved)
        energies.append(calculator.compute(cell, ("energy",)).energy)
    rise = np.array(energies) - energies[0]
    found = {f"{100 * d:g} %": e for d, e in zip(distances, rise[1:])}
    # how far the energy falls anywhere on the way
    found["fall"] = float((np.maximum.accumulate(rise) - rise).max())
    return found


def approach(
    distances: Sequence[float] = (0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4),
    *,
    length: float = 8.5,
) -> Check:
    """The energy in eV to push an atom of the crystal at its nearest neighbor, the
    others held, as in the collisions of a cascade; and how far it falls on the way,
    which is to be nothing.

    Parameters
    ----------
    distances : sequence of float64, optional
        The distances of the two atoms as fractions of that in the crystal, below 1 and
        each shorter than the one before. Default from 0.9 to 0.4.
    length : float64, optional
        The least thickness of the cell in Å in every direction. Default 8.5.

    Returns
    -------
    Check
        The check ``approach``, with numbers such as "50 %", and ``fall``.
    """
    distances = [float(d) for d in distances]
    if not distances or not np.all(np.diff([1.0, *distances, 0.0]) < 0):
        raise InvalidParameter(
            f"distances must fall from below 1 and stay positive, not {distances}"
        )
    names = [f"{100 * d:g} %" for d in distances]
    return Check(
        "approach",
        _approach,
        "eV",
        dict.fromkeys(names, 0.2) | {"fall": 0.01},
        dict.fromkeys(names, 0.1),
        dict.fromkeys(names, "compute") | {"fall": 0.0},
        options={"distances": distances, "length": length},
    )


#: The checks of a metal, in their order.
METALS = (
    phase_order(),
    equation_of_state(),
    compression(),
    elastic(),
    vacancy(),
    interstitial(),
    surface(),
    stacking_fault(),
    phonons(),
    dynamics(),
    frames(),
)

#: The checks of an element in the diamond structure, or a compound semiconductor: its
#: defects are neutral, as a potential knows no charge.
SEMICONDUCTORS = (
    phase_order(),
    equation_of_state(),
    compression((0.95, 0.9, 0.85)),
    elastic(),
    vacancy(),
    interstitial(),
    phonons(),
    dynamics(),
    frames(),
)

#: The checks of a cell that stands for a random alloy, such as one of ``sqs_alloy``.
ALLOYS = (
    equation_of_state(),
    compression(),
    elastic(average=True),
    vacancy(sites=10),
    swap(),
    dynamics(),
    frames(),
)
