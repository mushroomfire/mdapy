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
from mdapy.build import add_vacancies, build_crystal, slip
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.fitting import fit_eos
from mdapy.neighbor import NeighborList
from mdapy.properties.defects import (
    interstitial_formation_energy,
    stacking_fault_energy,
    surface_energy,
    vacancy_formation_energy,
)
from mdapy.properties.elastic import elastic_constants
from mdapy.properties.phonons import phonons as _phonons_of
from mdapy.properties.phonons import primitive_cell
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.transform import replicate

__all__ = [
    "METALS",
    "Check",
    "Quantity",
    "compression",
    "dynamics",
    "elastic",
    "equation_of_state",
    "frames",
    "interstitial",
    "phase_order",
    "phonons",
    "stacking_fault",
    "surface",
    "vacancy",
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
    "hcp": {"Γ": (0, 0, 0), "M": (0, 1, 0), "A": (0, 0, 0.5)},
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
        another structure with the same volume per atom."""
        a, c = self.a, self.c
        if kind is not None:
            volume = self.volume
            per_cube = {"fcc": 4, "bcc": 2, "hcp": math.sqrt(2)}
            a, c = (per_cube[kind] * volume) ** (1 / 3), None
        element = str(self.atom.table["element"][0])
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
    found = minimize(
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
        if named is None or named.kind not in ("fcc", "bcc", "hcp"):
            return {}
        phases = {
            kind: named.build(kind=kind)
            for kind in ("fcc", "bcc", "hcp")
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
    whatever its error, beyond 1 meV per atom.

    Parameters
    ----------
    phases : dict of str to System, optional
        The other structures by name, of the composition of the crystal. Default
        None: for an element in fcc, bcc or hcp, the other two at its volume.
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
        "phase_order", _phase_order, "meV/atom", 5.0, sign=1.0, options=options
    )


def _equation_of_state(calculator, crystal, *, range, points, max_force, max_steps):
    volumes = np.linspace(1 - range, 1 + range, points)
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


def _elastic(calculator, crystal, *, strain, max_force, max_steps):
    named = _lattice(crystal)
    constants = elastic_constants(
        crystal if named is None else named.build(),
        calculator,
        strain=strain,
        max_force=max_force,
        max_steps=max_steps,
        symmetry=_symmetry(crystal),
    ).constants
    if named is None:
        pairs = [(i, j) for i in range(6) for j in range(i, 6)]
    elif named.kind == "hcp":
        pairs = [(0, 0), (0, 1), (0, 2), (2, 2), (3, 3)]
    else:
        pairs = [(0, 0), (0, 1), (3, 3)]
    return {f"C{i + 1}{j + 1}": constants[i, j] for i, j in pairs}


def elastic(
    *,
    strain: float = 0.005,
    max_force: float | None = None,
    max_steps: int | None = None,
) -> Check:
    """The elastic constants in GPa: the independent ones of a cubic or hcp element
    along the axes of its cell, all 21 of another crystal as it is turned.

    Parameters
    ----------
    strain : float64, optional
        The strains applied. Default 0.005.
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
    options = {"strain": strain, "max_force": max_force, "max_steps": max_steps}
    return Check("elastic", _elastic, "GPa", 5.0, 0.10, options=options)


def _vacancy(calculator, crystal, *, length, max_force, max_steps):
    if not _one_element(crystal):
        return {}
    cell = _cell(crystal)
    big = replicate(cell, np.ceil(length / _thickness(cell) - 1e-6).astype(int))
    sites = [0]
    if not _alike(cell):
        sites = list(range(len(cell)))
    elif len(cell) <= 2000:
        sites = np.unique(SpaceGroup(tolerance=_NEAR).compute(cell).equivalent).tolist()
    found = {}
    for site in sites:
        result = vacancy_formation_energy(
            big, calculator, atom=site, max_force=max_force, max_steps=max_steps
        )
        name = "vacancy" if len(sites) == 1 else f"atom {site}"
        found[name] = Quantity(
            result.energy,
            became=_moved(add_vacancies(big, atoms=[site]), result.system),
        )
    return found


def vacancy(
    *, length: float = 8.5, max_force: float | None = None, max_steps: int | None = None
) -> Check:
    """The energy to form a vacancy in an element, in eV, for each kind of site.

    Parameters
    ----------
    length : float64, optional
        The least thickness of the supercell in Å in every direction. Default 8.5,
        which gives 107 atoms in fcc aluminium and 53 in bcc tungsten.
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
    options = {"length": length, "max_force": max_force, "max_steps": max_steps}
    return Check("vacancy", _vacancy, "eV", 0.1, options=options)


def _interstitial(calculator, crystal, *, length, max_force, max_steps):
    named = _lattice(crystal)
    if named is None or named.kind not in ("fcc", "bcc", "hcp"):
        return {}
    cell, a = named.build(), named.a
    big = replicate(cell, np.ceil(length / _thickness(cell) - 1e-6).astype(int))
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
        became = _moved(result.initial, result.system, atoms=own, far=0.2)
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
