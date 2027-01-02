# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Molecular dynamics in MDAPY itself, with any calculator: velocity Verlet,
Nosé-Hoover chains, Langevin dynamics and the barostat of Martyna, Tobias and
Klein, for small systems.

The equations of motion and their splitting follow Martyna, Tobias and Klein,
J. Chem. Phys. 101, 4177 (1994), Shinoda, Shiga and Mikami, Phys. Rev. B 69,
134103 (2004) and Tuckerman et al., J. Phys. A 39, 5629 (2006), with the
choices of LAMMPS for its fix nvt, npt and nph (chains of three, one loop, the
masses of the thermostats and barostat), so that both give the same runs; the
Langevin steps follow Bussi and Parrinello, Phys. Rev. E 75, 056707 (2007).
The work runs in the frame of the LAMMPS box (a along x, b in the xy plane),
where the barostat acts on the lengths and tilts of the box."""

import itertools
import math
import secrets
from typing import Any, Callable, NamedTuple

import numpy as np
import polars as pl

from mdapy import _core, units
from mdapy.calculators import _gpu
from mdapy.calculators._base import (
    HEAT_FLUX_TERMS,
    MFORCES,
    WITHOUT_ENERGY,
    WITHOUT_VIRIAL,
    Calculator,
)
from mdapy.calculators._overlay import Overlay
from mdapy.calculators._springs import Springs
from mdapy.core.box import Box, _det
from mdapy.core.system import System
from mdapy.core.threads import get_num_threads
from mdapy.elements import atomic_masses
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList
from mdapy.simulation import _controls, _device, _electrons, _spins
from mdapy.simulation._log import _on_gpu

_KB = units.BOLTZMANN
_MVV2E = units.AMU_A2_PER_PS2_TO_EV
# the room between the atoms and a box grown to hold them, a fraction of its
# vector, as LAMMPS's boundary m leaves it (SMALL of Domain::reset_box)
_ROOM = 1.0e-4
_FTM2V = 1.0 / _MVV2E
_GPA_TO_EV_PER_A3 = units.GPA_TO_EV_PER_A3
_EV_PER_A3_TO_GPA = units.EV_PER_A3_TO_GPA
# the thermostats of a chain, on the atoms and on the barostat
_CHAIN = 3
# the skin of the neighbor list kept between steps, in Å
_SKIN = 1.0
# the columns the dynamics changes, or leaves out of date, but for the images the
# atoms came with, from which those of the dynamics go on
_MOVING = ("positions", "velocities", "forces", "atomic_energies",
           "atomic_virials")  # fmt: skip
# the components of a symmetric tensor in the order of LAMMPS: xx, yy, zz,
# yz, xz, xy
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


class _Barostat(NamedTuple):
    """What the barostat controls, as the fix of LAMMPS would: the
    components (xx, yy, zz, yz, xz, xy) it changes, how the diagonal ones
    are coupled ("xyz", "xy", "xz" or "none"), its style ("iso", "aniso" or
    "tri"), whether the target stress has a deviatoric part, and whether
    the tilts yz, xz and xy scale with the lengths of the box."""

    flags: np.ndarray
    couple: str
    style: str
    deviatoric: bool
    scale: np.ndarray


def _barostat(
    name: str,
    pbc: np.ndarray,
    swapped: bool,
    h: np.ndarray,
    deformed: np.ndarray | None = None,
) -> _Barostat:
    """The barostat of a name, for a box with these periodic directions in
    the frame of LAMMPS, as the fix of the LAMMPS dynamics sets it; with
    deformed, (3,) bool, the lengths a deformation changes, on the others
    alone, coupled for "iso", as fix npt y ... z ... couple yz; "x", "y"
    or "z" on that length alone."""
    flags = np.zeros(6, dtype=bool)
    if name in ("x", "y", "z"):  # along one axis, as fix npt z ...
        deformed = np.array([axis != name for axis in "xyz"])
    if deformed is not None:
        flags[:3] = ~deformed
        left = "".join("xyz"[k] for k in range(3) if flags[k])
        couple = left if name == "iso" and len(left) > 1 else "none"
        scale = np.array(
            [
                bool(flags[2] and pbc[2] and h[2, 1] != 0.0),
                bool(flags[2] and pbc[2] and h[2, 0] != 0.0),
                bool(flags[1] and pbc[1] and h[1, 0] != 0.0),
            ]
        )
        return _Barostat(flags, couple, "aniso", True, scale)
    # tilts that scale with the lengths: yz and xz with z, xy with y
    scale = np.array(
        [
            pbc[2] and h[2, 1] != 0.0,
            pbc[2] and h[2, 0] != 0.0,
            pbc[1] and h[1, 0] != 0.0,
        ]
    )
    original = pbc[[0, 2, 1]] if swapped else pbc
    sheet = bool(original[:2].all() and not original[2])
    # the second vector of the box is the z axis of LAMMPS when swapped
    other = 2 if swapped else 1
    if name == "xy" or (sheet and name == "iso"):
        flags[[0, other]] = True
        return _Barostat(flags, "xz" if swapped else "xy", "aniso", True, scale)
    if sheet:
        flags[[0, other]] = True
        if name == "tri":
            flags[4 if swapped else 5] = True
            scale[1 if swapped else 2] = False
        return _Barostat(
            flags, "none", "tri" if name == "tri" else "aniso", True, scale
        )
    if name == "tri":
        flags[:] = True
        return _Barostat(flags, "none", "tri", False, np.zeros(3, dtype=bool))
    flags[:3] = True
    return _Barostat(flags, "xyz" if name == "iso" else "none", name, False, scale)


# the time step of an atom that neither moves nor feels a force, as LAMMPS's
_BIG = 1.0e20


def _step_limit(
    v: np.ndarray, f: np.ndarray, masses: np.ndarray, distance: float
) -> float:
    """The largest time step in which no atom moves more than distance by
    its velocity and its force, as LAMMPS's fix dt/reset finds it: the
    smaller of distance / |v| and sqrt(2 distance m / |f|), scaled down if
    the move of v dt + f dt^2 / 2m is still longer."""
    inverse = (1.0 / masses)[:, None]
    vsq = np.einsum("ij,ij->i", v, v)
    fsq = np.einsum("ij,ij->i", f, f)
    with np.errstate(divide="ignore"):
        dtv = np.where(vsq > 0.0, distance / np.sqrt(vsq), _BIG)
        dtf = np.where(
            fsq > 0.0,
            np.sqrt(2.0 * distance / (_FTM2V * np.sqrt(fsq) * inverse[:, 0])),
            _BIG,
        )
    dt = np.minimum(dtv, dtf)[:, None]
    move = dt * v + 0.5 * dt * dt * inverse * f * _FTM2V
    length = np.sqrt(np.einsum("ij,ij->i", move, move))
    dt = dt[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = np.where(length > distance, dt * distance / length, dt)
    return float(dt.min()) if len(dt) else _BIG


def _upper(h: np.ndarray) -> np.ndarray:
    """The box (rows a, b, c, lower triangular) as the upper triangular
    matrix of LAMMPS, columns a, b, c."""
    return h.T


def _voigt(tensor: np.ndarray) -> np.ndarray:
    return np.array([tensor[a, b] for a, b in _VOIGT])


def _symmetric(voigt: np.ndarray) -> np.ndarray:
    out = np.empty((3, 3))
    for k, (a, b) in enumerate(_VOIGT):
        out[a, b] = out[b, a] = voigt[k]
    return out


class _Msst:
    """The variables of the multiscale shock technique of a run, as LAMMPS's
    fix msst keeps them: the rate of the volume, the sum of the squares of
    the velocities, the position behind the front, and the reference."""

    def __init__(self, axis: int, speed: float, settings: dict, mass: float,
                 reference: tuple[float, float, float]):  # fmt: skip
        self.axis, self.speed = axis, speed
        self.q, self.mu, self.tscale = (settings[k] for k in ("q", "mu", "tscale"))
        self.mass = mass
        self.e0, self.v0, self.p0 = reference
        self.omega = 0.0
        self.vsum = 0.0
        self.position = 0.0

    def cell(self, p: float, volume: float, half: float) -> None:
        """The rate of the volume half a step on, at a fixed volume and atoms."""
        mass, v0 = self.mass, self.v0
        driving = _MVV2E * self.speed * self.speed * mass * (v0 - volume) / (v0 * v0)
        a = mass * (p - self.p0 - driving) / (self.q * _MVV2E)
        b = mass * self.mu / (self.q * volume)
        if volume > v0 and a > 0.0:  # no blow-up of the volume
            a = -a
        w = self.omega
        if b * half > 1.0e-06:
            self.omega = (w + a * (math.exp(b * half) - 1.0) / b) * math.exp(-b * half)
        else:
            self.omega = (
                w + (a - b * w) * half + 0.5 * (b * b * w - a * b) * half * half
            )

    def damping(self, volume: float, vsum: float) -> tuple[float, float]:
        """The terms of the velocities: the viscous one, over the mass of an
        atom, and that of the rate of the volume along the axis."""
        base = self.mu * self.omega * self.omega / (vsum * volume) if self.mu else 0.0
        return base, 2.0 * self.omega / volume

    def records(self, e: float, p: float, volume: float, dof: int) -> dict[str, float]:
        mass, v0, p0, us = self.mass, self.v0, self.p0, self.speed
        strain = 1.0 - volume / v0
        return {
            "hugoniot": (0.5 * (p + p0) * (v0 - volume) + self.e0 - e) / (dof * _KB),
            "rayleigh": (p - p0 - mass * us * us * _MVV2E * strain / v0)
            * _EV_PER_A3_TO_GPA,
            "particle_velocity": us * strain,
            "lagrangian_position": self.position,
            "msst_energy": self.q * self.omega**2 / (2.0 * mass) * _MVV2E
            - 0.5 * mass * us * us * strain * strain * _MVV2E
            - p0 * (v0 - volume),
        }


def _msst_velocities(
    v: np.ndarray, f: np.ndarray, masses: np.ndarray, half: float, terms: tuple
) -> np.ndarray:
    """The velocities of fix msst half a step on: exp(D t) (C + D v - C exp(-D t)) / D,
    or its expansion for a small D t, with C = ftm2v f / m and D the terms."""
    base, axial, axis, ftm2v = terms
    m = masses[:, None]
    c = f * ftm2v / m
    d = np.repeat(base / m, 3, axis=1)
    d[:, axis] -= axial
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        e = np.exp(d * half)
        exact = e * (c + d * v - c / e) / d
    small = v + (c + d * v) * half + 0.5 * (d * d * v + c * d) * half * half
    return np.where(np.abs(half * d) > 1.0e-06, exact, small)


def _in_frame(calculator: Any, rotation: np.ndarray) -> Any:
    """The calculator of atoms whose places are those of the system times rotation:
    the sites of Springs turned with them, also in an Overlay; any other
    calculator, which the axes do not matter to, and None as they are."""
    if isinstance(calculator, Springs):
        if np.array_equal(rotation, np.eye(3)):
            return calculator
        sites = np.einsum("ij,jk->ik", calculator.sites, rotation)
        return Springs(sites, calculator.constants)
    if isinstance(calculator, Overlay):
        parts = [_in_frame(part, rotation) for part in calculator.calculators]
        if any(a is not b for a, b in zip(parts, calculator.calculators)):
            return Overlay(parts)
    return calculator


def _minimum_image(d: np.ndarray, h: np.ndarray, pbc: Any) -> np.ndarray:
    """Displacements in their minimum image as LAMMPS takes it in a box h of
    its form: along z, then y, then x, the tilts carried."""
    d = d.copy()
    if pbc[2]:
        d -= np.rint(d[:, 2] / h[2, 2])[:, None] * h[2]
    if pbc[1]:
        d -= np.rint(d[:, 1] / h[1, 1])[:, None] * h[1]
    if pbc[0]:
        d[:, 0] -= np.rint(d[:, 0] / h[0, 0]) * h[0, 0]
    return d


def _indented(
    x: np.ndarray, h: np.ndarray, pbc: Any, spec: tuple, at: Any
) -> tuple[np.ndarray, float, np.ndarray]:
    """The forces of a virtual indenter on the atoms, its energy and the force
    on it, as fix indent: spec (kind, axis, sign, k, radius), kind 0 a sphere,
    1 a cylinder, 2 a plane, at its center or the position of the plane."""
    kind, axis, sign, k, radius = spec
    forces = np.zeros_like(x)
    if kind == 2:
        dr = sign * (at - x[:, axis])
        past = dr < 0.0
        push = -sign * k * dr[past] ** 2
        forces[past, axis] = push
        on = np.zeros(3)
        on[axis] = -push.sum()
        return forces, float(-(k / 3.0 * dr[past] ** 3).sum()), on
    d = x - at
    if kind == 1:
        d[:, axis] = 0.0
    d = _minimum_image(d, h, pbc)
    r = np.sqrt(np.einsum("ij,ij->i", d, d))
    dr = r - radius if sign > 0 else radius - r
    past = dr < 0.0
    push = d[past] * (sign * k * dr[past] ** 2 / r[past])[:, None]
    forces[past] = push
    return forces, float(-(k / 3.0 * dr[past] ** 3).sum()), -push.sum(axis=0)


_native = _core.core
# the streams of the counter-based noise (core/philox.h), the same on the GPU
_THERMOSTAT_STREAM = 0
_BATH_STREAM = 1
_SWAP_STREAM = 7  # of a SwapAtoms: kStream of monte_carlo/draw.h
_CHANGE_STREAM = 10  # of a ChangeElements: kChangeStream there
_EXCHANGE_STREAM = 13  # of an ExchangeAtoms: kExchangeStream of exchange.h
_ELECTRON_STREAM = 4  # of a TwoTemperature (2 and 3 are those of PIMD)
_FORCE_BIAS_STREAM = 12  # of force-bias Monte Carlo: kForceBiasStream there
_DEPOSIT_STREAM = 8  # of a Deposit (5 and 6 are those of magnetic moments)
# the places drawn for an atom that arrives before the film counts as grown to
# the plane
_PLACES = 100
# what the systems of a run with a Deposit may tell of each atom, besides what
# the dynamics gives: what an atom that arrives has too
_OF_ARRIVALS = ("element", "id", "mass", "movable", "image")


def _fused(*arrays: np.ndarray) -> bool:
    """Whether the steps of the integrator can go through arrays of the atoms
    in one pass of the core: of float64, in order, the first writable; the
    same values as NumPy's."""
    return arrays[0].flags.writeable and all(
        isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous
        for a in arrays
    )


def _nearest(x: np.ndarray, place: np.ndarray, sides: np.ndarray) -> float:
    """The distance from a place to the nearest of the atoms at x and their
    images along the two sides of a box; inf without atoms."""
    if not len(x):
        return math.inf
    d = x - place
    d = d - np.round(d @ np.linalg.pinv(sides)) @ sides
    around = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ sides
    d = d[:, None, :] + around
    return math.sqrt(float(np.einsum("ijk,ijk->ij", d, d).min()))


def _counted(
    wide: NeighborList,
    x: np.ndarray,
    matrix: np.ndarray,
    which: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """The pairs of the atoms of those indices in a list of the atoms at x
    that are closer than cutoff, the shifts in the box of that matrix."""
    starts = wide.offsets[which]
    lengths = wide.offsets[which + 1] - starts
    # the indices of their pairs, atom by atom
    at = np.repeat(starts - np.cumsum(lengths) + lengths, lengths) + np.arange(
        int(lengths.sum())
    )
    centre = np.repeat(which, lengths)
    d = x[wide.j[at]] - x[centre] + wide.shifts[at] @ matrix
    close = np.einsum("ij,ij->i", d, d) < cutoff * cutoff
    return np.bincount(
        np.repeat(np.arange(len(which)), lengths), weights=close, minlength=len(which)
    )


class _HostAtoms:
    """The atoms of MDAPY's dynamics on the processor: NumPy arrays of the
    positions, velocities and forces in the frame of LAMMPS, and the steps
    of the integrator on each atom. Under MPI a subclass holds the atoms of
    one process (simulation/_domain.py): sums over the atoms go through
    _total, the rows of the masks of all atoms through _rows."""

    def __init__(
        self,
        calculator: Calculator,
        x: np.ndarray,
        v: np.ndarray,
        masses: np.ndarray,
        restrict: Any,
    ):
        self._calculator = calculator
        self._x, self._v, self._masses = x, v, masses
        # restrict(vectors, rows, which): the vectors of those rows of the
        # atoms, or of the places which among them, with the components that do
        # not move freely removed
        self._restrict = restrict
        self._forces: np.ndarray | None = None
        # the neighbor lists kept between steps, of the potential and of the
        # target of a Switch
        self._lists: dict[str, NeighborList] = {}
        self._matrix = np.zeros((3, 3))  # of the box of the last forces
        # the index of each atom among all, by which it draws its noise from
        # a seed and the number of draws, as on the GPU (core/philox.h)
        self._ids = np.arange(len(x), dtype=np.int64)
        self._count = len(x)  # of all the atoms
        self.__seed = 0
        self.__draws = 0
        self.__field: np.ndarray | None = None  # of HNEMD, in the frame
        self.__virials: np.ndarray | None = None  # of each atom, for the field
        # with the energies each atom carries: the energies of each atom, and
        # the kick that takes the velocities of the forces to the end of a step
        self.__convective = False
        self.__kick = 0.0
        self.__energies: np.ndarray | None = None
        # a Switch: the other interaction, and λ
        self._target: Any = False  # False: no switch; None: the ideal gas
        self.weight = 0.0
        self.parts = (math.nan, math.nan)  # the energies of the two
        self.__properties = tuple(
            p for p in ("energy", "forces", "virial") if p in calculator.implemented
        )
        # what the controls of a run set, in the frame of LAMMPS: forces added
        # to the atoms, the velocities of the components that do not move
        # freely (zero where they do), and groups whose forces are summed; of
        # all the atoms
        self.added: np.ndarray | None = None
        self.prescribed: np.ndarray | None = None
        self.watched: tuple = ()
        self.sums: list = []
        self.__baths: list = []
        self.__bias: Any = None  # force-bias Monte Carlo, as set_force_bias takes it
        # the electronic stopping of a run, as set_stopping takes it, and the
        # energy the atoms lose to it in a unit of time at the last computation
        self.stopping: Any = None
        self.electronic_power = 0.0
        # the electrons of a two-temperature model: (mask or None, lo, step,
        # cells) of its grid, and the energy each cell took from the stopping
        # in a unit of time at the last computation (flat, eV/ps)
        self.electrons: Any = None
        self.electronic_cells: np.ndarray | None = None
        # whether the moments of the atoms move together, from the fields the
        # calculator gives: asked with the forces then, and kept
        self.moments = False
        self.mforces: np.ndarray | None = None
        # the entropy term the energy of the last computation holds, or None
        self.entropy_term: float | None = None

    # the rows of this process's atoms in arrays of all the atoms: all of them
    _rows: Any = slice(None)

    def _total(self, value: Any) -> Any:
        """The sum over the processes of a number or an array."""
        return value

    def _agreed(self, value: Any) -> Any:
        """What the main process has, on every process: a seed it drew."""
        return value

    def _least(self, value: Any) -> Any:
        """The smallest over the processes, of each element of an array."""
        return value

    # -- atoms that arrive and leave ---------------------------------------

    def beyond(
        self, normal: np.ndarray, offset: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The places among all the atoms of those with x . normal > offset
        that move along the normal, their positions and their velocities."""
        gone = np.flatnonzero((self._x @ normal > offset) & (self._v @ normal > 0.0))
        return gone, self._x[gone], self._v[gone]

    def beside(self, normal: np.ndarray, offset: float, reach: float) -> np.ndarray:
        """The positions of this process's atoms closer than reach to the
        plane x . normal = offset."""
        return self._x[np.abs(self._x @ normal - offset) < reach]

    def erase(self, kept: np.ndarray) -> None:
        """The atoms of the mask kept alone, in their rows."""
        self._x, self._v = self._x[kept], self._v[kept]
        self._masses = self._masses[kept]
        self.__settle(self._ids[kept])

    def insert(
        self,
        x: np.ndarray,
        v: np.ndarray,
        masses: np.ndarray,
        first: int,
        kinds: np.ndarray | None,
        elements: Callable[[], System],
    ) -> None:
        """New atoms after the others, in the rows from first on, after every
        row there has been: no force added and in no group; kinds: of each
        in the tables of an electronic stopping, which they may feel;
        elements: gives the elements of all the atoms, for the species on the
        GPU."""
        count = len(x)
        self._x = np.concatenate([self._x, x])
        self._v = np.concatenate([self._v, v])
        self._masses = np.concatenate([self._masses, masses])
        self._more_rows(count, kinds)
        self.__settle(np.append(self._ids, np.arange(first, first + count)))

    def _more_rows(self, count: int, kinds: np.ndarray | None) -> None:
        """The arrays of the controls, of all the atoms, longer by those of
        count atoms that arrive, as insert says."""

        def longer(values: Any, fill: Any) -> Any:
            if values is None:
                return None
            shape = (count, *values.shape[1:])
            return np.concatenate([values, np.full(shape, fill, dtype=values.dtype)])

        self.added = longer(self.added, 0.0)
        self.prescribed = longer(self.prescribed, 0.0)
        self.watched = tuple(longer(mask, False) for mask in self.watched)
        self.__baths = [(longer(m, False), *rest) for m, *rest in self.__baths]
        if self.__bias is not None:
            most, lightest, mask, moving, rotation = self.__bias
            self.__bias = most, lightest, mask, longer(moving, True), rotation
        if self.stopping is not None:
            energies, values, old, least, needed, mask, cutoff = self.stopping
            self.stopping = (energies, values, np.concatenate([old, kinds]), least,
                             needed, longer(mask, True), cutoff)  # fmt: skip

    def __settle(self, rows: np.ndarray) -> None:
        """The atoms in those rows of the arrays of all; their neighbors are
        found again."""
        self._ids = self._rows = rows
        self._count = len(rows)
        self._lists = {}

    def _mean(self, values: np.ndarray) -> np.ndarray:
        """The mean over all the atoms of (n, ...) values of this process's."""
        return self._total(values.sum(axis=0)) / self._count

    @property
    def positions(self) -> np.ndarray:
        return self._x

    @property
    def velocities(self) -> np.ndarray:
        return self._v

    @velocities.setter
    def velocities(self, v: np.ndarray) -> None:
        self._v = v

    @property
    def forces(self) -> np.ndarray:
        """Those of the last computation, as the steps use them."""
        return self._forces

    def twice_kinetic(self) -> float:
        return (
            float(self._total(np.einsum("i,ij,ij->", self._masses, self._v, self._v)))
            * _MVV2E
        )

    def step_limit(self, distance: float) -> float:
        """The longest time step in which no atom moves more than distance,
        as _step_limit finds it."""
        return float(
            self._least(_step_limit(self._v, self._forces, self._masses, distance))
        )

    def extent(self, lo: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The smallest and the largest fractional coordinates of the atoms
        in the box of vectors h and origin lo; inf and -inf without atoms."""
        s = (self._x - lo) @ np.linalg.inv(h)
        low = s.min(axis=0) if len(s) else np.full(3, np.inf)
        high = s.max(axis=0) if len(s) else np.full(3, -np.inf)
        return self._least(low), -self._least(-high)

    def mvv(self) -> np.ndarray:
        return (
            self._total(np.einsum("i,ij,ik->jk", self._masses, self._v, self._v))
            * _MVV2E
        )

    def _neighbors(self, slot: str, current: System, calculator: Any) -> Any:
        """The pairs of the calculator, from the list with a skin kept in
        slot, built again when the atoms have moved too far: that list as it
        is for MDAPY's potentials, which pass over the pairs beyond their
        cutoffs, those closer than the cutoff for the others."""
        cutoff = float(calculator.cutoff)
        if (
            not 0.0 < cutoff < np.inf
            or getattr(calculator, "_on_device", None) is not None
        ):
            return None  # none, or a list of its own on the GPU
        wider = getattr(calculator, "_takes_wider_lists", False)

        def pairs(wide: NeighborList) -> NeighborList | None:
            return (
                wide._reuse(current, cutoff) if wider else wide._follow(current, cutoff)
            )

        wide = self._lists.get(slot)
        neighbors = pairs(wide) if wide is not None else None
        if neighbors is None:
            self._lists[slot] = wide = self._wide(current, calculator)
            neighbors = pairs(wide)
        return neighbors

    def _wide(self, current: System, calculator: Any) -> NeighborList:
        """A list of the pairs within the cutoff and the skin."""
        cutoff = float(calculator.cutoff) + _SKIN
        if getattr(calculator, "_sums_halves", False):
            return NeighborList._halved(current, cutoff)
        return NeighborList.build(current, cutoff)

    def _neighbor_counts(self, which: np.ndarray, cutoff: float) -> np.ndarray:
        """The number of neighbors closer than cutoff, at their places now,
        of this process's atoms of those indices: from the list of the
        potential, which holds every pair within its cutoff."""
        return _counted(self._lists["potential"], self._x, self._matrix, which, cutoff)

    def _evaluate(
        self, slot: str, calculator: Any, table: pl.DataFrame, box: Box, wanted: tuple
    ) -> tuple[float, np.ndarray, np.ndarray, Any]:
        """The energy, the forces on the atoms, the virial (NaN if not
        computed) and the result of a calculator, whose values of each atom
        are those of the atoms; under MPI, of this process's atoms, and its
        parts of the energy and the virial."""
        self._matrix = box.matrix
        # a copy of the positions: the System may hold the array itself, and
        # the steps change it in place, which would move the positions the
        # kept neighbor list compares with
        current = System(table=table.with_columns(
            pl.Series("positions", self._x.copy(), dtype=pl.Array(pl.Float64, 3))
        ), box=box)  # fmt: skip
        neighbors = self._neighbors(slot, current, calculator)
        result = calculator.compute(current, wanted, neighbors=neighbors)
        work = (
            np.asarray(result.virial, dtype=float)
            if "virial" in wanted and result.virial is not None
            else np.full((3, 3), np.nan)
        )
        return (
            float(result.energy) if result.energy is not None else math.nan,
            np.asarray(result.forces, dtype=float),
            work,
            result,
        )

    def swap_chain(self, swaps: Any, table: pl.DataFrame, box: Box) -> Any:
        """The Monte Carlo of swaps of the atoms at their places now, from
        the list of the potential."""
        current = System(table=table.with_columns(
            pl.Series("positions", self._x.copy(), dtype=pl.Array(pl.Float64, 3))
        ), box=box)  # fmt: skip
        neighbors = self._neighbors("potential", current, self._calculator)
        return swaps.chain(current, neighbors)

    def change_chain(self, changes: Any, table: pl.DataFrame, box: Box) -> Any:
        """The Monte Carlo of changes of element, as swap_chain."""
        return self.swap_chain(changes, table, box)

    def trade(self, origin: np.ndarray) -> None:
        """At each place the atom that was at the place origin, with its mass
        and velocity."""
        self._masses = self._masses[origin]
        self._v = self._v[origin]

    def set_force_bias(self, spec: Any) -> None:
        """Force-bias Monte Carlo: (the largest move in Å of an atom of a mass,
        that mass, the atoms that move, a mask of every row there has been or
        None for all, the axes of the system along which each does, (rows, 3)
        bool, the rotation from the system to the frame), or None."""
        self.__bias = spec

    def force_bias(self, kt: float, seed: int, draw: int) -> None:
        """One move of every atom, drawn towards the force of the last computation."""
        most, lightest, _, moving, rotation = self.__bias
        if not _fused(self._x):
            self._x = np.array(self._x, dtype=float, order="C")
        _native.force_bias(
            self._x, self._forces, self._masses, moving[self._rows], self._ids,
            rotation, most, lightest, kt, seed, draw,
        )  # fmt: skip

    def force_bias_squares(self) -> float:
        """The sum over the atoms and the axes along which they move of the square
        of the force times the largest move, in eV²."""
        most, lightest, _, moving, rotation = self.__bias
        pull = np.einsum("ij,kj->ik", self._forces, rotation) * moving[self._rows]
        pull *= most * np.sqrt(np.sqrt(lightest / self._masses))[:, None]
        return float(self._total(np.einsum("ij,ij->", pull, pull)))

    def change(
        self, masses: np.ndarray, free: bool, elements: Callable[[], System]
    ) -> None:
        """The atoms with other elements, of these masses, with velocities for
        them; free: whether nothing holds an atom; elements: as of insert."""
        from mdapy.simulation.monte_carlo._semi_grand import _turned

        self._v = _turned(self._v, self._masses, masses, free)
        self._masses = masses

    def spin_terms(self, model: Any, table: pl.DataFrame, box: Box) -> Any:
        """The terms of the magnetic moments of a SpinHamiltonian at the
        places of the atoms now, from a list of their pairs kept between
        the steps."""
        current = System(table=table.with_columns(
            pl.Series("positions", self._x.copy(), dtype=pl.Array(pl.Float64, 3))
        ), box=box)  # fmt: skip
        return model._spin_terms(current, self._neighbors("spins", current, model))

    def mforces_at(self, table: pl.DataFrame, box: Box) -> np.ndarray:
        """(N, 3) the fields of the moments of the table at the places of
        the atoms now, in eV per Bohr magneton: that alone of the
        calculator."""
        current = System(table=table.with_columns(
            pl.Series("positions", self._x.copy(), dtype=pl.Array(pl.Float64, 3))
        ), box=box)  # fmt: skip
        neighbors = self._neighbors("potential", current, self._calculator)
        result = self._calculator.compute(current, (MFORCES,), neighbors=neighbors)
        return np.asarray(result.mforces, dtype=float)

    def compute(
        self, table: pl.DataFrame, box: Box, energy: bool, virial: bool
    ) -> tuple[float, np.ndarray]:
        """The energy and the virial, the forces kept; each of the two when
        asked (NaN without, by the calculators that can leave it out)."""
        wanted = self.__properties
        if self.__field is not None:
            wanted = wanted + ("atomic_energies", "atomic_virials", HEAT_FLUX_TERMS)
        elif not virial:
            wanted = wanted + (WITHOUT_VIRIAL,)
        # the energies too, but for the heat flux and a Switch, which records
        # that of each interaction, and the calculators that give them always
        needed = (
            energy
            or self.__field is not None
            or self._target is not False
            or not getattr(self._calculator, "_leaves_energy_out", False)
        )
        if not needed:
            wanted = wanted + (WITHOUT_ENERGY,)
        if self.moments:
            wanted = wanted + (MFORCES,)
        energy, forces, work, result = self._evaluate(
            "potential", self._calculator, table, box, wanted
        )
        self.entropy_term = getattr(result, "entropy_term", None)
        if self.moments:
            self.mforces = np.asarray(result.mforces, dtype=float)
        if self.__field is not None:
            # each atom pushed by the field through its virial, W^T F, the
            # pushes less their mean, as GPUMD's HNEMD
            self.__virials = np.asarray(result.atomic_virials, dtype=float)
            push = np.einsum("a,iab->ib", self.__field, self.__virials)
            forces = forces + (push - self._mean(push))
            if self.__convective:
                # and by the field times its energy less their mean, its
                # kinetic energy at the velocity the end of the step gives
                self.__energies = np.asarray(result.atomic_energies, dtype=float)
                ahead = self._v + self.__kick * forces / self._masses[:, None]
                e = self.__energies + self.__kinetic_energies(ahead)
                forces = forces + np.outer(e - self._mean(e), self.__field)
        other, push = math.nan, np.full((3, 3), np.nan)
        if self._target is not False:
            other, forces, push = self.__switched(table, box, forces)
        rows = self._rows
        # the forces of the potential on the watched groups
        sums = [forces[mask[rows]].sum(axis=0) for mask in self.watched]
        indented = []
        for spec, at in zip(self.indenters, self.indenter_at):
            pushed, energy_on, on = _indented(self._x, box.matrix, box.pbc, spec, at)
            forces = forces + pushed
            indented.append(np.concatenate([[energy_on], on]))
        stopped = []
        if self.stopping is not None:
            forces, power, beyond, cells = self.__stopped(forces)
            stopped.append(np.array([power, beyond]))
            if self.electrons is not None:
                stopped.append(cells)
        # what sums over the processes, in one sum: the energies, the forces
        # that are not finite, the virials, the forces on the watched groups,
        # the energies of the indenters and their forces, and the power of the
        # electronic stopping with the atoms too fast for its table
        bad = 0.0 if np.isfinite(forces).all() else 1.0
        parts = [np.array([energy, other, bad]), np.ravel(work), np.ravel(push)]
        totals = self._total(np.concatenate(parts + sums + indented + stopped))
        energy, other, bad = float(totals[0]), float(totals[1]), totals[2]
        work, push = totals[3:12].reshape(3, 3), totals[12:21].reshape(3, 3)
        if (needed and not np.isfinite(energy)) or bad:
            raise CalculationFailed(
                "the energy or the forces are not finite: atoms may overlap"
            )
        at = 21
        self.sums = []
        for _ in sums:
            self.sums.append(totals[at : at + 3])
            at += 3
        self.indented = []
        for _ in indented:
            self.indented.append((float(totals[at]), totals[at + 1 : at + 4]))
            at += 4
        if stopped:
            if totals[at + 1]:
                raise CalculationFailed(
                    "an atom is faster than the stopping table reaches: its kinetic "
                    f"energy is beyond {self.stopping[0][-1]!r} eV, the last energy "
                    "of the table"
                )
            self.electronic_power = float(totals[at])
            if self.electrons is not None:
                self.electronic_cells = totals[at + 2 :]
        if self._target is not False:
            # (1 - λ) times the potential plus λ times the target, the target
            # giving no virial where it computes none; the energies of the two
            # kept
            weight = self.weight
            self.parts = (energy, other)
            energy = (1.0 - weight) * energy + weight * other
            if not np.isfinite(push).all():
                push = np.zeros((3, 3))
            work = (1.0 - weight) * work + weight * push
        if self.added is not None:
            forces = forces + self.added[rows]
        self._forces = self._restrict(forces, rows)
        return energy, work

    def set_stopping(self, spec: Any) -> None:
        """The electronic stopping of a run, or None: (energies, (K, G) the
        stopping of each kind at them, (N,) the kind of each atom, the least
        energy, the least number of neighbors, (N,) the atoms that may feel
        it or None for all, the cutoff within which neighbors count)."""
        self.stopping = spec
        self.electronic_power = 0.0

    def __stopped(
        self, forces: np.ndarray
    ) -> tuple[np.ndarray, float, float, np.ndarray | None]:
        """The forces with the friction of the electrons on the atoms fast
        enough, as LAMMPS's fix electron/stopping; the energy they lose in a
        unit of time, how many are too fast for the table, and with the
        electrons of a two-temperature model, the energy in a unit of time
        that goes to each cell."""
        energies, values, kinds, least, needed, mask, cutoff = self.stopping
        rows, v = self._rows, self._v
        cells = None
        if self.electrons is not None:
            cells = np.zeros(int(np.prod(self.electrons[3])))
        e = 0.5 * _MVV2E * self._masses * np.einsum("ij,ij->i", v, v)
        fast = e >= max(least, energies[0])
        if mask is not None:
            fast &= mask[rows]
        which = np.flatnonzero(fast)
        if needed > 0 and len(which):
            which = which[self._neighbor_counts(which, cutoff) >= needed]
        if not len(which):
            return forces, 0.0, 0.0, cells
        e = e[which]
        beyond = float((e > energies[-1]).sum())
        # linear between the energies about it, as the bisection of LAMMPS
        up = np.clip(np.searchsorted(energies, e, side="left"), 1, len(energies) - 1)
        down = up - 1
        kind = kinds[rows][which]
        low, high = values[kind, down], values[kind, up]
        drag = (high - low) / (energies[up] - energies[down]) * (
            e - energies[down]
        ) + low
        speed = np.sqrt(np.einsum("ij,ij->i", v[which], v[which]))
        forces = np.array(forces, dtype=float)
        forces[which] -= (drag / speed)[:, None] * v[which]
        if cells is not None:
            cells += np.bincount(
                self.__cells(self._x[which]), weights=drag * speed, minlength=len(cells)
            )
        return forces, float((drag * speed).sum()), beyond, cells

    def __cells(self, x: np.ndarray) -> np.ndarray:
        """The flat index of the cell of the electrons of each position."""
        _, lo, step, cells = self.electrons
        s = np.floor((x - lo) / step).astype(np.int64) % np.array(cells)
        return (s[:, 0] * cells[1] + s[:, 1]) * cells[2] + s[:, 2]

    def set_electrons(self, spec: Any) -> None:
        """The atoms coupled to the electrons of a two-temperature model and
        its grid, (mask or None for all, lo, step, cells) in the frame, or
        None."""
        self.electrons = spec
        self.electronic_cells = None

    def electron_counts(self, coupled: bool = False) -> np.ndarray:
        """(cells,) flat, the number of all the atoms in each cell of the
        electrons, or of those coupled to them."""
        mask, _, _, cells = self.electrons
        x = self._x
        if coupled and mask is not None:
            x = x[mask[self._rows]]
        return self._total(
            np.bincount(self.__cells(x), minlength=int(np.prod(cells))).astype(float)
        )

    def electron_bath(
        self, c1: np.ndarray, c2: np.ndarray, kt: np.ndarray, seed: int, draws: int
    ) -> np.ndarray:
        """v = c1 v + c2 sqrt(kt / m) g on the coupled atoms, c1, c2 and kt
        those of the cell of each (flat), g Gaussian of the seed and the draws in the
        directions they move freely; the kinetic energy the atoms of each
        cell gained, in eV."""
        mask, _, _, cells = self.electrons
        rows = self._rows
        which = np.arange(len(self._x)) if mask is None else np.flatnonzero(mask[rows])
        masses = self._masses[which]
        before = self._v[which]
        noise = _native.normals(self._ids[which], seed, _ELECTRON_STREAM, draws)
        noise = self._restrict(noise, rows, which)
        cell = self.__cells(self._x[which])
        after = (
            c1[cell][:, None] * before
            + (c2[cell] * np.sqrt(kt[cell] / masses))[:, None] * noise
        )
        self._v[which] = after
        gained = (
            0.5
            * _MVV2E
            * masses
            * (
                np.einsum("ij,ij->i", after, after)
                - np.einsum("ij,ij->i", before, before)
            )
        )
        return self._total(
            np.bincount(cell, weights=gained, minlength=int(np.prod(cells)))
        )

    def __switched(
        self, table: pl.DataFrame, box: Box, forces: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """The part of this process of the energy and the virial of the target
        of a Switch, the ideal gas 0, and the forces of (1 - λ) times the
        potential plus λ times the target."""
        target, weight = self._target, self.weight
        if target is None:  # the ideal gas
            other, pulls, push = 0.0, np.zeros_like(forces), np.zeros((3, 3))
            term = None
        else:
            wanted = ("energy", "forces") + (
                ("virial",) if "virial" in target.implemented else ()
            )
            other, pulls, push, result = self._evaluate(
                "target", target, table, box, wanted
            )
            term = getattr(result, "entropy_term", None)
        if term is not None or self.entropy_term is not None:
            self.entropy_term = (1.0 - weight) * (self.entropy_term or 0.0) + (
                weight * (term or 0.0)
            )
        return other, (1.0 - weight) * forces + weight * pulls, push

    def kick(self, c: float) -> None:
        if _fused(self._v, self._forces, self._masses):
            _core.core.kick(self._v, self._forces, self._masses, c)
        else:
            self._v += c * self._forces / self._masses[:, None]

    def drift(self, dt: float) -> None:
        self._x += dt * self._v

    def kick_drift(self, c: float, dt: float) -> None:
        if _fused(self._v, self._forces, self._masses, self._x):
            _core.core.kick_drift(self._v, self._forces, self._masses, c, self._x, dt)
        else:
            self.kick(c)
            self.drift(dt)

    indenters: tuple = ()  # (kind, axis, sign, k, radius) of each indenter
    indenter_at: tuple = ()  # their centers or planes at the step
    indented: list = []  # (energy, force on it) of each, of the last computation

    def speed_squares(self) -> float:
        """The sum of the squares of the velocities."""
        return float(self._total(np.einsum("ij,ij->", self._v, self._v)))

    def msst_kick(
        self,
        half: float,
        base: float,
        axial: float,
        axis: int,
        trial: bool,
        ftm2v: float,
    ) -> float:
        """The velocities of fix msst half a step on, kept unless trial; the
        sum of their squares."""
        v = _msst_velocities(
            self._v, self._forces, self._masses, half, (base, axial, axis, ftm2v)
        )
        if not trial:
            self._v = v
        return float(self._total(np.einsum("ij,ij->", v, v)))

    def reflect(self, normal: np.ndarray, offset: float, speed: float) -> None:
        """A flat wall: each atom with x . normal < offset put back by as
        much, its velocity along the normal made 2 speed - v . normal."""
        depth = self._x @ normal - offset
        past = depth < 0.0
        if past.any():
            self._x[past] -= 2.0 * depth[past, None] * normal
            change = 2.0 * (speed - self._v[past] @ normal)
            self._v[past] += change[:, None] * normal

    def scale(self, factor: Any) -> None:
        self._v *= factor

    def shear(self, half: float, w: np.ndarray) -> None:
        v = self._v
        v[:, 0] -= half * (v[:, 1] * w[5] + v[:, 2] * w[4])
        v[:, 1] -= half * v[:, 2] * w[3]

    def restrict(self) -> None:
        """The velocities of the components that do not move freely set:
        zero, or those of their control."""
        self._v = self._restrict(self._v, self._rows)
        if self.prescribed is not None:
            self._v = self._v + self.prescribed[self._rows]

    def remap(
        self, old_lo: np.ndarray, old: np.ndarray, lo: np.ndarray, new: np.ndarray
    ) -> None:
        # fractional coordinates of the atoms in the old box, kept in the new
        fractional = np.einsum("ij,jk->ik", self._x - old_lo, np.linalg.inv(old))
        self._x = lo + np.einsum("ij,jk->ik", fractional, new)

    def seed(self, seed: int, draws: int) -> None:
        """The seed of the noise of the thermostat and the draws already
        made of it."""
        self.__seed, self.__draws = int(seed), int(draws)

    def drawn(self) -> tuple[tuple[int, int], list[tuple[int, int]]]:
        """(seed, draws made) of the noise of the thermostat, and of each
        bath."""
        return (self.__seed, self.__draws), [
            (seed, draws[0]) for _, seed, draws in self.__baths
        ]

    # the calculators, the function that restricts the velocities and the
    # neighbor lists: given again or built again, not kept in a restart
    _TRANSIENT = ("_calculator", "_restrict", "_lists", "_matrix")

    def state(self) -> dict[str, Any]:
        """What a restart keeps of the atoms."""
        return {k: v for k, v in vars(self).items() if k not in self._TRANSIENT}

    def restore(self, state: dict[str, Any]) -> None:
        """The atoms as a restart kept them; the neighbor lists are built
        again."""
        vars(self).update(state)
        self._lists = {}

    def set_controls(
        self,
        free: np.ndarray | None,
        prescribed: np.ndarray | None,
        added: np.ndarray | None,
        watched: tuple,
        baths: tuple,
    ) -> None:
        """The controls of a run: the free components (in the axes of the
        system; the restriction given at the start follows them), the
        velocities of the others and the forces added (frame of LAMMPS), the
        groups whose forces are summed, and (mask, seed, draws already made
        of it) of each bath; of all the atoms."""
        self.prescribed, self.added, self.watched = prescribed, added, watched
        # (mask, seed, [draws]) of each bath, as on the GPU
        self.__baths = [(mask, seed, [draws]) for mask, seed, draws in baths]

    def clear_controls(self) -> None:
        self.prescribed = self.added = None
        self.watched = ()
        self.__baths = []

    def twice_kinetic_free(self) -> float:
        """Of the components that move freely."""
        v = self._restrict(self._v, self._rows)
        return float(self._total(np.einsum("i,ij,ij->", self._masses, v, v))) * _MVV2E

    def bath(self, k: int, c1: float, c2: float, kt: float) -> float:
        """v = c1 v + c2 sqrt(kt / m) g on the atoms of bath k, g Gaussian of
        its random numbers in the directions they move freely; the kinetic
        energy it added, in eV."""
        mask, seed, draws = self.__baths[k]
        which = np.flatnonzero(mask[self._rows])
        masses = self._masses[which]
        before = self._v[which]
        noise = _native.normals(self._ids[which], seed, _BATH_STREAM, draws[0])
        draws[0] += 1
        noise = self._restrict(noise, self._rows, which)
        after = c1 * before + c2 * np.sqrt(kt / masses)[:, None] * noise
        self._v[which] = after
        added = np.einsum("i,ij,ij->", masses, after, after) - np.einsum(
            "i,ij,ij->", masses, before, before
        )
        return 0.5 * float(self._total(added)) * _MVV2E

    def set_field(
        self, field: np.ndarray | None, convective: bool = False, kick: float = 0.0
    ) -> None:
        """The driving field of HNEMD in the frame, or None for none;
        convective: with the energies each atom carries, at the velocities
        kick times the force over the mass on."""
        self.__field = field
        self.__virials = None
        self.__convective, self.__kick = bool(convective), float(kick)

    def __kinetic_energies(self, v: np.ndarray) -> np.ndarray:
        return 0.5 * self._masses * np.einsum("ij,ij->i", v, v) * _MVV2E

    def heat_flux(self) -> np.ndarray:
        """(3,) the heat flux times the volume in the frame: its potential
        part sum_i W_i v_i, of the virials of the last computation and the
        velocities now, and with the energies each atom carries the part
        sum_i E_i v_i too."""
        flux = np.einsum("iab,ib->a", self.__virials, self._v)
        if self.__convective:
            e = self.__energies + self.__kinetic_energies(self._v)
            flux = flux + e @ self._v
        return self._total(flux)

    def set_switch(self, target: Any) -> None:
        """The other interaction of a Switch, None for none, or False for no
        switch."""
        self._target = target
        self._lists.pop("target", None)
        self.weight = 0.0

    def langevin(self, c1: float, c2: float, kt: float, keep: bool = False) -> None:
        """v = c1 v + c2 sqrt(kt / m) g, g Gaussian; with keep, the noise
        less the velocity of the center of mass that it gives: the momentum is
        kept, and with it the equilibrium at a fixed momentum, whatever the
        masses."""
        sigma = np.sqrt(kt / self._masses)[:, None]
        g = _native.normals(self._ids, self.__seed, _THERMOSTAT_STREAM, self.__draws)
        self.__draws += 1
        noise = c2 * sigma * self._restrict(g, self._rows)
        if keep:
            total = self._total(np.append(self._masses @ noise, self._masses.sum()))
            noise -= total[:3] / total[3]
        self._v = c1 * self._v + noise
        if self.prescribed is not None:
            self.restrict()


class _Native:
    """The state of the dynamics in MDAPY and its steps."""

    def __init__(
        self, system: System, calculator: Calculator, timestep: float, comm: Any = None
    ):
        if not isinstance(calculator, Calculator):
            raise InvalidParameter("potential must be an MDAPY calculator")
        table = system.table
        n = len(system)
        if "mass" in table.columns:
            masses = table["mass"].to_numpy().astype(float)
        elif "element" in table.columns:
            masses = atomic_masses(table["element"].to_physical().to_numpy())
        else:
            raise MissingProperty(
                "molecular dynamics needs the masses: a mass or an element column"
            )
        self.__n = n
        # an atom keeps its row in the arrays of all the atoms of the session
        # (movable, free, and those the controls set) and in the random numbers
        # while others leave and arrive: the rows of the atoms there are now, in
        # their order, and how many rows there have been
        self.__rows = np.arange(n, dtype=np.int64)
        self.__ever = n
        self.__masses = masses
        self.__table = table.drop([c for c in _MOVING if c in table.columns])
        self.__info = {
            k: v
            for k, v in system.info.items()
            if k not in ("energy", "virial", "stress", "entropy_term")
        }
        box = system.box
        lammps_box = box.to_lammps()
        self.__swapped = _det(box.matrix) < 0
        self.__rotation = lammps_box.rotation
        self.__calculator = calculator = _in_frame(calculator, self.__rotation)
        self.__pbc = box.pbc
        lengths = lammps_box.hi - lammps_box.lo
        xy, xz, yz = (float(t) for t in lammps_box.tilt)
        self.__last_box: Box | None = None  # that __box gave last
        self.__h = np.array(
            [[lengths[0], 0.0, 0.0], [xy, lengths[1], 0.0], [xz, yz, lengths[2]]]
        )
        self.__lo = np.array(lammps_box.lo, dtype=float)
        self.__frame_pbc = box.pbc[[0, 2, 1]] if self.__swapped else box.pbc
        x = self.__to_frame(system["positions"])
        v = (
            self.__to_frame(system["velocities"])
            if "velocities" in table.columns
            else np.zeros((n, 3))
        )
        # the directions in which each atom may move, as VASP's selective dynamics
        movable = (
            table["movable"].to_numpy().astype(bool)
            if "movable" in table.columns
            else None
        )
        self.__movable = None if movable is None or movable.all() else movable
        # the components that move freely in the run, in the axes of the
        # system: those of the movable column, less those its controls set
        self.__free = self.__movable
        # what __moving gave last, after the rows and the free components it
        # was of
        self.__kept_moving: tuple = (None, None, None, True)
        v = self.__restrict(v)
        self.__dof = 3 * n - 3 if self.__movable is None else int(self.__movable.sum())
        self.__moves: tuple = ()  # the names of the moved groups recorded
        self.__controlled = False  # whether the run has controls
        self.__deform: Any = None  # the Deform of the run
        self.__adaptive: Any = None  # the AdaptiveTimestep of the run
        self.__switch: Any = None  # the Switch of the run
        self.__hugoniostat = False  # whether the run is nphug
        self.__msst: _Msst | None = None  # the shock of a run of msst
        self.__indenters: tuple = ()  # the Indenter controls of the run
        self.__walls: tuple = ()  # (normal, offset, speed) of each wall
        self.__heating = False  # whether a heat field drives the run
        self.__keep = False  # whether the Langevin noise keeps the momentum
        self.__baths: tuple = ()  # (control, damping) of each bath
        self.__prescribed = False  # whether controls set velocities
        self.__heat: list = []  # the heat each gave since the run began, eV
        # the temperature the thermostat left at the end of the last step, or
        # None where something else set the velocities since
        self.__t_scaled: float | None = None
        self.__stopping: Any = None  # the ElectronicStopping of the run
        self.__electronic_loss = 0.0  # the energy it took since the run began, eV
        # the electrons of a TwoTemperature, kept after its run for the next;
        # whether the run couples the atoms to them, and the seed and draws of
        # their noise
        self.__electrons: _electrons.Electrons | None = None
        self.__electron_rates: Any = None  # c1 and c2 of the cells in this step
        self.__exchanging = False
        self.__electron_seed = 0
        self.__electron_draws = 0
        # the SwapAtoms of the run, its swaps, and since the run began those
        # attempted, those accepted, the energy they added in eV and the sweeps
        self.__swapping: Any = None
        self.__swaps: Any = None
        self.__swap_counts: tuple[int, int, float, float] = (0, 0, 0.0, 0.0)
        self.__swap_seed = self.__swap_drawn = 0
        self.__swap_mask: np.ndarray | None = None  # of the atoms there are now
        # the elements its swaps were made for, of all atoms and of the mask
        self.__swap_elements: tuple = ()
        # the ChangeElements of the run and its changes, and since the run began
        # those attempted, those accepted and the energy they added in eV; the
        # atoms of each of its elements now
        self.__changing: Any = None
        self.__changes: Any = None
        self.__change_counts: tuple[int, int, float] = (0, 0, 0.0)
        self.__change_numbers = np.zeros(0, dtype=np.int64)
        # the ExchangeAtoms of the run, its rounds and the table of its atoms, and
        # since the run began the atoms that came, those that went and the energy they
        # added in eV; the atoms of its element now
        self.__visiting: Any = None
        self.__visits: Any = None
        self.__visitors: Any = None
        self.__visit_counts: tuple[int, int, float] = (0, 0, 0.0)
        self.__visit_number = 0
        # force-bias Monte Carlo: whether it is set, its ForceBias, if it is that of
        # a run, the atoms there are now that move (None all) and along how many
        # directions, its seed and the moves drawn of it; the energy added since
        # the run began in eV and the temperature sampled last
        self.__biased = False
        self.__biasing: Any = None
        self.__bias_mask: np.ndarray | None = None
        self.__bias_count = 0
        self.__bias_seed = self.__bias_drawn = 0
        self.__bias_energy = 0.0
        self.__bias_temperature: float | None = None
        # the Deposit of the run, its plane (normal, offset) and the two sides
        # it repeats along, in the frame, its box in the axes of the system, the
        # events drawn of its seed, the atoms arrived and left and the energy
        # they added since the run began; the rows of the atoms at its start,
        # which its masks are of; the atoms that left in every run, and the last id
        self.__depositing: Any = None
        self.__plane: tuple[np.ndarray, float] = (np.zeros(3), 0.0)
        self.__sides = np.zeros((2, 3))
        self.__deposit_box: Box | None = None
        self.__deposit_seed = self.__deposit_events = 0
        self.__deposit_counts: tuple[int, int, float] = (0, 0, 0.0)
        self.__rows_at_start = self.__rows
        self.__departed: list[pl.DataFrame] = []
        self.__last_id = 0
        # the random numbers: the draws made so far of each (stream, seed)
        # whose seed was given, from which the next run with that seed goes
        # on, and those of the run
        self.__noise: dict[tuple[int, int], int] = {}
        self.__given: list[tuple[int, int]] = []
        # the magnetic moments, which turn with the steps: of a
        # SpinHamiltonian, or of any calculator that gives their fields;
        # whether the SpinHamiltonian is all that gives them; whether its
        # terms are those of the places of the atoms now; the bath of the
        # run; whether all the moments move together (_spins.py)
        self.__spin_model = _spins.model_of(calculator)
        sources = _spins.sources(calculator)
        self.__spin_alone = self.__spin_model is not None and len(sources) == 1
        self.__spins: _spins.Spins | None = None
        self.__spin_fresh = False
        self.__spin_bath: Any = None
        self.__spin_row: dict[str, Any] = {}
        self.__together = False
        if sources:
            if "magmoms" not in table.columns:
                raise MissingProperty(
                    (
                        "a SpinHamiltonian"
                        if self.__spin_alone
                        else "a magnetic potential"
                    )
                    + " needs the moments of the atoms: a magmoms column"
                )
            if comm is not None:
                raise InvalidParameter(
                    "the dynamics of magnetic moments runs in one process"
                )
            if self.__swapped or not np.array_equal(self.__rotation, np.eye(3)):
                raise InvalidParameter(
                    "the dynamics of magnetic moments needs a box whose first "
                    "vector is along x and second in the xy plane"
                )
            self.__spins = _spins.Spins(system["magmoms"])
        self.timestep = float(timestep)
        self.__step = 0
        self.__time = 0.0
        self.__closed = False
        self.__properties = tuple(
            p for p in ("energy", "forces", "virial") if p in calculator.implemented
        )
        if not {"energy", "forces"} <= set(self.__properties):
            raise InvalidParameter(
                f"{type(calculator).__name__} does not compute energies and forces"
            )
        # under MPI, the atoms split among the processes by the bricks of the
        # box (simulation/_domain.py, which builds on this module)
        from mdapy.simulation import _domain

        self.__comm = comm  # of the processes it is split among, or None
        # the steps on the GPU with MDAPY's potentials there; other calculators
        # on the GPU (DFT, models of torch) take seconds or milliseconds a call,
        # and the steps of their atoms run on the processor
        on_gpu = (
            getattr(calculator, "device", "cpu") == "cuda"
            and getattr(calculator, "_on_device", None) is not None
        )
        if self.__comm is None and on_gpu:
            _gpu.alone()
            self.__atoms: Any = _device.DeviceAtoms(
                calculator, system, x, v, masses, _SKIN, self.__movable, self.__rotation
            )
        elif on_gpu:
            # on many processes with a GPU each, the atoms of each process
            # and its ghosts on its GPU, where the steps run
            from mdapy.simulation._domain_device import DomainDeviceAtoms

            self.__atoms = DomainDeviceAtoms(
                self.__comm, calculator, system, x, v, masses, _SKIN, self.__movable,
                self.__rotation, self.__box(),
            )  # fmt: skip
        elif self.__comm is not None:
            self.__atoms = _domain.DomainAtoms(
                self.__comm, calculator, x, v, masses, self.__restrict, self.__box(),
                _SKIN,
            )  # fmt: skip
        else:
            self.__atoms = _HostAtoms(calculator, x, v, masses, self.__restrict)
        # whether the moments are on the GPU with the atoms, and turn there
        self.__spin_device = self.__spins is not None and on_gpu
        if self.__spin_device:
            self.__atoms.set_spins(self.__spins)
        self.__computed = False
        self.__pstat = False
        self.__energy = math.nan
        self.__entropy: float | None = None  # the entropy term in it, or None
        self.__virial = np.full((3, 3), np.nan)
        self.__run: dict[str, Any] = {}

    def state(self) -> dict[str, Any]:
        """What a restart keeps: every variable of the dynamics and of its
        controls, and the atoms; not the calculator."""
        skip = ("_Native__calculator", "_Native__atoms", "_Native__comm",
                "_Native__spin_model", "_Native__last_box",
                "_Native__kept_moving")  # fmt: skip
        self.__spin_sync()
        return {
            "native": {k: v for k, v in vars(self).items() if k not in skip},
            "atoms": self.__atoms.state(),
        }

    def restore(self, state: dict[str, Any], run: dict[str, Any] | None = None) -> None:
        """The dynamics as a restart kept it, with the calculator given; run:
        the settings of the run it stopped in, whose controls are set up, on
        the GPU too, as at its start, but for the atoms there are now."""
        if run is not None:
            native = state["native"]
            before, now = native["_Native__rows_at_start"], native["_Native__rows"]
            controls = _controls.of_atoms(run["controls"], before, now)
            self.start(run | {"controls": controls}, again=True)
        vars(self).update(state["native"])
        self.__atoms.restore(state["atoms"])
        self.__spin_fresh = False
        if self.__spins is not None:
            self.__spin_place()

    def describe(self) -> str:
        """What runs the dynamics, for the log."""
        calculator = self.__calculator
        on = _on_gpu(calculator)
        if on is not None and self.__comm is None:
            if getattr(calculator, "_on_device", None) is None:
                # a model of torch on the GPU, the steps on the processor
                return (
                    f"MDAPY on the processor, {get_num_threads()} threads, the forces "
                    f"on the GPU, {on}; {calculator.precision} precision"
                )
            return f"MDAPY on the GPU, {on}; {calculator.precision} precision"
        threads = get_num_threads()
        if self.__comm is not None:
            where = (
                f", the forces on a GPU each, {on}; {calculator.precision} precision"
                if on is not None
                else ""
            )
            return (
                f"MDAPY on the processor, {self.__comm.Get_size()} processes of "
                f"{threads} threads{where}"
            )
        return f"MDAPY on the processor, {threads} threads"

    @property
    def writes(self) -> bool:
        """Whether this process writes the log and files: the main one."""
        return self.__comm is None or self.__comm.Get_rank() == 0

    def anywhere(self, flag: bool) -> bool:
        """Whether any process has the flag."""
        if self.__comm is None:
            return flag
        return bool(self.__comm.allreduce(int(flag)))

    def shared(self, value: Any) -> Any:
        """What the main process has, on every process."""
        return value if self.__comm is None else self.__comm.bcast(value, root=0)

    # -- frames ------------------------------------------------------------

    def __to_frame(self, vectors: Any) -> np.ndarray:
        return np.einsum("ij,jk->ik", np.asarray(vectors, dtype=float), self.__rotation)

    def __from_frame(self, vectors: np.ndarray) -> np.ndarray:
        return np.einsum("ij,kj->ik", vectors, self.__rotation)

    def __moving(self, rows: Any) -> tuple[np.ndarray, bool]:
        """1.0 for the free components of the atoms in those rows and 0.0 for
        the others, and whether the axes of the frame are other than those of
        the system. Kept while the rows and the free components are the same
        arrays: they are replaced, never written to, as atoms migrate, arrive
        or leave, as a run sets its controls and as a restart is taken up."""
        of_rows, of_free, factors, turned = self.__kept_moving
        if of_rows is not rows or of_free is not self.__free:
            factors = self.__free[rows].astype(float)
            turned = not np.array_equal(self.__rotation, np.eye(3))
            self.__kept_moving = rows, self.__free, factors, turned
        return factors, turned

    def __restrict(
        self, vectors: np.ndarray, rows: Any = slice(None), which: Any = None
    ) -> np.ndarray:
        """Vectors of the atoms, or of those rows of them, or of the places
        which among these rows, with the components along which they may not
        move removed, in the axes of the system."""
        if self.__free is None:
            return vectors
        factors, turned = self.__moving(rows)
        if which is not None:
            factors = factors[which]
        if not turned:
            return vectors * factors
        return self.__to_frame(self.__from_frame(vectors) * factors)

    def __box(self) -> Box:
        """The box now, the one of the step before while it is the same."""
        box = self.__last_box
        if (
            box is None
            or not np.array_equal(box.matrix, self.__h)
            or not np.array_equal(box.origin, self.__lo)
        ):
            self.__last_box = box = Box(
                self.__h, origin=self.__lo, pbc=self.__frame_pbc
            )
        return box

    def __grown(self) -> tuple[np.ndarray, np.ndarray]:
        """The box in the frame, its vectors and origin, grown along each
        vector that is not periodic to hold the atoms, never smaller than the
        box, as LAMMPS's boundary m grows it: by the extent of the fractional
        coordinates along the vector beyond 0 and 1, and a little room. The
        dynamics keeps its own box; this is the box it gives."""
        h, lo = self.__h, self.__lo
        closed = np.asarray(self.__frame_pbc, dtype=bool)
        if closed.all() or self.__n == 0:
            return h, lo
        smallest, largest = self.__atoms.extent(lo, h)
        low = np.where(closed, 0.0, np.minimum(smallest - _ROOM, 0.0))
        high = np.where(closed, 1.0, np.maximum(largest + _ROOM, 1.0))
        return h * (high - low)[:, None], lo + low @ h

    # -- reading the state -------------------------------------------------

    @property
    def count(self) -> int:
        """The number of atoms."""
        return self.__n

    @property
    def closed(self) -> bool:
        return self.__closed

    def close(self) -> None:
        self.__closed = True

    @property
    def step(self) -> int:
        return self.__step

    @property
    def system(self) -> System:
        r = self.__rotation
        h, lo = self.__grown()
        matrix = np.einsum("ij,kj->ik", h, r)
        if self.__swapped:
            matrix = matrix[[0, 2, 1]]
        box = Box(matrix, origin=lo @ r.T, pbc=self.__pbc)
        wrapped, image = box.wrap(self.__from_frame(self.__atoms.positions))
        if "image" in self.__table.columns:
            image = image + self.__table["image"].to_numpy()
        table = self.__table.with_columns(
            pl.Series("positions", wrapped, dtype=pl.Array(pl.Float64, 3)),
            pl.Series(
                "velocities",
                self.__from_frame(self.__atoms.velocities),
                dtype=pl.Array(pl.Float64, 3),
            ),
            pl.Series("image", image.astype(np.int32), dtype=pl.Array(pl.Int32, 3)),
        )
        if self.__spins is not None:
            self.__spin_sync()
            table = self.__with_moments(table)
        info = self.__info | {"timestep": self.__step, "time": self.__time}
        return System(table=table, box=box, info=info)

    def temperature(self) -> float:
        """Of the components that move freely."""
        if self.__dof < 1:
            return math.nan
        # without velocities set by controls the components held are still
        twice = (
            self.__atoms.twice_kinetic_free()
            if self.__prescribed
            else self.__twice_kinetic()
        )
        return twice / (self.__dof * _KB)

    def __twice_kinetic(self) -> float:
        return self.__atoms.twice_kinetic()

    def __mvv(self) -> np.ndarray:
        return self.__atoms.mvv()

    def __volume(self) -> float:
        return float(self.__h[0, 0] * self.__h[1, 1] * self.__h[2, 2])

    def __internal_energy(self) -> float:
        """The kinetic energy of the atoms and the internal energy: that of the
        calculator without the entropy term of its electrons, if it has one."""
        energy = self.__energy + 0.5 * self.__twice_kinetic()
        return energy if self.__entropy is None else energy - self.__entropy

    def __pressure_tensor(self) -> np.ndarray:
        """The pressure tensor in eV/Å³, in the frame of LAMMPS."""
        return (self.__mvv() + self.__virial) / self.__volume()

    def record(self) -> dict[str, Any]:
        """The thermodynamic state now, as the LAMMPS dynamics records it."""
        if not self.__computed:
            self.__compute()
        kinetic = 0.5 * self.__twice_kinetic()
        # the volume of the box given, grown to the atoms that left it
        h = self.__grown()[0]
        volume = float(h[0, 0] * h[1, 1] * h[2, 2])
        tensor = self.__pressure_tensor() * (self.__volume() / volume)
        r = self.__rotation
        stress = -(r @ tensor @ r.T) * _EV_PER_A3_TO_GPA
        return {
            "step": self.__step,
            "time": self.__time,
            "temperature": self.temperature(),
            "potential_energy": self.__energy,
            "kinetic_energy": kinetic,
            "total_energy": self.__energy + kinetic,
            "pressure": float(np.trace(tensor)) / 3.0 * _EV_PER_A3_TO_GPA,
            "volume": volume,
            "stress": [float(stress[a, b]) for a, b in
                       ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))],
        } | (
            {} if self.__entropy is None
            else {"internal_energy": self.__energy + kinetic - self.__entropy}
        ) | {
            f"{name}_force": self.__from_frame(total[None, :])[0].tolist()
            for name, total in zip(self.__moves, getattr(self.__atoms, "sums", ()))
            if name is not None
        } | {
            f"{bath.name}_energy": heat
            for (bath, _), heat in zip(self.__baths, self.__heat)
            if bath.name is not None
        } | self.__switch_record() | self.__field_record() | self.__hugoniot_record() | self.__msst_record() | self.__indenter_record() | self.__stopping_record() | self.__electron_record() | self.__spin_record() | self.__swap_record() | self.__change_record() | self.__bias_record() | self.__deposit_record() | self.__visit_record()  # fmt: skip

    # -- magnetic moments --------------------------------------------------

    def __with_moments(self, table: pl.DataFrame) -> pl.DataFrame:
        """The table with the moments as they are now."""
        return table.with_columns(
            pl.Series("magmoms", self.__spins.magmoms, dtype=pl.Array(pl.Float64, 3))
        )

    def __spin_place(self) -> None:
        """The moments as they are onto the GPU, where they turn there; on
        the processor, whether the fields of the moments are asked with the
        forces."""
        if self.__spin_device:
            if self.__together:
                self.__spins.split()
            self.__atoms.set_spins(self.__spins)
            model = self.__spin_model
            if model is not None and model._of_atoms:
                terms = self.__atoms.spin_terms(
                    model, self.__with_moments(self.__table), self.__box()
                )
                self.__atoms.set_spin_terms(model._terms_of_atoms(terms))
        else:
            self.__atoms.moments = self.__together

    def __spin_sync(self) -> None:
        """The moments of the GPU, where they turn, copied back."""
        if self.__spins is not None and self.__spin_device:
            if self.__together:
                self.__spins.vectors = self.__atoms.spin_moments()
            else:
                self.__spins.directions[:] = self.__atoms.spin_directions()

    def __spin_terms(self) -> None:
        """The terms of the moments at the places of the atoms now; of the
        moments and the atoms of the GPU, for what is recorded of them."""
        if self.__spin_device:
            self.__spin_sync()
        if not self.__spin_fresh:
            table = self.__table
            if self.__spin_device:
                table = self.__with_moments(table)
            self.__spins.terms = self.__atoms.spin_terms(
                self.__spin_model, table, self.__box()
            )
            self.__spin_fresh = self.__spins.fixed or not self.__spin_device

    def __spin_half(self, step: int) -> None:
        """Half a step of the moments at the places of the atoms now."""
        kt = 0.0
        if self.__spin_bath is not None:
            t0, t1 = self.__spin_bath.temperature
            kt = _KB * (t0 + self.__fraction(step) * (t1 - t0))
        if self.__spin_device:
            self.__atoms.spin_half(
                self.__spins, self.__spin_model, self.__table, self.__box(), self.__dt,
                kt,
            )  # fmt: skip
            return
        if _spins.BOARD is not None and not self.__spins.ordered:
            self.__spins.set_order(
                _spins.checkerboard(
                    self.__atoms.positions,
                    *_gpu.box_arguments(self.__box()),
                    _spins.BOARD,
                )[0]
            )
        self.__spin_terms()
        self.__spins.half(self.__dt, kt)

    def __spin_kt(self, step: int) -> float:
        """k T of the bath of the moments at a step, in eV; 0 without."""
        if self.__spin_bath is None:
            return 0.0
        t0, t1 = self.__spin_bath.temperature
        return _KB * (t0 + self.__fraction(step) * (t1 - t0))

    def __spin_together(self, step: int) -> None:
        """A step of all the moments together, at the places of the atoms
        now, between the two halves of their move."""
        kt = self.__spin_kt(step)
        if self.__spin_device:
            self.__atoms.spin_together(self.__spins, self.__box(), self.__dt, kt)
            return

        def fields_at(moments: np.ndarray) -> np.ndarray:
            table = self.__table.with_columns(
                pl.Series("magmoms", moments, dtype=pl.Array(pl.Float64, 3))
            )
            return self.__atoms.mforces_at(table, self.__box())

        self.__spins.together(self.__dt, kt, fields_at)

    def __spin_jolt(self, step: int) -> None:
        """The random motion of the sizes that comes before the fields of
        the end of a step."""
        kt = self.__spin_kt(step)
        if self.__spin_device:
            self.__atoms.spin_jolt(self.__spins, self.__dt, kt)
        else:
            self.__spins.jolt(self.__dt, kt)

    def __spin_measures(self) -> dict[str, Any]:
        """What is recorded of moments that move together, of the last
        computation: with a SpinHamiltonian alone its energy too, and the
        temperature of the directions where the sizes stay."""
        spins = self.__spins
        if self.__spin_device:
            self.__spin_sync()
            spins.fields = self.__atoms.spin_fields_read()
        else:
            spins.fields = self.__atoms.mforces
        row = spins.measures()
        if self.__spin_alone:
            spins.split()
            self.__spin_fresh = False
            self.__spin_terms()
            fixed = spins.records(self.__spin_model._offset)
            row["magnetic_energy"] = fixed["magnetic_energy"]
            row.setdefault("spin_temperature", fixed["spin_temperature"])
        return row

    def __spin_record(self) -> dict[str, Any]:
        """What is recorded of the moments, as the energy of the atoms was
        computed."""
        return {} if self.__spins is None else self.__spin_row

    def __set_spins(self, controls: tuple, ensemble: str, barostat: bool) -> None:
        """The bath of the moments of a run, and what the moments refuse."""
        bath = next(
            (c for c in controls if isinstance(c, _controls.SpinLangevin)), None
        )
        self.__spin_bath = None
        self.__spin_fresh = False
        if self.__spins is None:
            if bath is not None:
                raise InvalidParameter(
                    "a SpinLangevin needs magnetic moments: a SpinHamiltonian in "
                    "the potential, or a calculator that gives mforces"
                )
            return
        if ensemble == "msst" or any(
            isinstance(c, (_controls.Switch, _controls._HeatField)) for c in controls
        ):
            raise InvalidParameter(
                "magnetic moments with msst, a Switch or a heat field are not supported"
            )
        rigid = self.__spin_model is not None and self.__spin_model.rigid
        loose = self.__free is None or bool(self.__free.any())
        moved = barostat or self.__deform is not None or self.__prescribed
        if rigid and self.__spin_model._bonded and (loose or moved):
            raise InvalidParameter(
                "the bonds and the dmi of a SpinHamiltonian hold for the atoms where "
                "they are: hold every atom with a Hold, without a barostat, a Deform "
                "or a Move"
            )
        if rigid and loose:
            raise InvalidParameter(
                "the exchange of shells gives no forces and needs atoms that do "
                "not move: hold every atom with a Hold, or give the exchange as a "
                "curve"
            )
        # one after the other where a SpinHamiltonian is all that gives their
        # fields and their sizes stay; together otherwise
        self.__spin_sync()
        self.__together = (
            _spins.TOGETHER
            or not self.__spin_alone
            or (bath is not None and bath.longitudinal is not None)
            or (bath is not None and not bath.precession)
        )
        self.__spins.set_scheme(self.__together)
        self.__spins.terms = None
        self.__spins.fixed = rigid and not moved
        self.__spin_place()
        if bath is None:
            self.__spins.set_bath(0.0, 0)
            return
        # one seed for the two streams, of the directions and of the sizes
        seed, draws = self.__stream(_spins._SPIN_STREAM, bath.seed)
        kicks = 0
        if bath.seed is not None:
            _, kicks = self.__stream(_spins._SIZE_STREAM, seed)
        self.__spins.set_bath(
            bath.damping, seed, bath.longitudinal or 0.0, bath.precession,
            draws, kicks,
        )  # fmt: skip
        self.__spin_bath = bath

    def __field_record(self) -> dict[str, Any]:
        """The potential part of the heat flux times the volume of a run of
        HNEMD, in the axes of the system."""
        if not self.__heating:
            return {}
        flux = self.__from_frame(self.__atoms.heat_flux()[None, :])[0]
        return {"heat_flux": [float(x) for x in flux]}

    def __set_field(self, control: Any) -> None:
        """The driving field of HNEMD in the frame of the dynamics."""
        if control is None:
            return
        calculator = self.__calculator
        if not getattr(calculator, "_heat_flux", False):
            raise InvalidParameter(
                "the heat flux needs the centroid stress of each atom, which "
                f"{type(calculator).__name__} does not give; EAM, the pair "
                "potentials, MIRAP of at most one message layer (not MIRAP-X), NEP, "
                "Stillinger-Weber and Tersoff give it"
            )
        # the energies of each atom with their velocities a half step on, as
        # the kick that ends the step gives them (Fan et al. 2019 drop them)
        self.__atoms.set_field(
            self.__to_frame(control.field[None, :])[0],
            control.convective,
            0.5 * self.__dt * _FTM2V,
        )
        self.__heating = True

    def __set_indenters(self, indenters: tuple) -> None:
        """The virtual indenters of a run, in a box of the form of LAMMPS: a
        plane across an axis along which the box is not periodic."""
        self.__indenters = ()
        self.__atoms.indenters = ()
        if not indenters:
            return
        if not (np.array_equal(self.__rotation, np.eye(3)) and not self.__swapped):
            raise InvalidParameter(
                "an indenter needs a box whose first vector is along x and second "
                "in the xy plane"
            )
        specs = []
        for indenter in indenters:
            axis = "xyz".index(indenter.axis) if indenter.axis else 0
            if indenter.shape == "plane":
                if self.__frame_pbc[axis]:
                    raise InvalidParameter(
                        f"a plane indenter across {indenter.axis} needs a box not "
                        f"periodic along {indenter.axis}"
                    )
                sign = 1.0 if indenter.side == "high" else -1.0
            else:
                sign = 1.0 if indenter.side == "out" else -1.0
            kind = ("sphere", "cylinder", "plane").index(indenter.shape)
            specs.append((kind, axis, sign, indenter.stiffness, indenter.radius or 0.0))
        self.__indenters = indenters
        self.__atoms.indenters = tuple(specs)

    def __set_stopping(self, control: Any) -> None:
        """The electronic stopping of a run, for the atoms of the elements of
        its tables."""
        self.__stopping, self.__electronic_loss = None, 0.0
        self.__atoms.set_stopping(None)
        if control is None:
            return
        if "element" not in self.__table.columns:
            raise InvalidParameter(
                "electronic stopping needs the elements of the atoms: an element column"
            )
        elements = self.__table["element"].cast(pl.String).to_numpy()
        names = sorted(control.stopping)
        mask = control.mask
        feel = set(elements if mask is None else elements[mask])
        if self.__depositing is not None:
            feel |= set(self.__depositing.elements)
        missing = sorted(feel - set(names))
        if missing:
            raise InvalidParameter(
                f"the stopping has no table for {', '.join(missing)}"
            )
        cutoff = float(self.__calculator.cutoff)
        if control.min_neighbors > 0 and not 0.0 < cutoff < np.inf:
            raise InvalidParameter(
                "min_neighbors counts the neighbors within the cutoff of the "
                f"potential, which {type(self.__calculator).__name__} has not: give "
                "min_neighbors=0"
            )
        kinds = np.searchsorted(names, elements).clip(0, len(names) - 1)
        values = np.stack([control.stopping[e] for e in names])
        self.__atoms.set_stopping((
            control.energies, values, self.__spread(kinds.astype(np.int64), 0),
            control.min_energy, control.min_neighbors,
            None if mask is None else self.__spread(mask), cutoff,
        ))  # fmt: skip
        self.__stopping = control

    def __stopping_record(self) -> dict[str, float]:
        if self.__stopping is None:
            return {}
        return {"electronic_loss": float(self.__electronic_loss)}

    def __electron_record(self) -> dict[str, float]:
        if not self.__exchanging:
            return {}
        electrons = self.__electrons
        return {
            "electron_temperature": electrons.mean(),
            "electron_energy": electrons.energy(),
        }

    @property
    def electron_temperatures(self) -> np.ndarray | None:
        """(nx, ny, nz) the temperatures of the electrons of the last
        TwoTemperature in K, NaN in the cells without electrons, or None."""
        if self.__electrons is None:
            return None
        return self.__electrons.temperatures

    def __set_electrons(self, control: Any, start: Any) -> None:
        """The electrons of a run, their grid from the temperature of the
        control or start, the grid of the last run."""
        self.__exchanging = False
        self.__atoms.set_electrons(None)
        if control is None:
            return
        if not self.__frame_pbc.all():
            raise InvalidParameter(
                "a TwoTemperature needs a box periodic in every direction"
            )
        h = self.__h
        if self.__swapped or np.abs(h - np.diag(np.diag(h))).max() > 0.0:
            raise InvalidParameter(
                "a TwoTemperature needs an orthogonal box, its vectors along x, y and z"
            )
        lo = np.array(self.__lo, dtype=float)
        step = np.diag(h).astype(float) / np.array(control.cells)
        self.__atoms.set_electrons((control.mask, lo, step, tuple(control.cells)))
        # the atoms of each cell now: the cells with atoms hold the electrons
        self.__electrons = _electrons.Electrons(
            control, h, lo, self.__atoms.electron_counts(),
            self.__atoms.electron_counts(coupled=True),
            start if start is not None else self.electron_temperatures,
            self.__electrons,
        )  # fmt: skip
        self.__electron_seed, self.__electron_draws = self.__stream(
            _ELECTRON_STREAM, control.seed
        )
        self.__exchanging = True

    def __exchange(self, start: bool) -> None:
        """Half a step of the coupling of the atoms to the electrons of their
        cells, the heat they gain taken from the cells; the rate of each cell
        that of its temperature at the start of the step, for both halves."""
        e = self.__electrons
        if start:
            self.__electron_rates = _electrons.mean_rate(e.rates(), self.__dt)
        c1, c2 = self.__electron_rates
        kt = _KB * _FTM2V * e.felt()
        gained = self.__atoms.electron_bath(
            c1, c2, kt, self.__electron_seed, self.__electron_draws
        )
        self.__electron_draws += 1
        e.take(gained)

    def __indenter_record(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for indenter, (energy, on) in zip(self.__indenters, self.__atoms.indented):
            if indenter.name is not None:
                out[f"{indenter.name}_force"] = [float(v) for v in on]
                out[f"{indenter.name}_energy"] = float(energy)
        return out

    def __set_walls(self, walls: tuple) -> None:
        """The plane of each wall in the frame of the dynamics at the start of
        the run, its normal into the atoms, and its speed along the normal."""
        self.__walls = ()
        if not walls:
            return
        r = self.__rotation
        matrix, origin = self.__h @ r.T, self.__lo @ r.T  # in the axes of the system
        self.__walls = tuple(
            (
                self.__to_frame(wall._normal[None, :])[0],
                wall._sign * wall._start(matrix, origin, self.__frame_pbc),
                wall._sign * wall.velocity,
            )
            for wall in walls
        )

    def __switch_record(self) -> dict[str, float]:
        """λ of a named Switch and the energy of its target minus that of the
        potential, both unscaled."""
        switch = self.__switch
        if switch is None or switch.name is None:
            return {}
        potential, target = self.__atoms.parts
        return {
            f"{switch.name}_lambda": float(self.__atoms.weight),
            f"{switch.name}_difference": float(target - potential),
        }

    def __set_switch(self, switch: Any, barostat: bool) -> None:
        """The other interaction of a Switch in the frame of the dynamics,
        and λ at the start of the run."""
        self.__switch = None
        if switch is None:
            return
        target = switch.target
        if barostat and target is not None and "virial" not in target.implemented:
            raise InvalidParameter(
                f"a barostat needs the virial, which {type(target).__name__} does "
                "not compute"
            )
        self.__atoms.set_switch(_in_frame(target, self.__rotation))
        self.__atoms.weight = switch.weight(0.0)
        self.__switch = switch

    # -- swaps of atoms -----------------------------------------------------------

    def __set_swaps(self, control: Any) -> None:
        """The Monte Carlo of a SwapAtoms, or None for none."""
        self.__swapping = self.__swaps = None
        if control is None:
            return
        if self.__comm is not None:
            raise InvalidParameter("a SwapAtoms runs in one process, not under MPI")
        if self.__spins is not None:
            raise InvalidParameter("a SwapAtoms with magnetic moments is not supported")
        if self.__free is not None:
            still = ~self.__free[self.__rows].all(axis=1)
            if (still if control.mask is None else still & control.mask).any():
                raise InvalidParameter(
                    "atoms that do not move freely do not swap: leave them out of the "
                    "mask of the SwapAtoms"
                )
        # now: the swaps of a film wait for two elements
        from mdapy.simulation.monte_carlo._swap import _check_potential

        _check_potential(self.__calculator, control.max_distance)
        self.__swap_seed, drawn = self.__stream(_SWAP_STREAM, control.seed)
        self.__swap_drawn = drawn
        self.__swap_mask = control.mask
        self.__swapping = control
        self.__swap_counts = (0, 0, 0.0, 0.0)
        self.__make_swaps()

    def __make_swaps(self) -> None:
        """The swaps of the atoms there are now, going on with the draws; none
        while a Deposit has not brought two elements that trade places, or a
        ChangeElements or an ExchangeAtoms has left one."""
        from mdapy.simulation.monte_carlo._swap import _Swaps

        control, mask = self.__swapping, self.__swap_mask
        if self.__swaps is not None:
            self.__swap_drawn, self.__swaps = self.__swaps.batches, None
        pairs = control.pairs
        if (
            self.__depositing is not None
            or self.__changes is not None
            or self.__visits is not None
        ):
            self.__swap_elements = self.__there()
            there = list(self.__swap_elements[1])
            if pairs is None:
                pairs = tuple(itertools.combinations(there, 2))
            pairs = tuple(p for p in pairs if set(p) <= set(there))
            if not pairs:
                return
        self.__swaps = _Swaps(
            self.__calculator,
            self.__elements(),
            pairs,
            mask,
            self.__swap_seed,
            control.max_distance,
        )
        self.__swaps.batches = self.__swap_drawn
        self.__swaps.scattered = (
            self.__depositing is not None or self.__visits is not None
        )

    def __there(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The elements of all atoms and of those that may trade places."""
        elements, mask = self.__table["element"].cast(pl.String), self.__swap_mask
        some = elements if mask is None else elements.filter(mask)
        return tuple(sorted(set(elements))), tuple(sorted(set(some)))

    def __at_temperature(self, control: Any, step: int) -> float:
        """The temperature of a Monte Carlo at a step: that of the thermostat or
        its own."""
        if control.temperature is None:
            return self.__t_target(step)
        t0, t1 = control.temperature
        return t0 + self.__fraction(step) * (t1 - t0)

    def __swap(self, step: int, full: bool) -> None:
        """Swaps of the atoms where they are, at the end of a step, when the
        velocities are those of the positions; then the forces again."""
        from mdapy.simulation.monte_carlo._swap import _traded

        control = self.__swapping
        temperature = self.__at_temperature(control, step)
        if self.__swaps is None:
            return
        chain = self.__atoms.swap_chain(self.__swaps, self.__table, self.__box())
        if control.max_distance is not None and chain.near == 0:
            return
        _, tried, made, energy, sweeps = self.__swaps.advance(
            chain, -(-control.swaps // chain.size), temperature
        )
        before = self.__swap_counts
        self.__swap_counts = (
            before[0] + tried, before[1] + made, before[2] + energy, before[3] + sweeps
        )  # fmt: skip
        if made:
            origin = chain.origin
            self.__table = _traded(self.__table, origin)
            self.__masses = self.__masses[origin]
            self.__atoms.trade(origin)
            self.__compute(full)

    def __swap_record(self) -> dict[str, float]:
        """The swaps of a named SwapAtoms since the run began."""
        control = self.__swapping
        if control is None or control.name is None:
            return {}
        attempted, accepted, energy, sweeps = self.__swap_counts
        record = {
            f"{control.name}_attempted": attempted,
            f"{control.name}_accepted": accepted,
            f"{control.name}_energy": energy,
        }
        if control.max_distance is not None:
            record[f"{control.name}_sweeps"] = sweeps
        return record

    # -- changes of element ------------------------------------------------------

    def __set_changes(self, control: Any) -> None:
        """The Monte Carlo of a ChangeElements, or None for none."""
        self.__changing = self.__changes = None
        if control is None:
            return
        if self.__comm is not None:
            raise InvalidParameter(
                "a ChangeElements runs in one process, not under MPI"
            )
        if self.__spins is not None:
            raise InvalidParameter(
                "a ChangeElements with magnetic moments is not supported"
            )
        if self.__free is not None:
            still = ~self.__free[self.__rows].all(axis=1)
            if (still if control.mask is None else still & control.mask).any():
                raise InvalidParameter(
                    "atoms that do not move freely do not change their element: leave "
                    "them out of the mask of the ChangeElements"
                )
        from mdapy.simulation.monte_carlo._semi_grand import _Changes

        seed, drawn = self.__stream(_CHANGE_STREAM, control.seed)
        self.__changes = _Changes(
            self.__calculator,
            self.__elements(),
            control._ensemble,
            control.mask,
            seed,
        )
        self.__changes.batches = drawn
        self.__changing = control
        self.__change_counts = (0, 0, 0.0)
        self.__change_numbers = self.__changes.numbers(self.__table)

    def __change(self, step: int, full: bool) -> None:
        """Changes of element of the atoms where they are, at the end of a step,
        when the velocities are those of the positions; then the forces
        again."""
        control = self.__changing
        chain = self.__atoms.change_chain(self.__changes, self.__table, self.__box())
        _, tried, made, energy = self.__changes.advance(
            chain,
            -(-control.changes // chain.size),
            self.__at_temperature(control, step),
        )
        before = self.__change_counts
        self.__change_counts = (before[0] + tried, before[1] + made, before[2] + energy)
        if not made:
            return
        self.__table, other, which = self.__changes.changed(self.__table, chain)
        masses = self.__masses.copy()
        masses[other] = self.__changes.masses[which]
        self.__masses = masses
        self.__change_numbers = np.asarray(chain.numbers)
        self.__atoms.change(masses, self.__free is None, self.__elements)
        if self.__swapping is not None and self.__there() != self.__swap_elements:
            self.__make_swaps()
        self.__compute(full)

    def __change_record(self) -> dict[str, float]:
        """The changes of a named ChangeElements since the run began, and the
        atoms of each element now."""
        control = self.__changing
        if control is None or control.name is None:
            return {}
        attempted, accepted, energy = self.__change_counts
        ensemble, numbers = control._ensemble, self.__change_numbers
        return (
            {
                f"{control.name}_attempted": attempted,
                f"{control.name}_accepted": accepted,
                f"{control.name}_energy": energy,
            }
            | {f"{control.name}_n_{e}": int(n) for e, n in zip(ensemble.names, numbers)}
            | {f"{control.name}_mu_{e}": m for e, m in ensemble.acting(numbers).items()}
        )

    # -- atoms that come and go --------------------------------------------------

    def __set_visits(self, control: Any) -> None:
        """The Monte Carlo of an ExchangeAtoms, or None for none."""
        self.__visiting = self.__visits = self.__visitors = None
        if control is None:
            return
        if self.__comm is not None:
            raise InvalidParameter(
                "an ExchangeAtoms runs in one process, not under MPI"
            )
        if self.__spins is not None:
            raise InvalidParameter(
                "an ExchangeAtoms with magnetic moments is not supported"
            )
        from mdapy.simulation.monte_carlo import _exchange

        kept = (*_OF_ARRIVALS, "type")
        extra = [c for c in self.__table.columns if c not in kept]
        if extra:
            raise InvalidParameter(
                f"atoms that come have no values for the columns {extra}: leave them "
                f"out, system.drop({', '.join(map(repr, extra))})"
            )
        seed, drawn = self.__stream(_EXCHANGE_STREAM, control.seed)
        self.__visits = _exchange._Exchanges(
            self.__calculator,
            self.__elements(),
            control.element,
            control.chemical_potential,
            control.trials,
            control.min_distance,
            seed,
        )
        if self.__visits.slow is not None:
            raise InvalidParameter(
                "an ExchangeAtoms needs an EAM, a NEP or a MIRAP potential that "
                f"computes the energy of one atom that comes: {self.__visits.slow}"
            )
        self.__visits.rounds = drawn
        if "id" not in self.__table.columns:
            self.__table = self.__table.with_columns(
                pl.Series("id", self.__rows + 1, dtype=pl.Int64)
            )
            self.__last_id = self.__ever
        self.__visitors = _exchange._Rows(
            self.__table, control.element, self.__visits.mass, self.__last_id
        )
        self.__visiting = control
        self.__visit_counts = (0, 0, 0.0)
        self.__visit_number = self.__number_of(control.element)

    def __number_of(self, element: str) -> int:
        return int((self.__table["element"].cast(pl.String) == element).sum())

    def __visit(self, step: int, full: bool) -> bool:
        """A round of the atoms that come and go, at the end of a step, when the
        velocities are those of the positions; then the forces again. Whether any
        did."""
        from mdapy.simulation.monte_carlo import _exchange

        control, visits, atoms = self.__visiting, self.__visits, self.__atoms
        temperature = self.__at_temperature(control, step)
        number, x = visits.rounds, np.asarray(atoms.positions, dtype=float)
        places = pl.Series("positions", x, dtype=pl.Array(pl.Float64, 3))
        current = System(table=self.__table.with_columns(places), box=self.__box())
        allowed = None
        if self.__free is not None:
            allowed = self.__free[self.__rows].all(axis=1)
        round_ = visits.round(current, temperature, allowed)
        kept, came = round_.kept, round_.came
        count, gone = len(came), int((~kept).sum())
        before = self.__visit_counts
        self.__visit_counts = (
            before[0] + count, before[1] + gone, before[2] + round_.change
        )  # fmt: skip
        if not count and not gone:
            return False
        if gone == self.__n and not count:
            raise CalculationFailed(
                "the ExchangeAtoms took every atom out: molecular dynamics needs one"
            )
        drawn = _exchange._drawn_velocities(
            count, visits.mass, temperature, visits.seed, number
        )
        v = _exchange._velocities(
            np.asarray(atoms.velocities, dtype=float), self.__masses, kept, drawn,
            visits.mass, self.__free is None,
        )  # fmt: skip
        # those that come first: there is never no atom
        n = self.__n
        if count:
            self.__append(
                self.__visitors.after(self.__table, np.ones(n, dtype=bool), came),
                came, v[n - gone :], np.full(count, visits.mass),
            )  # fmt: skip
            self.__last_id = self.__visitors.last
        stay = np.append(kept, np.ones(count, dtype=bool))
        if gone:
            self.__keep_rows(stay)
        atoms.velocities = v
        if self.__changes is not None:
            self.__changes.follow(kept, count)
        self.__visit_number += count - gone
        old, self.__dof = self.__dof, self.__freedoms()
        if self.__nh:
            if self.__dof < 1:
                raise CalculationFailed("the ExchangeAtoms left too few atoms to heat")
            # the mass of the first thermostat is in proportion to the directions:
            # its rate keeps the distribution of its kinetic energy
            self.__eta_dot[0] *= math.sqrt(old / self.__dof)
        if self.__swapping is not None:
            self.__make_swaps()
        if self.__biasing is not None:
            self.__count_biased()
        self.__compute(full)
        return True

    def __visit_record(self) -> dict[str, Any]:
        """The atoms of a run with an ExchangeAtoms, and of a named one those that
        came and went since it began."""
        control = self.__visiting
        if control is None:
            return {}
        record: dict[str, Any] = {"atoms": self.__n}
        if control.name is not None:
            came, went, energy = self.__visit_counts
            record |= {
                f"{control.name}_n": self.__visit_number,
                f"{control.name}_inserted": came,
                f"{control.name}_removed": went,
                f"{control.name}_energy": energy,
            }
        return record

    # -- force-bias Monte Carlo -----------------------------------------------------

    def set_force_bias(
        self, max_move: float, mask: np.ndarray | None, seed: int, drawn: int = 0
    ) -> None:
        """Force-bias Monte Carlo of the atoms of a mask, None for all, that
        goes on after the moves drawn of a seed."""
        if self.__spins is not None:
            raise InvalidParameter(
                "force-bias Monte Carlo of atoms with magnetic moments is not supported"
            )
        lightest = float(self.__masses.min(initial=math.inf))
        if self.__depositing is not None:  # so that the others keep their moves
            arriving = atomic_masses(list(self.__depositing.elements))
            lightest = min(lightest, float(arriving.min()))
        if self.__changes is not None:
            lightest = min(lightest, float(min(self.__changes.masses)))
        if self.__visits is not None:
            lightest = min(lightest, self.__visits.mass)
        self.__bias_mask = mask
        self.__bias_seed, self.__bias_drawn = seed, drawn
        self.__bias_energy, self.__bias_temperature = 0.0, None
        self.__count_biased()
        if not self.__bias_count:
            raise InvalidParameter("force-bias Monte Carlo needs atoms that move")
        every = None if mask is None else self.__spread(mask)
        moving = np.ones((self.__ever, 3), dtype=bool)
        if every is not None:
            moving &= every[:, None]
        if self.__free is not None:
            moving &= self.__free
        self.__atoms.set_force_bias(
            (float(max_move), lightest, every, moving,
             np.ascontiguousarray(self.__rotation, dtype=float))
        )  # fmt: skip
        self.__biased = True

    def __count_biased(self) -> None:
        """The directions along which the atoms there are now move."""
        mask = self.__bias_mask
        if self.__free is None:
            self.__bias_count = 3 * (self.__n if mask is None else int(mask.sum()))
        else:
            free = self.__free[self.__rows]
            self.__bias_count = int((free if mask is None else free[mask]).sum())

    def force_bias(
        self, moves: int, temperature: float, before: Callable[[], None] | None = None
    ) -> tuple[float, float]:
        """Moves of force-bias Monte Carlo, each of every atom, with the forces
        and the energy of the places at the end; before: called before each. The
        energy in eV and the temperature sampled in K."""
        kt = _KB * temperature
        if not self.__computed:
            self.__compute()
        for k in range(moves):
            if before is not None:
                before()
            self.__atoms.force_bias(kt, self.__bias_seed, self.__bias_drawn)
            self.__bias_drawn += 1
            self.__compute(k == moves - 1)
        return self.__energy, self.__sampled_temperature(temperature)

    def __sampled_temperature(self, temperature: float) -> float:
        """The temperature at which atoms near equilibrium feel the forces they
        do: T (1 + e), where S = <(F D / kT)²> / 15 = e (1 + e). Long moves leave
        the energy of a harmonic crystal too high by e, (D / σ)² / 15 for an
        atom that vibrates by σ, and <F²> is k T (1 + e) times its stiffness."""
        kt = _KB * temperature
        s = self.__atoms.force_bias_squares() / (self.__bias_count * 15.0 * kt * kt)
        return 0.5 * temperature * (1.0 + math.sqrt(1.0 + 4.0 * s))

    def __set_biasing(self, control: Any) -> None:
        """The ForceBias of a run, or None for none."""
        self.__biasing = control
        if control is not None:
            stream = self.__stream(_FORCE_BIAS_STREAM, control.seed)
            self.set_force_bias(control.max_move, control.mask, *stream)

    def __moving_now(self, step: int) -> bool:
        """Whether the ForceBias moves the atoms at the end of a step."""
        biasing = self.__biasing
        return biasing is not None and (step - self.__first) % biasing.every == 0

    def __bias_now(self, step: int) -> None:
        """The moves of the ForceBias at the end of a step, whose energy is
        known. The velocities stay: in equilibrium they do not depend on the
        places, which alone are drawn."""
        control, before = self.__biasing, self.__energy
        temperature = self.__at_temperature(control, step)
        energy, self.__bias_temperature = self.force_bias(control.moves, temperature)
        self.__bias_energy += energy - before

    def __bias_record(self) -> dict[str, Any]:
        """The moves of a named ForceBias: the energy they added since the run
        began, and the temperature they sampled, null before the first."""
        control = self.__biasing
        if control is None or control.name is None:
            return {}
        return {
            f"{control.name}_energy": self.__bias_energy,
            f"{control.name}_sampled_temperature": self.__bias_temperature,
        }

    # -- atoms that arrive and leave ---------------------------------------------

    @property
    def departed(self) -> pl.DataFrame:
        """The atoms that left, in the order they were taken out."""
        vectors = pl.Array(pl.Float64, 3)
        kinds = self.__table.schema.get("element", pl.String)
        none = pl.DataFrame(
            schema={"id": pl.Int64, "element": kinds, "step": pl.Int64,
                    "positions": vectors, "velocities": vectors}
        )  # fmt: skip
        return pl.concat([none, *self.__departed])

    def __set_deposit(self, control: Any, again: bool) -> None:
        """The atoms that arrive in a run; again: in its middle, when atoms
        that go away may be above the plane."""
        self.__depositing = control
        if control is None:
            return
        calculator = self.__calculator
        if self.__comm is not None and not isinstance(self.__atoms, _HostAtoms):
            raise InvalidParameter(
                "a Deposit does not run on several processes with a GPU each: run it "
                "in one process on one GPU, or on several processes with the potential "
                'on the processor, device="cpu"'
            )
        if self.__spins is not None:
            raise InvalidParameter("a Deposit with magnetic moments is not supported")
        parts = getattr(calculator, "calculators", (calculator,))
        if any(getattr(part, "_by_composition", False) for part in parts):
            raise InvalidParameter(
                "a Deposit changes the composition, by which the experts of this MIRAP "
                "model are merged, and with it the energy of every atom: use a model "
                "without experts"
            )
        cutoff = float(calculator.cutoff)
        if not 0.0 < cutoff < np.inf:
            raise InvalidParameter(
                "a Deposit needs a potential with a cutoff, beyond which the atoms "
                f"start: {type(calculator).__name__} has none"
            )
        columns = self.__table.columns
        if "element" not in columns:
            raise InvalidParameter("a Deposit needs an element column")
        extra = [c for c in columns if c not in _OF_ARRIVALS]
        if extra:
            raise InvalidParameter(
                f"atoms that arrive have no values for the columns {extra}: leave them "
                f"out, system.drop({', '.join(map(repr, extra))})"
            )
        known = calculator.elements
        unknown = [e for e in control.elements if known is not None and e not in known]
        if unknown:
            raise InvalidParameter(
                f"the potential has no {', '.join(unknown)}; it has {list(known)}"
            )
        r, pbc = self.__rotation, np.asarray(self.__frame_pbc, dtype=bool)
        matrix, origin = self.__h @ r.T, self.__lo @ r.T  # in the axes of the system
        sides = matrix[pbc]
        flat = np.abs(sides[:, 2]) <= 1e-9 * np.linalg.norm(sides, axis=1)
        if len(sides) != 2 or not flat.all():
            raise InvalidParameter(
                "a Deposit needs a box periodic along two vectors normal to z, and "
                "open along the third"
            )
        position = control.position
        if position is None:
            position = float(origin[2] + max(matrix[~pbc][0, 2], 0.0))
        self.__plane = (self.__to_frame(np.array([[0.0, 0.0, 1.0]]))[0], position)
        self.__sides = self.__h[pbc]
        self.__deposit_box = Box(matrix, origin=origin, pbc=pbc)
        heights = self.__atoms.positions @ self.__plane[0]
        if not again and (heights > position).any():
            raise InvalidParameter(
                f"atoms are above the plane of the Deposit, z = {position} Å"
            )
        if self.__comm is not None:
            from mdapy.simulation import _domain

            if "id" in columns:  # by which those of the arrivals go on
                ids = self.__table["id"].to_numpy()
                _domain.agree(self.__comm, "the ids of the atoms", ids)
            self.__atoms.divide()
        if "id" in columns:
            self.__last_id = max(self.__last_id, int(self.__table["id"].max() or 0))
        else:
            self.__table = self.__table.with_columns(
                pl.Series("id", self.__rows + 1, dtype=pl.Int64)
            )
            self.__last_id = self.__ever
        self.__deposit_seed, self.__deposit_events = self.__stream(
            _DEPOSIT_STREAM, control.seed
        )
        self.__deposit_counts = (0, 0, 0.0)

    def __arriving(self, step: int) -> bool:
        """Whether atoms arrive when this step is done, before the next."""
        deposit = self.__depositing
        return deposit is not None and (step - self.__first) % deposit.every == 0

    def __deposit(self, arrive: bool = True) -> None:
        """Between two steps, the atoms beyond the plane taken out and others
        put on it; then the forces again, and the time step of an
        AdaptiveTimestep."""
        arrived, left, added = self.__deposit_counts
        before = self.__energy + 0.5 * self.__twice_kinetic()
        n = self.__n
        self.__leave()
        left += n - self.__n
        if arrive:
            self.__arrive()
            arrived += self.__depositing.atoms
        elif self.__n == n:
            return
        self.__dof = self.__freedoms()
        if self.__swapping is not None:
            self.__make_swaps()
        if self.__biasing is not None:
            self.__count_biased()
        # the friction of the electrons counted when the forces before were
        # computed, for the half steps on both sides: that of the half to come
        # is of the forces now
        lost = self.__electronic_loss
        counted = self.__atoms.electronic_power * self.__dt
        self.__compute()
        if self.__adaptive is not None:
            self.__reset_dt()
        if self.__stopping is not None:
            power = self.__atoms.electronic_power * self.__dt
            self.__electronic_loss = lost + 0.5 * (power - counted)
        added += self.__energy + 0.5 * self.__twice_kinetic() - before
        self.__deposit_counts = (arrived, left, added)

    def __leave(self) -> None:
        """The atoms beyond the plane that move away taken out and kept in the
        list of those that left."""
        atoms = self.__atoms
        gone, x, v = atoms.beyond(*self.__plane)
        if not len(gone):
            return
        x, v = self.__from_frame(x), self.__from_frame(v)
        vectors = pl.Array(pl.Float64, 3)
        self.__departed.append(
            self.__table[gone].select(
                pl.col("id").cast(pl.Int64),
                "element",
                pl.lit(self.__step, dtype=pl.Int64).alias("step"),
                pl.Series("positions", self.__deposit_box.wrap(x)[0], dtype=vectors),
                pl.Series("velocities", v, dtype=vectors),
            )
        )
        kept = np.ones(self.__n, dtype=bool)
        kept[gone] = False
        self.__keep_rows(kept)

    def __keep_rows(self, kept: np.ndarray) -> None:
        """The atoms of the mask alone."""
        self.__rows = self.__rows[kept]
        self.__n = len(self.__rows)
        self.__table = self.__table.filter(kept)
        self.__masses = self.__masses[kept]
        if self.__swap_mask is not None:
            self.__swap_mask = self.__swap_mask[kept]
        if self.__bias_mask is not None:
            self.__bias_mask = self.__bias_mask[kept]
        self.__atoms.erase(kept)

    def __arrive(self) -> None:
        """New atoms on the plane, farther than the cutoff from the others and
        from each other. Their random numbers are counted by the event, the
        atom and the places tried, and the nearest atom is that of every
        process, so that any number of processes, and a restart, draw the
        same."""
        control, atoms = self.__depositing, self.__atoms
        normal, offset = self.__plane
        cutoff = float(self.__calculator.cutoff)
        beside = atoms.beside(normal, offset, cutoff)
        event = self.__deposit_events
        self.__deposit_events += 1

        def numbers(atom: int, drawn: int, count: int) -> np.ndarray:
            key = (self.__deposit_seed, _DEPOSIT_STREAM)
            counter = (0, drawn, atom, event)
            return np.random.Generator(
                np.random.Philox(counter=counter, key=key)
            ).random(count)

        corner = self.__lo + (offset - self.__lo @ normal) * normal
        x, v = np.empty((control.atoms, 3)), np.empty((control.atoms, 3))
        elements = []
        for k in range(control.atoms):
            element, energy, along = control._drawn(numbers(k, 0, 4))
            elements.append(element)
            speed = math.sqrt(2.0 * energy / (_MVV2E * atomic_masses([element])[0]))
            v[k] = speed * along
            for tried in range(_PLACES):
                place = corner + numbers(k, tried + 1, 2) @ self.__sides
                near = min(
                    _nearest(beside, place, self.__sides),
                    _nearest(x[:k], place, self.__sides),
                )
                if float(atoms._least(near)) > cutoff:
                    break
            else:
                raise CalculationFailed(
                    f"no place was found on the plane of the Deposit, z = {offset} Å, "
                    f"farther than the cutoff of the potential, {cutoff} Å, from the "
                    "other atoms: the film may have grown to the plane, or too many "
                    "atoms arrive at a time"
                )
            x[k] = place
        masses = atomic_masses(elements)
        count = control.atoms
        ids = np.arange(self.__last_id + 1, self.__last_id + count + 1)
        self.__last_id += count
        new = pl.DataFrame({"element": elements, "id": ids, "mass": masses,
                            "movable": [[True] * 3] * count,
                            "image": [[0] * 3] * count})  # fmt: skip
        schema = self.__table.schema
        table = pl.concat([self.__table, new.select(list(schema)).cast(schema)])
        kinds = None
        if self.__stopping is not None:
            kinds = np.searchsorted(sorted(self.__stopping.stopping), elements)
        self.__append(table, x, self.__to_frame(v), masses, kinds)

    def __append(
        self,
        table: pl.DataFrame,
        x: np.ndarray,
        v: np.ndarray,
        masses: np.ndarray,
        kinds: np.ndarray | None = None,
    ) -> None:
        """New atoms, the last of the table, at x with velocities v in the frame;
        kinds: as of _HostAtoms.insert."""
        count, first = len(x), self.__ever
        self.__table = table
        self.__rows = np.append(self.__rows, np.arange(first, first + count))
        self.__ever += count
        self.__n += count
        self.__masses = np.concatenate([self.__masses, masses])
        for name in ("_Native__movable", "_Native__free"):
            values = getattr(self, name)
            if values is not None:
                free = np.ones((count, 3), dtype=bool)
                setattr(self, name, np.concatenate([values, free]))
        if self.__swap_mask is not None:
            self.__swap_mask = np.append(self.__swap_mask, np.ones(count, dtype=bool))
        if self.__bias_mask is not None:
            self.__bias_mask = np.append(self.__bias_mask, np.ones(count, dtype=bool))
        self.__atoms.insert(x, v, masses, first, kinds, self.__elements)

    def __elements(self) -> System:
        """The atoms there are now for their elements alone, all at the origin."""
        origin = pl.Series(
            "positions", np.zeros((self.__n, 3)), dtype=pl.Array(pl.Float64, 3)
        )
        return System(table=self.__table.with_columns(origin), box=self.__box())

    def __deposit_record(self) -> dict[str, Any]:
        """The atoms of a run with a Deposit, and of a named one those that
        arrived and left since it began."""
        control = self.__depositing
        if control is None:
            return {}
        record: dict[str, Any] = {"atoms": self.__n}
        if control.name is not None:
            arrived, left, energy = self.__deposit_counts
            record |= {
                f"{control.name}_arrived": arrived,
                f"{control.name}_left": left,
                f"{control.name}_energy": energy,
            }
        return record

    # -- velocities -------------------------------------------------------------

    def velocities(self, temperature: float, seed: int) -> None:
        """Gaussian velocities of the temperature, with no total momentum
        when every atom may move."""
        rng = np.random.default_rng(int(seed))
        v = rng.normal(size=(self.__n, 3)) / np.sqrt(self.__masses)[:, None]
        if self.__movable is None:
            v -= (self.__masses @ v) / self.__masses.sum()
        else:
            v *= self.__movable[self.__rows]
        self.__t_scaled = None
        self.__atoms.velocities = self.__to_frame(v)
        now = self.temperature()
        if temperature == 0.0 or not now > 0.0:
            self.__atoms.velocities = np.zeros((self.__n, 3))
        else:
            self.__atoms.scale(math.sqrt(temperature / now))

    # -- forces ---------------------------------------------------------------

    def __compute(self, full: bool = True) -> None:
        """The forces; the energy and the virial too when full or with a
        barostat (those a calculator can leave out)."""
        pressure = full or self.__pstat or self.__msst is not None
        if self.__indenters:  # where they are at this step
            elapsed = (self.__step - self.__first) * self.__dt
            self.__atoms.indenter_at = tuple(c._at(elapsed) for c in self.__indenters)
        if self.__spins is not None and not self.__spin_device:
            self.__table = self.__with_moments(self.__table)
        energy, virial = self.__atoms.compute(
            self.__table, self.__box(), full, pressure
        )
        if self.__together and self.__spin_device:
            # the fields of the moments for the next step, as the processor
            # has them with its forces
            self.__atoms.spin_fields(self.__box())
        elif self.__together:
            self.__spins.fields = self.__atoms.mforces
        if full:
            self.__energy = energy
            self.__entropy = getattr(self.__atoms, "entropy_term", None)
            if self.__together:
                self.__spin_row = self.__spin_measures()
            elif self.__spins is not None:
                self.__spin_terms()
                self.__spin_row = self.__spins.records(self.__spin_model._offset)
        if "virial" in self.__properties and pressure:
            self.__virial = virial
        if self.__stopping is not None:
            self.__electronic_loss += self.__atoms.electronic_power * self.__dt
            if self.__exchanging:  # the loss of each atom to the electrons of its cell
                self.__electrons.take(-self.__atoms.electronic_cells * self.__dt)
        self.__computed = True

    # -- an exchange of temperatures (_tempering.py) --------------------------------

    @property
    def exchanging(self) -> tuple[float, float, tuple[int, int, float, float]]:
        """What an exchange of temperatures needs, after a step whose energy
        was computed: the potential energy with that in the indenters (eV), the
        volume of the box (Å³), and the swaps so far, which stay with the
        temperature."""
        held = sum(e for e, _ in self.__atoms.indented) if self.__indenters else 0.0
        return self.__energy + held, self.__volume(), self.__swap_counts

    def set_temperature(
        self, temperature: float, swaps: tuple[int, int, float, float]
    ) -> None:
        """The run goes on at another temperature, with the swaps made at it
        before. The velocities are scaled, and the masses of the thermostats and
        of the barostat go as the temperature while their rates stay, so that
        each has the kinetic energy that its distribution at the new temperature
        gives as likely as the old one gave the old: an exchange then depends on
        the potential energy and the volume alone."""
        before = self.__run["temperatures"][0]
        ratio = temperature / before
        self.__run = self.__run | {"temperatures": (temperature, temperature)}
        self.__target = temperature
        if self.__nh:
            self.__eta_mass *= ratio
        if self.__pstat:
            self.__p_temperature = temperature
            self.__omega_mass *= ratio
            self.__etap_mass *= ratio
        self.__atoms.scale(math.sqrt(ratio))
        self.__t_scaled = None
        self.__swap_counts = swaps

    # -- a run ---------------------------------------------------------------------

    def start(self, run: dict[str, Any], again: bool = False) -> None:
        """Sets up a run: the forces, and the variables and masses of the
        thermostat and barostat, as the fixes of LAMMPS do at its start;
        again: in its middle, for a restart."""
        ensemble = run["ensemble"]
        self.__run = run
        self.__t_scaled = None
        hugoniostat = ensemble == "nphug"
        thermostat = hugoniostat or (
            ensemble in ("nvt", "npt") and run["thermostat"] == "nose-hoover"
        )
        langevin = ensemble in ("nvt", "npt") and run["thermostat"] == "langevin"
        if (thermostat or langevin) and math.isinf(run["thermostat_damping"]):
            raise InvalidParameter(
                "thermostat_damping=math.inf frees the centroids of path integrals: "
                "it needs beads"
            )
        barostat = ensemble in ("npt", "nph", "nphug")
        if barostat and "virial" not in self.__properties:
            raise InvalidParameter(
                f"a barostat needs the virial, which "
                f"{type(self.__calculator).__name__} does not compute"
            )
        controls = run.get("controls", ())
        self.__rows_at_start = self.__rows
        self.__set_deposit(
            next((c for c in controls if isinstance(c, _controls.Deposit)), None), again
        )
        self.__set_deform(
            next((c for c in controls if isinstance(c, _controls.Deform)), None),
            barostat,
            run["barostat"],
        )
        self.__set_controls(controls, barostat)
        if (thermostat or langevin) and self.__dof < 1:
            raise InvalidParameter("a thermostat needs atoms that move")
        dt = self.timestep
        self.__dt = dt
        self.__first = self.__step
        # the time of a step, from the step where the time step last changed
        self.__atime, self.__atimestep = self.__time, self.__step
        self.__steps = run["steps"]
        self.__set_walls(tuple(c for c in controls if isinstance(c, _controls.Wall)))
        self.__set_indenters(
            tuple(c for c in controls if isinstance(c, _controls.Indenter))
        )
        self.__set_switch(
            next((c for c in controls if isinstance(c, _controls.Switch)), None),
            barostat,
        )
        self.__set_field(
            next((c for c in controls if isinstance(c, _controls._HeatField)), None)
        )
        self.__set_spins(controls, ensemble, barostat)
        self.__set_changes(
            next((c for c in controls if isinstance(c, _controls.ChangeElements)), None)
        )
        self.__set_visits(
            next((c for c in controls if isinstance(c, _controls.ExchangeAtoms)), None)
        )
        self.__set_swaps(
            next((c for c in controls if isinstance(c, _controls.SwapAtoms)), None)
        )
        self.__set_biasing(
            next((c for c in controls if isinstance(c, _controls.ForceBias)), None)
        )
        self.__keep = bool(run.get("keep_momentum", False))
        if self.__keep:
            if self.__free is not None:
                raise InvalidParameter(
                    "keep_momentum with atoms held or moved: there is no momentum "
                    "to keep"
                )
        self.__compute()
        # after the forces of the setup, which LAMMPS's fix electron/stopping
        # leaves alone
        self.__set_stopping(
            next((c for c in controls if isinstance(c, _controls.ElectronicStopping)),
                 None)
        )  # fmt: skip
        self.__set_electrons(
            next((c for c in controls if isinstance(c, _controls.TwoTemperature)),
                 None),
            run.get("electron_start"),
        )  # fmt: skip
        self.__adaptive = next(
            (c for c in controls if isinstance(c, _controls.AdaptiveTimestep)), None
        )
        if self.__adaptive is not None:
            self.__reset_dt()  # at the start of the run, as fix dt/reset
        self.__nh = thermostat
        self.__langevin = langevin
        self.__pstat = barostat
        t0, _ = run["temperatures"] if run["temperatures"] else (None, None)
        if hugoniostat:
            # the masses of the chains and of the barostat from the
            # temperature at the start, as fix nphug sets them
            t0 = self.temperature()
            if not t0 >= 1e-6:
                raise InvalidParameter(
                    "nphug needs atoms with a temperature, for the masses of its "
                    "thermostat and barostat"
                )
        # the target temperature of the chains, as the fixes of LAMMPS
        # update it: at the start of each step, after the barostat's chain
        self.__target = t0
        if thermostat:
            self.__t_freq = 1.0 / run["thermostat_damping"]
            t_target = t0
            self.__eta_dot = np.zeros(_CHAIN + 1)
            self.__eta_mass = np.full(_CHAIN, _KB * t_target / self.__t_freq**2)
            self.__eta_mass[0] *= self.__dof
            self.__eta_dotdot = np.zeros(_CHAIN)
            self.__eta_dotdot[1:] = -_KB * t_target / self.__eta_mass[1:]
        if langevin:
            self.__atoms.seed(*self.__stream(_THERMOSTAT_STREAM, run["seed"]))
            self.__gamma = 1.0 / run["thermostat_damping"]
        if barostat:
            if run["barostat"] in ("x", "y", "z") and not (
                np.array_equal(self.__rotation, np.eye(3)) and not self.__swapped
            ):
                raise InvalidParameter(
                    "a barostat along one axis needs a box whose first vector is "
                    "along x and second in the xy plane"
                )
            if thermostat or langevin:
                # the temperature of the barostat: the target of the
                # thermostat, as fix npt; with Langevin dynamics, its value
                # at the start, as fix nph with ptemp
                self.__p_temperature = t0
            else:
                now = self.temperature()
                if not now >= 1e-6:
                    raise InvalidParameter(
                        "nph needs atoms with a temperature, for the mass of "
                        "the barostat"
                    )
                self.__p_temperature = now
            if not thermostat:
                self.__target = self.__p_temperature
            self.__setup_barostat(run)
        self.__hugoniostat = hugoniostat
        if hugoniostat:
            self.__set_hugoniot(run["hugoniot"])
        if ensemble == "msst":
            self.__set_msst(run)

    def __setup_barostat(self, run: dict[str, Any]) -> None:
        h = self.__h
        b = _barostat(
            run["barostat"],
            self.__frame_pbc,
            self.__swapped,
            h,
            None if self.__deform is None else self.__deform.rates[:3] != 0.0,
        )
        if run["ensemble"] == "nphug":  # fix nphug leaves out the deviatoric stress
            b = b._replace(deviatoric=False)
        self.__b = b
        p0, p1 = (p * _GPA_TO_EV_PER_A3 for p in run["pressures"])
        self.__p_start = np.where(b.flags, p0, 0.0)
        self.__p_stop = np.where(b.flags, p1, 0.0)
        # off-diagonal targets are zero
        self.__p_start[3:] = 0.0
        self.__p_stop[3:] = 0.0
        self.__p_target = np.zeros(6)
        self.__pdim = int(b.flags[:3].sum())
        p_freq = np.where(b.flags, 1.0 / run["barostat_damping"], 0.0)
        self.__p_freq_max = float(p_freq.max())
        kt = _KB * self.__target
        self.__omega_dot = np.zeros(6)
        with np.errstate(divide="ignore"):
            self.__omega_mass = np.where(b.flags, (self.__n + 1) * kt / p_freq**2, 0.0)
        self.__etap_dot = np.zeros(_CHAIN + 1)
        self.__etap_mass = np.full(_CHAIN, kt / self.__p_freq_max**2)
        self.__etap_dotdot = np.zeros(_CHAIN)
        self.__etap_dotdot[1:] = -kt / self.__etap_mass[1:]
        # the reference box of the deviatoric stress and the fixed point of
        # the scaling, the middle of the box
        self.__vol0 = self.__volume()
        self.__h0_inv = np.linalg.inv(_upper(h))
        self.__fixedpoint = self.__lo + 0.5 * np.diag(h)
        self.__mtk_term2 = 0.0
        self.__press_target(0)
        self.__p_current = self.__couple()

    def __set_hugoniot(self, reference: Any) -> None:
        """The reference state of the Hugoniot of nphug, given or that of the
        start: the total energy, the volume and the pressure, along the axis
        of a barostat along one axis or the mean of the diagonal; and the
        density, as fix nphug sets them; the target temperature of the first
        step's barostat chain, 0.01 K, as there."""
        flags = self.__b.flags[:3]
        self.__hug_axis = int(np.flatnonzero(flags)[0]) if flags.sum() == 1 else None
        if reference is None:
            p = self.__p_current
            e0 = self.__internal_energy()
            v0 = self.__volume()
            k = self.__hug_axis
            p0 = float(p[k]) if k is not None else float(p[:3].sum() / 3.0)
        else:
            e0, v0, p0 = reference
            p0 *= _GPA_TO_EV_PER_A3
        self.__hug_reference = (float(e0), float(v0), float(p0))
        self.__rho0 = _MVV2E * float(self.__masses.sum()) / float(v0)
        self.__target = 0.01

    def __hugoniot(self) -> tuple[float, float, float]:
        """The distance from the Hugoniot in K, the shock velocity and the
        particle velocity in Å/ps, of the state now, as fix nphug gives them."""
        e0, v0, p0 = self.__hug_reference
        tensor = self.__pressure_tensor()
        k = self.__hug_axis
        p = float(tensor[k, k]) if k is not None else float(np.trace(tensor)) / 3.0
        v = self.__volume()
        e = self.__internal_energy()
        distance = (0.5 * (p + p0) * (v0 - v) + e0 - e) / (self.__dof * _KB)
        strain = 1.0 - v / v0
        shock = (
            0.0
            if strain < 1e-10 or p < p0
            else math.sqrt((p - p0) / (self.__rho0 * strain))
        )
        return distance, shock, shock * strain

    def __set_msst(self, run: dict[str, Any]) -> None:
        """The shock of a run of msst, as fix msst sets it up: the reference
        state, given or that of the start; and the share tscale of the kinetic
        energy given to the rate of the volume, against the axis."""
        if "virial" not in self.__properties:
            raise InvalidParameter(
                f"msst needs the virial, which {type(self.__calculator).__name__} "
                "does not compute"
            )
        if not (np.array_equal(self.__rotation, np.eye(3)) and not self.__swapped):
            raise InvalidParameter(
                "msst needs a box whose first vector is along x and second in the "
                "xy plane"
            )
        if self.__free is not None:
            raise InvalidParameter("msst with atoms held is not supported")
        axis = "xyz".index(run["barostat"])
        settings = run["msst"]
        reference = run["hugoniot"]
        if reference is None:
            e0 = self.__internal_energy()
            v0 = self.__volume()
            p0 = float(self.__pressure_tensor()[axis, axis])
        else:
            e0, v0, p0 = reference
            p0 *= _GPA_TO_EV_PER_A3
        msst = _Msst(
            axis,
            float(run["shock_velocity"]),
            settings,
            float(self.__masses.sum()),
            (float(e0), float(v0), float(p0)),
        )
        twice = self.__twice_kinetic()
        if twice > 0.0 and msst.tscale > 0.0:
            msst.omega = -math.sqrt(msst.tscale * msst.mass / msst.q * twice / _MVV2E)
            self.__atoms.scale(math.sqrt(1.0 - msst.tscale))
        self.__msst = msst

    def __msst_record(self) -> dict[str, float]:
        msst = self.__msst
        if msst is None:
            return {}
        k = msst.axis
        energy = self.__internal_energy()
        p = float(self.__pressure_tensor()[k, k])
        return msst.records(energy, p, self.__volume(), self.__dof)

    def __msst_remap(self, dilation: float) -> None:
        """The box scaled along the axis about its middle, its tilts kept, the
        atoms carried with it and their velocities along it scaled, as the
        remap of fix msst."""
        k = self.__msst.axis
        old, old_lo = self.__h.copy(), self.__lo.copy()
        hi = old_lo[k] + old[k, k]
        middle = 0.5 * (old_lo[k] + hi)
        new, lo = old.copy(), old_lo.copy()
        lo[k] = (old_lo[k] - middle) * dilation + middle
        new[k, k] = (hi - middle) * dilation + middle - lo[k]
        self.__atoms.remap(old_lo, old, lo, new)
        factor = np.ones(3)
        factor[k] = dilation
        self.__atoms.scale(factor)
        self.__h, self.__lo = new, lo

    def __msst_step(self, dt: float, full: bool) -> None:
        """A step of fix msst: the rate of the volume, the velocities, the box
        and the atoms over the first half, the forces, then the velocities and
        the rate of the volume over the second."""
        msst, atoms = self.__msst, self.__atoms
        k, half = msst.axis, 0.5 * dt
        volume = self.__volume()
        msst.cell(float(self.__pressure_tensor()[k, k]), volume, half)
        # the sum of the squares of the velocities half a step on, by trial
        base, axial = msst.damping(volume, atoms.speed_squares())
        msst.vsum = atoms.msst_kick(half, base, axial, k, True, _FTM2V)
        base, axial = msst.damping(volume, msst.vsum)
        atoms.msst_kick(half, base, axial, k, False, _FTM2V)
        first = volume + msst.omega * half
        self.__msst_remap(first / volume)
        atoms.drift(dt)
        second = first + msst.omega * half
        self.__msst_remap(second / first)
        self.__compute(full)
        volume = self.__volume()
        base, axial = msst.damping(volume, msst.vsum)
        atoms.msst_kick(half, base, axial, k, False, _FTM2V)
        volume = self.__volume()
        msst.cell(float(self.__pressure_tensor()[k, k]), volume, half)
        msst.position -= msst.speed * volume / msst.v0 * dt

    def __hugoniot_record(self) -> dict[str, float]:
        if not self.__hugoniostat:
            return {}
        distance, shock, particle = self.__hugoniot()
        return {
            "hugoniot": distance,
            "shock_velocity": shock,
            "particle_velocity": particle,
        }

    def __set_deform(self, deform: Any, barostat: bool, style: str) -> None:
        """The box at the start of a deformation, as fix deform takes it."""
        self.__deform = deform
        if deform is None:
            return
        if not (np.array_equal(self.__rotation, np.eye(3)) and not self.__swapped):
            raise InvalidParameter(
                "a deformation needs a box whose first vector is along x and second "
                "in the xy plane"
            )
        if deform.kind == "true" and deform.rates[3:].any():
            raise InvalidParameter("tilts deform at engineering rates only")
        deform._periodic(self.__pbc)
        if barostat:
            if style not in ("iso", "aniso") or deform.rates[3:].any():
                raise InvalidParameter(
                    'a barostat with a deformation needs "iso" or "aniso" and no shear'
                )
            if (deform.rates[:3] != 0.0).all():
                raise InvalidParameter("the deformation leaves the barostat no length")
            sheet = bool(self.__pbc[:2].all() and not self.__pbc[2])
            if sheet:
                raise InvalidParameter(
                    "a deformed sheet with a barostat is not supported"
                )
        h = self.__h
        self.__deform_lo = self.__lo.copy()
        self.__deform_hi = self.__lo + np.diag(h)
        self.__deform_tilt = np.array([h[2, 1], h[2, 0], h[1, 0]])

    def __apply_deform(self, step: int) -> None:
        """The box of the deformation at the end of a step, and the atoms
        carried with it: the targets of fix deform, linear in the steps of
        the run for its rates of length and of tilt, exponential for true
        rates of length."""
        d = self.__deform
        done = step - self.__first
        delta = done / self.__steps if done else 0.0
        span = self.__steps * self.__dt  # the time of the whole run
        old, old_lo = self.__h.copy(), self.__lo.copy()
        lo, hi = old_lo.copy(), old_lo + np.diag(old)
        lo0, hi0 = self.__deform_lo, self.__deform_hi
        for i in range(3):
            rate = d.rates[i]
            if rate == 0.0:
                continue
            if d.kind == "true":
                shift = 0.5 * ((hi0[i] - lo0[i]) * math.exp(rate * done * self.__dt))
                lo[i] = 0.5 * (lo0[i] + hi0[i]) - shift
                hi[i] = 0.5 * (lo0[i] + hi0[i]) + shift
            else:
                shift = 0.5 * span * rate * (hi0[i] - lo0[i])
                lo[i] = lo0[i] + delta * ((lo0[i] - shift) - lo0[i])
                hi[i] = hi0[i] + delta * ((hi0[i] + shift) - hi0[i])
        # the tilts yz, xz and xy; the lengths across which they grow
        tilt = np.array([old[2, 1], old[2, 0], old[1, 0]])
        across = np.array([hi0[2] - lo0[2], hi0[2] - lo0[2], hi0[1] - lo0[1]])
        for k in range(3):
            rate = d.rates[3 + k]
            if rate != 0.0:
                start = self.__deform_tilt[k]
                tilt[k] = start + delta * ((start + span * rate * across[k]) - start)
        lengths = hi - lo
        new = np.array(
            [
                [lengths[0], 0.0, 0.0],
                [tilt[2], lengths[1], 0.0],
                [tilt[1], tilt[0], lengths[2]],
            ]
        )
        self.__atoms.remap(old_lo, old, lo, new)
        self.__h, self.__lo = new, lo

    def __set_controls(self, controls: tuple, barostat: bool) -> None:
        """The free components, prescribed velocities, added forces and
        watched groups of the controls of a run; the velocities of the
        components they set, set now."""
        n = self.__ever
        if not controls:
            self.__reset_controls()
            return
        free = (
            np.ones((n, 3), dtype=bool)
            if self.__movable is None
            else self.__movable.copy()
        )
        prescribed = np.zeros((n, 3))
        added = np.zeros((n, 3))
        moves, watched, baths, bathed = [], [], [], []
        moved = adds = False
        for control in controls:
            mask = getattr(control, "mask", None)
            if mask is not None:
                mask = self.__spread(mask)
            if isinstance(control, _controls.Hold):
                free[mask] &= ~control.axes
            elif isinstance(control, _controls.Langevin):
                damping = (
                    control.damping
                    if control.damping is not None
                    else 100 * self.timestep
                )
                baths.append((control, damping))
                bathed.append(mask)
            elif isinstance(
                control,
                (
                    _controls.Deform,
                    _controls.AdaptiveTimestep,
                    _controls.Switch,
                    _controls.Wall,
                    _controls.Indenter,
                    _controls.ElectronicStopping,
                    _controls.TwoTemperature,
                    _controls.SpinLangevin,
                    _controls.SwapAtoms,
                    _controls.ChangeElements,
                    _controls.ExchangeAtoms,
                    _controls.ForceBias,
                    _controls.Deposit,
                    _controls._HeatField,
                ),
            ):
                continue
            elif isinstance(control, _controls.Move):
                free[mask] = False
                prescribed[mask] = control.velocity
                moved = moved or bool(control.mask.any())
                moves.append(control.name)
                watched.append(mask)
            else:
                added[mask] += control.force
                adds = True
        if barostat and moved:
            raise InvalidParameter(
                "a barostat with atoms moved by a Move is not supported"
            )
        self.__free = None if free.all() else free
        self.__dof = self.__freedoms()
        atoms = self.__atoms
        atoms.set_controls(
            self.__free,
            self.__to_frame(prescribed) if prescribed.any() else None,
            self.__to_frame(added) if adds else None,
            tuple(watched),
            tuple(
                (mask, *self.__stream(_BATH_STREAM, control.seed))
                for mask, (control, _) in zip(bathed, baths)
            ),
        )
        self.__prescribed = bool(prescribed.any())
        self.__moves = tuple(moves)
        self.__baths = tuple(baths)
        self.__heat = [0.0] * len(baths)
        atoms.restrict()
        self.__computed = False
        self.__controlled = True

    def __freedoms(self) -> int:
        """The directions in which the atoms move freely, less 3 for the
        center of mass when all do."""
        if self.__free is None:
            return 3 * self.__n - 3
        return int(self.__free[self.__rows].sum())

    def __spread(self, values: np.ndarray, fill: Any = False) -> np.ndarray:
        """Values of the atoms, in their rows of an array of all the atoms
        there have been, fill for those that left."""
        if self.__ever == self.__n:
            return values
        out = np.full((self.__ever, *values.shape[1:]), fill, dtype=values.dtype)
        out[self.__rows] = values
        return out

    def __reset_controls(self) -> None:
        self.__controlled = False
        self.__free = self.__movable
        self.__dof = self.__freedoms()
        self.__moves = ()
        self.__baths = ()
        self.__heat = []
        self.__prescribed = False
        self.__atoms.clear_controls()

    def __stream(self, stream: int, seed: int | None) -> tuple[int, int]:
        """The seed of a stream of the random numbers of a run and the draws
        already made of it: a seed that was given goes on where the last run
        with it stopped, so that the noise of consecutive runs is one
        sequence, as a fix of LAMMPS keeps its own; for None a new seed."""
        if seed is None:
            return self.__atoms._agreed(secrets.randbits(63)), 0
        key = (stream, int(seed))
        if key not in self.__given:
            self.__given.append(key)
        return key[1], self.__noise.get(key, 0)

    def __drawn(self) -> None:
        """The draws the run made of the seeds that were given, kept for the
        next run. Baths of one seed in a run draw the same numbers of the
        sequence, each for its own atoms."""
        (seed, draws), baths = self.__atoms.drawn()
        made = [(_THERMOSTAT_STREAM, seed, draws)]
        made += [(_BATH_STREAM, seed, draws) for seed, draws in baths]
        made.append((_ELECTRON_STREAM, self.__electron_seed, self.__electron_draws))
        if self.__spins is not None:
            seed, draws, kicks = self.__spins.drawn()
            made += [
                (_spins._SPIN_STREAM, seed, draws),
                (_spins._SIZE_STREAM, seed, kicks),
            ]
        if self.__swapping is not None:
            batches = (
                self.__swap_drawn if self.__swaps is None else self.__swaps.batches
            )
            made.append((_SWAP_STREAM, self.__swap_seed, batches))
        if self.__changing is not None:
            made.append((_CHANGE_STREAM, self.__changes.seed, self.__changes.batches))
        if self.__visiting is not None:
            made.append((_EXCHANGE_STREAM, self.__visits.seed, self.__visits.rounds))
        if self.__biasing is not None:
            made.append((_FORCE_BIAS_STREAM, self.__bias_seed, self.__bias_drawn))
        if self.__depositing is not None:
            made.append((_DEPOSIT_STREAM, self.__deposit_seed, self.__deposit_events))
        for stream, seed, draws in made:
            if (stream, seed) in self.__given:
                self.__noise[stream, seed] = max(
                    draws, self.__noise.get((stream, seed), 0)
                )
        self.__given = []

    def finish(self) -> None:
        self.__drawn()
        self.__run = {}
        self.__deform = None
        self.__adaptive = None
        self.__walls = ()
        self.__hugoniostat = False
        self.__msst = None
        self.__indenters = ()
        self.__atoms.indenters = ()
        if self.__switch is not None:
            self.__atoms.set_switch(False)
            self.__switch = None
        if self.__heating:
            self.__atoms.set_field(None)
            self.__heating = False
        if self.__stopping is not None:
            self.__atoms.set_stopping(None)
            self.__stopping = None
        if self.__exchanging:  # the grid kept for the next run
            self.__atoms.set_electrons(None)
            self.__exchanging = False
        self.__spin_bath = None
        self.__swapping = self.__swaps = self.__swap_mask = None
        self.__changing = self.__changes = None
        self.__visiting = self.__visits = self.__visitors = None
        if self.__biased:
            self.__atoms.set_force_bias(None)
            self.__biased = False
        self.__biasing = self.__bias_mask = None
        self.__depositing = None
        if self.__controlled:
            self.__reset_controls()

    def advance(self, count: int) -> None:
        # the energy and the virial at the last step, for a record after it, and
        # before atoms arrive or a ForceBias moves them, for what that adds
        for k in range(count):
            after = self.__step + 1
            self.__one_step(
                k == count - 1 or self.__arriving(after) or self.__moving_now(after)
            )

    @property
    def __touched(self) -> bool:
        """Whether something besides the thermostat changes the velocities, or
        the atoms, between its half steps of two steps."""
        return bool(
            self.__pstat
            or self.__prescribed
            or self.__baths
            or self.__exchanging
            or self.__swapping is not None
            or self.__changing is not None
            or self.__visiting is not None
            or self.__deform is not None
            or self.__depositing is not None
        )

    # -- one step ------------------------------------------------------------------

    def __fraction(self, step: int) -> float:
        done = step - self.__first
        return done / self.__steps if done else 0.0

    def __t_target(self, step: int) -> float:
        t0, t1 = self.__run["temperatures"]
        return t0 + self.__fraction(step) * (t1 - t0)

    def __one_step(self, full: bool = True) -> None:
        if self.__arriving(self.__step):
            self.__deposit()
        self.__step += 1
        step = self.__step
        dt = self.__dt
        if self.__msst is not None:  # its own integrator, as fix msst
            self.__msst_step(dt, full)
            self.__time = self.__atime + (step - self.__atimestep) * dt
            return
        if self.__switch is not None:  # at the start of the step, as fix ti/spring
            self.__atoms.weight = self.__switch.weight(
                (step - self.__first) / self.__steps
            )
        if self.__langevin:
            self.__ornstein_uhlenbeck(step)
        if self.__baths:
            self.__bathe(step)
        if self.__exchanging:
            self.__exchange(True)
        if self.__pstat:
            self.__nhc_press()
        if self.__nh:
            # the last step ended as this one begins, with half a step of the
            # chain, which knows the temperature after it
            now = self.__t_scaled
            if now is None:
                now = self.temperature()
            if self.__hugoniostat:  # the temperature that brings it to the Hugoniot
                self.__target = now + self.__hugoniot()[0]
            else:
                self.__target = self.__t_target(step)
            self.__t_current = now
            self.__nhc_temp()
        if self.__pstat:
            self.__p_current = self.__couple()
            self.__press_target(step)
            self.__omega_dot_update()
            self.__v_press()
        spins = self.__spins is not None and not self.__together
        if self.__together:
            # all the moments at once in the middle of the move of the atoms
            self.__atoms.kick(0.5 * dt * _FTM2V)
            if self.__pstat:
                self.__remap()
            self.__atoms.drift(0.5 * dt)
            self.__spin_together(step)
            self.__atoms.drift(0.5 * dt)
            if self.__pstat:
                self.__remap()
            self.__spin_jolt(step)
        elif self.__pstat:
            self.__atoms.kick(0.5 * dt * _FTM2V)
            if spins:
                self.__spin_half(step)
            self.__remap()
            self.__atoms.drift(dt)
            self.__remap()
        elif spins:
            # half a step of the moments before the atoms move and half
            # after, between the halves of the velocities, as fix nve/spin
            self.__atoms.kick(0.5 * dt * _FTM2V)
            self.__spin_half(step)
            self.__atoms.drift(dt)
        else:
            self.__atoms.kick_drift(0.5 * dt * _FTM2V, dt)
        if self.__walls:  # after the atoms moved, as fix wall/reflect
            elapsed = (step - self.__first) * dt
            for normal, offset, speed in self.__walls:
                self.__atoms.reflect(normal, offset + speed * elapsed, speed)
        if spins:
            self.__spin_fresh = self.__spin_fresh and self.__spins.fixed
            self.__spin_half(step)
        # nphug needs the energy of every step
        self.__compute(full or self.__hugoniostat)
        self.__atoms.kick(0.5 * dt * _FTM2V)
        if self.__pstat:
            self.__v_press()
            self.__p_current = self.__couple()
            self.__omega_dot_update()
        if self.__nh:
            self.__t_current = self.temperature()
            self.__nhc_temp()
            self.__t_scaled = None if self.__touched else self.__t_current
        if self.__pstat:
            self.__nhc_press()
        if self.__langevin:
            self.__ornstein_uhlenbeck(step)
        if self.__baths:
            self.__bathe(step)
        if self.__exchanging:  # then the heat of the electrons, as fix ttm
            self.__exchange(False)
            # the cells that hold electrons, of the atoms where they are now
            self.__electrons.switch(self.__atoms.electron_counts())
            self.__electrons.diffuse(dt)
        if (
            self.__swapping is not None
            and (step - self.__first) % self.__swapping.every == 0
        ):
            self.__swap(step, full)
        if (
            self.__changing is not None
            and (step - self.__first) % self.__changing.every == 0
        ):
            self.__change(step, full)
        visited = (
            self.__visiting is not None
            and (step - self.__first) % self.__visiting.every == 0
            and self.__visit(step, full)
        )
        if self.__moving_now(step):
            self.__bias_now(step)
        if self.__deform is not None:
            self.__apply_deform(step)  # at the end of the step, as fix deform 1
            self.__spin_fresh = False
        self.__time = self.__atime + (step - self.__atimestep) * dt
        if self.__adaptive is not None and (
            visited or step % self.__adaptive.every == 0
        ):
            self.__reset_dt()
        if self.__depositing is not None and step == self.__first + self.__steps:
            self.__deposit(arrive=False)

    def __reset_dt(self) -> None:
        """The time step of the fastest atom within the bounds, as fix
        dt/reset at the end of a step; the time goes on from this step."""
        a = self.__adaptive
        dt = self.__atoms.step_limit(a.max_distance)
        if a.min_timestep is not None:
            dt = max(dt, a.min_timestep)
        dt = min(dt, self.timestep if a.max_timestep is None else a.max_timestep)
        if dt != self.__dt:
            self.__atime, self.__atimestep = self.__time, self.__step
            self.__dt = dt

    def __ornstein_uhlenbeck(self, step: int) -> None:
        """Friction and noise for half a step."""
        target = self.__t_target(step)
        c1 = math.exp(-0.5 * self.__gamma * self.__dt)
        c2, kt = math.sqrt(1.0 - c1 * c1), _KB * target * _FTM2V
        if self.__keep:
            self.__atoms.langevin(c1, c2, kt, True)
        else:
            self.__atoms.langevin(c1, c2, kt)

    def __bathe(self, step: int) -> None:
        """Friction and noise of each bath for half a step, the heat it
        gives counted."""
        fraction = self.__fraction(step)
        for k, (control, damping) in enumerate(self.__baths):
            t0, t1 = control.temperature
            kt = _KB * (t0 + fraction * (t1 - t0)) * _FTM2V
            c1 = math.exp(-0.5 * self.__dt / damping)
            self.__heat[k] += self.__atoms.bath(k, c1, math.sqrt(1.0 - c1 * c1), kt)

    def __nhc_temp(self) -> None:
        """Half a step of the chain of thermostats on the atoms."""
        dt = self.__dt
        dt4, dt8 = 0.25 * dt, 0.125 * dt
        kt = _KB * self.__target
        eta_dot, eta_dotdot, mass = self.__eta_dot, self.__eta_dotdot, self.__eta_mass
        if not self.__hugoniostat:  # fix nphug keeps the masses of its start
            mass[0] = self.__dof * kt / self.__t_freq**2
            mass[1:] = kt / self.__t_freq**2
        ke_target = self.__dof * kt
        kecurrent = self.__dof * _KB * self.__t_current
        eta_dotdot[0] = (kecurrent - ke_target) / mass[0]
        for i in range(_CHAIN - 1, 0, -1):
            expfac = math.exp(-dt8 * eta_dot[i + 1])
            eta_dot[i] = (eta_dot[i] * expfac + eta_dotdot[i] * dt4) * expfac
        expfac = math.exp(-dt8 * eta_dot[1])
        eta_dot[0] = (eta_dot[0] * expfac + eta_dotdot[0] * dt4) * expfac
        factor = math.exp(-0.5 * dt * eta_dot[0])
        self.__atoms.scale(factor)
        if self.__prescribed:
            self.__atoms.restrict()  # the moved atoms keep their velocities
        self.__t_current *= factor * factor
        eta_dotdot[0] = (self.__dof * _KB * self.__t_current - ke_target) / mass[0]
        eta_dot[0] = (eta_dot[0] * expfac + eta_dotdot[0] * dt4) * expfac
        for i in range(1, _CHAIN):
            expfac = math.exp(-dt8 * eta_dot[i + 1])
            eta_dotdot[i] = (mass[i - 1] * eta_dot[i - 1] ** 2 - kt) / mass[i]
            eta_dot[i] = (eta_dot[i] * expfac + eta_dotdot[i] * dt4) * expfac

    def __nhc_press(self) -> None:
        """Half a step of the chain of thermostats on the barostat."""
        dt = self.__dt
        dt4, dt8 = 0.25 * dt, 0.125 * dt
        b = self.__b
        kt = _KB * self.__target
        omega_dot, omega_mass = self.__omega_dot, self.__omega_mass
        etap_dot, etap_dotdot, mass = (
            self.__etap_dot,
            self.__etap_dotdot,
            self.__etap_mass,
        )
        kecurrent = float(np.sum(omega_mass[b.flags] * omega_dot[b.flags] ** 2))
        lkt = kt if b.style == "iso" else int(b.flags.sum()) * kt
        etap_dotdot[0] = (kecurrent - lkt) / mass[0]
        for i in range(_CHAIN - 1, 0, -1):
            expfac = math.exp(-dt8 * etap_dot[i + 1])
            etap_dot[i] = (etap_dot[i] * expfac + etap_dotdot[i] * dt4) * expfac
        expfac = math.exp(-dt8 * etap_dot[1])
        etap_dot[0] = (etap_dot[0] * expfac + etap_dotdot[0] * dt4) * expfac
        factor = math.exp(-0.5 * dt * etap_dot[0])
        omega_dot[b.flags] *= factor
        kecurrent = float(np.sum(omega_mass[b.flags] * omega_dot[b.flags] ** 2))
        etap_dotdot[0] = (kecurrent - lkt) / mass[0]
        etap_dot[0] = (etap_dot[0] * expfac + etap_dotdot[0] * dt4) * expfac
        for i in range(1, _CHAIN):
            expfac = math.exp(-dt8 * etap_dot[i + 1])
            etap_dotdot[i] = (mass[i - 1] * etap_dot[i - 1] ** 2 - kt) / mass[i]
            etap_dot[i] = (etap_dot[i] * expfac + etap_dotdot[i] * dt4) * expfac

    def __couple(self) -> np.ndarray:
        """The pressures the barostat compares with its targets, as the
        components xx, yy, zz, yz, xz, xy."""
        b = self.__b
        tensor = self.__pressure_tensor()
        diagonal = np.diag(tensor).copy()
        if b.style == "iso" or b.couple == "xyz":
            diagonal[:] = diagonal.mean()
        elif b.couple == "xy":
            diagonal[:2] = diagonal[:2].mean()
        elif b.couple == "xz":
            diagonal[[0, 2]] = diagonal[[0, 2]].mean()
        elif b.couple == "yz":
            diagonal[1:] = diagonal[1:].mean()
        out = np.zeros(6)
        out[:3] = diagonal
        out[3:] = [tensor[1, 2], tensor[0, 2], tensor[0, 1]]
        if not np.isfinite(out).all():
            raise CalculationFailed("the pressure is not finite: the run is unstable")
        return out

    def __press_target(self, step: int) -> None:
        b = self.__b
        fraction = self.__fraction(step)
        target = self.__p_start + fraction * (self.__p_stop - self.__p_start)
        self.__p_target[:3] = np.where(b.flags[:3], target[:3], self.__p_target[:3])
        self.__p_hydro = (
            float(self.__p_target[:3][b.flags[:3]].sum()) / self.__pdim
            if self.__pdim
            else 0.0
        )
        if b.style == "tri":
            self.__p_target[3:] = target[3:]
        if b.deviatoric:
            # sigma = V0 h0^-1 (P_target - P_hydro) h0^-T
            m = _symmetric(self.__p_target) - self.__p_hydro * np.eye(3)
            a = self.__h0_inv
            self.__sigma = self.__vol0 * (a @ m @ a.T)

    def __omega_dot_update(self) -> None:
        """Half a step of the velocities of the box."""
        b = self.__b
        n = self.__n
        volume = self.__volume()
        omega_dot, mass = self.__omega_dot, self.__omega_mass
        fdev = np.zeros(6)
        if b.deviatoric:
            hu = _upper(self.__h)
            fdev = _voigt(hu @ self.__sigma @ hu.T)
        if b.style == "iso":
            mtk_term1 = self.__dof * _KB * self.temperature() / (self.__pdim * n)
        else:
            mvv = np.diag(self.__mvv())
            mtk_term1 = float(mvv[b.flags[:3]].sum()) / (self.__pdim * n)
        half = 0.5 * self.__dt
        for i in range(3):
            if b.flags[i]:
                force = (self.__p_current[i] - self.__p_hydro) * volume / mass[i]
                force += mtk_term1 / mass[i] - fdev[i] / mass[i]
                omega_dot[i] += force * half
        self.__mtk_term2 = (
            float(omega_dot[:3][b.flags[:3]].sum()) / (self.__pdim * n)
            if self.__pdim
            else 0.0
        )
        if b.style == "tri":
            for i in range(3, 6):
                if b.flags[i]:
                    force = self.__p_current[i] * volume / mass[i] - fdev[i] / mass[i]
                    omega_dot[i] += force * half

    def __v_press(self) -> None:
        """Half a step of the scaling of the velocities by the barostat."""
        w = self.__omega_dot
        factor = np.exp(-0.25 * self.__dt * (w[:3] + self.__mtk_term2))
        self.__atoms.scale(factor)
        if self.__b.style == "tri":
            self.__atoms.shear(0.5 * self.__dt, w)
        self.__atoms.scale(factor)
        if self.__free is not None:
            self.__atoms.restrict()

    def __remap(self) -> None:
        """Half a step of the box, the atoms scaled with it."""
        b = self.__b
        w = self.__omega_dot
        dto = 0.5 * self.__dt
        old = self.__h.copy()
        old_lo = self.__lo.copy()
        # the components of LAMMPS: h0 h1 h2 the lengths, h3 yz, h4 xz, h5 xy
        hv = [old[0, 0], old[1, 1], old[2, 2], old[2, 1], old[2, 0], old[1, 0]]
        lo = old_lo.copy()
        hi = old_lo + np.diag(old)

        def tilts() -> None:
            if b.flags[4]:
                e = math.exp(dto / 8 * w[0])
                hv[4] = (hv[4] * e + dto / 4 * (w[5] * hv[3] + w[4] * hv[2])) * e
            if b.flags[3]:
                e = math.exp(dto / 4 * w[1])
                hv[3] = (hv[3] * e + dto / 2 * (w[3] * hv[2])) * e
            if b.flags[5]:
                e = math.exp(dto / 4 * w[0])
                hv[5] = (hv[5] * e + dto / 2 * (w[5] * hv[1])) * e
            if b.flags[4]:
                e = math.exp(dto / 8 * w[0])
                hv[4] = (hv[4] * e + dto / 4 * (w[5] * hv[3] + w[4] * hv[2])) * e

        if b.style == "tri":
            tilts()
        for i in range(3):
            if b.flags[i]:
                e = math.exp(dto * w[i])
                f = self.__fixedpoint[i]
                lo[i] = (lo[i] - f) * e + f
                hi[i] = (hi[i] - f) * e + f
                if i == 1 and b.scale[2]:
                    hv[5] *= e
                if i == 2:
                    if b.scale[1]:
                        hv[4] *= e
                    if b.scale[0]:
                        hv[3] *= e
        if b.style == "tri":
            tilts()
        lengths = hi - lo
        new = np.array(
            [
                [lengths[0], 0.0, 0.0],
                [hv[5], lengths[1], 0.0],
                [hv[4], hv[3], lengths[2]],
            ]
        )
        self.__atoms.remap(old_lo, old, lo, new)
        self.__h = new
        self.__lo = lo
