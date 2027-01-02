# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The magnetic moments of the atoms in MDAPY's dynamics: their directions,
turned about the fields they feel while the atoms move.

A moment of m Bohr magnetons along e turns as de/dt = w x e with
w = (g / hbar) (-dE/dm), g = 2: its Larmor precession in the field -dE/dm
that the exchange with its neighbors, an easy axis and a magnetic field make.
A step of the dynamics holds two half steps of the moments, before and after
the atoms move, between the two halves of the change of the velocities, the
splitting of Omelyan, Mryglod and Folk, Phys. Rev. Lett. 86, 898 (2001) that
LAMMPS's fix nve/spin follows (Tranchida et al., J. Comput. Phys. 372, 406
(2018)): each half step turns the moments one after the other for a quarter
of the time step, then again in the opposite order, each about the field of
the others as they are at that moment. The sizes of the moments stay.

A turn about a field that does not change with the moment itself, that of
the exchange and of a magnet, is the exact motion of the moment and keeps
its energy. The pull of an easy axis and the damping of a bath change with
the moment while it turns: their rate is taken at the middle of the turn,
which runs backward as forward and keeps the dynamics of second order.
LAMMPS takes it at the start, which loses energy in proportion to the time
step.

With a bath (controls.SpinLangevin) a moment turns about
(w - alpha w x e + eta) / (1 + alpha²): the damping of Gilbert, which turns
it toward its field, and a random field eta, new for every turn, of variance
2 alpha (1 + alpha²) k T g / (m hbar) over the time of the turn in each
direction, which keeps the moments at the temperature T (Brown, Phys. Rev.
130, 1677 (1963); the bath of LAMMPS's fix langevin/spin, with the size of
the moment).

That scheme needs the energy as pairs of moments, which a SpinHamiltonian
gives. With any other calculator that gives the fields -dE/dm of the
moments (``mforces``), or when the sizes of the moments change, all the
moments move together once in a time step, between two halves of the move
of the atoms (Spins.together): about the field at the middle of their turn,
which a first turn about the field at its start finds (the semi-implicit
scheme of Mentink et al., J. Phys.: Condens. Matter 22, 176001 (2010)) and
further turns about the field at the middle found so far bring to the
implicit midpoint rule: an evaluation of the calculator for each, until the
middle settles. Each starts from the last three middles mixed (Anderson, J.
ACM 12, 547 (1965)), which takes two to six of them, more for a longer time
step, and fewer than taking the last alone. Only the part of the field
across a moment turns it: the part along it, the slope of the energy with
its size, is no torque, and left in it would turn the moment about an axis
that is its own direction only at the start. The sizes change with the bath
of Ma and Dudarev, Phys. Rev. B 86, 054416 (2012): dm/dt = gamma h + xi,
the moment as a vector moved by the field h = -dE/dm and by a random motion
of variance 2 gamma k T in a unit of time in each direction, before the
turn. A motion of the three components of m alike keeps the moments at
exp(-E / k T) in the volume d³m, where a moment of size m has the weight
m² exp(-E / k T), with no term for that m²: it is the volume of the shell.
Half of the random part of a step is added before the fields of the end of
the step are computed and half after, with the move by those fields in the
next step: the scheme of Leimkuhler and Matthews (Appl. Math. Res. Express
2013, 34), whose averages are right to the second order of the time step
with one field in a step. The turn of the moments comes between the halves
of two different random numbers, never between those of one."""

import math
import warnings
from typing import Any

import numpy as np

from mdapy import _core, units
from mdapy.calculators._base import MFORCES
from mdapy.calculators._overlay import Overlay
from mdapy.calculators._spin import SpinHamiltonian, _split, _Terms
from mdapy.errors import InvalidParameter

# eV ps
HBAR = units.PLANCK / (2.0 * math.pi)
# the g-factor of the moment of a spin
G = 2.0
_KB = units.BOLTZMANN
# whether a moment turns by the Cayley transform of its rotation, by
# 2 atan(|w| h / 2) and not by |w| h, as LAMMPS's fix nve/spin
CAYLEY = False
# the most passes that find the rate of a moment at the middle of its turn,
# where the rate changes with the moment itself (an easy axis, damping); 0
# takes it at the start of the turn, as LAMMPS, which loses energy in
# proportion to the time step
PASSES = 50
# of the random fields (0 to 4 are those of the atoms, _integrator.py)
_SPIN_STREAM = 5
# of the random motion that changes the sizes of the moments
_SIZE_STREAM = 6
# whether all the moments move together, the scheme of calculators other than
# one SpinHamiltonian and of moments whose sizes change, also where the
# sweeps would do: for the tests that compare the two
TOGETHER = False
# the turns about the field at the middle of the turn, each an evaluation of
# the calculator, go on until no moment at the middle moves by more than
# SETTLED (Bohr magnetons) from one to the next, MOST of them at the most. One
# alone, the scheme of Mentink et al., warms moments that the exchange of iron
# turns by 0.3 rad in a time step of 1 fs by 20 meV per atom and ps
SETTLED = 1e-5
MOST = 20
# on the processor the moments turn in the order of the atoms; with a
# distance in Å here, in the order of the checkerboard of cells that wide, as
# on the GPU with the cutoff of the moments and the skin, for the tests that
# compare the two
BOARD: float | None = None


def checkerboard(
    positions: np.ndarray, h: np.ndarray, lo: np.ndarray, pbc: Any, reach: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The order in which the GPU turns the moments: the box h (rows, origin
    lo) cut into cells at least reach wide along each vector, an even number
    of them along a periodic one, or one where the box is thinner than twice
    the reach; each cell takes one of eight colors by whether its number
    along each vector is odd, so that atoms of two cells of a color are
    further apart than reach. The atoms (N,) int64 by color, then cell, then
    index; where each cell that holds atoms starts among them, and a last
    entry N; where each of the eight colors starts among those cells, (9,)."""
    h = np.asarray(h, dtype=float)
    volume = abs(float(np.linalg.det(h)))
    counts = np.ones(3, dtype=np.int64)
    for k in range(3):
        normal = np.cross(h[(k + 1) % 3], h[(k + 2) % 3])
        thick = volume / math.sqrt(float(normal @ normal))
        if pbc[k]:
            counts[k] = max(1, 2 * int(thick / (2.0 * reach)))
        else:
            counts[k] = max(1, int(thick / reach))
    s = (np.asarray(positions, dtype=float) - lo) @ np.linalg.inv(h)
    periodic = np.array([bool(q) for q in pbc])
    s[:, periodic] -= np.floor(s[:, periodic])
    # atoms beyond an open side belong to its last cell
    at = np.clip(np.floor(s * counts).astype(np.int64), 0, counts - 1)
    cells = int(counts.prod())
    key = (at % 2) @ np.array([1, 2, 4]) * cells + (
        at[:, 0] + counts[0] * (at[:, 1] + counts[1] * at[:, 2])
    )
    order = np.argsort(key, kind="stable").astype(np.int64)
    key = key[order]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    starts = np.r_[first, len(order)].astype(np.int64)
    colors = np.searchsorted(key[first] // cells, np.arange(9)).astype(np.int64)
    return order, starts, colors


def model_of(calculator: Any) -> SpinHamiltonian | None:
    """The SpinHamiltonian of a calculator, itself or among those of an
    Overlay, or None."""
    if isinstance(calculator, SpinHamiltonian):
        return calculator
    if not isinstance(calculator, Overlay):
        return None
    found = [m for m in map(model_of, calculator.calculators) if m is not None]
    if len(found) > 1:
        raise InvalidParameter(
            "the dynamics of the moments takes one SpinHamiltonian, not "
            f"{len(found)} in an Overlay"
        )
    return found[0] if found else None


def sources(calculator: Any) -> list[Any]:
    """The calculators that give the fields of the moments, ``mforces``: the
    calculator itself or those of an Overlay."""
    if isinstance(calculator, Overlay):
        return [c for part in calculator.calculators for c in sources(part)]
    return [calculator] if MFORCES in calculator.implemented else []


def _turned(
    base: np.ndarray,
    at: np.ndarray,
    fields: np.ndarray,
    half: float,
    damping: float,
    noise: np.ndarray | None,
) -> np.ndarray:
    """The moments base (N, 3) turned for twice the time half in ps about
    the fields (N, 3) in eV per Bohr magneton that were computed with the
    moments at: m' = m + a x (m + m'), a = half w, w the rate (g / hbar)
    times the part of the field across the moment at, with the damping of
    Gilbert and the noise (N, 3) in rad/ps of a bath, or None. The sizes
    stay to rounding."""
    size2 = np.einsum("ij,ij->i", at, at)
    scale = np.zeros(len(at))
    has = size2 > 0.0
    scale[has] = 1.0 / np.sqrt(size2[has])
    e = at * scale[:, None]
    w = (G / HBAR) * fields
    if damping != 0.0 or noise is not None:
        w = w - damping * np.cross(w, e)
        if noise is not None:
            w = w + noise
        w /= 1.0 + damping * damping
    w -= np.einsum("ij,ij->i", w, e)[:, None] * e
    a = half * w
    y = base + np.cross(a, base)
    return (y + np.cross(a, y) + a * np.einsum("ij,ij->i", a, y)[:, None]) / (
        1.0 + np.einsum("ij,ij->i", a, a)
    )[:, None]


def _middle(base: np.ndarray, new: np.ndarray) -> np.ndarray:
    """(N, 3) the moments at the middle of a turn from base to new, with
    the sizes of base: the mean of the two is shorter, and a calculator
    asked there would see moments of other sizes."""
    middle = base + new
    size2 = np.einsum("ij,ij->i", middle, middle)
    scale = np.ones(len(base))
    has = size2 > 0.0
    scale[has] = np.sqrt(np.einsum("ij,ij->i", base, base)[has] / size2[has])
    return middle * scale[:, None]


def mixture(products: Any) -> tuple[float, float, float]:
    """The weights, which add to 1, of the last three middles found, the
    newest first, in the next one tried: those that make the smallest rest
    of the three rests r, how far each middle lay from the one tried, from
    their products (r0 r0, r0 r1, r0 r2, r1 r1, r1 r2, r2 r2), 0 for those
    not there yet."""
    r00, r01, r02, r11, r12, r22 = (float(p) for p in products)
    if r11 == 0.0:
        return 1.0, 0.0, 0.0
    # in the differences r0 - r1 and r1 - r2
    a11, b1 = r00 - 2.0 * r01 + r11, r00 - r01
    if not a11 > 0.0:
        return 1.0, 0.0, 0.0
    if r22 > 0.0:
        a12, a22, b2 = r01 - r02 - r11 + r12, r11 - 2.0 * r12 + r22, r01 - r02
        det = a11 * a22 - a12 * a12
        if det > 1e-8 * a11 * a22:
            c1, c2 = (b1 * a22 - b2 * a12) / det, (b2 * a11 - b1 * a12) / det
            return 1.0 - c1, c1 - c2, c2
    c1 = b1 / a11
    return 1.0 - c1, c1, 0.0


def unsettled() -> None:
    """Warns of moments whose middle did not settle in MOST turns."""
    warnings.warn(
        f"the turn of the magnetic moments did not settle in {MOST} computations of "
        "their fields: the fields turn them too far in a time step, take a shorter one",
        UserWarning,
        stacklevel=2,
    )


class Spins:
    """The directions and sizes of the moments of all the atoms, the terms
    of their energy at the places of the atoms now, and their bath."""

    def __init__(self, magmoms: np.ndarray):
        e, m = _split(np.array(magmoms, dtype=float))
        self.directions = np.ascontiguousarray(e)
        self.sizes = m
        has = m > 0
        # rad/(ps eV): how fast a pull -dE/de turns the moment
        self.rates = np.zeros(len(m))
        self.rates[has] = G / (HBAR * m[has])
        self.count = int(has.sum())
        self.terms: _Terms | None = None
        # whether the terms stay those of the start of the run: no atom moves
        self.fixed = False
        self.__ids = np.arange(len(m), dtype=np.int64)
        self.ordered = False
        self.set_order(None)
        self.damping = 0.0
        self.__seed = 0
        self.__draws = 0
        # all the moments moved together: the moments themselves (N, 3),
        # which then hold what directions and sizes held; the constant of
        # the bath of their sizes, 0 for sizes that stay; the fields of the
        # last computation of the calculator, (N, 3) eV per Bohr magneton
        self.vectors: np.ndarray | None = None
        self.longitudinal = 0.0
        self.fields: np.ndarray | None = None
        self.__kicks = 0
        # without precession the bath alone moves the moments
        self.precession = True

    def __getstate__(self) -> dict[str, Any]:
        # a restart keeps the moments, not the pairs of the atoms
        return vars(self) | {"terms": None, "fixed": False}

    @property
    def magmoms(self) -> np.ndarray:
        """(N, 3) the moments in Bohr magnetons."""
        if self.vectors is not None:
            return self.vectors.copy()
        return self.directions * self.sizes[:, None]

    @property
    def has(self) -> np.ndarray:
        """(N,) whether each atom has a moment."""
        return self.rates > 0

    def set_scheme(self, together: bool) -> None:
        """Whether all the moments move together, as vectors, or one after
        the other, as directions of fixed sizes."""
        if together and self.vectors is None:
            self.vectors = self.directions * self.sizes[:, None]
        elif not together and self.vectors is not None:
            self.split()
            self.vectors = None
            self.fields = None

    def split(self) -> None:
        """The directions, sizes and rates of the moments that move
        together, as they are now."""
        has = self.has
        e, m = _split(self.vectors)
        self.directions[:] = e
        self.sizes[:] = m
        self.rates[has] = G / (HBAR * m[has])

    def set_bath(
        self,
        damping: float,
        seed: int,
        longitudinal: float = 0.0,
        precession: bool = True,
        draws: int = 0,
        kicks: int = 0,
    ) -> None:
        """The damping of a bath, the seed of its random fields, the
        constant of the bath of the sizes, 0 for none, whether the moments
        precess, and the random fields and the random motions of the sizes
        already drawn of the seed."""
        self.damping = float(damping)
        self.longitudinal = float(longitudinal)
        self.precession = bool(precession)
        self.__seed = int(seed)
        self.__draws = int(draws)
        self.__kicks = int(kicks)

    def drawn(self) -> tuple[int, int, int]:
        """The seed of the bath, and the random fields and the random
        motions of the sizes drawn of it so far."""
        return self.__seed, self.__draws, self.__kicks

    def set_order(self, order: np.ndarray | None) -> None:
        """The order in which a sweep turns the moments, (N,) int64; None
        for that of the atoms."""
        self.ordered = order is not None
        self.__forward = self.__ids if order is None else np.ascontiguousarray(order)
        self.__backward = self.__forward[::-1].copy()

    def draw(self, kt: float) -> tuple[int, int]:
        """The seed and the number of the random fields of the next sweep,
        of a bath at kt in eV, which counts them."""
        draw = self.__draws
        if self.damping > 0.0 and kt > 0.0:
            self.__draws += 1
        return self.__seed, draw

    def half(self, dt: float, kt: float) -> None:
        """Half a time step dt of the moments: a sweep of a quarter, and one
        in the opposite order; kt of the bath in eV, 0 for none."""
        t = self.terms
        h = 0.25 * dt
        alpha = self.damping
        table = None if t.table is None else t.table.reshape(-1, 9)
        anisotropy = np.atleast_1d(np.asarray(t.anisotropy, dtype=float))
        for order in (self.__forward, self.__backward):
            noise = None
            seed, draw = self.draw(kt)
            if alpha > 0.0 and kt > 0.0:
                width = np.sqrt(
                    2.0 * alpha * (1.0 + alpha * alpha) * kt * self.rates / h
                )
                noise = width[:, None] * _core.core.normals(
                    self.__ids, seed, _SPIN_STREAM, draw
                )
            _core.calculators.spin_sweep(
                self.directions, order, t.offsets, t.j, t.couplings, t.kinds, table,
                self.rates, t.fields, anisotropy, np.atleast_2d(t.axis), h, CAYLEY,
                PASSES, alpha, noise,
            )  # fmt: skip

    def kick(self, kt: float, ahead: bool) -> tuple[int, int]:
        """The seed and the number of the random motion of the sizes, of a
        bath at kt in eV: that of the step, or, ahead, of the next step,
        which is counted then."""
        if ahead and self.constant > 0.0 and kt > 0.0:
            self.__kicks += 1
        return self.__seed, self.__kicks

    @property
    def held(self) -> bool:
        """Whether the bath moves the moments on their spheres: without
        precession and without a bath of the sizes."""
        return not self.precession and self.longitudinal == 0.0

    @property
    def constant(self) -> float:
        """The constant of the bath that moves the moments as vectors: that
        of the sizes, in squared Bohr magnetons per eV and ps, or, for
        moments held on their spheres, the damping of Gilbert times g / ħ,
        which times the size of a moment is the constant of the same
        damping."""
        return self.damping * G / HBAR if self.held else self.longitudinal

    def __moved(self, move: np.ndarray) -> None:
        """The moments moved by (N, 3); those held on their spheres along
        the great circle of the part of it across them, by its length: the
        move of the plane brought back to the sphere would be shorter, and
        the moments colder."""
        has = self.has
        if not self.held:
            self.vectors[has] += move[has]
            return
        m, move = self.vectors[has], move[has]
        size2 = np.einsum("ij,ij->i", m, m)
        across = move - m * (np.einsum("ij,ij->i", move, m) / size2)[:, None]
        angle = np.sqrt(np.einsum("ij,ij->i", across, across) / size2)
        # sin(angle) / angle, 1 where nothing moves
        self.vectors[has] = (
            m * np.cos(angle)[:, None] + across * np.sinc(angle / np.pi)[:, None]
        )

    def __scaled(self, values: np.ndarray, power: float) -> np.ndarray:
        """(N, 3) values, for moments held on their spheres times a power
        of the size of each: their constant grows with their size."""
        if not self.held:
            return values
        m = self.vectors
        return values * (np.einsum("ij,ij->i", m, m) ** (0.5 * power))[:, None]

    def __jolt(self, dt: float, kt: float, ahead: bool) -> np.ndarray:
        """(N, 3) half the random motion of a step of the bath that moves
        the moments as vectors."""
        seed, kick = self.kick(kt, ahead)
        return self.__scaled(
            (0.5 * math.sqrt(2.0 * self.constant * kt * dt))
            * _core.core.normals(self.__ids, seed, _SIZE_STREAM, kick),
            0.5,
        )

    def bathe(self, dt: float, kt: float) -> None:
        """The step of the bath that moves the moments as vectors: each
        moved by the field of the last computation for the time step dt, and
        by the second half of the random motion of the step, of a bath at kt
        in eV."""
        gamma = self.constant
        if gamma == 0.0:
            return
        move = self.__scaled((dt * gamma) * self.fields, 1.0)
        if kt > 0.0:
            move = move + self.__jolt(dt, kt, False)
        self.__moved(move)

    def jolt(self, dt: float, kt: float) -> None:
        """The first half of the random motion of the next step, before the
        fields are computed: the two halves of one random number on the two
        sides of a computation make the averages right to the second order
        of the time step, and nothing turns the moments between them."""
        if self.constant > 0.0 and kt > 0.0:
            self.__moved(self.__jolt(dt, kt, True))

    def noise(self, dt: float, kt: float) -> np.ndarray | None:
        """(N, 3) the random fields of Gilbert's bath at kt in eV for a turn
        of the time dt of the moments as they are, in rad/ps, or None."""
        alpha = self.damping
        seed, draw = self.draw(kt)
        if not (alpha > 0.0 and kt > 0.0):
            return None
        sizes = np.sqrt(np.einsum("ij,ij->i", self.vectors, self.vectors))
        width = np.zeros(len(sizes))
        has = self.has & (sizes > 0.0)
        width[has] = np.sqrt(
            2.0 * alpha * (1.0 + alpha * alpha) * kt * G / (HBAR * sizes[has] * dt)
        )
        return width[:, None] * _core.core.normals(self.__ids, seed, _SPIN_STREAM, draw)

    def together(self, dt: float, kt: float, fields_at: Any) -> None:
        """A time step dt of all the moments, at the places of the atoms
        now: the bath of the sizes, then the turn about the fields at its
        middle, which fields_at(moments), (N, 3) eV per Bohr magneton, gives
        for the moments (N, 3) it is handed; kt of the bath in eV."""
        self.bathe(dt, kt)
        if not self.precession:
            return
        base = self.vectors
        noise = self.noise(dt, kt)
        has = self.has[:, None]
        new = _turned(base, base, self.fields, 0.5 * dt, self.damping, noise)
        middle = _middle(base, new)
        found: list[np.ndarray] = []  # the middles found, the newest first
        rests: list[np.ndarray] = []  # less the ones tried
        for _ in range(MOST):
            new = _turned(
                base, middle, fields_at(middle), 0.5 * dt, self.damping, noise
            )
            found = [_middle(base, new), *found[:2]]
            rests = [found[0] - middle, *rests[:2]]
            rest2 = np.einsum("ij,ij->i", rests[0], rests[0]).max()
            if not rest2 > SETTLED**2:  # (NaN too: the run stops at the forces)
                break
            products = [
                np.einsum("ij,ij->", rests[a], rests[b]) if b < len(rests) else 0.0
                for a, b in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
            ]
            middle = sum(w * m for w, m in zip(mixture(products), found))
        else:
            unsettled()
        self.vectors = np.where(has, new, base)

    def measures(self) -> dict[str, Any]:
        """Of moments that move together: their mean in Bohr magnetons, the
        mean of their sizes, and, where the sizes change, their temperature
        in K: the mean of m . dE/dm over 3 k, which a moment whose three
        components are free has at the temperature T, from the fields of the
        last computation."""
        m = self.vectors
        count = max(self.count, 1)
        row: dict[str, Any] = {
            "magnetization": [float(x) for x in m.sum(axis=0) / count],
            "mean_moment": float(np.sqrt(np.einsum("ij,ij->i", m, m)).sum() / count),
        }
        if self.longitudinal > 0.0:
            row["spin_temperature"] = float(
                -np.einsum("ij,ij->", m[self.has], self.fields[self.has])
                / (3.0 * count * _KB)
            )
        return row

    def records(self, offset: float) -> dict[str, Any]:
        """The mean moment of the atoms that have one, in Bohr magnetons, the
        energy of the moments in eV and their temperature in K: the
        temperature of a configuration of moments, the mean square of the
        gradient of the energy on the sphere of each over the mean of its
        Laplacian there (Nurdin and Schotte, Phys. Rev. E 61, 3579 (2000)),
        2 e . H for the exchange with other atoms and the field H,
        K (6 (e . n)² - 2) for an easy axis."""
        t = self.terms
        e = self.directions
        has = self.sizes > 0
        mean = self.magmoms.sum(axis=0) / max(self.count, 1)
        pulls = t.pulls(e)
        twist = np.cross(e, pulls)
        along = (e @ t.axis if t.axis.ndim == 1 else t.along(e))[has]
        bend = 6.0 * along * along - 2.0
        curvature = 2.0 * np.einsum("ij,ij->", e, t.linear(e)) + (
            float(t.anisotropy[has] @ bend)
            if np.ndim(t.anisotropy)
            else t.anisotropy * float(bend.sum())
        )
        own = t.own()
        if own.any():  # of an atom and its own image the energy stays
            curvature -= 4.0 * float(t.couplings[own].sum())
        gradient = float(np.einsum("ij,ij->", twist, twist))
        return {
            "magnetization": [float(x) for x in mean],
            "mean_moment": float(self.sizes.sum() / max(self.count, 1)),
            "magnetic_energy": t.energy(offset, e),
            "spin_temperature": gradient / (_KB * curvature)
            if curvature != 0.0
            else math.nan,
        }
