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
the moment)."""

import math
from typing import Any

import numpy as np

from mdapy import _core, units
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
        self.__ids = np.arange(len(m), dtype=np.int64)
        self.ordered = False
        self.set_order(None)
        self.damping = 0.0
        self.__seed = 0
        self.__draws = 0

    def __getstate__(self) -> dict[str, Any]:
        # a restart keeps the moments, not the pairs of the atoms
        return vars(self) | {"terms": None}

    @property
    def magmoms(self) -> np.ndarray:
        """(N, 3) the moments in Bohr magnetons."""
        return self.directions * self.sizes[:, None]

    def set_bath(self, damping: float, seed: int) -> None:
        """The damping of a bath and the seed of its random fields; 0 for
        no bath."""
        self.damping = float(damping)
        self.__seed = int(seed)
        self.__draws = 0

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
                self.directions, order, t.offsets, t.j, t.couplings, self.rates,
                t.fields, t.anisotropy, t.axis, h, CAYLEY, PASSES, alpha, noise,
            )  # fmt: skip

    def records(self, offset: float) -> dict[str, Any]:
        """The mean moment of the atoms that have one, in Bohr magnetons, the
        energy of the moments in eV and their temperature in K: the
        temperature of a configuration of moments, the mean square of the
        gradient of the energy on the sphere of each over the mean of its
        Laplacian there (Nurdin and Schotte, Phys. Rev. E 61, 3579 (2000)),
        2 e . H for the exchange and the field H, K (6 (e . n)² - 2) for an
        easy axis."""
        t = self.terms
        e = self.directions
        has = self.sizes > 0
        mean = self.magmoms.sum(axis=0) / max(self.count, 1)
        pulls = t.pulls(e)
        twist = np.cross(e, pulls)
        along = (e @ t.axis)[has]
        curvature = 2.0 * np.einsum("ij,ij->", e, t.linear(e)) + t.anisotropy * float(
            (6.0 * along * along - 2.0).sum()
        )
        gradient = float(np.einsum("ij,ij->", twist, twist))
        return {
            "magnetization": [float(x) for x in mean],
            "magnetic_energy": t.energy(offset, e),
            "spin_temperature": gradient / (_KB * curvature)
            if curvature != 0.0
            else math.nan,
        }
