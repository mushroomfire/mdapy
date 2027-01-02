# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Langevin dynamics of atoms near a place, for averages across a path: in the
plane through the place with a given normal, or free, and always within a tube:
no atom farther than a radius from its own place. The tube is a wall, not a
rule for throwing states away: a step that would leave is refused and the
velocities turned round, which keeps the Boltzmann distribution of the places
within the tube, as in the generalized hybrid Monte Carlo of Horowitz (1991)."""

import math
from typing import Any

import numpy as np
import polars as pl

from mdapy import units
from mdapy.calculators._base import Calculator
from mdapy.core.box import Box
from mdapy.simulation._integrator import _FTM2V, _MOVING, _HostAtoms


def _dot(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.einsum("ij,ij->", a, b))


def _untouched(vectors: np.ndarray, rows: Any = None, which: Any = None) -> np.ndarray:
    """No restriction by the atoms themselves: the tube makes its own."""
    return vectors


class _Tube:
    """The atoms about a place, (N, 3) positions: Langevin dynamics of a
    friction 1/ps, or none, with the whole atoms at rest unless some are held.
    normal: (N, 3), of length 1, of the plane they stay in, or None; before: a
    place and a normal of another plane, which they do not pass, or None."""

    def __init__(
        self,
        calculator: Calculator,
        table: pl.DataFrame,
        box: Box,
        masses: np.ndarray,
        place: np.ndarray,
        *,
        movable: np.ndarray | None,
        normal: np.ndarray | None,
        before: tuple[np.ndarray, np.ndarray] | None = None,
        radius: float,
        temperature: float,
        timestep: float,
        friction: float,
        seed: int,
    ):
        self.__table = table.drop([c for c in _MOVING if c in table.columns])
        self.__box = box
        self.__masses = masses
        self.__place = place
        self.__movable = movable
        self.__normal = normal
        self.__lift: np.ndarray | None = None
        if normal is not None:
            # what takes the velocity along the normal away, at the least change
            # of the kinetic energy
            lift = normal / masses[:, None]
            self.__lift = lift / _dot(normal, lift)
        self.__before = before
        self.__square = radius * radius
        self.__dt = timestep
        self.__c1 = math.exp(-0.5 * friction * timestep)
        self.__c2 = math.sqrt(1.0 - self.__c1**2)
        self.__kt = units.BOLTZMANN * temperature * _FTM2V
        self.__atoms = _HostAtoms(
            calculator, place.copy(), np.zeros_like(place), masses, _untouched
        )
        self.__atoms.seed(seed, 0)
        self.refused = 0  # the steps refused
        self.__compute()
        self.__atoms.langevin(0.0, 1.0, self.__kt)
        self.__constrain()

    @property
    def positions(self) -> np.ndarray:
        """(N, 3), those of the step: not a copy."""
        return self.__atoms._x

    @property
    def velocities(self) -> np.ndarray:
        """(N, 3), those of the step: not a copy."""
        return self.__atoms._v

    @property
    def forces(self) -> np.ndarray:
        """(N, 3), of the potential alone."""
        return self.__atoms._forces

    def __compute(self) -> None:
        self.__atoms.compute(self.__table, self.__box, False, False)

    def __constrain(self) -> None:
        """The velocities in the plane, those of held atoms and of all the
        atoms together zero."""
        v = self.__atoms._v
        if self.__movable is None:
            v -= np.einsum("i,ij->j", self.__masses, v) / self.__masses.sum()
        else:
            v *= self.__movable
        if self.__lift is not None:
            v -= _dot(self.__normal, v) * self.__lift

    def __outside(self, x: np.ndarray) -> bool:
        u = x - self.__place
        if np.einsum("ij,ij->i", u, u).max() > self.__square:
            return True
        if self.__before is None:
            return False
        place, normal = self.__before
        return _dot(x - place, normal) > 0.0

    def advance(self, steps: int) -> None:
        """Steps of the dynamics."""
        atoms, half = self.__atoms, 0.5 * self.__dt * _FTM2V
        for _ in range(steps):
            atoms.langevin(self.__c1, self.__c2, self.__kt)
            self.__constrain()
            before = atoms._v.copy()
            atoms.kick(half)
            self.__constrain()
            x = atoms._x + self.__dt * atoms._v
            if self.__outside(x):
                atoms._v = -before
                self.refused += 1
            else:
                atoms._x = x
                self.__compute()
                atoms.kick(half)
                self.__constrain()
            atoms.langevin(self.__c1, self.__c2, self.__kt)
            self.__constrain()

    def crossing(self, draws: np.random.Generator) -> np.ndarray:
        """Velocities with which the atoms cross the plane to its far side, as
        often as they do in equilibrium: those of the plane, and along the
        normal drawn from the flux."""
        kt = self.__kt
        v = self.__atoms._v.copy()
        spread = math.sqrt(
            kt * _dot(self.__normal, self.__normal / self.__masses[:, None])
        )
        speed = spread * math.sqrt(-2.0 * math.log(1.0 - draws.random()))
        return v + speed * self.__lift


def _flight(
    calculator: Calculator,
    table: pl.DataFrame,
    box: Box,
    masses: np.ndarray,
    x: np.ndarray,
    v: np.ndarray,
    *,
    movable: np.ndarray | None,
    timestep: float,
    steps: int,
    ended: Any,
) -> Any:
    """Free dynamics at constant energy from a place and velocities, until
    ended(positions) gives something other than None, which is returned, or None
    after steps."""
    atoms = _HostAtoms(calculator, x.copy(), v.copy(), masses,
                       _untouched if movable is None else lambda f, *_: f * movable)  # fmt: skip
    table = table.drop([c for c in _MOVING if c in table.columns])
    half = 0.5 * timestep * _FTM2V
    atoms.compute(table, box, False, False)
    for _ in range(steps):
        atoms.kick_drift(half, timestep)
        end = ended(atoms._x)
        if end is not None:
            return end
        atoms.compute(table, box, False, False)
        atoms.kick(half)
    return None
