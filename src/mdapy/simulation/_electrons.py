# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electrons of a two-temperature model (controls.TwoTemperature) on the
processor, for the dynamics on the processor and on the GPU: the energy per
volume of each cell of a grid over an orthogonal periodic box, its
temperature, the heat that diffuses between the cells, and the cell of each
atom. Units of the dynamics: eV, Å, ps, K.

The diffusion is that of LAMMPS's fix ttm: explicit steps of the heat
equation, as many in a step of the atoms as keep them stable. It moves the
energy u of the cells, du/dt = div(kappa grad T), through the faces between
them with the mean conductivity of the two, so that it keeps the energy of
the electrons whatever the tables; for constant coefficients it is the
update of fix ttm. The energy per volume of a temperature is the integral of
the heat capacity from zero to it, as LAMMPS's fix ttm/cascade.

Only the cells with atoms hold electrons: a cell holds them from a tenth of
the atoms a cell of the material has, the rule of Ivanov and Zhigilei (2003),
and loses them below it. No heat goes through a face to a cell without
electrons, and the atoms of such a cell feel none. A cell that gains its
electrons takes an equal share of the energy of the nearest cells that hold
them, and one that loses them gives them its energy, so that the energy of
the electrons is kept through every change."""

from typing import Any

import numpy as np

from mdapy import units
from mdapy.errors import CalculationFailed, InvalidParameter

_KB = units.BOLTZMANN
_JOULE = 1.0 / units.ELEMENTARY_CHARGE  # eV
# J/(m³ K) to eV/(Å³ K), W/(m K) to eV/(ps Å K), W/(m³ K) to eV/(ps Å³ K)
HEAT_CAPACITY = _JOULE * 1e-30
CONDUCTIVITY = _JOULE * 1e-12 * 1e-10
COUPLING = _JOULE * 1e-12 * 1e-30
# a cell holds electrons from this part of the atoms of a cell of the material
_FILLED = 0.1


class _Table:
    """A coefficient linear between the temperatures of its table and
    constant beyond them, or constant."""

    def __init__(self, value: Any, scale: float):
        if isinstance(value, float):
            self.temperatures = np.array([1.0, 2.0])
            self.values = np.full(2, value * scale)
        else:
            self.temperatures = np.asarray(value[0], dtype=float)
            self.values = np.asarray(value[1], dtype=float) * scale
        self.constant = bool((self.values == self.values[0]).all())

    def __call__(self, t: np.ndarray) -> np.ndarray:
        if self.constant:
            return np.full(np.shape(t), self.values[0])
        return np.interp(t, self.temperatures, self.values)


class _Capacity(_Table):
    """The heat capacity, with u(T) its integral from zero and T(u)."""

    def __init__(self, value: Any, scale: float):
        super().__init__(value, scale)
        t, c = self.temperatures, self.values
        # u at each temperature of the table, the first value below the first
        self.nodes = c[0] * t[0] + np.concatenate(
            [[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(t))]
        )
        # the slope of the capacity from each temperature on, zero past the last
        self.slopes = np.append(np.diff(c) / np.diff(t), 0.0)

    def energy(self, t: np.ndarray) -> np.ndarray:
        """u of the temperatures t."""
        t = np.asarray(t, dtype=float)
        if self.constant:
            return self.values[0] * t
        temps, c = self.temperatures, self.values
        j = np.clip(np.searchsorted(temps, t, side="right") - 1, 0, len(temps) - 1)
        tau = t - temps[j]
        out = self.nodes[j] + (c[j] + 0.5 * self.slopes[j] * tau) * tau
        return np.where(t <= temps[0], c[0] * t, out)

    def temperature(self, u: np.ndarray) -> np.ndarray:
        """The temperatures of the energies per volume u."""
        if self.constant:
            return u / self.values[0]
        temps, c, nodes = self.temperatures, self.values, self.nodes
        j = np.clip(np.searchsorted(nodes, u, side="right") - 1, 0, len(temps) - 1)
        du = u - nodes[j]
        slope = self.slopes[j]
        # c tau + slope tau^2 / 2 = du, the root that goes with c, stable
        root = np.sqrt(np.maximum(c[j] ** 2 + 2.0 * slope * du, 0.0))
        out = temps[j] + 2.0 * du / (c[j] + root)
        return np.where(u <= nodes[0], u / c[0], out)


def material(
    counts: np.ndarray,
    box: float,
    cell: float,
    density: float | None,
    extent: float | None = None,
) -> tuple[float, float]:
    """The volume in Å³ the material takes, all the atoms at its density,
    and the fewest atoms of a cell that holds electrons, a tenth of those of
    a cell of the material and one at least: from counts, the number of the
    atoms in each cell, the volumes of the box and of a cell, the density of
    the control or None, and the volume a run before kept or None. Without
    either it is the volume of the cells with atoms."""
    atoms = float(counts.sum())
    if density is not None:
        extent = atoms / density
    elif extent is None:
        extent = box * (np.count_nonzero(counts) / counts.size)
    return float(extent), max(1.0, _FILLED * atoms * cell / extent)


class Electrons:
    """The grid of a TwoTemperature over a box whose matrix h (rows the
    vectors, in the frame of the dynamics) is diagonal, from lo; n the
    number of the atoms coupled to it; start the grid of the last run, NaN
    in its cells without electrons; counts (cells,) flat, the number of all
    the atoms in each cell now, or None for atoms that fill the box, every
    cell with electrons; extent that of the last run."""

    def __init__(
        self,
        control: Any,
        h: np.ndarray,
        lo: np.ndarray,
        n: int,
        start: Any = None,
        counts: Any = None,
        extent: float | None = None,
    ):
        self.cells = tuple(control.cells)
        lengths = np.diag(h).astype(float)
        self.lo = np.asarray(lo, dtype=float)
        self.lengths = lengths
        self.step = lengths / np.array(self.cells)
        self.volume = float(np.prod(self.step))  # of a cell, Å³
        self.capacity = _Capacity(control.heat_capacity, HEAT_CAPACITY)
        self.conductivity = _Table(control.conductivity, CONDUCTIVITY)
        if n < 1:
            raise InvalidParameter("a TwoTemperature needs atoms coupled to it")
        fresh = control.temperature is not None
        # the volume the material takes, of all the atoms at its density: that
        # of the cells with atoms at the start unless the density is given,
        # and kept by the runs that go on
        box = float(np.prod(lengths))
        if counts is None:
            self.extent, self.least = box, 0.0
        else:
            counts = np.asarray(counts, dtype=float).reshape(self.cells)
            self.extent, self.least = material(
                counts, box, self.volume, control.density, None if fresh else extent
            )
            if not (counts >= self.least).any():
                raise InvalidParameter(
                    "no cell of the TwoTemperature has the atoms to hold electrons: "
                    f"a tenth of those of a cell of the material, {self.least:.3g}"
                )
        # every coupled atom relaxes at G / (3 n k_B), n their number density
        # in the material
        self.coupling = _Table(control.coupling, COUPLING)
        self.density = n / self.extent
        if fresh:
            t = np.asarray(control.temperature, dtype=float)
        elif start is not None and np.shape(start) == self.cells:
            t = np.asarray(start, dtype=float)
        elif start is not None:
            raise InvalidParameter(
                f"the electrons of the last run are on {np.shape(start)} cells, not "
                f"{self.cells}: give temperature"
            )
        else:
            raise InvalidParameter(
                "the first TwoTemperature needs the temperature of the electrons"
            )
        # the cells that hold electrons; the others hold u = 0
        if counts is None or not fresh:
            self.active = np.isfinite(t)
        else:
            self.active = counts >= self.least
        self.full = bool(self.active.all())
        if not self.full:
            t = np.where(self.active, t, 0.0)
        self.u = self.capacity.energy(t)
        if counts is not None and not fresh:
            self.switch(counts)  # the grid of the last run, with the atoms now

    @property
    def temperatures(self) -> np.ndarray:
        """(nx, ny, nz) the temperature of each cell in K, NaN in the cells
        without electrons."""
        t = self.capacity.temperature(self.u)
        return t if self.full else np.where(self.active, t, np.nan)

    def mean(self) -> float:
        """The mean temperature of the cells with electrons, in K."""
        t = self.capacity.temperature(self.u)
        return float(t.mean() if self.full else t[self.active].mean())

    def felt(self) -> np.ndarray:
        """(cells,) flat, the temperature the atoms of each cell feel in K:
        zero in the cells without electrons, whose atoms feel none."""
        return self.capacity.temperature(self.u).ravel()

    def rates(self) -> np.ndarray:
        """(cells,) flat, the rate in 1/ps at which the atoms of each cell
        relax to its electrons, of the coupling at its temperature; zero in
        the cells without electrons."""
        g = self.coupling(self.felt())
        rate = g / (3.0 * self.density * _KB)
        if not self.full:
            rate[~self.active.ravel()] = 0.0
        return rate

    def energy(self) -> float:
        """Of all the electrons, in eV."""
        return float(self.u.sum()) * self.volume

    def __nearest(self, cell: Any) -> tuple:
        """The indices of the cells with electrons nearest to a cell, centre
        to centre across the periodic box: all those at the least distance."""
        at = np.argwhere(self.active)
        if not len(at):
            raise CalculationFailed(
                "no cell of the TwoTemperature holds electrons any more: the atoms "
                "left every cell with fewer than a tenth of those of the material"
            )
        count = np.array(self.cells)
        d = at - np.asarray(cell)
        d = d - count * np.rint(d / count).astype(np.int64)
        r = ((d * self.step) ** 2).sum(axis=1)
        return tuple(at[r <= r.min() * (1.0 + 1e-9)].T)

    def switch(self, counts: np.ndarray) -> None:
        """The cells that hold electrons, from counts, (cells,) flat, the
        number of all the atoms in each: a cell that reaches a tenth of the
        atoms of a cell of the material takes from each of the m nearest
        cells with electrons 1 / (m + 1) of its energy, and a cell that
        falls below it gives its energy to the nearest in equal parts. The
        energy of the electrons stays."""
        wanted = np.asarray(counts).reshape(self.cells) >= self.least
        if (wanted == self.active).all():
            return
        u = self.u.copy()
        self.active = self.active.copy()
        for cell in map(tuple, np.argwhere(wanted & ~self.active)):
            near = self.__nearest(cell)
            share = u[near] / (len(near[0]) + 1)
            u[near] -= share
            u[cell] = share.sum()
            self.active[cell] = True
        for cell in map(tuple, np.argwhere(~wanted & self.active)):
            self.active[cell] = False
            near = self.__nearest(cell)
            u[near] += u[cell] / len(near[0])
            u[cell] = 0.0
        self.u = u
        self.full = bool(self.active.all())

    def take(self, energies: np.ndarray) -> None:
        """Takes from each cell the energy (flat, eV) its atoms gained; what
        the atoms of a cell without electrons gave goes to the nearest cells
        that hold them."""
        energies = energies.reshape(self.cells)
        if not self.full:
            stray = (energies != 0.0) & ~self.active
            if stray.any():
                energies = energies.copy()
                for cell in map(tuple, np.argwhere(stray)):
                    near = self.__nearest(cell)
                    energies[near] += energies[cell] / len(near[0])
                    energies[cell] = 0.0
        self.u = self.u - energies / self.volume
        held = self.u if self.full else self.u[self.active]
        if not (held > 0.0).all():
            raise CalculationFailed(
                "the temperature of the electrons of a cell fell to zero: the atoms "
                "took more heat than its electrons hold (larger cells, which hold "
                "more heat against the noise of their atoms, or a shorter time step)"
            )

    def inner_steps(self, dt: float) -> int:
        """The explicit steps of the heat equation in dt, as fix ttm counts
        them, of the fastest diffusivity between the coldest and the hottest
        cell, which the steps keep the temperatures within: on each piece of
        the tables a ratio of linear functions, monotone, so the largest at
        the ends or at a temperature of the tables between them."""
        t = self.capacity.temperature(self.u)
        if not self.full:
            t = t[self.active]
        low, high = float(t.min()), float(t.max())
        points = [np.array([low, high])]
        for table in (self.capacity, self.conductivity):
            if not table.constant:
                nodes = table.temperatures
                points.append(nodes[(nodes > low) & (nodes < high)])
        points = np.concatenate(points)
        diffusivity = float((self.conductivity(points) / self.capacity(points)).max())
        reach = float((1.0 / self.step**2).sum())
        if 1.0 - 2.0 * dt * diffusivity * reach >= 0.0:
            return 1
        inner = 0.5 / (diffusivity * reach)
        return int(dt / inner) + 1

    def diffuse(self, dt: float) -> None:
        """dt of the heat equation of the electrons: heat through the faces
        between two cells with electrons, none through the others."""
        count = self.inner_steps(dt)
        if count > 1_000_000:
            raise CalculationFailed(
                f"the heat of the electrons needs {count} steps in a time step: fewer "
                "cells or a shorter time step"
            )
        h = dt / count
        u = self.u
        active = self.active
        for _ in range(count):
            t = self.capacity.temperature(u)
            kappa = self.conductivity(t)
            change = np.zeros_like(u)
            for axis in range(3):
                if self.cells[axis] == 1:
                    continue
                ahead = np.roll(t, -1, axis)
                face = 0.5 * (kappa + np.roll(kappa, -1, axis))
                flux = face * (ahead - t) / self.step[axis]  # to the next cell
                if not self.full:
                    flux = np.where(active & np.roll(active, -1, axis), flux, 0.0)
                change += (flux - np.roll(flux, 1, axis)) / self.step[axis]
            u = u + h * change
        self.u = u
        held = u if self.full else u[active]
        if not (held > 0.0).all() or not np.isfinite(u).all():
            raise CalculationFailed(
                "the temperature of the electrons of a cell fell to zero"
            )


def mean_rate(rate: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """c1 = exp(-rate dt / 2) of half a step and sqrt(1 - c1^2), of each rate."""
    c1 = np.exp(-0.5 * np.asarray(rate, dtype=float) * dt)
    return c1, np.sqrt(1.0 - c1 * c1)
