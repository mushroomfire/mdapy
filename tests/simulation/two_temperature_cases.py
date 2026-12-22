# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Cases of the two-temperature model in boxes with vacuum, for its tests on
the processor, on the GPU and on many processes: a gas in slabs, the slabs
that fly through each other, copper that fills its box, and the electrons
of 2.4.0a1, whose arithmetic the runs of a filled box must keep."""

import math

import numpy as np

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LennardJones
from mdapy.simulation import MolecularDynamics, _electrons, _integrator
from mdapy.simulation.controls import ElectronicStopping, TwoTemperature

KB = _integrator._KB
MASS = mdapy.elements.atomic_masses(["Ar"])[0]


def slab(count, lengths, spans, temperature, drifts=None, seed=0, device="cpu"):
    """Argon atoms that do not interact, count in each span (low, high) of
    z of a box, at a temperature, each span with a velocity along z."""
    rng = np.random.default_rng(seed)
    lengths = np.asarray(lengths, dtype=float)
    positions, velocities = [], []
    sigma = math.sqrt(KB * temperature / (MASS * _integrator._MVV2E))
    for k, (low, high) in enumerate(spans):
        x = rng.random((count, 3)) * lengths
        x[:, 2] = low + rng.random(count) * (high - low)
        v = rng.normal(size=(count, 3)) * sigma
        v -= v.mean(axis=0)
        if drifts is not None:
            v[:, 2] += drifts[k]
        positions.append(x)
        velocities.append(v)
    system = mdapy.System(np.concatenate(positions), mdapy.Box(lengths), elements="Ar")
    system = system.with_columns(velocities=np.concatenate(velocities))
    return system, LennardJones({"Ar": (0.0, 3.405)}, 2.0, device=device)


def counts_of(system, cells):
    s = np.floor(system["positions"] / np.diag(system.box.matrix) * cells).astype(int)
    s %= np.array(cells)
    return np.bincount(
        np.ravel_multi_index(s.T, cells), minlength=int(np.prod(cells))
    ).astype(float)


class Before(_electrons.Electrons):
    """The electrons of 2.4.0a1, in every cell of the box: its arithmetic,
    kept here as it was, for the runs that must not change."""

    def __init__(self, control, h, lo, counts, coupled, start=None, last=None):
        self.cells = tuple(control.cells)
        lengths = np.diag(h).astype(float)
        self.lo = np.asarray(lo, dtype=float)
        self.lengths = lengths
        self.step = lengths / np.array(self.cells)
        self.volume = float(np.prod(self.step))
        self.capacity = _electrons._Capacity(
            control.heat_capacity, _electrons.HEAT_CAPACITY
        )
        self.conductivity = _electrons._Table(
            control.conductivity, _electrons.CONDUCTIVITY
        )
        self.coupling = _electrons._Table(control.coupling, _electrons.COUPLING)
        self.density = int(np.sum(coupled)) / float(np.prod(lengths))
        if control.temperature is not None:
            t = np.asarray(control.temperature, dtype=float)
        else:
            t = np.asarray(start, dtype=float)
        self.u = self.capacity.energy(t)

    @property
    def temperatures(self):
        return self.capacity.temperature(self.u)

    def mean(self):
        return float(self.temperatures.mean())

    def felt(self):
        return self.temperatures.ravel()

    def rates(self):
        g = self.coupling(self.temperatures.ravel())
        return g / (3.0 * self.density * KB)

    def switch(self, counts):
        pass

    def take(self, energies):
        self.u = self.u - energies.reshape(self.cells) / self.volume
        assert (self.u > 0.0).all()

    def inner_steps(self, dt):
        t = self.temperatures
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

    def diffuse(self, dt):
        count = self.inner_steps(dt)
        h = dt / count
        u = self.u
        for _ in range(count):
            t = self.capacity.temperature(u)
            kappa = self.conductivity(t)
            change = np.zeros_like(u)
            for axis in range(3):
                if self.cells[axis] == 1:
                    continue
                ahead = np.roll(t, -1, axis)
                face = 0.5 * (kappa + np.roll(kappa, -1, axis))
                flux = face * (ahead - t) / self.step[axis]
                change += (flux - np.roll(flux, 1, axis)) / self.step[axis]
            u = u + h * change
        self.u = u


TEMPERATURES = np.array([300.0, 1000.0, 3000.0, 10000.0])
FILLED = {
    "numbers": dict(heat_capacity=3e4, conductivity=100.0, coupling=1e17),
    "tables": dict(
        heat_capacity=(TEMPERATURES, [2e4, 6e4, 2e5, 2.5e5]),
        conductivity=(TEMPERATURES, [400.0, 300.0, 150.0, 100.0]),
        coupling=([300.0, 3000.0], [2e16, 2e17]),
    ),
    "mask": dict(heat_capacity=3e4, conductivity=100.0, coupling=1e17),
    "stopping": dict(heat_capacity=3e4, conductivity=20.0, coupling=1e17),
}


def filled_run(kind, device):
    """Copper that fills its box, two runs, the second from the grid of
    the first: the atoms, the grid and the records."""
    system = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
    potential = EAM.zhou(["Cu"], device=device)
    start = np.linspace(500.0, 4000.0, 12).reshape(2, 3, 2)
    mask = None
    if kind == "mask":
        mask = np.random.default_rng(2).random(len(system)) < 0.5  # in every cell
    controls = []
    if kind == "stopping":
        v = np.zeros((len(system), 3))
        v[7] = [300.0, 120.0, -80.0]
        system = system.with_columns(velocities=v)
        energies = np.array([1.0, 100.0, 1000.0, 10000.0])
        controls.append(
            ElectronicStopping({"Cu": (energies, [0.5, 2.0, 5.0, 9.0])}, min_energy=5.0)
        )
    with MolecularDynamics(system, potential, timestep=0.001) as md:
        if kind != "stopping":
            md.velocities(300.0, seed=1)
        first = TwoTemperature((2, 3, 2), **FILLED[kind], temperature=start, mask=mask, seed=7)  # fmt: skip
        md.run(20, controls=[first, *controls], thermo=5)
        then = TwoTemperature((2, 3, 2), **FILLED[kind], mask=mask, seed=8)
        md.run(20, controls=[then, *controls], thermo=5)
        return md.system, md.electron_temperatures, md.thermo


def flying(device, coupling, controls=()):
    """Two slabs of a gas that does not interact fly through each other and
    around the box in thirty runs, each from the grid of the last: the
    cells with electrons and the atoms of each cell after each run, and
    the records."""
    cells = (2, 1, 12)
    system, argon = slab(
        400, (24.0, 12.0, 60.0), [(0.0, 10.0), (30.0, 40.0)], 300.0,
        drifts=(20.0, -20.0), device=device,
    )  # fmt: skip
    held, counts, lost = [], [], []
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        for k in range(30):
            control = TwoTemperature(
                cells, 1e5, 50.0, coupling, temperature=2000.0 if k == 0 else None,
                seed=k + 1,
            )  # fmt: skip
            md.run(50, controls=[control, *controls], thermo=10)
            held.append(np.isfinite(md.electron_temperatures))
            counts.append(counts_of(md.system, cells).reshape(cells))
            if controls:
                lost.append(md.thermo["electronic_loss"][-1])
        return np.array(held), np.array(counts), lost, md.thermo


def in_parts(device, masked, parts):
    """A slab of gas that spreads into the vacuum and drifts, in runs of so
    many steps with one seed, each from the grid of the last, all its atoms
    coupled or those of its lower half: the atoms and the grid at the end,
    and the cells with electrons after each run."""
    system, argon = slab(600, (20.0, 20.0, 50.0), [(10.0, 25.0)], 20000.0,
                         drifts=[40.0], device=device)  # fmt: skip
    mask = system["positions"][:, 2] < 17.5 if masked else None
    held = []
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        for k, steps in enumerate(parts):
            control = TwoTemperature(
                (1, 1, 10), 3e5, 20.0, 2e17, mask=mask, seed=6,
                temperature=1000.0 if k == 0 else None,
            )  # fmt: skip
            md.run(steps, controls=[control])
            held.append(np.isfinite(md.electron_temperatures).ravel())
        return md.system, md.electron_temperatures, held
