# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Atoms that arrive at a surface during a run and leave it: the energy and
the momentum they bring, at thermal energies and at 60 eV, the distributions
they are drawn from, atoms alone in closed form, the same run as sessions one
after another and as LAMMPS with atoms given to it, and restarts while atoms
fly, after others left."""

import numpy as np
import polars as pl
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, NEP, LennardJones
from mdapy.elements import atomic_masses
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import MolecularDynamics, _integrator
from mdapy.simulation.controls import (
    AdaptiveTimestep,
    AddForce,
    Deform,
    Deposit,
    ElectronicStopping,
    Hold,
    Langevin,
    Move,
    SwapAtoms,
    Switch,
    TwoTemperature,
    Wall,
)

A = 3.615
MVV2E = _integrator._MVV2E
ZHOU = EAM.zhou(["Al", "Cu", "Zr"])


def slab(cells=6, layers=3, height=24.0, element="Cu"):
    """A crystal at 300 K with its (001) surface, under vacuum up to height."""
    s = build_crystal("fcc", A, elements=element, repeat=(cells, cells, layers))
    matrix = s.box.matrix.copy()
    matrix[2, 2] = height
    sigma = np.sqrt(8.617e-5 * 300.0 / (atomic_masses([element])[0] * MVV2E))
    v = np.random.default_rng(1).normal(size=(len(s), 3)) * sigma
    return s.with_box(mdapy.Box(matrix, pbc=(True, True, False))).with_columns(
        velocities=v - v.mean(axis=0)
    )


def layers_of(system):
    """The bottom layer, held, and the two above it, in a bath."""
    z = system["positions"][:, 2]
    return z < 1.0, (z > 1.0) & (z < 4.5)


def shooting(system, away):
    """The system with an atom at the height away that flies up at 30 Å/ps."""
    return mdapy.System(
        np.vstack([system["positions"], [[2.0, 3.0, away]]]),
        system.box,
        elements=[*system["element"], "Al"],
    ).with_columns(velocities=np.vstack([system["velocities"], [[1.0, 0.0, 30.0]]]))


def gap(a, b):
    """The largest distance between the atoms of two systems, and between
    their velocities."""
    d = a["positions"] - b["positions"]
    f = d @ np.linalg.inv(a.box.matrix)
    f[:, :2] -= np.round(f[:, :2])
    dx = np.abs(f @ a.box.matrix).max()
    return dx, np.abs(a["velocities"] - b["velocities"]).max()


def dynamics(system, potential=ZHOU, timestep=0.002, **options):
    return MolecularDynamics(system, potential, timestep=timestep, **options)


# -- restarts ------------------------------------------------------------------


def growing(system):
    """Atoms that arrive on a held and a bathed layer, one that leaves before
    the second arrival; atoms added to and moved too, by masks of the atoms at
    the start."""
    held, bathed = layers_of(system)
    push = np.zeros(len(system), dtype=bool)
    push[40:45] = True
    return [
        Hold(held),
        Langevin(bathed, 300.0, damping=0.05, seed=5, name="bath"),
        AddForce(push, (0.01, 0.0, 0.0)),
        Deposit({"Al": 0.5, "Zr": 0.5}, every=25, energy=[20.0, 30.0], atoms=2,
                angle=[0.0, 30.0], seed=7, name="film"),
    ]  # fmt: skip


def same(a, b, tolerance=1e-9):
    assert a.table.columns == b.table.columns
    assert a["element"].tolist() == b["element"].tolist()
    np.testing.assert_array_equal(a["id"], b["id"])
    dx, dv = gap(a, b)
    assert dx < tolerance and dv < 10 * tolerance


@pytest.mark.parametrize("stop", [25, 60, 75])
def test_a_restart_while_atoms_fly(tmp_path, stop):
    """Stopped at an arrival and between two, after an atom left: the rows of
    the atoms are then not their places in the system."""
    system = shooting(slab(), 23.0)
    options = {"thermo": 5, "controls": growing(system)}
    with dynamics(system) as md:
        md.run(100, **options)
        whole, thermo, gone = md.system, md.thermo, md.departed
    path = tmp_path / "md.restart"
    with dynamics(system) as md:
        frames = md.iterate(
            100, save_every=5, restart=path, restart_every=stop, **options
        )
        for frame in frames:
            if frame.info["timestep"] > stop:
                break
        frames.close()
    again = MolecularDynamics.load(path, ZHOU)
    assert again.step == stop and len(again.departed) == (stop > 25)
    again.resume()
    same(again.system, whole)
    assert gone["id"].to_list() == [len(system)]
    assert again.departed.drop("positions", "velocities").equals(
        gone.drop("positions", "velocities")
    )
    assert again.thermo.columns == thermo.columns
    for name in thermo.columns:
        x, y = (np.stack(t[name].to_numpy()) for t in (thermo, again.thermo))
        np.testing.assert_allclose(y, x, rtol=1e-8, atol=1e-8, err_msg=name)
    # a restart of the restart, and a run after it with masks of the atoms now
    again.save(path)
    third = MolecularDynamics.load(path, ZHOU)
    for md in (again, third):
        md.run(30, controls=growing(md.system))
    same(third.system, again.system)
    assert third.system["id"].max() == len(system) + 8 + 4


def test_runs_in_parts(tmp_path):
    """One seed over two runs is one run, a restart between them or not: the
    noise and the arrivals go on after an atom left."""
    system = shooting(slab(), 23.0)

    def controls(md):
        held, bathed = layers_of(system)
        extra = np.zeros(len(md.system) - len(system) + 1, dtype=bool)
        rows = len(md.system) == len(system)
        pad = (lambda m: m) if rows else (lambda m: np.append(m[:-1], extra))
        return [
            Hold(pad(held)),
            Langevin(pad(bathed), 300.0, damping=0.05, seed=5),
            Deposit("Cu", every=20, energy=20.0, seed=3),
        ]

    out = []
    path = tmp_path / "between.restart"
    for parts, saved in (((80,), False), ((40, 40), False), ((40, 40), True)):
        md = dynamics(system)
        for k, steps in enumerate(parts):
            if saved and k:
                md.save(path)
                md = MolecularDynamics.load(path, ZHOU)
            md.run(steps, controls=controls(md))
        out.append(md.system)
    assert len(out[0]) == len(system) - 1 + 4
    same(out[1], out[0])
    same(out[2], out[0])
