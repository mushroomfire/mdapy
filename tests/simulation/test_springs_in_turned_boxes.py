# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Springs to sites in the dynamics of boxes that are not along the axes, where
the atoms move in the turned frame of LAMMPS: the sites turn with them."""

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, Overlay, Springs
from mdapy.simulation import MolecularDynamics, _integrator
from mdapy.simulation.controls import Switch

_TURN = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0]
_TURN *= np.sign(np.linalg.det(_TURN))
_COPPER = EAM.zhou(["Cu"])


def crystal(turn=None, left_handed=False):
    """Copper off its sites, in a tilted box; the whole turned, its second and
    third vectors exchanged."""
    sites = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    rng = np.random.default_rng(0)
    off = sites["positions"] + rng.normal(scale=0.08, size=(len(sites), 3))
    v = rng.normal(scale=2.0, size=(len(sites), 3))
    matrix = np.array(sites.box.matrix)
    matrix[1, 0] += matrix[0, 0]  # the same lattice
    turn = np.eye(3) if turn is None else turn
    if left_handed:
        matrix = matrix[[0, 2, 1]]
    system = sites.with_box(mdapy.Box(matrix @ turn)).with_columns(
        positions=off @ turn, velocities=v @ turn
    )
    return system, Springs(sites["positions"] @ turn, np.linspace(1, 4, len(sites)))


def alone(springs):
    return springs


def over_copper(springs):
    return Overlay([_COPPER, springs])


def nested(springs):
    return Overlay([Overlay([springs, _COPPER]), _COPPER])


def after(system, potential, steps, **options):
    with MolecularDynamics(system, potential, timestep=0.001) as md:
        md.run(steps, **options)
        out = md.system
        place = out["positions"] + out["image"] @ out.box.matrix
        return place, out["velocities"], md.thermo["potential_energy"].to_numpy()


@pytest.mark.parametrize("make", [alone, over_copper, nested])
@pytest.mark.parametrize("left_handed", [False, True])
def test_first_step_and_path(make, left_handed):
    """The energy of the start, and the forces that the first step takes, are
    those of compute; the atoms then move as in the box along the axes."""
    system, springs = crystal(_TURN, left_handed)
    potential = make(springs)
    there = potential.compute(system)
    places, v, energies = after(system, potential, 1)
    assert energies[0] == pytest.approx(there.energy, rel=1e-10)
    # velocity Verlet: x1 = x0 + dt v0 + dt² F / 2m
    forces = (places - system["positions"]) / 0.001 - system["velocities"]
    forces *= 2 * 63.546 / 0.001 * _integrator._MVV2E
    wrap = np.linalg.inv(system.box.matrix)
    assert np.abs(np.round((places - system["positions"]) @ wrap)).max() == 0
    np.testing.assert_allclose(forces, there.forces, atol=1e-5)

    plain, its_springs = crystal()
    x, u, e = after(plain, make(its_springs), 60)
    places, v, energies = after(system, potential, 60)
    np.testing.assert_allclose(places, x @ _TURN, atol=1e-9)
    np.testing.assert_allclose(v, u @ _TURN, atol=1e-8)
    np.testing.assert_allclose(energies, e, atol=1e-9)


@pytest.mark.parametrize("make", [alone, over_copper])
def test_target_of_a_switch(make):
    """At the end of a switching, when the target alone is there."""
    (system, springs), (plain, its_springs) = crystal(_TURN), crystal()
    x, _, e = after(plain, _COPPER, 40, controls=[Switch(make(its_springs))])
    places, _, energies = after(system, _COPPER, 40, controls=[Switch(make(springs))])
    np.testing.assert_allclose(places, x @ _TURN, atol=1e-9)
    np.testing.assert_allclose(energies, e, atol=1e-9)


def test_restart(tmp_path):
    """The potential is given again, with its sites as at the start."""
    system, springs = crystal(_TURN)
    with MolecularDynamics(system, springs, timestep=0.001) as md:
        md.run(20)
        md.save(tmp_path / "restart")
        md.run(20)
        whole = md.system
    md = MolecularDynamics.load(tmp_path / "restart", springs)
    md.run(20)
    np.testing.assert_allclose(md.system["positions"], whole["positions"], atol=1e-11)


def test_others_stay_themselves():
    """Nothing is made anew where no site turns."""
    _, springs = crystal()
    both = over_copper(springs)
    for calculator in (springs, both, _COPPER, None):
        assert _integrator._in_frame(calculator, np.eye(3)) is calculator
    pair = Overlay([_COPPER, _COPPER])
    assert _integrator._in_frame(pair, _TURN) is pair
    assert _integrator._in_frame(both, _TURN).calculators[0] is _COPPER
