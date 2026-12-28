# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamics on the GPU in boxes thinner than the cutoff and the skin, on
the stand-in for the GPU: the atoms, their supercell and the changes between
the two (simulation/_device.py). tests/cuda/test_thin_box_dynamics.py runs a
GPU."""

import pytest

from mdapy.calculators import EAM, _gpu
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms
from simulation import thin_boxes

from calculators.gpu_stand_in import stand_in

ON = {"device": "cuda"}


@pytest.fixture(autouse=True)
def gpu(monkeypatch):
    monkeypatch.setattr(_gpu, "cuda", stand_in)


@pytest.mark.parametrize("name", thin_boxes.ENSEMBLES)
def test_the_ensembles(name):
    thin_boxes.ensemble(ON, name, 40)


@pytest.mark.parametrize("name", ["nphug", "msst"])
def test_shocks(name):
    thin_boxes.shock(ON, name, 40)


def test_a_box_that_becomes_thin_and_thick_again():
    thin_boxes.through_the_reach(ON, 200)


def test_a_box_whose_copies_change():
    thin_boxes.deformed(ON, 80)


def test_partly_periodic_boxes():
    thin_boxes.partly_periodic(ON, 40)


def test_one_atom():
    thin_boxes.one_atom(ON, 40)


def test_the_controls():
    thin_boxes.controlled(ON, 40)


@pytest.mark.parametrize("target", ["ufm", "springs", "gas"])
def test_a_switch(target):
    thin_boxes.switched(ON, target, 40)


def test_the_heat_flux():
    thin_boxes.heat(ON, 40)


def test_electronic_stopping():
    thin_boxes.stopped(ON, 40)


@pytest.mark.parametrize("name", thin_boxes.MOMENTS)
def test_moments(name):
    thin_boxes.moments(ON, name, 20)


def test_a_restart(tmp_path):
    thin_boxes.restarted(ON, tmp_path / "md.restart", 80)


def test_atoms_that_arrive():
    thin_boxes.arrivals(ON, 200)


def test_swaps(monkeypatch):
    """The chain of a list of the box itself, and the atoms traded on the
    device; the swaps of the processor stand in for those of the GPU."""
    system = thin_boxes.cell((1, 1, 4), shake=0.0)
    swaps = SwapAtoms(every=5, swaps=20, temperature=900.0, seed=6, name="mc")
    out = []
    for options in ({}, ON):
        potential = EAM.zhou(thin_boxes.ZHOU, **options)
        if options:
            monkeypatch.setattr(
                potential, "_swap_chain", EAM.zhou(thin_boxes.ZHOU)._swap_chain
            )
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300.0, seed=1)
            md.run(40, thermo=10, controls=swaps)
            out.append((md.system, md.thermo))
    thin_boxes.same(*out, columns=("mc_energy",))
    a, b = (s for s, _ in out)
    assert (a["element"] == b["element"]).all()
    assert (a["element"] != system["element"]).any()
