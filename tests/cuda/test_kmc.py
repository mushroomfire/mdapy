# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Kinetic Monte Carlo with a potential on the GPU against the same potential
on the processor. Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

from mdapy.analysis import CoordinationNumber
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM, _gpu
from mdapy.properties.transport import vineyard_rate
from mdapy.simulation.monte_carlo import find_events, kinetic_monte_carlo

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)


def vacancy():
    a = 3.615
    crystal = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
    system = add_vacancies(crystal, atoms=[0])
    site = crystal["positions"][0]
    near = (
        np.linalg.norm(system.box.minimum_image(system["positions"] - site), axis=1)
        < 0.8 * a
    )
    return system, near


def test_the_events_on_the_gpu_are_those_on_the_processor():
    """The same searches, from the same displacements: the same hops, over the
    same barriers. That the searches find all twelve hops is checked on the
    processor (tests/simulation/test_kmc.py)."""
    system, near = vacancy()
    cpu, gpu = (
        find_events(system, potential, temperature=500.0, centers=near, max_searches=5)
        for potential in (EAM.zhou(["Cu"]), EAM.zhou(["Cu"], device="cuda"))
    )
    assert gpu.outcomes == cpu.outcomes and gpu.searches == cpu.searches == 5
    assert len(gpu.events) == len(cpu.events) >= 3
    barriers = [np.sort(catalog.events["barrier"].to_numpy()) for catalog in (cpu, gpu)]
    np.testing.assert_allclose(barriers[1], barriers[0], atol=2e-3)
    assert barriers[1].mean() == pytest.approx(barriers[0].mean(), abs=2e-4)
    # each saddle point of the processor is one of the GPU, whatever the order
    for saddle in cpu.saddles:
        apart = [
            np.abs(system.box.minimum_image(other["positions"] - saddle["positions"]))
            for other in gpu.saddles
        ]
        assert min(d.max() for d in apart) < 0.05


def test_a_walk_on_the_gpu():
    system, _ = vacancy()
    walk = kinetic_monte_carlo(
        system,
        EAM.zhou(["Cu"], device="cuda"),
        temperature=500.0,
        steps=2,
        centers=lambda state: (
            CoordinationNumber(cutoff=3.0).compute(state).coordination < 12
        ),
        max_searches=3,
        prefactor="vineyard",
    )
    # every state a vacancy: the same energy, over a hop of the same barrier
    assert len(walk.catalogs) >= 2
    np.testing.assert_allclose(walk.energies, walk.energies[0], atol=1e-3)
    np.testing.assert_allclose(walk.barriers, 0.5505, atol=2e-3)
    # the first state alone is searched, and the prefactors of its hops, from
    # differences of the forces in double precision, are those of the whole cell
    first = walk.catalogs[0]
    assert all(c.searches == 0 for c in walk.catalogs[1:])
    exact = vineyard_rate(first.system, first.saddles[0], EAM.zhou(["Cu"]))
    assert first.events["prefactor"][0] == pytest.approx(exact.prefactor, rel=1e-3)
