# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the tests of the swaps on the GPU ask of every potential. Each takes the
potential on the processor and that on the GPU."""

import numpy as np
import pytest
from simulation.test_swap import chain_of

from mdapy.simulation import MolecularDynamics
from mdapy.simulation.monte_carlo import swap_monte_carlo


def energy_of(potential, system, chain):
    """The whole energy of the atoms where the chain put them."""
    return potential.compute(
        system.with_columns(element=system["element"][chain.origin])
    ).energy


def same_chain(cpu, gpu, system, kt=0.5, within=1e-9, **options):
    """The swaps drawn on the same places: the same ones attempted and accepted,
    in the same order, and the same energy."""
    a, b = (chain_of(system, p, seed=7, **options) for p in (cpu, gpu))
    assert a.size == b.size and a.near == b.near
    assert a.energy() == pytest.approx(b.energy(), abs=within)
    batches = max(20, -(-200 // a.size))
    accepted = 0
    for part in range(5):
        one = a.run(batches, part * batches, kt)
        two = b.run(batches, part * batches, kt)
        assert one[:3] == two[:3] and one[4] == two[4]
        assert one[3] == pytest.approx(two[3], abs=within)
        np.testing.assert_array_equal(a.origin, b.origin)
        np.testing.assert_array_equal(a.species, b.species)
        accepted += two[2]
    assert accepted > 10  # so that there is something to compare
    assert a.energy() == pytest.approx(b.energy(), abs=within)


def one_swap(cpu, gpu, system, seeds=12, within=1e-10):
    """The change of one swap, and of a second from what it left, is that of the
    whole energy."""
    before = cpu.compute(system).energy
    seen = 0
    for seed in range(seeds):
        chain = chain_of(system, gpu, seed=seed, size=1)
        assert chain.energy() == pytest.approx(before, abs=within)
        _, _, accepted, change, _ = chain.run(2, 0, 1e9)
        assert accepted == 2
        after = energy_of(cpu, system, chain)
        assert change == pytest.approx(after - before, abs=within)
        seen += abs(change) > 1e-3
    assert seen >= seeds // 2


def batch_adds_up(cpu, gpu, system, batches=10, size=40):
    """The changes of the swaps of a batch add up to that of the whole energy."""
    chain = chain_of(system, gpu, size=size)
    energy = chain.energy()
    for batch in range(batches):
        _, attempted, accepted, change, _ = chain.run(1, batch, 0.3)
        assert attempted > 2 and accepted > 0
        now = energy_of(cpu, system, chain)
        assert energy + change == pytest.approx(now, abs=2e-9)
        energy = now


def kept_values_gather(cpu, gpu, system, swaps, least, within=1e-8):
    """Many swaps accepted and nothing computed again."""
    chain = chain_of(system, gpu, seed=5)
    start = chain.energy()
    _, _, accepted, change, _ = chain.run(swaps // chain.size, 0, 5.0)
    assert accepted > least
    now = energy_of(cpu, system, chain)
    off = start + change - now
    print(f"{accepted} swaps accepted: off by {off} eV of {now - start} eV")
    assert abs(off) < within


def same_function(cpu, gpu, system, max_distance, swaps=5_000):
    """swap_monte_carlo in both places; again, to the last bit."""
    options = {"temperature": 900.0, "swaps": swaps, "record_every": swaps // 3}
    a, b, c = (
        swap_monte_carlo(system, p, seed=5, max_distance=max_distance, **options)
        for p in (cpu, gpu, gpu)
    )
    for name in ("drawn", "attempted", "accepted"):
        assert a.records[name].equals(b.records[name])
    np.testing.assert_allclose(a.records["energy"], b.records["energy"], atol=1e-8)
    assert (a.system["element"] == b.system["element"]).all()
    assert b.records.equals(c.records)


def same_run(cpu, gpu, system, swaps, path, timestep=0.0005):
    """In the dynamics, with the swaps of the control named "mc": the same swaps
    and the same run after them, so that the forces are those of the new species;
    and a run from the restart file path."""
    options = {"ensemble": "nve", "thermo": 8, "controls": [swaps]}

    def dynamics(potential):
        md = MolecularDynamics(system, potential, timestep=timestep)
        md.velocities(300, seed=1)
        return md

    out = [dynamics(cpu), dynamics(gpu)]
    for md in out:
        md.run(24, **options)
    a, b = (md.system for md in out)
    assert (a["element"] != system["element"]).any()
    for name in ("element", "mass"):
        assert (a[name] == b[name]).all()
    d = a.box.minimum_image(a["positions"] - b["positions"])
    assert abs(d).max() < 1e-8
    np.testing.assert_allclose(a["velocities"], b["velocities"], atol=1e-6)
    ta, tb = (md.thermo for md in out)
    assert ta["mc_accepted"].equals(tb["mc_accepted"])
    for name in ("mc_energy", "potential_energy", "kinetic_energy"):
        np.testing.assert_allclose(
            ta[name].drop_nulls(), tb[name].drop_nulls(), rtol=1e-8, atol=1e-7
        )
    assert tb["potential_energy"][-1] == pytest.approx(cpu.compute(b).energy, abs=1e-7)

    frames = dynamics(gpu).iterate(
        24, save_every=8, restart=path, restart_every=16, **options
    )
    for _ in range(4):
        next(frames)
    again = MolecularDynamics.load(path, gpu)
    frames.close()
    assert again.step == 16
    again.resume()
    assert (again.system["element"] == b["element"]).all()
    d = b.box.minimum_image(again.system["positions"] - b["positions"])
    assert abs(d).max() < 1e-8
