# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Monte Carlo of swaps with NEP on the GPU: the chain of the processor swap
by swap, whole energies of the processor, what the kept values gather, the
enumerated transition matrix of a small ring, and SwapAtoms in the dynamics.
Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import NEP, _gpu
from mdapy.simulation import MolecularDynamics, swap_monte_carlo
from mdapy.simulation.controls import SwapAtoms

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from simulation import test_swap as fixed  # noqa: E402
from simulation import test_swap_nep as nep  # noqa: E402

from calculators.nep_files import write_nep  # noqa: E402

_MODELS = nep._MODELS | {
    # harmonics beyond l = 4, and three elements
    "high": {"l_max": (6, 2, 1)},
    "three": {
        "elements": ("Cu", "Ni", "Co"),
        "cutoffs": ((3.5, 3.0), (5.0, 4.5), (4.2, 4.0)),
        "zbl": "flexible",
    },
}


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    """Each model on the processor and on the GPU."""
    folder = tmp_path_factory.mktemp("nep")
    out = {}
    for name, options in _MODELS.items():
        path = write_nep(folder / name, **options)
        # the swaps are in double precision with a potential in mixed too
        precision = "mixed" if name == "plain" else "double"
        out[name] = NEP(path), NEP(path, device="cuda", precision=precision)
    return out


def crystal(name, cells, **options):
    system = fixed.alloy(cells, **options)
    if name == "three":
        kinds = np.random.default_rng(0).choice(["Cu", "Ni", "Co"], len(system))
        system = system.with_columns(element=list(kinds))
    return system


@pytest.mark.parametrize("max_distance", [None, 3.1])
@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize(
    "cells, size, matrix, pbc",
    [
        ((10, 10, 10), None, None, (True, True, True)),
        ((8, 8, 8), 100, [[1, 0, 0], [0.2, 1, 0], [0.1, 0, 1]], (True,) * 3),
        ((6, 6, 5), 10, None, (True, True, False)),
        ((1, 2, 3), 1, None, (True, True, True)),  # images of an atom
        ((2, 2, 2), 3, None, (True, True, True)),
    ],
)
def test_the_chain_of_the_processor(
    potentials, name, cells, size, matrix, pbc, max_distance
):
    """The swaps drawn on the same places: the same ones attempted and accepted,
    in the same order, and the same energy."""
    system = crystal(name, cells, seed=3, shake=0.2, matrix=matrix, pbc=pbc)
    mask = np.random.default_rng(1).random(len(system)) < 0.9
    a, b = (
        fixed.chain_of(
            system, p, seed=7, size=size, mask=mask, max_distance=max_distance
        )
        for p in potentials[name]
    )
    assert a.size == b.size and a.near == b.near
    assert a.energy() == pytest.approx(b.energy(), abs=1e-9)
    batches = max(20, -(-200 // a.size))
    accepted = 0
    for part in range(5):
        one = a.run(batches, part * batches, 0.5)
        two = b.run(batches, part * batches, 0.5)
        assert one[:3] == two[:3] and one[4] == two[4]
        assert one[3] == pytest.approx(two[3], abs=1e-9)
        np.testing.assert_array_equal(a.origin, b.origin)
        np.testing.assert_array_equal(a.species, b.species)
        accepted += two[2]
    assert accepted > 10  # so that there is something to compare
    assert a.energy() == pytest.approx(b.energy(), abs=1e-9)


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize("cells", [(1, 1, 1), (2, 2, 1), (3, 3, 3)])
def test_one_swap_changes_the_whole_energy_by_as_much(potentials, name, cells):
    cpu, gpu = potentials[name]
    system = crystal(name, cells, seed=3, shake=0.25)
    before = cpu.compute(system).energy
    seen = 0
    for seed in range(12):
        chain = fixed.chain_of(system, gpu, seed=seed, size=1)
        assert chain.energy() == pytest.approx(before, abs=1e-10)
        _, _, accepted, change, _ = chain.run(2, 0, 1e9)
        assert accepted == 2
        after = cpu.compute(
            system.with_columns(element=system["element"][chain.origin])
        ).energy
        assert change == pytest.approx(after - before, abs=1e-10)
        seen += abs(change) > 1e-3
    assert seen >= 6


@pytest.mark.parametrize("name", ["universal", "cutoffs"])
def test_the_changes_of_a_batch_add_up(potentials, name):
    cpu, gpu = potentials[name]
    system = fixed.alloy((14, 14, 14), seed=1)
    chain = fixed.chain_of(system, gpu, size=40)
    energy = chain.energy()
    for batch in range(10):
        _, attempted, accepted, change, _ = chain.run(1, batch, 0.3)
        assert attempted > 2 and accepted > 0
        now = cpu.compute(
            system.with_columns(element=system["element"][chain.origin])
        ).energy
        assert energy + change == pytest.approx(now, abs=2e-9)
        energy = now


def test_what_the_kept_values_gather(potentials):
    """More than 100 000 swaps accepted and nothing computed again."""
    cpu, gpu = potentials["cutoffs"]
    system = fixed.alloy((4, 4, 4), seed=2)
    chain = fixed.chain_of(system, gpu, seed=5)
    start = chain.energy()
    _, _, accepted, change, _ = chain.run(150_000 // chain.size, 0, 5.0)
    assert accepted > 100_000
    now = cpu.compute(
        system.with_columns(element=system["element"][chain.origin])
    ).energy
    off = start + change - now
    print(f"{accepted} swaps accepted: off by {off} eV of {now - start} eV")
    assert abs(off) < 1e-8


@pytest.mark.parametrize("near", [False, True])
def test_the_transitions_of_the_rule(tmp_path, near):
    """As on the processor, on its ring whose pairs reach as far as their
    elements let them."""
    path = write_nep(
        tmp_path / "ring", cutoffs=((5.0, 5.0), (0.6, 0.6)), seed=4, neurons=8
    )
    system = fixed.ring((8, 2))
    exact = fixed.Exact(system, NEP(path))
    chain = fixed.chain_of(
        system, NEP(path, device="cuda"), seed=3, size=3,
        max_distance=3.1 if near else None,
    )  # fmt: skip
    counts = fixed.transitions(exact, chain, 100_000)
    away = fixed.excess(counts, exact.matrix(3, near=near))
    print("excess of chi squared, in its standard deviations:", away)
    assert away < 4.5


@pytest.mark.parametrize("max_distance", [None, 3.0])
def test_the_function(potentials, max_distance):
    """swap_monte_carlo in both places; again, to the last bit."""
    system = fixed.alloy((9, 9, 9), seed=2)
    options = {"temperature": 900.0, "swaps": 5_000, "record_every": 1_500, "seed": 5}
    options["max_distance"] = max_distance
    a, b, c = (
        swap_monte_carlo(system, p, **options)
        for p in (*potentials["universal"], potentials["universal"][1])
    )
    for name in ("drawn", "attempted", "accepted"):
        assert a.records[name].equals(b.records[name])
    np.testing.assert_allclose(a.records["energy"], b.records["energy"], atol=1e-8)
    assert (a.system["element"] == b.system["element"]).all()
    assert b.records.equals(c.records)


@pytest.mark.parametrize("max_distance", [None, 2.9])
def test_the_run_of_the_processor(potentials, max_distance, tmp_path):
    """In the dynamics: the same swaps and the same run after them, so that the
    forces are those of the new species; and a run from a restart file."""
    system = random_alloy(
        build_crystal("fcc", 3.6, repeat=(6, 6, 6)), {"Cu": 0.5, "Ni": 0.5}, seed=0
    )
    system = system.with_columns(mass=np.where(system["element"] == "Cu", 64.0, 59.0))
    swaps = SwapAtoms(
        every=4, swaps=100, temperature=2000.0, seed=4, name="mc",
        max_distance=max_distance,
    )  # fmt: skip
    options = {"ensemble": "nve", "thermo": 8, "controls": [swaps]}

    def dynamics(potential):
        md = MolecularDynamics(system, potential, timestep=0.0005)
        md.velocities(300, seed=1)
        return md

    cpu, gpu = potentials["cutoffs"]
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

    path = tmp_path / "md.restart"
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


def test_the_energy_of_a_run(potentials):
    """At constant energy the total energy changes by the swaps alone: the pairs
    that NEP keeps by species are those of the atoms after them."""
    system = random_alloy(
        build_crystal("fcc", 3.6, repeat=(6, 6, 6)), {"Cu": 0.5, "Ni": 0.5}, seed=0
    ).with_columns(mass=60.0)
    md = MolecularDynamics(system, potentials["plain"][1], timestep=0.0005)
    md.velocities(300, seed=1)
    md.run(20, ensemble="nve")
    start = md.thermo["total_energy"][-1]
    swaps = SwapAtoms(every=2, swaps=200, temperature=3000.0, seed=1, name="mc")
    md.run(100, ensemble="nve", thermo=2, controls=swaps)
    thermo = md.thermo.drop_nulls("mc_energy")
    changed = thermo["total_energy"].to_numpy() - start
    added = thermo["mc_energy"].to_numpy()
    print("added", added[-1], "off", abs(changed - added).max())
    assert abs(added).max() > 1.0
    assert abs(changed - added).max() < 0.02 * abs(added).max()
