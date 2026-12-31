# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Monte Carlo of swaps on the GPU: the chain of the processor swap by
swap, whole energies, the enumerated transition matrix of a small ring, and
SwapAtoms in the dynamics. Skipped without the GPU part of MDAPY or a
device."""

import numpy as np
import pytest

from mdapy.calculators import EAM, _gpu
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms
from mdapy.simulation.monte_carlo import swap_monte_carlo

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from simulation import test_swap as fixed  # noqa: E402
from simulation import test_swap_atoms as moving  # noqa: E402

from calculators.eam_files import write_setfl  # noqa: E402


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    """Each potential on the processor and on the GPU."""
    folder = tmp_path_factory.mktemp("eam")
    out = {}
    for name, fs in (("alloy", False), ("fs", True)):
        write_setfl(folder / name, fs=fs)
        out[name] = (
            EAM(folder / name),
            EAM(folder / name, device="cuda", precision="double"),
        )
    # the swaps are in double precision with a potential in mixed too
    out["mixed"] = (out["alloy"][0], EAM(folder / "alloy", device="cuda"))
    names = ["Cu", "Ni", "Co"]
    out["zhou"] = (EAM.zhou(names), EAM.zhou(names, device="cuda"))
    return out


@pytest.mark.parametrize("max_distance", [None, 3.1])
@pytest.mark.parametrize(
    "form, cells, size, matrix, pbc",
    [
        ("alloy", (12, 12, 12), None, None, (True, True, True)),
        ("fs", (12, 12, 12), 200, None, (True, True, True)),  # many overlap
        ("zhou", (9, 9, 9), None, [[1, 0, 0], [0.2, 1, 0], [0.1, 0, 1]], (True,) * 3),
        ("fs", (8, 8, 5), 20, None, (True, True, False)),
        ("alloy", (1, 2, 3), 1, None, (True, True, True)),  # images of an atom
        ("fs", (2, 2, 2), 3, None, (True, True, True)),
    ],
)
def test_the_chain_of_the_processor(
    potentials, form, cells, size, matrix, pbc, max_distance
):
    """At least 10000 swaps drawn on the same places: the same ones attempted
    and accepted, in the same order, and the same energy."""
    system = fixed.alloy(cells, seed=3, matrix=matrix, pbc=pbc)
    if form == "zhou":
        kinds = np.random.default_rng(0).choice(["Cu", "Ni", "Co"], len(system))
        system = system.with_columns(element=list(kinds))
    mask = np.random.default_rng(1).random(len(system)) < 0.9
    a, b = (
        fixed.chain_of(
            system, p, seed=7, size=size, mask=mask, max_distance=max_distance
        )
        for p in potentials[form]
    )
    assert a.size == b.size and a.near == b.near
    assert (a.near > 0) == (max_distance is not None)
    assert a.energy() == pytest.approx(b.energy(), abs=1e-9)
    batches = max(100, -(-1000 // a.size))
    accepted = 0
    for part in range(10):
        one = a.run(batches, part * batches, 0.1)
        two = b.run(batches, part * batches, 0.1)
        assert one[:3] == two[:3] and one[4] == two[4]
        assert one[3] == pytest.approx(two[3], abs=1e-9)
        np.testing.assert_array_equal(a.origin, b.origin)
        np.testing.assert_array_equal(a.species, b.species)
        accepted += two[2]
    assert accepted > 100  # so that there is something to compare
    assert a.energy() == pytest.approx(b.energy(), abs=1e-9)
    changed = b.origin != np.arange(len(system))
    assert changed.any() and not changed[~mask].any()


def test_the_changes_of_a_batch_add_up(potentials):
    system = fixed.alloy((16, 16, 16), seed=1)
    cpu, gpu = potentials["fs"]
    chain = fixed.chain_of(system, gpu, size=200)
    energy = chain.energy()
    for batch in range(10):
        _, attempted, accepted, change, _ = chain.run(1, batch, 0.3)
        assert attempted > 2 and accepted > 0
        now = cpu.compute(
            system.with_columns(element=system["element"][chain.origin])
        ).energy
        assert energy + change == pytest.approx(now, abs=1e-8)
        energy = now


def test_the_transitions_of_the_rule(potentials):
    """As on the processor: the transitions counted of a small ring, against
    the matrix of the rule enumerated."""
    cpu, gpu = potentials["fs"]
    ring = fixed.ring((8, 2))
    exact = fixed.Exact(ring, cpu)
    chain = fixed.chain_of(ring, gpu, seed=12, size=3)
    away = fixed.excess(fixed.transitions(exact, chain, 100_000), exact.matrix(3))
    print("excess of chi squared, in its standard deviations:", away)
    assert away < 4.5
    chain = fixed.chain_of(ring, gpu, seed=13, size=3, max_distance=fixed._NEAR)
    counts = fixed.transitions(exact, chain, 100_000)
    away = fixed.excess(counts, exact.matrix(3, near=True))
    print("of neighbors:", away)
    assert away < 4.5


@pytest.mark.parametrize("max_distance", [None, 3.0])
def test_the_function(potentials, max_distance):
    """swap_monte_carlo in both places, its records and what stops it."""
    system = fixed.alloy((9, 9, 9), seed=2)
    options = {"temperature": 900.0, "swaps": 20_000, "record_every": 6_000, "seed": 5}
    options["max_distance"] = max_distance
    seen = []
    cpu, gpu = potentials["alloy"]
    a = swap_monte_carlo(system, cpu, **options)
    b = swap_monte_carlo(
        system, gpu, progress=lambda done, total: seen.append((done, total)), **options
    )
    assert seen[-1] == (b.drawn, b.drawn)
    for name in ("drawn", "attempted", "accepted"):
        assert a.records[name].equals(b.records[name])
    assert a.sweeps == b.sweeps
    np.testing.assert_allclose(a.records["energy"], b.records["energy"], atol=1e-8)
    assert (a.system["element"] == b.system["element"]).all()
    again = swap_monte_carlo(system, gpu, **options)
    assert again.records.equals(b.records)  # to the last bit
    token = CancelToken()

    def stop(done, total):
        token.cancel()

    with pytest.raises(Cancelled):
        swap_monte_carlo(
            system, gpu, temperature=900.0, swaps=10**9, record_every=10**9,
            progress=stop, cancel=token,
        )  # fmt: skip


def test_what_the_kernel_refuses(potentials):
    gpu = potentials["alloy"][1]
    system = fixed.alloy((3, 3, 3))
    chain = fixed.chain_of(system, gpu)
    with pytest.raises(ValueError, match="batch"):
        chain.size = 0
    with pytest.raises(ValueError, match="temperature"):
        chain.run(1, 0, 0.0)
    for pairs in ([(0, 0)], [(0, 9)]):
        with pytest.raises(ValueError, match="species"):
            gpu._swap_chain_on_device(pairs, 0)
    with pytest.raises(ValueError, match="cutoff"):
        gpu._swap_chain_on_device([(0, 1)], 0, 50.0)
    with pytest.raises(InvalidParameter, match="no two atoms"):
        fixed.chain_of(system, gpu, max_distance=0.5)
    with pytest.raises(InvalidParameter, match="two elements"):
        swap_monte_carlo(
            system.with_columns(element="Cu"), gpu, temperature=300.0, swaps=1
        )


# -- in the dynamics -------------------------------------------------------------


@pytest.mark.parametrize("max_distance", [None, 2.8])
@pytest.mark.parametrize(
    "options",
    [
        {"ensemble": "nve"},
        {"ensemble": "npt", "temperature": 900.0, "pressure": 0.0},
    ],
)
def test_the_run_of_the_processor(potentials, options, max_distance, tmp_path):
    """The atoms on the device are sorted by cells, the draws are not: the
    same swaps, and the same run after them; and a run from a restart file in
    the middle of one goes on as it did."""
    system = moving.alloy(8)
    swaps = SwapAtoms(
        every=7, swaps=300, temperature=900.0, seed=6, name="mc",
        max_distance=max_distance,
    )  # fmt: skip
    out = []
    for potential in potentials["alloy"]:
        md = MolecularDynamics(system, potential, timestep=0.002)
        md.run(60, thermo=20, controls=[swaps], **options)
        out.append(md)
    a, b = (md.system for md in out)
    assert (a["element"] != system["element"]).any()
    for name in ("element", "mass", "type"):
        assert (a[name] == b[name]).all()
    d = a.box.minimum_image(a["positions"] - b["positions"])
    assert abs(d).max() < 1e-8
    np.testing.assert_allclose(a["velocities"], b["velocities"], atol=1e-6)
    ta, tb = (md.thermo for md in out)
    for name in ("mc_attempted", "mc_accepted"):
        assert ta[name].equals(tb[name])
    if max_distance is not None:
        assert ta["mc_sweeps"].drop_nulls()[-1] > 0
        np.testing.assert_allclose(
            ta["mc_sweeps"].drop_nulls(), tb["mc_sweeps"].drop_nulls(), rtol=1e-12
        )
    for name in ("mc_energy", "potential_energy", "kinetic_energy", "pressure"):
        np.testing.assert_allclose(
            ta[name].drop_nulls(), tb[name].drop_nulls(), rtol=1e-8, atol=1e-7
        )

    path, gpu = tmp_path / "md.restart", potentials["alloy"][1]
    stopped = MolecularDynamics(system, gpu, timestep=0.002)
    frames = stopped.iterate(
        60, thermo=20, save_every=20, restart=path, restart_every=40,
        controls=[swaps], **options,
    )  # fmt: skip
    for _ in range(4):
        next(frames)
    again = MolecularDynamics.load(path, gpu)
    frames.close()
    assert again.step == 40
    again.resume()
    assert (again.system["element"] == b["element"]).all()
    d = b.box.minimum_image(again.system["positions"] - b["positions"])
    assert abs(d).max() < 1e-8


def test_the_energy_of_a_run(potentials):
    """At constant energy the total energy changes by the swaps alone, in
    mixed precision."""
    md = MolecularDynamics(moving.alloy(8), potentials["mixed"][1], timestep=0.001)
    md.run(400, ensemble="nve")
    start = md.thermo["total_energy"][-1]
    swaps = SwapAtoms(every=4, swaps=200, temperature=900.0, seed=1, name="mc")
    md.run(400, ensemble="nve", thermo=4, controls=swaps)
    thermo = md.thermo.drop_nulls("mc_energy")
    changed = thermo["total_energy"].to_numpy() - start
    added = thermo["mc_energy"].to_numpy()
    assert abs(added).max() > 5.0
    assert abs(changed - added).max() < 0.02 * abs(added).max()
    atoms = md.system
    assert abs(atoms["mass"] @ atoms["velocities"]).max() < 1e-2


def test_swaps_hold_the_temperature_of_each_element(potentials):
    """As on the processor, of masses 64 and 16."""
    ratio = moving.kinetic(potentials["alloy"][1], 6000)
    print("kinetic energy over the exact:", ratio)
    assert abs(ratio - 1.0).max() < 0.15
