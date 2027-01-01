# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Monte Carlo of swaps with NEP: the energy change of a swap against whole
energies, what the kept values gather, the transitions of the kernel against
the enumerated matrix where the reach of a pair depends on its elements, and
the potentials that are refused."""

from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import NEP, LennardJones, Overlay, _gpu
from mdapy.core.threads import num_threads
from mdapy.errors import FileFormatError, InvalidParameter
from mdapy.neighbor import NeighborList
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms
from mdapy.simulation.monte_carlo import swap_monte_carlo
from mdapy.simulation.monte_carlo._swap import _Swaps
from simulation.test_swap import _KT, Exact, alloy, chain_of, excess, ring, transitions

from calculators.nep_files import write_nep

_MODELS = {
    "plain": {},
    "universal": {"zbl": "universal"},
    "typewise": {"zbl": "typewise"},
    "flexible": {"zbl": "flexible"},
    # the reach of a pair depends on its elements, the angular one of nickel
    # beyond the radial one of copper
    "cutoffs": {"cutoffs": ((3.5, 3.0), (5.0, 4.5)), "zbl": "universal"},
    "simple": {"l_max": (3, 0, 0), "cutoffs": ((5.0, 5.0),)},
}


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    folder = tmp_path_factory.mktemp("nep")
    return {
        name: NEP(write_nep(folder / name, **options))
        for name, options in _MODELS.items()
    }


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize(
    "cells, matrix, pbc",
    [
        ((1, 1, 1), None, (True, True, True)),  # several images of an atom in reach
        ((2, 2, 1), None, (True, True, True)),
        ((3, 3, 3), None, (True, False, False)),
        ((2, 3, 3), [[1, 0, 0], [0.3, 1, 0], [-0.2, 0.25, 1]], (True, True, True)),
    ],
)
def test_one_swap_changes_the_whole_energy_by_as_much(
    potentials, name, cells, matrix, pbc
):
    potential = potentials[name]
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    # shaken so much that some atoms are within the range of the repulsion
    system = alloy(cells, seed=3, shake=0.25, matrix=matrix, pbc=pbc)
    before = potential.compute(system).energy
    seen = 0
    for seed in range(12):
        chain = chain_of(system, potential, seed=seed, size=1)
        assert chain.energy() == pytest.approx(before, abs=1e-10)
        # so hot that all go; a second swap starts from what the first left
        drawn, attempted, accepted, change, kept = chain.run(2, 0, 1e9)
        assert (drawn, kept, attempted, accepted) == (2, 2, 2, 2)
        after = potential.compute(
            system.with_columns(element=system["element"][chain.origin])
        ).energy
        assert change == pytest.approx(after - before, abs=1e-10)
        seen += abs(change) > 1e-3
    assert seen >= 6


@pytest.mark.parametrize("name", ["universal", "cutoffs"])
def test_batches_and_threads(potentials, name):
    """Swaps decided at once: their changes add up, on any number of threads."""
    system = alloy((14, 14, 14), seed=1)
    potential = potentials[name]
    ends = []
    for threads in (1, 4):
        with num_threads(threads):
            chain = chain_of(system, potential, size=40)
            energy = chain.energy()
            for batch in range(10):
                _, attempted, accepted, change, _ = chain.run(1, batch, 0.3)
                assert attempted > 2 and accepted > 0
                now = potential.compute(
                    system.with_columns(element=system["element"][chain.origin])
                ).energy
                assert energy + change == pytest.approx(now, abs=2e-9)
                energy = now
            ends.append(chain.origin)
    np.testing.assert_array_equal(*ends)


def test_what_the_kept_values_gather(potentials):
    """More than 100 000 swaps accepted and nothing computed again: the changes
    still add up to that of the whole energy."""
    potential = potentials["cutoffs"]
    system = alloy((4, 4, 4), seed=2)
    chain = chain_of(system, potential, seed=5)
    start = chain.energy()
    _, _, accepted, change, _ = chain.run(150_000 // chain.size, 0, 5.0)
    assert accepted > 100_000
    now = potential.compute(
        system.with_columns(element=system["element"][chain.origin])
    ).energy
    off = start + change - now
    print(f"{accepted} swaps accepted: off by {off} eV of {now - start} eV")
    assert abs(off) < 1e-8


# -- detailed balance ----------------------------------------------------------


class Reach(Exact):
    """With one more rule that breaks the balance, "reach": claims within the
    cutoffs of the elements that are there."""

    def __init__(self, system, potential, cutoffs):
        super().__init__(system, potential)
        self.cutoffs = cutoffs
        rows = NeighborList.build(system, potential.cutoff)
        self.pairs = [
            list(zip(rows.j[a:b].tolist(), rows.distances[a:b].tolist()))
            for a, b in zip(rows.offsets[:-1], rows.offsets[1:])
        ]

    def clash(self, p, q, overlap, state):
        if overlap != "reach":
            return super().clash(p, q, overlap, state)

        def claimed(pair):
            return {*pair} | {
                j
                for i in pair
                for j, r in self.pairs[i]
                if r < 0.5 * (self.cutoffs[state[i]] + self.cutoffs[state[j]])
            }

        return bool(claimed(p) & claimed(q))


@pytest.fixture(scope="module")
def reach(tmp_path_factory):
    """A ring whose nickel atoms do not see each other, and copper and nickel
    only at some of the distances."""
    path = tmp_path_factory.mktemp("nep") / "ring"
    cutoffs = (5.0, 0.6)
    potential = NEP(
        write_nep(path, cutoffs=((5.0, 5.0), (0.6, 0.6)), seed=4, neurons=8)
    )
    system = ring((8, 2))
    return system, potential, Reach(system, potential, cutoffs)


@pytest.mark.parametrize("near", [False, True])
def test_the_kernel_makes_the_transitions_of_the_rule(reach, near):
    """As for EAM; and claims that depend on the elements break the balance."""
    system, potential, exact = reach
    assert np.ptp(exact.energies) > 2 * _KT
    right = exact.matrix(3, near=near)
    assert exact.violation(right) < 1e-12
    for overlap in ("cutoff", "atoms", "reach"):
        wrong = exact.violation(exact.matrix(2, overlap, near=near))
        print(overlap, wrong)
        assert wrong > 1e-5
    chain = chain_of(
        system, potential, seed=3, size=3, max_distance=3.1 if near else None
    )
    batches, limit = 100_000, 4.5
    away = excess(transitions(exact, chain, batches), right)
    print("excess of chi squared, in its standard deviations:", away)
    assert away < limit


# -- the function and the dynamics ---------------------------------------------


def test_the_function(potentials):
    system = alloy((5, 5, 5), seed=2)
    potential = potentials["universal"]
    result = swap_monte_carlo(system, potential, temperature=900.0, swaps=4000, seed=1)
    end = result.system
    assert (end["element"] != system["element"]).any()
    assert result.records["energy"][-1] < result.records["energy"][0]
    assert potential.compute(end).energy == pytest.approx(end.info["energy"], abs=1e-9)
    near = swap_monte_carlo(
        system, potential, temperature=900.0, swaps=400, max_distance=3.1
    )
    assert near.sweeps > 0


def test_in_molecular_dynamics(potentials, tmp_path):
    """A phase changes the energy by what it records, and a run goes on from a
    restart file as it did."""
    potential = potentials["universal"]
    system = random_alloy(
        build_crystal("fcc", 3.6, repeat=(3, 3, 3)), {"Cu": 0.5, "Ni": 0.5}, seed=0
    ).with_columns(mass=60.0)

    def dynamics():
        md = MolecularDynamics(system, potential, timestep=0.0005)
        md.velocities(300, seed=1)
        return md

    swaps = SwapAtoms(every=1, swaps=50, temperature=3000.0, seed=4, name="mc")
    without, md = dynamics(), dynamics()
    without.run(1, ensemble="nve")
    md.run(1, ensemble="nve", controls=[swaps])
    first, last = without.thermo[-1], md.thermo[-1]
    assert last["mc_accepted"][0] > 0
    change = last["potential_energy"][0] - first["potential_energy"][0]
    assert change == pytest.approx(last["mc_energy"][0], abs=1e-10)
    assert last["potential_energy"][0] == pytest.approx(
        potential.compute(md.system).energy, abs=1e-10
    )

    path = tmp_path / "md.restart"
    options = {"ensemble": "nve", "thermo": 4, "controls": [swaps]}
    whole = dynamics()
    whole.run(12, **options)
    frames = dynamics().iterate(
        12, save_every=4, restart=path, restart_every=8, **options
    )
    for _ in range(4):
        next(frames)
    again = MolecularDynamics.load(path, potential)
    frames.close()
    assert again.step == 8
    again.resume()
    assert (again.system["element"] == whole.system["element"]).all()
    d = system.box.minimum_image(again.system["positions"] - whole.system["positions"])
    assert abs(d).max() < 1e-9


# -- what is refused -----------------------------------------------------------


def test_the_model_given_to_the_gpu(tmp_path, monkeypatch):
    """A NEP on the GPU gives its swaps there the model and the atoms."""
    made = []

    class Chain:
        near = 0

        def __init__(self, *given):
            made.append(given)

        def place(self, *given):
            made.append(given)

    module = SimpleNamespace(make_nep=lambda *given: given, SwapChain=Chain)
    monkeypatch.setattr(_gpu, "cuda", lambda: module)
    potential = NEP(write_nep(tmp_path / "nep.txt"), device="cuda")
    system = alloy((3, 3, 3))
    mask = system["positions"][:, 0] < 5.0
    neighbors = NeighborList.build(system, potential.cutoff)
    chain = _Swaps(potential, system, None, mask, 3).chain(system, neighbors)
    assert isinstance(chain, Chain)
    model, atoms = made
    assert model[0][0] == 2 and model[-4:] == ([(1, 0)], 3, 0.0, False)
    np.testing.assert_array_equal(atoms[0], potential._species(system))
    np.testing.assert_array_equal(atoms[4], neighbors.j)
    np.testing.assert_array_equal(atoms[-1], mask)


def test_what_is_refused(potentials, tmp_path):
    system = alloy((3, 3, 3))
    potential = potentials["plain"]
    options = {"temperature": 300.0, "swaps": 10}
    # an energy that is not the model's alone, though each part is a sum
    both = Overlay([potential, LennardJones([0.1, 2.5], 5.0)])
    with pytest.raises(
        InvalidParameter, match="an EAM, a NEP or a MIRAP potential, not Over"
    ):
        swap_monte_carlo(system, both, **options)
    with pytest.raises(InvalidParameter, match="MIRAP potential, not Overlay"):
        MolecularDynamics(system.with_columns(mass=60.0), both, timestep=0.001).run(
            1,
            ensemble="nve",
            controls=[SwapAtoms(every=1, swaps=1, temperature=300.0)],
        )
    # charges, dipoles and polarizabilities are not read at all
    text = (write_nep(tmp_path / "nep.txt")).read_text()
    for kind in ("nep4_charge1", "nep4_zbl_charge2", "nep4_dipole", "nep4_polarizability"):  # fmt: skip
        path = tmp_path / kind
        path.write_text(text.replace("nep4 ", kind + " ", 1))
        with pytest.raises(FileFormatError, match="unsupported model"):
            NEP(path)


def test_the_kernel_checks_the_species(potentials, monkeypatch):
    system = alloy((3, 3, 3))
    potential = potentials["plain"]
    swaps = _Swaps(potential, system, None, None, 0)
    neighbors = NeighborList.build(system, potential.cutoff)
    monkeypatch.setattr(
        NEP, "_species", lambda self, system: np.full(len(system), 7, np.int32)
    )
    with pytest.raises(ValueError, match="species"):
        swaps.chain(system, neighbors)
