# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Monte Carlo of swaps with MIRAP: the energy change of a swap against whole
energies for every part of the model that a swap touches, what the kept values
gather, the transitions of the kernel against the enumerated matrix, and the
models that are refused."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import MIRAP, LennardJones, Overlay, _gpu
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import num_threads
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms
from mdapy.simulation.monte_carlo import swap_monte_carlo
from mdapy.simulation.monte_carlo._swap import _Swaps
from simulation.test_swap import _KT, Exact, chain_of, excess, ring, transitions

FILES = Path(__file__).parents[1] / "calculators" / "mirap_files"
_ELEMENTS = ("Cr", "Co", "Ni")


def edited(source, path, edits):
    """A copy of a model file with the numbers after some of its keywords
    changed: edits, {keyword: function of the (n,) float64 numbers}. The
    numbers of a keyword reach to the next word."""
    words = (FILES / f"{source}.txt").read_text().split()
    for keyword, change in edits.items():
        start = words.index(keyword) + 1
        end = start
        while end < len(words) and words[end][0] in "-0123456789":
            end += 1
        assert end > start, keyword
        old = np.array(words[start:end], dtype=float)
        words[start:end] = [
            word if v == was else repr(float(v))
            for word, was, v in zip(words[start:end], old, change(old), strict=True)
        ]
    path.write_text(" ".join(words) + "\n")
    return path


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mirap")
    names = ("plain", "per_type_cutoffs", "zbl_takeover", "experts", "tier_s")
    out = {name: MIRAP(FILES / f"{name}.txt") for name in names}
    rng = np.random.default_rng(5)

    def by_center(values):
        # a table [center][neighbor][...] that is no longer the same for every
        # center, as mirap writes it
        pairs = values.reshape(9, -1)
        return (pairs * rng.uniform(0.6, 1.4, (9, 1))).ravel()

    changed = {
        "by_center": ("zbl_takeover", {"coef_rad": by_center, "coef_ang": by_center}),
        # the angular cutoff as far as the radial one, and further
        "equal": ("plain", {"cutoff": lambda _: [5.0, 5.0]}),
        "angular": ("plain", {"cutoff": lambda _: [4.0, 5.0]}),
        # a neighbor radial only for one element and angular for another; the
        # number of elements comes first
        "uneven": (
            "per_type_cutoffs",
            {"cutoff_per_type": lambda v: [v[0], 5.0, 2.8, 5.2, 4.6, 4.1, 3.9]},
        ),
        # windows of the takeover that reach beyond the angular cutoff of 4 Å
        "wide_takeover": (
            "zbl_takeover",
            {"takeover": lambda v: np.where(np.arange(18) % 2, 4.7, 3.2)},
        ),
    }
    for name, (source, edits) in changed.items():
        out[name] = MIRAP(edited(source, folder / f"{name}.txt", edits))
    return out


_MODELS = (
    "plain",
    "per_type_cutoffs",
    "zbl_takeover",
    "experts",
    "tier_s",
    "by_center",
    "equal",
    "angular",
    "uneven",
    "wide_takeover",
)


def alloy(cells, seed=0, shake=0.1, a=3.56, matrix=None, pbc=(True, True, True)):
    system = random_alloy(
        build_crystal("fcc", a, repeat=cells),
        {"Cr": 0.3, "Co": 0.3, "Ni": 0.4},
        seed=seed,
    )
    x = system["positions"] + np.random.default_rng(seed).normal(
        scale=shake, size=(len(system), 3)
    )
    box = system.box.matrix if matrix is None else system.box.matrix @ matrix
    if matrix is not None:
        x = x @ matrix
    return System(box=Box(box, pbc=pbc), positions=x, elements=system["element"])


def energy_of(potential, system, chain):
    """The whole energy of the atoms where the chain put them."""
    return potential.compute(
        system.with_columns(element=system["element"][chain.origin])
    ).energy


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize(
    "a, cells, matrix, pbc",
    [
        (3.56, (1, 1, 1), None, (True, True, True)),  # images of an atom in reach
        (3.56, (2, 2, 1), None, (True, True, True)),
        (3.56, (4, 4, 4), None, (True, True, True)),
        (3.56, (3, 3, 3), None, (True, False, False)),
        (3.56, (2, 3, 3), [[1, 0, 0], [0.3, 1, 0], [-0.2, 0.25, 1]], (True, True, True)),
        # pairs within the ZBL and inside the windows of its takeover
        (2.9, (3, 3, 3), None, (True, True, True)),
    ],
)  # fmt: skip
def test_one_swap_changes_the_whole_energy_by_as_much(
    potentials, name, a, cells, matrix, pbc
):
    potential = potentials[name]
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    system = alloy(cells, seed=3, a=a, matrix=matrix, pbc=pbc)
    before = potential.compute(system).energy
    seen = 0
    for seed in range(12):
        chain = chain_of(system, potential, seed=seed, size=1)
        assert chain.energy() == pytest.approx(before, abs=1e-9)
        # so hot that all go; a second swap starts from what the first left
        counts = chain.run(2, 0, 1e9)
        assert counts[:3] == (2, 2, 2)
        after = energy_of(potential, system, chain)
        assert counts[3] == pytest.approx(after - before, abs=1e-9)
        seen += abs(counts[3]) > 1e-3
    assert seen >= 6


@pytest.mark.parametrize("name", ["tier_s", "zbl_takeover", "uneven"])
@pytest.mark.parametrize("shell", [1, 2, 4, 9])
def test_partners_near_each_other(potentials, name, shell):
    """Partners that are neighbors, that have neighbors in common, and apart."""
    potential = potentials[name]
    system = alloy((5, 5, 5), seed=7)
    x, box = np.asarray(system["positions"]), system.box
    distances = np.linalg.norm(box.minimum_image(x - x[0]), axis=1)
    # the distances of the shells of fcc: a sqrt(k / 2)
    partner = int(np.argmin(abs(distances - 3.56 * np.sqrt(shell / 2))))
    mask = np.isin(np.arange(len(system)), [0, partner])
    names = system["element"].tolist()
    names[0], names[partner] = "Cr", "Ni"
    system = system.with_columns(element=names)
    chain = chain_of(system, potential, size=1, mask=mask)
    before = chain.energy()
    _, _, accepted, change, _ = chain.run(1, 0, 1e9)
    assert accepted == 1 and abs(change) > 1e-4
    after = energy_of(potential, system, chain)
    assert change == pytest.approx(after - before, abs=1e-9)
    # and back: what was kept is that of the start
    _, _, accepted, back, _ = chain.run(1, 1, 1e9)
    assert accepted == 1 and back == pytest.approx(-change, abs=1e-10)


def test_atoms_alone(potentials):
    """Atoms without a neighbor, whose swap changes nothing."""
    x = 20.0 * np.arange(1.0, 5.0)[:, None] * np.ones(3)
    system = System(
        x, Box(np.eye(3) * 100.0, pbc=(False,) * 3), elements=["Cr", "Co", "Ni", "Cr"]
    )
    for name in ("plain", "experts", "tier_s"):
        chain = chain_of(system, potentials[name], size=1)
        start = chain.energy()
        assert start == pytest.approx(
            potentials[name].compute(system).energy, abs=1e-10
        )
        counts = chain.run(20, 0, 0.05)
        assert counts[2] == counts[1] == 20
        assert counts[3] == pytest.approx(0.0, abs=1e-12)


def test_an_atom_between_two_swaps(potentials):
    """Two atoms 9 Å apart, whose radial functions alone see the one between
    them: their swaps are never both kept."""
    potential = potentials["plain"]  # cutoffs of 5 and 4 Å
    x = np.array([[10, 10, 10], [14.5, 10, 10], [19, 10, 10]], dtype=float)
    x = np.vstack([x, [[40, 40, 40], [60, 60, 60]]])
    system = System(
        x,
        Box(np.eye(3) * 80.0, pbc=(False,) * 3),
        elements=["Cr", "Ni", "Cr", "Co", "Co"],
    )
    before = potential.compute(system).energy
    for seed in range(40):
        chain = chain_of(system, potential, seed=seed, size=2, pairs=[("Cr", "Co")])
        drawn, _, accepted, change, kept = chain.run(1, 0, 1e9)
        # two swaps with an atom in common, or else the one between them
        assert (drawn, kept, accepted) == (2, 1, 1)
        after = energy_of(potential, system, chain)
        assert change == pytest.approx(after - before, abs=1e-10)


@pytest.mark.parametrize("name", ["plain", "experts", "wide_takeover"])
def test_batches_and_threads(potentials, name):
    """Swaps decided at once: their changes add up, on any number of threads."""
    system = alloy((14, 14, 14), seed=1)
    potential = potentials[name]
    ends = []
    for threads in (1, 2, 4):
        with num_threads(threads):
            chain = chain_of(system, potential, size=40)
            energy = chain.energy()
            changes = []
            for batch in range(8):
                _, attempted, accepted, change, _ = chain.run(1, batch, 0.3)
                assert attempted > 2 and accepted > 0
                now = energy_of(potential, system, chain)
                assert energy + change == pytest.approx(now, abs=5e-9)
                energy = now
                changes.append(change)
            ends.append((chain.origin, changes))
    for origin, changes in ends[1:]:
        np.testing.assert_array_equal(origin, ends[0][0])
        assert changes == ends[0][1]


def test_what_the_kept_values_gather(potentials):
    """Thousands of swaps accepted and nothing computed again: the changes
    still add up to that of the whole energy."""
    potential = potentials["zbl_takeover"]
    system = alloy((4, 4, 4), seed=2)
    chain = chain_of(system, potential, seed=5)
    start = chain.energy()
    _, _, accepted, change, _ = chain.run(12_000 // chain.size, 0, 5.0)
    assert accepted > 8000
    now = energy_of(potential, system, chain)
    off = start + change - now
    print(f"{accepted} swaps accepted: off by {off} eV of {now - start} eV")
    assert abs(off) < 1e-8


def ring_of(folder):
    """The ring of the enumerated transitions and the file of a model with cutoffs
    that depend on the elements and an energy that tells the arrangements
    apart."""
    path = edited(
        "per_type_cutoffs",
        folder / "ring.txt",
        {
            "cutoff_per_type": lambda v: [v[0], 5.0, 5.0, 3.4, 2.7, 4.0, 4.0],
            # the linear term, in proportion to the features
            "linear": lambda v: 40.0 * v,
        },
    )
    copper = ring((8, 2))
    names = ["Cr" if e == "Cu" else "Co" for e in copper["element"]]
    return copper.with_columns(element=names), path


def test_the_kernel_makes_the_transitions_of_the_rule(tmp_path):
    system, path = ring_of(tmp_path)
    potential = MIRAP(path)
    exact = Exact(system, potential)
    assert np.ptp(exact.energies) > 2 * _KT
    right = exact.matrix(3)
    assert exact.violation(right) < 1e-12
    chain = chain_of(system, potential, seed=3, size=3)
    away = excess(transitions(exact, chain, 50_000), right)
    print("excess of chi squared, in its standard deviations:", away)
    assert away < 4.5


# -- the function and the dynamics ---------------------------------------------


@pytest.mark.parametrize("name", ["experts", "tier_s"])
def test_the_function(potentials, name):
    potential = potentials[name]
    system = alloy((4, 4, 4), seed=2)
    options = {"temperature": 300.0, "swaps": 1500}
    result = swap_monte_carlo(system, potential, seed=1, **options)
    end = result.system
    assert (end["element"] != system["element"]).any()
    assert result.records["energy"][-1] < result.records["energy"][0]
    assert potential.compute(end).energy == pytest.approx(end.info["energy"], abs=1e-9)
    near = swap_monte_carlo(system, potential, max_distance=3.1, **options)
    assert near.sweeps > 0


def test_in_molecular_dynamics(potentials):
    """A phase changes the energy by what it records."""
    potential = potentials["experts"]
    system = alloy((3, 3, 3), shake=0.0).with_columns(mass=55.0)
    ends = []
    for controls in (
        [],
        [SwapAtoms(every=1, swaps=50, temperature=3000.0, seed=4, name="mc")],
    ):
        with MolecularDynamics(system, potential, timestep=0.0005) as md:
            md.velocities(300, seed=1)
            md.run(1, ensemble="nve", controls=controls)
            ends.append((md.thermo[-1], md.system))
    (without, _), (last, moved) = ends
    assert last["mc_accepted"][0] > 0
    change = last["potential_energy"][0] - without["potential_energy"][0]
    assert change == pytest.approx(last["mc_energy"][0], abs=1e-9)
    assert last["potential_energy"][0] == pytest.approx(
        potential.compute(moved).energy, abs=1e-9
    )


# -- what is refused -----------------------------------------------------------


def test_models_refused(potentials):
    system = alloy((3, 3, 3))
    options = {"temperature": 300.0, "swaps": 10}
    for name, message in (
        ("one_message", "without message layers"),
        ("two_messages", "without message layers"),
        ("magnetic", "magnetic"),
        ("magnetic_message", "magnetic"),
    ):
        potential = MIRAP(FILES / f"{name}.txt")
        with pytest.raises(InvalidParameter, match=message):
            swap_monte_carlo(system, potential, **options)
        # the kernel does not take them either
        with pytest.raises(ValueError, match="without message layers and magnetic"):
            potential._swap_chain(
                system, NeighborList.build(system, potential.cutoff), [(0, 1)], None, 0
            )
    with pytest.raises(InvalidParameter, match="an EAM, a NEP or a MIRAP potential"):
        both = Overlay([potentials["plain"], LennardJones([0.1, 2.5], 5.0)])
        swap_monte_carlo(system, both, **options)


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_the_model_given_to_the_gpu(monkeypatch, precision):
    """A MIRAP on the GPU gives its swaps there the file, the elements and the
    amounts of the atoms at hand, its precision and the atoms; it reads the
    file once."""
    made, reads, files = [], [], []

    class Chain:
        near = 0

        def __init__(self, *given, nothing=False):
            made.append((*given, nothing))

        def place(self, *given):
            made.append(given)

        def place_atoms(self, *given):
            made.append(given)

    def read(*given):
        reads.append(given)
        return given

    module = SimpleNamespace(
        MirapFile=lambda path: files.append(path) or path,
        make_mirap=lambda *given: given,
        SwapMirap=read,
        SwapChain=Chain,
    )
    monkeypatch.setattr(_gpu, "cuda", lambda: module)
    path = FILES / "experts.txt"
    potential = MIRAP(path, device="cuda", precision=precision)
    system = alloy((3, 3, 3)).with_columns(element=["Cr", "Ni", "Ni"] * 36)
    mask = system["positions"][:, 0] < 5.0
    neighbors = NeighborList.build(system, potential.cutoff)
    swaps = _Swaps(potential, system, None, mask, 3)
    assert isinstance(swaps.chain(system, neighbors), Chain)
    model, atoms = made
    # Cr and Ni of the three elements of the file, one to two
    assert reads == [(str(path), [0, 2], [1.0, 2.0])]
    assert model == (reads[0], [(0, 1)], 3, 0.0, precision, False)
    np.testing.assert_array_equal(atoms[0], potential._species(system))
    np.testing.assert_array_equal(atoms[4], neighbors.j)
    np.testing.assert_array_equal(atoms[-1], mask)
    # and in the dynamics, whatever the potential has computed since
    potential._species(alloy((3, 3, 3)))
    swaps.chain_on_device("atoms", "list", ("box",), atoms[0])
    assert made[2] == model and made[3][:3] == ("atoms", "list", "box")
    assert len(reads) == 1
    swaps = _Swaps(potential, alloy((3, 3, 3)), None, None, 3)
    swaps.chain(alloy((3, 3, 3)), neighbors)
    assert len(reads) == 2 and made[4][0] == reads[1] != reads[0]
    assert files == [str(path)]  # the file itself once, for every composition
