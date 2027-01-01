# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Atoms that come and go on the GPU, with EAM, NEP and MIRAP: the rounds of the
processor point by point, whose rule its tests show to be right, whole energies of
the processor, points on an atom, the functions, and ExchangeAtoms in the dynamics.
Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

from mdapy.calculators import MIRAP, NEP, _gpu
from mdapy.calculators._base import _exchange_chain, _insertions
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.properties.thermodynamics import insertion_chemical_potential
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import ExchangeAtoms, SwapAtoms
from mdapy.simulation.monte_carlo import grand_canonical_monte_carlo

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from simulation import test_exchange as fixed  # noqa: E402
from simulation import test_semi_grand as elements  # noqa: E402
from simulation.test_exchange_atoms import holed  # noqa: E402
from simulation.test_swap_atoms import dynamics  # noqa: E402

from calculators.nep_files import write_nep  # noqa: E402

_MODELS = (*elements._MODELS, "high")


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    """Each potential on the processor and, in double precision, on the GPU."""
    folder = tmp_path_factory.mktemp("models")
    cpu = elements.models(folder)
    gpu = elements.models(folder, device="cuda", precision="double")
    high = write_nep(folder / "high", l_max=(6, 2, 1))
    cpu["high"] = NEP(high)
    gpu["high"] = NEP(high, device="cuda", precision="double")
    return {name: (cpu[name], gpu[name]) for name in cpu}


def same_rounds(cpu, gpu, system, spots, kt, ratios, min_distance, within=1e-8):
    """The same points come and go in both places, in as many steps, and the energy
    is that of the atoms there are in the end."""
    clouds = [fixed.Cloud(system, p, "Ni", spots, seed=4) for p in (cpu, gpu)]
    one, two = (c.chain() for c in clouds)
    nothing = clouds[0].gas.nothing
    assert one.energy() == pytest.approx(two.energy(), abs=within)
    came = went = 0
    for number, ratio in enumerate(ratios):
        a = one.round(number, kt, ratio, min_distance)
        b = two.round(number, kt, ratio, min_distance)
        assert a[:4] == b[:4] and a[5:] == b[5:]
        assert a[4] == pytest.approx(b[4], abs=within)
        np.testing.assert_array_equal(one.species, two.species)
        came, went = came + b[1], went + b[3]
    assert came > 0 and went > 0
    whole = clouds[0].energy(two.species != nothing)
    assert two.energy() == pytest.approx(whole, abs=within)
    return came


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize("box", fixed._BOXES)
def test_the_rounds_of_the_processor(potentials, name, box):
    cells, matrix, pbc = fixed._BOXES[box]
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    system, _ = elements.system_of(
        name, cells, seed=3, shake=0.1, matrix=matrix, pbc=pbc
    )
    rng = np.random.default_rng(1)
    system = system.gather(np.flatnonzero(rng.random(len(system)) < 0.7))
    fractions = rng.random((25, 3))
    fractions[:3] = [[0.0, 0.5, 0.5], [1.0, 0.25, 0.0], [0.5, 1.0 - 1e-16, 1.0]]
    spots = fractions @ system.box.matrix
    same_rounds(*potentials[name], system, spots, 2.0, (1.0, -4.0, 1.0, -4.0), 0.8)


@pytest.mark.parametrize("name", ["fs", "nep cutoffs", "high", "uneven", "tier_s"])
def test_many_points_at_once(potentials, name):
    """More than the device computes at once, with a host and from no atom."""
    system, _ = elements.system_of(name, (7, 7, 7), seed=2)
    system = system.gather(np.flatnonzero(system["element"] != "Ni"))
    rng = np.random.default_rng(5)
    spots = rng.random((3000, 3)) @ system.box.matrix
    assert same_rounds(*potentials[name], system, spots, 1.0, (2.0, -2.0), 1.0) > 100
    empty = System(
        box=Box(np.diag([21.0, 20.5, 22.0])), positions=np.zeros((0, 3)), elements=[]
    )
    spots = rng.random((600, 3)) @ empty.box.matrix
    same_rounds(*potentials[name], empty, spots, 1.0, (2.0, -2.0), 1.0)


@pytest.mark.parametrize("name", fixed._MIRAPS)
def test_a_mirap_in_mixed_precision(potentials, name):
    cpu = potentials[name][0]
    mixed = MIRAP(cpu.path, device="cuda", precision="mixed")
    system, _ = elements.system_of(name, (4, 4, 4), seed=3, shake=0.1)
    spots = np.random.default_rng(3).random((60, 3)) @ system.box.matrix
    same_rounds(cpu, mixed, system, spots, 1.0, (1.0, -3.0), 1.0, within=5e-4)


@pytest.mark.parametrize("name", _MODELS)
def test_insertions(potentials, name):
    system, _ = elements.system_of(name, (3, 3, 3), seed=6)
    points = np.random.default_rng(2).random((40, 3)) @ system.box.matrix
    those = len(system) + np.arange(40)
    one, two = (
        _insertions(c.gas, c.box, c.positions, c.neighbors, those)
        for c in (fixed.Cloud(system, p, "Ni", points) for p in potentials[name])
    )
    np.testing.assert_allclose(two, one, atol=1e-9, rtol=1e-11)


@pytest.mark.parametrize("name", ["fs", "nep", *fixed._MIRAPS])
def test_a_point_on_an_atom(potentials, name):
    cpu, gpu = potentials[name]
    fixed.test_a_point_on_an_atom({name: gpu}, name)
    assert cpu.device == "cpu" and gpu.device == "cuda"


@pytest.mark.filterwarnings("ignore:the chemical potential may not")
@pytest.mark.parametrize("name", ["alloy", "nep", "tier_s"])
def test_the_functions(potentials, name):
    """Of the whole path: the same atoms after some rounds, and the same chemical
    potential of insertions."""
    cpu, gpu = potentials[name]
    system, _ = elements.system_of(name, (4, 4, 4), seed=2)
    options = {"temperature": 3000.0, "min_distance": 1.2, "seed": 5}
    one, two = (
        insertion_chemical_potential([system], p, "Ni", trials=300, **options)
        for p in (cpu, gpu)
    )
    assert two.chemical_potential == pytest.approx(one.chemical_potential, abs=1e-9)
    options |= {"chemical_potential": one.chemical_potential, "rounds": 6}
    one, two = (
        grand_canonical_monte_carlo(system, p, element="Ni", **options)
        for p in (cpu, gpu)
    )
    for column in ("n", "inserted", "removed"):
        assert one.records[column].equals(two.records[column])
    np.testing.assert_allclose(one.records["energy"], two.records["energy"], atol=1e-7)
    np.testing.assert_array_equal(one.system["positions"], two.system["positions"])
    assert two.records["inserted"][-1] > 0 and two.records["removed"][-1] > 0


@pytest.mark.parametrize("name", ["alloy", "nep", "tier_s"])
def test_in_the_dynamics(potentials, tmp_path, name):
    """The same atoms come and go as on the processor, and the run after them is the
    same; the forces go with the atoms."""
    system = holed()
    if name == "tier_s":
        kinds = np.where(system["element"] == "Cu", "Cr", "Ni")
        system = system.with_columns(element=kinds)
    controls = [
        ExchangeAtoms(
            "Ni", every=6, chemical_potential=-4.0 if name == "alloy" else 0.0,
            min_distance=1.5, temperature=3000.0, seed=6, trials=60, name="h",
        ),
        SwapAtoms(every=12, swaps=20, temperature=900.0, seed=6, name="sw"),
    ]  # fmt: skip
    runs = []
    for potential in potentials[name]:
        md = dynamics(system, potential)
        md.run(24, ensemble="nve", thermo=6, controls=controls)
        runs.append(md)
    one, two = (md.thermo for md in runs)
    last = two[-1]
    assert last["h_inserted"][0] > 0 or last["h_removed"][0] > 0
    for column in ("atoms", "h_n", "h_inserted", "h_removed", "sw_accepted"):
        assert one[column].equals(two[column])
    np.testing.assert_allclose(
        one["potential_energy"], two["potential_energy"], atol=1e-6
    )
    a, b = (md.system for md in runs)
    np.testing.assert_array_equal(a["id"], b["id"])
    assert abs(a.box.minimum_image(a["positions"] - b["positions"])).max() < 1e-7
    path = tmp_path / "md.restart"
    md = dynamics(system, potentials[name][1])
    frames = md.iterate(
        24, save_every=6, restart=path, restart_every=12, ensemble="nve",
        thermo=6, controls=controls,
    )  # fmt: skip
    for _ in range(4):
        next(frames)
    frames.close()
    again = MolecularDynamics.load(path, potentials[name][1])
    again.resume()
    c = again.system
    np.testing.assert_array_equal(b["id"], c["id"])
    assert abs(b.box.minimum_image(b["positions"] - c["positions"])).max() < 1e-7


def test_the_kernel_checks_what_it_is_given(potentials):
    gpu = potentials["fs"][1]
    with pytest.raises(ValueError, match="with nothing"):
        cuda.ExchangeChain(gpu._swap_chain_on_device([], 0), 1)
    bare = cuda.ExchangeChain(gpu._swap_chain_on_device([], 0, nothing=True), 1)
    with pytest.raises(RuntimeError, match="no atoms"):
        bare.round(0, 1.0, 0.0, 1.0)
    system, _ = elements.system_of("fs", (2, 2, 2))
    cloud = fixed.Cloud(system, gpu, "Ni", np.zeros((1, 3)))
    with pytest.raises(ValueError, match="positive temperature"):
        cloud.chain().round(0, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="at most the cutoff"):
        cloud.chain().round(0, 1.0, 0.0, 50.0)
    cloud.movable[:] = True
    with pytest.raises(ValueError, match="of the gas or nothing"):
        cloud.chain()
    cloud.gas = cloud.gas._replace(gas=7)
    with pytest.raises(ValueError, match="species of the potential"):
        cloud.chain()
    held = {}
    cloud = fixed.Cloud(system, gpu, "Ni", np.zeros((1, 3)))
    rest = cloud.box, cloud.positions, cloud.neighbors, cloud.movable, 1, held
    assert _exchange_chain(cloud.gas, *rest) is _exchange_chain(cloud.gas, *rest)
