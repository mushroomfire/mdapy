# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Monte Carlo of changes of element on the GPU, with EAM, NEP and MIRAP:
the chain of the processor change by change, whose rule its tests show to be
right, whole energies of the processor, what the kept values gather, the
enumerated transition matrix of a small ring, the function, and ChangeElements in
the dynamics. Skipped without the GPU part of MDAPY or a device."""

from functools import partial

import numpy as np
import pytest

from mdapy.calculators import EAM, MIRAP, NEP, _gpu
from mdapy.core.threads import CancelToken
from mdapy.elements import atomic_masses
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import ChangeElements, Hold, SwapAtoms
from mdapy.simulation.monte_carlo import semi_grand_monte_carlo
from mdapy.simulation.monte_carlo._semi_grand import _turned

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from simulation import test_change_elements as moving  # noqa: E402
from simulation import test_semi_grand as fixed  # noqa: E402
from simulation.test_swap import excess  # noqa: E402
from simulation.test_swap_mirap import FILES  # noqa: E402
from simulation.test_swap_mirap import alloy as three_elements  # noqa: E402

from calculators.nep_files import write_nep  # noqa: E402

_MODELS = (*fixed._MODELS, "high")


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    """Each potential on the processor and, in double precision, on the GPU."""
    folder = tmp_path_factory.mktemp("models")
    cpu = fixed.models(folder)
    gpu = fixed.models(folder, device="cuda", precision="double")
    high = write_nep(folder / "high", l_max=(6, 2, 1))
    cpu["high"] = NEP(high)
    gpu["high"] = NEP(high, device="cuda", precision="double")
    return {name: (cpu[name], gpu[name]) for name in cpu}


def same_chain(cpu, gpu, system, names, kt=0.5, within=1e-9, **options):
    """The changes drawn at the same places: the same ones attempted and
    accepted, in the same order, and the same energy; free, and with a fraction
    held, where each decision depends on those before it."""
    q = len(names)
    places = len(system) if options.get("mask") is None else options["mask"].sum()
    gains = np.linspace(0.0, 0.2, q).tolist()
    held = [40.0 / places] + [0.0] * (q - 1), [0.3 * places] + [0.0] * (q - 1)
    for stiffness, targets in ([[0.0] * q] * 2, held):
        a, b = (fixed.chain_of(system, p, names, seed=7, **options) for p in (cpu, gpu))
        assert a.size == b.size and a.numbers.sum() == b.numbers.sum() == places
        assert a.energy() == pytest.approx(b.energy(), abs=within)
        batches = max(20, -(-200 // a.size))
        accepted = 0
        for part in range(5):
            one, two = (
                c.run(batches, part * batches, kt, gains, stiffness, targets)
                for c in (a, b)
            )
            assert one[:3] == two[:3]
            assert one[3] == pytest.approx(two[3], abs=within)
            np.testing.assert_array_equal(a.members, b.members)
            np.testing.assert_array_equal(a.numbers, b.numbers)
            accepted += two[2]
        assert accepted > 10  # so that there is something to compare
        assert a.energy() == pytest.approx(b.energy(), abs=within)


@pytest.fixture(params=["whole", "cut"])
def way(request, monkeypatch):
    """A MIRAP computes a batch whole, or in parts of few atoms, each of whose
    changes are decided before the next part."""
    if request.param == "cut":
        monkeypatch.setattr(
            cuda, "SwapChain", partial(cuda.SwapChain, team=16, at_once=150)
        )
    return request.param


_CELLS = pytest.mark.parametrize(
    "cells, size, matrix, pbc",
    [
        ((10, 10, 10), None, None, (True, True, True)),
        # many overlap
        ((8, 8, 8), 300, [[1, 0, 0], [0.2, 1, 0], [0.1, 0, 1]], (True,) * 3),
        ((6, 6, 5), 10, None, (True, True, False)),
        ((1, 2, 3), 1, None, (True, True, True)),  # images of an atom
        ((2, 2, 2), 3, None, (True, True, True)),
    ],
)


@_CELLS
@pytest.mark.parametrize("name", _MODELS)
def test_the_chain_of_the_processor(potentials, name, cells, size, matrix, pbc):
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    system, names = fixed.system_of(
        name, cells, seed=3, shake=0.1, matrix=matrix, pbc=pbc
    )
    mask = np.random.default_rng(1).random(len(system)) < 0.9
    same_chain(*potentials[name], system, names, size=size, mask=mask)


@pytest.mark.parametrize("name", fixed._MIRAPS)
def test_a_mirap_in_parts_and_in_mixed_precision(potentials, way, name):
    system, names = fixed.system_of(name, (8, 8, 8), seed=3, shake=0.1)
    same_chain(*potentials[name], system, names)
    cpu = potentials[name][0]
    mixed = MIRAP(cpu.path, device="cuda", precision="mixed")
    small, names = fixed.system_of(name, (5, 5, 5), seed=3, shake=0.1)
    same_chain(cpu, mixed, small, names, size=10, within=2e-4)


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_how_a_batch_is_divided(potentials, precision):
    """However many atoms are computed at once, the same bits."""
    potential = MIRAP(FILES / "tier_s.txt", device="cuda", precision=precision)
    system, names = fixed.system_of("tier_s", (10, 10, 10), seed=1)
    weights = [0.0, 0.1, 0.2], [0.01, 0.0, 0.0], [900.0, 0.0, 0.0]
    ends = []
    for at_once in (1 << 15, 1000, 64):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cuda, "SwapChain", partial(cuda.SwapChain, at_once=at_once))
            chain = fixed.chain_of(system, potential, names, size=60)
        start = chain.energy()
        run = chain.run(10, 0, 0.3, *weights)
        ends.append((start, run, chain.energy(), chain.members))
    for end in ends[1:]:
        assert end[:3] == ends[0][:3]
        np.testing.assert_array_equal(end[3], ends[0][3])


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize("cells", [(1, 1, 1), (2, 2, 1), (3, 3, 3)])
def test_one_change_changes_the_whole_energy_by_as_much(potentials, name, cells):
    cpu, gpu = potentials[name]
    system, names = fixed.system_of(name, cells, seed=3, shake=0.2)
    before = cpu.compute(system).energy
    for seed in range(6):
        chain = fixed.chain_of(system, gpu, names, seed=seed, size=1)
        counts = chain.run(2, 0, 1e9, *fixed.free(names))
        assert counts[:3] == (2, 2, 2)
        after = fixed.energy_of(cpu, system, chain, names)
        assert counts[3] == pytest.approx(after - before, abs=1e-9)


@pytest.mark.parametrize("name", ["fs", "nep cutoffs", "uneven"])
def test_what_the_kept_values_gather(potentials, name):
    """Many changes accepted and nothing computed again."""
    cpu, gpu = potentials[name]
    system, names = fixed.system_of(name, (4, 4, 4), seed=2)
    chain = fixed.chain_of(system, gpu, names, seed=5)
    start = chain.energy()
    _, _, accepted, change = chain.run(
        40_000 // chain.size, 0, 50.0, *fixed.free(names)
    )
    assert accepted > 20_000
    now = fixed.energy_of(cpu, system, chain, names)
    assert start + change == pytest.approx(now, abs=2e-8)


@pytest.mark.parametrize("held", [False, True])
def test_the_transitions_of_the_rule(potentials, held):
    """As on the processor: the transitions counted of a small ring, against the
    matrix of the rule enumerated."""
    cpu, gpu = potentials["fs"]
    system, exact = fixed.exact_two(cpu, held)
    chain = fixed.chain_of(system, gpu, exact.names, seed=12, size=3)
    away = excess(exact.transitions(chain, 60_000), exact.matrix(3))
    print("excess of chi squared, in its standard deviations:", away)
    assert away < 4.5


def test_the_function(potentials):
    """semi_grand_monte_carlo in both places; again, to the last bit; its
    progress, and what stops it."""
    system, _ = fixed.system_of("alloy", (9, 9, 9), seed=2)
    options = {
        "temperature": 900.0, "changes": 20_000, "record_every": 6_000, "seed": 5,
        "chemical_potentials": {"Cu": 0.0, "Ni": 0.27}, "fractions": {"Cu": 0.4},
        "stiffness": 2.0, "equilibration": 5_000,
    }  # fmt: skip
    cpu, gpu = potentials["alloy"]
    seen = []
    a = semi_grand_monte_carlo(system, cpu, **options)
    b = semi_grand_monte_carlo(
        system, gpu, progress=lambda *at: seen.append(at), **options
    )
    for name in ("drawn", "attempted", "accepted", "n_Cu", "n_Ni"):
        assert a.records[name].equals(b.records[name])
    for name in ("energy", "mu_Cu"):
        np.testing.assert_allclose(a.records[name], b.records[name], atol=1e-8)
    assert (a.system["element"] == b.system["element"]).all()
    assert seen[-1] == (b.drawn, b.drawn)
    again = semi_grand_monte_carlo(system, gpu, **options)
    assert again.records.equals(b.records)
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        semi_grand_monte_carlo(system, gpu, cancel=token, **options)


def test_the_kernel_checks_what_it_is_given(potentials):
    gpu = potentials["alloy"][1]
    system, names = fixed.system_of("alloy", (3, 3, 3), seed=2)
    chain = gpu._swap_chain_on_device([], 0)
    for members in ([0, 0], [0, 7], [1]):
        with pytest.raises(ValueError, match="species"):
            cuda.ChangeChain(chain, members)
    bare = cuda.ChangeChain(chain, [0, 1])
    with pytest.raises(RuntimeError, match="no atoms"):
        bare.run(1, 0, 0.1, *fixed.free(names))
    chain = fixed.chain_of(system, gpu, names)
    with pytest.raises(ValueError, match="batch"):
        chain.size = 0
    with pytest.raises(ValueError, match="temperature"):
        chain.run(1, 0, 0.0, *fixed.free(names))
    with pytest.raises(ValueError, match="weight"):
        chain.run(1, 0, 0.1, [0.0], [0.0], [0.0])
    with pytest.raises(ValueError, match="no atom"):
        fixed.chain_of(system, gpu, names, mask=np.zeros(len(system), dtype=bool))


# -- in the dynamics -------------------------------------------------------------


def same_run(cpu, gpu, system, controls, path, timestep=0.0005, within=1e-8):
    """The same changes and the same run after them, so that the forces, the
    masses and the velocities are those of the new elements; and a run from a
    restart file."""
    options = {"ensemble": "nve", "thermo": 8, "controls": controls}
    system = system.with_columns(mass=atomic_masses(system["element"].tolist()))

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
    assert abs(d).max() < within
    np.testing.assert_allclose(a["velocities"], b["velocities"], atol=100 * within)
    ta, tb = (md.thermo for md in out)
    counted = [c for c in ta.columns if c.startswith(("mc_n", "mc_a", "sw_a"))]
    assert ta.select(counted).equals(tb.select(counted))
    for name in ("mc_energy", "potential_energy", "kinetic_energy"):
        np.testing.assert_allclose(
            ta[name].drop_nulls(), tb[name].drop_nulls(), rtol=1e-8, atol=10 * within
        )
    assert tb["potential_energy"][-1] == pytest.approx(
        cpu.compute(b).energy, abs=10 * within
    )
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
    assert abs(d).max() < within


@pytest.mark.parametrize("name", ["alloy", "nep cutoffs", "tier_s", "uneven"])
@pytest.mark.parametrize(
    "cells, others",
    [
        ((7, 7, 7), ()),
        ((7, 7, 7), ("swaps",)),
        ((7, 7, 7), ("hold",)),
        ((2, 3, 3), ()),  # thinner than the cutoff and the skin
    ],
)
def test_the_run_of_the_processor(potentials, tmp_path, name, cells, others):
    system, names = fixed.system_of(name, cells, seed=4, shake=0.05)
    held = np.zeros(len(system), dtype=bool)
    if "hold" in others:
        held[: len(system) // 5] = True
    controls = [
        ChangeElements(
            every=4, changes=60, temperature=8000.0, seed=3, name="mc",
            chemical_potentials=dict.fromkeys(names, 0.0), fractions={names[0]: 0.5},
            stiffness=2.0, mask=~held,
        ),
    ]  # fmt: skip
    if "hold" in others:
        controls.append(Hold(held))
    if "swaps" in others:
        controls.append(
            SwapAtoms(every=8, swaps=40, temperature=4000.0, seed=3, name="sw")
        )
    same_run(*potentials[name], system, controls, tmp_path / "md.restart")


def test_elements_that_come_and_go(tmp_path):
    """A MIRAP whose species are counted among the elements there are: one that
    none has at the start comes, with another model on the GPU."""
    path = FILES / "per_type_cutoffs.txt"
    cpu, gpu = MIRAP(path), MIRAP(path, device="cuda", precision="double")
    system = three_elements((6, 6, 6), seed=2)
    kinds = np.where(system["element"] == "Cr", "Cr", "Ni")
    full = [
        cpu.compute(
            system.with_columns(element=np.where(kinds == "Ni", e, kinds))
        ).energy
        for e in ("Co", "Ni")
    ]
    even = (full[1] - full[0]) / (kinds == "Ni").sum()  # eV an atom
    changes = ChangeElements(
        every=4, changes=100, temperature=3000.0, seed=5, name="mc",
        chemical_potentials={"Co": 0.0, "Ni": even},
    )  # fmt: skip
    same_run(
        cpu, gpu, system.with_columns(element=kinds), [changes], tmp_path / "md.restart"
    )


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_the_energy_of_a_run(potentials, precision):
    """What the changes add is what the total energy changes by, with an EAM in
    mixed precision too, whose changes are in double; and the momentum stays 0,
    with forces of single precision to what these add, also without changes."""
    path = potentials["alloy"][0].path
    system = moving.alloy(8)
    md = MolecularDynamics(
        system, EAM(path, device="cuda", precision=precision), timestep=0.001
    )
    md.velocities(600, seed=2)
    md.run(
        200, ensemble="nve", thermo=200,
        controls=[ChangeElements(**moving._GIVEN, temperature=600.0, seed=1, name="mc")],
    )  # fmt: skip
    first, last = md.thermo[0], md.thermo[-1]
    total = [t["potential_energy"][0] + t["kinetic_energy"][0] for t in (first, last)]
    assert last["mc_accepted"][0] > 1000
    added = last["mc_energy"][0]
    print("added by the changes:", added, "off by", total[1] - total[0] - added)
    assert total[1] - total[0] == pytest.approx(added, rel=1e-3)
    np.testing.assert_allclose(
        md.system["mass"] @ md.system["velocities"],
        0.0,
        atol=1e-8 if precision == "double" else 2e-3,
    )


def test_an_average_atom_is_refused(potentials):
    with pytest.raises(InvalidParameter, match="average"):
        semi_grand_monte_carlo(
            moving.alloy(),
            potentials["zhou"][1].average([0.5, 0.5]),
            temperature=300.0,
            changes=10,
            chemical_potentials={"Cu": 0.0, "Ni": 0.0},
        )


@pytest.mark.parametrize("free", [True, False])
def test_the_velocities_of_the_new_masses(potentials, free):
    """The rotation of the processor, and what it keeps: the kinetic energy and, of
    free atoms, a total momentum of zero."""
    system = moving.alloy(6)
    rng = np.random.default_rng(3)
    masses = system["mass"]
    new = np.where(rng.random(len(system)) < 0.3, 200.0, masses)
    v = rng.normal(size=(len(system), 3))
    v -= (masses @ v) / masses.sum()
    atoms = cuda.Atoms(len(system))
    atoms.set_species(np.zeros(len(system), dtype=np.int32))
    atoms.set_positions(np.ascontiguousarray(system["positions"]))
    atoms.set_masses(np.ascontiguousarray(masses))
    atoms.set_velocities(np.ascontiguousarray(v))
    atoms.change_masses(new, free)
    out = atoms.velocities()
    np.testing.assert_allclose(out, _turned(v, masses, new, free), atol=1e-13)
    assert new @ (out**2).sum(axis=1) == pytest.approx(
        masses @ (v**2).sum(axis=1), rel=1e-13
    )
    if free:
        assert abs(new @ out).max() < 1e-9
