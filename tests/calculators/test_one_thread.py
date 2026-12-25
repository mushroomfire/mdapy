# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""EAM and the pair potentials on one thread, which computes each pair once:
the same bits as on several threads, where each atom gathers all its pairs,
and the numbers of the pairs as the list has them."""

import numpy as np
import pytest

import mdapy
from mdapy import NeighborList
from mdapy.build import build_crystal
from mdapy.calculators import ADP, EAM, ZBL, LennardJones, Morse
from mdapy.calculators._base import HEAT_FLUX_TERMS
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled
from mdapy.identify import CommonNeighborAnalysis
from mdapy.simulation import MolecularDynamics, minimize

from .eam_files import alloy, write_setfl
from .potential_files import write_adp

PAIRS = {
    "Cu": (0.34, 1.36, 2.87),
    "Ni": (0.42, 1.4, 2.8),
    ("Cu", "Ni"): (0.38, 1.38, 2.83),
}
EVERY = ("energy", "forces", "virial", "atomic_virials")


@pytest.fixture(params=["alloy", "fs", "lj", "morse", "zbl"])
def potential(request, tmp_path):
    return {
        "alloy": lambda: EAM(write_setfl(tmp_path / "CuNi.eam.alloy")),
        "fs": lambda: EAM(write_setfl(tmp_path / "CuNi.eam.fs", fs=True)),
        "lj": lambda: LennardJones({"Cu": (0.4, 2.3), "Ni": (0.5, 2.2)}, 5.0),
        "morse": lambda: Morse(PAIRS, 5.0),
        "zbl": lambda: ZBL(["Cu", "Ni"], 3.0, 4.0),
    }[request.param]()


def tilted(pbc, repeat=5):
    system = alloy(seed=3, repeat=repeat, pbc=pbc)
    matrix = system.box.matrix.copy()
    matrix[1, 0] += 0.9
    matrix[2, 1] -= 0.6
    return mdapy.System(
        system["positions"], mdapy.Box(matrix, pbc=pbc), elements=system["element"]
    )


def same(results):
    for other in results[1:]:
        assert other.energy == results[0].energy
        for name in ("atomic_energies", "forces", "virial", "atomic_virials"):
            a, b = getattr(results[0], name), getattr(other, name)
            assert (a is None) == (b is None)
            if a is not None:
                np.testing.assert_array_equal(a, b)


def on_threads(run, threads=(1, 2, 4)):
    results = []
    for n in threads:
        with mdapy.num_threads(n):
            results.append(run())
    return results


@pytest.mark.parametrize("pbc", [True, (True, False, True), False])
@pytest.mark.parametrize("skin", [0.0, 0.7])
def test_the_bits_of_several_threads(potential, pbc, skin):
    system = tilted(pbc)

    def run(properties=EVERY):
        # a list of its own, and one for every number of threads
        given = NeighborList.build(system, potential.cutoff + skin)
        return potential.compute(system, properties, neighbors=given)

    same(on_threads(run))
    same(on_threads(lambda: run(("energy", "forces"))))
    shared = NeighborList.build(system, potential.cutoff + skin)
    assert shared._summed()[1] == (mdapy.get_num_threads() == 1)
    same(on_threads(lambda: potential.compute(system, EVERY, neighbors=shared)))


@pytest.mark.parametrize("pbc", [True, False])
def test_the_numbers_of_all_pairs(potential, monkeypatch, pbc):
    system = tilted(pbc)
    with mdapy.num_threads(1):
        once = potential.compute(system, EVERY)
        monkeypatch.setattr(
            NeighborList,
            "_summed",
            lambda self: ((self.offsets, self.j, self.shifts), False),
        )
        whole = potential.compute(system, EVERY)
    assert once.energy == pytest.approx(whole.energy, rel=1e-13)
    for name in ("atomic_energies", "forces", "atomic_virials"):
        a, b = getattr(once, name), getattr(whole, name)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * max(1, np.abs(b).max()))


def test_a_thin_box_takes_all_pairs(potential):
    """An atom with the same neighbor, or itself, across a thin box twice."""
    system = tilted(True, repeat=2)
    given = NeighborList.build(system, potential.cutoff)
    assert system.box.thickness.min() <= 2 * potential.cutoff
    with mdapy.num_threads(1):
        pairs, once = given._summed()
        assert not once and pairs[1] is given.j
    same(on_threads(lambda: potential.compute(system, EVERY, neighbors=given)))


@pytest.mark.parametrize("pbc", [True, (True, False, True), False])
def test_the_halves_searched_alone(pbc):
    """On one thread the dynamics searches the pairs that it computes once: the
    same, in the same order, as the halves of the whole list, which comes when
    it is asked for."""
    system, cutoff = tilted(pbc), 5.0
    whole = NeighborList.build(system, cutoff)
    with mdapy.num_threads(1):
        halved = NeighborList._halved(system, cutoff)
        reused = halved._reuse(system, cutoff - 0.5)
        for ours, theirs in zip(halved._summed()[0], whole._summed()[0]):
            np.testing.assert_array_equal(ours, theirs)
        assert reused._summed()[1] and reused._summed()[0] is halved._summed()[0]
    for given in (reused, halved):
        for name in ("offsets", "j", "shifts", "distances"):
            np.testing.assert_array_equal(getattr(given, name), getattr(whole, name))
    assert reused.j is halved.j and not halved.j.flags.writeable
    with pytest.raises(AttributeError, match="no attribute 'pairs'"):
        halved.pairs
    # the whole list at once on several threads, or in a thin box
    with mdapy.num_threads(2):
        assert not NeighborList._halved(system, cutoff)._summed()[1]
    with mdapy.num_threads(1):
        thin = tilted(True, repeat=2)
        assert not NeighborList._halved(thin, cutoff)._summed()[1]


def test_a_list_that_an_analysis_sorted(potential):
    system = tilted(True)
    given = NeighborList.build(system, potential.cutoff)
    with mdapy.num_threads(1):
        before = potential.compute(system, EVERY, neighbors=given)
        CommonNeighborAnalysis().compute(system, neighbors=given)
    results = on_threads(lambda: potential.compute(system, EVERY, neighbors=given))
    same(results)
    np.testing.assert_allclose(results[0].forces, before.forces, atol=1e-11)


@pytest.mark.filterwarnings("ignore:the minimization stopped at max_steps")
def test_dynamics_and_minimization(potential):
    system = tilted(True)

    def run():
        md = MolecularDynamics(system, potential, timestep=0.001)
        md.velocities(900, seed=2)
        md.run(60)
        return md.system

    first, *others = on_threads(run)
    for other in others:
        np.testing.assert_array_equal(first["positions"], other["positions"])
        np.testing.assert_array_equal(first["velocities"], other["velocities"])
    first, second = on_threads(
        lambda: minimize(system, potential, max_steps=20).system, (1, 4)
    )
    np.testing.assert_array_equal(first["positions"], second["positions"])


def test_heat_flux_terms(tmp_path):
    potential = EAM(write_setfl(tmp_path / "CuNi.eam.alloy"))
    system = tilted(True)
    results = on_threads(lambda: potential.compute(system, (*EVERY, HEAT_FLUX_TERMS)))
    same(results)
    plain = potential.compute(system, EVERY)
    assert np.abs(results[0].atomic_virials - plain.atomic_virials).max() > 1e-3


def test_progress_and_cancel_on_one_thread(potential):
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=22)
    token = CancelToken()
    seen = []

    with mdapy.num_threads(1):
        given = NeighborList.build(system, potential.cutoff)
        given._summed()
        potential.compute(
            system, neighbors=given, progress=lambda d, t: seen.append((d, t))
        )
        assert seen == sorted(seen) and seen[-1][0] == seen[-1][1]
        token.cancel()
        with pytest.raises(Cancelled):
            potential.compute(system, neighbors=given, cancel=token)


def test_a_list_without_the_rows_of_the_last_atoms(potential):
    """As the processes of MPI cut it: the pairs of the first atoms, the
    centers, alone; the atoms with only centers around them get the same on
    any threads."""
    system = tilted(True)
    whole = NeighborList.build(system, potential.cutoff)
    centers = 420
    end = whole.offsets[centers]
    given = NeighborList(
        system,
        whole.cutoff,
        np.minimum(whole.offsets, end),
        whole.j[:end],
        whole.shifts[:end],
        whole.distances[:end],
    )
    outer = np.zeros(len(system), bool)
    outer[whole.i[whole.j >= centers]] = True
    inside = np.flatnonzero(~outer[:centers])
    assert len(inside) > 20
    results = on_threads(lambda: potential.compute(system, EVERY, neighbors=given))
    results.append(potential.compute(system, EVERY, neighbors=whole))
    for other in results[1:]:
        for name in ("atomic_energies", "forces", "atomic_virials"):
            np.testing.assert_array_equal(
                getattr(results[0], name)[inside], getattr(other, name)[inside]
            )


@pytest.mark.parametrize("count", [0, 1, 63, 64, 65, 200])
def test_rows_of_any_length(count):
    """The pairs of a row are screened in blocks of 64: an atom among count
    others, some beyond the cutoff, against a sum in NumPy."""
    rng = np.random.default_rng(count)
    v = rng.normal(size=(count, 3))
    r = rng.uniform(2.0, 6.5, count)
    v *= (r / np.linalg.norm(v, axis=1))[:, None]
    x = np.concatenate([np.zeros((1, 3)), v]) + 10.0
    system = mdapy.System(x, mdapy.Box(np.eye(3) * 20.0, pbc=False), elements="Cu")
    lj = LennardJones((0.4, 2.3), 5.0)
    given = NeighborList.build(system, 7.0)
    near = r < 5.0
    s6 = (2.3 / r[near]) ** 6
    slope = 24.0 * 0.4 * (2.0 * s6**2 - s6) / r[near] ** 2
    for result in on_threads(lambda: lj.compute(system, EVERY, neighbors=given)):
        np.testing.assert_allclose(
            result.forces[0], -(slope[:, None] * v[near]).sum(axis=0), rtol=1e-10,
            atol=1e-12,
        )  # fmt: skip
        assert result.atomic_energies[0] == pytest.approx(
            2.0 * 0.4 * (s6**2 - s6).sum(), rel=1e-10
        )


def kernels(potential, system, neighbors, owned):
    """The arrays of the atoms and of a list, and each kernel that takes them
    after the potential, over all the atoms or the first owned, by name."""
    from mdapy._core import calculators as native

    n = len(system)
    core = next(v for k, v in vars(potential).items() if k.endswith("__potential"))
    atoms = (
        np.ascontiguousarray(potential._species(system)),
        np.ascontiguousarray(system["positions"]),
        np.ascontiguousarray(system.box.matrix),
    )
    lists = (neighbors.offsets, neighbors.j, neighbors.shifts)
    if isinstance(potential, EAM):
        slopes = np.sin(np.arange(1.0 * n))
        embedding = np.zeros(owned)
        calls = {
            "compute_eam": (),
            "eam_densities": (owned,),
            "eam_forces": (slopes, embedding, True),
            "eam_densities_once": (owned,),
            "eam_forces_once": (owned, slopes, True),
        }
    elif isinstance(potential, ADP):
        state = np.sin(np.arange(10.0 * n)).reshape(n, 10)
        calls = {
            "compute_adp": (),
            "adp_densities": (owned,),
            "adp_forces": (state, np.zeros(owned), True),
            "adp_densities_once": (owned,),
            "adp_forces_once": (owned, state, True),
        }
    else:
        calls = {"compute_pair": (), "compute_pair_once": (owned, True)}

    def bound(name, rest):
        return lambda *given: getattr(native, name)(core, *atoms, *given, *rest)

    return lists, {name: bound(name, rest) for name, rest in calls.items()}


@pytest.fixture
def any_potential(request, tmp_path):
    if request.param == "adp":
        return ADP(write_adp(tmp_path / "CuNi.adp"))
    if request.param == "alloy":
        return EAM(write_setfl(tmp_path / "CuNi.eam.alloy"))
    return LennardJones({"Cu": (0.4, 2.3), "Ni": (0.5, 2.2)}, 5.0)


@pytest.mark.parametrize("any_potential", ["alloy", "adp", "lj"], indirect=True)
@pytest.mark.parametrize("threads", [1, 4])
def test_a_list_that_reaches_outside_its_arrays_is_refused(any_potential, threads):
    """Whatever a list says, no kernel reads outside the atoms or the pairs:
    an index outside the atoms at any place of the list, and rows that do not
    follow one another."""
    system = tilted(True, repeat=3)
    given = NeighborList.build(system, any_potential.cutoff)
    n, count = len(system), len(given)
    (offsets, j, shifts), calls = kernels(any_potential, system, given, n)
    least, most = np.iinfo(j.dtype).min, np.iinfo(j.dtype).max
    with mdapy.num_threads(threads):
        for call in calls.values():
            call(offsets, j, shifts)
            for place in (0, 1, 7, count // 2, count - 2, count - 1):
                for outside in (-1, n, n + 1, least, least + n, most):
                    wrong = j.copy()
                    wrong[place] = outside
                    with pytest.raises(ValueError, match="outside the atoms"):
                        call(offsets, wrong, shifts)
            for place, value in ((0, 1), (0, -1), (5, count + 9), (5, -3), (n - 1, 0)):
                wrong = offsets.copy()
                wrong[place] = value
                with pytest.raises(ValueError, match="do not go up from 0"):
                    call(wrong, j, shifts)
            with pytest.raises(ValueError, match="does not fit"):
                call(offsets, j[:-1], shifts[:-1])


@pytest.mark.parametrize("any_potential", ["alloy", "adp", "lj"], indirect=True)
def test_the_boundary_anywhere(any_potential):
    """Which rows of the list have shifts depends on where the box is cut:
    each atom has the same energy, forces and virial wherever that is."""
    system = tilted(True)
    n = len(system)
    results = []
    for move in ([0.0, 0.0, 0.0], [4.1, 7.3, 2.9]):
        moved = system.with_columns(positions=system["positions"] + move)
        moved = moved.with_columns(positions=moved.box.wrap(moved["positions"])[0])
        given = NeighborList.build(moved, any_potential.cutoff)
        crossing = np.add.reduceat(given.shifts.any(axis=1), given.offsets[:-1]) > 0
        assert 0 < crossing.sum() < n
        results.append((crossing, *every_result(any_potential, moved, given)))
    a, b = results
    assert (a[0] != b[0]).any()
    for one, two in zip(a[1:], b[1:]):
        assert np.abs(one).max() > 1e-3
        np.testing.assert_allclose(one, two, rtol=0, atol=1e-10 * np.abs(one).max())


def every_result(potential, system, given):
    """What each kernel gives, those that gather every pair and those that
    compute it once."""
    from mdapy._core import calculators as native

    n = len(system)
    ids = np.arange(n, dtype=np.int64)
    out = []
    for threads in (1, 4):
        with mdapy.num_threads(threads):
            result = potential.compute(system, EVERY, neighbors=given)
        out += [result.atomic_energies, result.forces, result.atomic_virials]
    lists, calls = kernels(potential, system, given, n)
    x, h = (
        np.ascontiguousarray(system["positions"]),
        np.ascontiguousarray(system.box.matrix),
    )
    once = native.once_pairs(*lists, n, ids, x, h)[:3]
    for name, call in calls.items():
        if "once" in name:
            values = call(*once)
            values = values if isinstance(values, tuple) else (values,)
            out += [np.asarray(v) for v in values]
        elif not name.startswith("compute"):
            out += [np.asarray(v) for v in call(*lists)]
    return out
