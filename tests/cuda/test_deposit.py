# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Atoms that arrive at a surface and leave it on the GPU: the runs of the
processor in double precision, with every potential, through impacts, swaps
and restarts, and the energy in mixed precision; what the device keeps of
each atom when others come and go. Skipped without the GPU part of MDAPY or a
device."""

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import (
    ADP,
    D3,
    EAM,
    MEAM,
    NEP,
    ZBL,
    LennardJones,
    Morse,
    Overlay,
    StillingerWeber,
    Tersoff,
    _gpu,
)
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deposit, Hold, Langevin, SwapAtoms

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from simulation import test_deposit as fixed  # noqa: E402

from calculators.nep_files import write_nep  # noqa: E402

DOUBLE = {"device": "cuda", "precision": "double"}


@pytest.mark.parametrize("of, stop", fixed.CASES)
def test_the_runs_of_the_processor(tmp_path, of, stop):
    """Held, bathed, pushed, stopped and moved atoms, the time step of the
    fastest, impacts of 60 eV, an atom that leaves first, and a restart: the
    system, the records, the atoms that left and the run after."""
    fixed.as_on_the_processor(
        tmp_path, of, stop, EAM.zhou(["Al", "Cu", "Zr"], **DOUBLE)
    )


def test_mirap(tmp_path):
    fixed.same(fixed.with_mirap("cpu"), fixed.with_mirap("cuda"), 1e-8)
    back = [fixed.coming_back(tmp_path, device) for device in ("cpu", "cuda")]
    fixed.same(*back, 1e-8)


def test_swaps_with_mirap():
    """The arrivals and the swaps of the processor."""
    a, b = fixed.swaps_with_mirap(), fixed.swaps_with_mirap(**DOUBLE)
    assert (a["element"] == b["element"]).all()
    d = a.box.minimum_image(a["positions"] - b["positions"])
    assert abs(d).max() < 1e-4


def test_a_run_after_the_arrivals():
    fixed.same(
        fixed.runs_after(fixed.ZHOU),
        fixed.runs_after(EAM.zhou(["Al", "Cu", "Zr"], **DOUBLE)),
        1e-8,
    )


def film(element, structure, a, cells, room):
    """A crystal at 300 K, room above it."""
    s = build_crystal(structure, a, elements=element, repeat=cells)
    matrix = s.box.matrix.copy()
    matrix[2, 2] += room
    v = np.random.default_rng(1).normal(size=(len(s), 3)) * 2.0
    return s.with_box(mdapy.Box(matrix, pbc=(True, True, False))).with_columns(
        velocities=v - v.mean(axis=0)
    )


def adp(folder, **options):
    from calculators.potential_files import write_adp

    return ADP(write_adp(folder / "CuNi.adp"), **options), ("Cu", "Ni"), "fcc", 3.6


def meam(folder, **options):
    from calculators.meam_files import CASES, write_library, write_parameters

    names, lines, _, a = CASES["silicon and carbon, dia, screening beyond rc"]
    library = write_library(folder / "library.meam")
    parameters = write_parameters(folder / "x.meam", lines)
    potential = MEAM(library, names, parameters, **options)
    return potential, potential.elements[:2], "diamond", a


def stillinger_weber(folder, **options):
    from calculators.potential_files import write_sw

    path = write_sw(folder / "SiGe.sw", ("Si", "Ge"))
    return StillingerWeber(path, **options), ("Si", "Ge"), "diamond", 5.43


def tersoff(folder, **options):
    from calculators.potential_files import write_tersoff

    path = write_tersoff(folder / "SiC.tersoff", ("Si", "C"))
    return Tersoff(path, **options), ("Si", "C"), "diamond", 5.43


def lennard_jones(folder, **options):
    table = {"Cu": (0.4, 2.34), "Al": (0.3, 2.5)}
    return LennardJones(table, 5.0, **options), ("Cu", "Al"), "fcc", 3.615


def morse(folder, **options):
    table = {pair: (0.35, 1.36, 2.87) for pair in (("Cu", "Cu"), ("Cu", "Al"),
                                                   ("Al", "Al"))}  # fmt: skip
    return Morse(table, 5.0, **options), ("Cu", "Al"), "fcc", 3.615


def overlay(folder, **options):
    parts = [
        EAM.zhou(["Cu", "Al"], **options),
        ZBL(["Cu", "Al"], 1.0, 2.0, **options),
    ]
    return Overlay(parts), ("Cu", "Al"), "fcc", 3.615


def nep_and_d3(folder, **options):
    path = write_nep(folder / "nep.txt", zbl="universal")
    potential = NEP(path, **options)
    d3 = D3("pbe", cutoff=8.0, cn_cutoff=6.0, elements=potential.elements, **options)
    return Overlay([potential, d3]), potential.elements[:2], "fcc", 3.615


def nep(folder, **options):
    potential = NEP(write_nep(folder / "nep.txt", zbl="universal"), **options)
    return potential, potential.elements[:2], "fcc", 3.615


@pytest.mark.parametrize(
    "make",
    [adp, meam, stillinger_weber, tersoff, lennard_jones, morse, overlay, nep, nep_and_d3],
)  # fmt: skip
def test_every_potential(tmp_path, make):
    """What a potential keeps on the device follows the number of the atoms:
    three arrive, of an element that was not there, and one leaves between."""
    out = []
    for options in ({}, DOUBLE):
        potential, (a, b), structure, side = make(tmp_path, **options)
        reach = potential.cutoff
        wide = int(np.ceil((2.0 * reach + 6.0) / side))
        thick = 1 if structure == "diamond" else 2
        system = film(a, structure, side, (wide, wide, thick), reach + 4.0)
        top = system.box.matrix[2, 2]
        system = fixed.shooting(
            system.with_columns(element=[a] * len(system)), top - 0.2
        ).with_columns(element=[a] * (len(system) + 1))
        layer = system["positions"][:, 2] < 0.5
        with MolecularDynamics(system, potential, timestep=0.0005) as md:
            md.run(100, thermo=10, controls=[
                Hold(layer),
                Deposit(b, every=40, energy=30.0, seed=4, name="film"),
            ])  # fmt: skip
            out.append((md.system, md.thermo, md.departed))
    (x, tx, left), (y, ty, gone) = out
    assert (x["element"] == b).sum() == 3 and left.height == gone.height == 1
    fixed.same(x, y, 1e-7)
    fixed.tables_equal(tx, ty, 1e-6)


@pytest.mark.parametrize("name", ["eam", "nep"])
def test_swaps_in_a_film_that_grows(tmp_path, name):
    """The swaps of the processor, among the atoms there are: none while the
    film has one element, an atom that left before, and a restart."""
    if name == "eam":
        pair = [EAM.zhou(["Cu", "Ni"]), EAM.zhou(["Cu", "Ni"], **DOUBLE)]
        kinds = ("Cu", "Ni")
    else:
        path = write_nep(tmp_path / "nep.txt", zbl="universal")
        pair = [NEP(path), NEP(path, **DOUBLE)]
        kinds = pair[0].elements[:2]
    system = fixed.shooting(fixed.slab(height=22.0), 21.5)
    system = system.with_columns(element=[kinds[0]] * len(system))
    held, bathed = fixed.layers_of(system)
    controls = [
        Hold(held),
        Langevin(bathed, 300.0, damping=0.05, seed=5),
        Deposit(kinds[1], every=20, energy=30.0, atoms=2, seed=8, name="film"),
        SwapAtoms(every=10, swaps=3000, temperature=2000.0, max_distance=3.4, seed=2,
                  mask=~held, name="swap"),
    ]  # fmt: skip
    out = []
    for potential in pair:
        with MolecularDynamics(system, potential, timestep=0.001) as md:
            md.run(160, thermo=10, controls=controls)
            out.append((md.system, md.thermo))
    (x, tx), (y, ty) = out
    assert tx["swap_accepted"][-1] > 0 and len(x) == len(system) + 15
    fixed.same(x, y, 1e-6)
    fixed.tables_equal(tx, ty, 1e-5)
    path = tmp_path / "md.restart"
    with MolecularDynamics(system, pair[1], timestep=0.001) as md:
        for frame in md.iterate(160, save_every=10, thermo=10, controls=controls,
                                restart=path, restart_every=110):  # fmt: skip
            if frame.info["timestep"] == 120:
                break
    again = MolecularDynamics.load(path, pair[1])
    again.resume()
    fixed.same(again.system, y, 1e-7)


def test_the_energy_of_nep_in_mixed_precision(tmp_path):
    """That of double precision, but for the rounding: an atom alone has an
    energy there, which each brings."""
    path = write_nep(tmp_path / "nep.txt", zbl="universal")
    added, kept = [], []
    for precision in ("double", "mixed"):
        potential = NEP(path, device="cuda", precision=precision)
        a, b = potential.elements[:2]
        with MolecularDynamics(
            film(a, "fcc", 3.615, (6, 6, 4), 12.0), potential, timestep=0.0005
        ) as md:
            md.run(200, thermo=5, controls=[
                Deposit(b, every=50, energy=30.0, seed=4, name="film")])  # fmt: skip
            thermo = md.thermo
        added.append(thermo["film_energy"].to_numpy())
        kept.append((thermo["total_energy"] - thermo["film_energy"]).to_numpy())
    np.testing.assert_allclose(added[1], added[0], atol=2e-3)
    stray = [np.abs(e - e[0]).max() for e in kept]
    print("off by, in double and in mixed precision:", stray, "eV")
    assert stray[1] < stray[0] + 5e-3


@pytest.mark.parametrize("precision", ["mixed", "double"])
@pytest.mark.parametrize(
    "energy, timestep, options, order, most",
    [
        (0.2, 0.004, {}, 2, 0.1),
        (60.0, 0.001, {}, 2, 0.15),
        (60.0, 0.002, {"max_distance": 0.04}, 2, 0.01),
        (60.0, 0.002, {"max_distance": 0.04, "stopping": True}, 1, 0.1),
    ],
)
def test_the_energy_is_that_of_the_arrivals(
    precision, energy, timestep, options, order, most
):
    """The balance of the processor, in mixed precision too."""
    gpu = EAM.zhou(["Al", "Cu", "Zr"], device="cuda", precision=precision)
    coarse = fixed.drift(energy, timestep, 1, gpu, **options)
    finer = dict(options)
    if "max_distance" in finer:
        finer["max_distance"] /= 2
    fine = fixed.drift(energy, timestep / 2, 2, gpu, **finer)
    print(f"{precision}, {energy} eV, {options}: off by {coarse}, {fine} eV")
    assert coarse < most
    if precision == "double" or coarse > 0.02:
        assert 0.7 * 2**order < coarse / fine < 1.5 * 2**order


# -- the atoms on the device -----------------------------------------------------


def test_what_each_atom_keeps():
    """Atoms out of the middle and others put in, over and over, the order on
    the device that of the cells in between: every array as NumPy's."""
    rng = np.random.default_rng(3)
    n = 3000
    h, lo, pbc = np.diag([40.0, 40.0, 60.0]), np.zeros(3), (True, True, False)
    x = rng.random((n, 3)) * [40.0, 40.0, 50.0]
    v = rng.normal(size=(n, 3))
    masses, species = rng.uniform(1.0, 200.0, n), rng.integers(0, 3, n).astype(np.int32)
    atoms, neighbors = cuda.Atoms(n), cuda.Neighbors(3.0, 0.5)
    atoms.set_species(species)
    atoms.set_masses(masses)
    atoms.set_positions(x)
    atoms.set_velocities(v)
    movable = rng.random((n, 3)) < 0.7
    fixed_at = np.where(movable, 0.0, 0.25)
    atoms.set_movable(movable, np.eye(3))
    atoms.set_prescribed(fixed_at)
    pushes = rng.normal(size=(n, 3))
    atoms.set_added(pushes)
    groups = rng.integers(0, 8, n).astype(np.int32)
    atoms.set_groups(groups)
    ids, first = np.arange(n), n
    normal = np.array([0.0, 0.0, 1.0])
    for step in range(12):
        if step % 3:
            assert neighbors.update(atoms, h, lo, pbc)
        # what is past a plane, in the order of the caller
        for which, rows in (
            (0, (x[:, 2] > 45.0) & (v[:, 2] > 0.0)),
            (1, np.abs(x[:, 2] - 45.0) < 2.0),
        ):
            got = atoms.chosen(which, normal, 45.0, 2.0)
            rows = np.flatnonzero(rows)
            np.testing.assert_array_equal(got[:, 6], rows)
            d = got[:, :3] - x[rows]
            np.testing.assert_allclose(d - 40.0 * np.round(d / 40.0), 0.0, atol=1e-12)
            np.testing.assert_array_equal(got[:, 3:6], v[rows])
        gone = np.sort(rng.choice(len(x), 7, replace=False)).astype(np.int32)
        atoms.erase(gone)
        count = 5 if step % 2 else 7  # as many as left: the list is built all the same
        new = {
            "x": rng.random((count, 3)) * [40.0, 40.0, 50.0],
            "v": rng.normal(size=(count, 3)),
            "masses": rng.uniform(1.0, 200.0, count),
            "species": rng.integers(0, 3, count).astype(np.int32),
        }
        atoms.insert(new["x"], new["v"], new["masses"], new["species"], first, 4)

        def changed(values, more):
            return np.concatenate([np.delete(values, gone, axis=0), more])

        x, v = changed(x, new["x"]), changed(v, new["v"])
        masses, species = (
            changed(masses, new["masses"]),
            changed(species, new["species"]),
        )
        ids = changed(ids, np.arange(first, first + count))
        first += count
        movable = changed(movable, np.ones((count, 3), dtype=bool))
        fixed_at = changed(fixed_at, np.zeros((count, 3)))
        pushes = changed(pushes, np.zeros((count, 3)))
        groups = changed(groups, np.full(count, 4))
        assert atoms.size == len(x)
        np.testing.assert_array_equal(atoms.ids(), ids)
        np.testing.assert_array_equal(atoms.velocities(), v)
        np.testing.assert_allclose(
            atoms.positions() + atoms.images() @ h, x, atol=1e-12
        )
        assert (atoms.forces() == 0.0).all()
        with pytest.raises(RuntimeError):
            atoms.total_energy()
        # the masses, the groups and the forces added, by what they do
        kinetic = np.einsum("i,ij,ik->jk", masses, v, v)
        np.testing.assert_allclose(atoms.kinetic(), kinetic, rtol=1e-12)
        atoms.add_forces()
        np.testing.assert_array_equal(atoms.forces(), pushes)
        sums = [pushes[(groups >> k) & 1 == 1].sum(axis=0) for k in range(3)]
        np.testing.assert_allclose(atoms.group_forces(3), sums, atol=1e-11)
        atoms.restrict_velocities()
        v = np.where(movable, v, 0.0) + fixed_at
        np.testing.assert_allclose(atoms.velocities(), v, atol=1e-15)
        v = atoms.velocities()
    # the noise is that of the ids
    from mdapy import _core

    atoms.set_velocities(np.zeros_like(v))
    atoms.langevin(0.0, 1.0, 2.0, 11, 3)
    noise = _core.core.normals(ids, 11, 0, 3) * np.sqrt(2.0 / masses)[:, None]
    np.testing.assert_allclose(atoms.velocities(), noise, rtol=1e-12)


def test_an_atom_in_the_place_of_another():
    """One leaves and another arrives where it was: the list is built, though
    as many atoms are where the list has them."""
    x = np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0], [15.0, 15.0, 15.0]])
    atoms, neighbors = cuda.Atoms(3), cuda.Neighbors(3.0, 0.5)
    atoms.set_species(np.zeros(3, dtype=np.int32))
    atoms.set_masses(np.ones(3))
    atoms.set_positions(x)
    atoms.set_velocities(np.zeros((3, 3)))
    box = 30.0 * np.eye(3), np.zeros(3), (True, True, True)
    assert neighbors.update(atoms, *box) and not neighbors.update(atoms, *box)
    atoms.erase(np.array([1], dtype=np.int32))
    atoms.insert(x[1:2], np.zeros((1, 3)), np.ones(1), np.ones(1, dtype=np.int32), 3, 0)
    assert neighbors.update(atoms, *box) and not neighbors.update(atoms, *box)
    counts, indices, _ = neighbors.get(atoms)
    assert counts.tolist() == [1, 0, 1]
    assert indices[0, 0] == 2 and indices[2, 0] == 0
    with pytest.raises(ValueError):
        atoms.erase(np.array([5], dtype=np.int32))
    with pytest.raises(ValueError):
        atoms.erase(np.arange(3, dtype=np.int32))
