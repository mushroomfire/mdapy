# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""MIRAP against mirap (pymirap) itself, live, and against its own
derivatives and invariances. The model files of mirap_files are small models
of random weights, one for each part of the file format."""

import bz2
import gzip
import importlib.util
import inspect
import lzma
import shutil
from pathlib import Path

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.calculators.testing import check_calculator
from mdapy.errors import FileFormatError, InvalidParameter, MissingProperty

FILES = Path(__file__).parent / "mirap_files"
MODELS = [
    "plain",
    "per_type_cutoffs",
    "zbl_takeover",
    "experts",
    "one_message",
    "two_messages",
    "tier_s",
]
WANTED = ("energy", "atomic_energies", "forces", "virial", "atomic_virials")


def crystal(elements, repeat=3, a=3.56, jitter=0.15, seed=0, vacuum=0.0):
    """An fcc crystal of random elements, its atoms moved at random; with
    vacuum, a slab open along z with that much space above it in the box."""
    rng = np.random.default_rng(seed)
    base = build_crystal("fcc", a, elements="Ni", repeat=repeat)
    chosen = np.asarray(elements)[rng.integers(0, len(elements), len(base))]
    moved = base["positions"] + rng.normal(scale=jitter, size=(len(base), 3))
    matrix = base.box.matrix + np.diag([0.0, 0.0, vacuum])
    box = mdapy.Box(matrix, pbc=(True, True, not vacuum))
    return mdapy.System(moved, box).with_columns(element=chosen)


def triclinic(elements, seed=0):
    """A small slanted cell, the images of an atom among its neighbors."""
    rng = np.random.default_rng(seed)
    matrix = np.array([[4.1, 0.0, 0.0], [1.3, 3.9, 0.0], [0.7, 1.1, 4.4]])
    positions = rng.random((6, 3)) @ matrix
    chosen = np.asarray(elements)[rng.integers(0, len(elements), 6)]
    return mdapy.System(positions, mdapy.Box(matrix)).with_columns(element=chosen)


def scattered(elements, seed=0):
    """Atoms alone, a pair far apart but for the radial functions of the small
    models (radial cutoffs of 4.8 to 5 Å, angular ones to 4 Å), a close pair
    and three atoms, in a box mostly empty."""
    rng = np.random.default_rng(seed)
    positions = np.array(
        [[25.0, 25.0, 25.0], [35.0, 35.0, 35.0], [39.6, 35.0, 35.0]]
        + [[10.0, 10.0, 10.0], [12.0, 10.0, 10.0]]
        + [[10.0, 35.0, 10.0], [10.0, 37.1, 10.0], [11.5, 36.0, 10.5]]
    )
    chosen = np.asarray(elements)[rng.integers(0, len(elements), len(positions))]
    box = mdapy.Box(50.0 * np.eye(3))
    return mdapy.System(positions, box).with_columns(element=chosen)


def with_moments(system, seed=0, largest=2.5):
    """The system with moments of random directions and sizes up to largest."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(len(system), 3))
    sizes = rng.uniform(0.0, largest, len(system)) / np.linalg.norm(u, axis=1)
    return system.with_columns(magmoms=u * sizes[:, None])


def systems():
    return {
        "CrCoNi": crystal(["Cr", "Co", "Ni"]),
        "CrNi": crystal(["Cr", "Ni"], seed=1),  # a model of two of its elements
        "Co": crystal(["Co"], repeat=2, seed=2),
        # mirap's frames are periodic: the vacuum, wider than the cutoff,
        # parts the slab from its images there
        "slab": crystal(["Cr", "Co", "Ni"], seed=3, vacuum=12.0),
        "triclinic": triclinic(["Cr", "Co", "Ni"], seed=4),
        # pairs within the ZBL and its takeover
        "squeezed": crystal(["Cr", "Co", "Ni"], a=2.9, jitter=0.1, seed=8),
        "scattered": scattered(["Cr", "Co", "Ni"], seed=1),
    }


@pytest.fixture(scope="module")
def mirap_reference():
    """reference.py of mirap_files, which evaluates a model file of mirap in
    float64 by autograd."""
    pytest.importorskip("torch")
    pytest.importorskip("mirap")
    spec = importlib.util.spec_from_file_location("reference", FILES / "reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", MODELS)
def test_against_mirap(mirap_reference, name):
    """mirap's evaluator of the model file in float64, to rounding."""
    import torch
    from mirap.export import read_mirap
    from mirap.model import MIRAPConfig

    m = read_mirap(str(FILES / f"{name}.txt"))
    checkpoint = torch.load(
        FILES / f"{name}.pt", map_location="cpu", weights_only=False
    )
    config = MIRAPConfig.from_dict(checkpoint["config"])
    potential = MIRAP(FILES / f"{name}.txt")
    wanted = ("energy", "atomic_energies", "forces", "virial", "atomic_virials")
    for label, system in systems().items():
        n = len(system)
        frame = {
            "positions": np.asarray(system["positions"], dtype=np.float64),
            "cell": np.asarray(system.box.matrix, dtype=np.float64),
            "species": [str(e) for e in system["element"]],
            "natoms": n,
            "energy": 0.0,
            "forces": np.zeros((n, 3)),
            "virial": np.zeros(9),
        }
        energies, forces, virials, per_atom = mirap_reference.reference(
            m, config, frame
        )
        result = potential.compute(system, wanted)
        np.testing.assert_allclose(
            result.atomic_energies, energies, rtol=0, atol=1e-9, err_msg=label
        )
        np.testing.assert_allclose(
            result.forces, forces, rtol=0, atol=1e-9, err_msg=label
        )
        np.testing.assert_allclose(
            result.virial, virials.sum(0), rtol=0, atol=1e-8, err_msg=label
        )
        if per_atom:
            np.testing.assert_allclose(
                result.atomic_virials, virials, rtol=0, atol=1e-9, err_msg=label
            )


@pytest.mark.parametrize("name", MODELS)
def test_descriptors_against_mirap(mirap_reference, name):
    """The input of the fitting net. Exactly through mirap's evaluator of the
    model file, whose net is replaced by a linear term v alone, so that the
    energy of each atom is its input times v; and component by component
    against mirap's "fit" level of the checkpoint the file was exported
    from, whose weights the file rounds to 11 digits."""
    import torch
    from mirap.calculator import MIRAPCalculator
    from mirap.export import read_mirap
    from mirap.model import MIRAPConfig

    from mdapy.interop import to_ase

    m = read_mirap(str(FILES / f"{name}.txt"))
    checkpoint = torch.load(
        FILES / f"{name}.pt", map_location="cpu", weights_only=False
    )
    config = MIRAPConfig.from_dict(checkpoint["config"])
    stored = MIRAPCalculator(str(FILES / f"{name}.pt"))
    potential = MIRAP(FILES / f"{name}.txt")
    rng = np.random.default_rng(0)
    for label, system in systems().items():
        descriptors = potential.descriptors(system)
        v = rng.normal(size=descriptors.shape[1])
        fit = dict(m["fit"])
        fit["w_out"] = np.zeros_like(fit["w_out"])
        fit["e_ref"] = np.zeros_like(fit["e_ref"])
        fit["linear"] = np.tile(v, (m["T"], 1))
        n = len(system)
        frame = {
            "positions": np.asarray(system["positions"], dtype=np.float64),
            "cell": np.asarray(system.box.matrix, dtype=np.float64),
            "species": [str(e) for e in system["element"]],
            "natoms": n,
            "energy": 0.0,
            "forces": np.zeros((n, 3)),
            "virial": np.zeros(9),
        }
        linear = dict(m, fit=fit, zbl=None)
        projected = mirap_reference.reference(linear, config, frame)[0]
        np.testing.assert_allclose(
            descriptors @ v, projected, rtol=0, atol=1e-11, err_msg=label
        )
        expected = stored.get_descriptors(to_ase(system), level="fit")
        np.testing.assert_allclose(
            descriptors, expected, rtol=0, atol=1e-6, err_msg=label
        )


def test_reads_the_file():
    potential = MIRAP(FILES / "per_type_cutoffs.txt")
    assert potential.elements == ("Cr", "Co", "Ni")
    assert potential.cutoff == 5.0
    assert (potential.device, potential.precision) == ("cpu", "double")
    assert repr(potential).startswith("MIRAP(") and "('Cr', 'Co', 'Ni')" in repr(
        potential
    )
    # the heat flux with at most one message layer (test_heat_flux.py)
    assert potential._heat_flux and MIRAP(FILES / "one_message.txt")._heat_flux
    assert not MIRAP(FILES / "two_messages.txt")._heat_flux


@pytest.mark.parametrize("name", ["plain", "zbl_takeover", "experts", "one_message"])
def test_passes_the_calculator_checks(name):
    """Forces and virials by finite differences, invariances, a doubled cell
    (the same composition, the experts merged the same)."""
    system = crystal(["Cr", "Co", "Ni"], repeat=2, seed=5)
    check_calculator(MIRAP(FILES / f"{name}.txt"), system, rtol=1e-6, atol=1e-6)


def test_with_more_message_layers_the_virials_add_up():
    """With two message layers the virials of the atoms are not shared as
    with one, but sum to the virial, which finite differences give."""
    system = crystal(["Cr", "Co", "Ni"], repeat=2, seed=6)
    check_calculator(MIRAP(FILES / "two_messages.txt"), system, rtol=1e-6, atol=1e-6)


def test_each_composition_gets_its_own_model():
    """The model of the elements of a system and its experts merged for its
    composition, built again when either changes, the same as a calculator
    that sees the system first."""
    path = FILES / "experts.txt"
    wanted = ("energy", "atomic_energies", "forces", "virial", "atomic_virials")
    trio, pair = crystal(["Cr", "Co", "Ni"]), crystal(["Cr", "Ni"], seed=1)
    doubled = crystal(["Cr", "Co", "Ni"], repeat=6)  # the same fractions as trio
    first = {
        k: MIRAP(path).compute(s, wanted) for k, s in (("trio", trio), ("pair", pair))
    }
    potential = MIRAP(path)
    for label, system in (("trio", trio), ("pair", pair), ("trio", trio)):
        result = potential.compute(system, wanted)
        for name in wanted:
            assert np.array_equal(getattr(result, name), getattr(first[label], name)), (
                name
            )
    # another composition, other experts: the energy of the same atoms changes
    moved = trio.with_columns(element=["Cr"] * 10 + list(trio["element"][10:]))
    assert potential.compute(moved).energy != potential.compute(trio).energy
    assert len(potential.compute(doubled).forces) == len(doubled)
    # a system without atoms
    empty = mdapy.System(np.zeros((0, 3)), trio.box).with_columns(element=[])
    assert potential.compute(empty, ("energy",)).energy == 0.0


def test_virials_only_when_asked():
    system = crystal(["Cr", "Ni"], repeat=2)
    potential = MIRAP(FILES / "plain.txt")
    result = potential.compute(system, ("energy", "forces"))
    assert result.virial is None and result.atomic_virials is None
    full = potential.compute(system, ("energy", "forces", "virial"))
    assert np.array_equal(full.forces, result.forces)
    assert full.virial.shape == (3, 3)


@pytest.mark.parametrize("name", ["one_message", "two_messages", "magnetic_message"])
@pytest.mark.parametrize("where", ["CrCoNi", "slab", "triclinic"])
def test_the_virial_alone(name, where):
    """With message layers the virial alone leaves out what only the virials of
    the atoms need: it is their sum, and minus the derivative of the energy
    with a strain, each component; what the atoms then have only adds up and is
    not given. The energies and the forces have the same bits."""
    system = systems()[where]
    if "magnetic" in name:
        system = with_moments(system)
    potential = MIRAP(FILES / f"{name}.txt")
    every = potential.compute(system, WANTED)
    alone = potential.compute(system, ("energy", "forces", "virial"))
    assert alone.atomic_virials is None and "atomic_virials" not in alone.columns()
    assert every.atomic_virials.shape == (len(system), 3, 3)
    np.testing.assert_allclose(alone.virial, every.virial, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(alone.forces, every.forces)
    np.testing.assert_array_equal(alone.atomic_energies, every.atomic_energies)

    def energy(strain):
        turn = np.eye(3) + strain
        box = mdapy.Box(system.box.matrix @ turn, pbc=system.box.pbc)
        table = system.with_columns(positions=system["positions"] @ turn).table
        return potential.compute(mdapy.System(table=table, box=box)).energy

    for a in range(3):
        for b in range(3):
            strain = np.zeros((3, 3))
            strain[a, b] = 1e-5
            slope = (energy(strain) - energy(-strain)) / 2e-5
            assert alone.virial[a, b] == pytest.approx(-slope, abs=2e-5), (a, b)


@pytest.mark.parametrize("name", ["plain", "one_message", "two_messages"])
def test_the_virial_of_the_first_atoms(name):
    """The virials of the atoms that two processes own, each the first of its
    atoms, sum to that of all, with and without the virials of the atoms."""
    system = systems()["CrCoNi"]
    potential = MIRAP(FILES / f"{name}.txt")
    whole = potential.compute(system, WANTED)
    order = np.random.default_rng(2).permutation(len(system))
    half = len(system) // 3
    for wanted in (("virial",), WANTED):
        parts = []
        for mine, count in ((order, half), (order[::-1], len(system) - half)):
            part = mdapy.System(table=system.table[mine], box=system.box)
            found = potential._compute_owned(part, wanted, count, None)
            parts.append(found.virial)
            if wanted == WANTED:
                np.testing.assert_allclose(
                    found.atomic_virials, whole.atomic_virials[mine], atol=1e-10
                )
        np.testing.assert_allclose(sum(parts), whole.virial, rtol=0, atol=1e-10)
        assert np.abs(parts[0]).max() > 1e-3


@pytest.mark.parametrize("suffix", [".xz", ".gz", ".bz2"])
def test_compressed_files(tmp_path, suffix):
    opener = {".xz": lzma.open, ".gz": gzip.open, ".bz2": bz2.open}[suffix]
    path = tmp_path / f"model.txt{suffix}"
    with open(FILES / "experts.txt", "rb") as f, opener(path, "wb") as packed:
        shutil.copyfileobj(f, packed)
    system = crystal(["Cr", "Co", "Ni"], repeat=2)
    a = MIRAP(path).compute(system, ("energy", "forces", "virial"))
    b = MIRAP(FILES / "experts.txt").compute(system, ("energy", "forces", "virial"))
    assert a.energy == b.energy
    assert np.array_equal(a.forces, b.forces)
    assert np.array_equal(a.virial, b.virial)
    broken = tmp_path / f"broken.txt{suffix}"
    broken.write_bytes(b"not compressed")
    with pytest.raises(FileFormatError, match="cannot decompress"):
        MIRAP(broken)


@pytest.mark.parametrize("name", ["plain", "one_message", "magnetic"])
def test_same_result_for_any_thread_count(name):
    system = with_moments(crystal(["Cr", "Co", "Ni"], seed=7))
    potential = MIRAP(FILES / f"{name}.txt")
    results = []
    for threads in (1, 2, 4):
        with mdapy.num_threads(threads):
            results.append(potential.compute(system, WANTED))
    for other in results[1:]:
        for key in WANTED:
            assert np.array_equal(getattr(results[0], key), getattr(other, key)), key


@pytest.mark.parametrize("name", MODELS)
def test_atoms_in_any_block(name):
    """The atoms are computed eight at a time: each gets the same, to
    rounding, in any order and with any number of others, a last block filled
    in part or not; and the same bits beside atoms out of reach, its pairs in
    the same order."""
    from mdapy.neighbor import NeighborList

    potential = MIRAP(FILES / f"{name}.txt")
    rng = np.random.default_rng(3)
    names = np.array(["Cr", "Co", "Ni"])[rng.integers(0, 3, 17)]
    grid = np.argwhere(np.ones((3, 3, 3))) * 2.5
    for count in (1, 7, 8, 9, 17):
        positions = grid[:count] + rng.normal(scale=0.1, size=(count, 3)) + 5.0
        elements = names[:count]
        box = mdapy.Box(60.0 * np.eye(3))
        # the experts take the composition: the far atoms double it
        both = mdapy.System(np.vstack([positions, positions + 30.0]), box)
        both = both.with_columns(element=np.tile(elements, 2))
        alone = mdapy.System(positions, box).with_columns(element=elements)
        order = rng.permutation(count)
        turned = mdapy.System(positions[order], box).with_columns(
            element=elements[order]
        )
        a, b = potential.compute(alone, WANTED), potential.compute(turned, WANTED)
        rows = NeighborList.build(alone, potential.cutoff)
        twice = NeighborList(
            both,
            potential.cutoff,
            np.concatenate([rows.offsets, rows.offsets[1:] + len(rows.j)]),
            np.concatenate([rows.j, rows.j + count]).astype(rows.j.dtype),
            np.tile(rows.shifts, (2, 1)),
            np.tile(rows.distances, 2),
        )
        a_again = potential.compute(alone, WANTED, neighbors=rows)
        c = potential.compute(both, WANTED, neighbors=twice)
        for key in ("atomic_energies", "forces", "atomic_virials"):
            value = getattr(a, key)
            assert np.isfinite(value).all()
            np.testing.assert_allclose(
                getattr(b, key), value[order], rtol=1e-11, atol=1e-11
            )
            again = getattr(a_again, key)
            assert np.array_equal(getattr(c, key)[:count], again)


def test_the_net_far_out(tmp_path, mirap_reference):
    """Inputs of the neurons of some thousands, where the exponential of the
    net overflows on one side and vanishes on the other."""
    import torch
    from mirap.export import read_mirap
    from mirap.model import MIRAPConfig

    lines = (FILES / "plain.txt").read_text().splitlines()
    at = lines.index("fitting 1 16") + 1  # the weights of the first layer
    lines[at] = " ".join(f"{1e4 * float(w):.12e}" for w in lines[at].split())
    path = tmp_path / "steep.txt"
    path.write_text("\n".join(lines) + "\n")
    checkpoint = torch.load(FILES / "plain.pt", map_location="cpu", weights_only=False)
    config = MIRAPConfig.from_dict(checkpoint["config"])
    system = crystal(["Cr", "Co", "Ni"], repeat=2, seed=5)
    n = len(system)
    frame = {
        "positions": np.asarray(system["positions"], dtype=np.float64),
        "cell": np.asarray(system.box.matrix, dtype=np.float64),
        "species": [str(e) for e in system["element"]],
        "natoms": n,
        "energy": 0.0,
        "forces": np.zeros((n, 3)),
        "virial": np.zeros(9),
    }
    expected = mirap_reference.reference(read_mirap(str(path)), config, frame)
    result = MIRAP(path).compute(system, WANTED)
    weights = np.array(lines[at].split(), dtype=float).reshape(-1, 16)
    neurons = MIRAP(path).descriptors(system) @ weights
    assert neurons.min() < -1e3 and neurons.max() > 1e3
    np.testing.assert_allclose(result.atomic_energies, expected[0], rtol=1e-11)
    np.testing.assert_allclose(result.forces, expected[1], rtol=0, atol=1e-8)


def test_progress_and_cancel():
    system = crystal(["Cr", "Co", "Ni"])
    potential = MIRAP(FILES / "plain.txt")
    seen = []
    potential.compute(system, progress=lambda done, total: seen.append((done, total)))
    assert seen and seen[-1][0] == seen[-1][1]


def test_errors(tmp_path):
    with pytest.raises(InvalidParameter, match="no parameters for"):
        MIRAP(FILES / "plain.txt").compute(crystal(["Cr", "Al"]))
    with pytest.raises(InvalidParameter, match="double precision only"):
        MIRAP(FILES / "plain.txt", precision="mixed")
    bad = tmp_path / "bad.txt"
    bad.write_text("nep4 1 Cu\n")
    with pytest.raises(FileFormatError):
        MIRAP(bad)
    with pytest.raises(FileNotFoundError) as caught:
        MIRAP(tmp_path / "missing.txt")
    assert isinstance(caught.value, InvalidParameter)


def test_on_the_gpu_stand_in(monkeypatch):
    """What calls the GPU, its module stood in for on the processor: the
    model built for the elements and the composition of each system, again
    only when they change, from the file read once, and molecular dynamics
    there."""
    from types import SimpleNamespace

    from mdapy.calculators import Overlay, _gpu
    from mdapy.simulation import MolecularDynamics

    from .gpu_stand_in import stand_in

    files, module = [], stand_in()

    def read(path, reader=module.MirapFile):
        files.append(path)
        return reader(path)

    module.MirapFile = read
    monkeypatch.setattr(_gpu, "cuda", lambda: module)
    path = FILES / "experts.txt"
    gpu, cpu = MIRAP(path, device="cuda", precision="double"), MIRAP(path)
    assert gpu._on_device.potential is None  # until it sees a system
    wanted = ("energy", "atomic_energies", "forces", "virial", "atomic_virials")
    trio = crystal(["Cr", "Co", "Ni"])
    pair = crystal(["Cr", "Ni"], seed=1)
    built = []
    for system in (trio, pair, trio, trio):
        a, b = gpu.compute(system, wanted), cpu.compute(system, wanted)
        for name in wanted:
            np.testing.assert_allclose(
                getattr(a, name), getattr(b, name), rtol=1e-12, atol=1e-12
            )
        built.append(gpu._on_device.potential)
    assert built[0] is not built[1] and built[1] is not built[2]
    assert built[2] is built[3]
    # molecular dynamics on the GPU with the model of its system, the steps
    # of the stand-in those of the processor
    positions = []
    for potential in (gpu, cpu):
        with MolecularDynamics(pair, potential, timestep=0.001) as md:
            md.velocities(300, seed=1)
            md.run(5)
            positions.append(md.system["positions"])
    np.testing.assert_allclose(positions[0], positions[1], rtol=0, atol=1e-9)
    assert gpu._on_device.potential is not built[3]  # of pair
    assert files == [str(path)]
    with pytest.raises(InvalidParameter, match="does not add MIRAP"):
        Overlay([gpu, gpu])

    def too_large(*arguments):
        raise ValueError("too large for the GPU")

    monkeypatch.setattr(
        _gpu,
        "cuda",
        lambda: SimpleNamespace(**{**vars(stand_in()), "make_mirap": too_large}),
    )
    with pytest.raises(InvalidParameter, match="too large"):
        MIRAP(path, device="cuda").compute(trio)


def test_the_reach_among_processes():
    """On many processes MIRAP computes the atoms of each with the ghosts
    whole: ghosts within twice its cutoff and the cutoffs of its message
    layers, the neighbors of those within its cutoff and twice theirs."""
    from mdapy.simulation._domain import _reach

    assert _reach(MIRAP(FILES / "plain.txt")) == (10.0, 5.0)
    assert _reach(MIRAP(FILES / "two_messages.txt")) == pytest.approx((25.2, 20.2))


@pytest.mark.parametrize("name, reach", [("plain", 5.0), ("two_messages", 25.2)])
def test_the_reach_among_gpus(monkeypatch, name, reach):
    """With a GPU each, ghosts within its cutoff without message layers: the
    forces on them go back to their atoms."""
    from mdapy.calculators import _gpu
    from mdapy.simulation._domain import _reach

    from .gpu_stand_in import stand_in

    monkeypatch.setattr(_gpu, "cuda", stand_in)
    potential = MIRAP(FILES / f"{name}.txt", device="cuda", precision="double")
    potential._species(crystal(["Cr", "Co", "Ni"]))
    assert _reach(potential, staged=True)[0] == pytest.approx(reach)
    # computed whole where the ghosts are the processor's
    assert _reach(potential)[0] == pytest.approx(max(10.0, reach))


@pytest.mark.parametrize("name", ["plain", "zbl_takeover", "per_type_cutoffs"])
def test_some_atoms_the_centres(name):
    """With centers, the energies of the first atoms alone, and the forces
    and virials of the sum of these: minus its derivative by the positions,
    and by the strain."""
    from mdapy import _core
    from mdapy.neighbor import NeighborList

    potential = MIRAP(FILES / f"{name}.txt")
    system = crystal(potential.elements, repeat=3)
    model = _core.calculators.read_mirap(str(FILES / f"{name}.txt"))
    names = list(model.names)
    species = np.array([names.index(e) for e in system["element"]], dtype=np.int32)
    centers, h = 40, np.ascontiguousarray(system.box.matrix)

    def compute(x, h=h, centers=centers):
        nl = NeighborList.build(mdapy.System(x, mdapy.Box(h)), model.cutoff)
        return _core.calculators.compute_mirap(
            model, species, x, h, nl.offsets, nl.j, nl.shifts, centers=centers
        )

    x = np.ascontiguousarray(system["positions"])
    energies, forces, virials = compute(x)
    whole = compute(x, centers=len(x))
    np.testing.assert_allclose(energies[:centers], whole[0][:centers], rtol=1e-12)
    assert (energies[centers:] == 0.0).all()
    step = 1e-4
    for i, a in ((3, 0), (centers - 1, 1), (centers, 2), (len(x) - 1, 0)):
        moved = [x.copy(), x.copy()]
        moved[0][i, a] += step
        moved[1][i, a] -= step
        up, down = (compute(m)[0].sum() for m in moved)
        assert forces[i, a] == pytest.approx(-(up - down) / (2 * step), abs=1e-6)
    strain = np.zeros((3, 3))
    strain[0, 1] = step
    up, down = (compute(np.ascontiguousarray(x @ (np.eye(3) + s)),
                        np.ascontiguousarray(h @ (np.eye(3) + s)))[0].sum()
                for s in (strain, -strain))  # fmt: skip
    slope = (up - down) / (2 * step)
    assert abs(virials.sum(axis=0)[0, 1]) == pytest.approx(abs(slope), abs=1e-5)


def test_centres_of_a_model_with_message_layers():
    """Refused: an energy depends on the descriptors of other atoms."""
    from mdapy import _core
    from mdapy.neighbor import NeighborList

    path = str(FILES / "one_message.txt")
    model = _core.calculators.read_mirap(path)
    system = crystal(list(model.names)[:1])
    nl = NeighborList.build(system, model.cutoff)
    with pytest.raises(ValueError, match="message layers"):
        _core.calculators.compute_mirap(
            model, np.zeros(len(system), dtype=np.int32),
            np.ascontiguousarray(system["positions"]),
            np.ascontiguousarray(system.box.matrix), nl.offsets, nl.j, nl.shifts,
            centers=3,
        )  # fmt: skip


def test_parts_of_a_system_take_its_composition():
    """For the parts of a system that processes compute, the model of its
    elements with the experts merged for its composition, whatever the part
    holds; the calculator it came from as it was."""
    path = FILES / "experts.txt"
    wanted = ("energy", "forces", "virial")
    whole, pair = crystal(["Cr", "Co", "Ni"]), crystal(["Cr", "Ni"], seed=1)
    potential = MIRAP(path)
    alone = potential.compute(pair, wanted)
    part = potential._for_parts_of(whole.table)
    assert part.compute(pair).energy != alone.energy
    np.testing.assert_array_equal(
        part.compute(whole, wanted).forces, MIRAP(path).compute(whole, wanted).forces
    )
    assert potential.compute(pair, wanted).energy == alone.energy


MAGNETIC = ["magnetic", "magnetic_message", "magnetic_wide"]
ALL = ("energy", "atomic_energies", "forces", "virial", "atomic_virials", "mforces")


@pytest.mark.parametrize("name", MAGNETIC)
def test_magnetic_against_mirap(mirap_reference, name):
    """A magnetic model against mirap's evaluator of its file, to rounding,
    also with atoms without a moment and with none that has one."""
    import torch
    from mirap.export import energy_from_file, read_mirap
    from mirap.model import MIRAPConfig

    if "spins" not in inspect.signature(energy_from_file).parameters:
        pytest.skip("this mirap has no magnetic models")
    m = read_mirap(str(FILES / f"{name}.txt"))
    checkpoint = torch.load(
        FILES / f"{name}.pt", map_location="cpu", weights_only=False
    )
    config = MIRAPConfig.from_dict(checkpoint["config"])
    potential = MIRAP(FILES / f"{name}.txt")
    cases = {k: with_moments(s, seed=i) for i, (k, s) in enumerate(systems().items())}
    trio = cases["CrCoNi"]
    some = np.array(trio["magmoms"])
    some[::2] = 0.0
    cases["some"] = trio.with_columns(magmoms=some)
    cases["none"] = trio.with_columns(magmoms=0.0 * some)
    for label, system in cases.items():
        n = len(system)
        moments = np.array(system["magmoms"])
        frame = {
            "positions": np.asarray(system["positions"], dtype=np.float64),
            "cell": np.asarray(system.box.matrix, dtype=np.float64),
            "species": [str(e) for e in system["element"]],
            "natoms": n,
            "energy": 0.0,
            "forces": np.zeros((n, 3)),
            "virial": np.zeros(9),
            "magmoms": moments,
        }
        expected = mirap_reference.reference(m, config, frame, moments)
        result = potential.compute(system, ALL)
        for got, wanted in (
            (result.atomic_energies, expected[0]),
            (result.forces, expected[1]),
            (result.atomic_virials, expected[2]),
            (result.mforces, expected[4]),
        ):
            np.testing.assert_allclose(got, wanted, rtol=0, atol=1e-9, err_msg=label)
        assert np.abs(result.mforces).max() > 1e-3 or label == "none"
    assert not result.mforces.any()  # none: the energy is even in the moments


@pytest.mark.parametrize("name", MAGNETIC)
def test_magnetic_derivatives_and_invariances(name):
    """Forces, virial and mforces by finite differences; the same energy when
    the lattice turns alone, the moments turn alone, or they change sign."""
    system = with_moments(crystal(["Cr", "Co", "Ni"], repeat=2, seed=5), seed=1)
    potential = MIRAP(FILES / f"{name}.txt")
    assert potential.magnetic and "mforces" in potential.implemented
    check_calculator(potential, system, rtol=1e-6, atol=1e-6)
    result = potential.compute(system, ALL)
    moments, h = np.array(system["magmoms"]), 1e-4
    for atom in (0, 7, 19):
        for k in range(3):
            ends = []
            for step in (h, -h):
                moved = moments.copy()
                moved[atom, k] += step
                ends.append(potential.compute(system.with_columns(magmoms=moved)))
            slope = (ends[0].energy - ends[1].energy) / (2 * h)
            assert result.mforces[atom, k] == pytest.approx(-slope, abs=1e-6)
    turn, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))
    turned = potential.compute(system.with_columns(magmoms=moments @ turn), ALL)
    assert turned.energy == pytest.approx(result.energy, abs=1e-9)
    np.testing.assert_allclose(turned.forces, result.forces, rtol=0, atol=1e-9)
    np.testing.assert_allclose(turned.mforces, result.mforces @ turn, rtol=0, atol=1e-9)
    flipped = potential.compute(system.with_columns(magmoms=-moments), ALL)
    assert flipped.energy == pytest.approx(result.energy, abs=1e-9)
    np.testing.assert_allclose(flipped.mforces, -result.mforces, rtol=0, atol=1e-9)


@pytest.mark.parametrize("name", MAGNETIC)
def test_magnetic_descriptors_and_threads(name):
    """The descriptors turn with nothing, and see the moments; the same result
    for any number of threads."""
    system = with_moments(crystal(["Cr", "Co", "Ni"], repeat=2, seed=5), seed=1)
    potential = MIRAP(FILES / f"{name}.txt")
    descriptors = potential.descriptors(system)
    moments = np.array(system["magmoms"])
    flipped = potential.descriptors(system.with_columns(magmoms=-moments))
    np.testing.assert_allclose(descriptors, flipped, rtol=0, atol=1e-10)
    without = potential.descriptors(system.with_columns(magmoms=0.0 * moments))
    assert np.abs(descriptors - without).max() > 1e-3
    results = []
    for threads in (1, 4):
        with mdapy.num_threads(threads):
            results.append(potential.compute(system, ALL))
    assert np.array_equal(results[0].mforces, results[1].mforces)
    assert np.array_equal(results[0].forces, results[1].forces)


def test_magnetic_moments_are_checked(tmp_path):
    path = FILES / "magnetic.txt"
    system = with_moments(crystal(["Cr", "Co", "Ni"], repeat=2), seed=1)
    potential = MIRAP(path)
    assert potential.moment_range == {"Cr": 2.5, "Co": 2.5, "Ni": 2.5}
    assert MIRAP(FILES / "magnetic_message.txt").moment_range is None
    assert potential.compute(system).mforces is None
    plain = MIRAP(FILES / "plain.txt")
    assert not plain.magnetic and "mforces" not in plain.implemented
    with pytest.raises(InvalidParameter, match="does not compute"):
        plain.compute(system, ("energy", "mforces"))
    with pytest.raises(MissingProperty, match="a magmoms column"):
        potential.compute(crystal(["Cr"], repeat=2))
    bad = np.array(system["magmoms"])
    bad[3, 1] = np.nan
    with pytest.raises(InvalidParameter, match="finite vectors"):
        potential.compute(system.with_columns(magmoms=bad))
    # an element that never had a moment in the training data
    text = path.read_text()
    line = next(x for x in text.splitlines() if x.startswith("spin_range "))
    never = tmp_path / "never.txt"
    never.write_text(text.replace(line, "spin_range 2.5 2.5 0"))
    with pytest.raises(InvalidParameter, match=r"no moment on \['Ni'\]"):
        MIRAP(never).compute(system)
    zero = np.array(system["magmoms"])
    zero[np.asarray(system["element"]) == "Ni"] = 0.0
    zeroed = system.with_columns(magmoms=zero)
    assert MIRAP(never).compute(zeroed).energy == potential.compute(zeroed).energy
    # what the reader refuses
    broken = tmp_path / "broken.txt"
    for old, new, message in (
        ("mirap 5\n", "mirap 7\n", "is not read"),
        ("spin_cutoff 3.9", "spin_cutoff 0.0", "positive and finite"),
        ("spin_quadrupole 2", "spin_quadrupole 1", None),
        ("spin 3 5 3 2", "spin 3 5 2 3", None),
        ("spin 3 5 3 2", "spin 3 65536 3 2", "spin channels"),
        (line, "spin_range 2.5 -2.5 2.5", "one moment >= 0"),
    ):
        assert text.count(old) == 1, old
        broken.write_text(text.replace(old, new))
        with pytest.raises(FileFormatError, match=message):
            MIRAP(broken)


@pytest.mark.parametrize("name", MAGNETIC)
def test_magnetic_on_the_gpu_stand_in(monkeypatch, name):
    """A magnetic model on the GPU, its module stood in for on the processor:
    compute hands it the moments and gives mforces, also of a box computed as
    its copies and of atoms without a moment, and the dynamics turns the
    moments there."""
    from mdapy.calculators import _gpu
    from mdapy.simulation import MolecularDynamics
    from mdapy.simulation.controls import SpinLangevin

    from .gpu_stand_in import stand_in

    monkeypatch.setattr(_gpu, "cuda", stand_in)
    path = FILES / f"{name}.txt"
    gpu, cpu = MIRAP(path, device="cuda", precision="double"), MIRAP(path)
    system = with_moments(crystal(["Cr", "Co", "Ni"], jitter=0.02), seed=3)
    small = with_moments(crystal(["Cr", "Ni"], repeat=2, seed=1), seed=2)
    some = np.array(small["magmoms"])
    some[::3] = 0.0
    for case in (system, small, small.with_columns(magmoms=some)):
        a, b = gpu.compute(case, ALL), cpu.compute(case, ALL)
        for key in ALL:
            np.testing.assert_allclose(
                getattr(a, key), getattr(b, key), rtol=1e-10, atol=1e-10, err_msg=key
            )
    assert gpu.compute(system).mforces is None
    with pytest.raises(MissingProperty, match="a magmoms column"):
        gpu.compute(crystal(["Cr"], repeat=2))
    ends = []
    for potential in (gpu, cpu):
        bath = SpinLangevin(300.0, 0.05, longitudinal=1.0, seed=5)
        with MolecularDynamics(system, potential, timestep=2e-4) as md:
            md.velocities(300, seed=1)
            md.run(5, controls=[bath])
            ends.append(md.system)
    for column in ("positions", "magmoms"):
        np.testing.assert_allclose(ends[0][column], ends[1][column], atol=1e-9)
    assert np.abs(np.array(ends[0]["magmoms"]) - system["magmoms"]).max() > 1e-3


@pytest.mark.parametrize("name", MAGNETIC)
def test_magnetic_dynamics(name):
    """Spin-lattice dynamics with MIRAP itself, directions and sizes of the
    moments free, takes the steps it takes with a plain calculator that hands
    on what MIRAP.compute gives."""
    from mdapy.calculators import Calculator
    from mdapy.simulation import MolecularDynamics
    from mdapy.simulation.controls import SpinLangevin

    class Wrapped(Calculator):
        def __init__(self, inner):
            self.inner = inner
            self.cutoff, self.implemented = inner.cutoff, inner.implemented

        def compute(self, system, properties=("energy",), *, neighbors=None):
            return self.inner.compute(system, properties, neighbors=neighbors)

    system = with_moments(crystal(["Cr", "Co", "Ni"], jitter=0.02), seed=3)
    potential = MIRAP(FILES / f"{name}.txt")
    ends = []
    for calculator in (potential, Wrapped(potential)):
        bath = SpinLangevin(300.0, 0.05, longitudinal=1.0, seed=5)
        with MolecularDynamics(system, calculator, timestep=2e-4) as md:
            md.velocities(300, seed=1)
            md.run(10, thermo=5, controls=[bath])
            ends.append(md.system)
    for column in ("positions", "magmoms"):
        np.testing.assert_allclose(ends[0][column], ends[1][column], atol=1e-10)
        assert np.isfinite(ends[0][column]).all()
    start, end = np.array(system["magmoms"]), np.array(ends[0]["magmoms"])
    sizes = np.linalg.norm(end, axis=1) - np.linalg.norm(start, axis=1)
    assert np.abs(sizes).max() > 1e-3 and np.abs(end - start).max() > 1e-2
