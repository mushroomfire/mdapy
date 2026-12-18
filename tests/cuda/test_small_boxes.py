"""Boxes on the GPU thinner than twice the cutoff and the skin along periodic
directions, down to just thicker than them: the list holds each pair once
through every image within its reach, as the list of the processor does, and
every potential gives what it gives on the processor, atom by atom, in a box
thin along one vector and thick along another; the dynamics too. Thinner
boxes, down to one atom, computed as the supercell of their copies. Skipped
without the GPU part of MDAPY or a device."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import (
    ADP,
    EAM,
    MIRAP,
    NEP,
    ZBL,
    LennardJones,
    Morse,
    Overlay,
    StillingerWeber,
    Tersoff,
    UhlenbeckFord,
    _gpu,
)
from mdapy.neighbor import NeighborList
from mdapy.simulation import MolecularDynamics

from calculators.eam_files import write_funcfl, write_setfl
from calculators.nep_files import write_nep
from calculators.potential_files import write_adp, write_sw, write_tersoff

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

# after the skips: without a device that module skips itself half imported
from cuda.test_calculators import ALL, MIRAP_MIXED, compare  # noqa: E402

MIRAP_FILES = Path(__file__).parents[1] / "calculators" / "mirap_files"


def tilted(structure, a, repeat, tilt):
    """The box of a crystal of repeat cells, tilted by a fraction."""
    crystal = build_crystal(structure, a, elements="Cu", repeat=tuple(repeat))
    matrix = crystal.box.matrix.copy()
    matrix[1, 0] += tilt * matrix[0, 0]
    matrix[2, 1] += 0.5 * tilt * matrix[1, 1]
    return crystal, mdapy.Box(matrix, origin=crystal.box.origin)


def small(structure, a, elements, reach, tilt=0.3, seed=0, jitter=0.1):
    """A shaken crystal of random elements, its box tilted: along its first
    vector as few cells as are thicker than the reach, along the second one
    more, along the third as few as are thicker than twice the reach."""
    repeat = [1, 1, 1]
    while True:
        thickness = tilted(structure, a, repeat, tilt)[1].thickness
        wanted = (reach, reach, 2.0 * reach)
        short = [k for k in range(3) if not thickness[k] > wanted[k]]
        if not short and repeat[1] > repeat[0]:
            break
        for k in short:
            repeat[k] += 1
        repeat[1] = max(repeat[1], repeat[0] + 1)
    crystal, box = tilted(structure, a, repeat, tilt)
    system = crystal.with_box(box, scale_positions=True)
    rng = np.random.default_rng(seed)
    system = system.with_columns(
        positions=system["positions"] + rng.normal(0, jitter, (len(system), 3)),
        element=list(rng.choice(list(elements), len(system))),
    )
    assert reach < system.box.thickness[0] <= 2.0 * reach
    return system


def reach_of(potential):
    return potential.cutoff + _gpu.SKIN


def listed(system, cutoff, skin=0.0):
    """The pairs of the list of the GPU, each (i, j, x_j - x_i through its
    image to 1e-4 Å), counted, and the atoms as the build wrapped them."""
    n = len(system)
    atoms = cuda.Atoms(n)
    atoms.set_species(np.zeros(n, dtype=np.int32))
    atoms.set_positions(np.ascontiguousarray(system["positions"]))
    box = system.box
    h = np.ascontiguousarray(box.matrix)
    neighbors = cuda.Neighbors(cutoff, skin)
    neighbors.update(
        atoms,
        h,
        np.ascontiguousarray(box.origin, dtype=float),
        tuple(map(bool, box.pbc)),
    )
    counts, indices, images = neighbors.get(atoms)
    x = atoms.positions()
    i, k = np.nonzero(np.arange(indices.shape[1]) < counts[:, None])
    j, code = indices[i, k], images[i, k]
    shift = np.stack([code % 3 - 1, code // 3 % 3 - 1, code // 9 - 1], axis=1)
    r = x[j] - x[i] + shift @ h
    return Counter(
        zip(i.tolist(), j.tolist(), map(tuple, np.round(r, 4).tolist()))
    ), atoms


def expected(system, cutoff):
    """The pairs of the list of the processor as listed gives them."""
    nl = NeighborList.build(system, cutoff)
    i = np.repeat(np.arange(len(system)), np.diff(nl.offsets))
    x = system["positions"]
    r = x[nl.j] - x[i] + nl.shifts @ system.box.matrix
    return Counter(zip(i.tolist(), nl.j.tolist(), map(tuple, np.round(r, 4).tolist())))


@pytest.mark.parametrize("tilt", [0.0, 0.3])
@pytest.mark.parametrize("pbc", [(True, True, True), (True, False, True)])
def test_the_list_holds_every_image_within_the_reach(tilt, pbc):
    """Along the vectors thinner than twice the cutoff an atom meets another
    through several images, each a pair of the list; with skin, the cutoff
    and the skin."""
    for cutoff, skin in ((5.0, 0.0), (4.0, 1.0)):
        system = small("fcc", 3.6, ("Cu",), cutoff + skin, tilt=tilt, jitter=0.2)
        system = system.with_box(
            mdapy.Box(system.box.matrix, origin=system.box.origin, pbc=pbc)
        )
        found, atoms = listed(system, cutoff, skin)
        assert found == expected(system, cutoff + skin)
        # pairs of the same two atoms through more than one image
        pairs = Counter((i, j) for i, j, _ in found)
        assert max(pairs.values()) >= 2
        unwrapped = atoms.positions() + atoms.images() @ system.box.matrix
        np.testing.assert_allclose(unwrapped, system["positions"], atol=1e-12)


def test_the_list_of_boxes_just_thicker_than_the_reach():
    """A cube a hair thicker than the cutoff, and one cell of two atoms
    along one vector: no atom meets itself, its neighbours through each of
    their images."""
    cube = small("fcc", 3.6, ("Cu",), 5.0, tilt=0.0, jitter=0.2)
    side = cube.box.thickness[0]
    for cutoff in (side * (1 - 1e-6), 0.5 * (side + 5.0)):
        assert expected(cube, cutoff) == listed(cube, cutoff)[0]
    rng = np.random.default_rng(1)
    rod = mdapy.System(
        rng.uniform(0, 1, (40, 3)) * [2.6, 12.0, 13.0],
        mdapy.Box(np.diag([2.6, 12.0, 13.0])),
    )
    assert expected(rod, 2.5) == listed(rod, 2.5)[0]


def primitive(structure, a, elements, repeat, seed=0, jitter=0.1):
    """The primitive cell of fcc or diamond repeated, its atoms shaken and of
    random elements: a triclinic box a / sqrt(3) thick per cell."""
    vectors = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    basis = [[0.0, 0.0, 0.0]] + ([[0.25, 0.25, 0.25]] if structure == "diamond" else [])
    cells = np.indices(repeat).reshape(3, -1).T
    fractions = (cells[:, None, :] + np.array(basis)[None]).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    system = mdapy.System(
        fractions @ vectors + rng.normal(0, jitter, (len(fractions), 3)),
        mdapy.Box(np.array(repeat, dtype=float)[:, None] * vectors),
    )
    return system.with_columns(element=list(rng.choice(list(elements), len(system))))


def test_one_atom():
    """One atom of copper in its primitive cell, 2.08 A thick against a
    reach of 6.7 A, four copies along each vector: the processor, and the
    energy and the virial per atom of a large crystal; and a box thin only
    along a direction that is not periodic is not copied."""
    gpu = EAM.zhou(["Cu"], device="cuda", precision="double")
    cpu = EAM.zhou(["Cu"])
    one = primitive("fcc", 3.6, ("Cu",), (1, 1, 1), jitter=0.0)
    assert _gpu.copies_for(one.box, reach_of(gpu)) == (4, 4, 4)
    x, z = gpu.compute(one, ALL), cpu.compute(one, ALL)
    assert x.energy == pytest.approx(z.energy, rel=1e-12)
    for name in ("atomic_energies", "virial", "atomic_virials"):
        np.testing.assert_allclose(
            getattr(x, name), getattr(z, name), rtol=1e-11, atol=1e-12, err_msg=name
        )
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))
    y = gpu.compute(crystal, ALL)
    assert x.energy == pytest.approx(y.energy / len(crystal), rel=1e-12)
    # zero by symmetry
    np.testing.assert_allclose(x.forces, 0.0, atol=1e-12)
    np.testing.assert_allclose(
        x.virial, np.asarray(y.virial) / len(crystal), rtol=0, atol=1e-12
    )
    thin = build_crystal("fcc", 3.3, elements="Cu", repeat=(2, 3, 3))
    slab = thin.with_box(mdapy.Box(thin.box.matrix, pbc=(False, True, True)))
    assert thin.box.thickness[0] <= reach_of(gpu) < thin.box.thickness[1]
    assert _gpu.copies_for(slab.box, reach_of(gpu)) == (1, 1, 1)
    np.testing.assert_allclose(
        gpu.compute(slab, ("forces",)).forces, cpu.compute(slab).forces, atol=1e-12
    )


def eam_files(tmp_path, on):
    """The EAM of each kind of file, the same functions."""
    files = {
        "alloy": write_setfl(tmp_path / "CuNi.eam.alloy"),
        "fs": write_setfl(tmp_path / "CuNi.eam.fs", fs=True),
        "funcfl": [
            write_funcfl(tmp_path / "Cu.eam", "Cu"),
            write_funcfl(tmp_path / "Ni.eam", "Ni"),
        ],
    }
    return [(EAM(path, **on), EAM(path)) for path in files.values()]


def potentials(name, tmp_path, precision):
    """The potentials of a case, on the GPU and the processor, and the
    structure, the lattice constant and the elements of its crystal."""
    on = {"device": "cuda", "precision": precision}
    if name == "eam files":
        return eam_files(tmp_path, on), ("fcc", 3.3, ("Cu", "Ni"))
    if name == "eam zhou":
        return [(EAM.zhou(["Cu", "Ni"], **on), EAM.zhou(["Cu", "Ni"]))], (
            "fcc",
            3.6,
            ("Cu", "Ni"),
        )
    if name == "adp":
        path = write_adp(tmp_path / "CuNi.adp")
        return [(ADP(path, **on), ADP(path))], ("fcc", 3.6, ("Cu", "Ni"))
    if name == "stillinger-weber":
        path = write_sw(tmp_path / "SiGeC.sw", ("Si", "Ge", "C"))
        pair = (StillingerWeber(path, **on), StillingerWeber(path))
        return [pair], ("diamond", 5.43, ("Si", "Ge", "C"))
    if name == "tersoff":
        path = write_tersoff(tmp_path / "SiCGe.tersoff", ("Si", "C", "Ge"))
        return [(Tersoff(path, **on), Tersoff(path))], (
            "diamond",
            5.43,
            ("Si", "C", "Ge"),
        )
    if name == "nep":
        path = write_nep(
            tmp_path / "nep.txt", zbl="universal", cutoffs=((5.0, 4.0), (4.4, 3.2))
        )
        return [(NEP(path, **on), NEP(path))], ("fcc", 3.6, ("Cu", "Ni"))
    if name == "pairs":
        lj = {"Ar": (0.0104, 3.40), "Kr": (0.0140, 3.65, 9.0)}
        morse = {
            "Ar": (0.01, 1.4, 3.8),
            "Kr": (0.012, 1.3, 4.0, 7.0),
            ("Ar", "Kr"): (0.011, 1.35, 3.9),
        }
        pairs = [
            (
                LennardJones(lj, 8.5, shift=True, **on),
                LennardJones(lj, 8.5, shift=True),
            ),
            (Morse(morse, 8.0, **on), Morse(morse, 8.0)),
        ]
        return pairs, ("fcc", 5.3, ("Ar", "Kr"))
    if name == "squeezed":
        uf = {"Cu": (0.25, 1.5), "Ni": (0.4, 1.7, 6.5)}
        overlay = (
            Overlay([EAM.zhou(["Cu", "Ni"], **on), ZBL(["Cu", "Ni"], 1.0, 2.0, **on)]),
            Overlay([EAM.zhou(["Cu", "Ni"]), ZBL(["Cu", "Ni"], 1.0, 2.0)]),
        )
        pairs = [
            (
                UhlenbeckFord(uf, 6.0, shift=True, **on),
                UhlenbeckFord(uf, 6.0, shift=True),
            ),
            overlay,
        ]
        return pairs, ("fcc", 2.6, ("Cu", "Ni"))
    path = MIRAP_FILES / f"{name.split()[1]}.txt"
    return [(MIRAP(path, **on), MIRAP(path))], ("fcc", 3.56, ("Cr", "Co", "Ni"))


MIRAPS = [
    "plain",
    "per_type_cutoffs",
    "zbl_takeover",
    "experts",
    "one_message",
    "two_messages",
    "tier_s",
]
# the cases whose atomic energies and virials of the heat flux are compared too
HEAT = {"eam files", "eam zhou", "stillinger-weber", "tersoff"}
CASES = [
    "eam files",
    "eam zhou",
    "adp",
    "stillinger-weber",
    "tersoff",
    "nep",
    "pairs",
    "squeezed",
]


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("case", CASES + [f"mirap {name}" for name in MIRAPS])
def test_each_potential_in_a_thin_box(tmp_path, precision, case):
    """A box as thin as the reach allows along its first vector, thicker
    along the second, thicker than twice the reach along the third (the
    shortest image alone there), tilted and not: atom by atom the processor;
    MIRAP in mixed precision to its promise."""
    pairs, (structure, a, elements) = potentials(case, tmp_path, precision)
    for gpu, cpu in pairs:
        for tilt in (0.0, 0.3):
            system = small(structure, a, elements, reach_of(gpu), tilt=tilt)
            if case.startswith("mirap") and precision == "mixed":
                x, y = gpu.compute(system, ALL), cpu.compute(system, ALL)
                for key, tolerance in MIRAP_MIXED.items():
                    np.testing.assert_allclose(
                        getattr(x, key),
                        getattr(y, key),
                        rtol=0,
                        atol=tolerance,
                        err_msg=key,
                    )
                continue
            heat = cpu._heat_flux if case.startswith("mirap") else case in HEAT
            compare(gpu, cpu, system, precision, heat)


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("case", CASES + [f"mirap {name}" for name in MIRAPS])
def test_each_potential_in_a_box_thinner_than_its_reach(tmp_path, precision, case):
    """The primitive cell repeated 1, 2 and 3 times along its vectors,
    thinner than the cutoff and the skin along the first: the supercell of
    its copies folded back, atom by atom the processor; MIRAP in mixed
    precision to its promise."""
    pairs, (structure, a, elements) = potentials(case, tmp_path, precision)
    for gpu, cpu in pairs:
        system = primitive(structure, a, elements, (1, 2, 3))
        assert _gpu.copies_for(system.box, reach_of(gpu))[0] > 1
        if case.startswith("mirap") and precision == "mixed":
            x, y = gpu.compute(system, ALL), cpu.compute(system, ALL)
            for key, tolerance in MIRAP_MIXED.items():
                np.testing.assert_allclose(
                    getattr(x, key),
                    getattr(y, key),
                    rtol=0,
                    atol=tolerance,
                    err_msg=key,
                )
            continue
        heat = cpu._heat_flux if case.startswith("mirap") else case in HEAT
        compare(gpu, cpu, system, precision, heat)


def test_a_box_of_one_cell_along_a_vector():
    """A box one fcc cell thick along its first vector, 3.6 Å, under
    Lennard-Jones of 2.5 Å and the skin of 1 Å: as the processor."""
    lj = {"Ar": (0.0104, 2.0)}
    system = small("fcc", 3.6, ("Ar",), 2.5 + _gpu.SKIN, tilt=0.2, jitter=0.05)
    assert system.box.thickness[0] < 2 * 3.5
    compare(
        LennardJones(lj, 2.5, device="cuda", precision="double"),
        LennardJones(lj, 2.5),
        system,
        "double",
    )


def run(system, potential, steps, **options):
    with MolecularDynamics(system, potential, timestep=0.002) as md:
        md.velocities(600, seed=1)
        md.run(steps, thermo=steps // 4, **options)
        return md.system, md.thermo


@pytest.mark.parametrize(
    "options",
    [
        {"ensemble": "nve"},
        {
            "ensemble": "npt",
            "temperature": 300,
            "pressure": (0.0, 2.0),
            "barostat": "aniso",
        },
        {"ensemble": "nph", "pressure": 0.5, "barostat": "tri"},
    ],
)
def test_the_runs_of_a_thin_box(options):
    """The dynamics on the GPU in a box of 2 by 3 by 4 cells, the first
    thinner than twice the cutoff and the skin: the trajectory of the
    processor, to rounding."""
    cpu = EAM.zhou(["Cu", "Ni"])
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision="double")
    tilt = 0.2 if options.get("barostat") == "tri" else 0.0
    system = small("fcc", 3.6, ("Cu", "Ni"), reach_of(gpu), tilt=tilt, jitter=0.0)
    a, ta = run(system, gpu, 200, **options)
    b, tb = run(system, cpu, 200, **options)
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=1e-8)
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(b.box.matrix)) @ b.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(a["image"], b["image"])
    for column in ("temperature", "potential_energy", "pressure", "volume"):
        np.testing.assert_allclose(ta[column], tb[column], rtol=1e-8, atol=1e-8)
