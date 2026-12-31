"""Potentials on the GPU against the same potentials on the processor, atom
by atom: in double precision to rounding, in mixed precision to single
precision; the neighbor list of the GPU against that of the processor, and
when it is built again. Skipped without the GPU part of MDAPY or a device."""

import math
import re
from pathlib import Path

import numpy as np
import pytest
from mdapy._core import calculators as _native

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import (
    ADP,
    EAM,
    MEAM,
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
from mdapy.calculators._base import HEAT_FLUX_TERMS
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList
from mdapy.transform import replicate

from calculators.eam_files import write_funcfl, write_setfl
from calculators.meam_files import CASES as MEAM_CASES
from calculators.meam_files import write_library, write_parameters
from calculators.mirap_files_of_any_size import write_mirap
from calculators.nep_files import write_nep
from calculators.potential_files import write_adp, write_sw, write_tersoff
from calculators.test_meam import crystal as meam_crystal

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

ALL = ("energy", "atomic_energies", "forces", "virial", "atomic_virials")
# of the largest value; the total virial of mixed precision sums the single
# precision terms of every pair, which mostly cancel near zero pressure
TOLERANCE = {"double": 1e-12, "mixed": 2e-5}
VIRIAL = {"double": 1e-12, "mixed": 1e-4}


def test_the_identifier_of_the_device():
    """As nvidia-smi or rocm-smi write it, by which processes tell their GPUs
    apart."""
    uuid = cuda.device_properties()["uuid"]
    assert re.fullmatch(r"GPU-([0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}|\w+)", uuid)
    assert cuda.device_properties()["uuid"] == uuid


def shaken(a, elements, repeat, seed=0, tilt=0.0, pbc=True, jitter=0.1):
    """A shaken fcc crystal of elements, its box tilted by a fraction."""
    repeat = (repeat,) * 3 if isinstance(repeat, int) else repeat
    crystal = build_crystal("fcc", a, elements=elements[0], repeat=repeat)
    matrix = crystal.box.matrix.copy()
    matrix[1, 0] += tilt * matrix[0, 0]
    matrix[2, 1] += 0.5 * tilt * matrix[1, 1]
    system = crystal.with_box(
        mdapy.Box(matrix, origin=crystal.box.origin, pbc=pbc), scale_positions=True
    )
    rng = np.random.default_rng(seed)
    return system.with_columns(
        positions=system["positions"] + rng.normal(0, jitter, (len(system), 3)),
        element=list(rng.choice(list(elements), len(system))),
    )


def compare(gpu, cpu, system, precision, heat=False):
    asked = ALL + ((HEAT_FLUX_TERMS,) if heat else ())
    a, b = gpu.compute(system, asked), cpu.compute(system, asked)
    tolerance = TOLERANCE[precision]
    for name in ("forces", "atomic_energies", "virial", "atomic_virials"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.shape == y.shape, name
        scale = VIRIAL[precision] if name == "virial" else tolerance
        np.testing.assert_allclose(
            x, y, rtol=0, atol=scale * np.abs(y).max(), err_msg=name
        )
    assert a.energy == pytest.approx(b.energy, rel=tolerance, abs=tolerance)
    assert a.volume == b.volume


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("tilt", [0.0, 0.3])
@pytest.mark.parametrize("heat", [False, True])
def test_eam(tmp_path, precision, tilt, heat):
    setfl = write_setfl(tmp_path / "CuNi.eam.alloy")
    fs = write_setfl(tmp_path / "CuNi.eam.fs", fs=True)
    funcfl = [
        write_funcfl(tmp_path / "Cu.eam", "Cu"),
        write_funcfl(tmp_path / "Ni.eam", "Ni"),
    ]
    system = shaken(3.3, ("Cu", "Ni"), 5, tilt=tilt)
    for path in (setfl, fs, funcfl):
        compare(
            EAM(path, device="cuda", precision=precision),
            EAM(path),
            system,
            precision,
            heat,
        )
    zhou = EAM.zhou(["Cu", "Ni"])
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision)
    crystal = shaken(3.6, ("Cu", "Ni"), 5, tilt=tilt)
    compare(gpu, zhou, crystal, precision, heat)
    # the average atom keeps the device
    average = gpu.average({"Cu": 0.3, "Ni": 0.7})
    assert (average.device, average.precision) == ("cuda", precision)
    compare(average, zhou.average({"Cu": 0.3, "Ni": 0.7}), crystal, precision)


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("tilt", [0.0, 0.3])
def test_adp(tmp_path, precision, tilt):
    path = write_adp(tmp_path / "CuNi.adp")
    system = shaken(3.6, ("Cu", "Ni"), 5, tilt=tilt)
    compare(ADP(path, device="cuda", precision=precision), ADP(path), system, precision)


def diamond(elements, a=5.43, repeat=3, tilt=0.0, seed=0, jitter=0.1):
    """A shaken diamond crystal of random elements, its box tilted."""
    system = build_crystal("diamond", a, elements="Si", repeat=(repeat,) * 3)
    matrix = system.box.matrix.copy()
    matrix[1, 0] += tilt * matrix[0, 0]
    system = system.with_box(mdapy.Box(matrix, pbc=True), scale_positions=True)
    rng = np.random.default_rng(seed)
    return system.with_columns(
        positions=system["positions"] + rng.normal(0, jitter, (len(system), 3)),
        element=list(rng.choice(list(elements), len(system))),
    )


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("tilt", [0.0, 0.3])
@pytest.mark.parametrize("heat", [False, True])
def test_stillinger_weber(tmp_path, precision, tilt, heat):
    """Three elements whose entries disagree, so that the means of the
    processor are taken; the atoms' own energies and virials shared out, or
    those of the heat flux."""
    path = write_sw(tmp_path / "SiGeC.sw", ("Si", "Ge", "C"))
    system = diamond(("Si", "Ge", "C"), repeat=4, tilt=tilt)
    compare(
        StillingerWeber(path, device="cuda", precision=precision),
        StillingerWeber(path),
        system,
        precision,
        heat,
    )


# Stillinger and Weber's silicon, as in the potentials of LAMMPS
SILICON = "Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0\n"


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_stillinger_weber_at_its_cutoff(tmp_path, precision):
    """Pairs within the rounding of single precision of the cutoff, where
    1 / (r - a sigma) is infinite for an r^2 just below the square of the
    cutoff whose square root rounds to the cutoff itself: their terms are
    zero, as on the processor."""
    path = tmp_path / "Si.sw"
    path.write_text(SILICON)
    cutoff = 1.80 * 2.0951
    rng = np.random.default_rng(1)
    grid = np.stack(np.meshgrid(*[np.arange(10)] * 3, indexing="ij"), -1)
    centres = 8.0 * grid.reshape(-1, 3) + 4.0
    directions = rng.normal(size=centres.shape)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    half = 0.5 * (cutoff + rng.uniform(-1e-5, 1e-5, len(centres)))[:, None]
    positions = np.concatenate(
        [centres - half * directions, centres + half * directions]
    )
    system = mdapy.System(positions, mdapy.Box(80.0, pbc=False)).with_columns(
        element=["Si"] * len(positions)
    )
    gpu = StillingerWeber(path, device="cuda", precision=precision)
    a = gpu.compute(system, ("energy", "forces", "virial"))
    b = StillingerWeber(path).compute(system, ("energy", "forces", "virial"))
    assert np.isfinite(a.forces).all()
    assert abs(a.energy - b.energy) < 1e-9
    np.testing.assert_allclose(a.forces, b.forces, rtol=0, atol=1e-6)


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("tilt", [0.0, 0.3])
@pytest.mark.parametrize("heat", [False, True])
def test_tersoff(tmp_path, precision, tilt, heat):
    """Three elements whose repulsions disagree, so that the means of the
    processor are taken; the atoms' own energies and virials shared out, or
    those of the heat flux."""
    path = write_tersoff(tmp_path / "SiCGe.tersoff", ("Si", "C", "Ge"))
    system = diamond(("Si", "C", "Ge"), repeat=4, tilt=tilt)
    compare(
        Tersoff(path, device="cuda", precision=precision),
        Tersoff(path),
        system,
        precision,
        heat,
    )


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("name", ["sw", "tersoff"])
def test_many_body_of_crowded_atoms(tmp_path, precision, name):
    """More than 64 pairs in the list of an atom and some 40 within the
    cutoff, where silicon has 4."""
    if name == "sw":
        kind, path = StillingerWeber, write_sw(tmp_path / "SiGe.sw")
        system = shaken(2.9, ("Si", "Ge"), 4, jitter=0.05)
    else:
        kind, path = Tersoff, write_tersoff(tmp_path / "SiC.tersoff")
        system = shaken(2.35, ("Si", "C"), 5, jitter=0.03)
    cpu = kind(path)
    listed, within = (
        NeighborList.build(system, cutoff).counts
        for cutoff in (cpu.cutoff + 1.0, cpu.cutoff)
    )
    assert listed.max() > 64 and within.max() > 32
    compare(kind(path, device="cuda", precision=precision), cpu, system, precision)


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("case", sorted(MEAM_CASES))
def test_meam(tmp_path, precision, case):
    """Every case of the CPU's tests: the reference structures, the alloys of
    each ialloy, screening within and beyond rc."""
    names, lines, structure, a = MEAM_CASES[case]
    library = write_library(tmp_path / "library.meam")
    parameters = None if lines is None else write_parameters(tmp_path / "x.meam", lines)
    cpu = MEAM(library, names, parameters)
    gpu = MEAM(library, names, parameters, device="cuda", precision=precision)
    # the fewest cells thicker than the cutoff and the skin of the GPU's list
    repeat = 1
    while (
        meam_crystal(structure, a, cpu.elements, repeat=repeat).box.thickness.min()
        <= cpu.cutoff + 1.0
    ):
        repeat += 1
    system = meam_crystal(
        structure, a, cpu.elements, repeat=repeat, jitter=0.15, seed=3
    )
    compare(gpu, cpu, system, precision)


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("cmin", [2.0, 0.49])
def test_meam_at_the_edge_of_screening(tmp_path, precision, cmin):
    """Groups of three atoms, far from each other, whose third screens the
    pair of the others with C at Cmin to rounding: the factor of the screening
    is zero or the least above it, by how each kernel rounds the distances."""
    library = write_library(tmp_path / "library.meam")
    parameters = write_parameters(tmp_path / "x.meam", [f"Cmin(1,1,1) = {cmin}"])
    cpu = MEAM(library, ["Cu"], parameters)
    gpu = MEAM(library, ["Cu"], parameters, device="cuda", precision=precision)
    n, apart = 30, 18.0  # 5 A and more between groups
    rng = np.random.default_rng(1)
    count = n**3
    # the squares u and v of the distances of the third atom, over that of the
    # pair: C = (2 (u + v) + q - 2) / q with q = 1 - (u - v)^2
    r = rng.uniform(3.4, 3.8, count)
    difference = rng.uniform(-0.2, 0.2, count)
    total = 1.0 + 0.5 * (cmin - 1.0) * (1.0 - difference**2)
    u = 0.5 * (total + difference)
    along = 0.5 * (1.0 + difference)
    beside = np.sqrt(u - along**2)
    e1 = rng.normal(size=(count, 3))
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(e1, rng.normal(size=(count, 3)))
    e2 /= np.linalg.norm(e2, axis=1)[:, None]
    grid = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    first = apart * (grid + rng.uniform(0.0, 1.0, (count, 3)) * 0.3)
    second = first + r[:, None] * e1
    third = first + r[:, None] * (along[:, None] * e1 + beside[:, None] * e2)
    system = mdapy.System(
        np.concatenate([first, second, third]),
        box=np.eye(3) * n * apart,
        elements="Cu",
    )
    got, expected = gpu.compute(system), cpu.compute(system)
    assert np.isfinite(got.forces).all()
    # the slope of the screening changes fastest here, so that the forces are
    # as uncertain as the rounding of the positions makes them: in cells of
    # 5 A in single precision, in the box in double precision. Of twelve
    # seeds the largest error of the forces in mixed precision was 1.4 to 3.0
    # times this change on a V100 and 1.4 to 3.6 times on an MI250X
    rounding = 2.0**-22 if precision == "mixed" else 2.0**-53 * n * apart
    moved = system["positions"] + rng.uniform(-rounding, rounding, (3 * count, 3))
    change = cpu.compute(system.with_columns(positions=moved)).forces - expected.forces
    assert np.abs(got.forces - expected.forces).max() < 5.0 * np.abs(change).max()
    assert got.energy == pytest.approx(expected.energy, rel=TOLERANCE[precision])


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize(
    "options",
    [
        {"zbl": "universal", "cutoffs": ((5.0, 4.0), (4.4, 3.2))},
        {"zbl": "typewise"},
        {"zbl": "flexible"},
        {"l_max": (4, 0, 0)},
        {"l_max": (8, 2, 1), "n_max": (6, 5), "basis": (8, 7)},
        {"l_max": (1, 0, 0), "n_max": (0, 0), "basis": (0, 0)},
        {"n_max": (19, 19), "basis": (19, 19), "neurons": 30},
    ],
)
def test_nep(tmp_path, precision, options):
    """Every ZBL, cutoffs of each element, the harmonics up to l = 8, the
    fewest and the most functions the GPU takes."""
    path = write_nep(tmp_path / "nep.txt", **options)
    system = shaken(3.0, ("Cu", "Ni"), 5, tilt=0.2, jitter=0.2)
    compare(NEP(path, device="cuda", precision=precision), NEP(path), system, precision)


def test_nep_with_too_many_functions(tmp_path):
    path = write_nep(tmp_path / "nep.txt", n_max=(20, 3))
    NEP(path)
    with pytest.raises(InvalidParameter, match="at most 20 functions"):
        NEP(path, device="cuda")


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_pair_potentials(precision):
    system = shaken(5.3, ("Ar", "Kr"), 5, tilt=0.2, jitter=0.2)
    parameters = {"Ar": (0.0104, 3.40), "Kr": (0.0140, 3.65, 9.0)}
    for options in ({}, {"shift": True, "mixing": "arithmetic"}):
        compare(
            LennardJones(
                parameters, 8.5, device="cuda", precision=precision, **options
            ),
            LennardJones(parameters, 8.5, **options),
            system,
            precision,
        )
    morse = {
        "Ar": (0.01, 1.4, 3.8),
        "Kr": (0.012, 1.3, 4.0, 7.0),
        ("Ar", "Kr"): (0.011, 1.35, 3.9),
    }
    compare(
        Morse(morse, 8.0, device="cuda", precision=precision, shift=True),
        Morse(morse, 8.0, shift=True),
        system,
        precision,
    )
    # the Uhlenbeck-Ford model, of atoms closer together
    close = shaken(2.6, ("Ar", "Kr"), 6, tilt=0.2, jitter=0.2)
    uf = {"Ar": (0.25, 1.5), "Kr": (0.4, 1.7, 6.5)}
    compare(
        UhlenbeckFord(uf, 6.0, device="cuda", precision=precision, shift=True),
        UhlenbeckFord(uf, 6.0, shift=True),
        close,
        precision,
    )
    # the ZBL repulsion of atoms squeezed together, and on an EAM
    squeezed = shaken(2.6, ("Cu", "Ni"), 6, tilt=0.2, jitter=0.2)
    compare(
        ZBL(["Cu", "Ni"], 1.0, 2.0, device="cuda", precision=precision),
        ZBL(["Cu", "Ni"], 1.0, 2.0),
        squeezed,
        precision,
    )
    compare(
        Overlay([EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision),
                 ZBL(["Cu", "Ni"], 1.0, 2.0, device="cuda", precision=precision)]),
        Overlay([EAM.zhou(["Cu", "Ni"]), ZBL(["Cu", "Ni"], 1.0, 2.0)]),
        squeezed,
        precision,
    )  # fmt: skip


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_uhlenbeck_ford_of_atoms_almost_on_each_other(precision):
    # finite where 1 - exp(-r^2 / sigma^2) rounds to 0 in single precision, as
    # in the ideal gas of a liquid's free energy
    box = mdapy.Box(np.eye(3) * 30.0, pbc=False)
    pair = mdapy.System(
        [[10.0, 10.0, 10.0], [10.0 + 1e-4, 10.0, 10.0]], box, elements=["Ar"] * 2
    )
    r = (10.0 + 1e-4) - 10.0  # 1e-4 as the positions hold it
    result = UhlenbeckFord(
        {"Ar": (0.25, 1.5)}, 6.0, device="cuda", precision=precision
    ).compute(pair, ("energy", "forces"))
    gap = -np.expm1(-(r**2) / 1.5**2)
    # in mixed precision the distance is that of positions in single precision
    tolerance = 1e-12 if precision == "double" else 1e-2
    assert result.energy == pytest.approx(-0.25 * np.log(gap), rel=tolerance)
    assert result.forces[1, 0] == pytest.approx(
        2 * 0.25 / 1.5**2 * (1 - gap) / gap * r, rel=tolerance
    )


def test_atoms_on_the_faces_of_the_box():
    """Atoms on the faces and a hair outside, which the wrap may leave at 1
    by rounding: each must be in the cell where it is."""
    zhou = EAM.zhou(["Cu", "Ni"])
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision="double")
    system = shaken(3.6, ("Cu", "Ni"), 6, tilt=0.2, jitter=0.0)
    fractional = system["positions"] @ np.linalg.inv(system.box.matrix)
    # the same places, through the faces: 0 as a hair below it, or as 1
    on = np.isclose(fractional, 0.0, atol=1e-12)
    assert on.any(axis=0).all()
    fractional[on[:, 0], 0] = -1e-17
    fractional[on[:, 1], 1] = 1.0 - 1e-17
    fractional[on[:, 2], 2] = 1.0
    system = system.with_columns(positions=fractional @ system.box.matrix)
    compare(gpu, zhou, system, "double")


def test_atoms_outside_directions_that_are_not_periodic():
    """A slab with vacuum along z and a cluster, some atoms outside the box
    along the directions that are not periodic."""
    zhou = EAM.zhou(["Cu"])
    gpu = EAM.zhou(["Cu"], device="cuda", precision="double")
    slab = shaken(3.6, ("Cu",), (5, 5, 3), pbc=(True, True, False))
    moved = slab["positions"].copy()
    moved[:20, 2] -= 3.0  # below the box
    slab = slab.with_columns(positions=moved)
    compare(gpu, zhou, slab, "double")
    cluster = shaken(3.6, ("Cu",), 3, pbc=False)
    cluster = cluster.with_box(mdapy.Box(5.0, origin=cluster.box.origin, pbc=False))
    compare(gpu, zhou, cluster, "double")


def test_the_neighbor_list_is_that_of_the_processor():
    system = shaken(3.6, ("Cu",), 6, tilt=0.3, jitter=0.2)
    atoms = cuda.Atoms(len(system))
    atoms.set_species(np.zeros(len(system), dtype=np.int32))
    atoms.set_positions(np.ascontiguousarray(system["positions"]))
    box = system.box
    args = (
        np.ascontiguousarray(box.matrix),
        np.ascontiguousarray(box.origin, dtype=float),
        (True,) * 3,
    )
    neighbors = cuda.Neighbors(5.0, 0.0)
    assert neighbors.update(atoms, *args)
    counts, indices, images = neighbors.get(atoms)
    found = {(i, int(j)) for i in range(len(system)) for j in indices[i, : counts[i]]}
    cpu = NeighborList.build(system, 5.0)
    expected = {
        (i, int(j))
        for i in range(len(system))
        for j in cpu.j[cpu.offsets[i] : cpu.offsets[i + 1]]
    }
    # every pair, and a few more found in single precision within 1e-3 Å
    assert expected <= found
    wider = NeighborList.build(system, 5.002)
    assert found <= {
        (i, int(j))
        for i in range(len(system))
        for j in wider.j[wider.offsets[i] : wider.offsets[i + 1]]
    }
    assert (indices[counts[:, None] <= np.arange(indices.shape[1])] == -1).all()
    # each pair through its image: x_j - x_i + s h, s of -1, 0, 1 by the code,
    # the atoms wrapped into the box
    x = atoms.positions()
    assert (x @ np.linalg.inv(box.matrix) >= -1e-12).all()
    i, k = np.nonzero(np.arange(indices.shape[1]) < counts[:, None])
    code = images[i, k]
    shift = np.stack([code % 3 - 1, code // 3 % 3 - 1, code // 9 - 1], axis=1)
    r = x[indices[i, k]] - x[i] + shift @ box.matrix
    assert (np.linalg.norm(r, axis=1) < 5.002).all()
    unwrapped = x + atoms.images() @ box.matrix
    np.testing.assert_allclose(unwrapped, system["positions"], atol=1e-12)


def test_the_list_is_built_again_when_the_atoms_moved_enough():
    system = shaken(3.6, ("Cu",), 6, jitter=0.0)
    n = len(system)
    atoms = cuda.Atoms(n)
    atoms.set_species(np.zeros(n, dtype=np.int32))
    x = np.ascontiguousarray(system["positions"])
    atoms.set_positions(x)
    h = np.ascontiguousarray(system.box.matrix)
    lo = np.ascontiguousarray(system.box.origin, dtype=float)
    neighbors = cuda.Neighbors(5.0, 1.0)
    assert neighbors.update(atoms, h, lo, (True,) * 3)
    assert not neighbors.update(atoms, h, lo, (True,) * 3)  # nothing moved
    shifted = x.copy()
    shifted[0, 0] += 0.4  # less than half the skin
    atoms.set_positions(shifted)
    assert not neighbors.update(atoms, h, lo, (True,) * 3)
    shifted[1, 0] -= 0.6
    atoms.set_positions(shifted)
    assert neighbors.update(atoms, h, lo, (True,) * 3)
    # moving with the box is not moving: the atoms of a strain of 1e-3
    stretched = shifted @ np.linalg.inv(h) @ (h * 1.001)
    atoms.set_positions(np.ascontiguousarray(stretched))
    assert not neighbors.update(atoms, h * 1.001, lo, (True,) * 3)
    stretched = shifted @ np.linalg.inv(h) @ (h * 1.2)
    atoms.set_positions(np.ascontiguousarray(stretched))
    assert neighbors.update(atoms, h * 1.2, lo, (True,) * 3)
    assert neighbors.builds == 3
    # positions gone wrong are told
    broken = stretched.copy()
    broken[3, 0] = np.nan
    atoms.set_positions(np.ascontiguousarray(broken))
    with pytest.raises(cuda.NotFinite, match="not finite"):
        neighbors.update(atoms, h * 1.2, lo, (True,) * 3)


def test_a_build_under_mpi_leaves_the_atoms_where_they_are():
    """An atom and its ghost must lie on the same side of a face, where the
    caller, who wrapped the atoms, put them; one process has its atoms
    wrapped by the build."""
    system = shaken(3.6, ("Cu",), 6, jitter=0.0)
    n = len(system)
    below = np.ascontiguousarray(system["positions"] - 1e-10)
    h, lo = np.ascontiguousarray(system.box.matrix), np.zeros(3)
    for owned in (None, 500):
        atoms = cuda.Atoms(n)
        atoms.set_species(np.zeros(n, dtype=np.int32))
        atoms.set_positions(below)
        if owned is not None:
            atoms.set_owned(owned)
        cuda.Neighbors(5.0, 1.0).build(atoms, h, lo, (True,) * 3)
        if owned is None:
            assert atoms.positions().min() >= 0.0
        else:
            np.testing.assert_array_equal(atoms.positions(), below)


def test_the_list_of_a_process_and_its_ghosts():
    """Under MPI the atoms of the process alone tell how far the atoms moved:
    its ghosts, atoms of others, stay where they were until those send them
    their places. The strain counts to the reach of the ghosts."""
    system = shaken(3.6, ("Cu",), 6, jitter=0.0)
    n, m = len(system), 500
    atoms = cuda.Atoms(n)
    atoms.set_species(np.zeros(n, dtype=np.int32))
    x = np.ascontiguousarray(system["positions"])
    atoms.set_positions(x)
    atoms.set_owned(m)
    h = np.ascontiguousarray(system.box.matrix)
    lo, open_ = np.zeros(3), (False,) * 3
    neighbors = cuda.Neighbors(5.0, 1.0)
    neighbors.build(atoms, h, lo, open_)

    def stale(strain, own=0.0, others=0.0, **reach):
        """After a strain, with an atom of each kind moved; the ghosts not
        with the box."""
        now = np.ascontiguousarray(h * (1.0 + strain))
        moved = x.copy()
        moved[:m] *= 1.0 + strain
        moved[0, 0] += own
        moved[m, 0] += others
        atoms.set_positions(np.ascontiguousarray(moved))
        return neighbors.stale(atoms, now, lo, open_, **reach)

    # the farthest ghost seems to have moved 0.03 * 21 A from its place
    assert np.linalg.norm(x[m:], axis=1).max() * 0.03 > 0.5
    root = np.sqrt(3.0)  # |m - 1| of a strain of 1 along each vector
    assert not stale(0.03)
    assert not stale(0.03, others=2.0)
    assert not stale(0.03, own=0.5 * (0.99 - 6.0 * 0.03 * root))
    assert stale(0.03, own=0.5 * (1.01 - 6.0 * 0.03 * root))
    assert not stale(0.99 / (6.0 * root)) and stale(1.01 / (6.0 * root))
    assert not stale(0.99 / (11.0 * root), ghosts=11.0)
    assert stale(1.01 / (11.0 * root), ghosts=11.0)
    assert not stale(0.99 / (6.0 * root), ghosts=3.0)  # the list needs its own
    assert neighbors.builds == 1


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("repeat", [3, 6])  # images of the box, and cells
def test_nep_between_two_builds(tmp_path, precision, repeat):
    """NEP keeps pairs of its own from each build of the list: pairs that come
    within the cutoffs or leave them before the next one, in a box that changes
    shape, the first computation after the atoms moved, other species."""
    path = write_nep(tmp_path / "nep.txt", zbl="universal", cutoffs=((5.0, 3.6),))
    system = shaken(3.6, ("Cu", "Ni"), repeat, jitter=0.05)
    n, h = len(system), np.ascontiguousarray(system.box.matrix)
    lo, pbc = np.zeros(3), (True,) * 3
    x = np.asarray(system["positions"])
    x = x - np.floor(x @ np.linalg.inv(h)) @ h  # as a build of the list puts them
    kinds = np.array([("Cu", "Ni").index(e) for e in system["element"]], dtype=np.int32)
    gpu = NEP(path, device="cuda", precision=precision)._on_device.potential
    late = NEP(path, device="cuda", precision=precision)._on_device.potential
    cpu = NEP(path)
    atoms, neighbors = cuda.Atoms(n), cuda.Neighbors(gpu.cutoff, 1.0)

    def check(potential, x, h, kinds):
        atoms.set_species(kinds)
        atoms.set_positions(np.ascontiguousarray(x))
        neighbors.update(atoms, h, lo, pbc)
        potential.compute(atoms, neighbors, h, lo, pbc, True, True, True)
        names = [("Cu", "Ni")[k] for k in kinds]
        moved = mdapy.System(x, mdapy.Box(h), elements=names)
        wanted = cpu.compute(moved, ALL)
        for name, found in (
            ("forces", atoms.forces()),
            ("atomic_energies", atoms.energies()),
            ("atomic_virials", atoms.virials()),
        ):
            y = getattr(wanted, name)
            scale = TOLERANCE[precision] * np.abs(y).max()
            np.testing.assert_allclose(
                found.reshape(y.shape), y, rtol=0, atol=scale, err_msg=name
            )

    def within(x, h, cutoff):
        d = x[None] - x[:, None]
        d -= np.round(d @ np.linalg.inv(h)) @ h
        return np.linalg.norm(d, axis=2) < cutoff

    check(gpu, x, h, kinds)
    # each atom by at most 0.45 A, the box sheared a little
    rng = np.random.default_rng(3)
    step = rng.normal(size=(n, 3))
    step *= 0.45 / np.linalg.norm(step, axis=1)[:, None]
    strain = np.eye(3)
    strain[1, 0] = 0.01
    turned = np.ascontiguousarray(h @ strain)
    after = (x @ strain) + step
    for cutoff in (3.6, 5.0):
        before, now = within(x, h, cutoff), within(after, turned, cutoff)
        assert (before & ~now).any() and (now & ~before).any()
    check(gpu, after, turned, kinds)
    check(late, after, turned, kinds)
    # back, and on to the other side
    check(late, 2 * (x @ strain) - after, turned, kinds)
    check(gpu, x, h, kinds)
    check(gpu, x, h, 1 - kinds)
    check(gpu, x, h, np.zeros(n, dtype=np.int32))
    assert neighbors.builds == 1


MIRAP_FILES = Path(__file__).parents[1] / "calculators" / "mirap_files"


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("name", ["plain", "one_message"])
def test_mirap_tells_a_list_kept_past_its_skin(precision, name):
    """MIRAP places the pairs of each atom at the builds of the list, as
    many as any atom has within its cutoffs and the skin. Atoms moved past
    the skin under a list kept on purpose have more: the computation writes
    no more than the places, and check raises rather than the numbers
    passing."""
    system = shaken(3.52, ("Ni",), 5, jitter=0.0)
    n = len(system)
    potential = cuda.make_mirap(str(MIRAP_FILES / f"{name}.txt"), [], [], precision)
    atoms = cuda.Atoms(n)
    atoms.set_species(np.full(n, 2, dtype=np.int32))  # Ni of Cr Co Ni
    x = np.ascontiguousarray(system["positions"])
    atoms.set_positions(x)
    h = np.ascontiguousarray(system.box.matrix)
    lo = np.ascontiguousarray(system.box.origin, dtype=float)
    pbc = (True,) * 3
    neighbors = cuda.Neighbors(potential.cutoff, 1.0)
    assert neighbors.update(atoms, h, lo, pbc)
    potential.compute(atoms, neighbors, h, lo, pbc, True, False, False)
    potential.check()
    # 0.7 times as far from the centre: the fifth shell, 5.6 A, listed within
    # the cutoff and the skin, comes within the angular cutoff, 4 A
    centre = lo + 0.5 * h.sum(axis=0)
    atoms.set_positions(np.ascontiguousarray(centre + 0.7 * (x - centre)))
    potential.compute(atoms, neighbors, h, lo, pbc, True, False, False)
    with pytest.raises(RuntimeError, match="more pairs"):
        potential.check()
    potential.check()  # told once
    # the list built again, the atoms fit
    assert neighbors.update(atoms, h, lo, pbc)
    potential.compute(atoms, neighbors, h, lo, pbc, True, False, False)
    potential.check()
    assert np.isfinite(atoms.forces()).all()


@pytest.mark.parametrize("name", ["plain", "two_messages"])
def test_mirap_tells_atoms_at_one_place(name):
    """In mixed precision the forces are sums of integers, which hold no infinite
    number: two atoms at the same place are told, and the next step is right. On
    AMD GPUs they are sums of floating-point numbers, and are no numbers there."""
    potential = MIRAP(MIRAP_FILES / f"{name}.txt", device="cuda", precision="mixed")
    system = shaken(3.56, ("Cr", "Co", "Ni"), 3)
    before = potential.compute(system, ("forces",)).forces
    x = np.array(system["positions"])
    x[1] = x[0]
    clash = system.with_columns(positions=x)
    if cuda.__name__.endswith("_hip"):
        assert np.isnan(potential.compute(clash, ("forces",)).forces[:2]).all()
    else:
        with pytest.raises(RuntimeError, match="same place"):
            potential.compute(clash, ("forces",))
    assert np.array_equal(potential.compute(system, ("forces",)).forces, before)


TIER_S = MIRAP_FILES / "tier_s.txt"


def generated_readouts(path):
    """The generated readouts mixed precision runs for the model file, by
    layer ("" where none); skips the test where the build or the driver has
    none."""
    names = cuda._mirap_generated_readouts(str(path))
    if not names:
        pytest.skip("no generated MIRAP readouts in this build or under this driver")
    return names


def test_mirap_generated_readouts_serve_their_programs(tmp_path, monkeypatch):
    """A generated readout serves the program it was generated from with the
    weights of its terms, which it holds as constants: a model of the
    descriptor of the S tier matches whatever its other weights, the weight
    of one term changed it does not, nor do other programs; none with
    MDAPY_MIRAP_READOUTS=0."""
    assert generated_readouts(TIER_S) == ["s"]
    assert generated_readouts(MIRAP_FILES / "plain.txt") == [""]
    assert generated_readouts(MIRAP_FILES / "two_messages.txt") == ["", "", ""]
    lines = TIER_S.read_text().splitlines()

    def scaled(name, k, word):
        """The model file with word `word` of line k 1.5 times as large."""
        edited = list(lines)
        words = edited[k].split()
        words[word] = repr(1.5 * float(words[word]))
        edited[k] = " ".join(words)
        path = tmp_path / name
        path.write_text("\n".join(edited) + "\n")
        return path

    gram = next(k for k, line in enumerate(lines) if line.startswith("gram ")) + 1
    mix = next(k for k, line in enumerate(lines) if line.startswith("mix 1 "))
    # the weight of the first term of the first Gram block: another program
    assert generated_readouts(scaled("term.txt", gram, 2)) == [""]
    # a coefficient of the mixing of degree 1: a weight the readout reads
    assert generated_readouts(scaled("mixing.txt", mix, 3)) == ["s"]
    monkeypatch.setenv("MDAPY_MIRAP_READOUTS", "0")
    assert generated_readouts(TIER_S) == [""]


def mirap_cpu(path, system, species):
    """Energies, forces and virials of each atom on the processor."""
    model = _native.read_mirap(str(path))
    positions = np.ascontiguousarray(system["positions"])
    matrix = np.ascontiguousarray(system.box.matrix)
    nl = NeighborList.build(system, model.cutoff)
    with nl._reading():
        lists = nl.offsets, nl.j, nl.shifts, True, None, None, nl._reverse()
        return _native.compute_mirap(model, species, positions, matrix, *lists)


def mirap_gpu(path, precision, system, species):
    """Energies, forces and virials of each atom of the MIRAP model file;
    computed again without the energies, the forces and virials the same."""
    potential = cuda.make_mirap(str(path), [], [], precision)
    atoms = cuda.Atoms(len(system))
    atoms.set_species(species)
    atoms.set_positions(np.ascontiguousarray(system["positions"]))
    h = np.ascontiguousarray(system.box.matrix)
    lo = np.ascontiguousarray(system.box.origin, dtype=float)
    pbc = (True,) * 3
    neighbors = cuda.Neighbors(potential.cutoff, 1.0)
    neighbors.update(atoms, h, lo, pbc)
    potential.compute(atoms, neighbors, h, lo, pbc, True, True, True)
    potential.check()
    energies, forces = atoms.energies().copy(), atoms.forces().copy()
    virials = atoms.virials().copy().reshape(-1, 3, 3)
    # the energies left out where not asked for, the rest the same bits
    potential.compute(atoms, neighbors, h, lo, pbc, False, True, True)
    with pytest.raises(RuntimeError, match="no energies"):
        atoms.energies()
    assert np.array_equal(atoms.forces(), forces)
    assert np.array_equal(atoms.virials().reshape(-1, 3, 3), virials)
    # without the virials of the atoms the forces may be gathered another way: the
    # same to rounding, and the same bits again and with the virial
    alone = []
    for virial in (False, False, True):
        potential.compute(atoms, neighbors, h, lo, pbc, False, virial, False)
        potential.check()
        alone.append(atoms.forces().copy())
        assert np.array_equal(alone[-1], alone[0])
    scale = TOLERANCE[precision] * np.abs(forces).max()
    np.testing.assert_allclose(alone[0], forces, rtol=0, atol=scale)
    scale = VIRIAL[precision] * np.abs(virials).sum(axis=0).max()
    total = np.array(atoms.total_virial()).reshape(3, 3)
    np.testing.assert_allclose(total, virials.sum(axis=0), rtol=0, atol=scale)
    return energies, forces, virials


def test_mirap_generated_readout_against_the_general_one(monkeypatch):
    """Mixed precision with the generated readout of the S tier and with the
    general one (MDAPY_MIRAP_READOUTS=0), each against double precision on
    the processor, atom by atom."""
    assert generated_readouts(TIER_S) == ["s"]
    elements = ("Cr", "Co", "Ni")
    system = shaken(3.56, elements, 5, tilt=0.3)
    species = np.array([elements.index(e) for e in system["element"]], dtype=np.int32)
    expected = mirap_cpu(TIER_S, system, species)
    generated = mirap_gpu(TIER_S, "mixed", system, species)
    monkeypatch.setenv("MDAPY_MIRAP_READOUTS", "0")
    general = mirap_gpu(TIER_S, "mixed", system, species)
    for name, a, b, c in zip(
        ("energies", "forces", "virials"), generated, general, expected
    ):
        scale = TOLERANCE["mixed"] * np.abs(c).max()
        np.testing.assert_allclose(
            a, c, rtol=0, atol=scale, err_msg=f"generated {name}"
        )
        np.testing.assert_allclose(b, c, rtol=0, atol=scale, err_msg=f"general {name}")


# mirap's promise for mixed precision: the energies of the atoms to 1e-5 eV,
# the forces to 1e-4 eV/Å of double precision
MIRAP_MIXED = {"atomic_energies": 1e-5, "forces": 1e-4}


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize(
    "name",
    [
        "plain",
        "per_type_cutoffs",
        "zbl_takeover",
        "experts",
        "one_message",
        "two_messages",
        "tier_s",
    ],
)
def test_mirap(precision, name):
    """The calculator on the GPU against the processor, for systems of all
    the elements of the model and of some, the model built for each."""
    path = MIRAP_FILES / f"{name}.txt"
    gpu, cpu = MIRAP(path, device="cuda", precision=precision), MIRAP(path)
    heat = cpu._heat_flux
    for elements, tilt in ((("Cr", "Co", "Ni"), 0.0), (("Ni", "Cr"), 0.3)):
        system = shaken(3.56, elements, 5, tilt=tilt)
        if precision == "double":
            compare(gpu, cpu, system, precision, heat)
            continue
        a, b = gpu.compute(system, ALL), cpu.compute(system, ALL)
        for key, tolerance in MIRAP_MIXED.items():
            np.testing.assert_allclose(
                getattr(a, key), getattr(b, key), rtol=0, atol=tolerance, err_msg=key
            )
        # the same bits again
        again = gpu.compute(system, ALL)
        assert np.array_equal(again.forces, a.forces)
        assert np.array_equal(again.atomic_energies, a.atomic_energies)


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("generated", [True, False])
@pytest.mark.parametrize(
    "name", ["plain", "per_type_cutoffs", "zbl_takeover", "experts", "tier_s"]
)
def test_mirap_of_the_atoms_of_a_process(monkeypatch, precision, generated, name):
    """The first atoms owned and the others ghosts, as under MPI: the energies
    of the owned, and the forces and virials of their sum on every atom, those
    of the processor, with the virials and without. Before each, all the atoms
    of another system computed with the same buffers, whose values left in
    them are none of these."""
    if not generated:
        monkeypatch.setenv("MDAPY_MIRAP_READOUTS", "0")
    path, elements = MIRAP_FILES / f"{name}.txt", ("Cr", "Co", "Ni")
    system = shaken(3.56, elements, 5, tilt=0.3)
    model = _native.read_mirap(str(path))
    species = np.array(
        [list(model.names).index(e) for e in system["element"]], dtype=np.int32
    )
    positions = np.ascontiguousarray(system["positions"])
    h, lo = np.ascontiguousarray(system.box.matrix), np.zeros(3)
    nl = NeighborList.build(system, model.cutoff)
    potential = cuda.make_mirap(str(path), [], [], precision)
    assert potential.thin and potential.reverse and potential.gathered
    other = shaken(3.4, elements, 5, tilt=0.3, seed=7)["positions"]
    other = np.ascontiguousarray(other)

    def compute(x, owned, virial, atomic):
        atoms = cuda.Atoms(len(x))
        atoms.set_species(species)
        atoms.set_positions(x)
        atoms.wrap(h, lo, (True,) * 3)
        atoms.set_owned(owned)
        neighbors = cuda.Neighbors(potential.cutoff, 1.0)
        neighbors.update(atoms, h, lo, (True,) * 3)
        potential.compute_stage(
            0, atoms, neighbors, h, lo, (True,) * 3, True, virial, atomic
        )
        potential.check()
        return atoms

    bound = {"double": (1e-10, 1e-10), "mixed": (1e-5, 1e-4)}[precision]
    for owned in (len(system), 200, 1, 0):
        energies, forces, virials = _native.compute_mirap(
            model, species, positions, h, nl.offsets, nl.j, nl.shifts, centers=owned
        )
        for virial, atomic in ((True, True), (True, False), (False, False)):
            compute(other, len(system), True, True)
            atoms = compute(positions, owned, virial, atomic)
            np.testing.assert_allclose(
                atoms.energies()[:owned], energies[:owned], rtol=0, atol=bound[0]
            )
            np.testing.assert_allclose(atoms.forces(), forces, rtol=0, atol=bound[1])
            if atomic:
                got = atoms.virials().reshape(-1, 3, 3)
                np.testing.assert_allclose(got, virials, rtol=0, atol=5 * bound[1])
            elif virial and owned == len(system):  # else the ghosts have parts of it
                got = np.array(atoms.total_virial()).reshape(3, 3)
                np.testing.assert_allclose(
                    got, virials.sum(axis=0), rtol=0, atol=len(system) * bound[1]
                )


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("name", ["zbl_takeover", "one_message", "two_messages"])
@pytest.mark.parametrize("size, apart", [(2, False), (3, False), (4, True)])
def test_mirap_messages_between_processes(monkeypatch, precision, name, size, apart):
    """The atoms split among threads that stand in for processes, on one GPU,
    ghosts within the cutoff: the features of the message layers go to the
    ghosts and dE / dh back, and the energies, the forces and the virials of
    every atom are those of the atoms whole, with the virials and without, and
    the virial alone, for which the ghosts send less, is theirs too.
    apart: two crystals, so that two of four processes hold ghosts alone.
    Before each, another system computed with the same buffers."""
    from simulation import processes

    from mdapy.simulation._domain_device import DomainDeviceAtoms

    monkeypatch.setenv("MDAPY_GPU_AWARE_MPI", "0")
    path, elements = MIRAP_FILES / f"{name}.txt", ("Cr", "Co", "Ni")

    def make():
        return MIRAP(path, device="cuda", precision=precision)

    def build(a, seed):
        if not apart:
            return shaken(a, elements, (5, 5, 6), tilt=0.2, seed=seed)
        one = shaken(a, elements, (3, 4, 4), seed=seed)
        x, side = one["positions"] + 1.0, one.box.matrix[1, 1] + 2.0
        both = np.concatenate([x, x + [0.0, side, side]])
        h = np.diag([one.box.matrix[0, 0] + 2.0, 2 * side, 2 * side])
        return mdapy.System(both, mdapy.Box(h, pbc=(False,) * 3)).with_columns(
            element=list(one["element"]) * 2
        )

    system, other = build(3.56, 0), build(3.4, 7)
    whole = make().compute(system, ALL)

    def split(rank):
        potential, out = make(), []
        for each, virial in (
            (other, True),
            (system, True),
            (other, True),
            (system, False),
        ):
            count = len(each)
            atoms = DomainDeviceAtoms(
                processes.world(), potential, each, np.array(each["positions"]),
                np.zeros((count, 3)), np.ones(count), 1.0, None, None, each.box,
            )  # fmt: skip
            assert atoms._bricks.reach == pytest.approx(potential.cutoff + 1.0)
            energy, total = atoms.compute(each.table, each.box, True, virial)
            m, held = atoms._local, atoms._atoms
            parts = held.energies()[:m].copy(), held.forces()[:m].copy()
            own = None
            if virial:  # those of the atoms, with the heat flux alone
                atoms._evaluate(atoms._potential, atoms._sub_box, True, True, True)
                own = held.virials()[:m].copy()
                np.testing.assert_allclose(held.forces()[:m], parts[1], atol=1e-4)
            out.append((energy, atoms._ids, *parts, own, total))
        return out[1], out[3]

    parts = processes.run(size, split, monkeypatch)
    held = [len(part[0][1]) for part in parts]
    assert sum(held) == len(system) and (min(held) == 0) == apart
    bound = {"double": 1e-10, "mixed": 5e-5}[precision]
    for k in range(2):
        ids = np.concatenate([part[k][1] for part in parts])
        wanted = [whole.atomic_energies, whole.forces, whole.atomic_virials]
        for column, values in enumerate(wanted[: 3 - k], start=2):
            got = np.concatenate([part[k][column] for part in parts])
            np.testing.assert_allclose(
                got.reshape(values[ids].shape), values[ids], rtol=0, atol=bound
            )
        assert parts[0][k][0] == pytest.approx(whole.energy, abs=bound * len(system))
    np.testing.assert_allclose(
        parts[0][0][5], whole.virial, rtol=0, atol=bound * len(system)
    )
    # and the processor's in double precision, for what both ways on the GPU share
    exact, ids = (
        MIRAP(path).compute(system, ALL),
        np.concatenate([p[0][1] for p in parts]),
    )
    bound = {"double": 1e-9, "mixed": 2e-4}[precision]
    wanted = (exact.atomic_energies, exact.forces, exact.atomic_virials)
    for column, values in enumerate(wanted, start=2):
        got = np.concatenate([part[0][column] for part in parts])
        np.testing.assert_allclose(
            got.reshape(values[ids].shape), values[ids], rtol=0, atol=bound
        )


def strained_boxes():
    """Of a model with message layers: a slanted box, one thinner than the
    cutoff, whose atoms meet others through several images, and a slab."""
    elements = ("Cr", "Co", "Ni")
    return {
        "slanted": shaken(3.56, elements, (3, 3, 4), tilt=0.3),
        "thin": shaken(3.56, elements, (1, 1, 4), tilt=0.2),
        "slab": shaken(3.56, elements, (3, 3, 2), pbc=(True, True, False)),
    }


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("name", ["zbl_takeover", "one_message", "two_messages"])
@pytest.mark.parametrize("kind", ["slanted", "thin", "slab"])
def test_mirap_virial_with_those_of_the_atoms_and_without(precision, name, kind):
    """The virial alone, for which a message layer leaves out what moves
    shares between atoms, is the sum of the virials of the atoms, and the
    processor's; the energy and the forces are the same bits as without a
    virial, and those with the virials of the atoms the same to rounding."""
    path, system = MIRAP_FILES / f"{name}.txt", strained_boxes()[kind]
    potential = MIRAP(path, device="cuda", precision=precision)
    alone = potential.compute(system, ("energy", "forces", "virial"))
    bare = potential.compute(system, ("energy", "forces"))
    assert alone.energy == bare.energy and np.array_equal(alone.forces, bare.forces)
    each = potential.compute(system, ALL)
    assert alone.energy == each.energy
    scale = TOLERANCE[precision] * np.abs(each.forces).max()
    np.testing.assert_allclose(alone.forces, each.forces, rtol=0, atol=scale)
    exact = MIRAP(path).compute(system, ("virial",)).virial
    scale = VIRIAL[precision] * np.abs(each.atomic_virials).sum(axis=0).max()
    for other in (each.virial, each.atomic_virials.sum(axis=0), exact):
        np.testing.assert_allclose(alone.virial, other, rtol=0, atol=scale)


@pytest.mark.parametrize("name", ["one_message", "two_messages"])
@pytest.mark.parametrize("kind", ["slanted", "thin", "slab"])
def test_mirap_virial_is_the_slope_of_the_energy(name, kind):
    """The virial alone against differences of the energy under strain, in
    double precision, of all nine components."""
    system = strained_boxes()[kind]
    potential = MIRAP(MIRAP_FILES / f"{name}.txt", device="cuda", precision="double")
    box, x = system.box, np.asarray(system["positions"])
    step, slopes = 1e-4, np.zeros((3, 3))

    def energy(a, b, by):
        strain = np.eye(3)
        strain[a, b] += by
        moved = mdapy.System(
            x @ strain, mdapy.Box(box.matrix @ strain, box.origin @ strain, box.pbc)
        ).with_columns(element=system["element"])
        return potential.compute(moved, ("energy",)).energy

    for a in range(3):
        for b in range(3):
            near = energy(a, b, step) - energy(a, b, -step)
            far = energy(a, b, 2 * step) - energy(a, b, -2 * step)
            slopes[a, b] = -(8 * near - far) / (12 * step)
    virial = potential.compute(system, ("virial",)).virial
    assert np.abs(virial).max() > 1.0
    # what is left are the pairs that cross the cutoff between the strains
    np.testing.assert_allclose(virial, slopes, rtol=0, atol=2e-6)


def potential_and_its_shares(folder, name):
    """A potential of the device with a system and its species, and whether it
    gives the virials of the atoms with the virial alone."""
    on = {"device": "cuda", "precision": "double"}
    if name in ("plain", "one_message", "two_messages"):
        potential = cuda.make_mirap(str(MIRAP_FILES / f"{name}.txt"), [], [], "double")
        return potential, *mirap_system(), name != "one_message"
    if name == "EAM":
        elements, always = ("Cu",), True
        calculator, system = EAM.zhou(["Cu"], **on), shaken(3.6, elements, 5)
    elif name == "Tersoff":
        elements, always = ("Si", "C"), False
        path = write_tersoff(folder / "SiC.tersoff", elements)
        calculator, system = Tersoff(path, **on), diamond(elements, a=4.4, repeat=4)
    else:
        elements, always = ("Si", "Ge"), False
        path = write_sw(folder / "SiGe.sw", elements)
        calculator, system = StillingerWeber(path, **on), diamond(elements, repeat=4)
        if name == "an overlay of both kinds":
            calculator = Overlay([ZBL(elements, 1.0, 3.0, **on), calculator])
    names = list(calculator.elements)
    species = np.array([names.index(e) for e in system["element"]], dtype=np.int32)
    return calculator._on_device.potential, system, species, always


@pytest.mark.parametrize(
    "name",
    [
        "EAM",
        "plain",
        "one_message",
        "two_messages",
        "Stillinger-Weber",
        "Tersoff",
        "an overlay of both kinds",
    ],
)
def test_virials_of_the_atoms_only_where_computed(tmp_path, name):
    """After the virial alone, nobody reads as the virials of the atoms what
    only sums to it: neither they, nor the field of HNEMD, nor the heat flux.
    After the virials of the atoms the virial alone is the same bits as
    before them."""
    potential, system, species, always = potential_and_its_shares(tmp_path, name)
    atoms = cuda.Atoms(len(system))
    atoms.set_species(species)
    atoms.set_positions(np.ascontiguousarray(system["positions"]))
    atoms.set_velocities(np.ones((len(system), 3)))
    h, lo = np.ascontiguousarray(system.box.matrix), np.zeros(3)
    rest = (h, lo, (True,) * 3)
    neighbors = cuda.Neighbors(7.0, 1.0)
    neighbors.update(atoms, *rest)
    field, totals = np.array([0.1, 0.0, 0.0]), []
    for _ in range(2):
        potential.compute(atoms, neighbors, *rest, True, True, False)
        totals.append(np.array(atoms.total_virial()))
        if not always:
            for read, words in (
                (atoms.virials, "no virials of the atoms"),
                (lambda: atoms.push(field), "virials of each atom"),
                (lambda: atoms.drive(field), "virials of each atom"),
                (atoms.heat_flux, "virials of each atom"),
            ):
                with pytest.raises(RuntimeError, match=words):
                    read()
        potential.compute(atoms, neighbors, *rest, True, True, True)
        each = atoms.virials().reshape(-1, 3, 3).copy()
        size = 1e-12 * np.abs(each).sum(axis=0).max()
        np.testing.assert_allclose(each.sum(axis=0), totals[-1], rtol=0, atol=size)
        potential.compute_heat(atoms, neighbors, *rest)
        atoms.heat_flux()
        atoms.push(field)
    assert np.array_equal(*totals)


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_mirap_after_a_smaller_model_is_made(monkeypatch, precision):
    """Models share their kernels: the one made last, whose moments need less
    shared memory, leaves the first what it needs."""
    monkeypatch.setenv("MDAPY_MIRAP_READOUTS", "0")
    system = shaken(3.56, ("Cr", "Co", "Ni"), 5)
    large = MIRAP(TIER_S, device="cuda", precision=precision)
    before = large.compute(system, ALL)
    small = MIRAP(MIRAP_FILES / "plain.txt", device="cuda", precision=precision)
    small.compute(system, ALL)
    after = large.compute(system, ALL)
    for key in ("atomic_energies", "forces", "atomic_virials"):
        assert np.array_equal(getattr(after, key), getattr(before, key))


def mirap_system():
    elements = ("Cr", "Co", "Ni")
    system = shaken(3.56, elements, 5, tilt=0.3)
    species = [elements.index(e) for e in system["element"]]
    return system, np.array(species, dtype=np.int32)


def same_values(a, b):
    for one, two in zip(a, b, strict=True):
        scale = TOLERANCE["double"] * np.abs(two).max()
        np.testing.assert_allclose(one, two, rtol=0, atol=scale)


# channels of the degrees, ranks of the probes and neurons: of values that fit
# in the shared memory of a block with 32 atoms in double precision, 71 kB, and
# not on every device, 121 kB; and of values that just fit in 96 kB with 32 atoms
# and with 16, whose features are staged in many parts; and many neurons, whose
# products take the tensor cores of the devices that have them, in blocks that
# the numbers of neurons fill only in part
SIZES = {
    "fits": ((8, 12, 8, 6, 4), (4, 4, 3, 3), (16,)),
    "large": ((32, 20, 16, 12, 8), (10, 6, 4, 3), (40, 32, 24)),
    "neurons": ((32, 20, 16, 12, 8), (10, 6, 4, 3), (384, 200, 129)),
    "most of 32": ((32, 24, 16, 10, 6), (3, 2, 1, 1), (16,)),
    "most of 16": ((32, 16, 16, 16, 16), (11, 11, 12, 11), (16,)),
}


@pytest.mark.parametrize("size", SIZES)
def test_mirap_of_many_moments(tmp_path, size):
    path = write_mirap(tmp_path / "model.txt", *SIZES[size])
    system, species = mirap_system()
    same_values(
        mirap_gpu(path, "double", system, species), mirap_cpu(path, system, species)
    )


# message layers of the shape of the released model, with kernels of their own in
# mixed precision, and of others, all with the local part of "fits"
MESSAGES = {
    "messages": [{"widths": (64, 32, 16, 16)}, {"widths": (33, 7, 16), "basis": 4}],
    "wide messages": [{"widths": (32, 16, 24)}, {"widths": (12, 8, 6, 4, 4)}],
}


def model_of_many_atoms(folder, name):
    if name in SIZES:
        return write_mirap(folder / "model.txt", *SIZES[name])
    if name in MESSAGES:
        return write_mirap(
            folder / "model.txt", *SIZES["fits"], messages=MESSAGES[name]
        )
    path = MIRAP_FILES / f"{name}.txt"
    if name == "message_takeover":
        # one_message with the short-range part of zbl_takeover
        lines = (MIRAP_FILES / "zbl_takeover.txt").read_text().splitlines()
        more = [line for line in lines if line.split()[0] in ("zbl", "takeover")]
        text = (MIRAP_FILES / "one_message.txt").read_text().splitlines()
        path = folder / "model.txt"
        path.write_text("\n".join([*text[:-1], *more, text[-1]]) + "\n")
    return path


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize(
    "name",
    [
        *("zbl_takeover", "tier_s", "two_messages", "message_takeover"),
        *("large", "neurons", "messages", "wide messages"),
    ],
)
def test_mirap_of_many_atoms(tmp_path, precision, name):
    """The kernels for many atoms: a crystal repeated until its atoms are many
    for any device, each with the values of the processor for the crystal
    alone. (The other systems here are of few, which others compute; the depth
    of the products of large and neurons is cut in slices for few.)"""
    path = model_of_many_atoms(tmp_path, name)
    system, species = mirap_system()
    repeat = (3, 3, 3)  # 13 500 atoms
    many = replicate(system, repeat)
    copies = math.prod(repeat)
    expected = mirap_cpu(path, system, species)
    for one, other in ((system, 1), (many, copies)):
        got = mirap_gpu(path, precision, one, np.tile(species, other))
        for a, b in zip(got, expected, strict=True):
            scale = TOLERANCE[precision] * np.abs(b).max()
            b = np.tile(b, (other,) + (1,) * (b.ndim - 1))
            np.testing.assert_allclose(a, b, rtol=0, atol=scale)
        for a, b in zip(got, mirap_gpu(path, precision, one, np.tile(species, other))):
            assert np.array_equal(a, b)


MAGNETIC = ["magnetic", "magnetic_message", "magnetic_wide"]


def magnetic_system(elements, repeat=5, tilt=0.0, seed=4):
    """A shaken crystal whose atoms have moments of 0.3 to 2.5 Bohr magnetons
    along any direction, one in seven none."""
    system = shaken(3.56, elements, repeat, tilt=tilt)
    rng = np.random.default_rng(seed)
    moments = rng.normal(size=(len(system), 3))
    moments *= rng.uniform(0.3, 2.5, len(system))[:, None] / np.linalg.norm(
        moments, axis=1, keepdims=True
    )
    moments[::7] = 0.0
    return system.with_columns(magmoms=moments)


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("name", MAGNETIC)
def test_magnetic_mirap(precision, name):
    """A magnetic model on the GPU against the processor, mforces too, with
    the elements of the model and with some; the same bits again."""
    path = MIRAP_FILES / f"{name}.txt"
    gpu, cpu = MIRAP(path, device="cuda", precision=precision), MIRAP(path)
    wanted = (*ALL, "mforces")
    for elements, tilt in ((("Cr", "Co", "Ni"), 0.0), (("Ni", "Cr"), 0.3)):
        system = magnetic_system(elements, tilt=tilt)
        a, b = gpu.compute(system, wanted), cpu.compute(system, wanted)
        for key in ("atomic_energies", "forces", "atomic_virials", "mforces"):
            got, expected = getattr(a, key), getattr(b, key)
            scale = np.abs(expected).max()
            np.testing.assert_allclose(
                got, expected, rtol=0, atol=TOLERANCE[precision] * scale, err_msg=key
            )
        again = gpu.compute(system, wanted)
        for key in ("atomic_energies", "forces", "mforces"):
            assert np.array_equal(getattr(again, key), getattr(a, key)), key


@pytest.mark.parametrize("team", [32, 16, 0])
@pytest.mark.parametrize(
    "name", ["experts", "two_messages", "tier_s", "magnetic", "magnetic_message"]
)
def test_mirap_readouts_by_teams(monkeypatch, name, team):
    """Double precision with readouts by teams of 32 atoms, of 16, and by a
    thread for each atom, of the local descriptor and of message layers; those
    of the moments add to what they wrote."""
    make, teams = cuda.make_mirap, []

    def make_mirap(*args):
        teams.append(team)
        return make(*args, team=team)

    monkeypatch.setattr(cuda, "make_mirap", make_mirap)
    path, system = MIRAP_FILES / f"{name}.txt", mirap_system()[0]
    keys = ["atomic_energies", "forces", "atomic_virials"]
    if name in MAGNETIC:
        system = magnetic_system(("Cr", "Co", "Ni"), tilt=0.3)
        keys.append("mforces")
    gpu = MIRAP(path, device="cuda", precision="double").compute(system, keys)
    assert teams and set(teams) == {team}
    cpu = MIRAP(path).compute(system, keys)
    same_values([getattr(gpu, k) for k in keys], [getattr(cpu, k) for k in keys])


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("name", MAGNETIC)
def test_magnetic_mirap_fields_follow_the_atoms(name, precision):
    """The fields computed with the atoms at rest, where the geometry is kept
    from the computation before, and after the atoms, the box, the elements or
    the moments changed, each alone, are those of a potential that saw nothing
    before, and those of the processor."""
    system = magnetic_system(("Cr", "Co", "Ni"))
    n = len(system)
    path, elements = str(MIRAP_FILES / f"{name}.txt"), ("Cr", "Co", "Ni")
    species = np.array([elements.index(e) for e in system["element"]], dtype=np.int32)
    # the experts of a model are merged for the composition, the same at each step
    amount = np.bincount(species, minlength=3).tolist() if "message" in name else []
    lo, pbc = np.ascontiguousarray(system.box.origin, dtype=float), (True,) * 3
    h = np.array(system.box.matrix)
    size = np.diag(h)
    # inside the box, where a list does not wrap them: a change of the box alone
    # leaves them where they are
    x = np.ascontiguousarray(np.mod(np.array(system["positions"]) - lo, size) + lo)
    moments = np.array(system["magmoms"])
    sizes = np.linalg.norm(moments, axis=1)
    has = sizes > 0
    e = np.zeros_like(moments)
    e[has] = moments[has] / sizes[has, None]

    def made():
        potential = cuda.make_mirap(path, [], amount, precision)
        assert potential.magnetic
        return potential, cuda.Atoms(n), cuda.Neighbors(potential.cutoff, 1.0), {}

    def state(potential, atoms, neighbors, held, x, h, e, kinds, forces):
        # only what differs is set: each change alone has to be seen
        if held.get("species") is not kinds:
            atoms.set_species(kinds)
        if held.get("x") is not x:
            atoms.set_positions(x)
        held.update(species=kinds, x=x)
        atoms.set_spins(np.ascontiguousarray(e), sizes, has.astype(float))
        neighbors.update(atoms, np.ascontiguousarray(h), lo, pbc)
        rest = (np.ascontiguousarray(h), lo, pbc)
        if forces:
            potential.compute(atoms, neighbors, *rest, True, True, True)
        potential.fields(atoms, neighbors, *rest)
        first = atoms.spin_fields().copy()
        potential.compute(atoms, neighbors, *rest, True, True, True)
        return first, atoms.forces().copy(), atoms.virials().copy()

    kept, processor = made(), MIRAP(path)
    turned = e[:, [1, 2, 0]]
    near = x + np.random.default_rng(7).normal(0, 0.02, x.shape)  # within the skin
    leaves = (near < lo) | (near >= lo + size)  # a wrap would build the list again
    near[leaves] = x[leaves]
    wide = h * np.array([1.0, 1.0, 1.003])
    other = np.roll(species, 1).astype(np.int32)
    steps = [
        (x, h, e, species),
        (x, h, turned, species),  # the moments alone
        (near, h, turned, species),  # the atoms alone
        (near, wide, turned, species),  # the box alone
        (near, wide, turned, other),  # the elements alone
        (1.004 * near, 1.004 * wide, turned, other),
        (x, h, e, species),
    ]
    tolerance = 1e-11 if precision == "double" else 2e-5
    for step, (at, box, spins, kinds) in enumerate(steps):
        got = state(*kept, at, box, spins, kinds, forces=step % 2 == 0)
        fresh = state(*made(), at, box, spins, kinds, forces=False)
        for a, b in zip(got, fresh, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=tolerance * np.abs(b).max())
        there = mdapy.Box(box, origin=system.box.origin, pbc=True)
        expected = processor.compute(
            system.with_box(there).with_columns(
                positions=at,
                magmoms=spins * sizes[:, None],
                element=[elements[k] for k in kinds],
            ),
            ("mforces",),
        ).mforces
        np.testing.assert_allclose(
            got[0][has],
            expected[has],
            rtol=0,
            atol=10 * TOLERANCE[precision] * np.abs(expected).max(),
        )
        # no field on an atom whose moment has no rate
        assert not got[0][~has].any() and np.abs(got[0][has]).min() > 0.0


def test_errors():
    with pytest.raises(InvalidParameter, match="does not add MIRAP"):
        Overlay([MIRAP(MIRAP_FILES / f"{m}.txt", device="cuda") for m in MAGNETIC[:2]])
    gpu = EAM.zhou(["Cu"], device="cuda")
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(6, 6, 6))
    result = gpu.compute(crystal, ("forces",))
    assert (
        result.energy is None
        and result.virial is None
        and result.forces.shape == (864, 3)
    )
    assert "device='cuda', precision='mixed'" in repr(gpu)
    assert "precision='double'" in repr(
        LennardJones((0.01, 3.4), 8.0, device="cuda", precision="double")
    )
