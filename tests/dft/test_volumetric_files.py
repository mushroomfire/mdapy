# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Cube files and VASP's CHGCAR, CHG, LOCPOT and ELFCAR: analytic fields in
cells of any shape keep their values, units and electrons; files of ASE and
pymatgen are read the same; what a file does not tell is asked for, and
damaged files name the line."""

import gzip
import math

import numpy as np
import pytest

import mdapy
from mdapy.errors import FileFormatError, InvalidParameter, MissingProperty
from mdapy.properties.electronic import VolumetricField, read_volumetric, write_cube

BOHR, HARTREE = 0.529177210903, 27.211386245988  # CODATA 2018
CELL = np.array([[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [-0.5, 0.8, 6.0]])
GRID = (12, 15, 10)
PLACES = np.array([[0.1, 0.2, 0.3], [0.6, 0.55, 0.8], [0.35, 0.9, 0.05]])
SPECIES = ["Al", "O", "O"]
ORIGIN = np.array([0.5, -1.0, 2.0])


def waves(grid=GRID, mean=0.1, seed=1):
    """A field of a few plane waves: its integral is the mean times the
    volume, whatever the grid."""
    x = np.stack(np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij"), -1)
    rng = np.random.default_rng(seed)
    out = np.full(grid, mean)
    for g in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -1, 2), (2, 1, 0)):
        out += 0.01 * np.cos(2 * math.pi * (x @ np.array(g) + rng.random()))
    return out


def sample(origin=ORIGIN, unit="e/Å^3", values=None):
    box = mdapy.Box(CELL, origin=origin, pbc=True)
    system = mdapy.System(PLACES @ CELL + origin, box=box, elements=SPECIES)
    field = VolumetricField(waves() if values is None else values, box, unit)
    return system, field


def cube(values, places=PLACES, steps=None, origin=(0.0, 0.0, 0.0), numbers=None):
    """The text of a cube of another program, its lengths in bohr."""
    steps = CELL / np.array(GRID)[:, None] / BOHR if steps is None else steps
    positions = np.asarray(places) @ CELL / BOHR + origin
    numbers = [13, 8, 8][: len(positions)] if numbers is None else numbers
    lines = [
        "title",
        "density",
        f"{len(positions)} {origin[0]} {origin[1]} {origin[2]}",
    ]
    lines += [
        f"{n} {a!r} {b!r} {c!r}" for n, (a, b, c) in zip(values.shape, steps.tolist())
    ]
    lines += [
        f"{z} 0.0 {a!r} {b!r} {c!r}"
        for z, (a, b, c) in zip(numbers, positions.tolist())
    ]
    lines += [
        " ".join(f"{x:.5E}" for x in run) for run in values.reshape(-1, values.shape[2])
    ]
    return "\n".join(lines) + "\n"


def vasp(blocks, *, width=5, between="", symbols=True, form="{:.11E}"):
    """The text of a file of VASP: blocks of values (n1, n2, n3)."""
    lines = ["title", "1.0"] + [" ".join(map(repr, row)) for row in CELL.tolist()]
    lines += ["Al O"] if symbols else []
    lines += ["1 2", "Direct"] + [" ".join(map(repr, p)) for p in PLACES.tolist()]
    text = "\n".join(lines) + "\n\n"
    for values in blocks:
        flat = [form.format(x) for x in values.reshape(-1, order="F")]
        text += " ".join(map(str, values.shape)) + "\n"
        text += "".join(
            " " + " ".join(flat[i : i + width]) + "\n"
            for i in range(0, len(flat), width)
        )
        text += between
    return text


AUGMENTATION = (
    "augmentation occupancies   1   7\n 1.0 2.0 3.0 4.0 5.0\n 6.0 7.0\n"
    "augmentation occupancies (imaginary part)   2   2\n 0.1-100 2.0\n"
    " 0.0 0.0 0.0\n"
)


@pytest.mark.parametrize(
    "unit, written",
    [("e/Å^3", "e/bohr^3"), ("muB/Å^3", "muB/bohr^3"), ("eV", "Ha"),
     ("eV/Å^3", "Ha/bohr^3"), ("", "")],
)  # fmt: skip
@pytest.mark.parametrize("name", ["field.cube", "field.cub.gz"])
def test_a_cube_reads_back(tmp_path, unit, written, name):
    system, field = sample(unit=unit)
    write_cube(tmp_path / name, system, field)
    assert [p.name for p in tmp_path.iterdir()] == [name]
    atoms, fields = read_volumetric(tmp_path / name)
    assert list(fields) == ["field"]
    found = fields["field"]
    assert found.unit == unit
    np.testing.assert_allclose(found.values, field.values, rtol=6e-6)
    assert found.integral() == pytest.approx(0.1 * np.linalg.det(CELL), rel=1e-6)
    np.testing.assert_allclose(found.box.matrix, CELL, atol=2e-8)
    np.testing.assert_allclose(found.box.origin, ORIGIN, atol=1e-10)
    assert found.box.pbc.all()
    assert atoms.box is found.box
    np.testing.assert_allclose(atoms["positions"], system["positions"], atol=1e-10)
    assert atoms["element"].tolist() == SPECIES
    data = (tmp_path / name).read_bytes()
    text = (gzip.decompress(data) if name.endswith("gz") else data).decode("ascii")
    lines = text.splitlines()
    assert lines[1].endswith(f"values in {written}".strip())
    assert len(lines) == 6 + 3 + 12 * 15 * 2
    assert max(map(len, lines[9:])) == 6 * 13  # the columns of Gaussian


def test_values_of_a_cube_keep_apart(tmp_path):
    values = waves()
    values[0, 0, :4] = [-1e-300, -1.5e-98, 1e98, -1e98]
    system, field = sample(unit="", values=values)
    write_cube(tmp_path / "a.cube", system, field)
    found = read_volumetric(tmp_path / "a.cube")[1]["field"].values
    assert found[0, 0, :4].tolist() == [0.0, -1.5e-98, 1e98, -1e98]


def test_units_of_a_cube(tmp_path):
    path = tmp_path / "a.cube"
    values = waves()
    path.write_text(cube(values))
    volume = np.linalg.det(CELL)
    for unit, name, factor in (
        (None, "e/Å^3", BOHR**-3),
        ("e/bohr^3", "e/Å^3", BOHR**-3),
        ("e/Å^3", "e/Å^3", 1.0),
        ("Ry", "eV", HARTREE / 2),
        ("Ha", "eV", HARTREE),
        ("eV", "eV", 1.0),
        ("", "", 1.0),
    ):
        atoms, fields = read_volumetric(path, unit=unit)
        field = fields["field"]
        assert field.unit == name
        np.testing.assert_allclose(field.values, values * factor, rtol=6e-6)
        assert field.integral() == pytest.approx(0.1 * volume * factor, rel=1e-6)
    np.testing.assert_allclose(atoms.box.matrix, CELL, atol=1e-12)
    assert atoms.info["comment"] == "title"
    # the unit given stands above that of the file
    system, field = sample()
    write_cube(path, system, field)
    assert read_volumetric(path, unit="")[1]["field"].unit == ""


def test_the_repeated_planes_of_a_cube(tmp_path):
    path = tmp_path / "a.cube"
    values = waves()
    whole = np.pad(values, ((0, 1),) * 3, mode="wrap")
    for grid, repeated in ((values, False), (whole, True)):
        path.write_text(cube(grid))
        for option in (None, repeated):
            atoms, fields = read_volumetric(path, repeated=option, unit="")
            np.testing.assert_allclose(fields["field"].values, values, rtol=6e-6)
            np.testing.assert_allclose(atoms.box.matrix, CELL, atol=1e-12)
    # as told, even against the planes
    path.write_text(cube(values))
    atoms, fields = read_volumetric(path, repeated=True)
    assert fields["field"].values.shape == (11, 14, 9)
    # along some axes only: no program writes this
    path.write_text(cube(whole[:, :-1, :-1]))
    with pytest.raises(InvalidParameter, match="pass repeated="):
        read_volumetric(path)


def test_a_mirror_is_not_a_repeated_plane(tmp_path):
    """Atoms half a step below the first plane: the first and last planes are
    equal, though both are of the grid. The atoms tell the two apart."""
    path = tmp_path / "a.cube"
    x = np.stack(np.meshgrid(*(np.arange(n) / n for n in GRID), indexing="ij"), -1)
    half = -0.5 / np.array(GRID)
    mirrored = np.cos(2 * math.pi * (x - half)).sum(axis=-1)
    path.write_text(cube(mirrored, places=[half]))
    with pytest.raises(InvalidParameter, match="pass repeated="):
        read_volumetric(path)
    atoms, fields = read_volumetric(path, repeated=False, unit="")
    np.testing.assert_allclose(fields["field"].values, mirrored, atol=1e-5)
    # the same mirror through the first plane, which the last one repeats
    whole = np.pad(np.cos(2 * math.pi * x).sum(axis=-1), ((0, 1),) * 3, mode="wrap")
    path.write_text(cube(whole, places=[[0.0, 0.0, 0.0]]))
    atoms, fields = read_volumetric(path)
    assert fields["field"].values.shape == GRID
    # without atoms nothing tells
    path.write_text(cube(whole, places=np.empty((0, 3))))
    with pytest.raises(InvalidParameter, match="pass repeated="):
        read_volumetric(path)
    atoms, _ = read_volumetric(path, repeated=True)
    assert len(atoms) == 0


def test_vacuum_does_not_tell_and_the_other_axes_do(tmp_path):
    path = tmp_path / "a.cube"
    values = waves()
    values[:, :, [0, 1, -2, -1]] = 0.0
    path.write_text(cube(values))
    assert read_volumetric(path)[1]["field"].values.shape == GRID
    path.write_text(cube(np.pad(values, ((0, 1),) * 3, mode="wrap")))
    assert read_volumetric(path)[1]["field"].values.shape == GRID
    path.write_text(cube(np.zeros(GRID)))
    with pytest.raises(InvalidParameter, match="pass repeated="):
        read_volumetric(path)
    path.write_text(cube(values[:, :, 3:4]))
    assert read_volumetric(path)[1]["field"].values.shape == (12, 15, 1)
    with pytest.raises(InvalidParameter, match="one plane"):
        read_volumetric(path, repeated=True)


def test_cubes_that_are_refused(tmp_path):
    path = tmp_path / "a.cube"
    good = cube(waves()).splitlines()

    def refused(line, text, match, count=1):
        lines = list(good)
        lines[line : line + count] = text
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(FileFormatError, match=match):
            read_volumetric(path)

    refused(2, ["-3 0 0 0"], "molecular orbitals")
    refused(2, ["3 0 0 0 2"], "several values")
    refused(2, ["3 0 0"], "the number of atoms")
    refused(2, ["three 0 0 0"], "the number of atoms")
    refused(2, ["999999999999 0 0 0"], "an atomic number")
    refused(3, ["-12 0.1 0 0"], "programs disagree")
    refused(3, ["0 0.1 0 0"], "without points")
    refused(3, ["12 nan 0 0"], "a number of points")
    refused(3, ["12 0 0 0"], "linearly dependent")
    refused(3, ["99999999999999 0.1 0 0"], "end of file")
    refused(6, ["200 0 0 0 0"], "no element")
    refused(6, ["13 0 0 0"], "a position")
    refused(12, ["0.1 what 0.3"], "a.cube:13.*expected numbers")
    refused(12, [" ".join(["nan"] * 10)], "not finite")
    refused(len(good) - 1, [], "end of file")
    refused(len(good) - 1, [good[-1] + " 1.0"], "more values")
    refused(len(good), ["1.0"], "more values")
    refused(
        1, ["MDAPY: periodic grid without the repeated planes, values in K"], "unit 'K'"
    )
    for part in (0.001, 0.01, 0.5, 0.99):
        text = "\n".join(good)
        path.write_text(text[: int(part * len(text))])
        with pytest.raises(FileFormatError, match="a.cube"):
            read_volumetric(path)
    # an exponent of three digits as Fortran writes it, and blank lines after
    lines = list(good)
    lines[9] = lines[9].replace(lines[9].split()[0], "0.10000-100", 1)
    path.write_text("\n".join(lines) + "\n\n \n")
    values = read_volumetric(path)[1]["field"].values
    assert values[0, 0, 0] == pytest.approx(1e-101 / BOHR**3)


def test_what_a_cube_cannot_hold(tmp_path):
    path = tmp_path / "a.cube"
    system, field = sample()
    with pytest.raises(InvalidParameter, match="the unit of the field"):
        write_cube(path, system, sample(unit="K")[1])
    with pytest.raises(InvalidParameter, match="the box of the system"):
        write_cube(path, system, sample(origin=[0, 0, 0])[1])
    with pytest.raises(InvalidParameter, match="not finite"):
        write_cube(path, system, sample(values=np.full(GRID, np.nan))[1])
    with pytest.raises(InvalidParameter, match="1e99"):
        write_cube(path, system, sample(values=np.full(GRID, -1e100))[1])
    with pytest.raises(MissingProperty, match="elements"):
        write_cube(path, mdapy.System(system["positions"], box=system.box), field)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("width, form", [(5, "{:.11E}"), (10, "{:.5f}"), (7, "{:.9E}")])
@pytest.mark.parametrize(
    "name", ["CHGCAR", "CHG", "AECCAR0", "PARCHG.0001", "al.chgcar"]
)
def test_the_density_of_vasp(tmp_path, name, width, form):
    volume = np.linalg.det(CELL)
    values = waves() * volume  # as VASP writes it: the mean is the electrons
    path = tmp_path / name
    path.write_text(vasp([values], width=width, form=form, between=AUGMENTATION))
    atoms, fields = read_volumetric(path)
    assert list(fields) == ["density"]
    field = fields["density"]
    assert field.unit == "e/Å^3"
    np.testing.assert_allclose(field.values, waves(), atol=1e-7)
    assert field.integral() == pytest.approx(0.1 * volume, abs=1e-5)
    np.testing.assert_array_equal(atoms.box.matrix, CELL)
    np.testing.assert_allclose(atoms["positions"], PLACES @ CELL, atol=1e-12)
    assert atoms["element"].tolist() == SPECIES
    assert "velocities" not in atoms.table.columns


def test_the_spins_of_vasp(tmp_path):
    volume = np.linalg.det(CELL)
    means = (0.1, 0.02, -0.03, 0.04)
    blocks = [waves(mean=m, seed=i) for i, m in enumerate(means)]
    for name, scale, units, kinds in (
        ("CHGCAR", volume, ("e/Å^3", "muB/Å^3"), {
            2: ["density", "magnetization"],
            4: ["density", "magnetization_x", "magnetization_y", "magnetization_z"]}),
        ("LOCPOT", 1.0, ("eV", "eV"), {
            1: ["potential"], 2: ["potential_up", "potential_down"],
            4: ["potential", "field_x", "field_y", "field_z"]}),
        ("ELFCAR", 1.0, ("", ""), {1: ["elf"], 2: ["elf_up", "elf_down"]}),
    ):  # fmt: skip
        path = tmp_path / name
        for count, names in kinds.items():
            grids = [b * scale for b in blocks[:count]]
            path.write_text(vasp(grids, between=AUGMENTATION if scale != 1 else ""))
            _, fields = read_volumetric(path)
            assert list(fields) == names
            for i, field in enumerate(fields.values()):
                assert field.unit == units[min(i, 1)]
                np.testing.assert_allclose(field.values, blocks[i], atol=1e-11)
                assert field.integral() == pytest.approx(means[i] * volume, abs=1e-9)
        for count in {1, 2, 3, 4} - kinds.keys() - {1}:
            path.write_text(vasp(blocks[:count]))
            with pytest.raises(FileFormatError, match=f"{count} grids; {name} has"):
                read_volumetric(path)


def test_vasp_files_that_are_refused(tmp_path):
    path = tmp_path / "CHGCAR"
    text = vasp([waves(), waves()], between=AUGMENTATION)

    def refused(text, match, **options):
        path.write_text(text)
        with pytest.raises(FileFormatError, match=match):
            read_volumetric(path, **options)

    refused(vasp([waves()], symbols=False), "pass elements=")
    atoms, _ = read_volumetric(path, elements=["Al", "O"])
    assert atoms["element"].tolist() == SPECIES
    refused(text.replace("12 15 10\n", "12 15\n", 1), "the points of the grid")
    refused(text.replace("12 15 10\n", "12 15 0\n", 1), "the points of the grid")
    refused(text.replace("12 15 10\n", "99999999 99999999 10\n", 1), "expected numbers")
    refused(vasp([np.full(GRID, np.nan)]), "not finite")
    refused(vasp([waves()]) + vasp([waves()]), "several structures")
    refused(
        vasp([waves()], between="1.0 2.0\n" * 2 + "12 15 11\n1.0\n") + "x", "found 'x'"
    )
    refused(text.replace("1   7\n", "1   x\n", 1), "augmentation")
    refused(text.replace("1   7\n", "1   9\n", 1), "augmentation are missing")
    # cut within the atoms, the first grid, its occupancies, the second grid
    first = text.index("augmentation")
    for cut in (30, 150, 300, first // 2, first - 30, first + 40, first + 400):
        refused(text[:cut], "CHGCAR")


def test_exponents_without_their_letter(tmp_path):
    path = tmp_path / "LOCPOT"
    values = waves()
    values[2, 0, 0] = 1.5e-105
    text = vasp([values]).replace("1.50000000000E-105", "1.50000000000-105")
    path.write_text(text)
    found = read_volumetric(path)[1]["potential"].values
    assert found[2, 0, 0] == 1.5e-105
    np.testing.assert_allclose(found, values, atol=1e-11)


def test_the_format_of_a_file(tmp_path):
    system, field = sample()
    path = tmp_path / "density.dat"
    write_cube(path, system, field)
    with pytest.raises(InvalidParameter, match="does not tell the format"):
        read_volumetric(path)
    assert read_volumetric(path, format="cube")[1]["field"].unit == "e/Å^3"
    for options, match in (
        ({"format": "xsf"}, "format must be"),
        ({"format": "cube", "elements": ["Al"]}, "elements="),
        ({"format": "chgcar", "unit": "eV"}, "are of cubes"),
        ({"format": "locpot", "repeated": False}, "are of cubes"),
        ({"format": "cube", "unit": "J"}, "unit must be one of"),
    ):
        with pytest.raises(InvalidParameter, match=match):
            read_volumetric(path, **options)
    with pytest.raises(FileNotFoundError):
        read_volumetric(tmp_path / "CHGCAR")


def test_cubes_of_ase(tmp_path):
    """Files that ASE writes are read, and ASE reads those written here."""
    ase = pytest.importorskip("ase")
    from ase.io.cube import read_cube
    from ase.io.cube import write_cube as ase_write

    values = waves()
    atoms = ase.Atoms(SPECIES, positions=PLACES @ CELL, cell=CELL, pbc=True)
    with open(tmp_path / "ase.cube", "w") as file:
        ase_write(file, atoms, data=values)
    system, fields = read_volumetric(tmp_path / "ase.cube", unit="")
    np.testing.assert_allclose(fields["field"].values, values, rtol=1e-6)
    np.testing.assert_allclose(system.box.matrix, CELL, atol=1e-5)
    np.testing.assert_allclose(system["positions"], PLACES @ CELL, atol=1e-6)
    assert system["element"].tolist() == SPECIES

    system, field = sample()
    write_cube(tmp_path / "mdapy.cube", system, field)
    with open(tmp_path / "mdapy.cube") as file:
        found = read_cube(file)
    np.testing.assert_allclose(found["data"] / BOHR**3, field.values, rtol=1e-5)
    np.testing.assert_allclose(found["origin"], ORIGIN, atol=1e-6)
    np.testing.assert_allclose(found["atoms"].cell, CELL, atol=1e-6)
    np.testing.assert_allclose(found["atoms"].positions, system["positions"], atol=1e-6)
    assert found["atoms"].get_chemical_symbols() == SPECIES


def test_files_of_pymatgen(tmp_path):
    """The CHGCAR, LOCPOT and cubes that pymatgen writes."""
    pytest.importorskip("pymatgen.io.vasp.outputs")
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.vasp.inputs import Poscar
    from pymatgen.io.vasp.outputs import Chgcar, Locpot

    volume = np.linalg.det(CELL)
    structure = Poscar(Structure(Lattice(CELL), SPECIES, PLACES))
    total, spin = waves(), waves(mean=0.02, seed=4)
    density = Chgcar(structure, {"total": total * volume, "diff": spin * volume})
    density.write_file(tmp_path / "CHGCAR")
    system, fields = read_volumetric(tmp_path / "CHGCAR")
    np.testing.assert_allclose(fields["density"].values, total, rtol=1e-9)
    np.testing.assert_allclose(fields["magnetization"].values, spin, atol=1e-10)
    assert fields["magnetization"].integral() == pytest.approx(0.02 * volume)
    np.testing.assert_allclose(system["positions"], PLACES @ CELL, atol=1e-6)
    Locpot(structure, {"total": total}).write_file(tmp_path / "LOCPOT")
    _, fields = read_volumetric(tmp_path / "LOCPOT")
    np.testing.assert_allclose(fields["potential"].values, total, rtol=1e-9)
