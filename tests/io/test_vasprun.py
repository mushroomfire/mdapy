# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""vasprun.xml files: the ionic steps of files laid out as VASP writes them,
against the numbers written and against ASE reading the same files."""

import gzip

import numpy as np
import pytest
from format_files import calculation, steps, vasprun_text

import mdapy
from mdapy import units
from mdapy.errors import FileFormatError


def write(tmp_path, text, name="vasprun.xml"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_steps_as_frames(tmp_path):
    every = steps()
    path = write(tmp_path, vasprun_text(every))
    assert mdapy.io.detect_format(path) == "vasprun"
    assert mdapy.io.detect_format(tmp_path / "si_vasprun.xml.gz") == "vasprun"
    trajectory = mdapy.io.read_trajectory(path)
    assert len(trajectory) == 3
    for frame, (lattice, fractions, forces, free, pressure) in zip(trajectory, every):
        assert frame["element"].tolist() == ["Si", "Si", "O"]
        np.testing.assert_allclose(frame.box.matrix, lattice)
        np.testing.assert_allclose(frame["positions"], fractions @ lattice)
        np.testing.assert_allclose(frame["forces"], forces)
        assert frame.info["energy"] == pytest.approx(free)
        # 1 kB = 0.1 GPa, and the virial is the pressure times the volume
        volume = np.linalg.det(lattice)
        np.testing.assert_allclose(
            frame.info["virial"], pressure * 0.1 * volume / units.EV_PER_A3_TO_GPA
        )
        assert frame.info["converged"] is True
        assert frame.box.pbc.all()
    assert mdapy.io.read(path, frame=-1).info["energy"] == pytest.approx(-22.0)
    packed = tmp_path / "vasprun.xml.gz"
    packed.write_bytes(gzip.compress(path.read_bytes()))
    assert mdapy.io.read(packed, frame=1).info["energy"] == pytest.approx(-21.0)


def test_pressure_unconverged_and_no_stress(tmp_path):
    every = steps(1)
    path = write(
        tmp_path,
        vasprun_text(every, parameters=(("NELM", 3), ("PSTRESS", 100.0))),
    )
    frame = mdapy.io.read(path)
    assert frame.info["converged"] is False  # 3 electronic steps of NELM = 3
    # 100 kB = 10 GPa: the file holds the enthalpy
    volume = np.linalg.det(every[0][0])
    assert frame.info["energy"] == pytest.approx(
        -20.0 - 10.0 / units.EV_PER_A3_TO_GPA * volume
    )
    path = write(tmp_path, vasprun_text(every, stress=False, parameters=()))
    frame = mdapy.io.read(path)
    assert "virial" not in frame.info and frame.info["converged"] is True
    path = write(tmp_path, vasprun_text(steps(2), parameters=(("ISIF", 1),)))
    with pytest.warns(UserWarning, match="virials are left out") as told:
        frames = list(mdapy.io.read_trajectory(path))
    assert len(told) == 1 and all("virial" not in f.info for f in frames)


def test_names_that_vasp_cuts(tmp_path):
    path = write(tmp_path, vasprun_text(steps(1), species=("r", "X", "O")))
    assert mdapy.io.read(path)["element"].tolist() == ["Zr", "Xe", "O"]


def test_the_steps_of_a_force_field_are_left_out(tmp_path):
    every = steps(3)
    text = vasprun_text(every)
    learned = calculation(every[1], n_scf=0)
    text = text.replace(" <calculation>\n", learned + " <calculation>\n", 1)
    trajectory = mdapy.io.read_trajectory(write(tmp_path, text))
    assert [f.info["energy"] for f in trajectory] == [-20.0, -21.0, -22.0]


def test_a_file_cut_short(tmp_path):
    text = vasprun_text(steps())
    second = text.index(" <calculation>\n", text.index(" <calculation>\n") + 5)
    path = write(tmp_path, text[: second + 300])
    assert len(mdapy.io.read_trajectory(path)) == 1
    assert mdapy.io.read(path, frame=-1).info["energy"] == -20.0
    # cut before the first step
    path = write(tmp_path, text[: text.index(" <calculation>")])
    assert len(mdapy.io.read_trajectory(path)) == 0


def test_as_ase(tmp_path):
    ase_io = pytest.importorskip("ase.io")
    path = write(
        tmp_path,
        vasprun_text(
            steps(), parameters=(("NELM", 60), ("ISIF", 3), ("PSTRESS", 50.0))
        ),
    )
    for ours, theirs in zip(
        mdapy.io.read_trajectory(path), ase_io.read(path, ":", format="vasp-xml")
    ):
        assert ours["element"].tolist() == theirs.get_chemical_symbols()
        np.testing.assert_allclose(ours["positions"], theirs.positions, atol=1e-10)
        np.testing.assert_allclose(ours.box.matrix, theirs.cell.array)
        np.testing.assert_allclose(ours["forces"], theirs.get_forces())
        assert ours.info["energy"] == pytest.approx(
            theirs.get_potential_energy(force_consistent=True)
        )
        # ASE converts kB with its own constants
        np.testing.assert_allclose(
            -ours.info["virial"] / ours.box.volume,
            theirs.get_stress(voigt=False),
            rtol=1e-6,
        )


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t.replace('name="atoms"', 'name="other"'), "no atoms"),
        (lambda t: t.replace("<c>Si</c>", "<c>Qq</c>"), "unknown element"),
        (lambda t: t.replace("<kpoints>", "<kpoints></wrong>"), "cannot read the XML"),
        (
            lambda t: t.replace("</scstep>", "</wrong>"),
            "cannot read the XML of the step",
        ),
        (lambda t: t.replace('name="forces"', 'name="other"'), "has no forces"),
        (lambda t: t.replace('name="basis"', 'name="other"'), "has no structure"),
        (lambda t: t.replace('name="e_fr_energy"', 'name="x"'), "no free energy"),
        (
            lambda t: t.replace('<i name="NELM"> 60', '<i name="NELM"> ***'),
            "NELM is not a number",
        ),
        (
            lambda t: t.replace(
                '</v>\n  </varray>\n  <varray name="stress"',
                '1.0</v>\n  </varray>\n  <varray name="stress"',
            ),
            "forces of the step are not 3 times three numbers",
        ),  # fmt: skip
        (
            lambda t: t.replace(
                '<varray name="basis" >\n    <v> ', '<varray name="basis" >\n    <v> *'
            ),
            "basis of the step",
        ),
    ],
)
def test_errors(tmp_path, change, message):
    text = vasprun_text(steps(1))
    changed = change(text)
    assert changed != text
    with pytest.raises(FileFormatError, match=message):
        mdapy.io.read(write(tmp_path, changed))


def test_a_flat_box_and_an_incomplete_step(tmp_path):
    flat = steps(1)
    flat[0] = (np.zeros((3, 3)), *flat[0][1:])
    with pytest.raises(FileFormatError, match="linearly dependent"):
        mdapy.io.read(write(tmp_path, vasprun_text(flat)))
