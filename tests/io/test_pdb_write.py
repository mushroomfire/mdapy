# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""PDB files: written records column by column, hybrid-36 serials, the
columns of chains, occupancies, factors, charges and ANISOU, and round trips."""

import warnings

import numpy as np
import polars as pl
import pytest

import mdapy
from mdapy.errors import FileFormatError, InvalidParameter, MissingProperty
from mdapy.io._hybrid36 import decode, encode


@pytest.mark.parametrize(
    "number, width, text",
    [
        (99999, 5, "99999"),
        (100000, 5, "A0000"),
        (100001, 5, "A0001"),
        (100036, 5, "A0010"),
        (43770015, 5, "ZZZZZ"),
        (43770016, 5, "a0000"),
        (87440031, 5, "zzzzz"),
        (10000, 4, "A000"),
        (-999, 4, "-999"),
    ],
)
def test_hybrid36(number, width, text):
    assert encode(number, width) == text
    assert decode(text, width) == number


def test_hybrid36_outside():
    assert encode(87440032, 5) is None and encode(-10000, 5) is None
    for word in ("*****", "A00", "A00 0", "Aa000", "", "--1"):
        assert decode(word, 5) is None


def molecule():
    """Glycine's backbone and a water in a box turned away from x."""
    box = mdapy.Box([[0.0, 10.0, 0.0], [-9.0, 0.0, 0.0], [0.0, 1.0, 11.0]])
    positions = np.array(
        [[1.0, 2.0, 3.0], [2.4, 2.0, 3.0], [3.0, 3.3, 3.0], [-4.0, 5.0, 6.0]]
    )
    tensor = np.array(
        [[0.02, 0.003, 0.001], [0.003, 0.03, 0.002], [0.001, 0.002, 0.04]]
    )
    return mdapy.System(
        positions,
        box,
        elements=["N", "C", "C", "O"],
        topology=mdapy.Topology(bonds=[[0, 1], [1, 2]]),
    ).with_columns(
        atom_name=pl.Series(["N", "CA", "C", "OW"]),
        residue=pl.Series(["GLY", "GLY", "GLY", "HOH"]),
        residue_number=np.array([1, 1, 1, 9999]),
        chain=pl.Series(["A", "A", "A", "W"]),
        occupancy=np.array([1.0, 0.5, 1.0, 1.0]),
        b_factor=np.array([10.5, 0.0, 3.25, 99.0]),
        charge=np.array([1.0, 0.0, 0.0, -2.0]),
        u_aniso=np.stack([tensor.ravel()] * 3 + [np.full(9, np.nan)]),
    )


def test_records_column_by_column(tmp_path):
    system = molecule()
    path = tmp_path / "a.pdb"
    mdapy.io.write(path, system)
    lines = path.read_text().splitlines()
    assert lines[0] == (
        "CRYST1   10.000    9.000   11.045  90.00  84.81  90.00 P 1           1"
    )
    atoms = [line for line in lines if line.startswith(("ATOM", "HETATM"))]
    assert atoms[0][:27] == "ATOM      1  N   GLY A   1 "
    assert atoms[1][12:16] == " CA "  # the element right-justified in 13-14
    assert atoms[1][54:66] == "  0.50  0.00"
    assert atoms[0][76:80] == " N1+"
    assert atoms[3][:6] == "HETATM" and atoms[3][22:26] == "9999"
    assert atoms[3][76:80] == " O2-"
    # a along x: the atom at (1, 2, 3) is a quarter turn away
    assert atoms[0][30:54] == "   2.000  -1.000   3.000"
    assert [line[:6] for line in lines if line.startswith("ANISOU")] == ["ANISOU"] * 3
    assert lines[-4:] == ["CONECT    1    2", "CONECT    2    1    3",
                          "CONECT    3    2", "END"]  # fmt: skip


def test_round_trip(tmp_path):
    system = molecule()
    path = tmp_path / "a.pdb"
    mdapy.io.write(path, system)
    back = mdapy.io.read(path)
    rotation = np.linalg.solve(system.box.matrix, back.box.matrix)
    np.testing.assert_allclose(rotation, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=2e-3)
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(back["positions"], system["positions"] @ turn, atol=5e-4)
    for name in ("element", "atom_name", "residue", "residue_number", "chain"):
        assert back[name].tolist() == system[name].tolist()
    for name in ("occupancy", "b_factor", "charge"):
        np.testing.assert_allclose(back[name], system[name])
    np.testing.assert_allclose(
        back["u_aniso"][:3].reshape(-1, 3, 3),
        turn.T @ system["u_aniso"][:3].reshape(-1, 3, 3) @ turn,
        atol=1e-4,
    )
    assert np.isnan(back["u_aniso"][3]).all()
    assert back.topology.bonds["atoms"].to_list() == [[0, 1], [1, 2]]


def test_residue_numbers_start_again_after_9999(tmp_path):
    path = tmp_path / "a.pdb"
    numbers = np.array([-999, 9999, 10000, 23456])
    mdapy.io.write(path, molecule().with_columns(residue_number=numbers))
    assert mdapy.io.read(path)["residue_number"].tolist() == [-999, 9999, 0, 3456]
    # hybrid-36 numbers of other programs
    path.write_text(path.read_text().replace("W3456", "WA00Z"))
    assert mdapy.io.read(path)["residue_number"].tolist() == [-999, 9999, 0, 10035]


def test_models_cells_and_molecules(tmp_path):
    cu = mdapy.build.build_crystal("fcc", 3.6, elements="Cu")
    path = tmp_path / "a.pdb"
    free = cu.with_box(mdapy.Box(5.0, pbc=False))
    mdapy.io.write(path, [cu, free, cu.with_box(mdapy.Box(4.0))])
    text = path.read_text()
    assert text.count("MODEL ") == 3 and text.count("CRYST1") == 3
    frames = list(mdapy.io.read_trajectory(path))
    np.testing.assert_allclose(frames[2].box.matrix, 4 * np.eye(3))
    assert frames[0].box.pbc.all() and not frames[1].box.pbc.any()
    mdapy.io.write(path, free)
    assert "CRYST1" not in path.read_text() and "MODEL" not in path.read_text()
    np.testing.assert_allclose(mdapy.io.read(path)["positions"], cu["positions"])
    mdapy.io.write(path, [free, cu])  # the first cell within a model
    frames = list(mdapy.io.read_trajectory(path))
    assert not frames[0].box.pbc.any() and frames[1].box.pbc.all()
    mdapy.io.write(path, [], "pdb")
    assert path.read_bytes() == b""
    with pytest.warns(UserWarning, match="periodic in all"):
        mdapy.io.write(path, cu.with_box(mdapy.Box(3.6, pbc=[1, 1, 0])))


def test_hydrogen_isotopes_u_iso_and_left_handed_boxes(tmp_path):
    system = mdapy.System(
        [[1.0, 1, 1], [2, 1, 1]],
        mdapy.Box([[5.0, 0, 0], [0, 6.0, 0], [0, 0, -7.0]]),
        elements=["H", "H"],
    ).with_columns(
        mass=np.array([2.014, 3.016]),
        u_iso=np.array([0.01, np.nan]),
        molecule=np.array([3, 3]),
    )
    path = tmp_path / "a.pdb"
    mdapy.io.write(path, system)
    back = mdapy.io.read(path)
    np.testing.assert_allclose(back["mass"], [2.014, 3.016], atol=1e-3)
    np.testing.assert_allclose(back["b_factor"], [0.79, 0.0])
    assert back["residue_number"].tolist() == [3, 3]
    # the same crystal, with b and c exchanged
    np.testing.assert_allclose(np.linalg.norm(back.box.matrix, axis=1), [5, 7, 6])
    images = back["positions"] - system["positions"] @ np.linalg.solve(
        system.box.matrix[[0, 2, 1]], back.box.matrix
    )
    np.testing.assert_allclose(images, 0, atol=1e-3)


def test_many_atoms_and_many_bonds(tmp_path):
    n = 100_003
    grid = np.stack(
        np.meshgrid(*[np.arange(47)] * 3, indexing="ij"), -1
    ).reshape(-1, 3)[:n] * 2.0  # fmt: skip
    star = [[n - 1, k] for k in range(6)]
    system = mdapy.System(
        grid, mdapy.Box(94.0), elements=["Ar"] * n,
        topology=mdapy.Topology(bonds=star),
    )  # fmt: skip
    path = tmp_path / "a.pdb"
    mdapy.io.write(path, system)
    text = path.read_text()
    assert "HETATMA0003" in text and "CONECTA0003    1    2    3    4\n" in text
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = mdapy.io.read(path)
    assert back["id"][-1] == n
    assert sorted(back.topology.bonds["atoms"].to_list()) == [
        [k, n - 1] for k in range(6)
    ]


def atom(extra="", serial="    1"):
    return f"HETATM{serial}  CU  MOL     1       0.000   0.000   0.000{extra}\n"


def test_columns_that_only_some_files_fill(tmp_path):
    path = tmp_path / "a.pdb"
    path.write_text(atom() + atom("", "    2"))
    columns = mdapy.io.read(path).table.columns
    assert not {"chain", "occupancy", "b_factor", "charge", "u_aniso"} & set(columns)
    # an ANISOU of another atom is left alone, and a charge of another form
    path.write_text(
        atom("  1.00  0.00          CU+2")
        + "ANISOU    9  CU  MOL     1      100    100    100      0      0      0\n"
    )
    columns = mdapy.io.read(path).table.columns
    assert "charge" not in columns and "u_aniso" not in columns


@pytest.mark.parametrize(
    "text, message",
    [
        (atom("  x.00  0.00"), "an occupancy is not a number"),
        (atom("  1.00  x.00"), "a temperature factor is not a number"),
        (
            atom() + "ANISOU    1  CU  MOL     1        x    100    100\n",
            "a displacement is not a number",
        ),
        (atom() + "CONECT    1    x\n", "not a serial"),
    ],
)
def test_reading_errors(tmp_path, text, message):
    path = tmp_path / "a.pdb"
    path.write_text(text)
    with pytest.raises(FileFormatError, match=message):
        mdapy.io.read(path)


def test_refusals(tmp_path):
    path = tmp_path / "a.pdb"
    cu = mdapy.build.build_crystal("fcc", 3.6, elements="Cu")
    n = len(cu)
    cases = [
        (cu.filter(pl.lit(False)), "at least one atom"),
        (cu.with_columns(atom_name=pl.Series(["ABCDE"] * n)), "does not fit"),
        (cu.with_columns(residue=pl.Series(["ABCD"] * n)), "does not fit"),
        (cu.with_columns(chain=pl.Series(["AB"] * n)), "does not fit"),
        (cu.with_columns(positions=cu["positions"] + 1e5), "coordinates must lie"),
        (cu.with_columns(occupancy=np.full(n, 1000.0)), "occupancies"),
        (cu.with_columns(b_factor=np.full(n, -100.0)), "temperature factors"),
        (cu.with_columns(residue_number=np.full(n, -1000)), "does not fit 4"),
        (cu.with_columns(residue_number=np.full(n, 1.5)), "whole numbers"),
        (cu.with_columns(u_aniso=np.full((n, 9), 1e3)), "ANISOU"),
        (cu.with_box(mdapy.Box(1e6)), "cell lengths"),
    ]
    for system, message in cases:
        with pytest.raises(InvalidParameter, match=message):
            mdapy.io.write(path, system)
    with pytest.raises(MissingProperty, match="element"):
        mdapy.io.write(path, mdapy.System([[0, 0, 0]], mdapy.Box(3)))
    bonded = cu.with_topology(mdapy.Topology(bonds=[[0, 1]]))
    with pytest.raises(InvalidParameter, match="same atoms and bonds"):
        mdapy.io.write(path, [bonded, cu])
    with pytest.warns(UserWarning, match="whole charges"):
        mdapy.io.write(path, cu.with_columns(charge=np.full(n, 0.4)))
    assert "charge" not in mdapy.io.read(path).table.columns


def test_ase_reads_our_files(tmp_path):
    ase_io = pytest.importorskip("ase.io")
    path = tmp_path / "a.pdb"
    # ASE reads residue numbers as whole numbers only
    mdapy.io.write(path, molecule().with_columns(residue_number=np.arange(4)))
    theirs = ase_io.read(path)
    ours = mdapy.io.read(path)
    assert theirs.get_chemical_symbols() == ours["element"].tolist()
    np.testing.assert_allclose(theirs.positions, ours["positions"])
    np.testing.assert_allclose(theirs.cell.array, ours.box.matrix, atol=1e-8)
    assert theirs.arrays["atomtypes"].tolist() == ["N", "CA", "C", "OW"]
