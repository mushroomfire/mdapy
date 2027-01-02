# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Binary dump files, laid out by hand after the headers that LAMMPS writes:
both byte orders, both revisions and the files without a magic string. The
comparison with the text dumps of LAMMPS is in test_lammps_binary_lammps.py."""

import gzip
import struct

import numpy as np
import pytest
from format_files import NAMES, TABLE
from format_files import binary_frame as frame

import mdapy
from mdapy.errors import (
    FileFormatError,
    InvalidParameter,
    UnsupportedFormat,
)


def write(tmp_path, data, name="a.bin"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("order", "<>")
def test_frames(tmp_path, order):
    data = frame(order, time=0.5) + frame(order, step=8, units="", chunks=(3,))
    path = write(tmp_path, data)
    assert mdapy.io.detect_format(path) == "lammps-binary"
    assert mdapy.io.detect_format(tmp_path / "dump.bin") == "lammps-binary"
    first, second = mdapy.io.read_trajectory(path)
    assert first.info == {"timestep": 7, "time": 0.5}
    assert second.info == {"timestep": 8}
    assert first["id"].tolist() == [2, 1, 3] and first["type"].tolist() == [1, 2, 1]
    np.testing.assert_array_equal(first["positions"], TABLE[:, 2:5])
    np.testing.assert_array_equal(first["vx"], TABLE[:, 5])
    np.testing.assert_allclose(first.box.matrix, np.diag([5.0, 6.0, 6.0]))
    np.testing.assert_allclose(first.box.origin, [0, -1, 0])
    assert first.box.pbc.tolist() == [True, True, False]
    assert mdapy.io.read(path, frame=-1).info["timestep"] == 8
    packed = write(tmp_path, gzip.compress(data), "a.bin.gz")
    assert mdapy.io.read(packed, frame=1).info["timestep"] == 8


def test_tilted_and_general_boxes(tmp_path):
    first = mdapy.io.read(write(tmp_path, frame(shape=1)))
    np.testing.assert_allclose(
        first.box.matrix, [[5, 0, 0], [1, 6, 0], [-0.5, 0.25, 6]]
    )
    np.testing.assert_allclose(first.box.origin, [0, 0, 0])
    general = mdapy.io.read(write(tmp_path, frame(shape=2)))
    np.testing.assert_allclose(general.box.matrix, [[1, 5, 0], [-4, 1, 0], [0, 0.5, 6]])
    np.testing.assert_allclose(general.box.origin, [0.1, 0.2, 0.3])


def test_real_units_scaled_positions_and_elements(tmp_path):
    table = np.array([[1, 2, 0.5, 0.25, 0.5, 2.0, 0.0, 0.0, 23.060547830619]])
    path = write(
        tmp_path,
        frame(
            columns="id element xs ys zs vx vy vz q",
            units="real",
            time=250.0,
            chunks=(1,),
            table=table,
        ),
    )
    system = mdapy.io.read(path, elements=["O", "H"])
    assert system["type"].tolist() == [2] and system["element"].tolist() == ["H"]
    np.testing.assert_allclose(system["positions"], [[2.5, 0.5, 3.0]])
    np.testing.assert_allclose(system["velocities"], [[2000.0, 0, 0]])
    assert system.info["time"] == 0.25
    assert mdapy.io.read(path, units="metal")["velocities"][0, 0] == 2.0


def test_the_type_labels_count_as_types(tmp_path):
    columns = "id type element x y z typelabel"
    table = np.array([[1, 2, 2, 0.0, 0.0, 0.0, 2]])
    system = mdapy.io.read(
        write(tmp_path, frame(columns=columns, table=table, chunks=(1,)))
    )
    assert system.table.columns == ["id", "type", "positions"]
    assert system["type"].tolist() == [2]
    assert "element" not in system.table.columns


@pytest.mark.parametrize("order", "<>")
@pytest.mark.parametrize("revision", [0, 1])
def test_older_files(tmp_path, order, revision):
    path = write(tmp_path, frame(order, revision=revision) * 2)
    with pytest.raises(InvalidParameter, match="does not name its columns"):
        mdapy.io.read(path)
    frames = mdapy.io.read_trajectory(path, columns=NAMES.split())
    assert len(frames) == 2
    np.testing.assert_array_equal(frames[1]["positions"], TABLE[:, 2:5])
    with pytest.raises(InvalidParameter, match="6 different names"):
        mdapy.io.read(path, columns=["id", "type"])


def test_atom_style_dumps(tmp_path):
    table = TABLE[:, :5]
    path = write(
        tmp_path,
        frame(columns="id type xs ys zs", table=table, style=b"DUMPATOM"),
    )
    system = mdapy.io.read(path)
    assert system.table.columns == ["id", "type", "positions"]


@pytest.mark.parametrize(
    "data, message",
    [
        (frame()[:-3], "the file ends before the frame does"),
        (frame()[:30], "the file ends before the frame does"),
        (frame() + frame()[:12], r"in the frame at byte 308"),
        (b"\x07" * 100, "not the header of a LAMMPS binary dump"),
        (b"abc", "not the header"),
        (frame(style=b"DUMPGRID"), "style, not atom or custom"),
        (frame(boundary=(0, 0, 0, 0, 7, 0)), "impossible values"),
        (frame(table=TABLE[:, :0], columns=""), "impossible values"),
        (frame(chunks=(2,)), "hold 2 atoms of 3"),
    ],
)  # fmt: skip
def test_errors(tmp_path, data, message):
    path = write(tmp_path, data)
    with pytest.raises(FileFormatError, match=message):
        list(mdapy.io.read_trajectory(path))


def test_damaged_headers(tmp_path):
    good = frame()
    chunk = good.index(struct.pack("<i", 12))
    odd = good[:chunk] + struct.pack("<i", 11) + good[chunk + 4 :]
    with pytest.raises(FileFormatError, match="11 values is not 6 per atom"):
        mdapy.io.read(write(tmp_path, odd))
    revision = good[:22] + struct.pack("<i", 5) + good[26:]
    with pytest.raises(FileFormatError, match="unknown revision 5"):
        mdapy.io.read(write(tmp_path, revision))
    text = good.replace(b"metal", b"met\xff\xfe")
    with pytest.raises(FileFormatError, match="not text"):
        mdapy.io.read(write(tmp_path, text))
    assert len(mdapy.io.read_trajectory(write(tmp_path, b""))) == 0
    flat = np.frombuffer(good, dtype=np.uint8).copy()
    at = good.index(struct.pack("<d", 6.0))  # zhi
    flat[at : at + 8] = 0
    with pytest.raises(FileFormatError, match="linearly dependent|box"):
        mdapy.io.read(write(tmp_path, flat.tobytes()))
    huge = TABLE.copy()
    huge[0, 0] = np.nan
    with pytest.raises(FileFormatError, match="column id holds no integers"):
        mdapy.io.read(write(tmp_path, frame(table=huge)))


def test_options(tmp_path):
    path = write(tmp_path, frame(units="lj"))
    with pytest.raises(UnsupportedFormat, match="lj units"):
        mdapy.io.read(path)
    assert len(mdapy.io.read(path, units="metal")) == 3
    with pytest.raises(InvalidParameter, match="units must be"):
        mdapy.io.read(path, units="si")
    with pytest.raises(UnsupportedFormat, match="cannot write"):
        mdapy.io.write(path, mdapy.io.read(path, units="metal"))


def test_the_text_reader_names_the_binary_format(tmp_path):
    with pytest.raises(UnsupportedFormat, match="format='lammps-binary'"):
        mdapy.io.read(write(tmp_path, frame(), "dump.0"))
