# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""XDATCAR files, with one header or one before every configuration, against
the numbers written and against ASE reading the same files."""

import numpy as np
import pytest
from format_files import BOX, xdatcar
from format_files import xdatcar_frames as frames

import mdapy
from mdapy.errors import FileFormatError, InvalidParameter


def check(path, every, boxes):
    trajectory = mdapy.io.read_trajectory(path)
    assert len(trajectory) == len(every)
    for frame, fractions, box in zip(trajectory, every, boxes):
        assert frame["element"].tolist() == ["Si", "Si", "O"]
        np.testing.assert_allclose(frame.box.matrix, box)
        np.testing.assert_allclose(frame["positions"], fractions @ box)


def test_one_header_and_one_per_configuration(tmp_path):
    every = frames()
    path = tmp_path / "XDATCAR"
    path.write_text(xdatcar(every) + "\n\n")
    assert mdapy.io.detect_format(path) == "xdatcar"
    assert mdapy.io.detect_format(tmp_path / "run.xdatcar") == "xdatcar"
    check(path, every, [BOX] * 3)
    # one configuration alone, and from the end
    np.testing.assert_allclose(
        mdapy.io.read(path, frame=2)["positions"], every[2] @ BOX
    )
    np.testing.assert_allclose(
        mdapy.io.read(path, frame=-1)["positions"], every[2] @ BOX
    )
    boxes = [BOX * (1 + 0.02 * k) for k in range(3)]
    path.write_text(xdatcar(every, boxes))
    check(path, every, boxes)
    np.testing.assert_allclose(mdapy.io.read(path, frame=1).box.matrix, boxes[1])


def test_scaling_and_elements_of_vasp_4(tmp_path):
    path = tmp_path / "XDATCAR"
    every = frames(2)
    path.write_text(xdatcar(every, scale="2.0", species=""))
    trajectory = mdapy.io.read_trajectory(path, elements=["Si", "O"])
    np.testing.assert_allclose(trajectory[1]["positions"], every[1] @ (2 * BOX))
    assert trajectory[1]["element"].tolist() == ["Si", "Si", "O"]
    with pytest.raises(FileFormatError, match="VASP 4"):
        mdapy.io.read(path)
    with pytest.raises(InvalidParameter, match="unknown symbol"):
        mdapy.io.read(path, elements=["Si", "Qq"])


@pytest.mark.parametrize("changing", [False, True])
def test_files_cut_short(tmp_path, changing):
    every = frames()
    boxes = [BOX] * 3 if changing else None
    text = xdatcar(every, boxes)
    path = tmp_path / "XDATCAR"
    last = text.rindex("Direct configuration")
    start = text.rindex("unknown system") if changing else last
    for cut in (start + 5, last + 5, last + 40, len(text) - 4, len(text) - 1):
        path.write_text(text[:cut])
        with pytest.warns(UserWarning, match="incomplete and left out"):
            assert len(mdapy.io.read_trajectory(path)) == 2
        np.testing.assert_allclose(
            mdapy.io.read(path, frame=1)["positions"], every[1] @ BOX
        )
    path.write_text(text[:30])
    with pytest.warns(UserWarning, match="incomplete"):
        assert len(mdapy.io.read_trajectory(path)) == 0


# pymatgen leaves files open
@pytest.mark.filterwarnings("ignore::ResourceWarning")
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_as_ase_and_pymatgen(tmp_path):
    ase_io = pytest.importorskip("ase.io")
    outputs = pytest.importorskip("pymatgen.io.vasp.outputs")
    every = frames()
    for boxes in (None, [BOX * (1 + 0.02 * k) for k in range(3)]):
        path = tmp_path / "XDATCAR"
        path.write_text(xdatcar(every, boxes))
        ours = list(mdapy.io.read_trajectory(path))
        for a, b in zip(ours, ase_io.read(path, ":", format="vasp-xdatcar")):
            np.testing.assert_allclose(a["positions"], b.positions, atol=1e-10)
            np.testing.assert_allclose(a.box.matrix, b.cell.array)
        for a, b in zip(ours, outputs.Xdatcar(path).structures):
            np.testing.assert_allclose(a["positions"], b.cart_coords, atol=1e-10)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t.replace("     2     1\n", "     2     x\n"), "atom counts"),
        (
            lambda t: t.replace("Direct configuration=     1", "Cartesian"),
            "expected 'Direct configuration='",
        ),
        (
            lambda t: t.replace("Direct configuration=     2", "nonsense"),
            "atom counts|expected",
        ),
    ],
)
def test_errors(tmp_path, change, message):
    path = tmp_path / "XDATCAR"
    text = xdatcar(frames())
    path.write_text(change(text))
    with pytest.raises(FileFormatError, match=message):
        list(mdapy.io.read_trajectory(path))
