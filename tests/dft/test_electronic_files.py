# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Bands, densities of states and fields in files: each kind reads back with
the same values, whatever its spins, labels and box; files that are not of
them, and results that have no file, are refused."""

from dataclasses import fields

import numpy as np
import pytest

import mdapy
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import (
    BaderResult,
    ElectronicBandStructure,
    ElectronicDOS,
    ProjectedDOS,
    UnfoldedBandStructure,
    VolumetricField,
    read_electronic,
    write_electronic,
)

RNG = np.random.default_rng(3)
PATH = {
    "k": RNG.random((7, 3)),
    "distances": np.linspace(0.0, 2.0, 7),
    "energies": RNG.random((2, 7, 4)),
    "fermi": 5.25,
    "labels": ((0.0, "Γ"), (1.0, "U|K"), (2.0, "X")),
}
DOS = {
    "energies": np.linspace(-1.0, 1.0, 9),
    "dos": RNG.random((1, 9)),
    "fermi": -0.5,
    "mesh": np.array([4, 4, 2], dtype=np.int32),
}
RESULTS = [
    ElectronicBandStructure(**PATH),
    UnfoldedBandStructure(**PATH, weights=RNG.random((2, 7, 4))),
    ElectronicDOS(**DOS),
    ProjectedDOS(
        **DOS,
        projected=RNG.random((1, 2, 9)),
        channels=((0, "3S", 0), (1, "5D5/2", 2)),
        spilling=0.01,
    ),
    VolumetricField(
        values=RNG.random((3, 4, 5)),
        box=mdapy.Box([[4, 0, 0], [1, 5, 0], [0, 1, 6]], origin=[1, 2, 3], pbc=True),
        unit="e/Å^3",
    ),
]


@pytest.mark.parametrize("result", RESULTS, ids=lambda r: type(r).__name__)
def test_a_result_reads_back(tmp_path, result):
    path = tmp_path / "result.npz"
    write_electronic(path, result)
    assert [p.name for p in tmp_path.iterdir()] == ["result.npz"]
    found = read_electronic(path)
    assert type(found) is type(result)
    for field in fields(result):
        before, after = getattr(result, field.name), getattr(found, field.name)
        assert type(after) is type(before), field.name
        if isinstance(before, np.ndarray):
            assert after.dtype == before.dtype
            assert not after.flags.writeable
            np.testing.assert_array_equal(after, before)
        elif isinstance(before, mdapy.Box):
            np.testing.assert_array_equal(after.matrix, before.matrix)
            np.testing.assert_array_equal(after.origin, before.origin)
            assert after.pbc.all()
        else:
            assert after == before


def test_what_has_no_file_is_refused(tmp_path):
    bader = BaderResult(
        charges=np.zeros(1), volumes=np.ones(1), moments=None,
        nonnuclear=np.zeros((0, 3)), vacuum_electrons=0.0, vacuum_volume=0.0,
    )  # fmt: skip
    with pytest.raises(InvalidParameter, match="not BaderResult"):
        write_electronic(tmp_path / "bader.npz", bader)
    with pytest.raises(InvalidParameter, match="cannot write"):
        write_electronic(tmp_path / "missing" / "dos.npz", RESULTS[2])
    (tmp_path / "folder.npz").mkdir()
    with pytest.raises(InvalidParameter, match="cannot write"):
        write_electronic(tmp_path / "folder.npz", RESULTS[2])
    assert [p.name for p in tmp_path.iterdir()] == ["folder.npz"]


def test_other_files_are_refused(tmp_path):
    path = tmp_path / "file.npz"
    path.write_text("no arrays")
    with pytest.raises(InvalidParameter, match="is not a file of bands"):
        read_electronic(path)
    with pytest.raises(InvalidParameter, match="is not a file of bands"):
        read_electronic(tmp_path / "missing.npz")
    np.save(tmp_path / "one.npy", np.ones(3))
    with pytest.raises(InvalidParameter, match="one array"):
        read_electronic(tmp_path / "one.npy")
    np.savez(path, density=np.ones(3))
    with pytest.raises(InvalidParameter, match="is not a file of bands"):
        read_electronic(path)
    np.savez(path, format="MDAPY electronic structure", version=2)
    with pytest.raises(InvalidParameter, match="from a later MDAPY"):
        read_electronic(path)


@pytest.mark.parametrize("result", RESULTS, ids=lambda r: type(r).__name__)
def test_a_damaged_file_says_what_it_lacks(tmp_path, result):
    path = tmp_path / "result.npz"
    write_electronic(path, result)
    whole = path.read_bytes()
    with np.load(path) as loaded:
        contents = {key: loaded[key] for key in loaded.files}
    for key in contents.keys() - {"format"}:
        np.savez(path, **{k: v for k, v in contents.items() if k != key})
        with pytest.raises(InvalidParameter, match=f"damaged: it has no '{key}'"):
            read_electronic(path)
    for key, value, match in (
        ("version", "one", "is damaged"),
        ("version", [1, 2], "is damaged"),
        ("kind", "BaderResult", "no result is called 'BaderResult'"),
    ):
        np.savez(path, **{**contents, key: np.array(value)})
        with pytest.raises(InvalidParameter, match=match):
            read_electronic(path)
    for key in contents.keys() & {"labels", "channels"}:
        np.savez(path, **{**contents, key: np.array("[[0.0,")})
        with pytest.raises(InvalidParameter, match="is damaged"):
            read_electronic(path)
    for part in (0.3, 0.9):
        path.write_bytes(whole[: int(part * len(whole))])
        with pytest.raises(InvalidParameter, match="is not a file of bands"):
            read_electronic(path)
