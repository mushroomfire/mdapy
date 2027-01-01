# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Files of atom probes: written byte by byte here and read, and round trips."""

import struct

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.analysis import atom_probe
from mdapy.analysis.atom_probe import Ranges, read_ranges, write_ranges
from mdapy.errors import FileFormatError, InvalidParameter, UnsupportedFormat
from mdapy.io import read, write

# x, y, z (nm), mass over charge (Da), time of flight (ns), standing and pulse
# voltage (V), x and y on the detector (mm), pulses, ions of the pulse
IONS = [
    (1.5, -2.25, 0.125, 26.984375, 812.5, 4500.0, 900.0, 10.5, -3.25, 17, 2),
    (-1.0, 3.5, 0.25, 13.4921875, 575.25, 4500.0, 900.0, -8.0, 12.75, 0, 0),
    (0.0, 0.0, 0.5, 58.75, 1190.0, 4501.5, 900.25, 0.0, 0.0, 4_000_000_000, 1),
]


def epos(order=">", ions=IONS):
    return b"".join(struct.pack(order + "9f2I", *ion) for ion in ions)


def pos(order=">", ions=IONS):
    return b"".join(struct.pack(order + "4f", *ion[:4]) for ion in ions)


def test_pos_bytes(tmp_path):
    # 1.5, -2.25, 0.125 nm and 27 Da
    data = bytes.fromhex("3FC00000 C0100000 3E000000 41D80000")
    (tmp_path / "a.pos").write_bytes(data)
    ions = read(tmp_path / "a.pos")
    assert ions["positions"].tolist() == [[15.0, -22.5, 1.25]]
    assert ions["mass_to_charge"].tolist() == [27.0]
    assert not ions.box.pbc.any()
    write(tmp_path / "b.pos", ions)
    assert (tmp_path / "b.pos").read_bytes() == data


def test_epos_columns(tmp_path):
    (tmp_path / "a.epos").write_bytes(epos())
    ions = read(tmp_path / "a.epos")
    table = np.array(IONS)
    np.testing.assert_array_equal(ions["positions"], 10 * table[:, :3])
    for column, name, scale in (
        (3, "mass_to_charge", 1),
        (4, "time_of_flight", 1),
        (5, "voltage", 1000),
        (6, "pulse_voltage", 1000),
        (7, "detector_x", 1),
        (8, "detector_y", 1),
        (9, "pulses", 1),
        (10, "ions_per_pulse", 1),
    ):
        np.testing.assert_array_equal(ions[name], table[:, column] / scale)
    assert ions["pulses"].dtype == np.int64
    write(tmp_path / "b.epos", ions)
    assert (tmp_path / "b.epos").read_bytes() == epos()


def test_epos_voltage_units(tmp_path):
    in_kv = [(*i[:5], i[5] / 1000, i[6] / 1000, *i[7:]) for i in IONS]
    (tmp_path / "v.epos").write_bytes(epos())
    (tmp_path / "kv.epos").write_bytes(epos(ions=in_kv))
    ions = read(tmp_path / "v.epos")
    np.testing.assert_allclose(
        read(tmp_path / "kv.epos")["voltage"], ions["voltage"], rtol=1e-7
    )
    write(tmp_path / "out.epos", ions, voltage_unit="kV")
    assert (tmp_path / "out.epos").read_bytes() == epos(ions=in_kv)
    forced = read(tmp_path / "v.epos", voltage_unit="kV")
    np.testing.assert_array_equal(forced["voltage"], 1000 * ions["voltage"])
    for action in (
        lambda: read(tmp_path / "v.epos", voltage_unit="mV"),
        lambda: write(tmp_path / "no.epos", ions, voltage_unit="mV"),
    ):
        with pytest.raises(InvalidParameter, match="voltage_unit"):
            action()


@pytest.mark.parametrize("name", ["a.pos", "a.epos", "a.epos.gz"])
def test_random_round_trip(tmp_path, monkeypatch, name):
    monkeypatch.setattr("mdapy.io._pos._IONS_AT_A_TIME", 300)
    rng = np.random.default_rng(0)
    n = 1000
    places = rng.normal(0, 200, (n, 3))
    ions = System(places, Box.enclosing(places)).with_columns(
        mass_to_charge=rng.uniform(1, 200, n),
        time_of_flight=rng.uniform(100, 3000, n),
        voltage=rng.uniform(2, 9, n),
        pulse_voltage=rng.uniform(0, 2, n),
        detector_x=rng.uniform(-40, 40, n),
        detector_y=rng.uniform(-40, 40, n),
        pulses=rng.integers(0, 2**32, n),
        ions_per_pulse=rng.integers(0, 9, n),
    )
    write(tmp_path / name, ions)
    back = read(tmp_path / name)
    assert set(back.table.columns) <= set(ions.table.columns)
    for column in back.table.columns:
        np.testing.assert_allclose(back[column], ions[column], rtol=6e-8)
    write(tmp_path / f"again{name}", back)
    assert (tmp_path / f"again{name}").read_bytes() == (tmp_path / name).read_bytes()


@pytest.mark.parametrize(
    "name, data, message",
    [
        ("a.pos", b"", "16 bytes for each ion"),
        ("a.pos", pos()[:-1], "47 bytes are not"),
        ("a.epos", epos()[:-4], "44 bytes for each ion"),
        ("a.pos", pos("<"), "little-endian"),
        ("a.epos", epos("<"), "little-endian"),
        ("a.pos", struct.pack(">8f", 1, 2, 3, 4, 1, 2, 3, np.nan), "of ion 1 is nan"),
        ("a.pos", b"these are no ions" + b"!" * 15, "not a POS file: x of ion 0"),
        ("a.pos", epos() * 4, "not a POS file"),
    ],
)
def test_refused_files(tmp_path, name, data, message):
    (tmp_path / name).write_bytes(data)
    with pytest.raises(FileFormatError, match=message):
        read(tmp_path / name)


def test_refused_systems(tmp_path):
    ion = System([[0.0, 0.0, 0.0]], Box.enclosing([[0.0, 0.0, 0.0]]))
    with pytest.raises(InvalidParameter, match="mass_to_charge"):
        write(tmp_path / "a.pos", ion)
    ion = ion.with_columns(mass_to_charge=[27.0])
    with pytest.raises(InvalidParameter, match="needs time_of_flight, voltage"):
        write(tmp_path / "a.epos", ion)
    with pytest.raises(InvalidParameter, match="finite"):
        write(tmp_path / "a.pos", ion.with_columns(mass_to_charge=[np.nan]))
    with pytest.raises(InvalidParameter, match="finite"):
        write(tmp_path / "a.pos", ion.with_columns(mass_to_charge=["27"]))
    with pytest.raises(InvalidParameter, match="at least one ion"):
        write(tmp_path / "a.pos", ion.gather(np.zeros(0, dtype=np.int64)))
    (tmp_path / "a.epos").write_bytes(epos())
    ions = read(tmp_path / "a.epos")
    for pulses in ([-1, 0, 0], [2**32, 0, 0], [0.5, 0, 0]):
        with pytest.raises(InvalidParameter, match="integers from 0"):
            write(tmp_path / "b.epos", ions.with_columns(pulses=pulses))
    assert not (tmp_path / "b.epos").exists()


RRNG = """\
# a comment
[Ions]
Number=3
Ion1=Al
Ion2=H
Ion3=O

[Ranges]
Number=5
Range1=13.3629 13.8335 vol:0.01661 Al:1 Color:33FFFF
Range2=26.7840 27.2700 Vol:0.01661 Al:1 Color:33FFFF
Range3 = 28.9310 29.1160 Vol:0.01661 Al:1 H:2 Color:FF0000
Range4=106.1250 213.4110 Vol:0.00000 Name: Noise Color:0000FF
Range5=42.8160 43.3110 Al:1 O:1 Name:
"""

RNG = """\
4 5
Fe
Fe 1.00 0.00 1.00
Ni
Ni 0.00 0.80 0.00
O
O 0.00 0.80 1.00
H
H 0.80 0.80 0.00
------------------- Fe Ni O H
. 53.6940 54.4660 1 0 0 0
. 59.6420 60.4820 0 1 0 0
. 15.9730 16.4960 0 0 1 0
. 0.9000 1.5590 0 0 0 1
. 71.5600 72.6640 1 0 1 0

--- polyatomic extension
1 1
FeO
FeO 0.00 1.00 0.00
------------------- FeO
. 71.5600 72.6640 1
"""


def same(a, b):
    assert (a.name, a.composition, a.color) == (b.name, b.composition, b.color)
    for field in ("low", "high", "volume"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_rrng(tmp_path):
    (tmp_path / "a.rrng").write_text(RRNG)
    ranges = read_ranges(tmp_path / "a.rrng")
    assert ranges.low.tolist() == [13.3629, 26.784, 28.931, 106.125, 42.816]
    assert ranges.high.tolist() == [13.8335, 27.27, 29.116, 213.411, 43.311]
    assert ranges.volume.tolist() == [16.61, 16.61, 16.61, 0, 0]
    assert ranges.composition == (
        {"Al": 1},
        {"Al": 1},
        {"Al": 1, "H": 2},
        {},
        {"Al": 1, "O": 1},
    )
    assert ranges.name == ("Al", "Al", "AlH2", "Noise", "AlO")
    assert ranges.color == ("33FFFF", "33FFFF", "FF0000", "0000FF", None)
    assert repr(ranges) == "Ranges(5: Al, AlH2, Noise, AlO)"
    write_ranges(tmp_path / "b.RRNG.gz", ranges)
    same(read_ranges(tmp_path / "b.RRNG.gz"), ranges)
    write_ranges(tmp_path / "c.rrng", ranges)
    text = (tmp_path / "c.rrng").read_text()
    assert "Range1=13.3629 13.8335 Vol:0.01661 Al:1 Color:33FFFF\n" in text
    assert text.startswith("[Ions]\nNumber=3\nIon1=Al\nIon2=AlH2\nIon3=AlO\n[Ranges]\n")


def test_rng(tmp_path):
    (tmp_path / "a.rng").write_text(RNG)
    ranges = read_ranges(tmp_path / "a.rng")
    assert ranges.name == ("Fe", "Ni", "O", "H", "FeO")
    assert ranges.low.tolist() == [53.694, 59.642, 15.973, 0.9, 71.56]
    assert ranges.high.tolist() == [54.466, 60.482, 16.496, 1.559, 72.664]
    assert ranges.color == ("FF00FF", "00CC00", "00CCFF", "CCCC00", None)
    write_ranges(tmp_path / "b.rng", ranges)
    same(read_ranges(tmp_path / "b.rng"), ranges)
    # the other format loses nothing of it
    write_ranges(tmp_path / "b.rrng", ranges)
    same(read_ranges(tmp_path / "b.rrng"), ranges)
    # an element without a color, and a range that is no element
    plain = Ranges([1, 26], [2, 28], [{}, {"Al": 1}], name=["noise", "Al"])
    write_ranges(tmp_path / "c.rng", plain)
    back = read_ranges(tmp_path / "c.rng")
    assert back.name == ("none", "Al") and back.color == (None, "808080")


@pytest.mark.parametrize(
    "name, old, new, line, message",
    [
        ("a.rrng", "13.3629 13.8335", "13,3 13,8", 10, "not numbers"),
        ("a.rrng", "26.7840 27.2700 Vol:0.01661 Al:1 Color:33FFFF", "26.8", 11, "two"),
        ("a.rrng", "Al:1 H:2", "Al:1 Xx:2", 12, "'Xx' is not an element"),
        ("a.rrng", "Al:1 H:2", "Al:1 H:two", 12, "H needs a number, not 'two'"),
        ("a.rrng", "Al:1 H:2", "Al:1 H2", 12, "cannot read"),
        ("a.rrng", "Al:1 H:2", "Al:1 H:0", None, "positive integer"),
        ("a.rrng", "Range2", "Range1", 11, "Range1 appears twice"),
        ("a.rrng", "Number=5", "Number=6", None, "states 6 ranges but has 5"),
        ("a.rrng", "Range", "Rang", None, "no line such as Range1"),
        ("a.rrng", "26.7840", "13.7", None, "overlap"),
        ("a.rrng", "26.7840", "28", None, "is empty"),
        ("a.rng", "4 5\n", "4\n", 1, "first line"),
        ("a.rng", "O 0.00 0.80 1.00", "O 0.00 0.80", 7, "three numbers"),
        ("a.rng", "O 0.00 0.80 1.00", "O 0.00 blue 1", 7, "three numbers"),
        ("a.rng", "O 0.00 0.80 1.00", "Q 0.00 0.80 1.00", 7, "'Q' is not an element"),
        ("a.rng", "- Fe Ni", "- Ni Fe", 10, "must start with dashes and Fe Ni O H"),
        ("a.rng", "1.5590 0 0 0 1", "1.5590 0 0 1", 14, "4 numbers of atoms"),
        ("a.rng", "1.5590 0 0 0 1", "1.5590 0 0 0 -1", 14, "4 numbers of atoms"),
        ("a.rng", "0.9000 1.5590", "0.9000 x", 14, "not numbers"),
        ("a.rng", "4 5\n", "4 9\n", 17, "two limits"),
        ("a.rng", "4 5\n", "4 0\n", None, "no ranges"),
        ("a.rng", RNG[4:], "", None, "ends before all elements"),
    ],
)
def test_refused_ranges(tmp_path, name, old, new, line, message):
    text = {"a.rrng": RRNG, "a.rng": RNG}[name]
    assert old in text
    (tmp_path / name).write_text(text.replace(old, new))
    with pytest.raises(FileFormatError, match=message) as error:
        read_ranges(tmp_path / name)
    assert error.value.line == line


def test_ranges_checks(tmp_path):
    good = Ranges([1], [2], [{"H": 1}])
    for name in ("a.txt", "rng"):
        for action in (read_ranges, lambda path: write_ranges(path, good)):
            with pytest.raises(UnsupportedFormat, match="rrng or .rng"):
                action(tmp_path / name)
    for wrong, message in (
        (dict(low=["a"]), "low must be finite"),
        (dict(high=[np.inf]), "high must be finite"),
        (dict(high=[2, 3]), "one entry"),
        (dict(composition=[{"Xx": 1}]), "not an element"),
        (dict(composition=[{"H": 1.5}]), "positive"),
        (dict(composition=[{"H": True}]), "positive"),
        (dict(volume=[-1]), "negative"),
        (dict(color=["red"]), "hexadecimal"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            Ranges(**{"low": [1], "high": [2], "composition": [{"H": 1}], **wrong})
    with pytest.raises(InvalidParameter, match="no ranges"):
        write_ranges(tmp_path / "a.rrng", Ranges([], [], []))
    with pytest.raises(InvalidParameter, match="spaces and colons"):
        write_ranges(tmp_path / "a.rrng", Ranges([1], [2], [{}], name=["a b"]))


def test_find():
    # in no order, two of them touch
    ranges = Ranges([20, 10, 30], [30, 12, 31], [{"Al": 1}, {"C": 1}, {"P": 1}])
    values = [9.9, 10, 11.9, 12, 19, 20, 29.99, 30, 31, np.nan]
    assert ranges.find(values).tolist() == [-1, 1, 1, -1, -1, 0, 0, 2, -1, -1]
    assert Ranges([], [], []).find(values).tolist() == [-1] * 10
    rng = np.random.default_rng(1)
    edges = np.sort(rng.uniform(0, 100, 40))
    order = rng.permutation(20)
    low, high = edges[::2][order], edges[1::2][order]
    ranges = Ranges(low, high, [{"H": 1}] * 20)
    values = rng.uniform(-1, 101, 5000)
    inside = (values[:, None] >= low) & (values[:, None] < high)
    np.testing.assert_array_equal(
        ranges.find(values), np.where(inside.any(1), inside.argmax(1), -1)
    )


def test_atoms(tmp_path):
    (tmp_path / "a.epos").write_bytes(epos())
    ions = read(tmp_path / "a.epos")
    ranges = Ranges([26, 58, 13], [28, 59, 14], [{"Al": 1}, {"Al": 1, "O": 2}, {}])
    atoms = ranges.atoms(ions)
    assert list(atoms["element"]) == ["Al", "Al", "O", "O"]
    assert atoms["ion"].tolist() == [0, 2, 2, 2]
    np.testing.assert_array_equal(atoms["positions"], ions["positions"][[0, 2, 2, 2]])
    np.testing.assert_array_equal(atoms["voltage"], ions["voltage"][[0, 2, 2, 2]])
    assert len(Ranges([1], [2], [{"H": 1}]).atoms(ions)) == 0
    assert len(Ranges([], [], []).atoms(ions)) == 0
    with pytest.raises(InvalidParameter, match="mass_to_charge"):
        ranges.atoms(System([[0.0, 0.0, 0.0]], Box(1.0)))


def test_hits_of_a_file_are_reconstructed(tmp_path):
    """A reconstruction, written as an instrument would and built anew from the
    hits in the file."""
    rng = np.random.default_rng(2)
    n = 500
    x, y = rng.uniform(-20, 20, (2, n))
    element = rng.choice(["Al", "O"], n)
    settings = dict(atomic_volume=16.6, compression=1.5, radius=400)
    hits = atom_probe.DetectorHits(
        x, y, flight_length=90, element=element, voltage=np.linspace(3, 4, n)
    )
    before = atom_probe.reconstruct(hits, **settings)
    write(
        tmp_path / "a.epos",
        before.with_columns(
            mass_to_charge=np.where(element == "Al", 27.0, 16.0),
            time_of_flight=np.full(n, 500.0),
            pulse_voltage=np.zeros(n),
            detector_x=x,
            detector_y=y,
            pulses=np.ones(n, dtype=int),
            ions_per_pulse=np.ones(n, dtype=int),
        ),
    )
    atoms = Ranges([15, 26], [17, 28], [{"O": 1}, {"Al": 1}]).atoms(
        read(tmp_path / "a.epos")
    )
    assert list(atoms["element"]) == list(element)
    after = atom_probe.reconstruct(
        atom_probe.DetectorHits(
            atoms["detector_x"],
            atoms["detector_y"],
            flight_length=90,
            element=atoms["element"],
            voltage=atoms["voltage"],
        ),
        **settings,
    )
    np.testing.assert_allclose(after["positions"], before["positions"], atol=1e-4)
    np.testing.assert_allclose(atoms["positions"], before["positions"], atol=1e-4)
