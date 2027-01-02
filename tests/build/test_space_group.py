# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Crystals from their space group, against the multiplicities of the
International Tables, spglib and pymatgen."""

import numpy as np
import pytest
import spglib

import mdapy
from mdapy.analysis import SpaceGroup
from mdapy.build import build_from_space_group
from mdapy.errors import InvalidParameter

from lattices import same_crystal

# the multiplicity of the general position of each space group (International
# Tables A), by runs of consecutive numbers of one multiplicity
_MULTIPLICITIES = """
1:1 2:2 3:2 4:2 5:4 6:2 7:2 8:4 9:4 10:4 11:4 12:8 13:4 14:4 15:8 16:4 17:4
18:4 19:4 20:8 21:8 22:16 23:8 24:8 25:4 26:4 27:4 28:4 29:4 30:4 31:4 32:4
33:4 34:4 35:8 36:8 37:8 38:8 39:8 40:8 41:8 42:16 43:16 44:8 45:8 46:8 47:8
48:8 49:8 50:8 51:8 52:8 53:8 54:8 55:8 56:8 57:8 58:8 59:8 60:8 61:8 62:8
63:16 64:16 65:16 66:16 67:16 68:16 69:32 70:32 71:16 72:16 73:16 74:16
75:4 76:4 77:4 78:4 79:8 80:8 81:4 82:8 83:8 84:8 85:8 86:8 87:16 88:16
89:8 90:8 91:8 92:8 93:8 94:8 95:8 96:8 97:16 98:16 99:8 100:8 101:8 102:8
103:8 104:8 105:8 106:8 107:16 108:16 109:16 110:16 111:8 112:8 113:8 114:8
115:8 116:8 117:8 118:8 119:16 120:16 121:16 122:16 123:16 124:16 125:16
126:16 127:16 128:16 129:16 130:16 131:16 132:16 133:16 134:16 135:16 136:16
137:16 138:16 139:32 140:32 141:32 142:32 143:3 144:3 145:3 146:9 147:6 148:18
149:6 150:6 151:6 152:6 153:6 154:6 155:18 156:6 157:6 158:6 159:6 160:18
161:18 162:12 163:12 164:12 165:12 166:36 167:36 168:6 169:6 170:6 171:6 172:6
173:6 174:6 175:12 176:12 177:12 178:12 179:12 180:12 181:12 182:12 183:12
184:12 185:12 186:12 187:12 188:12 189:12 190:12 191:24 192:24 193:24 194:24
195:12 196:48 197:24 198:12 199:24 200:24 201:24 202:96 203:96 204:48 205:24
206:48 207:24 208:24 209:96 210:96 211:48 212:24 213:24 214:48 215:24 216:96
217:48 218:24 219:96 220:48 221:48 222:48 223:48 224:48 225:192 226:192
227:192 228:192 229:96 230:96
"""
MULTIPLICITY = {
    int(n): int(m) for n, m in (word.split(":") for word in _MULTIPLICITIES.split())
}


def _lattice(number):
    """Lattice parameters of the crystal system, large enough that no two
    atoms of the general position come close."""
    if number <= 2:
        return dict(a=20, b=23, c=26, alpha=80, beta=95, gamma=105)
    if number <= 15:
        return dict(a=20, b=23, c=26, beta=100)
    if number <= 74:
        return dict(a=20, b=23, c=26)
    if number <= 194:
        return dict(a=20, c=24)
    return dict(a=20)


def _number(system):
    kinds = np.unique(system.table["element"].to_list(), return_inverse=True)[1]
    cell = (system.box.matrix, system.box.to_fractional(system["positions"]), kinds)
    return spglib.get_symmetry_dataset(cell, symprec=1e-5).number


def test_every_space_group():
    # two kinds of atoms, as one general position alone may have more symmetry
    positions = [(0.2152, 0.6393, 0.8051), (0.9637, 0.1505, 0.4822)]
    for number in range(1, 231):
        system = build_from_space_group(
            number, ["Cu", "Al"], positions, **_lattice(number)
        )
        assert len(system) == 2 * MULTIPLICITY[number], number
        assert _number(system) == number


def test_special_positions_and_rounded_coordinates():
    # wurtzite with thirds to four digits: 2b of P6_3mc, not 6 atoms
    system = build_from_space_group(
        "P6_3mc",
        ["Zn", "O"],
        [(0.3333, 0.6667, 0.0), (0.3333, 0.6667, 0.3821)],
        a=3.25,
        c=5.21,
    )
    assert len(system) == 4
    assert SpaceGroup().compute(system).number == 186
    # the atoms are ordered by z, then y, then x
    x, y, z = np.round(system["positions"], 6).T
    assert (np.lexsort((x, y, z)) == np.arange(4)).all()
    # a single position, as a plain tuple
    copper = build_from_space_group(225, "Cu", (0, 0, 0), a=3.615)
    assert len(copper) == 4 and copper.table["element"].to_list() == ["Cu"] * 4


def test_close_atoms_are_warned_of():
    with pytest.warns(UserWarning, match="too few digits"):
        build_from_space_group(225, "Cu", (0.0, 0.0, 0.03), a=3.6)


@pytest.mark.parametrize(
    "number, sites, lattice",
    [
        (1, [("Cu", (0.1, 0.2, 0.3))], (3, 4, 5, 80, 95, 105)),
        (2, [("Cu", (0.1, 0.2, 0.3))], (3, 4, 5, 80, 95, 105)),
        (14, [("Si", (0.1, 0.2, 0.3))], (5, 6, 7, 90, 100, 90)),
        (62, [("Fe", (0.18, 0.25, 0.06)), ("C", (0.88, 0.25, 0.83))], (5, 6.7, 4.5, 90, 90, 90)),
        (139, [("Al", (0, 0.5, 0.25)), ("Ti", (0, 0, 0))], (3.8, 3.8, 8.6, 90, 90, 90)),
        (166, [("Sb", (0, 0, 0.234))], (4.3, 4.3, 11.3, 90, 90, 120)),
        (194, [("Mg", (1 / 3, 2 / 3, 0.062)), ("Zn", (0.83, 0.66, 0.25))], (5.2, 5.2, 8.5, 90, 90, 120)),
        (221, [("Sr", (0.5, 0.5, 0.5)), ("Ti", (0, 0, 0)), ("O", (0.5, 0, 0))], (3.9, 3.9, 3.9, 90, 90, 90)),
        (225, [("Na", (0, 0, 0)), ("Cl", (0.5, 0.5, 0.5))], (5.6, 5.6, 5.6, 90, 90, 90)),
        (227, [("Si", (0, 0, 0))], (5.43, 5.43, 5.43, 90, 90, 90)),
    ],
)  # fmt: skip
def test_as_pymatgen(number, sites, lattice):
    core = pytest.importorskip("pymatgen.core")
    # pymatgen takes origin choice 1 of Fd-3m, whose 8a is (0, 0, 0)
    ours = build_from_space_group(
        number,
        [e for e, _ in sites],
        [p for _, p in sites],
        **dict(zip(("a", "b", "c", "alpha", "beta", "gamma"), lattice)),
        setting="1" if number == 227 else None,
    )
    theirs = core.Structure.from_spacegroup(
        number,
        core.Lattice.from_parameters(*lattice),
        [e for e, _ in sites],
        [list(p) for _, p in sites],
        tol=1e-3,
    )
    assert len(ours) == len(theirs)
    mine = ours.box.to_fractional(ours["positions"])
    names = ours.table["element"].to_list()
    for site in theirs:
        d = mine - site.frac_coords
        d -= np.round(d)
        k = int(np.linalg.norm(d, axis=1).argmin())
        assert np.linalg.norm(d[k] @ ours.box.matrix) < 0.05
        assert names[k] == site.species_string


def test_settings():
    # the two origins of diamond: 8a at (1/8,1/8,1/8) or (0,0,0)
    two = build_from_space_group(227, "Si", (1 / 8,) * 3, a=5.43)
    one = build_from_space_group(227, "Si", (0, 0, 0), a=5.43, setting="1")
    assert len(two) == 8 and same_crystal(two, one)
    assert len(build_from_space_group(227, "Si", (0, 0, 0), a=5.43)) == 16  # 16c
    # hexagonal and rhombohedral axes of R-3m: antimony, three times the atoms
    hexagonal = build_from_space_group(166, "Sb", (0, 0, 0.234), a=4.3, c=11.3)
    a = np.sqrt((4.3**2 / 3) + 11.3**2 / 9)
    alpha = 2 * np.degrees(np.arcsin(4.3 / (2 * a)))
    rhombohedral = build_from_space_group(
        "R-3m", "Sb", (0.234,) * 3, a=a, alpha=alpha, setting="R"
    )
    assert len(hexagonal) == 6 and len(rhombohedral) == 2
    assert SpaceGroup().compute(rhombohedral).number == 166
    assert mdapy.NeighborList.build(rhombohedral, 3.5).distances.min() == pytest.approx(
        mdapy.NeighborList.build(hexagonal, 3.5).distances.min()
    )
    # the unique axis of a monoclinic group, by choice or by symbol
    b = build_from_space_group("P21/c", "Si", (0.1, 0.2, 0.3), a=5, b=6, c=7, beta=100)
    n = build_from_space_group("P21/n", "Si", (0.1, 0.2, 0.3), a=5, b=6, c=7, beta=100)
    long = build_from_space_group(
        "P 1 2_1/n 1", "Si", (0.1, 0.2, 0.3), a=5, b=6, c=7, beta=100
    )
    assert same_crystal(n, long) and not same_crystal(b, n)
    z = build_from_space_group(
        14, "Si", (0.1, 0.2, 0.3), a=5, b=6, c=7, gamma=100, setting="c1"
    )
    assert _number(z) == 14
    # Pbnm is another setting of Pnma: the axes in another order
    standard = build_from_space_group("Pnma", "Si", (0.1, 0.25, 0.2), a=5, b=6, c=7)
    other = build_from_space_group("Pbnm", "Si", (0.2, 0.1, 0.25), a=7, b=5, c=6)
    assert len(standard) == len(other) == 4
    np.testing.assert_allclose(
        np.sort(mdapy.NeighborList.build(standard, 4).distances),
        np.sort(mdapy.NeighborList.build(other, 4).distances),
    )


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"space_group": 0}, "a number from 1 to 230"),
        ({"space_group": 231}, "a number from 1 to 230"),
        ({"space_group": 2.5}, "a number from 1 to 230"),
        ({"space_group": "Fm3x"}, "not a space group symbol"),
        ({"setting": "2"}, "must be left out"),
        ({"space_group": 227, "setting": "3"}, r"must be one of \['1', '2'\]"),
        ({"a": -1.0}, "a must be a positive number"),
        ({"a": "3"}, "a must be a positive number"),
        ({"a": np.inf}, "a must be a positive number"),
        ({"b": 4.0}, "cubic and needs b = a, not 4.0"),
        ({"gamma": 120}, "needs gamma = 90, not 120"),
        ({"space_group": 194}, "hexagonal and needs c"),
        ({"space_group": 194, "c": 5, "gamma": 90}, "needs gamma = 120"),
        ({"space_group": 62, "c": 5}, "orthorhombic and needs b"),
        ({"space_group": 14, "b": 5, "c": 5}, "monoclinic and needs beta"),
        ({"space_group": 14, "b": 5, "c": 5, "beta": 100, "alpha": 80}, "needs alpha = 90"),
        ({"space_group": 166, "setting": "R"}, "rhombohedral and needs alpha"),
        ({"space_group": 166, "setting": "R", "alpha": 60, "beta": 70}, "needs beta = alpha"),
        ({"space_group": 1, "b": 4, "c": 5, "alpha": 10, "beta": 100, "gamma": 20}, "no cell has"),
        ({"space_group": 1, "b": 4, "c": 5, "alpha": 90, "beta": 90, "gamma": 180}, "no cell has"),
        ({"tolerance": 0.0}, "tolerance must be a positive number"),
        ({"positions": "x"}, r"positions must be \(N, 3\)"),
        ({"positions": [(0, 0)]}, r"positions must be \(N, 3\)"),
        ({"positions": []}, r"positions must be \(N, 3\)"),
        ({"positions": [(0, 0, np.nan)]}, "must be finite"),
        ({"elements": ["Cu", "Al"]}, "2 elements for 1 positions"),
        ({"elements": "Xx"}, "unknown element"),
        ({"elements": [1]}, "unknown element"),
        ({"positions": [(0, 0, 0), (0.5, 0.5, 0)], "elements": "Cu"}, "atoms 0 and 1"),
        ({"positions": [(0, 0, 0), (0, 0, 0.0001)], "elements": "Cu"}, "atoms 0 and 1"),
    ],
)  # fmt: skip
def test_invalid_arguments(arguments, message):
    options = {"space_group": 225, "elements": "Cu", "positions": (0, 0, 0), "a": 3.6}
    with pytest.raises(InvalidParameter, match=message):
        build_from_space_group(**(options | arguments))
