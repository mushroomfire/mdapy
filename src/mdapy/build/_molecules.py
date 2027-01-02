# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Small molecules in their measured geometries.

The geometries are those of the NIST Computational Chemistry Comparison and Benchmark
Database (CCCBDB, experimental geometries), which takes them from:

- water: A. R. Hoy and P. R. Bunker, J. Mol. Spectrosc. 74, 1 (1979)
- methanol: P. Venkateswarlu and W. Gordy, J. Chem. Phys. 23, 1200 (1955)
- ethanol, anti: S. Coussan, Y. Bouteiller, J. P. Perchard and W. Q. Zheng,
  J. Phys. Chem. A 102, 5789 (1998)
- ammonia, carbon dioxide, benzene: G. Herzberg, Electronic Spectra and Electronic
  Structure of Polyatomic Molecules (Van Nostrand, 1966)
- methane: E. Hirota, J. Mol. Spectrosc. 77, 213 (1979)
- nitrogen, oxygen: K. P. Huber and G. Herzberg, Constants of Diatomic Molecules
  (Van Nostrand Reinhold, 1979)

The water models, with their charges:

- SPC/E: H. J. C. Berendsen, J. R. Grigera and T. P. Straatsma, J. Phys. Chem. 91,
  6269 (1987)
- TIP3P: W. L. Jorgensen, J. Chandrasekhar, J. D. Madura, R. W. Impey and
  M. L. Klein, J. Chem. Phys. 79, 926 (1983)
"""

import numpy as np
import polars as pl

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.topology import Topology
from mdapy.errors import InvalidParameter


def _water(bond: float, angle: float) -> np.ndarray:
    """O, H and H from the length of the bonds in Å and the angle in degrees."""
    half = np.radians(angle) / 2
    x, y = bond * np.sin(half), bond * np.cos(half)
    return np.array([[0.0, 0.0, 0.0], [x, y, 0.0], [-x, y, 0.0]])


def _ring(radius: float) -> np.ndarray:
    """Six corners of a hexagon."""
    turn = np.pi / 3 * np.arange(6)
    return radius * np.stack([np.cos(turn), np.sin(turn), np.zeros(6)], axis=1)


_TETRAHEDRON = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])

# elements, positions in Å, bonds, charges in e
_MOLECULES = {
    "water": ("OHH", _water(0.9578, 104.478), [(0, 1), (0, 2)], None),
    "SPC/E": (
        "OHH",
        _water(1.0, np.degrees(np.arccos(-1 / 3))),
        [(0, 1), (0, 2)],
        [-0.8476, 0.4238, 0.4238],
    ),
    "TIP3P": ("OHH", _water(0.9572, 104.52), [(0, 1), (0, 2)], [-0.834, 0.417, 0.417]),
    "methanol": (
        "COHHHH",
        [
            [-0.0503, 0.6685, 0.0],
            [-0.0503, -0.7585, 0.0],
            [-1.0807, 1.0417, 0.0],
            [0.4650, 1.0417, 0.8924],
            [0.4650, 1.0417, -0.8924],
            [0.8544, -1.0677, 0.0],
        ],
        [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)],
        None,
    ),
    "ethanol": (
        "CCOHHHHHH",
        [
            [1.1879, -0.3829, 0.0],
            [0.0, 0.5526, 0.0],
            [-1.1867, -0.2472, 0.0],
            [-1.9237, 0.3850, 0.0],
            [2.0985, 0.2306, 0.0],
            [1.1184, -1.0093, 0.8869],
            [1.1184, -1.0093, -0.8869],
            [-0.0227, 1.1812, 0.8852],
            [-0.0227, 1.1812, -0.8852],
        ],
        [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5), (0, 6), (1, 7), (1, 8)],
        None,
    ),
    "methane": (
        "CHHHH",
        np.vstack([np.zeros(3), 1.087 / np.sqrt(3) * _TETRAHEDRON]),
        [(0, 1), (0, 2), (0, 3), (0, 4)],
        None,
    ),
    "ammonia": (
        "NHHH",
        [
            [0.0, 0.0, 0.0],
            [0.0, -0.9377, -0.3816],
            [0.8121, 0.4689, -0.3816],
            [-0.8121, 0.4689, -0.3816],
        ],
        [(0, 1), (0, 2), (0, 3)],
        None,
    ),
    "carbon dioxide": (
        "COO",
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.162], [0.0, 0.0, -1.162]],
        [(0, 1), (0, 2)],
        None,
    ),
    "nitrogen": ("NN", [[0.0, 0.0, 0.0], [0.0, 0.0, 1.098]], [(0, 1)], None),
    "oxygen": ("OO", [[0.0, 0.0, 0.0], [0.0, 0.0, 1.208]], [(0, 1)], None),
    "benzene": (
        "CCCCCCHHHHHH",
        np.vstack([_ring(1.397), _ring(1.397 + 1.084)]),
        [(k, (k + 1) % 6) for k in range(6)] + [(k, k + 6) for k in range(6)],
        None,
    ),
}

MOLECULES = tuple(_MOLECULES)
"""Names of the molecules that ``build_molecule`` makes."""


def _angles(bonds: list[tuple[int, int]], count: int) -> list[tuple[int, int, int]]:
    """Every pair of bonds that share an atom, which stands in the middle."""
    bonded = [[] for _ in range(count)]
    for i, j in bonds:
        bonded[i].append(j)
        bonded[j].append(i)
    return [
        (near[a], i, near[b])
        for i, near in enumerate(bonded)
        for a in range(len(near))
        for b in range(a + 1, len(near))
    ]


def _terms(atoms: list[tuple[int, ...]], elements: str) -> pl.DataFrame | None:
    """Terms with one type for each combination of elements, in the order in which
    they first occur."""
    if not atoms:
        return None
    numbers: dict[str, int] = {}
    types = []
    for term in atoms:
        name = "".join(elements[i] for i in term)
        types.append(numbers.setdefault(min(name, name[::-1]), len(numbers) + 1))
    width = len(atoms[0])
    return pl.DataFrame(
        {
            "atoms": pl.Series(np.array(atoms), dtype=pl.Array(pl.Int64, width)),
            "type": pl.Series(types, dtype=pl.Int32),
        }
    )


def build_molecule(name: str) -> System:
    """A small molecule in its measured geometry, or a water model.

    Parameters
    ----------
    name : str
        One of ``MOLECULES``: ``"water"``, ``"methanol"``, ``"ethanol"``,
        ``"methane"``, ``"ammonia"``, ``"carbon dioxide"``, ``"nitrogen"``,
        ``"oxygen"`` and ``"benzene"``, or the water models ``"SPC/E"`` and
        ``"TIP3P"``.

    Returns
    -------
    System
        The atoms in a box that is not periodic, with the ``molecule`` number 1 and
        the topology: the bonds and the angles, with one type for each combination of
        elements, in the order in which they first occur. The water models also have
        the ``charge`` column in e.

    Raises
    ------
    InvalidParameter
        If there is no molecule of this name.
    """
    if name not in _MOLECULES:
        raise InvalidParameter(
            f"unknown molecule {name!r}; choose from {', '.join(MOLECULES)}, or give a "
            "System"
        )
    elements, positions, bonds, charges = _MOLECULES[name]
    positions = np.asarray(positions, dtype=float)
    columns = {"molecule": np.ones(len(elements), dtype=np.int64)}
    if charges is not None:
        columns["charge"] = np.array(charges)
    return System(
        positions,
        Box.enclosing(positions, 2.0),
        elements=list(elements),
        topology=Topology(
            bonds=_terms(bonds, elements),
            angles=_terms(_angles(bonds, len(elements)), elements),
        ),
    ).with_columns(**columns)
