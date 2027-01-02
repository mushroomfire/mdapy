# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Ice with disordered hydrogen atoms.

The oxygen atoms sit on the sites of lonsdaleite (ice Ih) or diamond (ice Ic). Each
hydrogen bond is a directed edge from the molecule that donates the hydrogen atom, and
the ice rules of J. D. Bernal and R. H. Fowler, J. Chem. Phys. 1, 515 (1933), and
L. Pauling, J. Am. Chem. Soc. 57, 2680 (1935), ask for two outgoing and two incoming
edges at every oxygen atom. Such orientations are sampled by reversing random closed
loops of directed edges, as by A. Rahman and F. H. Stillinger, J. Chem. Phys. 57,
4009 (1972): follow random outgoing edges from a random molecule until the path meets
itself, and reverse the loop found. A loop and its reverse are proposed with the same
probability, so the moves favor no configuration. The net dipole of the cell is the
sum of the box vectors that the donor bonds wind around, a vector of integers, which
only loops that wind around the box change.

Cell of ice Ih at 250 K: K. Rottger, A. Endriss, J. Ihringer, S. Doyle and W. F. Kuhs,
Acta Cryst. B 50, 644 (1994).
"""

import itertools
from collections.abc import Sequence

import numpy as np

from mdapy.build._molecules import build_molecule
from mdapy.build._packing import _AVOGADRO, _copies, _mass
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter

# ice Ih at 250 K
_A, _C = 4.51842, 7.35556
_IDEAL = np.sqrt(8 / 3)  # c / a of regular tetrahedra
_WATER = ("water", "SPC/E", "TIP3P")
# up to this many molecules, the chain passes through states with a net dipole: in a
# small box, most loops wind around it
_SMALL = 1000
# at least this many loops are reversed, and this many for each molecule
_LEAST, _EACH = 5000, 2


def _sites(structure: str) -> np.ndarray:
    """(8, 3) the fractional positions of the oxygen atoms in the orthogonal cell."""
    if structure == "Ih":  # a x sqrt(3) a x c
        half = np.array(
            [[0, 1 / 3, 0], [0, 1 / 3, 3 / 8], [0.5, 1 / 6, 0.5], [0.5, 1 / 6, 7 / 8]]
        )
        return np.vstack([half, half + [0.5, 0.5, 0]]) + [0.25, 0, 1 / 16]
    fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    return np.vstack([fcc, fcc + 0.25]) + 1 / 8


def _bonds(sites: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, ...]:
    """The 16 hydrogen bonds of a cell: the first and the second site, the cell of the
    second one, and the unit vector from the first to the second."""
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    vectors = (sites[None, :, None] + shifts[None, None] - sites[:, None, None]) * (
        lengths
    )
    distances = np.linalg.norm(vectors, axis=3)
    near = (distances > 0) & (distances < 1.2 * distances[distances > 0].min())
    i, j, k = np.nonzero(near)
    once = i < j  # no bond joins a site to its own image
    i, j, k = i[once], j[once], k[once]
    unit = vectors[i, j, k] / distances[i, j, k][:, None]
    return i, j, shifts[k], unit


def _unpolarized(i: np.ndarray, j: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Every orientation of the 16 bonds of one cell that obeys the ice rules and
    has no net dipole: +1 where the first site donates the hydrogen atom."""
    ways = 1 - 2 * ((np.arange(2**16)[:, None] >> np.arange(16)) & 1)
    incidence = np.zeros((16, 8), dtype=int)
    incidence[np.arange(16), i] = 1
    incidence[np.arange(16), j] = -1
    good = (ways @ incidence == 0).all(axis=1) & (ways @ shift == 0).all(axis=1)
    return ways[good]


def _reverse_loops(
    out: list[list[int]],
    head: list[int],
    code: list[int],
    allowed: set[int],
    moves: int,
    rng: np.random.Generator,
) -> None:
    """Reverse random loops of the directed graph ``out``, whose edge h goes to
    ``head[h]``, is h ^ 1 the other way round and adds ``code[h]`` to the winding of
    a loop. The winding of the donor bonds starts at zero, may visit the values in
    ``allowed``, and is zero after the last of the ``moves`` counted, which are those
    that end with no winding."""
    n = len(out)
    winding, counted = 0, 0
    block = 1 << 16
    sides: list[int] = []
    step = 0
    while True:
        for start in rng.integers(n, size=1024).tolist():
            v = start
            seen = {v: 0}
            path = []
            while True:
                if step == len(sides):
                    sides, step = rng.integers(2, size=block).tolist(), 0
                h = out[v][sides[step]]
                step += 1
                path.append(h)
                v = head[h]
                if v in seen:
                    break
                seen[v] = len(path)
            loop = path[seen[v] :]
            turn = winding - 2 * sum([code[h] for h in loop])
            if turn in allowed:
                winding = turn
                back = loop[-1] ^ 1
                for h in loop:
                    pair = out[head[h ^ 1]]
                    pair[pair[1] == h] = back
                    back = h ^ 1
            if not winding:
                counted += 1
                if counted == moves:
                    return


def _oriented(
    structure: str, counts: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """The fractional positions of the oxygen atoms, and for each molecule the unit
    vectors along its two donor bonds in the lattice of regular tetrahedra."""
    sites = _sites(structure)
    # the ideal cell in units of a
    ideal = np.array([1.0, np.sqrt(3), _IDEAL]) if structure == "Ih" else np.ones(3)
    i, j, shift, unit = _bonds(sites, ideal)
    ways = _unpolarized(i, j, shift)
    way = ways[rng.integers(len(ways))]

    cells = np.stack(np.indices(tuple(counts)).reshape(3, -1), axis=1)
    number = len(cells)
    index = np.arange(number)[:, None]
    other = (cells[:, None] + shift[None]) % counts
    other = (other[..., 0] * counts[1] + other[..., 1]) * counts[2] + other[..., 2]
    first = (8 * index + i).ravel()
    second = (8 * other + j).ravel()
    # half edges: h goes from first to second for even h, and back for odd h
    head = np.stack([second, first], axis=1).ravel()
    vectors = np.tile(np.stack([unit, -unit], axis=1).reshape(-1, 3), (number, 1))
    base = 1 << 32
    codes = shift @ np.array([base**2, base, 1], dtype=object)
    code = [c for k in codes.tolist() for c in (k, -k)] * number

    donates = np.tile(way, number) > 0
    donor_edges = 2 * np.arange(len(first)) + ~donates
    tails = head[donor_edges ^ 1]
    out = donor_edges[np.argsort(tails, kind="stable")].reshape(-1, 2).tolist()

    allowed = {0}
    n = 8 * number
    if n <= _SMALL:  # a net dipole of at most two box vectors along each axis
        turns = np.array([c * base ** (2 - k) for k, c in enumerate(counts.tolist())])
        allowed = {
            int(np.dot(w, turns)) for w in itertools.product((-2, 0, 2), repeat=3)
        }
    _reverse_loops(out, head.tolist(), code, allowed, max(_LEAST, _EACH * n), rng)
    positions = (cells[:, None] + sites[None]).reshape(-1, 3) / counts
    return positions, vectors[np.array(out)]


def build_ice(
    structure: str = "Ih",
    repeat: int | Sequence[int] = (1, 1, 1),
    *,
    water: str = "water",
    a: float | None = None,
    c: float | None = None,
    density: float | None = None,
    seed: int | np.random.Generator | None = None,
) -> System:
    """Ice Ih or Ic with disordered hydrogen atoms, which obeys the ice rules and has
    no net dipole. Each molecule has two hydrogen bonds to donate and two to accept,
    and each hydrogen bond has one hydrogen atom. Only the geometry is built.

    Parameters
    ----------
    structure : str, optional
        "Ih", hexagonal ice, or "Ic", cubic ice. Default "Ih".
    repeat : int32 or sequence of 3 int32, optional
        Number of cells of 8 molecules along x, y and z. The cell of ice Ih is
        orthogonal, a by sqrt(3) a by c, and the cell of ice Ic is cubic. Default
        (1, 1, 1).
    water : str, optional
        The molecule: "water", in its measured geometry, or the model "SPC/E" or
        "TIP3P", which adds charges. Default "water".
    a : float64, optional
        Lattice constant in Å. Default 4.51842 for ice Ih, at 250 K, and 6.3835
        for ice Ic, which gives both the same density.
    c : float64, optional
        Lattice constant c of ice Ih in Å. Default 7.35556, or, with ``a``, the
        value that keeps c / a.
    density : float64, optional
        Density in g/cm³, instead of ``a`` and ``c``; c / a stays.
    seed : int64 or numpy.random.Generator, optional
        Seed of the directions of the hydrogen bonds.

    Returns
    -------
    System
        The molecules, each O, H, H, in a periodic orthogonal box, with the
        ``molecule`` number, the ``image`` flags, the bonds and the angles, and with
        the ``charge`` column in e for a water model. The oxygen atoms are on the
        sites of the lattice.

    Raises
    ------
    InvalidParameter
        If a value is unknown or has the wrong shape or sign, if ``density`` comes
        with ``a`` or ``c``, or ``c`` with ice Ic.
    """
    if structure not in ("Ih", "Ic"):
        raise InvalidParameter(f'structure must be "Ih" or "Ic", not {structure!r}')
    if water not in _WATER:
        raise InvalidParameter(
            f"water must be one of {', '.join(map(repr, _WATER))}, not {water!r}"
        )
    counts = np.array(repeat)
    if counts.ndim == 0:
        counts = np.full(3, counts)
    if (
        counts.shape != (3,)
        or not np.issubdtype(counts.dtype, np.integer)
        or (counts < 1).any()
    ):
        raise InvalidParameter(
            f"repeat must be a positive integer or three, not {repeat!r}"
        )
    for name, value in (("a", a), ("c", c), ("density", density)):
        if value is not None and not (np.ndim(value) == 0 and 0 < value < np.inf):
            raise InvalidParameter(f"{name} must be a positive number, not {value!r}")
    if structure == "Ic" and c is not None:
        raise InvalidParameter("c is for ice Ih only")
    if density is not None and (a is not None or c is not None):
        raise InvalidParameter("give either density or lattice constants")

    molecule = build_molecule(water)
    # the volume of 8 molecules of ice Ih at 250 K, two hexagonal cells of 4
    volume = np.sqrt(3) * _A**2 * _C
    if density is not None:
        volume = 8 * _mass(molecule) / _AVOGADRO / density * 1e24
        if structure == "Ih":
            a = (volume / (np.sqrt(3) * _C / _A)) ** (1 / 3)
    if structure == "Ih":
        a = _A if a is None else float(a)
        c = a * _C / _A if c is None else float(c)
        lengths = np.array([a, np.sqrt(3) * a, c])
    else:
        lengths = np.full(3, volume ** (1 / 3) if a is None else float(a))

    sites, donor = _oriented(structure, counts, np.random.default_rng(seed))
    box = Box(counts * lengths)
    oxygen = box.to_cartesian(sites)
    geometry = molecule["positions"]
    hydrogen = geometry[1] - geometry[0]
    bond = np.linalg.norm(hydrogen)
    half = np.arccos(hydrogen @ (geometry[2] - geometry[0]) / bond**2) / 2
    # the bisector of the two donor bonds, and the direction across it in their plane
    along = donor[:, 0] + donor[:, 1]
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    across = donor[:, 0] - donor[:, 1]
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    along, across = bond * np.cos(half) * along, bond * np.sin(half) * across
    positions = np.stack(
        [oxygen, oxygen + along + across, oxygen + along - across], axis=1
    )
    wrapped, image = box.wrap(positions.reshape(-1, 3))
    return _copies(molecule, len(oxygen), box).with_columns(
        positions=wrapped, image=image
    )
