# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Where the surroundings of an atom in one state of a kinetic Monte Carlo are
those of an atom in another: rigid motions, a rotation or a reflection and a
shift, that take the atoms near one onto those near the other, found from the
places of two neighbors, and the atoms of whole states paired by such a
motion."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import polars as pl

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.neighbor import NeighborList

# the nearest neighbors whose distances tell most atoms apart at once
_DISTANCES = 64
# the first pairing after a motion from the places of two neighbors, each off
# by the tolerance: these many nearest atoms within this many Å
_FIRST, _LOOSE = 20, 0.6
# columns of the atoms that a potential may read: atoms are alike when equal
_ALIKE = ("element", "type", "mass", "charge", "magmoms")


def kinds(system: System) -> np.ndarray:
    """(N,) int64, equal for atoms that may stand for each other."""
    table = system.table
    columns = [np.zeros((len(system), 1))]
    for name in _ALIKE:
        if name in table.columns:
            series = table[name]
            if name == "element":
                series = series.to_physical()
            columns.append(series.to_numpy().astype(float).reshape(len(system), -1))
    return np.unique(np.hstack(columns), axis=0, return_inverse=True)[1].reshape(-1)


@dataclass(frozen=True)
class Motion:
    """The rigid motion x -> to + (x - pivot) turn of rows of positions; with
    local, one that does not take the periodic box onto itself, of the image
    of each atom nearest to the pivot alone."""

    turn: np.ndarray
    pivot: np.ndarray
    to: np.ndarray
    local: bool = False

    def places(self, positions: np.ndarray, box: Box) -> np.ndarray:
        d = positions - self.pivot
        if self.local:
            d = box.minimum_image(d)
        return self.to + d @ self.turn

    def then(self, other: "Motion") -> "Motion":
        """This motion and other after it."""
        return Motion(
            self.turn @ other.turn,
            self.pivot,
            other.to + (self.to - other.pivot) @ other.turn,
            self.local or other.local,
        )


def shift(vector: np.ndarray) -> Motion:
    """The motion that only shifts by a vector."""
    return Motion(np.eye(3), np.zeros(3), np.asarray(vector, dtype=float))


class Surroundings:
    """A state with the neighbors of its atoms within reach.

    Parameters
    ----------
    system : System
        The state.
    kind : numpy.ndarray
        (N,) int64 of kinds, the same in every state.
    held : numpy.ndarray or None
        (N, 3) bool, the directions each atom may move along; None for all.
    reach : float
        How far around an atom, in Å, its surroundings extend.
    """

    def __init__(
        self,
        system: System,
        kind: np.ndarray,
        movable: np.ndarray | None,
        reach: float,
    ):
        self.positions = np.asarray(system["positions"], dtype=float)
        self.box = system.box
        self.kind = kind
        self.movable = movable
        self.reach = reach
        near = NeighborList.build(system, reach).sorted()
        self.offsets, self.j = near.offsets, near.j
        self.i = np.repeat(np.arange(len(system)), np.diff(near.offsets))
        self.__near = near

    @property
    def distances(self) -> np.ndarray:
        """(N, 64) float64 distances of the nearest neighbors of each atom
        within reach, ascending, filled with reach: those of two atoms with
        the same surroundings to within a tolerance differ by no more than
        twice it, one by one."""
        rank = np.arange(len(self.j)) - self.offsets[self.i]
        out = np.full((len(self.positions), _DISTANCES), self.reach)
        first = rank < _DISTANCES
        out[self.i[first], rank[first]] = self.__near.distances[first]
        return out

    def around(self, atom: int) -> tuple[np.ndarray, np.ndarray]:
        """The neighbors of an atom, nearest first: (M,) atoms and (M, 3)
        vectors to them."""
        rows = slice(self.offsets[atom], self.offsets[atom + 1])
        j = self.j[rows]
        shifts = self.__near.shifts[rows].astype(float)
        return j, self.positions[j] - self.positions[atom] + shifts @ self.box.matrix


def _preserving(motion: Motion, box: Box) -> Motion:
    # the motion made exact when it takes the lattice of the periodic box onto
    # itself, else local
    pbc = np.asarray(box.pbc)
    if not pbc.any():
        return motion
    h = np.asarray(box.matrix)
    m = h @ motion.turn @ np.linalg.inv(h)
    whole = np.where(pbc[:, None], np.rint(m), m)
    if np.abs(whole - m).max() < 0.02 and not np.abs(whole[pbc][:, ~pbc]).any():
        turn = np.linalg.inv(h) @ whole @ h if pbc.all() else motion.turn
        if np.abs(turn @ turn.T - np.eye(3)).max() < 1e-6:
            return Motion(turn, motion.pivot, motion.to)
    return Motion(motion.turn, motion.pivot, motion.to, local=True)


def _fitted(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # the rotation or reflection and the shift that take the rows a onto b
    # with the least squares (Kabsch)
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    turn = u @ vt
    return turn, cb - ca @ turn


def _frames(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    # (..., 3, 3) the orthonormal rows along first, along second across it and
    # along their product
    e1 = first / np.linalg.norm(first, axis=-1, keepdims=True)
    e2 = second - (second * e1).sum(axis=-1, keepdims=True) * e1
    e2 = e2 / np.linalg.norm(e2, axis=-1, keepdims=True)
    return np.stack([e1, e2, np.cross(e1, e2)], axis=-2)


def motions(
    source: Surroundings, a: int, target: Surroundings, b: int, tolerance: float
) -> Iterator[Motion]:
    """The rigid motions that take atom a of source and its surroundings onto
    atom b of target and its own, atom by atom to within tolerance: one for
    each operation that keeps the surroundings, none where they differ."""
    if source.kind[a] != target.kind[b]:
        return
    ja, va = source.around(a)
    jb, vb = target.around(b)
    ka, kb = source.kind[ja], target.kind[jb]
    la, lb = np.linalg.norm(va, axis=1), np.linalg.norm(vb, axis=1)
    if len(la) < 2:
        return
    across = np.linalg.norm(np.cross(va[0], va), axis=1) / (la[0] * la)
    second = np.flatnonzero(across > 0.3)
    if len(second) == 0:
        return
    second = int(second[0])
    # the pairs of neighbors of b as far from it and from each other
    off = 2.0 * tolerance
    p = np.flatnonzero((np.abs(lb - la[0]) < off) & (kb == ka[0]))
    q = np.flatnonzero((np.abs(lb - la[second]) < off) & (kb == ka[second]))
    p, q = (g.reshape(-1) for g in np.meshgrid(p, q, indexing="ij"))
    apart = np.linalg.norm(vb[p] - vb[q], axis=1)
    there = np.abs(apart - np.linalg.norm(va[0] - va[second])) < off
    p, q = p[there], q[there]
    if len(p) == 0:
        return
    own = _frames(va[0], va[second])
    others = _frames(vb[p], vb[q])
    turns = [
        np.einsum("ra,crb->cab", own * np.array([[1.0], [1.0], [hand]]), others)
        for hand in (1.0, -1.0)
    ]
    inner = la < source.reach - tolerance

    def nearest(places: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        # of each place, for the first count neighbors of a, the nearest
        # neighbor of b of the same kind and how far it is
        d = np.linalg.norm(places[:, None] - vb[None], axis=2)
        d[ka[:count, None] != kb[None]] = np.inf
        near = d.argmin(axis=1)
        return near, d[np.arange(count), near]

    for turn in np.concatenate(turns):
        to = np.zeros(3)
        fits = True
        for count in (min(_FIRST, len(la)), len(la), len(la)):
            near, d = nearest(to + va[:count] @ turn, count)
            close = d < _LOOSE
            if not close[inner[:count]].all() or close.sum() < 2:
                fits = False
                break
            turn, to = _fitted(
                np.vstack([np.zeros(3), va[:count][close]]),
                np.vstack([np.zeros(3), vb[near[close]]]),
            )
        if not fits:
            continue
        near, d = nearest(to + va @ turn, len(la))
        if np.linalg.norm(to) < tolerance and (d[inner] < tolerance).all():
            yield _preserving(
                Motion(turn, source.positions[a], target.positions[b] + to), target.box
            )


def paired(
    source: Surroundings, target: Surroundings, motion: Motion, tolerance: float
) -> np.ndarray:
    """(N,) int64 the atom of source that motion brings to each atom of
    target, to within tolerance, of the same kind and free to move along the
    same directions; -1 for none."""
    n = len(target.positions)
    places = motion.places(source.positions, source.box)
    both = System(
        table=pl.DataFrame(
            {"positions": np.vstack([target.positions, places])},
            schema={"positions": pl.Array(pl.Float64, 3)},
        ),
        box=target.box,
    )
    near = NeighborList.build(both, tolerance)
    i = np.repeat(np.arange(2 * n), np.diff(near.offsets))
    keep = (i < n) & (near.j >= n)
    i, j, d = i[keep], near.j[keep].astype(np.int64) - n, near.distances[keep]
    alike = target.kind[i] == source.kind[j]
    if target.movable is not None and source.movable is not None:
        turned = np.einsum(
            "ka,nk,kb->nab", motion.turn, source.movable[j].astype(float), motion.turn
        )
        own = target.movable[i][:, :, None] * np.eye(3)
        alike &= np.abs(turned - own).max(axis=(1, 2), initial=0.0) < 0.02
    i, j, d = i[alike], j[alike], d[alike]
    out = np.full(n, -1, dtype=np.int64)
    taken = np.zeros(n, dtype=bool)
    for k in np.argsort(d, kind="stable"):  # the nearest first, each atom once
        if out[i[k]] < 0 and not taken[j[k]]:
            out[i[k]] = j[k]
            taken[j[k]] = True
    return out


def covered(
    source: Surroundings, target: Surroundings, partner: np.ndarray
) -> np.ndarray:
    """(N,) bool, whether an atom of target and all within reach of it have a
    partner, and so have all within reach of its partner."""
    n = len(partner)
    there = partner >= 0
    back = np.zeros(n, dtype=bool)
    back[partner[there]] = True

    def whole(state: Surroundings, found: np.ndarray) -> np.ndarray:
        missing = np.bincount(state.i, weights=~found[state.j], minlength=n)
        return found & (missing == 0)

    return there & whole(target, there) & whole(source, back)[partner]
