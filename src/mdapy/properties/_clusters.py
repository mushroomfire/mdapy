# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The pairs, triplets and quartets of atoms of a crystal within a cutoff, the
free third and fourth order force constants that symmetry leaves them, and the
forces of each of these."""

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from mdapy.analysis._symmetry import _symmetry
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._phonons import (
    _cell_of,
    _kept,
    _reduced,
    _translated,
    _widths,
)
from mdapy.properties._sheets import _in_periodic_box, _is_sheet

# pairs this much farther apart in Å than the cutoff are within it, so that
# a cutoff typed at the distance of a shell holds the whole shell
_SHELL = 1e-4
# the cutoff stays this much in Å below half the shortest vector of the
# supercell, so that each pair has one shortest image
_MARGIN = 1e-3


def _orthogonal(matrices: np.ndarray) -> np.ndarray:
    """The nearest orthogonal matrices, which the Cartesian rotations of
    spglib's operations are to its tolerance."""
    u, _, vt = np.linalg.svd(matrices)
    return u @ vt


def _operations(
    cell: System, symmetry: bool | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """The symmetry operations of the cell, found by spglib when wanted: a
    sheet's in a box periodic along z too; None without symmetry."""
    sheet = _is_sheet(cell.box, "force constants")
    return _symmetry(_in_periodic_box(cell) if sheet else cell, symmetry)


def _shortest(vectors: np.ndarray) -> float:
    """The length of the shortest vector of the lattice of these vectors."""
    reduced = _reduced(vectors)
    combinations = np.stack(
        np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1
    ).reshape(-1, 3)
    lengths = np.linalg.norm(combinations @ reduced, axis=1)
    return float(lengths[lengths > 1e-9].min())


def _pair_table(
    cell: System, matrix: np.ndarray, cutoff: float, what: str = "cutoff"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of atoms of the crystal no farther apart than the cutoff,
    the first in the cell: the first atom, the second, and the cell of the
    second, in units of the cell. The cutoff is at most half the shortest
    vector of the supercell less a margin, so that each pair is its own
    shortest image in the supercell."""
    n = len(cell)
    box, positions = cell.box.matrix, cell["positions"]
    sheet = _is_sheet(cell.box, "force constants")
    big = matrix @ box
    if sheet:
        # a sheet has images in its plane only
        limit = 0.5 * _shortest(np.vstack([big[:2], [0.0, 0.0, 1e6]]))
    else:
        limit = 0.5 * _shortest(big)
    if not 0 < cutoff <= limit - _MARGIN:
        raise InvalidParameter(
            f"{what} must be positive and at most {limit - _MARGIN:.4g} Å, half "
            f"the shortest vector of the supercell less {_MARGIN} Å, not {cutoff!r}"
        )
    reach = np.ceil((cutoff + _SHELL) / _widths(box)).astype(int) + 1
    if sheet:
        reach[2] = 0
    grid = np.stack(
        np.meshgrid(*(np.arange(-r, r + 1) for r in reach), indexing="ij"), -1
    ).reshape(-1, 3)
    first, second, cells = [], [], []
    for a in range(n):
        vectors = (grid @ box)[:, None, :] + positions[None] - positions[a]
        g, b = np.nonzero(np.linalg.norm(vectors, axis=2) <= cutoff + _SHELL)
        first.append(np.full(len(g), a))
        second.append(b)
        cells.append(grid[g])
    return tuple(np.concatenate(x) for x in (first, second, cells))


def _lookup(a: np.ndarray, b: np.ndarray, lattice: np.ndarray, n: int):
    """A function that finds the index of pairs in a table of pairs, by their
    first atom, second atom and cell of the second; -1 for pairs not in it."""
    low = lattice.min(axis=0)
    span = np.ptp(lattice, axis=0) + 1

    def key(a: np.ndarray, b: np.ndarray, cell: np.ndarray) -> np.ndarray:
        r = cell - low
        inside = ((r >= 0) & (r < span)).all(axis=-1)
        k = (((a * n + b) * span[0] + r[..., 0]) * span[1] + r[..., 1]) * span[2] + r[
            ..., 2
        ]
        return np.where(inside, k, -1)

    table = np.full(n * n * int(np.prod(span)), -1, dtype=np.int64)
    table[key(a, b, lattice)] = np.arange(len(a))

    def find(a: np.ndarray, b: np.ndarray, cell: np.ndarray) -> np.ndarray:
        k = key(a, b, cell)
        return np.where(k >= 0, table[np.maximum(k, 0)], -1)

    return find


def _pair_images(
    a: np.ndarray, b: np.ndarray, lattice: np.ndarray, find, operations
) -> np.ndarray:
    """(K, P) the pair that each operation takes each pair to."""
    rotations, _, atoms, shifts = operations
    images = np.stack(
        [
            find(
                atoms[k, a],
                atoms[k, b],
                lattice @ rotations[k].T + shifts[k, b] - shifts[k, a],
            )
            for k in range(len(rotations))
        ]
    )
    # distances are kept, so every image is a pair of the table
    assert (images >= 0).all()
    return images


# the elements of an array of intermediate results taken at once
_ELEMENTS = 20_000_000


@dataclass(frozen=True)
class _Tuples:
    """The ordered sets of 2, 3 or 4 atoms of a crystal, each atom no farther
    than the cutoff from the others, the first in the cell: ``members`` (Q, m)
    their other atoms as rows of the pair table, in lexicographic order;
    ``reordered`` (m!, Q) the set in each order of its atoms, moved back so
    that the new first atom is in the cell. Two sets of the same atoms in
    other orders are of one class: ``classes`` (C,) the first set of each,
    and ``turned`` (K, C) the set that each operation takes it to."""

    members: np.ndarray
    keys: np.ndarray
    reordered: np.ndarray
    classes: np.ndarray
    turned: np.ndarray


class _Pairs:
    """The pair table of a crystal within a cutoff, with its operations."""

    def __init__(
        self,
        cell: System,
        matrix: np.ndarray,
        cutoff: float,
        symmetry: bool | None,
        what: str,
    ):
        n = len(cell)
        a, b, lattice = _pair_table(cell, matrix, cutoff, what)
        self.first, self.second, self.lattice = a, b, lattice
        self.cutoff = cutoff
        self.vectors = (
            lattice @ cell.box.matrix + cell["positions"][b] - cell["positions"][a]
        )
        self.find = _lookup(a, b, lattice, n)
        operations = _kept(_operations(cell, symmetry), np.eye(3), n)
        self.images = _pair_images(a, b, lattice, self.find, operations)
        # the operations that differ by a translation only share a rotation
        rotations = _orthogonal(operations[1])
        _, at, self.rotation = np.unique(
            np.round(rotations, 6), axis=0, return_index=True, return_inverse=True
        )
        self.rotation = self.rotation.reshape(-1)
        self.rotations = rotations[at]

    def tuples(self, order: int, memory: float) -> _Tuples:
        """The sets of ``order`` atoms."""
        found = []
        bytes_each = 8 * 3**order
        total = 0
        for atom in np.unique(self.first):
            mine = np.flatnonzero(self.first == atom)
            vectors = self.vectors[mine]
            near = (
                np.linalg.norm(vectors[:, None] - vectors[None], axis=2)
                <= self.cutoff + _SHELL
            )
            sets = np.arange(len(mine))[:, None]
            for _ in range(order - 2):
                grown = []
                for part in np.array_split(
                    sets, len(sets) * len(mine) // _ELEMENTS + 1
                ):
                    fits = near[part].all(axis=1)
                    total += int(fits.sum())
                    if total * bytes_each > memory:
                        raise InvalidParameter(
                            f"more than {memory / bytes_each:.0f} sets of {order} "
                            "atoms are within the cutoff, too many for memory: take "
                            "a shorter one"
                        )
                    row, other = np.nonzero(fits)
                    grown.append(np.column_stack([part[row], other]))
                sets = np.concatenate(grown)
            found.append(mine[sets])
        members = np.concatenate(found)
        pairs = len(self.first)

        def key(members: np.ndarray) -> np.ndarray:
            out = members[..., 0].astype(np.int64)
            for m in range(1, members.shape[-1]):
                out = out * pairs + members[..., m]
            return out

        keys = key(members)

        def index(members: np.ndarray) -> np.ndarray:
            wanted = key(members)
            at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
            # distances are kept, so every image is a set of the table
            assert (keys[at] == wanted).all()
            return at

        # the atom and the cell of each atom of each set
        atoms = [self.first[members[:, 0]], *self.second[members].T]
        cells = [np.zeros((len(members), 3), dtype=np.int64)]
        cells += list(self.lattice[members].transpose(1, 0, 2))
        reordered = np.empty((math.factorial(order), len(members)), dtype=np.int32)
        for slot, permutation in enumerate(itertools.permutations(range(order))):
            start = permutation[0]
            reordered[slot] = index(
                np.column_stack(
                    [
                        self.find(atoms[start], atoms[m], cells[m] - cells[start])
                        for m in permutation[1:]
                    ]
                )
            )
        classes = np.unique(reordered.min(axis=0))
        turned = np.stack([index(images[members[classes]]) for images in self.images])
        return _Tuples(members, keys, reordered, classes, turned)


@dataclass(frozen=True)
class _Clusters:
    """The free force constants of third or fourth order of a crystal within
    a cutoff.

    Each set of atoms, with its first in the cell, has the force constants of
    the first set of its orbit, turned by a rotation, with the axes put in
    another order: ``first`` (Q,) the first atom; ``members`` (Q, order - 1)
    the others as rows of the pair table, ``atoms`` their atoms of the cell,
    ``cells`` their cells, ``sites`` their atoms of the supercell; ``orbit``,
    ``rotation`` and ``turn`` (Q,) what makes the force constants.
    ``free`` holds the (3^order, f) free components of the first set of each
    orbit, ``columns`` (O + 1,) where they start among all of them, and
    ``null`` the combinations of them that the sum rule leaves."""

    order: int
    first: np.ndarray
    atoms: np.ndarray
    cells: np.ndarray
    sites: np.ndarray
    members: np.ndarray
    orbit: np.ndarray
    rotation: np.ndarray
    turn: np.ndarray
    rotations: np.ndarray
    free: list
    columns: np.ndarray
    null: np.ndarray

    def blocks(self, orbit: int, sets: np.ndarray) -> np.ndarray:
        """(len(sets), 3^order, f) the force constants of each free component
        of an orbit on some of its sets of atoms."""
        turned = _turned(self.rotations, self.free[orbit].T, self.order)
        turned = turned.transpose(1, 2, 0)  # (rotations, 3^order, f)
        return turned[self.rotation[sets][:, None], _axes(self.order)[self.turn[sets]]]


def _axes(order: int) -> np.ndarray:
    """(order!, 3^order) for each order of the axes of a tensor, the component
    that comes at each place of the flat tensor."""
    index = np.arange(3**order).reshape((3,) * order)
    return np.array(
        [index.transpose(p).reshape(-1) for p in itertools.permutations(range(order))]
    )


def _turned(rotations: np.ndarray, tensors: np.ndarray, order: int) -> np.ndarray:
    """(T, R, 3^order) flat tensors with all axes turned by each rotation."""
    count, turns, rest = len(tensors), len(rotations), 3 ** (order - 1)
    out = np.repeat(tensors[:, None], turns, axis=1)
    for _ in range(order):
        # the first axis is turned and goes last
        out = np.einsum("rab,trbx->trxa", rotations, out.reshape(count, turns, 3, rest))
    return out.reshape(count, turns, 3 * rest)


def _null_space(blocks: Iterable[np.ndarray], total: int) -> np.ndarray:
    """(total, F) an orthonormal basis of what all the rows of the blocks
    leave zero, the rows taken a block at a time."""
    if total == 0:
        return np.zeros((0, 0))
    triangle = np.zeros((0, total))
    for block in blocks:
        triangle = np.linalg.qr(np.vstack([triangle, block]), mode="r")
    _, s, vt = np.linalg.svd(triangle, full_matrices=True)
    rank = int((s > 1e-9 * max(1.0, s[0] if len(s) else 0.0)).sum())
    return vt[rank:].T


def _clusters(
    cell: System,
    matrix: np.ndarray,
    cutoff: float,
    symmetry: bool | None,
    order: int,
    what: str,
    memory: float,
) -> _Clusters:
    """The free force constants of ``order`` atoms, each no farther than the
    cutoff from the others, under every operation of the crystal and every
    order of the atoms, and the sum rule over the last atom."""
    pairs = _Pairs(cell, matrix, cutoff, symmetry, what)
    sets = pairs.tuples(order, memory)
    permutations = list(itertools.permutations(range(order)))
    number = {p: k for k, p in enumerate(permutations)}
    axes = _axes(order)
    first_of = sets.reordered.min(axis=0)
    to_first = sets.reordered.argmin(axis=0)
    class_of = np.searchsorted(sets.classes, first_of)
    # the matrices of the rotations on flat tensors
    turns = _turned(pairs.rotations, np.eye(3**order), order).transpose(1, 2, 0)
    classes = len(sets.classes)
    orbit = np.full(classes, -1)
    operation = np.zeros(classes, dtype=np.int64)
    reached_as = np.zeros(classes, dtype=np.int64)
    free = []
    for c in range(classes):
        if orbit[c] >= 0:
            continue
        reached = sets.turned[:, c]
        into = class_of[reached]
        # the operations and orders that keep the set make a group; the mean of
        # their matrices projects onto the components they keep
        projector, group = np.zeros((3**order, 3**order)), 0
        for k in np.flatnonzero(into == c):
            orders = np.flatnonzero(sets.reordered[:, reached[k]] == sets.classes[c])
            projector += turns[pairs.rotation[k]][axes[orders]].sum(axis=0)
            group += len(orders)
        values, vectors = np.linalg.eigh((projector + projector.T) / (2 * group))
        found, by = np.unique(into, return_index=True)
        orbit[found], operation[found] = len(free), by
        reached_as[found] = reached[by]
        free.append(vectors[:, values > 0.5])
    columns = np.append(0, np.cumsum([f.shape[1] for f in free]))
    total = int(columns[-1])
    if 3 * 8 * total**2 > memory:
        raise InvalidParameter(
            f"a fit of {total} force constants of {order} atoms needs "
            f"{3 * 8 * total**2 / 1e9:.0f} GB: too many for a crystal of so little "
            f"symmetry; take a shorter {what}"
        )
    # each set from the first of its orbit: turned, which gives a set of its
    # class, then the order of that to the first set of the class, then back
    inverse = np.array([number[tuple(np.argsort(p))] for p in permutations])
    after = np.array(
        [[number[tuple(p[m] for m in q)] for q in permutations] for p in permutations]
    )
    arrived = to_first[reached_as]
    turn = after[arrived[class_of], inverse[to_first]]
    members = sets.members
    clusters = _Clusters(
        order=order,
        first=pairs.first[members[:, 0]],
        atoms=pairs.second[members],
        cells=pairs.lattice[members],
        sites=(_cell_of(pairs.lattice, matrix) * len(cell) + pairs.second)[members],
        members=members,
        orbit=orbit[class_of],
        rotation=pairs.rotation[operation][class_of],
        turn=turn,
        rotations=pairs.rotations,
        free=free,
        columns=columns,
        null=np.zeros((total, 0)),
    )
    # the sum rule over the last atom, for one of each kind of the sets of the
    # atoms before it: the operations and orders carry it to the others
    fewer = pairs.tuples(order - 1, memory)
    lowest = fewer.reordered.min(axis=0)[fewer.turned].min(axis=0)
    kinds = np.unique(lowest)
    prefix = np.searchsorted(fewer.keys, sets.keys // len(pairs.first))
    starts = np.searchsorted(
        prefix, np.append(np.arange(len(fewer.keys)), len(fewer.keys))
    )

    def sums():
        size = max(1, _ELEMENTS // max(1, 3**order * total))
        for start in range(0, len(kinds), size):
            chosen = kinds[start : start + size]
            mine = np.concatenate([np.arange(starts[t], starts[t + 1]) for t in chosen])
            slot = np.repeat(
                np.arange(len(chosen)), starts[chosen + 1] - starts[chosen]
            )
            rows = np.zeros((len(chosen), 3**order, total))
            for o in np.unique(clusters.orbit[mine]):
                here = clusters.orbit[mine] == o
                np.add.at(
                    rows[:, :, columns[o] : columns[o + 1]],
                    slot[here],
                    clusters.blocks(o, mine[here]),
                )
            yield rows.reshape(-1, total)

    object.__setattr__(clusters, "null", _null_space(sums(), total))
    return clusters


def _cluster_design(
    cell: System, matrix: np.ndarray, clusters: _Clusters, displacements: np.ndarray
) -> np.ndarray:
    """(F N 3, P) the forces of each free parameter on the atoms of frames of
    (F, N, 3) displacements: minus the force constants of each set of atoms
    times the displacements of its other atoms, moved by each cell, over the
    number of orders of these."""
    n = len(cell)
    translated = _translated(cell, matrix)
    frames, size = len(displacements), len(translated)
    others = clusters.order - 1
    # (F S, N, 3) the displacements seen from each cell
    seen = displacements[:, translated].reshape(frames * size, -1, 3)
    # the product of the displacements is the same in any order of the other
    # atoms: one order of each, times the number of orders
    members = clusters.members
    chosen = np.flatnonzero((np.diff(members, axis=1) >= 0).all(axis=1))
    weight = np.ones(len(chosen))
    run = np.ones(len(chosen))
    for m in range(1, others):
        # a run of equal atoms of length r has r! orders that are one
        run = np.where(members[chosen, m] == members[chosen, m - 1], run + 1, 1.0)
        weight /= run
    by = np.argsort(clusters.orbit[chosen], kind="stable")
    chosen, weight = chosen[by], weight[by]
    bounds = np.searchsorted(clusters.orbit[chosen], np.arange(len(clusters.free) + 1))
    raw = np.zeros((frames * size, n, 3, clusters.null.shape[0]))
    for o, free in enumerate(clusters.free):
        width = free.shape[1]
        if width == 0:
            continue
        mine = slice(bounds[o], bounds[o + 1])
        blocks = clusters.blocks(o, chosen[mine]) * weight[mine][:, None, None]
        blocks = blocks.reshape(len(blocks), 3, -1, width)
        firsts = clusters.first[chosen[mine]]
        columns = slice(clusters.columns[o], clusters.columns[o + 1])
        for atom in np.unique(firsts):
            here = np.flatnonzero(firsts == atom)
            step = max(1, _ELEMENTS // (len(seen) * 3**others))
            for start in range(0, len(here), step):
                part = here[start : start + step]
                atoms = clusters.sites[chosen[mine][part]]
                products = seen[:, atoms[:, 0]]
                for m in range(1, others):
                    products = (
                        products[..., :, None] * seen[:, atoms[:, m], None, :]
                    ).reshape(len(seen), len(part), -1)
                weights = blocks[part].transpose(0, 2, 1, 3).reshape(-1, 3 * width)
                raw[:, atom, :, columns] += (
                    products.reshape(len(seen), -1) @ weights
                ).reshape(-1, 3, width)
    return -raw.reshape(frames * size * n * 3, -1) @ clusters.null


def _cluster_values(clusters: _Clusters, solution: np.ndarray) -> np.ndarray:
    """(Q, 3, ...) the force constants of the parameters on every set of
    atoms."""
    order = clusters.order
    free = clusters.null @ solution
    firsts = np.stack(
        [
            block @ free[start:stop]
            for block, start, stop in zip(
                clusters.free, clusters.columns[:-1], clusters.columns[1:]
            )
        ]
    )
    turned = _turned(clusters.rotations, firsts, order)  # (O, R, 3^order)
    axes = _axes(order)
    out = turned[
        clusters.orbit[:, None], clusters.rotation[:, None], axes[clusters.turn]
    ]
    return out.reshape(-1, *(3,) * order)
