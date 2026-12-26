# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The pairs of the processes with a GPU each while they keep their ghosts and
their neighbor lists as the box changes (_domain_device.DomainDeviceAtoms),
against those found anew at the same step, as sets: for test_domain.py, with
the stand-in of the GPU, and tests/mpi/check_gpu_lists.py, on GPUs."""

import numpy as np

import mdapy
from mdapy.neighbor import NeighborList
from mdapy.simulation import _domain
from mdapy.simulation._domain_device import DomainDeviceAtoms

SKIN = 1.0


def product(a, b):
    """a @ b without the BLAS of NumPy, whose large products are now and then wrong
    where several threads, here the processes of the stand-in, compute them at once."""
    return np.einsum("ij,jk->ik", a, b)


def found_anew(x, matrix, origin, pbc, cutoff):
    """The pairs closer than cutoff, a search now: (i, j, x_j - x_i)."""
    box = mdapy.Box(matrix, origin=origin, pbc=pbc)
    pairs = NeighborList.build(mdapy.System(x, box), cutoff)
    i = np.repeat(np.arange(len(x)), np.diff(pairs.offsets))
    j = np.asarray(pairs.j)
    return i, j, x[j] - x[i] + product(pairs.shifts, matrix)


def same_pairs(a, b, cutoff, name):
    """That two sets of pairs (i, j, x_j - x_i) are the same within cutoff,
    but for the last 1e-6 Å, where a pair may be in one alone by rounding. The
    images of an atom are pairs of their own, in the order of their vectors
    along a direction in which no two are level."""
    direction = np.array([0.6180339887, 0.4142135624, 0.3027756377])
    out = []
    for i, j, d in (a, b):
        near = np.einsum("ij,ij->i", d, d) < (cutoff - 1e-6) ** 2
        i, j, d = i[near], j[near], d[near]
        order = np.lexsort((np.einsum("ij,j->i", d, direction), j, i))
        out.append((i[order], j[order], d[order]))
    (ia, ja, da), (ib, jb, db) = out
    assert len(ia) == len(ib), f"{name}: {len(ia)} pairs, and {len(ib)} found anew"
    wrong = (ia != ib) | (ja != jb) | (np.abs(da - db).max(axis=1) > 1e-7)
    if wrong.any():
        k = int(np.argmax(wrong))
        raise AssertionError(
            f"{name}: {wrong.sum()} of {len(ia)} pairs differ, the first "
            f"{ia[k], ja[k], da[k]}, found anew {ib[k], jb[k], db[k]}"
        )


def check_pairs(atoms, name):
    """That the atoms and the ghosts a process holds have every pair its
    potential needs: of the pairs of its atoms, those within the reach of the
    ghosts without the skin, as in the whole system; and in the list on the
    device, where it can be read, those of every row within the cutoff. The
    number of pairs compared."""
    bricks, held, neighbors = atoms._bricks, atoms._atoms, atoms._neighbors
    m, ids = atoms._local, atoms._sub_ids
    x, (h, lo, pbc) = held.positions(), atoms._sub_box
    needed = bricks.reach - neighbors.skin
    i, j, d = found_anew(x, h, lo, pbc, needed)
    own = i < m
    here = ids[i[own]], ids[j[own]], d[own]
    i, j, d = found_anew(atoms.positions, bricks.h, bricks.lo, bricks.pbc, needed)
    own = np.isin(i, ids[:m])
    same_pairs(here, (i[own], j[own], d[own]), needed, f"{name}, the ghosts")
    if hasattr(neighbors, "get"):
        counts, indices, images = neighbors.get(held)
        i, k = np.nonzero(np.arange(indices.shape[1]) < counts[:, None])
        code, j = images[i, k], indices[i, k]
        shift = np.stack([code % 3 - 1, code // 3 % 3 - 1, code // 9 - 1], axis=1)
        same_pairs((i, j, x[j] - x[i] + product(shift, h)),
                   found_anew(x, h, lo, pbc, neighbors.cutoff), neighbors.cutoff,
                   f"{name}, the list")  # fmt: skip
    return int(own.sum())


def watched(run, name, every=1):
    """run() with the pairs checked at every so many computations of the
    forces: what it returns, and how many computations and builds there were."""
    update = DomainDeviceAtoms._update
    seen = {}  # of each process, by its atoms

    def checked(self, *args):
        before = self._messages
        out = update(self, *args)
        steps, builds = seen.get(id(self), (0, 0))
        if steps % every == 0:
            check_pairs(self, name)
        seen[id(self)] = steps + 1, builds + (self._messages is not before)
        return out

    DomainDeviceAtoms._update = checked
    try:
        result = run()
    finally:
        DomainDeviceAtoms._update = update
    return result, *next(iter(seen.values()))


def walk(comm, potential, system, kick, shear, steps=24, one=False, every=1):
    """Every atom moved by kick (Å) a step, or one atom alone, while the box is
    compressed and sheared by shear a step, there and back: both mostly along a
    vector cut into bricks, where atoms of two processes then meet as fast as
    the bound allows. The atoms start off their sites, so that there are pairs
    at every distance, some just beyond the reach of a build. The list is kept
    up to the bound, 2 u + R |m - 1| of the skin, and never past it, by all the
    processes together, and has every pair then, checked at every so many
    steps and at each beyond 0.8 of the bound. The number of builds after the
    first."""
    rng = np.random.default_rng(11)
    n = len(system)
    start = np.array(system["positions"]) + rng.normal(scale=0.4, size=(n, 3))
    h, lo = system.box.matrix.copy(), np.array(system.box.origin, dtype=float)
    pbc = system.box.pbc
    calculator = _domain._for_parts(potential, system.table)
    atoms = DomainDeviceAtoms(comm, calculator, system, start, np.zeros((n, 3)),
                              np.ones(n), SKIN, None, None, system.box)  # fmt: skip
    across = np.linalg.inv(h)[:, np.argmax(atoms._bricks.counts)]  # the faces cut
    across /= np.linalg.norm(across)
    step = rng.choice([-1.0, 1.0], n)[:, None] * across
    step += rng.normal(scale=0.1, size=(n, 3))
    step *= kick / np.linalg.norm(step, axis=1)[:, None]
    if one:
        step[1:] = 0.0
    change = rng.normal(scale=0.1, size=(3, 3)) - np.outer(across, across)
    change *= shear / np.linalg.norm(change)
    reach, builds = atoms._bricks.reach, 0
    atoms._update(system.box, h, lo, pbc)
    check_pairs(atoms, "the start")
    built, moved = h, np.zeros((n, 3))
    for k in range(steps):
        turn = np.eye(3) + (change if k < steps // 2 else -change)
        new = np.ascontiguousarray(h @ turn)
        atoms.remap(lo, h, lo, new)
        x = atoms._atoms.positions()
        x[: atoms._local] += step[atoms._ids]
        atoms._atoms.set_positions(np.ascontiguousarray(x))
        moved, h = moved @ turn + step, new
        used = 2.0 * np.linalg.norm(moved, axis=1).max()
        used += reach * np.linalg.norm(np.linalg.inv(built) @ h - np.eye(3))
        before = atoms._messages
        atoms._update(mdapy.Box(h, origin=lo, pbc=pbc), h, lo, pbc)
        rebuilt = atoms._messages is not before
        assert len(set(comm.allgather(rebuilt))) == 1
        assert rebuilt == (used > SKIN), (k, used, rebuilt)
        if k % every == 0 or used > 0.8 * SKIN:
            check_pairs(atoms, f"step {k}, {used:.3f} of the skin")
        if rebuilt:
            built, moved, builds = h, np.zeros((n, 3)), builds + 1
    return builds
