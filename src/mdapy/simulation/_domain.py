# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The box split among processes, as LAMMPS splits it: a grid of bricks in
fractional coordinates, one for each process, which owns the atoms inside it
and holds copies, ghosts, of those within a reach of it, periodic images
among them. Atoms move to the process of their brick, and ghosts are found
again, when the neighbor lists are built; in between, the ghosts follow their
atoms. Communication goes brick to brick, along x, then y, then z, each step
carrying what the steps before brought, so that the corners come too; along a
box vector of one brick there are no ghosts, the box being periodic there.

DomainAtoms holds the atoms of one process for MDAPY's dynamics on the
processor, with the interface of _HostAtoms: the calculator computes the atoms
of the brick and the ghosts as a system periodic only along the box vectors of
one brick, the
ghosts as far as the force on an atom reaches (twice the cutoff of a many-body
potential), so that the calculators need no change."""

import hashlib
import os
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl

from mdapy._core import calculators as _native_calculators
from mdapy._core.core import add_rows as _add_rows
from mdapy.calculators._base import (
    HEAT_FLUX_TERMS,
    WITHOUT_ENERGY,
    WITHOUT_VIRIAL,
    Calculator,
)
from mdapy.calculators._springs import Springs
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import get_num_threads
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList
from mdapy.neighbor._neighbor_list import _nearer
from mdapy.simulation._integrator import _counted, _HostAtoms

# Added to the fractional coordinates by which the atoms go to the bricks, so
# that the atoms of a lattice plane on a face of a brick all go to the brick
# above it, however their coordinates round, and the bricks of a crystal hold
# as many atoms each.
_TIE = 1e-9
# The bricks move their faces when the process of the most atoms holds this
# many times their mean, at a build of the neighbor lists, as LAMMPS's fix
# balance with its threshold.
_UNEVEN = 1.1
# The bins of the histograms by which the faces are found: of the box, then of
# the bin of each face; and the thinnest brick, a part of an even one.
_BINS = 1024
_THINNEST = 0.1


def grid(processes: int, h: np.ndarray, pbc: np.ndarray) -> tuple[int, int, int]:
    """The bricks along each box vector: the factors of the number of
    processes that make the bricks of least surface, as LAMMPS's
    processors * * *."""
    area = np.array(
        [np.linalg.norm(np.cross(h[(d + 1) % 3], h[(d + 2) % 3])) for d in range(3)]
    )
    best, chosen = np.inf, (processes, 1, 1)
    for a in range(1, processes + 1):
        if processes % a:
            continue
        for b in range(1, processes // a + 1):
            if (processes // a) % b:
                continue
            c = processes // a // b
            counts = np.array([a, b, c])
            # the faces between bricks
            surface = float(np.sum(area * (counts - 1)))
            if surface < best - 1e-12:
                best, chosen = surface, (a, b, c)
    return chosen


class Bricks:
    """The bricks of a box among the processes of a communicator, and the
    atoms of this process: their fields, local ones first, then ghosts.

    Parameters
    ----------
    comm
        An mpi4py communicator.
    h : (3, 3) float64
        The box vectors in rows.
    lo : (3,) float64
        The origin of the box.
    pbc : (3,) bool
        The periodic directions.
    reach : float64
        How far from its brick a process holds ghosts, in Å.
    counts : (3,) int32, optional
        The bricks along each box vector. Default None, those of grid.
    """

    def __init__(
        self,
        comm: Any,
        h: np.ndarray,
        lo: np.ndarray,
        pbc: Any,
        reach: float,
        counts: tuple[int, int, int] | None = None,
    ):
        self.comm = comm
        self.pbc = np.asarray(pbc, dtype=bool)
        if counts is None:
            counts = grid(comm.Get_size(), h, self.pbc)
        self.counts = np.array(counts)
        rank = comm.Get_rank()
        # the coordinates of this brick, x fastest
        self.at = np.array(
            [
                rank % self.counts[0],
                (rank // self.counts[0]) % self.counts[1],
                rank // (self.counts[0] * self.counts[1]),
            ]
        )
        self.reach = float(reach)
        # the faces of the bricks along each box vector, fractions of it from
        # 0 to 1: even, until balance moves them
        self.cuts = [np.linspace(0.0, 1.0, int(c) + 1) for c in self.counts]
        self.set_box(h, lo)
        self.local = 0  # the atoms this process owns, at the start of the arrays
        self.__sends: list = []
        # the process that is not, of mpi4py's MPI, or None for others
        mpi = sys.modules.get("mpi4py.MPI")
        real = mpi is not None and isinstance(comm, mpi.Comm)
        self.__null = mpi.PROC_NULL if real else None
        # the operations of the sums, of mpi4py's MPI, or named for others
        self.__sum = mpi.SUM if real else "sum"
        self.__max = mpi.MAX if real else "max"
        self.__waitall = mpi.Request.Waitall if real else None

    def rank_of(self, at: np.ndarray) -> int:
        at = np.asarray(at) % self.counts
        return int(at[0] + self.counts[0] * (at[1] + self.counts[1] * at[2]))

    def set_box(self, h: np.ndarray, lo: np.ndarray) -> None:
        self.h = np.array(h, dtype=np.float64)
        self.lo = np.array(lo, dtype=np.float64)
        self.inverse = np.linalg.inv(self.h)
        thick = 1.0 / np.linalg.norm(self.inverse, axis=0)
        # the reach in fractional coordinates along each box vector
        self.fraction = self.reach / thick
        # bricks thinner than the reach pass the ghosts on, brick to brick,
        # as many times as it takes; a reach beyond the box would need images
        # of images along a vector cut into bricks
        too_far = (self.fraction >= 1.0) & (self.counts > 1)
        if too_far.any():
            d = int(np.flatnonzero(too_far)[0])
            raise ValueError(
                f"the box is {thick[d]:.3f} Å thick along box vector {d + 1}, less "
                f"than the reach of the ghosts, {self.reach:.3f} Å: do not cut it "
                f"into bricks along that vector, with fewer processes"
            )
        self.__set_hops()

    def __set_hops(self) -> None:
        # the hops that carry the ghosts across the thinnest brick of each
        # direction
        thinnest = np.array([np.diff(c).min() for c in self.cuts])
        self.hops = np.maximum(np.ceil(self.fraction / thinnest - 1e-12), 1).astype(int)

    @property
    def lower(self) -> np.ndarray:
        """(3,) the faces of this brick below, fractions of the box vectors."""
        return np.array([self.cuts[d][self.at[d]] for d in range(3)])

    @property
    def upper(self) -> np.ndarray:
        """(3,) the faces of this brick above, fractions of the box vectors."""
        return np.array([self.cuts[d][self.at[d] + 1] for d in range(3)])

    def brick_of(self, s: np.ndarray, d: int) -> np.ndarray:
        """(n,) int64 the brick along box vector d of fractional coordinates
        s (n,), those outside the box in the end bricks."""
        brick = np.searchsorted(self.cuts[d], s, side="right") - 1
        return np.clip(brick, 0, self.counts[d] - 1).astype(np.int64)

    def bricks_of(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(n, 3) int64 the brick of positions x along each box vector, and
        (n, 3) the boxes to take off them along periodic directions to wrap
        them into it."""
        s = self.fractional(x)
        whole = np.where(self.pbc, np.floor(s), 0.0)
        s = s - whole
        brick = np.stack([self.brick_of(s[:, d], d) for d in range(3)], axis=1)
        return brick, whole

    def imbalance(self, local: int) -> float:
        """The most atoms of a process over the mean, of local atoms here."""
        total = self.total(np.array([float(local)]))[0]
        if total == 0:
            return 1.0
        return self.maximum(local) * self.comm.Get_size() / total

    def balance(self, x: np.ndarray, everyone: bool = False) -> None:
        """The faces of the bricks moved along each box vector cut into
        bricks, so that the slabs between them hold as many of the atoms of
        all the processes, of positions x here (with everyone, those of all
        the atoms, the same on every process), as LAMMPS's balance shift
        moves them; the ghosts are found again at the next borders."""
        s = self.fractional(x)
        s = np.where(self.pbc, s - np.floor(s), np.clip(s, 0.0, 1.0))
        total = (lambda v: v) if everyone else self.total
        for d in range(3):
            if self.counts[d] > 1:
                self.cuts[d] = _even_cuts(total, s[:, d], int(self.counts[d]))
        self.__set_hops()

    def start(self, x: np.ndarray) -> None:
        """The faces of the bricks for positions x of all the atoms, the same
        on every process: even, or moved as balance moves them where even
        bricks would hold the atoms unevenly, as of a film in a box twice as
        thick, whose processes above it would start without atoms."""
        self.cuts = [np.linspace(0.0, 1.0, int(c) + 1) for c in self.counts]
        self.__set_hops()
        brick = self.bricks_of(x)[0]
        c = self.counts
        held = np.bincount(brick[:, 0] + c[0] * (brick[:, 1] + c[1] * brick[:, 2]),
                           minlength=int(c.prod()))  # fmt: skip
        if held.max(initial=0) * c.prod() > _UNEVEN * len(x):
            self.balance(x, everyone=True)

    def fractional(self, x: np.ndarray) -> np.ndarray:
        """The fractional coordinates by which the atoms go to the bricks,
        measured from origin."""
        return (x - self.lo) @ self.inverse + _TIE

    @property
    def origin(self) -> np.ndarray:
        """Where fractional measures from: lo moved by the tie."""
        return self.lo - _TIE * self.h.sum(axis=0)

    def migrate(
        self, fields: dict[str, np.ndarray], far: bool = False
    ) -> dict[str, np.ndarray]:
        """The local atoms after each went to the process of its brick:
        wrapped into the box along periodic directions (``image`` counts
        the boxes), then passed brick to brick along x, y and z. fields holds
        (n, ...) arrays of the local atoms: ``positions`` and ``image``
        among them. far, after the faces moved: as many bricks as it takes,
        else at most one."""
        fields = {k: np.ascontiguousarray(v) for k, v in fields.items()}
        s = self.fractional(fields["positions"])
        whole = np.where(self.pbc, np.floor(s), 0.0)
        if whole.any():
            fields["positions"] = fields["positions"] - whole @ self.h
            fields["image"] = fields["image"] + whole.astype(fields["image"].dtype)
            s = s - whole
        for d in range(3):
            if self.counts[d] == 1:
                continue
            while True:
                s = self.fractional(fields["positions"])
                step = self.brick_of(s[:, d], d) - self.at[d]
                if self.pbc[d]:
                    # the nearer way round, the next brick across the boundary
                    half = self.counts[d] // 2
                    step = (step + half) % self.counts[d] - half
                farthest = self.maximum(int(np.abs(step).max(initial=0)))
                if farthest == 0:
                    break
                if farthest > 1 and not far:
                    raise InvalidParameter(
                        "an atom moved farther than a brick between two builds of "
                        "the neighbor lists: the time step may be too long"
                    )
                # a brick on each pass towards its own
                step = np.sign(step)
                keep = step == 0
                received = []
                for side in (-1, 1):
                    destination, source = self.__neighbors(d, side)
                    sent = {k: v[step == side] for k, v in fields.items()}
                    got = _exchange_fields(self.comm, sent, destination, source)
                    received.append(got)
                fields = {
                    k: np.concatenate([v[keep]] + [r[k] for r in received])
                    for k, v in fields.items()
                }
                if not far:
                    break
        self.local = len(fields["positions"])
        return fields

    def __neighbors(self, d: int, side: int) -> tuple[int | None, int | None]:
        """The process this one sends to on a side along a box vector, and
        the one it receives from on the other; None at a boundary that is
        not periodic."""
        last = self.counts[d] - 1
        to, back = self.at.copy(), self.at.copy()
        to[d] += side
        back[d] -= side
        destination = (
            None if not self.pbc[d] and not 0 <= to[d] <= last else self.rank_of(to)
        )
        source = (
            None if not self.pbc[d] and not 0 <= back[d] <= last else self.rank_of(back)
        )
        return destination, source

    def borders(
        self, positions: np.ndarray, ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The positions and ids of the local atoms followed by those of the
        ghosts within the reach of this brick, periodic images among them;
        the lists of what went where are kept for ``follow``."""
        comm = self.comm
        x, idx = np.ascontiguousarray(positions), np.ascontiguousarray(ids)
        self.__sends = []
        lower, upper = self.lower, self.upper
        for d in range(3):
            # along a box vector of one brick the box itself is periodic
            if self.counts[d] == 1:
                continue
            # first the atoms before this direction: local ones and the ghosts
            # of the directions before, which carry the corners; then, when
            # the bricks are thinner than the reach, those that came the hop
            # before from the other side, passed on
            before = len(x)
            came = {-1: np.arange(before), 1: np.arange(before)}
            for _ in range(int(self.hops[d])):
                s = self.fractional(x)[:, d]
                for side in (-1, 1):
                    # those in the slab of the reach along the face on this
                    # side go to the brick there, shifted by a box vector
                    # across the boundary
                    candidates = came[side]
                    t = s[candidates]
                    if side < 0:
                        near = (t >= lower[d]) & (t < lower[d] + self.fraction[d])
                        edge = self.at[d] == 0
                    else:
                        near = (t < upper[d]) & (t >= upper[d] - self.fraction[d])
                        edge = self.at[d] == self.counts[d] - 1
                    chosen = candidates[near]
                    if edge and not self.pbc[d]:
                        chosen = chosen[:0]
                    shift = np.zeros(3)
                    if edge:
                        shift[d] = -side  # in box vectors, added to what is sent
                    destination, source = self.__neighbors(d, side)
                    sent = (x[chosen] + shift @ self.h, idx[chosen])
                    got = _exchange(comm, sent, destination, source)
                    # what went where, and where what came is among the atoms
                    count = len(got[0])
                    self.__sends.append(
                        (chosen, shift, destination, source, len(x), count)
                    )
                    came[side] = np.arange(len(x), len(x) + count)
                    x = np.concatenate([x, got[0]])
                    idx = np.concatenate([idx, got[1]])
        return x, idx

    def follow(self, positions: np.ndarray) -> np.ndarray:
        """The positions of the ghosts again, from those of the local atoms,
        along the lists of the last ``borders``."""
        return self.forward(positions[: self.local], shifted=True)

    def forward(self, values: np.ndarray, shifted: bool = False) -> np.ndarray:
        """Values of the local atoms, (local, ...), and those of their ghosts
        after them, along the lists of the last ``borders``; positions,
        shifted, by the box vectors the ghosts crossed. The ghosts of each
        message come straight into their rows, the buffers of MPI."""
        values = np.asarray(values)
        last = self.__sends[-1] if self.__sends else None
        size = last[4] + last[5] if last is not None else len(values)
        x = np.empty((size,) + values.shape[1:], dtype=values.dtype)
        x[: self.local] = values
        self.fill(x, shifted)
        return x

    def fill(self, x: np.ndarray, shifted: bool = False) -> None:
        """forward in place: the rows of the ghosts of x, (all, ...), from
        those of the local atoms before them."""
        for chosen, shift, destination, source, start, count in self.__sends:
            # rows by take, which copies them whole, faster than an index
            sent = x.take(chosen, axis=0)
            if shifted:
                sent += shift @ self.h
            self.__swap(sent, destination, x[start : start + count], source)

    def reverse(self, values: np.ndarray, copy: bool = True) -> np.ndarray:
        """Values, float64, of the local atoms and the ghosts, (all, ...), the values of
        each ghost added to those of its atom: the values of the local atoms.
        The lists of the last ``borders`` are gone through backwards, so that
        the ghosts of ghosts come back through them. copy=False adds into
        values, an array of the caller's own."""
        x = np.array(values, order="C") if copy else np.ascontiguousarray(values)
        width = int(np.prod(x.shape[1:]))  # given, as a process may have no rows
        for chosen, _, destination, source, start, count in reversed(self.__sends):
            back = np.empty((len(chosen),) + x.shape[1:], dtype=x.dtype)
            self.__swap(x[start : start + count], source, back, destination)
            if len(chosen):
                every = x.reshape(len(x), width)
                _add_rows(every, chosen, back.reshape(len(chosen), width))
        return x[: self.local]

    def neighbors_along(self, d: int, side: int) -> tuple[int | None, int | None]:
        """The process this one sends to on a side along a box vector, and the
        one it receives from on the other; None at a boundary that is not
        periodic."""
        return self.__neighbors(d, side)

    @property
    def messages(self) -> list:
        """The messages of the last ``borders``: (rows sent, the box vectors
        added to them, destination, source, the row the ghosts come in at,
        their number)."""
        return list(self.__sends)

    def swap(
        self,
        sent: np.ndarray,
        destination: int | None,
        received: np.ndarray,
        source: int | None,
    ) -> None:
        """Rows sent one way, the rows of received filled from the other."""
        self.__swap(sent, destination, received, source)

    def __swap(
        self,
        sent: np.ndarray,
        destination: int | None,
        received: np.ndarray,
        source: int | None,
    ) -> None:
        """Rows sent one way, the rows of received filled from the other, of
        known numbers, without pickles; nothing where there is no process.
        Memory of a GPU goes to MPI as it is."""
        null = self.__null
        self.comm.Sendrecv(
            _buffer(sent),
            dest=null if destination is None else destination,
            recvbuf=received,
            source=null if source is None else source,
        )

    def swap_all(self, messages: list) -> None:
        """Messages that do not depend on each other, (sent, destination,
        received, source) each as swap takes them, sent and received at once,
        each told by its place in the list."""
        null = self.__null
        waiting = []
        for tag, (_, _, received, source) in enumerate(messages):
            source = null if source is None else source
            if source is not None:
                waiting.append(self.comm.Irecv(received, source=source, tag=tag))
        for tag, (sent, destination, _, _) in enumerate(messages):
            destination = null if destination is None else destination
            if destination is not None:
                waiting.append(
                    self.comm.Isend(_buffer(sent), dest=destination, tag=tag)
                )
        if self.__waitall is not None:
            self.__waitall(waiting)
        else:
            for request in waiting:
                request.Wait()

    def set_reach(self, reach: float) -> None:
        self.reach = float(reach)
        self.set_box(self.h, self.lo)

    def total(self, value: Any) -> Any:
        """The sum over the processes: of an array of float64 through the
        buffers of MPI, as each step sums one."""
        if isinstance(value, np.ndarray) and value.dtype == np.float64:
            out = np.empty_like(value)
            self.comm.Allreduce(np.ascontiguousarray(value), out, op=self.__sum)
            return out
        return self.comm.allreduce(value)

    def maximum(self, value: float) -> float:
        """The largest over the processes."""
        out = np.empty(1)
        self.comm.Allreduce(np.array([float(value)]), out, op=self.__max)
        return float(out[0])


def _even_cuts(total: Any, s: np.ndarray, count: int) -> np.ndarray:
    """(count + 1,) the faces along a box vector between which the atoms of
    all the processes, of fractional coordinates s in [0, 1] here, are as
    many: from their histogram summed over the processes by total, then
    that of the bin of each face, and a straight line inside its finer bin;
    no brick thinner than _THINNEST of an even one."""
    edges = np.linspace(0.0, 1.0, _BINS + 1)
    held = total(np.histogram(s, bins=edges)[0].astype(np.float64))
    below = np.concatenate([[0.0], np.cumsum(held)])
    if below[-1] == 0:
        return np.linspace(0.0, 1.0, count + 1)
    targets = below[-1] * np.arange(1, count) / count
    bins = np.clip(np.searchsorted(below, targets, side="left") - 1, 0, _BINS - 1)
    fine = np.zeros((count - 1, _BINS))
    for j, b in enumerate(bins):
        finer = np.linspace(edges[b], edges[b + 1], _BINS + 1)
        fine[j] = np.histogram(s, bins=finer)[0]
    fine = total(fine)
    cuts = np.empty(count + 1)
    cuts[0], cuts[-1] = 0.0, 1.0
    width = 1.0 / _BINS**2
    for j, b in enumerate(bins):
        need = targets[j] - below[b]
        under = np.concatenate([[0.0], np.cumsum(fine[j])])
        k = int(np.clip(np.searchsorted(under, need, side="left"), 1, _BINS))
        step = under[k] - under[k - 1]
        part = 0.0 if step == 0 else (need - under[k - 1]) / step
        cuts[j + 1] = edges[b] + (k - 1 + min(max(part, 0.0), 1.0)) * width
    least = _THINNEST / count
    for j in range(1, count):
        cuts[j] = max(cuts[j], cuts[j - 1] + least)
    for j in range(count - 1, 0, -1):
        cuts[j] = min(cuts[j], cuts[j + 1] - least)
    return cuts


def _bricks_between(cuts: list, s: np.ndarray) -> np.ndarray:
    """(n, 3) int64 the brick of fractional coordinates s (n, 3) between the
    faces cuts along each box vector, those outside the box in the end
    bricks."""
    return np.stack([
        np.clip(np.searchsorted(c, s[:, d], side="right") - 1, 0, len(c) - 2)
        for d, c in enumerate(cuts)
    ], axis=1).astype(np.int64)  # fmt: skip


def _buffer(values: Any) -> Any:
    """What MPI sends of values: memory of a GPU as it is, else an array."""
    if hasattr(values, "__cuda_array_interface__"):
        return values
    return np.ascontiguousarray(values)


def _exchange(
    comm: Any, sent: tuple, destination: int | None, source: int | None
) -> tuple:
    """What a process sends one way and receives from the other; empty
    arrays where there is no process, at a boundary that is not periodic
    (never on both sides: a direction of one brick that is not periodic
    sends nothing)."""
    if destination is None:
        return comm.recv(source=source)
    if source is None:
        comm.send(sent, dest=destination)
        return tuple(a[:0] for a in sent)
    return comm.sendrecv(sent, dest=destination, source=source)


def _exchange_fields(
    comm: Any, sent: dict[str, np.ndarray], destination: int | None, source: int | None
) -> dict[str, np.ndarray]:
    """The fields of the atoms a process sends one way and receives from the
    other, as _exchange."""
    if destination is None:
        return comm.recv(source=source)
    if source is None:
        comm.send(sent, dest=destination)
        return {k: v[:0] for k, v in sent.items()}
    return comm.sendrecv(sent, dest=destination, source=source)


def world() -> Any:
    """The communicator of all the processes when this one is one of several
    under MPI, as mpirun, mpiexec or srun start them, or after mpi4py was
    imported; else None."""

    def more_than_one(name: str) -> bool:
        try:
            return int(os.environ.get(name, "1")) > 1
        except ValueError:
            return False

    # mpirun of Open MPI, PMI of MPICH, Intel MPI or srun --mpi=pmi2, MVAPICH;
    # srun --mpi=pmix names its tasks alone
    launched = any(
        more_than_one(name)
        for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE")
    ) or ("PMIX_RANK" in os.environ and more_than_one("SLURM_STEP_NUM_TASKS"))
    if not launched and "mpi4py.MPI" not in sys.modules:
        return None
    try:
        from mpi4py import MPI
    except ImportError:
        raise InvalidParameter(
            "MDAPY's dynamics on several processes needs mpi4py"
        ) from None
    comm = MPI.COMM_WORLD
    return comm if comm.Get_size() > 1 else None


def resolved(comm: Any) -> Any:
    """The communicator of the processes that share one simulation: those
    MPI started when comm is None (world), or comm, an mpi4py communicator;
    None for one process alone."""
    if comm is None:
        return world()
    if not all(
        callable(getattr(comm, name, None)) for name in ("Get_size", "Get_rank")
    ):
        raise InvalidParameter(f"comm must be a communicator of mpi4py, not {comm!r}")
    return comm if comm.Get_size() > 1 else None


def digest(*values: Any) -> bytes:
    """A digest of numbers, strings and arrays, in tuples and objects: an
    object given by its type and its attributes, whatever its repr; one
    within it by its repr when it has one of its own."""
    h = hashlib.blake2b(digest_size=16)

    def add(value: Any, depth: int) -> None:
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            h.update(repr((array.dtype.str, array.shape)).encode())
            h.update(array.tobytes())
        elif value is None or isinstance(
            value, (bool, int, float, complex, str, bytes, np.generic)
        ):
            h.update(repr(value).encode())
        elif isinstance(value, (list, tuple)):
            h.update(b"(")
            for item in value:
                add(item, depth)
            h.update(b")")
        elif isinstance(value, dict):
            h.update(b"{")
            for key in sorted(value, key=str):
                h.update(str(key).encode())
                add(value[key], depth)
            h.update(b"}")
        elif depth > 0 and type(value).__repr__ is not object.__repr__:
            # an object within, as a calculator, whose caches may differ from
            # process to process: by what it says it is
            h.update(repr(value).encode())
        else:
            h.update(type(value).__name__.encode())
            fields = getattr(value, "__dict__", None)
            if fields is not None and depth < 3:
                add(fields, depth + 1)
        h.update(b"|")

    for value in values:
        add(value, 0)
    return h.digest()


def of_system(system: System) -> tuple:
    """What the processes of one simulation must hold alike of its atoms."""
    table = system.table
    values: list[Any] = [
        len(system),
        system.box.matrix,
        system.box.origin,
        system.box.pbc,
    ]
    for name in ("positions", "velocities", "mass", "movable"):
        if name in table.columns:
            values += [name, np.asarray(table[name].to_numpy())]
    if "element" in table.columns:
        values += ["element", table["element"].to_physical().to_numpy()]
    return tuple(values)


def agree(comm: Any, what: str, *values: Any) -> None:
    """Raises on every process of comm unless each gives the same values:
    the processes of one simulation run the same script."""
    if comm is None:
        return
    digests = comm.allgather(digest(*values))
    other = next((r for r, d in enumerate(digests) if d != digests[0]), None)
    if other is not None:
        raise InvalidParameter(
            f"the processes of one simulation differ in {what}: process {other} "
            "from process 0. They run one simulation together, split among them; "
            "for a simulation on each process alone, give comm=MPI.COMM_SELF, or "
            "a communicator of each group of processes"
        )


def _reach(
    calculator: Any, target: bool = False, staged: bool = False
) -> tuple[float, float]:
    """How far from the brick a process needs ghosts, and those whose
    neighbors it needs too: the cutoff, and none, for the potentials that
    compute the atoms of a process alone (``_split``), sending what each atom
    has of its neighbors to the ghosts or the forces on the ghosts back, and
    the pair potentials. The springs of a Switch tie each atom to its site
    alone. staged: for the GPU of a process, where a potential that computes
    the atoms of the process alone in stages (EAM, the pair potentials, MIRAP)
    needs the cutoff, and the others twice it. MIRAP otherwise,
    and the models of torch, reach further, through their message layers
    (_mirap_reach)."""
    from mdapy.calculators import (
        ADP,
        D3,
        EAM,
        MEAM,
        MIRAP,
        NEP,
        MeasuredScattering,
        StillingerWeber,
        Tersoff,
        Torch,
    )
    from mdapy.calculators._overlay import Overlay
    from mdapy.calculators._pair import _PairCalculator

    parts = calculator.calculators if isinstance(calculator, Overlay) else (calculator,)
    if any(isinstance(p, D3) for p in parts):
        raise InvalidParameter(
            "MDAPY's dynamics on several processes does not split D3, whose pairs "
            "reach tens of Å: run it on one process"
        )
    if any(isinstance(p, MeasuredScattering) for p in parts):
        raise InvalidParameter(
            "MDAPY's dynamics on several processes does not split measured "
            "scattering, which depends on every atom: run it on one process"
        )
    thin = staged and _on_gpu(calculator) and calculator._on_device.potential.thin
    if isinstance(calculator, (MIRAP, Torch)) and not thin:
        return _mirap_reach(calculator)
    pair = isinstance(calculator, _PairCalculator)
    if isinstance(calculator, Overlay) and calculator._split is not None:
        # split as its calculators, each with its own reach
        return (
            max(_reach(p, target)[0] for p in calculator.calculators),
            max(_reach(p, target)[1] for p in calculator.calculators),
        )
    if isinstance(calculator, Overlay) and not _on_gpu(calculator):
        # computed whole, the atoms and the ghosts: a pair potential needs
        # ghosts within its cutoff, a many-body one within twice its cutoff,
        # with the neighbors of those within its cutoff
        reaches = []
        for part in calculator.calculators:
            _reach(part)  # each one that splits
            c = float(part.cutoff)
            if isinstance(part, (MIRAP, Torch)):
                reaches.append(_mirap_reach(part))
            else:
                reaches.append(
                    (c, 0.0) if isinstance(part, _PairCalculator) else (2.0 * c, c)
                )
        return max(r for r, _ in reaches), max(c for _, c in reaches)
    if thin:
        return float(calculator.cutoff), 0.0
    if _on_gpu(calculator) and not pair:
        # any many-body potential on the GPU, which computes the atoms and the
        # ghosts whole
        return 2.0 * float(calculator.cutoff), float(calculator.cutoff)
    if (
        isinstance(calculator,
                   (_PairCalculator, EAM, ADP, MEAM, NEP, StillingerWeber, Tersoff))
        or (target and isinstance(calculator, Springs))
    ):  # fmt: skip
        return float(calculator.cutoff), 0.0
    raise InvalidParameter(
        "MDAPY's dynamics on several processes splits MDAPY's own potentials, EAM, "
        "ADP, MEAM, NEP, Tersoff, Stillinger-Weber and the pair potentials, not "
        f"{type(calculator).__name__}: run it on one process"
    )


def _mirap_reach(potential: Any) -> tuple[float, float]:
    """The reach of MIRAP, or of a model of torch, which compute the atoms and
    the ghosts whole: the energy of an atom reaches its cutoff c and, through
    the message layers, their cutoffs s further; the forces on the atoms of
    the brick take the energies of the atoms within c + s of it, and those
    the features of the atoms within s of them, each from its own neighbors:
    those within c + 2 s, and ghosts within 2 (c + s)."""
    c, s = float(potential.cutoff), float(potential._message_reach)
    return 2.0 * (c + s), c + 2.0 * s


def _for_parts(calculator: Any, table: pl.DataFrame) -> Any:
    """The calculator for the parts of the system of table, all the atoms,
    that processes compute: MIRAP, alone or in an Overlay, with its experts
    merged for the composition of the whole system (MIRAP._for_parts_of);
    the others as they are."""
    from mdapy.calculators import MIRAP
    from mdapy.calculators._overlay import Overlay

    if isinstance(calculator, MIRAP):
        return calculator._for_parts_of(table)
    if isinstance(calculator, Overlay) and any(
        isinstance(p, MIRAP) for p in calculator.calculators
    ):
        return Overlay([_for_parts(p, table) for p in calculator.calculators])
    return calculator


def _on_gpu(calculator: Any) -> bool:
    """Whether MDAPY computes the potential on the GPU, with a neighbor list
    of its own there; not a model of torch on the GPU, which takes the list
    of the processor."""
    return (
        getattr(calculator, "device", "cpu") == "cuda"
        and getattr(calculator, "_on_device", None) is not None
    )


def _centered(neighbors: NeighborList, centers: int, symmetric: bool) -> NeighborList:
    """The pairs of the first atoms, the centers, alone: the others have no
    neighbors, and the calculator spends nothing on them. symmetric: the
    pairs of a center and another kept both ways, for the potentials that
    give each pair's terms to its other atom through the pair back; no term
    of another reaches the atoms of the process, whose neighbors are all
    centers."""
    offsets = np.asarray(neighbors.offsets)
    n = len(offsets) - 1
    if symmetric:
        first = np.repeat(np.arange(n), np.diff(offsets))
        kept = (first < centers) | (np.asarray(neighbors.j) < centers)
        counts = np.bincount(first[kept], minlength=n)
    else:
        kept = slice(0, int(offsets[centers]))
        counts = np.diff(offsets)
        counts[centers:] = 0
    return NeighborList(
        neighbors.system,
        neighbors.cutoff,
        np.concatenate([[0], np.cumsum(counts)]).astype(offsets.dtype),
        np.array(neighbors.j[kept]),
        np.array(neighbors.shifts[kept]),
        np.array(neighbors.distances[kept]),
    )


class DomainAtoms(_HostAtoms):
    """The atoms of one MPI process in MDAPY's dynamics on the processor:
    those in its brick of the box, wrapped into the box along the periodic
    directions with the boxes they crossed counted, and the ghosts within the
    reach of the potential and the skin. The calculator computes the atoms of
    the brick and the ghosts as a system without periodic directions; the
    forces of the atoms of the brick are those of the whole system, and their
    energies and virials sum to its energy and virial. The arrays of all the
    atoms that the dynamics reads, positions, velocities and forces, are
    gathered on every process, in the order of the atoms."""

    def __init__(
        self,
        comm: Any,
        calculator: Calculator,
        x: np.ndarray,
        v: np.ndarray,
        masses: np.ndarray,
        restrict: Any,
        box: Box,
        skin: float,
    ):
        self.__skin = float(skin)
        try:
            self.__bricks = Bricks(
                comm,
                box.matrix,
                box.origin,
                box.pbc,
                _reach(calculator)[0] + self.__skin,
            )
        except ValueError as error:
            raise InvalidParameter(str(error)) from None
        self.__masses_of_all = masses
        super().__init__(calculator, x, v, masses, restrict)
        # the rows of the atoms there are, in their order, of all there have
        # been; None while no atom has left and each is at the place of its row
        self.__living: np.ndarray | None = None
        self.__distribute(x, v, None)

    def __places(self, rows: np.ndarray) -> np.ndarray:
        """The places of atoms of those rows among the atoms there are, by
        which arrays of all the atoms and their table are read."""
        return rows if self.__living is None else np.searchsorted(self.__living, rows)

    def __distribute(
        self, x: np.ndarray, v: np.ndarray, forces: np.ndarray | None
    ) -> None:
        """This process's atoms of arrays of all the atoms there are."""
        bricks = self.__bricks
        self._count = len(x)
        bricks.start(x)
        brick, whole = bricks.bricks_of(x)
        mine = np.flatnonzero((brick == bricks.at).all(axis=1))
        self._x = x[mine] - whole[mine] @ bricks.h
        self._v = np.array(v[mine], dtype=float)
        self._forces = None if forces is None else np.array(forces[mine], dtype=float)
        self.__image = whole[mine].astype(np.int64)
        mine = mine.astype(np.int64)
        self.__mine(mine if self.__living is None else self.__living[mine])
        bricks.local = len(mine)
        # the positions, the matrix and the origin of the box at the last
        # build; the atoms and the ghosts then, and their box
        self.__built: tuple | None = None
        self.__at_build: tuple = ()
        self.__ghosts: np.ndarray = self._x  # this process's atoms and the ghosts
        # of the last build: its system, and the neighbor lists and species of
        # the calculators, by slot
        self.__system: System | None = None
        self.__kept: dict = {}
        self.__matrix = np.ascontiguousarray(bricks.h)
        self.__sub_ids: np.ndarray = self._ids  # the ids of them
        # the order of the ghosts, nearest the brick first, the row of each in
        # that order, and how far each is; None while they stay as they came
        self.__order: np.ndarray | None = None
        self.__inverse: np.ndarray | None = None
        self.__far: np.ndarray = np.zeros(0)
        self.__part: Any = None  # their table
        self.__box: Box | None = None  # their box, not periodic
        # the calculators for this process's part (_for_parts), by calculator
        self.__parts: dict = {}

    def __mine(self, ids: np.ndarray) -> None:
        self._ids = ids
        self._rows = ids
        self._masses = self.__masses_of_all[ids]

    def __gather(self, values: np.ndarray) -> np.ndarray:
        """Values of this process's atoms as an array of all, on every
        process."""
        parts = self.__bricks.comm.allgather((self._ids, values))
        out = np.empty((self._count,) + values.shape[1:], dtype=values.dtype)
        for ids, part in parts:
            out[self.__places(ids)] = part
        return out

    # -- atoms that arrive and leave ---------------------------------------

    def divide(self) -> None:
        """The bricks of a run in which a film grows: the grid of least
        surface of a box as high along its open vector as the atoms, and no
        thinner than the reach of the ghosts, so that the vacuum does not
        count; that before stays where this one would cut the box too thin.
        The atoms go to their processes anew."""
        old, x = self.__bricks, self.positions
        s = (x - old.lo) @ old.inverse
        thick = 1.0 / np.linalg.norm(old.inverse, axis=0)
        filled = np.maximum(np.ptp(s, axis=0), old.reach / thick)
        h = np.where(old.pbc, 1.0, np.minimum(filled, 1.0))[:, None] * old.h
        counts = grid(old.comm.Get_size(), h, old.pbc)
        if counts == tuple(old.counts):
            return
        try:
            bricks = Bricks(old.comm, old.h, old.lo, old.pbc, old.reach, counts)
        except ValueError:
            return
        v, forces = self.velocities, None if self._forces is None else self.forces
        self.__bricks = bricks
        self.__distribute(x, v, forces)

    def beyond(
        self, normal: np.ndarray, offset: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gone, x, v = super().beyond(normal, offset)
        comm = self.__bricks.comm
        if not comm.allreduce(len(gone)):
            return gone, x, v
        parts = comm.allgather((self.__places(self._ids[gone]), x, v))
        places, x, v = (np.concatenate(p) for p in zip(*parts))
        order = np.argsort(places)
        return places[order], x[order], v[order]

    def erase(self, kept: np.ndarray) -> None:
        mine = kept[self.__places(self._ids)]
        rows = np.arange(self._count) if self.__living is None else self.__living
        self.__living = rows[kept]
        self._count = len(self.__living)
        self.__settle(self._x[mine], self._v[mine], self.__image[mine], self._ids[mine])

    def insert(
        self,
        x: np.ndarray,
        v: np.ndarray,
        masses: np.ndarray,
        first: int,
        kinds: np.ndarray | None,
        elements: Any,
    ) -> None:
        """As on one process; each atom goes to the process whose brick holds
        its place. The masses are kept by row, of the atoms that left too."""
        bricks, rows = self.__bricks, np.arange(first, first + len(x))
        every = np.zeros(first + len(x))
        every[: len(self.__masses_of_all)] = self.__masses_of_all
        every[first:] = masses
        self.__masses_of_all = every
        self._more_rows(len(x), kinds)
        if self.__living is not None:
            self.__living = np.append(self.__living, rows)
        brick, whole = bricks.bricks_of(x)
        mine = (brick == bricks.at).all(axis=1)
        self.__settle(
            np.concatenate([self._x, (x - whole @ bricks.h)[mine]]),
            np.concatenate([self._v, v[mine]]),
            np.concatenate([self.__image, whole[mine].astype(self.__image.dtype)]),
            np.append(self._ids, rows[mine]),
        )
        self._count += len(x)
        self.__parts = {}  # made for the elements there were

    def __settle(
        self, x: np.ndarray, v: np.ndarray, image: np.ndarray, ids: np.ndarray
    ) -> None:
        """This process's atoms, which go to their bricks at the next
        computation of the forces, their ghosts found again."""
        self._x, self._v, self.__image = x, v, image
        self.__mine(ids)
        self.__bricks.local = len(ids)
        self.__built = None

    def _total(self, value: Any) -> Any:
        return self.__bricks.total(value)

    def _agreed(self, value: Any) -> Any:
        return self.__bricks.comm.bcast(value, root=0)

    def _least(self, value: Any) -> Any:
        return np.min(np.stack(self.__bricks.comm.allgather(np.asarray(value))), axis=0)

    @property
    def positions(self) -> np.ndarray:
        """Unwrapped, as on one process."""
        return self.__gather(self._x + self.__image @ self.__bricks.h)

    @property
    def velocities(self) -> np.ndarray:
        return self.__gather(self._v)

    @velocities.setter
    def velocities(self, v: np.ndarray) -> None:
        self._v = np.array(v[self.__places(self._ids)], dtype=float)

    @property
    def forces(self) -> np.ndarray:
        return self.__gather(self._forces)

    def compute(
        self, table: pl.DataFrame, box: Box, energy: bool, virial: bool
    ) -> tuple[float, np.ndarray]:
        self.__update(table, box)
        return super().compute(table, box, energy, virial)

    def remap(
        self, old_lo: np.ndarray, old: np.ndarray, lo: np.ndarray, new: np.ndarray
    ) -> None:
        """The atoms carried with the box, and the bricks with them: the
        boxes the atoms crossed count in the new box at once."""
        super().remap(old_lo, old, lo, new)
        self.__set_box(new, lo)

    def __set_box(self, h: np.ndarray, lo: np.ndarray) -> None:
        try:
            self.__bricks.set_box(h, lo)
        except ValueError as error:
            raise InvalidParameter(str(error)) from None

    def __update(self, table: pl.DataFrame, box: Box) -> None:
        """The atoms moved to the processes of their bricks and the ghosts
        found again when the atoms and the box moved so far since the last
        time that a pair or a ghost may be missing, as for the lists of one
        process (_nearer); else the ghosts moved with their atoms, by the box
        vectors now."""
        bricks = self.__bricks
        if not (
            np.array_equal(box.matrix, bricks.h)
            and np.array_equal(box.origin, bricks.lo)
        ):
            self.__set_box(box.matrix, box.origin)
        if self.__built is not None:
            nearer = _nearer(self._x, bricks.h, bricks.lo, self.__built, bricks.reach)
            if not bricks.maximum(nearer) < self.__skin:
                self.__built = None
        if self.__built is None:
            self.__build(table, box)
        else:
            self.__follow()
            if not (
                np.array_equal(self.__box.matrix, bricks.h)
                and np.array_equal(self.__box.origin, bricks.lo)
            ):
                self.__set_part_box()

    def __follow(self) -> None:
        """The ghosts moved with their atoms. In the order they came in, they
        stay in one array, whose first rows are this process's atoms: nothing
        but the messages is copied."""
        bricks = self.__bricks
        if self.__order is not None:
            self.__ghosts = bricks.follow(self._x).take(self.__order, axis=0)
            return
        if self._x.base is not self.__ghosts:
            self.__ghosts[: bricks.local] = self._x
            self._x = self.__ghosts[: bricks.local]
        bricks.fill(self.__ghosts, shifted=True)

    def __set_part_box(self) -> None:
        """The box of the atoms and the ghosts, as it is now."""
        bricks = self.__bricks
        self.__box = Box(
            bricks.h, origin=bricks.lo, pbc=bricks.pbc & (bricks.counts == 1)
        )
        self.__matrix = np.ascontiguousarray(self.__box.matrix)

    def __build(self, table: pl.DataFrame, box: Box) -> None:
        """The atoms moved to their bricks and the ghosts found; the rows of
        the table of all the atoms taken for both."""
        bricks = self.__bricks
        # the faces moved when the atoms crowd into some bricks
        far = bricks.imbalance(len(self._x)) > _UNEVEN
        if far:
            bricks.balance(self._x)
        fields = bricks.migrate(
            {"positions": self._x, "velocities": self._v, "image": self.__image,
             "id": self._ids},
            far=far,
        )  # fmt: skip
        self._x, self._v = fields["positions"], fields["velocities"]
        self.__image = fields["image"]
        self.__mine(fields["id"])
        ghosts, ids = bricks.borders(self._x, self._ids)
        self.__order = self.__inverse = None
        if self.__inner() > 0.0:
            # the ghosts nearest the brick first, so that those whose neighbors
            # the potential needs come before the others; else as they came,
            # along the faces, atoms close in space close in memory
            n = bricks.local
            far = self.__beyond(ghosts[n:])
            order = np.argsort(far, kind="stable")
            self.__order = np.concatenate([np.arange(n), n + order])
            self.__inverse = np.empty_like(self.__order)
            self.__inverse[self.__order] = np.arange(len(self.__order))
            self.__far = far[order]
            ghosts, ids = ghosts[self.__order], ids[self.__order]
        self.__ghosts = np.ascontiguousarray(ghosts)
        self.__sub_ids = np.ascontiguousarray(ids, dtype=np.int64)
        self.__part = table[self.__places(ids)]
        self.__set_part_box()
        # a copy: the atoms move in the array of the ghosts (__follow)
        self.__at_build = self.__ghosts.copy(), self.__box
        self.__system = None
        self.__kept = {}
        self.__built = self._x.copy(), bricks.h.copy(), bricks.lo.copy()
        self._lists = {}

    def __inner(self) -> float:
        """How far from the brick the potential, or the target of a Switch,
        needs the neighbors of the ghosts."""
        inner = _reach(self._calculator)[1]
        if self._target:
            inner = max(inner, _reach(self._target, target=True)[1])
        return inner

    def __built_system(self) -> System:
        """The atoms and the ghosts at the last build, as a system."""
        if self.__system is None:
            ghosts, box = self.__at_build
            self.__system = System(table=self.__part.with_columns(
                pl.Series("positions", ghosts, dtype=pl.Array(pl.Float64, 3))
            ), box=box)  # fmt: skip
        return self.__system

    def __forward(self, values: np.ndarray) -> np.ndarray:
        """Values of this process's atoms, and of the ghosts after them."""
        every = self.__bricks.forward(values)
        return every if self.__order is None else every.take(self.__order, axis=0)

    def __reverse(self, values: np.ndarray) -> np.ndarray:
        """Values of the atoms and the ghosts: those of this process's atoms,
        the ghosts' added."""
        if self.__inverse is None:  # the arrays of a kernel, no one else's
            return self.__bricks.reverse(np.asarray(values), copy=False)
        ordered = np.asarray(values).take(self.__inverse, axis=0)
        return self.__bricks.reverse(ordered, copy=False)

    def __beyond(self, x: np.ndarray) -> np.ndarray:
        """How far atoms are from the brick, in Å across its faces; the end
        bricks along a direction that is not periodic reach out of the box."""
        bricks = self.__bricks
        s = bricks.fractional(x)
        closed = bricks.pbc
        lower = np.where(~closed & (bricks.at == 0), -np.inf, bricks.lower)
        upper = np.where(
            ~closed & (bricks.at == bricks.counts - 1), np.inf, bricks.upper
        )
        out = np.maximum(np.maximum(lower - s, s - upper), 0.0)
        thick = 1.0 / np.linalg.norm(bricks.inverse, axis=0)
        return (out * thick).max(axis=1, initial=0.0)

    def _wide(self, current: System, calculator: Any) -> NeighborList:
        """The pairs of the atoms whose neighbors the calculator needs: this
        process's atoms, and for a many-body potential the ghosts within its
        cutoff and the skin of the brick."""
        from mdapy.calculators import MEAM, MIRAP, NEP, StillingerWeber, Tersoff, Torch

        centers = self.__bricks.local
        inner = _reach(calculator, target=True)[1]
        if inner > 0.0:
            centers += int(np.searchsorted(self.__far, inner + self.__skin, "right"))
        full = NeighborList.build(current, float(calculator.cutoff) + self.__skin)
        parts = getattr(calculator, "calculators", (calculator,))
        symmetric = any(
            isinstance(p, (MEAM, MIRAP, NEP, StillingerWeber, Tersoff, Torch))
            for p in parts
        )
        return _centered(full, centers, symmetric)

    def _evaluate(
        self, slot: str, calculator: Any, table: pl.DataFrame, box: Box, wanted: tuple
    ) -> tuple[float, np.ndarray, np.ndarray, Any]:
        n = self.__bricks.local
        virial = "virial" in wanted and WITHOUT_VIRIAL not in wanted
        if isinstance(calculator, Springs):
            # each atom tied to its own site: this process's atoms alone, in
            # the periodic box, at their unwrapped places
            places = self.__places(self._ids)
            springs = Springs(calculator.sites[places], calculator.constants[places])
            current = System(self._x + self.__image @ self.__bricks.h, box)
            result = springs.compute(current, ("energy", "atomic_energies", "forces"))
            energies = np.asarray(result.atomic_energies, dtype=float)
            return (
                float(energies.sum()),
                np.asarray(result.forces, dtype=float),
                np.full((3, 3), np.nan),
                SimpleNamespace(atomic_energies=energies, atomic_virials=None),
            )
        # a potential on the GPU computes the atoms and the ghosts whole,
        # with a neighbor list of its own
        split = None if _on_gpu(calculator) else getattr(calculator, "_split", None)
        if split is not None:
            # the calculator computes this process's atoms alone, and sends
            # what it needs to the ghosts or back from them; its neighbor list
            # and species, of the system of the last build, serve until the
            # next, which comes before an atom has moved half the skin
            # on one thread, the pairs this process computes once among the
            # processes, as LAMMPS's newton on, from the pairs of its own atoms
            # alone; but the heat flux of the three-body terms, which each atom
            # gathers from the pairs of the ghosts too
            alone = (
                getattr(calculator, "_pairs_once", False)
                and get_num_threads() == 1
                and not (
                    HEAT_FLUX_TERMS in wanted
                    and getattr(calculator, "_heat_needs_ghosts", False)
                )
            )
            slot = f"{slot} alone" if alone else slot
            kept = self.__kept.get(slot)
            if kept is None:
                built = self.__built_system()
                once = None
                if alone:
                    # one search for the pairs computed once, and for the
                    # three-body terms every pair of this process's atoms
                    rows = getattr(calculator, "_once_with_rows", False)
                    box = built.box
                    cutoff = float(calculator.cutoff) + self.__skin
                    lists = _native_calculators.build_once(
                        np.ascontiguousarray(self.__at_build[0]),
                        np.ascontiguousarray(box.matrix),
                        np.ascontiguousarray(box.origin), np.ascontiguousarray(box.pbc),
                        cutoff, n, self.__sub_ids, rows,
                    )  # fmt: skip
                    pairs, full = lists if rows else (lists, lists)
                    wide = NeighborList(built, cutoff, *full)
                    once = pairs[:3]
                else:
                    wide = self._wide(built, calculator)
                kept = self.__kept[slot] = (
                    wide,
                    np.ascontiguousarray(calculator._species(built)),
                    once,
                    once is None or getattr(calculator, "_once_with_rows", False),
                )
            neighbors, species, once, _ = kept
            atoms = (species, np.ascontiguousarray(self.__ghosts), self.__matrix)
            part = split(atoms, tuple(wanted), neighbors, n, self.__forward,
                         self.__reverse, self.__sub_ids, once)  # fmt: skip
            return (
                float(part.energy),
                np.asarray(part.forces, dtype=float),
                part.virial if virial else np.full((3, 3), np.nan),
                SimpleNamespace(atomic_energies=part.atomic_energies,
                                atomic_virials=part.atomic_virials),
            )  # fmt: skip
        calculator = self.__for_parts(calculator, table)
        current = System(table=self.__part.with_columns(
            pl.Series("positions", self.__ghosts.copy(), dtype=pl.Array(pl.Float64, 3))
        ), box=self.__box)  # fmt: skip
        neighbors = (
            None if _on_gpu(calculator) else self._neighbors(slot, current, calculator)
        )
        # MIRAP sums the virial over this process's atoms itself
        owned = None if _on_gpu(calculator) else getattr(
            calculator, "_compute_owned", None
        )  # fmt: skip
        extra = ("atomic_energies",)
        if virial and owned is None:
            extra += ("atomic_virials",)
        # the energies are needed: only those of this process's atoms count
        wanted = tuple(p for p in wanted if p != WITHOUT_ENERGY) + tuple(
            p for p in extra if p not in wanted
        )
        result = (
            calculator.compute(current, wanted, neighbors=neighbors)
            if owned is None
            else owned(current, wanted, n, neighbors)
        )
        _no_entropy_term(result)
        energies = np.asarray(result.atomic_energies, dtype=float)[:n]
        virials = (
            np.asarray(result.atomic_virials, dtype=float)[:n]
            if result.atomic_virials is not None
            else None
        )
        if not virial:
            work = np.full((3, 3), np.nan)
        else:
            work = virials.sum(axis=0) if owned is None else result.virial
        return (
            float(energies.sum()),
            np.asarray(result.forces, dtype=float)[:n],
            work,
            SimpleNamespace(atomic_energies=energies, atomic_virials=virials),
        )

    def __for_parts(self, calculator: Any, table: pl.DataFrame) -> Any:
        """The calculator for this process's part of the atoms of table, the
        atoms of the run (_for_parts), made once for each calculator."""
        kept = self.__parts.get(id(calculator))
        if kept is None or kept[0] is not calculator:
            kept = self.__parts[id(calculator)] = (
                calculator,
                _for_parts(calculator, table),
            )
        return kept[1]

    def _neighbor_counts(self, which: np.ndarray, cutoff: float) -> np.ndarray:
        """From the list of the potential over this process's atoms and the
        ghosts, or for a potential on the GPU a list of the processor's own,
        kept until the next build."""
        kept = self.__kept.get("potential", self.__kept.get("potential alone"))
        # the list of the potential where it has every pair of the atoms
        full = kept is not None and kept[3]
        wide = kept[0] if full else self._lists.get("potential")
        if wide is None:
            wide = self.__kept.get("stopping")
            if wide is None:
                wide = self.__kept["stopping"] = NeighborList.build(
                    self.__built_system(), cutoff + self.__skin
                )
        return _counted(wide, self.__ghosts, self.__matrix, which, cutoff)

    def set_switch(self, target: Any) -> None:
        super().set_switch(target)
        self.__kept.pop("target", None)
        if target:
            reach, inner = _reach(target, target=True)
            reach += self.__skin
            if inner > 0.0 and self.__order is None:
                self.__built = None  # the ghosts in their order
            if reach > self.__bricks.reach:
                try:
                    self.__bricks.set_reach(reach)
                except ValueError as error:
                    raise InvalidParameter(str(error)) from None
                self.__built = None

    # this process's part of the atoms: found again from a restart
    _TRANSIENT = _HostAtoms._TRANSIENT + (
        "_rows",
        "_DomainAtoms__bricks",
        "_DomainAtoms__masses_of_all",
        "_DomainAtoms__living",
        "_DomainAtoms__image",
        "_DomainAtoms__built",
        "_DomainAtoms__at_build",
        "_DomainAtoms__ghosts",
        "_DomainAtoms__system",
        "_DomainAtoms__kept",
        "_DomainAtoms__matrix",
        "_DomainAtoms__sub_ids",
        "_DomainAtoms__order",
        "_DomainAtoms__inverse",
        "_DomainAtoms__far",
        "_DomainAtoms__part",
        "_DomainAtoms__box",
        "_DomainAtoms__skin",
        "_DomainAtoms__parts",
    )

    def state(self) -> dict[str, Any]:
        """As on one process: arrays of all the atoms, in their order, so
        that a restart does not depend on the number of processes."""
        kept = super().state()
        kept["_x"] = self.positions
        kept["_v"] = self.velocities
        kept["_forces"] = None if self._forces is None else self.forces
        rows = self.__living
        if rows is None:
            rows = np.arange(self._count, dtype=np.int64)
        else:
            kept["_rows"] = rows
        kept["_ids"], kept["_masses"] = rows, self.__masses_of_all[rows]
        for name in ("_HostAtoms__virials", "_HostAtoms__energies"):
            if kept.get(name) is not None:
                kept[name] = self.__gather(kept[name])
        return kept

    def restore(self, state: dict[str, Any]) -> None:
        super().restore(state)
        rows = np.asarray(state["_ids"], dtype=np.int64)
        whole = np.array_equal(rows, np.arange(len(rows)))
        self.__living = None if whole else rows
        self.__masses_of_all = np.zeros(int(rows.max(initial=-1)) + 1)
        self.__masses_of_all[rows] = state["_masses"]
        self.__distribute(state["_x"], state["_v"], state["_forces"])
        for name in ("_HostAtoms__virials", "_HostAtoms__energies"):
            if state.get(name) is not None:
                vars(self)[name] = state[name][self.__places(self._ids)]


class SharedForces:
    """The forces of a calculator on many processes for a computation that
    every process takes whole, as a minimization: every process has every
    atom, and computes the atoms of its brick with the ghosts within the
    reach of the calculator and the skin, found from the atoms it has; what
    a many-body potential sends to the ghosts or back goes through all the
    atoms at once. The results, of all the atoms, are the same on every
    process, so that the steps that use them are too."""

    def __init__(self, comm: Any, calculator: Calculator, skin: float):
        self.comm = comm
        self.calculator = calculator
        self.__skin = float(skin)
        reach, inner = _reach(calculator)
        self.__reach, self.__inner = reach + self.__skin, inner
        if _on_gpu(calculator):
            from mdapy.calculators._gpu import share

            share(comm, calculator)
        # a potential on the GPU computes the atoms and the ghosts whole there
        self.__split = (
            None if _on_gpu(calculator) else getattr(calculator, "_split", None)
        )
        self.__kept: Any = None  # of the last build, while it serves
        self.__part: Any = None  # the calculator for the parts (_for_parts)

    def __build(self, system: System) -> None:
        """This process's atoms and ghosts: the atom and the shift of each,
        local ones first, their neighbor list and species."""
        comm, box = self.comm, system.box
        h, lo = np.asarray(box.matrix, dtype=float), np.asarray(box.origin, dtype=float)
        pbc = np.asarray(box.pbc, dtype=bool)
        counts = np.array(grid(comm.Get_size(), h, pbc))
        rank = comm.Get_rank()
        at = np.array([rank // (counts[1] * counts[2]), (rank // counts[2]) % counts[1],
                       rank % counts[2]])  # fmt: skip
        inverse = np.linalg.inv(h)
        thick = 1.0 / np.linalg.norm(inverse, axis=0)
        split = counts > 1
        if (split & (thick <= self.__reach)).any():
            raise InvalidParameter(
                "the box is thinner than the reach of the ghosts along a vector it "
                "is cut along: fewer processes"
            )
        x = np.asarray(system["positions"], dtype=float)
        s = (x - lo) @ inverse + _TIE
        whole = np.where(pbc, np.floor(s), 0.0)
        s -= whole
        # the faces moved when the atoms crowd into some bricks, the same on
        # every process, which has them all
        cuts = [np.linspace(0.0, 1.0, c + 1) for c in counts]
        brick = _bricks_between(cuts, s)
        held = np.bincount(
            (brick[:, 0] * counts[1] + brick[:, 1]) * counts[2] + brick[:, 2],
            minlength=int(counts.prod()),
        )
        if held.max() * counts.prod() > _UNEVEN * len(x):
            for d in np.flatnonzero(split):
                cuts[d] = _even_cuts(
                    lambda v: v, np.clip(s[:, d], 0.0, 1.0), int(counts[d])
                )
            brick = _bricks_between(cuts, s)
        low = np.array([cuts[d][at[d]] for d in range(3)])
        high = np.array([cuts[d][at[d] + 1] for d in range(3)])
        lower = np.where(~pbc & (at == 0), -np.inf, low)
        upper = np.where(~pbc & (at == counts - 1), np.inf, high)
        mine = np.flatnonzero((brick == at).all(axis=1))
        # the atoms and their images across the periodic vectors cut into
        # bricks, within the reach of the brick
        steps = [(-1, 0, 1) if (pbc[d] and split[d]) else (0,) for d in range(3)]
        ghosts, shifts = [], []
        for a in steps[0]:
            for b in steps[1]:
                for c in steps[2]:
                    f = s + np.array([a, b, c])
                    out = np.maximum(np.maximum(lower - f, f - upper), 0.0)
                    far = (out * thick).max(axis=1)
                    near = np.flatnonzero(far <= self.__reach)
                    if (a, b, c) == (0, 0, 0):
                        near = np.setdiff1d(near, mine, assume_unique=True)
                    ghosts.append((near, far[near]))
                    shifts.append(np.repeat([[a, b, c]], len(near), axis=0))
        far = np.concatenate([g[1] for g in ghosts])
        order = np.argsort(far, kind="stable")  # the nearest first
        ids = np.concatenate([mine, np.concatenate([g[0] for g in ghosts])[order]])
        shift = np.concatenate(
            [np.zeros((len(mine), 3)), np.concatenate(shifts)[order].astype(float)]
        )
        # the places of the atoms are those they have, wrapped, and shifted
        images = shift - whole[ids]
        sub_box = Box(h, origin=lo, pbc=pbc & ~split)
        positions = x[ids] + images @ h
        sub = System(table=system.table[ids].with_columns(
            pl.Series("positions", positions, dtype=pl.Array(pl.Float64, 3))
        ), box=sub_box)  # fmt: skip
        calculator = self.calculator
        if self.__part is None:
            self.__part = _for_parts(calculator, system.table)
        centers = len(mine)
        if self.__inner > 0.0:
            centers += int(
                np.searchsorted(far[order], self.__inner + self.__skin, "right")
            )
        from mdapy.calculators import MEAM, MIRAP, NEP, StillingerWeber, Tersoff, Torch

        parts = getattr(calculator, "calculators", (calculator,))
        symmetric = any(
            isinstance(p, (MEAM, MIRAP, NEP, StillingerWeber, Tersoff, Torch))
            for p in parts
        )
        full = (
            None
            if _on_gpu(calculator)
            else NeighborList.build(sub, float(calculator.cutoff) + self.__skin)
        )
        self.__kept = SimpleNamespace(
            built=(x.copy(), h.copy(), lo.copy()), pbc=pbc, ids=ids,
            mine=mine, images=images, sub=sub,
            neighbors=None if full is None else _centered(full, centers, symmetric),
            species=np.ascontiguousarray(calculator._species(sub))
            if self.__split is not None else None,
        )  # fmt: skip

    def __fresh(self, system: System) -> None:
        kept, box = self.__kept, system.box
        if kept is not None and np.array_equal(kept.pbc, box.pbc):
            x = system["positions"]
            nearer = _nearer(x, box.matrix, box.origin, kept.built, self.__reach)
            if nearer < self.__skin:
                return
        self.__build(system)

    def __gathered(self, values: np.ndarray, n: int) -> np.ndarray:
        """The values of this process's atoms as an array of all."""
        out = np.zeros((n,) + values.shape[1:], dtype=values.dtype)
        for ids, part in self.comm.allgather((self.__kept.mine, values)):
            out[ids] = part
        return out

    def compute(self, system: System, properties: tuple) -> Any:
        """What calculator.compute gives, of all the atoms, on every
        process."""
        from mdapy.calculators._base import CalculatorResult

        self.__fresh(system)
        kept, comm, n = self.__kept, self.comm, len(system)
        local = len(kept.mine)
        positions = np.ascontiguousarray(
            np.asarray(system["positions"], dtype=float)[kept.ids]
            + kept.images @ system.box.matrix
        )
        if self.__split is not None:

            def forward(values: np.ndarray) -> np.ndarray:
                return self.__gathered(values, n)[kept.ids]

            def reverse(values: np.ndarray) -> np.ndarray:
                every = np.zeros((n,) + values.shape[1:])
                np.add.at(every, kept.ids, values)
                total = np.empty_like(every)
                comm.Allreduce(every, total, op=_sum_of(comm))
                return total[kept.mine]

            part = self.__split(
                (kept.species, positions, np.ascontiguousarray(system.box.matrix)),
                tuple(properties), kept.neighbors, local, forward, reverse,
                np.ascontiguousarray(kept.ids, dtype=np.int64),
            )  # fmt: skip
            energy, forces, virial = part.energy, part.forces, part.virial
            energies, virials = part.atomic_energies, part.atomic_virials
        else:  # whole, the atoms and the ghosts
            calculator = self.__part
            box = Box(system.box.matrix, system.box.origin, kept.sub.box.pbc)
            current = System(
                table=kept.sub.with_columns(positions=positions).table, box=box
            )
            # the list of the build with the atoms where they are now, which
            # MDAPY's potentials take with its skin; on the GPU one of its own
            neighbors = (
                None
                if kept.neighbors is None
                else kept.neighbors._reuse(current, float(calculator.cutoff))
            )
            # MIRAP sums the virial over this process's atoms itself
            owned = None if _on_gpu(calculator) else getattr(
                calculator, "_compute_owned", None
            )  # fmt: skip
            extra = ("atomic_energies", "atomic_virials" if owned is None else "virial")
            wanted = tuple(properties) + tuple(p for p in extra if p not in properties)
            result = (
                calculator.compute(current, wanted, neighbors=neighbors)
                if owned is None
                else owned(current, wanted, local, neighbors)
            )
            _no_entropy_term(result)
            energies = np.asarray(result.atomic_energies, dtype=float)[:local]
            energy, forces = float(energies.sum()), np.asarray(result.forces)[:local]
            virials = None
            if result.atomic_virials is not None:
                virials = np.asarray(result.atomic_virials, dtype=float)[:local]
            virial = virials.sum(axis=0) if owned is None else result.virial
        sums = comm.allreduce(
            np.concatenate([[energy], np.ravel(np.asarray(virial, dtype=float))])
        )
        return CalculatorResult(
            energy=float(sums[0]),
            forces=self.__gathered(np.asarray(forces, dtype=float), n),
            virial=sums[1:].reshape(3, 3) if "virial" in properties else None,
            atomic_energies=self.__gathered(energies, n)
            if "atomic_energies" in properties else None,
            atomic_virials=self.__gathered(virials, n)
            if "atomic_virials" in properties else None,
            volume=system.box.volume,
        )  # fmt: skip


def _no_entropy_term(result: Any) -> None:
    """Refuses an entropy term, which is of the whole cell and has no part of
    each atom that this process could sum."""
    if result.entropy_term is not None:
        raise InvalidParameter(
            "a calculator whose energy is a free energy of hot electrons "
            "(entropy_term) is not split among the processes of MPI"
        )


def _sum_of(comm: Any) -> Any:
    """The sum of mpi4py's MPI, or named for others, as Bricks takes it."""
    mpi = sys.modules.get("mpi4py.MPI")
    return mpi.SUM if mpi is not None and isinstance(comm, mpi.Comm) else "sum"
