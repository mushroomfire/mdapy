# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Connections between the clusters around chosen atoms, such as icosahedra."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy.analysis._bonds import ClusterAnalysis
from mdapy.analysis._voronoi import VoronoiAnalysis, VoronoiResult
from mdapy.core.indices import index_dtype
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList

_KINDS = ("vertex", "edge", "face", "four", "interpenetrating")
_BLOCK = 4_000_000  # pairs of shell atoms compared at a time


@dataclass(frozen=True)
class VoronoiConnectionsResult(Result):
    """The connections between centers, and the clusters they make.

    Attributes
    ----------
    centers : numpy.ndarray
        (N,) bool, whether an atom is a center.
    pairs : numpy.ndarray
        (P, 2) int64, the two centers of each connection, each connection once
        and the smaller index first.
    shifts : numpy.ndarray
        (P, 3) int64 periodic image of the second center.
    shared : numpy.ndarray
        (P,) int64 number of atoms that are in the shells of both centers.
    kind : numpy.ndarray
        (P,) int8 kind of each connection, an index into ``kinds``.
    cluster : numpy.ndarray
        (N,) int64 cluster of each center, numbered from 0 by decreasing size;
        -1 for the other atoms.
    sizes : numpy.ndarray
        (clusters,) int64 number of centers of each cluster.
    spanning : numpy.ndarray
        (clusters,) bool, whether the cluster joins another periodic image of
        itself, spanning the box.
    members : numpy.ndarray
        (N,) bool, whether an atom is a center or in the shell of one.
    kinds : tuple of str
        The names of the kinds: vertex, edge, face, four, interpenetrating.
    """

    centers: np.ndarray
    pairs: np.ndarray
    shifts: np.ndarray
    shared: np.ndarray
    kind: np.ndarray
    cluster: np.ndarray
    sizes: np.ndarray
    spanning: np.ndarray
    members: np.ndarray
    kinds: tuple[str, ...] = _KINDS

    @property
    def counts(self) -> dict[str, int]:
        """The number of connections of each kind, each counted once."""
        found = np.bincount(self.kind, minlength=len(self.kinds))
        return dict(zip(self.kinds, found.tolist()))

    def columns(self) -> dict[str, np.ndarray]:
        return {"cluster": self.cluster}


class VoronoiConnections:
    """Connections between atoms with a chosen Voronoi index, by the atoms
    their shells share, and the clusters they make. The shell of an atom is
    the atoms across the faces of its Voronoi cell that count.

    Parameters
    ----------
    index : sequence of int32, optional
        The Voronoi index of the centers: the number of faces with 3, 4, 5,
        ... edges; the numbers left out are zero. Default (0, 0, 12, 0), the
        icosahedron.
    network : sequence of str, optional
        The kinds of connections that join centers into clusters, from
        ``"vertex"``, ``"edge"``, ``"face"`` (1, 2 or 3 atoms shared),
        ``"four"`` (4 or more) and ``"interpenetrating"`` (each center in the
        shell of the other). Default all of them.
    face_threshold : float64, optional
        Faces of this area or less, in Å², do not count. Default 0.
    relative_face_threshold : float64, optional
        Faces of this fraction of the surface of their cell or less do not
        count, from 0 to below 1. Default 0.
    edge_threshold : float64, optional
        Edges shorter than this, in Å, do not count; faces with fewer than
        three edges that count do not count. Default 0.
    """

    def __init__(
        self,
        index: Sequence[int] = (0, 0, 12, 0),
        *,
        network: Sequence[str] = _KINDS,
        face_threshold: float = 0.0,
        relative_face_threshold: float = 0.0,
        edge_threshold: float = 0.0,
    ):
        self.index = tuple(int(n) for n in index)
        if any(n < 0 for n in self.index) or not any(self.index):
            raise InvalidParameter(
                f"index must be numbers of faces, not all zero, not {index!r}"
            )
        self.network = (network,) if isinstance(network, str) else tuple(network)
        if not self.network or not set(self.network) <= set(_KINDS):
            raise InvalidParameter(
                f"network must name kinds of connections from {_KINDS}, not {network!r}"
            )
        self.__voronoi = VoronoiAnalysis(
            face_threshold=face_threshold,
            relative_face_threshold=relative_face_threshold,
            edge_threshold=edge_threshold,
            faces=True,
        )
        self.face_threshold = self.__voronoi.face_threshold
        self.relative_face_threshold = self.__voronoi.relative_face_threshold
        self.edge_threshold = self.__voronoi.edge_threshold

    def compute(
        self,
        system: System,
        *,
        centers: np.ndarray | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> VoronoiConnectionsResult:
        """The connections of a system.

        Parameters
        ----------
        system : System
            The atoms, no two at the same position.
        centers : numpy.ndarray, optional
            (N,) bool, the centers, instead of the atoms with the index.

        Returns
        -------
        VoronoiConnectionsResult
            The connections and the clusters.
        """
        n = len(system)
        if centers is not None:
            centers = np.array(centers)
            if centers.shape != (n,) or centers.dtype != bool:
                raise InvalidParameter(
                    f"centers must be a boolean mask of the {n} atoms"
                )
        cells = self.__voronoi.compute(system, progress=progress, cancel=cancel)
        if centers is None:
            found = cells.index(len(self.index) + 2)
            centers = (found == self.index).all(axis=1)
            centers &= cells.coordination == sum(self.index)
        members = centers.copy()
        owner = np.repeat(np.arange(n), np.diff(cells.offsets))
        members[cells.j[centers[owner] & (cells.j >= 0)]] = True

        pairs, shifts, shared, near = _connections(centers, owner, cells)
        kind = np.where(near, 4, np.minimum(shared, 4) - 1).astype(np.int8)
        joined = np.isin(kind, [_KINDS.index(name) for name in self.network])
        atoms = np.flatnonzero(centers)
        some, sizes, spanning = _clusters(
            system.filter(centers),
            np.searchsorted(atoms, pairs[joined]),
            shifts[joined],
        )
        cluster = np.full(n, -1, dtype=np.int64)
        cluster[atoms] = some
        return VoronoiConnectionsResult(
            centers=centers,
            pairs=pairs,
            shifts=shifts,
            shared=shared,
            kind=kind,
            cluster=cluster,
            sizes=sizes,
            spanning=spanning,
            members=members,
        )

    def __repr__(self) -> str:
        return (
            f"VoronoiConnections({self.index!r}, network={self.network!r}, "
            f"face_threshold={self.face_threshold!r}, "
            f"relative_face_threshold={self.relative_face_threshold!r}, "
            f"edge_threshold={self.edge_threshold!r})"
        )


def _connections(
    centers: np.ndarray, owner: np.ndarray, cells: VoronoiResult
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every pair of centers that share atoms or are in each other's shell,
    once: the pairs, the image of the second center, the number of atoms
    shared and whether the two are in each other's shell."""
    atoms = np.flatnonzero(centers)
    m = len(atoms)
    number = np.cumsum(centers) - 1  # of each center among the centers
    face = np.flatnonzero(centers[owner] & (cells.j >= 0))
    c, j = number[owner[face]], cells.j[face].astype(np.int64)
    shift = cells.shifts[face].astype(np.int64)

    # a pair and the image of its second center as one integer
    reach = 2 * int(np.abs(shift).max(initial=0))
    width = 2 * reach + 1
    zero = reach * (width * width + width + 1)

    def key(a, b, s):
        image = (s[:, 0] * width + s[:, 1]) * width + s[:, 2] + zero
        return (a * m + b) * width**3 + image

    # the shells by the atom they hold: atom j is in those of
    # holder[start[j]:start[j + 1]]
    order = np.argsort(j, kind="stable")
    holder, held = c[order], shift[order]
    start = np.searchsorted(j[order], np.arange(len(centers) + 1))
    many = np.diff(start)[j]

    # a pair with the smaller center first, or the one of the two images of a
    # center itself that comes later: each connection once; whole shells at a
    # time, so that no pair is split between two blocks
    load = np.cumsum(np.bincount(c, weights=many, minlength=m)).astype(np.int64)
    group = (load // _BLOCK)[c]
    edges = np.searchsorted(group, np.arange(group.max(initial=0) + 2))
    found, counts = [], []
    for first, last in zip(edges[:-1], edges[1:]):
        block = np.arange(first, last)
        one = np.repeat(block, many[block])
        past = np.cumsum(many[block]) - many[block]
        other = np.arange(len(one)) + np.repeat(start[j[block]] - past, many[block])
        keep = holder[other] >= c[one]
        one, other = one[keep], other[keep]
        k = key(c[one], holder[other], shift[one] - held[other])
        k = k[(holder[other] > c[one]) | (k % width**3 > zero)]
        k, count = np.unique(k, return_counts=True)
        found.append(k)
        counts.append(count)

    # in each other's shell: a face between them that counts from either side
    both = centers[j]
    a, b, s = c[both], number[j[both]], shift[both]
    swap = a > b
    a, b, s = np.where(swap, b, a), np.where(swap, a, b), np.where(swap[:, None], -s, s)
    touching = key(a, b, s)
    touching = np.unique(touching[(b > a) | (touching % width**3 > zero)])

    k = np.concatenate([*found, touching])
    weight = np.concatenate([*counts, np.zeros(len(touching), dtype=np.int64)])
    k, inverse = np.unique(k, return_inverse=True)
    shared = np.bincount(inverse, weights=weight, minlength=len(k)).astype(np.int64)
    pair, image = np.divmod(k, width**3)
    pairs = np.stack(np.divmod(pair, max(m, 1)), axis=1)
    image = np.stack([image // width**2, image // width % width, image % width], axis=1)
    near = np.isin(k, touching, assume_unique=True)
    return atoms[pairs], image - reach, shared, near


def _clusters(
    system: System, pairs: np.ndarray, shifts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The clusters of the atoms of a system joined by given pairs: of each
    atom, their sizes and whether they span the box."""
    # each pair from both of its atoms, as a neighbor list holds them
    i = np.concatenate([pairs[:, 0], pairs[:, 1]])
    j = np.concatenate([pairs[:, 1], pairs[:, 0]])
    images = np.concatenate([shifts, -shifts])
    order = np.argsort(i, kind="stable")
    offsets = np.searchsorted(i[order], np.arange(len(system) + 1))
    x = system["positions"]
    apart = x[j[order]] - x[i[order]] + images[order] @ system.box.matrix
    distances = np.linalg.norm(apart, axis=1)
    cutoff = 1.0 + float(distances.max(initial=0.0))
    bonds = NeighborList(
        system,
        cutoff,
        offsets.astype(np.int64),
        j[order].astype(index_dtype),
        images[order].astype(np.int8),
        distances,
    )
    result = ClusterAnalysis(cutoff).compute(system, neighbors=bonds)
    return result.cluster, result.sizes, result.spanning
