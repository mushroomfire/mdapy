# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Periodic copies and images of a system."""

from collections.abc import Sequence

import numpy as np
import polars as pl

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.topology import KINDS, Topology
from mdapy.errors import InvalidParameter, MissingProperty

# Global values that describe the whole of the original system.
_EXTENSIVE_INFO = ("energy", "virial", "entropy_term")


def _counts(repeat: int | Sequence[int], box: Box) -> np.ndarray:
    counts = np.asarray(repeat)
    if counts.ndim == 0:
        counts = np.repeat(counts, 3)
    if counts.shape != (3,) or counts.dtype.kind not in "iu":
        raise InvalidParameter(
            f"repeat must be an integer or 3 integers, not {repeat!r}"
        )
    counts = counts.astype(np.int64)
    if counts.min() < 1:
        raise InvalidParameter(f"repeat must be at least 1, not {repeat!r}")
    if np.any((counts > 1) & ~box.pbc):
        raise InvalidParameter(
            "a system is repeated only along periodic directions, "
            f"but repeat is {counts.tolist()} with pbc {box.pbc.tolist()}"
        )
    return counts


def _repeat_topology(
    topology: Topology,
    n: int,
    counts: np.ndarray,
    cells: np.ndarray,
    shifts: dict | None,
) -> Topology:
    """The terms of every copy. Without shifts, the atoms of a term stay in
    its copy; with them, the shifts of the cells of the atoms of each term
    from its first, those of the nearest images, take each to its copy."""
    copies = len(cells)
    tables = {}
    for kind, df in topology.tables().items():
        atoms = df["atoms"].to_numpy().reshape(len(df), KINDS[kind])
        if shifts is None:
            index = np.arange(copies)[:, None, None]
        else:
            # the cell of each atom of each term in each copy, wrapped into
            # the copies: (copies, terms, atoms of a term)
            cell = (cells[:, None, None, :] - shifts[kind][None]) % counts
            index = cell[..., 0] + counts[0] * (cell[..., 1] + counts[1] * cell[..., 2])
        shifted = atoms[None, :, :] + n * index
        tables[kind] = pl.concat([df] * copies).with_columns(
            pl.Series(
                "atoms",
                shifted.reshape(-1, KINDS[kind]),
                dtype=pl.Array(pl.Int64, KINDS[kind]),
            )
        )
    return Topology(**tables)


# how much longer in Å a bond may be by the image flags than by the nearest image
_LONGER = 1e-6


def _flags_join(topology: Topology, unwrapped: np.ndarray, box: Box) -> bool:
    """Whether the unwrapped positions join the molecules: every bond is as
    short between them as between the nearest images. Not where the flags do
    not follow the bonds, such as flags of zero with bonds across a boundary,
    nor in a chain without ends."""
    bonds = topology.tables().get("bonds")
    if bonds is None:
        return True
    atoms = bonds["atoms"].to_numpy().reshape(len(bonds), 2)
    apart = unwrapped[atoms[:, 1]] - unwrapped[atoms[:, 0]]
    nearest = np.linalg.norm(box.minimum_image(apart), axis=1)
    return bool((np.linalg.norm(apart, axis=1) <= nearest + _LONGER).all())


def replicate(system: System, repeat: int | Sequence[int]) -> System:
    """Copies of the system side by side along the lattice vectors.

    Parameters
    ----------
    system : System
        The system to copy.
    repeat : int32 or sequence of 3 int32
        Number of copies along a, b and c, at least 1; more than 1 only along
        periodic directions.

    Returns
    -------
    System
        The copies, one after another with the copy along a changing fastest,
        in a box with the lattice vectors multiplied by ``repeat``. Ids and
        molecules (those above 0) of each copy are offset by the largest of
        the original. With an ``image`` column, each atom is placed by its
        unwrapped position and its image flags are those of the new box, and
        topology terms are copied within each copy. Without one, or where the
        flags make a bond longer than its nearest image, as in a chain without
        ends, an atom of a term across a periodic boundary is joined to the
        nearest image of its first atom in the next copy.
        ``energy`` and ``virial`` are left out of the info.

    Raises
    ------
    InvalidParameter
        If ``repeat`` is not 1 or 3 positive integers, or is above 1 along a
        non-periodic direction.
    """
    box = system.box
    counts = _counts(repeat, box)
    copies = int(np.prod(counts))
    n = len(system)
    new_box = Box(box.matrix * counts[:, None], origin=box.origin, pbc=box.pbc)
    # copy k is (i, j, l) with k = i + na (j + nb l), as LAMMPS numbers atoms
    l_, j_, i_ = np.meshgrid(*(np.arange(c) for c in counts[::-1]), indexing="ij")
    cells = np.stack([i_.ravel(), j_.ravel(), l_.ravel()], axis=1)
    rows = np.tile(np.arange(n), copies)
    copy = np.repeat(np.arange(copies), n)
    table = system.table[rows]
    positions = system["positions"][rows] + (cells @ box.matrix)[copy]
    columns = {}
    unwrapped = system["positions"]
    imaged = "image" in table.columns
    if imaged:
        image = system.table["image"].to_numpy().astype(np.int64)
        unwrapped = unwrapped + image @ box.matrix
        positions, flags = new_box.wrap(unwrapped[rows] + (cells @ box.matrix)[copy])
        columns["image"] = flags.astype(np.int32)
    columns["positions"] = positions
    if n:
        for name in ("id", "molecule"):
            if name in table.columns:
                values = table[name].to_numpy()
                largest = int(system.table[name].max())
                shifted = values + copy * largest
                columns[name] = (
                    shifted if name == "id" else np.where(values > 0, shifted, values)
                )
    info = {k: v for k, v in system.info.items() if k not in _EXTENSIVE_INFO}
    topology = system.topology
    if topology is not None:
        shifts = None
        if not imaged or not _flags_join(topology, unwrapped, box):
            # the atoms of a term across a boundary, the nearest images of the
            # first: their partners lie in the next copies
            shifts = {}
            for kind, df in topology.tables().items():
                atoms = df["atoms"].to_numpy().reshape(len(df), KINDS[kind])
                delta = unwrapped[atoms] - unwrapped[atoms[:, :1]]
                # not the rounded fractional coordinates, which are another
                # image in a tilted box
                nearest = box.minimum_image(delta.reshape(-1, 3)).reshape(delta.shape)
                step = np.round((delta - nearest) @ box.inverse)
                shifts[kind] = step.astype(np.int64)
        topology = _repeat_topology(topology, n, counts, cells, shifts)
    copied = System(table=table, box=new_box, info=info, topology=topology)
    return copied.with_columns(**columns)


def wrap(system: System) -> System:
    """The atoms moved into the box along the periodic directions.

    Parameters
    ----------
    system : System
        The atoms.

    Returns
    -------
    System
        The same system with fractional coordinates in [0, 1) along periodic
        directions. An ``image`` column is updated so that the unwrapped
        positions do not change.
    """
    positions, moved = system.box.wrap(system["positions"])
    columns = {"positions": positions}
    if "image" in system.table.columns:
        image = system.table["image"].to_numpy().astype(np.int64) + moved
        columns["image"] = image.astype(np.int32)
    return system.with_columns(**columns)


def unwrap(system: System) -> System:
    """The atoms at their unwrapped positions.

    Parameters
    ----------
    system : System
        The atoms, with an ``image`` column.

    Returns
    -------
    System
        The same system with positions plus image flags times the lattice
        vectors, and the image flags set to zero.

    Raises
    ------
    MissingProperty
        If the system has no ``image`` column.
    """
    if "image" not in system.table.columns:
        raise MissingProperty("unwrapping needs the image column")
    image = system.table["image"].to_numpy().astype(np.int64)
    return system.with_columns(
        positions=system["positions"] + image @ system.box.matrix,
        image=np.zeros_like(image, dtype=np.int32),
    )
