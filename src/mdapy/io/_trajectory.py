# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Trajectories: the frames of files, read when they are used."""

import glob
import operator
import os
import re
import weakref
from collections.abc import Callable, Iterator, Sequence
from typing import Any, overload

import numpy as np

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter, UnsupportedFormat
from mdapy.io._files import Source
from mdapy.io._registry import Format, FramePosition, _format


def _close_all(sources: dict) -> None:
    for source in sources.values():
        source.close()
    sources.clear()


class _Frames:
    """Frame positions of files, found as far as needed: the file of each
    frame and its position there. At most two files are open at a time,
    that being scanned and that last read."""

    def __init__(self, name: str, paths: list[str], found: list[Format]):
        self.name = name
        self.paths = paths
        self.formats = found  # of each file
        self.__open: dict[int, Source] = {}
        self.__scanning = 0
        # The files are released when no trajectory uses them any more.
        self.close = weakref.finalize(self, _close_all, self.__open)
        self.source(0)  # a file that cannot be opened fails at once
        self.positions: list[tuple[int, FramePosition]] = []
        self._scanner: Iterator[tuple[int, FramePosition]] | None = self.__scan()

    def source(self, file: int) -> Source:
        """The open file of this index, opened if need be."""
        if file not in self.__open:
            self.__open[file] = Source(self.paths[file])
        for other in [k for k in self.__open if k not in (file, self.__scanning)]:
            self.__open.pop(other).close()
        return self.__open[file]

    def __scan(self) -> Iterator[tuple[int, FramePosition]]:
        for file in range(len(self.paths)):
            self.__scanning = file
            scan = self.formats[file].scan
            if scan is None:
                yield file, (0, 0)
            else:
                for position in scan(self.source(file)):
                    yield file, position

    def known(self, count: int) -> bool:
        """Whether at least count frames exist; scans as far as needed."""
        while len(self.positions) < count and self._scanner is not None:
            position = next(self._scanner, None)
            if position is None:
                self._scanner = None
            else:
                self.positions.append(position)
        return len(self.positions) >= count

    def total(self) -> int:
        while self.known(len(self.positions) + 1):
            pass
        return len(self.positions)


class Mapped(Sequence[System]):
    """Frames through a function, each computed when it is used, as
    ``Trajectory.map`` gives them."""

    def __init__(self, frames: Sequence[System], function: Callable[[System], System]):
        self.__frames = frames
        self.__function = function

    def __len__(self) -> int:
        return len(self.__frames)

    @overload
    def __getitem__(self, index: int) -> System: ...

    @overload
    def __getitem__(self, index: slice) -> "Mapped": ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return Mapped(self.__frames[index], self.__function)
        return self.__function(self.__frames[index])

    def __iter__(self) -> Iterator[System]:
        for frame in self.__frames:
            yield self.__function(frame)

    def map(self, function: Callable[[System], System]) -> "Mapped":
        """These frames through one more function, as ``Trajectory.map``."""
        first = self.__function
        return Mapped(self.__frames, lambda frame: function(first(frame)))

    def __repr__(self) -> str:
        return f"Mapped({self.__frames!r}, {getattr(self.__function, '__name__', self.__function)!r})"


class Trajectory(Sequence[System]):
    """The frames of a file, read when they are used.

    Create it with ``mdapy.io.read_trajectory``. Indexing with an integer
    reads one frame; indexing with a slice gives a trajectory of the selected
    frames; iterating reads the frames one after the other. The file stays
    open until ``close`` is called, the trajectory is used as a context
    manager, or no trajectory of the file is used any more.
    """

    def __init__(
        self,
        frames: _Frames,
        options: dict[str, Any],
        indices: range | None,
        topology: System | None = None,
    ):
        self._frames = frames
        self.__options = options
        self.__indices = indices  # None: every frame of the files
        self.__topology = topology

    @property
    def path(self) -> str:
        """Name of the file, or the pattern or first file of several."""
        return self._frames.name

    @property
    def format(self) -> str:
        """Format of the file, or of the first of several."""
        return self._frames.formats[0].name

    def __len__(self) -> int:
        if self.__indices is not None:
            return len(self.__indices)
        return self._frames.total()

    @overload
    def __getitem__(self, index: int) -> System: ...

    @overload
    def __getitem__(self, index: slice) -> "Trajectory": ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            if self.__indices is None:
                selected = range(self._frames.total())[index]
            else:
                selected = self.__indices[index]
            return Trajectory(self._frames, self.__options, selected, self.__topology)
        return self.__read(self.__frame(index))

    def __frame(self, index: int) -> int:
        """The frame of the files at this index of the trajectory."""
        index = operator.index(index)
        if self.__indices is not None:
            return self.__indices[index]  # raises IndexError
        if index >= 0:
            if not self._frames.known(index + 1):
                raise IndexError(f"frame {index} is out of range")
            return index
        frame = self._frames.total() + index
        if frame < 0:
            raise IndexError(f"frame {index} is out of range")
        return frame

    def file_of(self, index: int) -> str:
        """The file that holds a frame, without reading the frame.

        Parameters
        ----------
        index : int32
            The index of the frame; negative ones count from the end.

        Returns
        -------
        str
            The path of the file.

        Raises
        ------
        IndexError
            If there is no such frame.
        """
        frame = self.__frame(index)
        self._frames.known(frame + 1)
        return self._frames.paths[self._frames.positions[frame][0]]

    def __iter__(self) -> Iterator[System]:
        if self.__indices is not None:
            for frame in self.__indices:
                yield self.__read(frame)
            return
        frame = 0
        while self._frames.known(frame + 1):
            yield self.__read(frame)
            frame += 1

    def __read(self, frame: int) -> System:
        file, position = self._frames.positions[frame]
        source = self._frames.source(file)
        found = self._frames.formats[file]
        system = found.read(source, position, **self.__options)
        if self.__topology is not None:
            system = _with_topology(
                system, self.__topology, source.name, found.name in _RECORD_PERIODICITY
            )
        return system

    def map(self, function: Callable[[System], System]) -> Mapped:
        """The frames through a function, each computed when it is used.

        Parameters
        ----------
        function : callable
            A function of a frame that gives a system, such as a pipeline of
            analyses that adds their columns.

        Returns
        -------
        Mapped
            A sequence of the frames through the function, with ``len``,
            indexing, slices (themselves mapped) and iteration, which reads
            the frames one after the other; ``map`` adds another function.
            Analyses of trajectories and ``mdapy.transform.remove_drift``
            or ``mdapy.transform.smooth_trajectory`` take it as they take
            the trajectory.
        """
        return Mapped(self, function)

    def close(self) -> None:
        """Releases the files, also for the slices of this trajectory."""
        self._frames.close()

    def __enter__(self) -> "Trajectory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        count = (
            str(len(self.__indices))
            if self.__indices is not None
            else str(len(self._frames.positions))
            + ("" if self._frames._scanner is None else "+")
        )
        return f"Trajectory({self.path!r}, format={self.format!r}, frames={count})"


def _natural(name: str) -> list:
    """Sorts names by the numbers in them: dump.2 before dump.10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def _paths(path: Any) -> tuple[str, list[str]]:
    """The name and the files of a file, a pattern or a list of files."""
    if isinstance(path, (str, os.PathLike)):
        name = os.fspath(path)
        if "*" not in name:
            return name, [name]
        files = sorted(glob.glob(name), key=_natural)
        if not files:
            raise FileNotFoundError(f"no file matches {name}")
        return name, files
    files = [os.fspath(p) for p in path]
    if not files:
        raise InvalidParameter("give at least one file")
    return files[0], files


def _formats(paths: list[str], format: str | None) -> list[Format]:
    """The format of each file: the one given or that of its name, or the first
    file's when a name tells nothing."""
    first = _format(paths[0], format, "read")
    found = [first]
    for path in paths[1:]:
        try:
            found.append(first if format is not None else _format(path, None, "read"))
        except UnsupportedFormat:
            found.append(first)
    return found


#: Formats whose frames tell along which directions the box is periodic; the
#: others, such as POSCAR, are periodic by convention.
_RECORD_PERIODICITY = frozenset({"lammps-dump", "lammps-binary", "extxyz", "mdapy"})


#: Columns and information of one configuration, which the frames of a
#: trajectory do not take from their topology.
_OF_ONE_FRAME = frozenset(
    {
        *("velocities", "forces", "image", "displacement", "displacement_magnitude"),
        *("atomic_energies", "atomic_virials", "born_charges"),
        *("magmoms", "mforces", "sphere_moment"),
        *("hirshfeld_charge", "hirshfeld_moment"),
        *("bader_charge", "bader_volume", "bader_moment"),
        *("lowdin_electrons", "lowdin_moment"),
        # the columns of a dump that keep their names
        *(f"{k}{end}" for k in "xyz" for end in ("", "s", "u", "su")),
        *(f"{of}{k}" for of in "ivf" for k in "xyz"),
    }
)
_INFO_OF_ONE_FRAME = frozenset(
    {
        *("timestep", "time", "converged"),
        *("energy", "free_energy", "virial", "stress", "entropy_term"),
        *("dft", "rescue", "hessian", "hessian_projected", "moment_response"),
        *("fermi", "fermi_levels", "magnetization", "absolute_magnetization"),
        *("constraint_energy", "hubbard_energy", "exchange_energy", "dipole"),
    }
)


def _with_topology(
    frame: System, topology: System, name: str, periodic_frame: bool = True
) -> System:
    """The frame in the order of the atoms of the topology, with their
    topology and the columns the frame lacks, but for those of one
    configuration; atoms missing from the frame are left out, their topology
    terms with them."""
    n, has = len(topology), "id" in topology.table.columns
    if has and "id" in frame.table.columns:
        known, ids = np.asarray(topology["id"]), np.asarray(frame["id"])
        if len(np.unique(known)) != n:
            raise InvalidParameter("the atoms of the topology repeat ids")
        if len(np.unique(ids)) != len(ids):
            raise InvalidParameter(f"the atoms of a frame of {name} repeat ids")
        order = np.argsort(ids, kind="stable")
        at = np.minimum(np.searchsorted(ids[order], known), len(ids) - 1)
        found = ids[order][at] == known if len(ids) else np.zeros(n, dtype=bool)
        if found.sum() < len(ids):
            extra = np.setdiff1d(ids, known)
            raise InvalidParameter(
                f"a frame of {name} has {len(extra)} atoms not in the topology, "
                f"such as id {extra[0]}"
            )
        rows, kept = order[at[found]], np.flatnonzero(found)
    elif len(frame) != n:
        raise InvalidParameter(
            f"a frame of {name} has {len(frame)} atoms and the topology {n}: "
            "without ids they must be the same"
        )
    elif "id" in frame.table.columns:
        raise InvalidParameter(
            "the atoms of the frames have ids and those of the topology not"
        )
    elif has and not np.array_equal(np.asarray(topology["id"]), np.arange(1, n + 1)):
        raise InvalidParameter(
            f"the frames of {name} have no ids, and those of the topology are "
            "not 1 to N in order"
        )
    else:
        rows = kept = np.arange(n)
    system = topology if len(kept) == n else topology.gather(kept)
    columns = frame.table[rows].drop("id", strict=False)
    system = system.drop(*(c for c in system.table.columns if c in _OF_ONE_FRAME))
    info = {k: v for k, v in topology.info.items() if k not in _INFO_OF_ONE_FRAME}
    # a LAMMPS data file cannot tell its boundaries: a dump can
    pbc = frame.box.pbc if periodic_frame else topology.box.pbc
    box = Box(frame.box.matrix, frame.box.origin, pbc)
    return (
        system.with_columns(*columns.get_columns())
        .with_box(box)
        .with_info({**info, **frame.info})
    )


def read_trajectory(
    path: str | os.PathLike | Sequence[str | os.PathLike],
    format: str | None = None,
    *,
    topology: System | None = None,
    **options,
) -> Trajectory:
    """Opens the frames of files without reading them.

    Parameters
    ----------
    path : str, os.PathLike or sequence of them
        The file; a pattern with ``*``, such as ``"dump.*.lammpstrj"``,
        for the files it matches in the order of the numbers in their
        names; or files in order. The frames of each file follow those of
        the file before.
    format : str, optional
        Format name for every file; by default that of the name of each file,
        with ``detect_format``, or of the first file when a name tells
        nothing.
    topology : System, optional
        A system, such as one read from a LAMMPS data file, whose atoms the
        frames move: each frame gets its atoms, matched by id, in their
        order, with their topology and the columns the frame lacks, such as
        charges, molecules and masses, but not what belongs to one
        configuration, such as velocities, forces, moments, the energy or
        the time. The box is that of the frame, periodic
        as the frame says in a LAMMPS dump, an extended XYZ or an MDAPY file,
        and as the system in the other formats, which do not tell it. Atoms
        missing from a frame are left out with their bonds, angles and so on.
    **options
        Options of the format, used for every frame.

    Returns
    -------
    Trajectory
        The frames. Frames are found as far as they are used, so iterating
        over a long file starts at once.

    Raises
    ------
    UnsupportedFormat
        If the format is unknown or cannot be read.
    FileNotFoundError
        If no file matches a pattern.
    InvalidParameter
        For an empty list of files; on reading a frame with a topology, if
        it has atoms not in the topology, if ids repeat, or if without ids
        the numbers of atoms differ.
    """
    name, paths = _paths(path)
    return Trajectory(
        _Frames(name, paths, _formats(paths, format)), options, None, topology
    )
