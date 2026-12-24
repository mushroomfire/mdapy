# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Many systems one after another, such as the frames of a training set, as
the arrays of the compiled kernels that compute them a frame on a thread."""

from collections.abc import Iterable, Iterator, Sequence

import numpy as np

from mdapy.core.system import System
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter, MissingProperty


class Frames:
    """The atoms of systems one after another and the box of each.

    Parameters
    ----------
    systems : sequence of System
        The frames.
    """

    def __init__(self, systems: Sequence[System]):
        has_elements = all("element" in s.table.columns for s in systems)
        self.__set(
            [len(s) for s in systems],
            [s.table["positions"].to_numpy() for s in systems],
            [s.box.matrix for s in systems],
            [s.box.origin for s in systems],
            [s.box.pbc for s in systems],
            [s.table["element"].to_physical().to_numpy() for s in systems]
            if has_elements
            else None,
        )

    def __set(
        self,
        sizes: Sequence[int],
        positions: Sequence[np.ndarray],
        matrices: Sequence[np.ndarray],
        origins: Sequence[np.ndarray],
        pbc: Sequence[np.ndarray],
        numbers: Sequence[np.ndarray] | None,
    ) -> None:
        self.count = len(sizes)
        #: (count + 1,) the first atom of each frame, and the number of atoms
        self.starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.positions = np.ascontiguousarray(
            np.concatenate([*positions, np.zeros((0, 3))]), dtype=np.float64
        )
        self.matrices = np.array(matrices, dtype=np.float64).reshape(-1, 3, 3)
        self.origins = np.array(origins, dtype=np.float64).reshape(-1, 3)
        self.pbc = np.array(pbc, dtype=bool).reshape(-1, 3)
        #: the atomic number of each atom, None when a frame has no elements
        self.numbers = None
        if numbers is not None:
            self.numbers = np.concatenate(
                [*numbers, np.zeros(0, dtype=np.uint8)]
            ).astype(np.int64)

    @classmethod
    def from_arrays(cls, *arrays: Sequence) -> "Frames":
        """Frames from the number of atoms, positions, matrix, origin, pbc and
        atomic numbers of each."""
        frames = cls.__new__(cls)
        frames.__set(*arrays)
        return frames

    def take(self, chosen: np.ndarray) -> "Frames":
        """Some of the frames, in the order given."""
        sizes = np.diff(self.starts)[chosen]
        atoms = self.atoms_of(chosen)
        return self.from_arrays(
            sizes,
            [self.positions[atoms]],
            self.matrices[chosen],
            self.origins[chosen],
            self.pbc[chosen],
            None if self.numbers is None else [self.numbers[atoms]],
        )

    def atoms_of(self, chosen: np.ndarray) -> np.ndarray:
        """The atoms of some frames, frame after frame."""
        sizes = np.diff(self.starts)[chosen]
        ends = np.cumsum(sizes)
        shift = self.starts[:-1][chosen] - (ends - sizes)
        return np.arange(ends[-1] if len(ends) else 0) + np.repeat(shift, sizes)

    def arrays(self) -> tuple[np.ndarray, ...]:
        """starts, positions, matrices, origins and pbc, for a kernel."""
        return self.starts, self.positions, self.matrices, self.origins, self.pbc

    def species(self, elements: Sequence[str], name: str) -> np.ndarray:
        """The index in elements of the element of each atom, as int32."""
        if self.numbers is None:
            raise MissingProperty(f"{name} needs the element column")
        lookup = np.full(len(SYMBOLS), -1, dtype=np.int32)
        for index, element in enumerate(elements):
            lookup[SYMBOLS.index(element)] = index
        indices = lookup[self.numbers]
        if (indices < 0).any():
            missing = sorted({SYMBOLS[z] for z in self.numbers[indices < 0]})
            raise InvalidParameter(
                f"the potential has no parameters for {missing}; it has {list(elements)}"
            )
        return indices


def batches(systems: Iterable[System], size: int = 10000) -> Iterator[list[System]]:
    """The systems in lists of up to size, read once, such as the frames of
    a trajectory read as they are needed."""
    batch = []
    for system in systems:
        batch.append(system)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
