# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Many frames at once of a MIRAP model on the GPU, by the session of its
training."""

from collections.abc import Iterator, Sequence
from contextlib import closing
from typing import Any

import numpy as np

from mdapy._core import training as _native
from mdapy.calculators import MIRAP
from mdapy.core._frames import Frames
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.mlip import _trainer
from mdapy.mlip._ahead import made_ahead
from mdapy.mlip._mirap_data import FrameSet

# the atoms of a batch, but for its last frame
_ATOMS = 4096
# the atoms of the largest frame of a batch: the potential alone is faster with more
_LARGEST = 512

_Found = tuple[float, np.ndarray, np.ndarray]


class ModelSession:
    """The session of a model for the elements that some frames have.

    Raises
    ------
    InvalidParameter
        If there is no training part, or no session computes the model.
    MemoryError
        If the GPU has too little memory.
    """

    def __init__(self, calculator: MIRAP, packed: Frames):
        present = np.unique(packed.species(calculator.elements, "MIRAP"))
        model = _native.session_model(calculator._file_model, present.tolist())
        if model is None:
            raise InvalidParameter(
                "MDAPY trains no models of this kind, such as those of several message "
                "layers or with cutoffs by element, and computes no batches or grades "
                "of them; the program mirap has grades: mirap extrapolation"
            )
        self.architecture, numbers = model
        self.parameters = numbers[0]
        self.packed = packed
        self.elements = [calculator.elements[k] for k in present]
        self.single = calculator.precision == "mixed"
        try:
            self.session = _trainer.module().mirap_session(
                self.architecture, self.single
            )
        except ValueError as error:  # a readout too large
            raise InvalidParameter(str(error)) from None
        self.session.set_model(*numbers)

    def batches(
        self, lists: Sequence[np.ndarray]
    ) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
        """Loads the frames of each list, and gives them in the order of the
        batch, with its arrays."""
        cutoffs = self.architecture["rc_radial"], self.architecture["rc_angular"]

        def make(k: int) -> tuple[np.ndarray, dict[str, Any], Any]:
            part = FrameSet.unlabeled(self.packed.take(lists[k]))
            part.find_neighbors(self.elements, *cutoffs, self.single)
            chosen, batch = part.batch(np.arange(part.count))
            prepared = self.session.prepare(batch, [1.0, 1.0, 1.0])
            return lists[k][chosen], batch, prepared

        with closing(made_ahead(make, len(lists))) as batches:
            for chosen, batch, prepared in batches:
                self.session.load(prepared)
                yield chosen, batch


def mirap_results(frames: Sequence[System], calculator: MIRAP) -> list[_Found | None]:
    """The energy, forces and virial of each frame, in the precision of the
    calculator; None for a frame to be computed alone: without atoms, a large one,
    and every frame on the processor or of a model that no session computes."""
    found: list[_Found | None] = [None] * len(frames)
    sizes = np.array([len(frame) for frame in frames])
    order = np.flatnonzero((sizes > 0) & (sizes <= _LARGEST))
    if calculator.device != "cuda" or len(order) < 2:
        return found
    packed = Frames([frames[k] for k in order])
    packed.species(calculator.elements, "MIRAP")  # its errors are those of the model
    try:
        model = ModelSession(calculator, packed)
    except (InvalidParameter, MemoryError):
        return found
    ends = np.cumsum(sizes[order])
    lists = np.split(
        np.arange(len(order)), np.flatnonzero(np.diff((ends - 1) // _ATOMS)) + 1
    )
    try:
        with closing(model.batches(lists)) as batches:
            for chosen, batch in batches:
                model.session.evaluate()
                _, energies, forces, virials, _ = model.session.outcome()
                forces, starts = forces.reshape(-1, 3), batch["frames"]
                for k, of in enumerate(order[chosen]):
                    found[of] = (
                        float(energies[k]),
                        forces[starts[k] : starts[k + 1]],
                        virials[9 * k : 9 * k + 9].reshape(3, 3),
                    )
    except MemoryError:  # the frames left need less of it alone
        pass
    return found
