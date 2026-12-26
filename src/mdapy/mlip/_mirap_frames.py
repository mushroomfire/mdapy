# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Many frames at once of a MIRAP model on the GPU, by the session of its
training."""

from collections.abc import Sequence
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
    present = np.unique(packed.species(calculator.elements, "MIRAP"))
    model = _native.session_model(calculator._file_model, present.tolist())
    if model is None:
        return found
    architecture, numbers = model
    single = calculator.precision == "mixed"
    try:
        session = _trainer.module().mirap_session(architecture, single)
        session.set_model(*numbers)
    except (InvalidParameter, ValueError, MemoryError):
        return found  # no training part; a readout too large; a full GPU
    elements = [calculator.elements[k] for k in present]
    cutoffs = architecture["rc_radial"], architecture["rc_angular"]
    ends = np.cumsum(sizes[order])
    lists = np.split(
        np.arange(len(order)), np.flatnonzero(np.diff((ends - 1) // _ATOMS)) + 1
    )

    def make(k: int) -> tuple[np.ndarray, dict[str, Any], Any]:
        part = FrameSet.unlabeled(packed.take(lists[k]))
        part.find_neighbors(elements, *cutoffs, single)
        chosen, batch = part.batch(np.arange(part.count))
        return lists[k][chosen], batch, session.prepare(batch, [1.0, 1.0, 1.0])

    try:
        with closing(made_ahead(make, len(lists))) as batches:
            for chosen, batch, prepared in batches:
                session.load(prepared)
                session.evaluate()
                _, energies, forces, virials, _ = session.outcome()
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
