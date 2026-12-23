# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Work that several processes share, ended on all of them when one fails."""

import contextlib
import sys
import time
import traceback
from collections.abc import Iterator
from typing import Any

import numpy as np

# seconds a process that failed waits for the others to end or fail too
_FAILURE_WAIT = 30.0


@contextlib.contextmanager
def together(comm: Any) -> Iterator[None]:
    """The work inside, shared by the processes of an mpi4py communicator (None
    for one), ends on all of them when it fails on one. A process that failed
    alone, as out of the memory of its GPU, leaves the others waiting in a sum
    for ever: they get _FAILURE_WAIT seconds to end or fail too, and each then
    raises its own error, those without one a RuntimeError; otherwise the error
    is printed and the job aborted. It costs a duplicate of the communicator
    and one sum, whatever the work: around a run, not around its steps.

    A generator closed before its end is no failure, and says nothing to the
    others: they may close theirs much later, or MPI may have ended."""
    if comm is None or comm.Get_size() == 1:
        yield
        return
    ends = comm.Dup()  # its messages apart from those of the work
    mine, failed = np.zeros((2, 1), dtype=np.int32)
    try:
        yield
    except GeneratorExit:
        raise
    except BaseException:
        mine[0] = 1
        request = ends.Iallreduce(mine, failed)  # the sum
        limit = time.monotonic() + _FAILURE_WAIT
        while not request.Test():
            if time.monotonic() > limit:
                traceback.print_exc()
                print(
                    f"MDAPY: process {comm.Get_rank()} of {comm.Get_size()} failed with the "
                    "error above while the others wait for it: the job ends",
                    file=sys.stderr, flush=True,
                )  # fmt: skip
                ends.Abort(1)
            time.sleep(0.01)
        ends.Free()
        raise
    ends.Iallreduce(mine, failed).Wait()
    ends.Free()
    if failed[0]:
        raise RuntimeError(
            f"the computation failed on {failed[0]} of {comm.Get_size()} processes; "
            "see their errors"
        )
