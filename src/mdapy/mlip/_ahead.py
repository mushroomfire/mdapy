# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Batches that another thread makes while the GPU computes the ones before."""

import os
import sys
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from mdapy.errors import Cancelled

T = TypeVar("T")

# batches made while the session computes one
_AHEAD = 2
_THREADS = Path("/proc/self/task")  # of Linux


def _step_aside(thread: int) -> None:
    """Moves the calling thread off the processor that another thread runs on.

    Linux may leave a thread for long on the processor of the one that woke it: the
    batches then compete with the steps of the session while others are idle. The
    calling thread may run anywhere again afterwards, since MDAPY takes the
    number of its threads from the processors allowed. Does nothing elsewhere."""
    if sys.platform != "linux":
        return
    try:
        # field 39 of proc_pid_stat(5); the second, a name, may hold spaces
        stat = (_THREADS / str(thread) / "stat").read_text()
        taken = int(stat.rpartition(")")[2].split()[36])
        allowed = os.sched_getaffinity(0)
        if len(allowed) > 1 and taken in allowed:
            os.sched_setaffinity(0, allowed - {taken})
            os.sched_setaffinity(0, allowed)
    except OSError:  # not allowed in some containers, and only slower without
        pass


def made_ahead(
    make: Callable[[int], T], count: int, cancel: Any = None, said: str = "cancelled"
) -> Iterator[T]:
    """make(0) .. make(count - 1) in their order, a few of them made ahead by
    another thread. To be closed where it may not be read to its end; raises
    Cancelled with ``said`` once cancel is set."""
    steps = threading.get_native_id()

    def one(k: int) -> T:
        _step_aside(steps)
        return make(k)

    with ThreadPoolExecutor(1) as ahead:
        waiting: deque = deque()
        try:
            for k in range(count):
                if cancel is not None and cancel.cancelled:
                    raise Cancelled(said)
                waiting.append(ahead.submit(one, k))
                if len(waiting) > _AHEAD:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()
        finally:
            for left in waiting:
                left.cancel()
