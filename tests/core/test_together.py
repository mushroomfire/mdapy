# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The work of several processes ends on all of them when it fails on one:
with a communicator that answers for the others, and under mpirun."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mdapy.core import _together
from mdapy.core._together import together


class Others:
    """Process 0 of three; the others end their work with so many failures,
    or never do (None)."""

    def __init__(self, failures):
        self.failures, self.aborted, self.freed = failures, None, False

    def Get_size(self):  # noqa: N802
        return 3

    def Get_rank(self):  # noqa: N802
        return 0

    def Dup(self):  # noqa: N802
        return self

    def Free(self):  # noqa: N802
        self.freed = True

    def Iallreduce(self, mine, total):  # noqa: N802
        if self.failures is not None:
            total[0] = mine[0] + self.failures
        return self

    def Wait(self):  # noqa: N802
        pass

    def Test(self):  # noqa: N802
        return self.failures is not None

    def Abort(self, code):  # noqa: N802
        self.aborted = code
        raise SystemExit(code)


def test_one_process():
    with pytest.raises(MemoryError, match="mine"), together(None):
        raise MemoryError("mine")


def test_no_failure():
    comm = Others(0)
    with together(comm):
        pass
    assert comm.freed


def test_the_failure_of_another():
    comm = Others(2)
    with (
        pytest.raises(RuntimeError, match="failed on 2 of 3 processes"),
        together(comm),
    ):
        pass
    assert comm.freed


def test_the_failure_of_all():
    comm = Others(2)
    with pytest.raises(MemoryError, match="mine"), together(comm):
        raise MemoryError("mine")
    assert comm.freed and comm.aborted is None


def test_the_others_wait(monkeypatch, capsys):
    monkeypatch.setattr(_together, "_FAILURE_WAIT", 0.05)
    comm = Others(None)
    with pytest.raises(SystemExit), together(comm):
        raise MemoryError("mine")
    assert comm.aborted == 1
    error = capsys.readouterr().err
    assert "MemoryError: mine" in error and "process 0 of 3 failed" in error


def test_a_generator_that_is_closed():
    """No failure, and nothing to the others, who may close theirs later."""
    comm = Others(None)

    def frames():
        with together(comm):
            yield 1
            yield 2

    reading = frames()
    assert next(reading) == 1
    reading.close()
    assert comm.aborted is None and not comm.freed


def mpirun(case):
    if shutil.which("mpirun") is None:
        pytest.skip("no mpirun")
    pytest.importorskip("mpi4py")
    script = Path(__file__).resolve().parents[1] / "mpi" / "check_failure.py"
    return subprocess.run(["mpirun", "-np", "3", "--oversubscribe", sys.executable, str(script), case],
                          capture_output=True, text=True, timeout=120,
                          env={**os.environ, "MDAPY_NUM_THREADS": "1"})  # fmt: skip


@pytest.mark.parametrize(
    "case",
    ["alone"]
    + [
        f"{what} {when}"
        for what in ("dynamics", "beads", "minimize", "neb")
        for when in ("start", "middle")
    ],
)
def test_one_fails_while_the_others_wait(case):
    done = mpirun(case)
    assert done.returncode != 0 and done.stdout == ""
    assert "MemoryError: no memory on process 1" in done.stderr
    assert "process 1 of 3 failed" in done.stderr


OWN = [f"no memory on process {rank}" for rank in range(3)]


@pytest.mark.parametrize(
    "case", ["every"] + [f"{w} every" for w in ("dynamics", "beads", "minimize", "neb")]
)
def test_all_fail(case):
    done = mpirun(case)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == OWN


@pytest.mark.parametrize(("case", "failing"), [("late", 1), ("phonons", 1), ("log", 0)])
def test_one_fails_and_the_others_hear_of_it(case, failing):
    done = mpirun(case)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    known = "the computation failed on 1 of 3 processes; see their errors"
    assert [k for k, line in enumerate(lines) if line != known] == [failing]
    assert ("cannot write" if case == "log" else OWN[1]) in lines[failing]
