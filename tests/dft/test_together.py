# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The work of several processes ends on all of them when it fails on one:
with a communicator that answers for the others, and under mpirun."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mdapy.calculators._dft import scf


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
    with pytest.raises(MemoryError, match="mine"), scf.together(None):
        raise MemoryError("mine")


def test_no_failure():
    comm = Others(0)
    with scf.together(comm):
        pass
    assert comm.freed


def test_the_failure_of_another():
    comm = Others(2)
    with (
        pytest.raises(RuntimeError, match="failed on 2 of 3 processes"),
        scf.together(comm),
    ):
        pass
    assert comm.freed


def test_the_failure_of_all():
    comm = Others(2)
    with pytest.raises(MemoryError, match="mine"), scf.together(comm):
        raise MemoryError("mine")
    assert comm.freed and comm.aborted is None


def test_the_others_wait(monkeypatch, capsys):
    monkeypatch.setattr(scf, "_FAILURE_WAIT", 0.05)
    comm = Others(None)
    with pytest.raises(SystemExit), scf.together(comm):
        raise MemoryError("mine")
    assert comm.aborted == 1
    error = capsys.readouterr().err
    assert "MemoryError: mine" in error and "process 0 of 3 failed" in error


@pytest.mark.parametrize("case", ["alone", "every", "late", "phonons"])
def test_under_mpirun(case):
    if shutil.which("mpirun") is None:
        pytest.skip("no mpirun")
    pytest.importorskip("mpi4py")
    script = Path(__file__).resolve().parents[1] / "mpi" / "check_failure.py"
    done = subprocess.run(["mpirun", "-np", "3", "--oversubscribe", sys.executable, str(script), case],
                          capture_output=True, text=True, timeout=120)  # fmt: skip
    if case == "alone":
        assert done.returncode != 0
        assert "process 1 of 3 failed" in done.stderr
        return
    assert done.returncode == 0, done.stderr
    known = "the computation failed on 1 of 3 processes; see their errors"
    lines = [f"no memory on process {rank}" for rank in range(3)]
    assert done.stdout.splitlines() == (
        lines if case == "every" else [known, lines[1], known]
    )
