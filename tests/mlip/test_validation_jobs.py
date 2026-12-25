# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The validation as jobs of a cluster, whose programs are stand-ins."""

import json
import os
import shlex
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.io import write
from mdapy.mlip import Slurm, _validation

from mlip.test_active_learning import JOB, STUBS, Cluster, program

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="the stand-ins of the programs are scripts"
)

SCRIPT = """
import json
import os
import shlex
import signal
from pathlib import Path

from mdapy.build import build_crystal
from mdapy.calculators import EAM, Morse, Overlay
from mdapy.mlip import Slurm, Validation, checks
from mdapy.mlip.checks import Check

HERE = Path(__file__).parent
ON_CLUSTER = not (HERE / "alone").exists()


def zhou():
    # on the login node there is no GPU, and no calculator can be made
    if ON_CLUSTER and "SLURM_ARRAY_TASK_ID" not in os.environ:
        raise RuntimeError("no GPU here")
    if (HERE / "no-model").exists():
        raise OSError("no model file")
    return EAM.zhou(["Al"])


def far():
    return Overlay([zhou(), Morse({"Al": (0.0004, 1.5, 4.05)}, cutoff=6.5)])


def moody(calculator, crystal):
    if (HERE / "kill").exists():
        os.kill(os.getpid(), signal.SIGKILL)
    if (HERE / "wrong").exists():
        return "text"
    return len(crystal)


def fails_at_far(calculator, crystal):
    if type(calculator).__name__ == "Overlay":
        raise ArithmeticError("the potential runs away")
    return 1.0


SHORT = {"time": 0.4, "length": 4.0, "timestep": 0.004}


def validation(folder, **changed):
    given = {
        "reference": zhou,
        "states": [(300, 0)],
        "checks": [
            checks.equation_of_state(points=5),
            checks.dynamics(**SHORT),
            checks.frames(**SHORT, count=3, spacing=0.1),
            Check("moody", moody, tolerance=0.1),
            Check("fails", fails_at_far, tolerance=0.1),
        ],
    }
    crystals = {"fcc": build_crystal("fcc", 4.05, elements="Al")}
    return Validation(HERE / folder, crystals, **(given | changed))


def slurm():
    tasks = {"explore": 2, "label": 3}
    return Slurm(explore=HERE / "cpu.sh", label=HERE / "gpu.sh", tasks=tasks, poll=0)
"""
ENDING = """
result = validation("v", slurm=slurm(), **OPTIONS).run({"EAM": zhou, "far": far})
print("AFTER THE RUN", len(result.table))
"""


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bin").mkdir()
    for name in ("sbatch", "squeue", "scancel"):
        program(tmp_path / "bin" / name, STUBS / "slurm_stub.py", name)
    python = tmp_path / "bin" / "python"
    python.write_text(f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    python.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    for name in ("gpu.sh", "cpu.sh"):
        (tmp_path / name).write_text(JOB)
    main = types.ModuleType("__main__")
    main.__file__ = str(tmp_path / "script.py")
    monkeypatch.setitem(sys.modules, "__main__", main)
    monkeypatch.setattr(sys, "argv", ["script.py"])
    return Cluster(tmp_path / "bin")


def names(options="{}", ending=ENDING):
    """What the script defines, which is written for the jobs too."""
    text = SCRIPT + f"\nOPTIONS = {options}\n"
    Path("script.py").write_text(text + ending)
    found = {"__file__": str(Path("script.py").absolute())}
    exec(text, found)
    return found


class Waits:
    """The time between two looks at the queue, in which the jobs run."""

    def __init__(self, cluster, monkeypatch, most=20):
        self.count, self.most, self.cluster = 0, most, cluster
        self.real = _validation.time.sleep
        monkeypatch.setattr(_validation.time, "sleep", self)

    def __call__(self, seconds):
        if seconds:  # of subprocess
            return self.real(seconds)
        self.count += 1
        assert self.count < self.most, "the validation does not end"
        self.cluster.work()


def steps(cluster):
    return [name.split("-", 3)[3] for name in cluster.names()]


def compared(table):
    return table.drop("seconds")


def test_the_same_table_as_without_jobs(cluster, monkeypatch, capsys):
    made = names()
    frames = made["build_crystal"]("fcc", 4.05, elements="Al")
    rng = np.random.default_rng(1)
    test = []
    for _ in range(3):
        moved = frames["positions"] + rng.normal(0, 0.05, (4, 3))
        frame = frames.with_columns(positions=moved)
        found = made["EAM"].zhou(["Al"]).compute(frame, ("energy", "forces", "virial"))
        test.append(found.attach(frame))
    write("test.xyz", test)
    made = names("{'test': HERE / 'test.xyz'}")
    Path("alone").touch()
    alone = names("{'test': HERE / 'test.xyz'}")
    alone = alone["validation"]("a", **alone["OPTIONS"]).run(
        {"EAM": alone["zhou"], "far": alone["far"]}
    )
    Path("alone").unlink()

    waits = Waits(cluster, monkeypatch)
    v = made["validation"]("v", slurm=made["slurm"](), **made["OPTIONS"])
    result = v.run({"EAM": made["zhou"], "far": made["far"]})
    assert steps(cluster) == ["potentials-1", "reference-1"]
    assert compared(result.table).equals(compared(alone.table))
    row = result.table.filter(
        (pl.col("check") == "fails") & (pl.col("potential") == "far")
    )
    assert row["note"].item() == "ArithmeticError: the potential runs away"
    for key in ("reference", "potentials"):
        mine, his = (json.loads(json.dumps(r.settings[key])) for r in (result, alone))
        for one in mine, his, *mine.values(), *his.values():
            if isinstance(one, dict) and "numbers" in one:
                one["numbers"] = sorted(one["numbers"])
        assert mine == his
    assert result.settings["labels"] == alone.settings["labels"]
    # nothing is left but the result, and what follows run() ran in no job
    left = sorted(p.name for p in Path("v/jobs").iterdir())
    assert len(left) == 1 and left[0].endswith(".json")
    assert not Path("v/lock").exists() and Path("v/table.csv").exists()
    said = capsys.readouterr().out
    assert "validation, potentials: submitted job" in said and "in 2 tasks" in said

    # once more: jobs again, as only they can tell the calculators, but no numbers
    before = {p: p.stat().st_mtime_ns for p in Path("v").glob("[rp]*/fcc*.json")}
    assert len(before) > 10
    again = v.run({"EAM": made["zhou"], "far": made["far"]})
    assert steps(cluster)[2:] == ["potentials-1", "reference-1"]
    assert compared(again.table).equals(compared(result.table))
    assert {p: p.stat().st_mtime_ns for p in before} == before
    assert waits.count < 14


def test_two_runs_in_a_script(cluster, monkeypatch):
    ending = """
one = validation("v", slurm=slurm(), checks=[Check("moody", moody)])
print("FIRST", one.run({"EAM": zhou}).table["value"].to_list())
print("SECOND", one.run({"other": zhou}).table["value"].to_list())
"""
    made = names(ending=ending)
    Waits(cluster, monkeypatch)
    v = made["validation"](
        "v", slurm=made["slurm"](), checks=[made["Check"]("moody", made["moody"])]
    )
    v.run({"EAM": made["zhou"]})
    outputs = []
    real = shutil.rmtree

    def keep(folder, **options):
        outputs.extend(p.read_text() for p in Path(folder).glob("*.out"))
        real(folder, **options)

    monkeypatch.setattr(_validation.shutil, "rmtree", keep)
    v.run({"other": made["zhou"]})
    assert len(outputs) == 2
    assert all("FIRST [4.0]" in o and "SECOND" not in o for o in outputs)

    # a job of a run that has not ended comes to another one
    monkeypatch.setenv(_validation._VARIABLE, f"{Path('v').absolute()}:abc/reference-1")
    with pytest.raises(InvalidParameter, match="the same each time it runs"):
        v.run({"third": made["zhou"]})


def test_errors_of_jobs_are_told_once(cluster, monkeypatch):
    made = names(ending=ENDING.replace("**OPTIONS", "checks=[Check('moody', moody)]"))
    ending = made["Check"]("moody", made["moody"])
    Waits(cluster, monkeypatch)
    v = made["validation"]("v", slurm=made["slurm"](), checks=[ending])
    given = {"EAM": made["zhou"], "far": made["far"]}
    Path("wrong").touch()
    with pytest.raises(InvalidParameter, match="must give a number"):
        v.run(given)
    Path("wrong").unlink()
    Path("no-model").touch()
    with pytest.raises(CalculationFailed, match="no model file"):
        v.run(given)
    Path("no-model").unlink()
    result = v.run(given)
    assert result.table["value"].to_list() == [4.0, 4.0]


def test_an_item_that_kills_its_job(cluster, monkeypatch):
    checks = "[Check('moody', moody), Check('fails', fails_at_far)]"
    ending = ENDING.replace("**OPTIONS", f"checks={checks}, states=[]")
    made = names(ending=ending.replace(', "far": far', ""))
    waits = Waits(cluster, monkeypatch, most=40)
    v = made["validation"](
        "v", slurm=made["slurm"](), checks=eval(checks, made), states=[]
    )
    Path("kill").touch()
    # an array of two tasks, so that both items of a task are tried
    result = v.run({"EAM": made["zhou"]})
    row = result.table.filter(pl.col("check") == "moody")
    assert row["note"].item().startswith("started 3 times without a result")
    assert result.table.filter(pl.col("check") == "fails")["value"].item() == 1.0
    assert waits.count > 3


def test_jobs_that_differ(cluster, monkeypatch):
    checks = "[Check('moody', moody), Check('fails', fails_at_far)]"
    ending = ENDING.replace("**OPTIONS", f"checks={checks}")
    made = names(ending=ending.replace(', "far": far', ""))

    class Changed(Waits):
        """Another model in the place of the first between two jobs."""

        def __call__(self, seconds):
            super().__call__(seconds)
            if seconds:
                return
            path = min(Path("v/jobs").glob("*/items/check*.json"))
            kept = json.loads(path.read_text())
            kept["settings"]["cutoff"] = 1.0
            path.write_text(json.dumps(kept))

    Changed(cluster, monkeypatch)
    v = made["validation"]("v", slurm=made["slurm"](), checks=eval(checks, made))
    with pytest.raises(InvalidParameter, match="not the same calculator in all jobs"):
        v.run({"EAM": made["zhou"]})


def test_stored_references_need_no_job(cluster, monkeypatch):
    Path("alone").touch()
    alone = names()
    options = {"checks": [alone["Check"]("moody", alone["moody"], tolerance=0.1)]}
    alone["validation"]("v", **options).run({"EAM": alone["zhou"]})
    Path("alone").unlink()
    changed = "checks=[Check('moody', moody, tolerance=0.1)], reference='stored'"
    made = names(
        ending=ENDING.replace("**OPTIONS", changed).replace(', "far": far', "")
    )
    options = {"checks": [made["Check"]("moody", made["moody"], tolerance=0.1)]}
    Waits(cluster, monkeypatch)
    v = made["validation"]("v", slurm=made["slurm"](), reference="stored", **options)
    result = v.run({"EAM": made["zhou"]})
    assert steps(cluster) == ["potentials-1"]
    assert result.table["passed"].to_list() == [True]


def test_slurm_must_be_one(cluster):
    made = names()
    with pytest.raises(InvalidParameter, match="slurm must be a Slurm"):
        made["validation"]("v", slurm="gpu.sh")
    # a validation needs no script of the training, a loop does
    Path("gpu.sh").rename("other.sh")
    slurm = Slurm(explore="other.sh", label="other.sh")
    with pytest.raises(InvalidParameter, match="train: there is no job script"):
        slurm._check("train")


def test_the_part_of_a_job(cluster, monkeypatch):
    """The jobs in this process, one task after the other."""
    made = names()
    parts = []

    def wait(seconds):
        if seconds:
            return real(seconds)
        for job in cluster.jobs():
            command = Path(job["script"]).read_text().splitlines()[-1]
            _, given, python, script = shlex.split(command)
            assert python == "python" and script == str(Path("script.py").absolute())
            variable, _, part = given.partition("=")
            parts.append((part.rpartition("/")[2], job["tasks"]))
            for task in range(job["tasks"]):
                with monkeypatch.context() as inside:
                    inside.setenv(variable, part)
                    inside.setenv("SLURM_ARRAY_TASK_ID", str(task))
                    with pytest.raises(SystemExit) as ended:
                        validation().run(potentials)
                    assert ended.value.code == 0
            cluster.leave(job)

    def validation():
        slurm = Slurm(explore="cpu.sh", tasks={"label": 2}, poll=0)
        return made["validation"]("v", slurm=slurm)

    real = _validation.time.sleep
    potentials = {"EAM": made["zhou"], "far": made["far"]}
    monkeypatch.setattr(_validation.time, "sleep", wait)
    result = validation().run(potentials)
    assert parts == [("potentials-1", 1), ("reference-1", 2)]
    same = result.table.filter(pl.col("potential") == "EAM")
    assert same["passed"].drop_nulls().all()
    assert result.failed["potential"].unique().to_list() == ["far"]
