# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The active learning loop with labels of an EAM potential and a stand-in for
mirap that learns nothing: what is tested is the loop. train_mirap is itself, on the
processor and with a tiny model. Slurm is a stand-in too, whose jobs the tests run,
lose or refuse."""

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import tomllib
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import mdapy.mlip._active as active
import mdapy.mlip._mirap_steps as mirap_steps
import mdapy.mlip._mirap_training as mirap_training
import mdapy.mlip._slurm as slurm_module
from mdapy import _core
from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.io import read_trajectory, write
from mdapy.mlip import ActiveLearning, ActiveSet, Slurm, _trainer, perturb, predict
from mdapy.simulation import thermal_velocities

from mlip.test_trainer import gpu

STUBS = Path(__file__).with_name("active_stubs")
MODEL = Path(__file__).parents[1] / "calculators" / "mirap_files" / "tier_s.txt"

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="the stand-ins of the programs are scripts"
)

INPUT = """\
[model]
preset = "S"
type_names = ["Ni"]

[train]  # the loop adds its keys here
valid_ratio = 0.1
batch_size = 2
"""

# the script of a user: the jobs run it as it is
SCRIPT = """
import os
from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP
from mdapy.mlip import ActiveLearning, Slurm, perturb
from mdapy.simulation import MolecularDynamics

box = build_crystal("fcc", 3.52, elements="Ni", repeat=2)


def explore(model, start):
    state = start.info
    with MolecularDynamics(start, MIRAP(model), timestep=0.0001) as md:
        md.velocities(state["temperature"], seed=state["seed"])
        yield from md.iterate(3, save_every=1)


def settings(**changed):
    given = dict(
        initial=lambda: perturb(box, 4, displacement=0.05, seed=0),
        test=lambda: perturb(box, 2, displacement=0.05, seed=1),
        starts=[box.with_info(temperature=t) for t in (100.0, 300.0, 500.0)],
        explore=explore,
        label=lambda: EAM.zhou(["Ni"]),
        train="input.toml",
        atom_energies={"Ni": 1.5},
        labels=4,
        random=0.25,
        rounds=2,
        steps=10,
        mirap=os.path.abspath("bin/mirap"),
    )
    return given | changed
"""


# a model for train_mirap that takes a moment on the processor
TINY = {
    "model": {
        "widths": [4, 3, 2],
        "probe_ranks": [2, 2],
        "gram_degrees": [1],
        "diag_degrees": [2],
        "diag_triples": [[2, 2, 2]],
        "neurons": [8],
        "mole_experts": False,
        "cutoff_radial": 4.0,
        "cutoff_angular": 3.0,
    },
    "train": {"batch_size": 2},
}

# in the script of a user who names no mirap; the GPU is the processor
OWN = f"""
import mdapy.mlip._active as active
import mdapy.mlip._mirap_training as training
import mdapy.mlip._trainer as trainer
from mdapy import _core

training._backend = lambda: (_core.testing, False, "a test")
trainer.module = lambda: _core.testing


def as_on_the_gpu(path):
    model = MIRAP(path)
    model.device, model.precision = "cuda", "double"
    return model


active._model = as_on_the_gpu


def own(**changed):
    return settings(mirap=None, random=1, train={TINY}) | changed
"""


def program(path, source, name):
    path.write_text(f"#!{sys.executable}\n" + source.read_text(encoding="utf-8"))
    path.chmod(0o755)


@pytest.fixture
def here(tmp_path, monkeypatch):
    """A folder with the input file and the stand-ins, where the tests work."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MDAPY_NUM_THREADS", "1")
    (tmp_path / "bin").mkdir()
    program(tmp_path / "bin" / "mirap", STUBS / "mirap_stub.py", "mirap")
    shutil.copyfile(MODEL, tmp_path / "bin" / "model.txt")
    (tmp_path / "input.toml").write_text(INPUT)
    return tmp_path


def script_names():
    names = {}
    exec(compile(SCRIPT, "script", "exec"), names)
    return names


NAMES = script_names()


def make(folder="loop", **changed):
    return ActiveLearning(folder, **NAMES["settings"](**changed))


def make_own(folder="loop", **changed):
    """A loop that trains with train_mirap, as it is where nothing is said of it."""
    given = NAMES["settings"](**{"train": TINY} | changed)
    for name in {"mirap", "random"} - set(changed):
        del given[name]
    return ActiveLearning(folder, **given)


@pytest.fixture
def processor(monkeypatch):
    """train_mirap and the grades without a GPU."""
    backend = (_core.testing, False, "a test")
    monkeypatch.setattr(mirap_training, "_backend", lambda: backend)
    monkeypatch.setattr(_trainer, "module", lambda: _core.testing)

    def model(path):
        found = MIRAP(path)
        found.device, found.precision = "cuda", "double"
        return found

    monkeypatch.setattr(active, "_model", model)


def behave(here, **how):
    (here / "bin" / "behave.json").write_text(json.dumps(how))


@pytest.fixture
def in_process(monkeypatch):
    """The commands of mirap in this process: many loops in little time, and
    every rename of the loop where a test can stop it."""
    real = subprocess.run

    def run(words, stdout=None, **options):
        words = [str(word) for word in words]
        if len(words) > 1 and words[1] == mirap_steps.__file__:
            step = {"train": mirap_steps.train, "grade": mirap_steps.grade}[words[2]]
            code = 0
            with contextlib.redirect_stdout(stdout):
                try:
                    step(Path(words[3]), words[4])
                except SystemExit as error:
                    print(error)
                    code = 1
            return types.SimpleNamespace(returncode=code)
        if words[0].endswith("bin/mirap"):
            stub = {"__name__": "stub", "__file__": words[0]}
            exec(compile((STUBS / "mirap_stub.py").read_text(), "stub", "exec"), stub)
            return types.SimpleNamespace(returncode=stub["main"](words[1:]))
        return real(words, stdout=stdout, **options)

    monkeypatch.setattr(subprocess, "run", run)


def files_of(folder):
    """What must not depend on how a loop was stopped: every file but the times,
    the job files, the temporary ones of a killed process, and the mark of a start
    that it had no time to remove beside a finished file."""
    return {
        str(p.relative_to(folder)): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
        and "jobs" not in p.parts
        and p.name not in ("loop.log", "lock", "mirap_steps.py")
        and not p.name.startswith(".")
        and not (p.suffix == ".started" and any(p.parent.glob(p.stem + ".[!s]*")))
    }


def check_same(folder, reference):
    found = files_of(folder)
    assert set(found) == set(reference)
    for name, content in reference.items():
        assert found[name] == content, name


# ---------------------------------------------------------------- one loop


def test_a_loop_from_start_to_end(here, capsys):
    loop = make()
    assert loop.rounds_done == 0 and loop.table.is_empty() and loop.frames() == []
    with pytest.raises(InvalidParameter, match="round -1 is not trained: 0 are"):
        loop.model()
    loop.run()
    assert repr(loop).endswith("loop', rounds_done=2)")
    assert "round 1 is the last of 2" in capsys.readouterr().out
    assert loop.model() == loop.model(1) == str(here / "loop/round-001/train/mirap.txt")
    assert Path(loop.model(0)).read_bytes() == MODEL.read_bytes()
    with pytest.raises(InvalidParameter):
        loop.model(2)

    # labels: those of the EAM, on what was asked for; test frames apart
    frames = loop.frames()
    truth = EAM.zhou(["Ni"])
    for f in frames:
        result = truth.compute(f, ["energy", "forces", "virial"])
        assert f.info["energy"] == pytest.approx(result.energy, rel=1e-12)
        np.testing.assert_allclose(f["forces"], result.forces, atol=1e-12)
        np.testing.assert_allclose(f.info["virial"], result.virial, atol=1e-10)
        assert "velocities" not in f.table.columns
    kinds = [f.info["kind"] for f in frames]
    assert kinds == ["initial"] * 4 + (["random"] + ["grade"] * 3) * 2
    assert len(loop.frames(0)) == 4 and len(loop.frames(1)) == 8

    # the training sets: without the free atoms, and without the test
    with read_trajectory(here / "loop/round-001/train/train.xyz") as trained:
        assert len(trained) == 8
        for a, b in zip(trained, loop.frames(1)):
            assert a.info["energy"] == pytest.approx(b.info["energy"] - 1.5 * 32)
            np.testing.assert_array_equal(a["forces"], b["forces"])
    text = (here / "loop/round-001/train/input.toml").read_text()
    given = tomllib.loads(text)
    assert given["model"] == {"preset": "S", "type_names": ["Ni"]}
    # 8 frames, a tenth held out, two a step: 3.6 steps an epoch, 10 asked for
    assert given["train"].pop("epochs") == 3
    assert given["train"] == {
        "valid_ratio": 0.1,
        "batch_size": 2,
        "resume": True,
        "train_xyz": str(here / "loop/round-001/train/train.xyz"),
        "out_dir": str(here / "loop/round-001/train"),
    }
    # run again: nothing is done twice
    before = files_of(here / "loop")
    again = make()
    assert again.step() is True
    again.run()
    check_same(here / "loop", before)
    # a larger number of rounds goes on from there
    make(rounds=3).run()
    assert make().rounds_done == 3


def test_the_table_against_numpy(here, in_process):
    behave(here, grade=0.5)
    loop = make(labels=8, random=0.5, rounds=1)
    loop.run()
    row = loop.table.row(0, named=True)
    folder = here / "loop"
    model = MIRAP(loop.model(0))
    new = [f for f in loop.frames() if f.info["kind"] != "initial"]
    of = {}
    for f in new:
        r = model.compute(f, ["energy", "forces"])
        e = (r.energy - (f.info["energy"] - 1.5 * 32)) / 32
        of[f.info["id"]] = (f.info, e, r.forces - f["forces"])
    drawn = [x for x in of.values() if x[0]["kind"] == "random"]
    chosen = [x for x in of.values() if x[0]["kind"] == "grade"]
    assert len(drawn) == 4 and chosen
    for name, part in (("random", drawn), ("chosen", chosen)):
        energy = np.sqrt(np.mean([e**2 for _, e, _ in part]))
        forces = np.sqrt(np.mean([d**2 for _, _, d in part]))
        assert row[f"{name}_energy"] == pytest.approx(energy, rel=1e-9)
        assert row[f"{name}_forces"] == pytest.approx(forces, rel=1e-9)
    assert (row["frames"], row["atoms"]) == (4, 128)
    assert (row["runs"], row["broken"], row["beyond"], row["failed"]) == (3, 0, 0, 0)
    assert row["cut"] == 0 and row["labels"] == len(new)
    with read_trajectory(folder / "round-000/to-label.xyz") as first:
        assert [f.info["kind"] for f in first] == ["initial"] * 4 + ["test"] * 2
    tests = [f for f in map(_read, sorted((folder / "round-000/labels").glob("*"))[4:])]
    p = predict([f.with_info(energy=f.info["energy"] - 48.0) for f in tests], model)
    assert row["test_energy"] == pytest.approx(p.rmse()["energy"], rel=1e-9)
    assert row["test_forces"] == pytest.approx(p.rmse()["forces"], rel=1e-9)
    # Spearman's correlation from ranks counted by hand
    grade = [i["grade"] for i, _, _ in of.values()]
    size = [np.sqrt(np.mean(d**2)) for _, _, d in of.values()]
    ranks = [[sum(y < x for y in v) for x in v] for v in (grade, size)]
    assert row["rank"] == pytest.approx(np.corrcoef(*ranks)[0, 1], abs=1e-12)
    listed = pl.read_csv(folder / "round-000/chosen.csv")
    np.testing.assert_allclose(listed["force_rmse"], size, rtol=1e-9)
    np.testing.assert_allclose(listed["grade"], grade, rtol=1e-12)
    log = (folder / "loop.log").read_text()
    assert "grade 0 to 1.01" in log and "grade 1.01 to 3" in log


def _read(path):
    with read_trajectory(path) as frames:
        return frames[0]


def test_the_standard_error_counts_runs_and_not_frames():
    # against the spread of the result over many samples of runs whose frames
    # are all alike; for few runs it is too low, by 5 % at 20 of them here
    rng = np.random.default_rng(0)
    found, told = [], []
    for _ in range(8000):
        of_run = rng.normal(size=200)
        squares = np.repeat(of_run, 5) ** 2
        run, ones = np.repeat(np.arange(200), 5), np.ones(1000)
        found.append(active._rmse(squares, ones))
        told.append(active._standard_error(squares, ones, run))
    assert np.mean(told) == pytest.approx(np.std(found), rel=0.03)
    one_run = active._standard_error(np.ones(3), np.ones(3), np.zeros(3))
    assert np.isnan(one_run)
    zero = active._standard_error(np.zeros(3), np.ones(3), np.arange(3))
    assert zero == 0
    assert np.isnan(active._rmse(np.zeros(0), np.zeros(0)))
    assert np.isnan(active._rank_correlation(np.ones(4), np.arange(4.0)))


# ---------------------------------------------------------------- train_mirap


# what holds the time a training took, or its settings with the folder
TIMED = ("training.npz", "loss.out", "train.log", "input.toml", "train.json")
# and the errors in it, whose last digit differs where they are computed again
TIMED += ("result.json",)


def untimed(files):
    return {k: v for k, v in files.items() if Path(k).name not in TIMED}


def test_a_loop_with_train_mirap(here, processor, monkeypatch):
    # 24 frames, of which 2 are held out, and no word about grades
    box = NAMES["box"]
    loop = make_own(initial=lambda: perturb(box, 24, displacement=0.05, seed=0))
    assert loop.mirap is None and loop.max_grade is None and loop.random == 1
    # no grades, no active set and no step for them unless they are asked for
    for name in ("__init__", "build", "load"):
        monkeypatch.setattr(ActiveSet, name, None)
    loop.run()
    names = {path.name for path in (here / "loop").rglob("*")}
    assert not names & {"grades.npz", "active-set.npz", "active.json"}
    assert "active set" not in (here / "loop/loop.log").read_text()
    kinds = [f.info["kind"] for f in loop.frames()]
    assert kinds == ["initial"] * 24 + ["random"] * 8
    assert loop.table["beyond"].null_count() == 2
    models = [Path(loop.model(k)).read_bytes() for k in range(2)]
    assert models[0] != models[1]
    for k, frames in ((0, 24), (1, 28)):
        folder = here / f"loop/round-00{k}/train"
        result = json.loads((folder / "result.json").read_text())
        # a tenth held out, two frames a step, ten steps
        assert result["finished"] and result["epochs"] == 1
        assert sum(result["frames"].values()) == frames
        assert result["frames"]["valid"] > 0
        given = json.loads((folder / "train.json").read_text())
        assert given["model"] == TINY["model"]
        assert given["train"] == {
            "batch_size": 2,
            "valid_ratio": 0.1,
            "train_xyz": str(folder / "train.xyz"),
            "epochs": 1,
        }
    # the energies of the free atoms are off its labels, and off the errors
    errors = predict(
        [f.with_info(energy=f.info["energy"] - 48.0) for f in loop.frames()[24:28]],
        MIRAP(loop.model(0)),
    ).rmse()
    assert loop.table["random_energy"][0] == pytest.approx(errors["energy"], rel=1e-9)
    log = (here / "loop/loop.log").read_text()
    assert "round 0, train: train_mirap" in log and "validation errors" in log
    assert not (here / "loop/mirap_steps.py").exists()


def shaken():
    """Starts that lie outside the training set."""
    return [
        frame.with_info(temperature=300.0)
        for frame in perturb(NAMES["box"], 3, displacement=0.25, seed=7)
    ]


def test_the_grades_of_train_mirap(here, processor):
    """The grades of the frames and the choice by them are those of the active set
    of the training frames, which the step of the training leaves."""
    loop = make_own(starts=shaken(), random=0.25, max_grade=1e9)
    loop.run()
    for k in range(2):
        folder = here / f"loop/round-00{k}"
        model = active._model(folder / "train/mirap.txt")
        with read_trajectory(folder / "train/train.xyz") as frames:
            built = ActiveSet.build(list(frames), model)
        kept = ActiveSet.load(folder / "train/active-set.npz", model)
        runs = []
        for path in sorted((folder / "runs").glob("*.xyz")):
            with read_trajectory(path) as frames:
                runs += list(frames)
        with np.load(folder / "grade/grades.npz") as file:
            grades = file["grade"]
        for one in (built, kept):
            np.testing.assert_array_equal(one.grades(runs).frames, grades)
        choice = json.loads((folder / "grade/choice.json").read_text())
        assert len(choice["random"]) == 1 and len(choice["chosen"]) > 0
        rest = [i for i in range(len(runs)) if i not in choice["random"]]
        chosen = kept.choose([runs[i] for i in rest], 3)
        assert choice["chosen"] == [rest[i] for i in chosen]
        report = json.loads((folder / "train/active.json").read_text())
        assert report["converged"] and report["train_gamma_max"] <= 1.01
    kinds = [f.info["kind"] for f in loop.frames() if f.info["kind"] != "initial"]
    assert set(kinds) == {"random", "grade"}
    listed = pl.read_csv(here / "loop/round-001/chosen.csv")
    assert listed["grade"].null_count() == 0
    log = (here / "loop/loop.log").read_text()
    assert "no active set" not in log and "did not converge" not in log


def test_the_grades_on_the_gpu(here):
    gpu()
    loop = make_own(starts=shaken(), random=0.25, rounds=1, max_grade=1e9)
    loop.run()
    train = here / "loop/round-000/train"
    assert (train / "active-set.npz").exists()
    assert "no active set" not in (here / "loop/loop.log").read_text()
    kinds = [f.info["kind"] for f in loop.frames() if f.info["kind"] != "initial"]
    assert set(kinds) == {"random", "grade"}


@pytest.mark.parametrize("error", [MemoryError, np.linalg.LinAlgError])
def test_a_training_counts_without_its_active_set(here, processor, monkeypatch, error):
    """Where the set cannot be built the training is done all the same, and the step
    of the grades builds it."""
    make_own("whole", rounds=1, max_grade=10).run()
    build = ActiveSet.build

    def full(*args, **options):
        raise error("too little")

    monkeypatch.setattr(ActiveSet, "build", full)
    loop = make_own(rounds=1, max_grade=10)
    train = here / "loop/round-000/train"
    while not (train / "trained").exists():
        loop.step()
    assert not (train / "active-set.npz").exists()
    log = (here / "loop/loop.log").read_text()
    assert "round 0, train: no active set yet: too little" in log
    # where it fails there too, the user sees the error
    with pytest.raises(error, match="too little"):
        loop.run()
    monkeypatch.setattr(ActiveSet, "build", build)
    loop.run()
    assert loop.table.equals(make_own("whole", max_grade=10).table, null_equal=True)


def test_a_training_in_parts_gives_the_same(here, processor):
    make_own("whole").run()
    train = TINY["train"] | {"max_hours": 1e-9}  # an epoch a call
    loop = make_own(train=TINY | {"train": train})
    loop.run()
    log = (here / "loop/loop.log").read_text()
    # 4 frames, then 8, a tenth taken off, two a step, ten steps: 6 epochs, then 3
    assert log.count("round 0, train: not at its last epoch yet") == 5
    assert log.count("round 1, train: not at its last epoch yet") == 2
    whole = make_own("whole")
    assert loop.table.equals(whole.table, null_equal=True)
    for k in range(2):
        assert Path(loop.model(k)).read_bytes() == Path(whole.model(k)).read_bytes()


@pytest.mark.parametrize("graded", [True, False])
def test_train_mirap_killed_at_every_rename(here, processor, monkeypatch, graded):
    settings = {"max_grade": None}
    if graded:
        settings = {"starts": shaken(), "random": 0.25, "max_grade": 1e9}
    make_own(**settings).run()
    reference = untimed(files_of(here / "loop"))
    (here / "loop").rename(here / "reference")
    deaths = die_at_every_rename(monkeypatch, lambda: make_own(**settings).run())
    assert deaths > 50
    found = untimed(files_of(here / "loop"))
    assert set(found) == set(reference)
    for name, content in reference.items():
        assert found[name] == content, name


def test_new_settings_hold_from_the_next_training_on(here, processor, monkeypatch):
    train = TINY["train"] | {"max_hours": 1e-9}
    loop = make_own(train=TINY | {"train": train})
    while not (here / "loop/round-000/train/mirap.txt").exists():
        loop.step()
    # begun: it goes on as it was, where train_mirap would refuse other settings
    train = {"batch_size": 1, "lr": 1e-3}
    loop = make_own(train=TINY | {"train": train})
    loop.run()
    found = [
        json.loads((here / f"loop/round-00{k}/train/train.json").read_text())["train"]
        for k in range(2)
    ]
    assert [x["batch_size"] for x in found] == [2, 1]
    assert "lr" not in found[0] and found[1]["lr"] == 1e-3

    # too much for the GPU: the message comes through, and fewer atoms are taken
    def full(*args, **options):
        raise MemoryError("the GPU ran out of memory")

    with monkeypatch.context() as patch:
        patch.setattr(active, "train_mirap", full)
        with pytest.raises(MemoryError, match="the GPU ran out"):
            make_own("full").run()
    loop = make_own("full", train=TINY | {"train": {"batch_atoms": 32}}, rounds=1)
    loop.run()
    given = json.loads((here / "full/round-000/train/train.json").read_text())
    # 128 atoms, a tenth taken off, 32 a step
    assert given["train"]["epochs"] == 3
    train = {"valid_ratio": 0.5, "batch_size": 1}
    make_own("half", train=TINY | {"train": train}, rounds=1).run()
    given = json.loads((here / "half/round-000/train/train.json").read_text())
    # 2 frames left, one a step
    assert given["train"]["valid_ratio"] == 0.5 and given["train"]["epochs"] == 5
    # frames of the user's own for the validation: none are held out
    write(here / "valid.xyz", loop.frames(0)[:1])
    train = {"valid_xyz": str(here / "valid.xyz"), "batch_size": 1}
    make_own("apart", train=TINY | {"train": train}, rounds=1).run()
    result = json.loads((here / "apart/round-000/train/result.json").read_text())
    assert result["frames"] == {"train": 4, "valid": 1} and result["epochs"] == 3


X = {"model": {"preset": "X"}}


def test_the_settings_of_train_mirap(here):
    # the input of a mirap train: what tells only how mirap runs says nothing here
    (here / "input.toml").write_text(
        '[model]\npreset = "S"\n[train]\nresume = true\nout_dir = "x"\ncompile = true\n'
        'device = "cuda"\n'
    )
    make_own(train="input.toml")
    make_own(train=Path("input.toml"))
    make_own(train=None)
    make_own(train=X)  # without grades
    given = NAMES["settings"]()
    for name in ("mirap", "random", "train"):
        del given[name]
    ActiveLearning("loop", **given)
    for changed, message in (
        ({"random": 0.5, "max_grade": None}, "with random below 1 frames are"),
        ({"train": "nowhere.toml"}, "no input file nowhere.toml"),
        ({"train": 3}, "train: settings must be"),
        ({"train": {"train": {"epochs": 3}}}, "must not give epochs: the loop sets"),
        ({"train": {"train": {"init_from": "a.pt"}}}, "init_from.* give it as mirap="),
        ({"train": {"model": {"preset": "XXL"}}}, "train: preset must be"),
        ({"train": {"train": {"lrr": 1.0}}}, "train: .train. has no keys .'lrr'"),
        ({"train": X, "max_grade": 10}, "no grades of a MIRAP-X.*extrapolation"),
        ({"train": X, "random": 0.5}, "no grades of a MIRAP-X.*extrapolation"),
        ({"train": {"model": {"mole_experts": False}}}, "the model needs a preset"),
        ({"train": TINY, "mirap": "mirap"}, "train must be the input file of mirap"),
        ({"train": None, "mirap": "mirap"}, "train must be the input file of mirap"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            make_own(**changed)
    assert not (here / "loop").exists()


def test_the_limit_of_the_grade_by_default(here):
    given = NAMES["settings"](random=1)
    assert ActiveLearning("loop", **given).max_grade == 10
    assert make_own().max_grade is None
    assert make_own(random=0.5).max_grade == 10
    assert make_own(max_grade=5).max_grade == 5
    for loop in (make, make_own):
        assert loop(random=1, max_grade=None).max_grade is None


def test_two_trainers_do_not_mix(here, in_process, processor):
    make("mirap", rounds=1).run()
    make_own("own", rounds=1).run()
    path = here / "mirap/settings.json"
    # as a loop from before train_mirap wrote it
    path.write_text(json.dumps({"atom_energies": {"Ni": 1.5}}))
    before = {name: files_of(here / name) for name in ("mirap", "own")}
    with pytest.raises(InvalidParameter, match='of mirap: give mirap="mirap" to go on'):
        make_own("mirap", rounds=2).run()
    with pytest.raises(InvalidParameter, match="of train_mirap: leave mirap= out"):
        make("own", rounds=2).run()
    for name, files in before.items():
        check_same(here / name, files)
    make("mirap", rounds=2).run()
    make_own("own", rounds=2).run()
    assert make("mirap").rounds_done == make_own("own").rounds_done == 2


# ---------------------------------------------------------------- the choice


def test_a_run_gives_frames_up_to_its_first_beyond_the_limit():
    grade = np.array([1.0, 12.0, 2.0, 1.0, 2.0, 3.0, 50.0, 60.0, np.nan, 1.0, np.inf])
    run = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4])
    kept = mirap_steps.candidates(grade, run, 10.0)
    # the first beyond is in, one that is no number is not, all too high still
    # leaves a frame
    assert kept.tolist() == [0, 1, 3, 4, 5, 6, 10]
    # infinite, of an element without training atoms: above every limit, no error
    kept = mirap_steps.candidates(np.array([1.0, np.inf, 1.0]), np.zeros(3), np.inf)
    assert kept.tolist() == [0, 1]


def test_all_frames_are_drawn_at_random_by_default(here, in_process):
    given = NAMES["settings"](rounds=1, labels=8)
    del given["random"]
    loop = ActiveLearning("loop", **given)
    loop.run()
    kinds = [f.info["kind"] for f in loop.frames()]
    assert kinds == ["initial"] * 4 + ["random"] * 8
    row = loop.table.row(0, named=True)
    assert row["labels"] == 8 and np.isfinite(row["random_forces"])
    assert row["chosen_forces"] is None or np.isnan(row["chosen_forces"])


def test_a_loop_without_grades(here, in_process):
    behave(here, grade=6.0)
    make("graded", random=1, labels=6, max_grade=1e9).run()
    behave(here, grade=6.0, die="build")  # and so would every grade
    loop = make(random=1, labels=6, max_grade=None)
    loop.run()
    # the same frames, models and errors as where no grade is too high
    drawn = (here / "loop/round-001/to-label.xyz").read_text()
    other = (here / "graded/round-001/to-label.xyz").read_text()
    assert drawn == re.sub(r" grade=\S+", "", other) != other
    graded = make("graded", random=1, max_grade=1e9)
    lost = ["rank", "beyond", "cut"]
    assert loop.table.drop(lost).equals(graded.table.drop(lost), null_equal=True)
    assert loop.table.select(lost).null_count().row(0) == (2, 2, 2)
    assert not list(here.glob("loop/round-*/train/active.pt"))
    assert not list(here.glob("loop/round-*/grade/*.xyz"))
    listed = pl.read_csv(here / "loop/round-000/chosen.csv")
    assert listed["grade"].null_count() == len(listed) == 6
    assert "grade" not in (here / "loop/loop.log").read_text()
    # a target asks for unbroken runs alone
    target = {"energy": 1e3, "forces": 1e3}
    loop = make("target", random=1, max_grade=None, target=target, rounds=9)
    loop.run()
    assert loop.rounds_done == 2


def test_grades_can_be_left_out_and_come_back(here, in_process):
    make(random=1, max_grade=None, rounds=1).run()
    make(random=0.5, rounds=2).run()
    loop = make(random=1, max_grade=None, rounds=3)
    loop.run()
    assert loop.table["beyond"].to_list() == [None, 0, None]
    trained = [here / f"loop/round-00{k}/train/active.pt" for k in range(3)]
    assert [path.exists() for path in trained] == [False, True, False]
    # between the preparation of a grade step and its end
    for first, then in (({}, None), ({"max_grade": None}, 10.0)):
        folder = here / f"changed-{then}"
        loop = make(folder, random=1, rounds=1, **first)
        behave(here, die="grade")
        while not (folder / "round-000/grade/input.json").exists():
            try:
                loop.step()
            except CalculationFailed:
                break
        (folder / "round-000/grade/choice.json").unlink(missing_ok=True)
        shutil.rmtree(folder / "round-001", ignore_errors=True)
        behave(here)
        loop = make(folder, random=1, rounds=1, max_grade=then)
        loop.run()
        assert loop.table["beyond"].to_list() == [None if then is None else 0]


def test_random_frames_do_not_look_at_the_grade(here, in_process):
    drawn = {}
    for name, scale in (("low", 0.1), ("high", 2.0)):
        behave(here, grade=scale)
        loop = make(name, labels=8, random=0.5, rounds=1, max_grade=100)
        loop.run()
        kinds = [(f.info["kind"], f.info["run"], f.info["frame"]) for f in loop.frames()[4:]]  # fmt: skip
        drawn[name] = [k[1:] for k in kinds if k[0] == "random"]
        # nothing above mirap's threshold: only the random ones are labelled
        assert len(kinds) == (4 if name == "low" else 8)
        assert len(set(k[1:] for k in kinds)) == len(kinds)
    assert drawn["low"] == drawn["high"]


def test_the_cut_is_counted_and_keeps_the_loop_from_ending(here, in_process):
    behave(here, grade=6.0)  # 6, 12, 18: two of three frames are left
    target = {"energy": 1e3, "forces": 1e3}
    loop = make(target=target, labels=8, rounds=3)
    loop.run()
    assert loop.table["beyond"].to_list() == [3, 3, 3]
    assert loop.table["cut"].to_list() == pytest.approx([1 / 3] * 3)
    assert "last of 3" in (here / "loop/loop.log").read_text()
    # without a cut the same errors are good enough, twice in a row
    behave(here, grade=0.9)
    loop = make("other", target=target, labels=8, random=0.75, rounds=9)
    loop.run()
    assert loop.rounds_done == 2
    assert "within the target in two rounds" in (here / "other/loop.log").read_text()


def test_no_new_frame_ends_the_loop(here, in_process):
    behave(here, grade=0.1)
    loop = make(random=0, test=None)
    loop.run()
    assert loop.rounds_done == 1
    row = loop.table.row(0, named=True)
    assert row["labels"] == 0 and np.isnan(row["random_energy"])
    assert np.isnan(row["test_energy"])
    assert "found nothing new" in (here / "loop/loop.log").read_text()


# ---------------------------------------------------------------- the guard


def test_the_guard_ends_runs_and_keeps_what_was_before(here, in_process):
    box = NAMES["box"]

    def explore(model, start):
        kind = start.info["kind"]
        yield start
        # what the model computed on a frame is no label
        yield start.with_info(energy=1.0).with_columns(forces=np.ones((32, 3)))
        positions = start["positions"].copy()
        if kind == "close":
            positions[1] = positions[0] + [1.0, 0, 0]
        if kind == "nan":
            positions[3, 1] = np.nan
        if kind == "volume":
            yield start.with_box(start.box.matrix * 1.3, scale_positions=True)
        if kind == "hot":
            v = thermal_velocities(start, start.info["temperature"], seed=1)
            yield start.with_columns(velocities=v)
            yield start.with_columns(velocities=1.05 * v)
        if kind == "error":
            raise CalculationFailed("the energy is not finite")
        if kind == "nothing":
            return
        yield start.with_columns(positions=positions)
        yield start

    kinds = ("close", "nan", "volume", "hot", "error", "nothing", "good")
    starts = [box.with_info(kind=k, temperature=9900.0) for k in kinds]
    loop = make(explore=explore, starts=starts, rounds=1, labels=4)
    loop.run()
    ended = {}
    for i, name in enumerate(kinds):
        record = json.loads((here / f"loop/round-000/runs/{i:04d}.json").read_text())
        ended[name] = record["ended"]
        assert record["frames"] == {"good": 3, "hot": 2}.get(name, 1)
    assert "0.40 of the sum" in ended["close"]
    assert "below closest (0.5)" in ended["close"]
    assert "must be finite" in ended["nan"] and "2.20 times" in ended["volume"]
    hot = f"the atoms are at {9900 * 1.05**2:.0f} K, above hottest (10000 K)"
    assert ended["hot"] == hot
    assert ended["error"] == "CalculationFailed: the energy is not finite"
    assert ended["nothing"] is ended["good"] is None
    assert loop.table["broken"].to_list() == [5]
    with read_trajectory(here / "loop/round-000/runs/0000.xyz") as frames:
        assert "energy" not in frames[0].info
        assert "forces" not in frames[0].table.columns


@pytest.mark.parametrize("limit", [500.0, 10_000.0])
def test_a_run_ends_at_the_temperature_of_an_alloy(here, in_process, limit):
    # velocities of a known temperature for atoms of two masses, just below the
    # limit and just above it
    alloy = build_crystal("l1_2", 3.57, elements=("Ni", "Al"), repeat=2)

    def explore(model, start):
        yield start
        for share in (0.99, 0.999, 1.002, 0.5):
            v = thermal_velocities(start, share * limit, seed=start.info["seed"])
            yield start.with_columns(velocities=v)

    loop = make(
        explore=explore, starts=[alloy], hottest=limit, rounds=1,
        label=lambda: EAM.zhou(["Ni", "Al"]), atom_energies=None,
    )  # fmt: skip
    while not (here / "loop/round-000/runs/0000.json").exists():
        loop.step()
    record = json.loads((here / "loop/round-000/runs/0000.json").read_text())
    assert record["frames"] == 2
    told = f"the atoms are at {1.002 * limit:.0f} K, above hottest ({limit:.0f} K)"
    assert record["ended"] == told


def test_the_start_of_a_run_is_no_news(here, in_process):
    # dynamics give it first; it stays only where a run has nothing else
    box = NAMES["box"]
    loop = make(rounds=1, labels=9)
    loop.run()
    for f in loop.frames()[4:]:
        assert not np.array_equal(f["positions"], box["positions"])
        assert f.info["timestep"] == f.info["frame"] + 1
    loop = make("alone", rounds=1, explore=lambda model, start: [start])
    loop.run()
    assert loop.table["labels"].to_list() == [1]


def test_no_frame_at_all_is_an_error(here, in_process):
    def explore(model, start):
        raise InvalidParameter("pressur is not an argument")

    loop = make(explore=explore)
    with pytest.raises(CalculationFailed, match="pressur is not .*delete .*runs"):
        loop.run()

    loop = make("nothing", explore=lambda model, start: [])
    with pytest.raises(CalculationFailed, match="explore gave none"):
        loop.run()


# ---------------------------------------------------------------- labels


class Picky(EAM):
    """An EAM that fails on some frames."""

    fails: tuple = ()

    def compute(self, system, wanted=("energy", "forces"), **options):
        if system.info["id"] in self.fails:
            raise CalculationFailed("the field did not converge")
        return super().compute(system, wanted, **options)


def picky(*fails):
    calculator = EAM.zhou(["Ni"])
    calculator.__class__ = type("Picky", (Picky,), {"fails": fails})
    return calculator


def test_failed_labels_are_left_out(here, in_process):
    loop = make(label=lambda: picky(1), rounds=1)
    loop.run()
    path = here / "loop/round-000/labels/00001.failed"
    assert path.read_text() == "CalculationFailed: the field did not converge\n"
    assert len(loop.frames(0)) == 3
    assert loop.table["failed"].to_list() == [1]


def test_many_failed_labels_stop_the_loop(here, in_process):
    with pytest.raises(CalculationFailed, match="3 of the 6 labels .*not converge"):
        make(label=lambda: picky(0, 1, 2)).run()
    # deleted as the message says, they are computed again
    for path in (here / "loop/round-000/labels").glob("*.failed"):
        path.unlink()
    loop = make(label=lambda: picky(), rounds=1)
    loop.run()
    assert loop.rounds_done == 1


def test_nothing_to_train_on(here, in_process):
    settings = dict(initial=lambda: [NAMES["box"]] * 2, test=None)
    with pytest.raises(CalculationFailed, match="nothing to train on"):
        make(label=lambda: picky(0, 1), **settings).run()
    with pytest.raises(InvalidParameter, match="initial gave no frames"):
        make("none", initial=lambda: []).run()
    with pytest.raises(InvalidParameter, match="must be Systems, not int"):
        make("other", initial=lambda: [1]).run()


def test_an_item_that_kills_its_process_is_given_up(here, in_process):
    loop = make(rounds=1)
    while not (here / "loop/round-000/train/trained").exists():
        loop.step()
    for path in ("labels/00001", "runs/0001"):
        path = here / "loop/round-000" / path
        path.parent.mkdir(exist_ok=True)
        for old in path.parent.glob(f"{path.name}.*"):
            old.unlink()
        path.with_suffix(".started").write_text("a\nb\nc\n")
    # the label in a loop of its own, as this one is trained
    loop.run()
    record = json.loads((here / "loop/round-000/runs/0001.json").read_text())
    assert record == {"frames": 0, "ended": "started 3 times without a result"}
    assert loop.table["broken"].to_list() == [1]

    labels = here / "second/round-000/labels"
    labels.mkdir(parents=True)
    (labels / "00001.started").write_text("a\nb\nc\n")
    loop = make("second", rounds=1)
    loop.run()
    assert (labels / "00001.failed").read_text().startswith("started 3 times")
    assert not list((here / "second").rglob("*.started"))


@pytest.mark.parametrize(
    ("lines", "job", "restart", "given_up"),
    [
        # one job, preempted three times and queued again by Slurm
        (["t 7 0", "t 7 1", "t 7 2"], "7", "3", False),
        # and after its end: only its last start may have been the item's fault
        (["t 7 0", "t 7 1", "t 7 2"], None, None, False),
        (["t 7 0", "t 7 1", "t 8 0", "t 9 0"], "10", None, True),
        # processes that died one after the other in one interactive job
        (["t 7 0", "t 7 0", "t 7 0"], "7", None, True),
        (["t", "t", "t 7 0"], None, None, True),
        (["t", "t", "t 7 0"], "7", "1", False),
    ],
)
def test_a_preempted_job_is_not_counted_against_its_item(
    here, in_process, monkeypatch, lines, job, restart, given_up
):
    for name, value in (("SLURM_JOB_ID", job), ("SLURM_RESTART_COUNT", restart)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    labels = here / "loop/round-000/labels"
    labels.mkdir(parents=True)
    (labels / "00001.started").write_text("\n".join(lines) + "\n")
    make(rounds=1).run()
    assert (labels / "00001.failed").exists() == given_up
    assert (labels / "00001.xyz").exists() != given_up


def test_columns_and_information_pass_through(here, in_process):
    box = NAMES["box"]

    class Rich(type(picky())):
        def compute(self, system, wanted=("energy", "forces"), **options):
            result = super().compute(system, wanted, **options)
            info = {"dft": {"pseudopotentials": {"Ni": "abc"}}, "hessian": np.eye(3)}
            per_atom = {"magmoms": np.full(32, 0.6)}
            return result.__class__(
                energy=result.energy, forces=result.forces, virial=result.virial,
                volume=result.volume, per_atom=per_atom, info=info,
            )  # fmt: skip

    def rich():
        calculator = EAM.zhou(["Ni"])
        calculator.__class__ = Rich
        return calculator

    loop = make(
        label=rich, rounds=1, initial=lambda: [box, box.with_info(near=True)],
        weight=lambda f: 20 if f.info.get("near") else 1,
    )  # fmt: skip
    loop.run()
    with read_trajectory(here / "loop/round-000/train/train.xyz") as frames:
        assert [f.info["weight"] for f in frames] == [1, 20]
        np.testing.assert_array_equal(frames[0]["magmoms"], 0.6)
        assert np.size(frames[0].info["hessian"]) == 9
        assert frames[0].info["dft"]["pseudopotentials"] == {"Ni": "abc"}


# ---------------------------------------------------------------- settings


def test_what_must_not_change(here, in_process):
    make(rounds=1).run()
    with pytest.raises(InvalidParameter, match="atom_energies were"):
        make(atom_energies=None).run()
    with pytest.raises(InvalidParameter, match="cutoff was .* and is"):

        def other():
            calculator = EAM.zhou(["Ni", "Al"])
            return calculator

        make(label=other, rounds=2).run()
    # nothing was labelled by it, and the loop goes on with the first
    make(rounds=2).run()
    assert make().rounds_done == 2


def test_two_pseudopotentials_are_refused(here, in_process):
    loop = make()
    while not (here / "loop/round-000/labels").exists():
        loop.step()
    for i, name in enumerate(("one", "two")):
        path = here / f"loop/round-000/labels/{i:05d}.xyz"
        record = {"pseudopotentials": {"Ni": name}}
        write(path, _read(path).with_info(dft=record))
    with pytest.raises(InvalidParameter, match="two pseudopotentials of Ni"):
        loop.run()


def test_atom_energies_of_every_element(here, in_process):
    with pytest.raises(InvalidParameter, match="atom_energies has no Ni"):
        make(atom_energies={"Cu": 1.0}).run()


def test_settings_are_told_apart():
    a = active._settings(EAM.zhou(["Ni"]))
    assert a["calculator"] == "EAM" and "path" in a
    holder = types.SimpleNamespace(
        encut=np.float64(3), mesh=(1, 2), _own=1, directory="x", kind=object(),
        path=Path("a"), radii=np.arange(2), names={"b", "a"}, map={1: None},
    )  # fmt: skip
    assert active._settings(holder) == {
        "calculator": "SimpleNamespace", "encut": 3.0, "mesh": [1, 2],
        "kind": "object", "path": "a", "radii": [0, 1], "names": ["a", "b"],
        "map": {"1": None},
    }  # fmt: skip


def _one():
    return build_crystal("fcc", 3.52, elements="Ni")


@pytest.mark.parametrize(
    "changed, message",
    [
        ({"starts": []}, "starts must be"),
        ({"starts": [1]}, "starts must be"),
        ({"label": 3}, "label must be a function"),
        ({"weight": 3}, "weight must be a function"),
        ({"labels": 0}, "labels must be 1 or more"),
        ({"rounds": 1.5}, "rounds must be 1 or more"),
        ({"steps": 0}, "steps must be 1 or more"),
        ({"random": 1.5}, "random must be from 0 to 1"),
        ({"closest": 0}, "closest must be positive"),
        ({"hottest": -1.0}, "hottest must be positive"),
        ({"max_grade": float("nan")}, "max_grade must be positive"),
        ({"max_grade": None}, "with random below 1 frames are chosen by them"),
        ({"target": {"virial": 1.0}}, "target must hold"),
        ({"target": {"energy": 0.0}}, "target must hold"),
        ({"target": {"energy": 1.0}, "random": 0}, "needs random frames"),
        ({"target": {"energy": 1.0}, "starts": [_one()]}, "needs two starts"),
        (
            {"train": {"train": {"valid_ratio": 0}}, "mirap": None, "random": 1},
            "valid_ratio must be above 0",
        ),
        ({"slurm": "gpu.sh"}, "slurm must be a Slurm"),
        ({"train": "nowhere.toml"}, "no input file nowhere.toml"),
    ],
)
def test_wrong_parameters(here, changed, message):
    with pytest.raises(InvalidParameter, match=message):
        make(**changed)


def test_the_input_of_mirap(here, in_process):
    path = here / "input.toml"
    path.write_text("[train]\nepochs = 3\nresume = true\n")
    with pytest.raises(InvalidParameter, match="must not give epochs, resume"):
        make()
    path.write_text("[train\n")
    with pytest.raises(InvalidParameter, match="is not TOML"):
        make()
    # a universal model that is tuned: no [model], and init_from as it is
    text = '[train]\ninit_from = "mirap-m-omat.pt"\nvalid_ratio = 0.5\nbatch_atoms = 16'
    path.write_text(text)
    make("tuned", rounds=1).run()
    given = tomllib.loads((here / "tuned/round-000/train/input.toml").read_text())
    assert list(given) == ["train"]
    assert given["train"]["init_from"] == "mirap-m-omat.pt"
    # 128 atoms, half held out, 16 a step: 4 steps an epoch
    assert given["train"]["epochs"] == 3
    # no table [train] at all, and one the loop cannot add to
    path.write_text('[model]\npreset = "S"\n')
    make("bare", rounds=1).run()
    given = tomllib.loads((here / "bare/round-000/train/input.toml").read_text())
    assert given["model"] == {"preset": "S"}
    path.write_text('[model]\nnote = """\n[train]\n"""\n[train]\nbatch_size = 4\n')
    with pytest.raises(InvalidParameter, match="on a line of its own"):
        make("quoted", rounds=1).run()
    path.write_text("train = {batch_size = 4}\n")
    with pytest.raises((InvalidParameter, tomllib.TOMLDecodeError)):
        make("inline", rounds=1).run()


# ---------------------------------------------------------------- mirap


def test_a_training_that_stops_early_goes_on(here, in_process):
    behave(here, epochs=2)  # as max_hours does, with exit status 0
    loop = make(rounds=1)
    loop.run()
    log = (here / "loop/loop.log").read_text()
    assert log.count("not at its last epoch yet") == 2  # 10 / 1.8 steps: 6 epochs
    assert mirap_steps.last_epoch(here / "loop/round-000/train") == 6


def test_the_files_of_mirap_1_1(here, in_process):
    make("old").run()
    behave(here, version="1.1", epochs=2)
    loop = make()
    loop.run()
    # the same loop as with mirap 1.0, which has none of these files
    assert loop.table.equals(make("old").table, null_equal=True)
    train = here / "loop/round-000/train"
    assert mirap_steps.read_result(train)["epoch"] == 6
    assert not (here / "old/round-000/train/result.json").exists()
    log = (here / "loop/loop.log").read_text()
    assert log.count("round 0, train: not at its last epoch") == 2
    assert "validation errors 3.1 meV/atom and 45 meV/Å" in log
    assert "active set did not converge: grades of its own training frames reach 1.3" in log  # fmt: skip
    # the model of mirap is whole, and not exported again
    output = (here / "loop/round-000/jobs/train.out").read_text()
    assert "export" not in output
    output = (here / "loop/round-000/jobs/grade.out").read_text()
    assert "--out-report" in output and "--out-grades" in output


def test_how_a_training_ended(tmp_path):
    (tmp_path / "input.toml").write_text("[train]\nepochs = 3\n")
    header = "# mirap loss.out 3\n# epoch lr loss\n"
    for text, epoch in ((header, 0), (header + "2 1 1\n", 2), (header + "3 1 1\n", 3)):
        (tmp_path / "loss.out").write_text(text)
        assert mirap_steps.last_epoch(tmp_path) == epoch
        assert mirap_steps.finished(tmp_path) is (epoch == 3)
    assert mirap_steps.training_notes(tmp_path) == []
    # result.json is believed, whatever loss.out says
    result = {"finished": False, "epoch": 2, "epochs": 3, "stopped": "max_hours"}
    (tmp_path / "result.json").write_text(json.dumps(result | {"errors": None}))
    assert mirap_steps.finished(tmp_path) is False
    assert mirap_steps.training_notes(tmp_path) == []
    # held out frames without labels have no errors
    errors = {"errors": {"valid": {"E_rmse": None, "F_rmse": 1.0}}}
    (tmp_path / "result.json").write_text(json.dumps(result | errors))
    assert mirap_steps.training_notes(tmp_path) == []
    (tmp_path / "result.json").write_text(json.dumps(result | {"finished": True}))
    (tmp_path / "loss.out").unlink()
    assert mirap_steps.last_epoch(tmp_path) == 0
    assert mirap_steps.finished(tmp_path) is True


def test_a_whole_training_is_not_repeated(tmp_path, monkeypatch):
    # killed after mirap wrote result.json
    ran = []

    def run(words):
        ran.append(words[1])
        if words[1] == "export":
            Path(words[3]).write_text("model")

    monkeypatch.setattr(mirap_steps, "_run", run)
    result = {"finished": True, "lammps_error": None}
    (tmp_path / "result.json").write_text(json.dumps(result))
    mirap_steps.train(tmp_path, "mirap")
    assert ran == [] and (tmp_path / "trained").exists()
    # a model file that mirap could not write is asked for, to see why
    (tmp_path / "result.json").write_text(json.dumps(result | {"lammps_error": "why"}))
    mirap_steps.train(tmp_path, "mirap")
    assert ran == ["export"]


def test_an_element_without_training_atoms(here, in_process):
    # an infinite grade, not an error: its first frame is labelled next
    box, cobalt = NAMES["box"], build_crystal("fcc", 3.54, elements="Co", repeat=2)
    loop = make(
        starts=[s.with_info(temperature=100.0) for s in (box, cobalt)],
        label=lambda: EAM.zhou(["Ni", "Co"]), rounds=1, labels=6, random=0.5,
        atom_energies=None,
    )  # fmt: skip
    loop.run()
    new = [f for f in loop.frames() if "Co" in f["element"]]
    assert [(f.info["frame"], f.info["grade"]) for f in new] == [(0, np.inf)]
    row = loop.table.row(0, named=True)
    assert row["beyond"] == 1 and row["failed"] == 0 and np.isfinite(row["rank"])


def test_an_error_of_mirap_shows_its_output(here, in_process):
    behave(here, die="train")
    with pytest.raises(CalculationFailed, match="a bad argument"):
        make().run()
    # corrected, the new input is used, as nothing was trained with the old
    behave(here)
    (here / "input.toml").write_text(INPUT + "lr = 1e-4\n")
    make(rounds=1).run()
    assert "lr = 1e-4" in (here / "loop/round-000/train/input.toml").read_text()
    with pytest.raises(InvalidParameter, match="nowhere is not found"):
        make("other", mirap="nowhere").run()


# ---------------------------------------------------------------- killed


class Killed(BaseException):
    pass


@pytest.mark.parametrize(
    "settings", [{"max_grade": 2.0}, {"max_grade": None, "random": 1}]
)
def test_killed_at_every_rename(here, in_process, monkeypatch, settings):
    """Every file comes into place by a rename. The loop dies before and after
    each of them and is started again; it must end with the same files."""
    make(**settings).run()
    reference = files_of(here / "loop")
    (here / "loop").rename(here / "reference")
    assert die_at_every_rename(monkeypatch, lambda: make(**settings).run()) > 50
    check_same(here / "loop", reference)


def die_at_every_rename(monkeypatch, run):
    """Runs until it ends, killed before and after the first rename to each file:
    how often it died."""
    seen = {}
    replace = os.replace

    def dying(source, target):
        name = str(target)
        seen[name] = seen.get(name, 0) + 1
        if seen[name] == 1:
            raise Killed
        replace(source, target)
        if seen[name] == 2:
            raise Killed

    monkeypatch.setattr(os, "replace", dying)
    deaths = 0
    while True:
        try:
            run()
            break
        except Killed:
            deaths += 1
            assert deaths < 1000
    monkeypatch.undo()
    assert len(seen) > 35
    return deaths


def test_really_killed(here):
    """The same with processes and SIGKILL, at times nobody chose."""
    script = SCRIPT + "\nActiveLearning('loop', **settings()).run()\n"
    (here / "script.py").write_text(script)
    words = [sys.executable, "script.py"]
    assert subprocess.run(words, capture_output=True).returncode == 0
    reference = files_of(here / "loop")
    (here / "loop").rename(here / "reference")
    kills = 0
    # from the time the imports take, in time long enough for the longest step
    # of a slow machine
    for k in range(200):
        process = subprocess.Popen(
            words,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        first = process.stdout.readline()
        if not first:
            assert process.wait() == 0, process.stderr.read().decode()
        else:
            time.sleep(0.02 + 0.13 * (k % 5) + 0.02 * k)
        ended = process.poll()
        if ended is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
                kills += 1
            except (ProcessLookupError, PermissionError):
                # it ended since the poll; macOS refuses to signal it then
                ended = process.wait(timeout=60)
        process.communicate()
        if ended == 0:
            break
    assert kills >= 3
    check_same(here / "loop", reference)


def test_one_loop_in_a_folder(here, in_process, monkeypatch):
    loop = make()
    loop.step()
    lock = here / "loop/lock"
    assert not lock.exists()
    # alive on this machine, gone, on another one, old
    lock.write_text(f"{socket.gethostname()} {os.getpid()}\n")
    with pytest.raises(InvalidParameter, match="another process works on this loop"):
        make().step()
    lock.write_text("elsewhere 1\n")
    with pytest.raises(InvalidParameter, match="elsewhere 1"):
        make().step()
    os.utime(lock, (time.time() - 3600,) * 2)
    make().step()
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    lock.write_text(f"{socket.gethostname()} {gone.pid}\n")
    make().step()
    assert not lock.exists()
    lock.write_text("half")
    with pytest.raises(InvalidParameter, match="half"):
        make().step()
    lock.write_text(f"{socket.gethostname()} 1\n")  # a process of somebody else
    with pytest.raises(InvalidParameter, match="another process"):
        make().step()
    lock.unlink()
    # the file is kept young while a loop works
    monkeypatch.setattr(active._Lock, "_Lock__RENEW", 0.01)
    with active._Lock(here / "loop"):
        os.utime(lock, (1.0, 1.0))
        end = time.time() + 5
        while lock.stat().st_mtime < 2 and time.time() < end:
            time.sleep(0.01)
        assert lock.stat().st_mtime > 2
        lock.unlink()
        time.sleep(0.05)
    # made between the look and the opening
    monkeypatch.setattr(Path, "exists", lambda path: False)
    lock.write_text("x")
    with pytest.raises(InvalidParameter, match="just now"):
        active._Lock(here / "loop").__enter__()


# ---------------------------------------------------------------- Slurm


class Cluster:
    """The queue of the stand-in: the tests decide what becomes of its jobs."""

    def __init__(self, folder):
        self.folder = folder
        for name in ("queue", "history"):
            (folder / name).mkdir()
        self.foreign = ["train", "mdapy", "mdapy-00000000-000-label-1", "mdapy-x"]
        for i, name in enumerate(self.foreign):
            job = {"id": i, "name": name, "tasks": 0}
            (folder / "queue" / f"foreign{i}.json").write_text(json.dumps(job))

    def jobs(self):
        found = [
            json.loads(p.read_text())
            for p in sorted((self.folder / "queue").glob("[0-9]*.json"))
        ]
        return found

    def leave(self, job):
        (self.folder / "queue" / f"{job['id']}.json").unlink()

    def execute(self, job, task):
        environment = dict(os.environ)
        if job["tasks"]:
            environment["SLURM_ARRAY_TASK_ID"] = str(task)
        output = job["output"].replace("%a", str(task))
        with open(output, "w") as out:
            words = ["bash", job["script"]]
            return subprocess.run(
                words, env=environment, stdout=out, stderr=subprocess.STDOUT
            ).returncode

    def work(self):
        """Runs and ends every job of the loop in the queue."""
        done = []
        for job in self.jobs():
            for task in range(max(job["tasks"], 1)):
                done.append(self.execute(job, task))
            self.leave(job)
        return done

    def names(self):
        return [
            json.loads(p.read_text())["name"]
            for p in sorted(
                (self.folder / "history").glob("*"), key=lambda p: int(p.name)
            )  # fmt: skip
        ]

    def flag(self, name, on=True):
        path = self.folder / name
        path.touch() if on else path.unlink()

    def calls(self, program):
        lines = (self.folder / "calls.log").read_text().splitlines()
        return [c for c in map(json.loads, lines) if c[0] == program]


JOB = """\
#!/bin/bash
#SBATCH --time=01:00:00
{command}
"""


@pytest.fixture
def cluster(here, monkeypatch):
    for name in ("sbatch", "squeue", "scancel"):
        program(here / "bin" / name, STUBS / "slurm_stub.py", name)
    (here / "bin" / "python").symlink_to(shutil.which("false"))  # not to be used
    (here / "bin" / "python").unlink()
    (here / "bin" / "python").write_text(f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    (here / "bin" / "python").chmod(0o755)
    monkeypatch.setenv("PATH", f"{here / 'bin'}:{os.environ['PATH']}")
    for name in ("gpu.sh", "cpu.sh"):
        (here / name).write_text(JOB)
    ending = "ActiveLearning('loop', **settings(slurm=Slurm(explore='cpu.sh', "
    ending += "tasks={'explore': 2, 'label': 3}, poll=0))).run()\n"
    (here / "script.py").write_text(SCRIPT + ending + "print('AFTER THE LOOP')\n")
    main = types.ModuleType("__main__")
    main.__file__ = str(here / "script.py")
    monkeypatch.setitem(sys.modules, "__main__", main)
    monkeypatch.setattr(sys, "argv", ["script.py", "an argument"])
    return Cluster(here / "bin")


def on_cluster(**changed):
    given = {"tasks": {"explore": 2, "label": 3}, "poll": 0, "explore": "cpu.sh"}
    return make(slurm=Slurm(**given), **changed)


def drive(loop, cluster, passes=60):
    for _ in range(passes):
        if loop.step():
            return
        cluster.work()
    raise AssertionError("the loop does not end")


def test_the_loop_with_jobs(here, cluster):
    make("alone").run()
    alone = make("alone")
    loop = on_cluster()
    drive(loop, cluster)
    # the same results as without jobs
    for name, content in files_of(here / "alone").items():
        if "input.toml" not in name:
            assert (here / "loop" / name).read_bytes() == content, name
    assert loop.table.equals(alone.table, null_equal=True)
    # one job for each step, and none twice
    steps = [name.split("-", 2)[2] for name in cluster.names()]
    assert steps == [
        "000-start-1", "000-label-1", "000-train-1", "000-explore-1", "000-grade-1",
        "001-label-1", "001-train-1", "001-explore-1", "001-grade-1", "002-label-1",
    ]  # fmt: skip
    # the scripts of the user, with one line replaced
    text = (here / "loop/round-000/jobs/label-1.sh").read_text()
    head, _, command = text.rstrip().rpartition("\n")
    assert head + "\n{command}\n" == JOB
    assert command.endswith(f"python {here / 'script.py'} 'an argument'")
    # what follows run() in the script does not run in a job
    outputs = [p.read_text() for p in here.glob("loop/round-*/jobs/*.out")]
    assert len(outputs) > 10 and not any("AFTER" in text for text in outputs)
    # the array is the only thing asked for beyond the script
    options = {a.split("=")[0] for call in cluster.calls("sbatch") for a in call[1:-1]}
    assert options == {"--parsable", "--job-name", "--output", "--array"}


def on_cluster_own(**changed):
    given = {"tasks": {"explore": 2, "label": 3}, "poll": 0, "explore": "cpu.sh"}
    return make_own(slurm=Slurm(**given), **changed)


@pytest.fixture
def own_script(here, cluster):
    """The script of a user who names no mirap."""
    text = SCRIPT + OWN + "ActiveLearning('loop', **own(slurm=Slurm(explore='cpu.sh', "
    text += "tasks={'explore': 2, 'label': 3}, poll=0))).run()\n"
    (here / "script.py").write_text(text)
    return here / "script.py"


@pytest.mark.parametrize("graded", [False, True])
def test_train_mirap_in_jobs(here, cluster, processor, own_script, graded):
    options = {"max_grade": 10} if graded else {}
    if graded:
        script = own_script.read_text().replace("**own(", "**own(max_grade=10, ")
        own_script.write_text(script)
    make_own("alone", **options).run()
    loop = on_cluster_own(**options)
    while not any("train" in name for name in cluster.names()):
        cluster.work()
        loop.step()
    # one job, no array, of the script of the training, with this script again
    (job,) = cluster.jobs()
    assert job["tasks"] == 0
    text = (here / "loop/round-000/jobs/train-1.sh").read_text()
    part = f"MDAPY_ACTIVE_LEARNING={here / 'loop'}:0/train-1"
    assert text.endswith(f"env {part} python {own_script} 'an argument'\n")
    # at the time limit: the next job goes on from the checkpoint
    train = here / "loop/round-000/train"
    kill = "import os, signal\nfrom mdapy.mlip._mirap_training import _Training\n"
    kill += "def late(*_): os.kill(os.getpid(), signal.SIGKILL)\n"
    good = own_script.read_text()
    kill += "_Training._Training__end = late\n"
    own_script.write_text(kill + good)
    assert cluster.execute(job, 0) != 0
    own_script.write_text(good)
    assert (train / "mirap.txt").exists() and not (train / "trained").exists()
    with pytest.raises(InvalidParameter, match="round -1 is not trained"):
        loop.model()  # the file is there, and is not the model yet
    cluster.leave(job)
    drive(loop, cluster)
    assert "resume  after epoch" in (train / "train.log").read_text()
    names = [name.split("-", 2)[2] for name in cluster.names()]
    assert [n for n in names if "train" in n] == [
        "000-train-1", "000-train-2", "001-train-1",
    ]  # fmt: skip
    expected = ["000-grade-1", "001-grade-1"] if graded else []
    assert [n for n in names if "grade" in n] == expected
    alone = make_own("alone", **options)
    assert loop.table.equals(alone.table, null_equal=True)
    assert Path(loop.model()).read_bytes() == Path(alone.model()).read_bytes()


def test_a_job_that_needs_too_much_memory(here, cluster, own_script):
    good = own_script.read_text()
    full = "import mdapy.mlip._active as active\ndef full(*a, **b):\n"
    full += (
        "    raise MemoryError('the GPU ran out of memory: take fewer atoms a step')\n"
    )
    own_script.write_text(good.replace("ActiveLearning('loop'", full + "active.train_mirap = full\nActiveLearning('loop'"))  # fmt: skip
    loop = on_cluster_own(rounds=1)
    message = (
        "^round 0, train: a job failed: MemoryError: the GPU .* fewer atoms a step$"
    )
    with pytest.raises(CalculationFailed, match=message):
        drive(loop, cluster)
    assert "fewer atoms a step" in (here / "loop/loop.log").read_text()
    own_script.write_text(good)
    drive(loop, cluster)
    assert loop.rounds_done == 1


def test_no_job_for_grades_that_nobody_asks_for(here, cluster):
    drive(on_cluster(rounds=2, random=1, max_grade=None), cluster)
    steps = [name.split("-", 2)[2] for name in cluster.names()]
    assert steps == [
        "000-start-1", "000-label-1", "000-train-1", "000-explore-1",
        "001-label-1", "001-train-1", "001-explore-1", "002-label-1",
    ]  # fmt: skip


def test_run_waits_for_the_jobs(here, cluster, monkeypatch):
    waits = []
    real = time.sleep

    def sleep(seconds):
        if seconds:  # of subprocess, while a command takes long
            return real(seconds)
        waits.append(seconds)
        cluster.work()

    monkeypatch.setattr(active.time, "sleep", sleep)
    loop = on_cluster(rounds=1)
    loop.run()
    assert loop.rounds_done == 1 and waits


def test_a_script_started_again_says_what_it_waits_for(here, cluster, capsys):
    on_cluster().step()  # submits, and is killed
    loop = on_cluster()
    capsys.readouterr()
    loop.step()
    loop.step()
    said = capsys.readouterr().out
    assert said == f"round 0, start: waits for the job {cluster.names()[0]}\n"


def test_jobs_of_others_are_never_touched(here, cluster):
    # foreign jobs are in the queue all the time, some with names much like ours:
    # they are neither waited for nor cancelled, and all are there at the end
    drive(on_cluster(rounds=1), cluster)
    assert sorted(j["name"] for j in map(json.loads, (p.read_text() for p in (here / "bin/queue").glob("*")))) == sorted(cluster.foreign)  # fmt: skip
    assert cluster.calls("scancel") == []
    ours = hashlib.sha1(str(here / "loop").encode()).hexdigest()[:8]
    assert all(name.startswith(f"mdapy-{ours}-") for name in cluster.names())
    # what the loop learns of the queue holds no name but its own
    slurm = Slurm(explore="cpu.sh")
    assert slurm._queued(f"mdapy-{ours}-") == (set(), "")
    # a second loop in another folder does not take them for its own
    other = make("other", slurm=Slurm(poll=0), rounds=1)
    other.step()
    assert len(cluster.jobs()) == 1
    loop = on_cluster(rounds=2)
    loop.step()
    assert len(cluster.jobs()) == 2


def test_lost_jobs_are_replaced(here, cluster):
    loop = on_cluster(rounds=1)
    loop.step()
    cluster.work()
    loop.step()  # labels: 6 items in 3 tasks
    (job,) = cluster.jobs()
    assert cluster.execute(job, 1) == 0
    loop.step()
    assert len(cluster.names()) == 2  # still in the queue
    cluster.leave(job)
    loop.step()  # gone: the file system may be late, so one more look
    assert len(cluster.names()) == 2
    loop.step()
    record = json.loads((here / "loop/round-000/jobs/label-2.json").read_text())
    assert record["items"] == [0, 2, 3, 5]  # those of task 1 are there
    assert "ended before its work" in (here / "loop/loop.log").read_text()
    # requeued after it was preempted: what is there is not computed again
    (job,) = cluster.jobs()
    cluster.execute(job, 0)
    path = here / "loop/round-000/labels/00000.xyz"
    before = path.stat().st_mtime_ns
    assert cluster.execute(job, 0) == 0
    assert path.stat().st_mtime_ns == before
    drive(loop, cluster)
    assert loop.rounds_done == 1


def test_a_late_file_costs_no_job(here, cluster):
    loop = on_cluster(rounds=1)
    loop.step()
    cluster.work()
    path = here / "loop/initial.xyz"
    path.rename(here / "late")
    loop.step()
    (here / "late").rename(path)
    loop.step()
    assert [n[-7:] for n in cluster.names()] == ["start-1", "label-1"]


def test_a_waiting_job_costs_nothing(here, cluster, monkeypatch):
    # looks at the queue while a training waits do not write its files again
    loop = on_cluster(rounds=1)
    while not any("train" in name for name in cluster.names()):
        cluster.work()
        loop.step()
    path = here / "loop/round-000/train/train.xyz"
    before = path.stat().st_mtime_ns
    monkeypatch.setattr(loop, "_ActiveLearning__labelled", None)
    for _ in range(3):
        assert loop.step() is False
    assert path.stat().st_mtime_ns == before


def test_a_queue_that_does_not_answer(here, cluster, capsys):
    loop = on_cluster(rounds=1)
    cluster.flag("silent")
    for _ in range(3):
        assert loop.step() is False
    assert cluster.names() == []
    cluster.flag("silent", False)
    loop.step()
    cluster.leave(cluster.jobs()[0])
    cluster.flag("silent")
    for _ in range(3):
        loop.step()
    assert len(cluster.names()) == 1
    assert capsys.readouterr().out.count("Unable to contact controller") == 1


def test_a_refused_job_is_submitted_later(here, cluster, capsys):
    loop = on_cluster(rounds=1)
    cluster.flag("refuse")
    for _ in range(5):  # more often than jobs may fail
        loop.step()
    assert capsys.readouterr().out.count("QOSMaxSubmitJobPerUserLimit") == 1
    cluster.flag("refuse", False)
    drive(loop, cluster)
    assert cluster.names()[0].endswith("start-1")


def test_a_job_whose_number_was_lost_is_found_by_its_name(here, cluster, monkeypatch):
    loop = on_cluster(rounds=1)
    cluster.flag("lose")
    loop.step()
    cluster.flag("lose", False)
    for _ in range(3):
        loop.step()
    assert len(cluster.names()) == 1
    cluster.work()
    # killed between sbatch and the note of its number
    real = slurm_module.Slurm._submit

    def submit(*args):
        real(*args)
        raise Killed

    monkeypatch.setattr(slurm_module.Slurm, "_submit", submit)
    with pytest.raises(Killed):
        loop.step()
    monkeypatch.setattr(slurm_module.Slurm, "_submit", real)
    for _ in range(3):
        on_cluster(rounds=1).step()
    assert [n[-7:] for n in cluster.names()] == ["start-1", "label-1"]
    drive(loop, cluster)
    assert len(cluster.names()) == 6


def test_jobs_that_do_nothing_stop_the_loop(here, cluster):
    (here / "gpu.sh").write_text(JOB.replace("{command}", "echo no such module\n#{command}"))  # fmt: skip
    loop = on_cluster(rounds=1)
    with pytest.raises(CalculationFailed, match="3 jobs ended and did .*\n.*module"):
        drive(loop, cluster)
    assert len(cluster.names()) == 4  # the start, and three times the labels
    # corrected, the same loop goes on
    (here / "gpu.sh").write_text(JOB)
    drive(loop, cluster)
    assert loop.rounds_done == 1


def test_a_training_across_many_jobs(here, cluster):
    behave(here, epochs=1)
    loop = on_cluster(rounds=1)
    drive(loop, cluster)
    assert sum("train" in name for name in cluster.names()) == 6
    # one that stands still does not go on for ever
    behave(here, die="grade")
    with pytest.raises(CalculationFailed, match="round 1, grade: 3 jobs"):
        drive(on_cluster(rounds=2), cluster)


def test_errors_of_jobs_reach_the_user(here, cluster):
    good = (here / "script.py").read_text()
    (here / "script.py").write_text(good.replace('state["temperature"]', "nonsense"))
    loop = on_cluster(rounds=1)
    with pytest.raises(CalculationFailed, match="(?s)explore: a job failed.*NameError"):
        drive(loop, cluster)
    assert not list(here.glob("loop/**/*.error"))
    assert not list(here.glob("loop/**/*.started"))
    # another calculator: found in the job, before it computes
    (here / "script.py").write_text(good.replace('EAM.zhou(["Ni"])', 'EAM.zhou(["Ni", "Al"])'))  # fmt: skip
    with pytest.raises(InvalidParameter, match="labels of two kinds"):
        drive(loop, cluster)
    assert not list(here.glob("loop/round-001/labels/*"))
    (here / "script.py").write_text(good)
    drive(loop, cluster)
    assert loop.rounds_done == 1


def test_the_part_of_a_job(here, cluster, monkeypatch, capsys):
    loop = on_cluster(rounds=1)
    loop.step()
    variable = "MDAPY_ACTIVE_LEARNING"
    # the job of another loop in the same script: nothing to do here
    (here / "other").mkdir()
    monkeypatch.setenv(variable, f"{here / 'other'}:0/start-1")
    calls = len(cluster.calls("squeue"))
    assert loop.run() is None and loop.step() is True
    assert len(cluster.calls("squeue")) == calls  # it does not begin to watch
    assert "not of" in capsys.readouterr().out
    monkeypatch.setenv(variable, f"{here / 'loop'}:0/start-1")
    for task in (0, 1):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(task))
        with pytest.raises(SystemExit) as ended:
            loop.run()
        assert ended.value.code == 0
    assert (here / "loop/initial.xyz").exists() and (here / "loop/test.xyz").exists()
    monkeypatch.delenv(variable)
    cluster.leave(cluster.jobs()[0])
    loop.step()
    monkeypatch.setenv(variable, f"{here / 'loop'}:0/label-1")
    loop.label = lambda: 1 / 0
    with pytest.raises(ZeroDivisionError):
        loop.step()
    told = json.loads((here / "loop/round-000/jobs/label-1.1.error").read_text())
    assert told["invalid"] is False and "ZeroDivisionError" in told["text"]

    def full():
        raise MemoryError("the GPU ran out of memory")

    loop.label = full
    with pytest.raises(MemoryError):
        loop.step()
    told = json.loads((here / "loop/round-000/jobs/label-1.1.error").read_text())
    assert told["text"] == "MemoryError: the GPU ran out of memory"


def test_a_loop_with_jobs_needs_a_script(here, cluster, monkeypatch):
    monkeypatch.delattr(sys.modules["__main__"], "__file__")
    with pytest.raises(InvalidParameter, match="write it into a file"):
        on_cluster().step()


def test_the_environment_of_mirap(here, cluster):
    # a mirap in no folder: the Python that the job script activates
    loop = on_cluster(rounds=1, mirap="mirap")
    drive(loop, cluster)
    text = (here / "loop/round-000/jobs/train-1.sh").read_text()
    steps = here / "loop/mirap_steps.py"
    assert f"\npython {steps} train {here / 'loop/round-000/train'} mirap\n" in text
    text = (here / "loop/round-000/jobs/grade-1.sh").read_text()
    assert " grade " in text


def test_slurm_parameters(here, cluster, monkeypatch):
    assert repr(Slurm(tasks=2)) == (
        "Slurm(explore='gpu.sh', label='gpu.sh', train='gpu.sh', "
        "tasks={'explore': 2, 'label': 2}, poll=300)"
    )
    assert Slurm(tasks={"label": 4}).tasks == {"explore": 1, "label": 4}
    for changed, message in (
        ({"tasks": 0}, "tasks must be"),
        ({"tasks": {"train": 2}}, "tasks must be"),
        ({"poll": -1}, "poll must not"),
        ({"train": "nowhere.sh"}, "train: there is no job script nowhere.sh"),
        ({"label": "input.toml"}, "no line with {command}"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            Slurm(**changed)
    # the variables of the job the loop runs in are not for the jobs it submits
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "1")
    monkeypatch.setenv("SLURM_CONF", "/etc/slurm.conf")
    monkeypatch.setenv("SLURM_CONF_SERVER", "slurmctl")  # where it is the only one
    status, out, _ = slurm_module._command(["env"])
    names = {line.partition("=")[0] for line in out.splitlines()}
    assert status == 0 and {"SLURM_CONF", "SLURM_CONF_SERVER"} <= names
    assert "SLURM_MEM_PER_CPU" not in names
    with pytest.raises(InvalidParameter, match="nowhere is not found"):
        slurm_module._command(["nowhere"])

    def late(*args, **options):
        raise subprocess.TimeoutExpired("squeue", 120)

    monkeypatch.setattr(subprocess, "run", late)
    queued, why = Slurm()._queued("mdapy")
    assert queued is None and "no answer in 120 s" in why


# ---------------------------------------------------------------- mirap itself


def test_one_round_with_mirap(here):
    """The commands and the files of the real mirap, on the processor."""
    pytest.importorskip("mirap")
    mirap = Path(sys.executable).with_name("mirap")
    if not mirap.exists():
        pytest.skip("the command mirap is not beside Python")
    (here / "input.toml").write_text(
        '[model]\npreset = "S"\ntype_names = ["Ni"]\nmole_experts = false\n'
        "cutoff_radial = 5.0\ncutoff_angular = 4.0\n\n"
        "[train]\nvalid_ratio = 0.2\nbatch_size = 4\nlr = 1e-3\n"
        'device = "cpu"\ncompile = false\n'
    )
    box = NAMES["box"]
    loop = make(
        mirap=str(mirap), rounds=1, steps=20, labels=6, random=0.34,
        initial=lambda: perturb(box, 30, displacement=0.1, strain=0.02, seed=0),
    )  # fmt: skip
    loop.run()
    row = loop.table.row(0, named=True)
    assert row["frames"] == 30 and row["labels"] >= 2
    assert np.isfinite(row["random_forces"]) and np.isfinite(row["test_forces"])
    assert MIRAP(loop.model()).elements == ("Ni",)
    kinds = [f.info["kind"] for f in loop.frames()]
    assert kinds.count("random") == 2
