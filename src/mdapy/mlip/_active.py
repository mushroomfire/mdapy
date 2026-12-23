# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Active learning: a potential that finds the frames it needs, in rounds of
labels, training and molecular dynamics.

The state of a loop is the files of its folder and nothing else. A file is
written under another name and renamed, so that a file which is there is whole,
and a step whose files are there is done. Everything a step does follows from the
files before it, so that a step done twice gives the same files.
"""

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import tomllib
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mdapy.calculators import MIRAP
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter, MdapyError
from mdapy.io import read, read_trajectory, write
from mdapy.io._files import open_output
from mdapy.mlip import _mirap_steps
from mdapy.mlip._slurm import Slurm
from mdapy.mlip._training import check_frames, predict

# what a job is to do: <folder>:<round>/<step>-<attempt>
_VARIABLE = "MDAPY_ACTIVE_LEARNING"
# how often an item, or a job that brings nothing, is tried
_TRIES = 3
# the keys of [train] that are the loop's
_OWN_KEYS = ("train_xyz", "epochs", "resume", "out_dir")
# mirap's batch, where the input gives none
_BATCH_SIZE = 8
# what a model or a run may have left on a frame, which is no label
_STALE_COLUMNS = (
    "forces",
    "velocities",
    "atomic_energies",
    "atomic_virials",
    "mforces",
)
_STALE_INFO = ("energy", "virial", "stress", "dft")
# attributes of a calculator that do not change what it computes
_NOT_SETTINGS = {
    *("directory", "command", "gpu", "device", "log", "last", "comm", "start"),
    *("restart", "seed", "kernels", "bands_on_host"),
}
# the grades between which errors are listed: mirap's 1.01, and those of MLIP
_GRADES = (1.01, 3.0, 10.0)

_WAIT, _GO, _ENDED = "wait", "go", "ended"

_COLUMNS = {
    "round": pl.Int64,
    "frames": pl.Int64,
    "atoms": pl.Int64,
    "random_energy": pl.Float64,
    "random_energy_error": pl.Float64,
    "random_forces": pl.Float64,
    "random_forces_error": pl.Float64,
    "chosen_energy": pl.Float64,
    "chosen_forces": pl.Float64,
    "test_energy": pl.Float64,
    "test_forces": pl.Float64,
    "rank": pl.Float64,
    "runs": pl.Int64,
    "broken": pl.Int64,
    "beyond": pl.Int64,
    "cut": pl.Float64,
    "labels": pl.Int64,
    "failed": pl.Int64,
}


def _write_text(path: Path, text: str) -> None:
    with open_output(path) as file:
        file.write(text.encode())


def _write_json(path: Path, value: Any) -> None:
    _write_text(path, json.dumps(value, indent=1) + "\n")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_frames(path: Path) -> list[System]:
    """The frames of a file, which may hold none."""
    if path.stat().st_size == 0:
        return []
    with read_trajectory(path) as frames:
        return list(frames)


def _bare(frame: System) -> System:
    """A frame without what a model may have computed on it, so that nothing but
    labels is ever trained on."""
    if not isinstance(frame, System):
        raise InvalidParameter(
            f"the frames must be Systems, not {type(frame).__name__}"
        )
    columns = [c for c in _STALE_COLUMNS if c in frame.table.columns]
    if columns:
        frame = frame.drop(*columns)
    stale = [name for name in _STALE_INFO if name in frame.info]
    if stale:
        info = {k: v for k, v in frame.info.items() if k not in stale}
        frame = System(
            table=frame.table, box=frame.box, info=info, topology=frame.topology
        )
    return frame


def _plain(value: Any) -> Any:
    """A setting as JSON holds it; of what JSON cannot hold, its type."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(map(str, value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return type(value).__name__


def _settings(calculator: Any) -> dict[str, Any]:
    """The settings of a calculator, which every label must share."""
    found = {
        name: _plain(value)
        for name, value in vars(calculator).items()
        if not name.startswith("_") and name not in _NOT_SETTINGS
    }
    return {"calculator": type(calculator).__name__} | found


def _rmse(squares: np.ndarray, counts: np.ndarray) -> float:
    return float(np.sqrt(squares.sum() / counts.sum())) if len(squares) else math.nan


def _standard_error(squares: np.ndarray, counts: np.ndarray, run: np.ndarray) -> float:
    """The standard error of a root mean square over frames that come in runs:
    that of a ratio of sums over the runs, as the frames of a run are alike."""
    runs, of = np.unique(run, return_inverse=True)
    n = len(runs)
    if n < 2:
        return math.nan
    s, c = np.bincount(of, squares), np.bincount(of, counts)
    mean = s.sum() / c.sum()
    if mean == 0:
        return 0.0
    spread = np.sqrt(n / (n - 1) * ((s - mean * c) ** 2).sum()) / c.sum()
    return float(spread / (2 * np.sqrt(mean)))


class _Lock:
    """One loop in a folder. The file ``lock`` names the process; a thread keeps
    it young, so that one left by a process that was killed is told by its age."""

    __RENEW = 60.0
    __OLD = 600.0

    def __init__(self, folder: Path):
        self.__path = folder / "lock"
        self.__stop = threading.Event()

    def __taken(self) -> bool:
        """Whether the process that the file names may still run."""
        try:
            host, pid = self.__path.read_text(encoding="utf-8").split()
            age = time.time() - self.__path.stat().st_mtime
        except (OSError, ValueError):
            return self.__path.exists()
        if age > self.__OLD:
            return False
        if host == socket.gethostname() and os.name == "posix":
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                pass
        return True

    def __keep_young(self) -> None:
        while not self.__stop.wait(self.__RENEW):
            try:
                os.utime(self.__path)
            except OSError:
                pass

    def __enter__(self) -> "_Lock":
        if self.__path.exists():
            if self.__taken():
                raise InvalidParameter(
                    f"another process works on this loop, says {self.__path}: "
                    f"{' '.join(self.__path.read_text(encoding='utf-8').split())}; if "
                    "it is gone, delete the file or wait ten minutes"
                )
            self.__path.unlink(missing_ok=True)
        try:
            with open(self.__path, "x", encoding="utf-8") as file:
                file.write(f"{socket.gethostname()} {os.getpid()}\n")
        except FileExistsError:
            raise InvalidParameter(
                "another process began to work on this loop just now"
            ) from None
        threading.Thread(target=self.__keep_young, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.__stop.set()
        self.__path.unlink(missing_ok=True)


def _slurm_job() -> tuple[str, ...]:
    """The number of the Slurm job around this process and how often Slurm has
    queued it again, empty outside of a job."""
    job = os.environ.get("SLURM_JOB_ID")
    return (job, os.environ.get("SLURM_RESTART_COUNT") or "0") if job else ()


class ActiveLearning:
    """A loop that improves a MIRAP potential in rounds: label frames, train, run
    molecular dynamics with the model, choose the frames to label next.

    Everything is in a folder, and the same script goes on where it was stopped.

    Parameters
    ----------
    folder : str or os.PathLike
        The folder of the loop, made if it is not there.
    initial : callable
        A function of nothing that gives the frames of the first training. Called
        once.
    starts : sequence of System
        The structures from which ``explore`` starts, one run each in every
        round, with what it needs to know of the run, such as a temperature, in
        their ``info``.
    explore : callable
        ``explore(model, start)`` gives the frames of a run, normally as a
        generator. ``model`` is the path of the model file, for ``MIRAP``; the
        ``info`` of ``start`` also holds ``round``, ``run`` and ``seed``, a
        positive number that no other run has.
    label : callable
        A function of nothing that gives the calculator of the labels.
    train : str or os.PathLike
        The input file of mirap, without ``train_xyz``, ``epochs``, ``resume`` and
        ``out_dir``.
    test : callable, optional
        A function of nothing that gives frames that are labelled but never
        trained on. Called once.
    labels : int32, optional
        The most frames to label in a round. Default 60.
    random : float64, optional
        The share of them drawn at random, whatever their grade, on which the
        errors are measured; the others are chosen by their grade. Default 1.
    closest : float64, optional
        A run ends when two atoms are closer than this fraction of the sum of their
        covalent radii. Default 0.5.
    max_grade : float64, optional
        A run gives no frames after its first of a higher extrapolation grade.
        None, only with ``random`` 1, for a loop without grades. Default 10.
    target : dict, optional
        The errors at which the loop ends: ``"energy"`` in eV per atom,
        ``"forces"`` in eV/Å, or one of them.
    rounds : int32, optional
        The most rounds. Default 10.
    steps : int32, optional
        The optimizer steps of each training. Default 20000.
    atom_energies : dict, optional
        An energy of each element in eV that is taken off the labels in the
        training set, such as that of the free atom.
    weight : callable, optional
        ``weight(frame)`` gives the weight of a labelled frame in the training.
        Default 1 for each.
    mirap : str, optional
        The command mirap, such as its path in another environment.
    slurm : Slurm, optional
        The job scripts, to run every step as jobs of a cluster. By default
        everything runs in this process.

    Raises
    ------
    InvalidParameter
        If a parameter is not valid.
    """

    def __init__(
        self,
        folder: str | os.PathLike,
        *,
        initial: Callable[[], Iterable[System]],
        starts: Sequence[System],
        explore: Callable[[str, System], Iterable[System]],
        label: Callable[[], Any],
        train: str | os.PathLike,
        test: Callable[[], Iterable[System]] | None = None,
        labels: int = 60,
        random: float = 1.0,
        closest: float = 0.5,
        max_grade: float | None = 10.0,
        target: Mapping[str, float] | None = None,
        rounds: int = 10,
        steps: int = 20_000,
        atom_energies: Mapping[str, float] | None = None,
        weight: Callable[[System], float] | None = None,
        mirap: str = "mirap",
        slurm: Slurm | None = None,
    ):
        self.folder = Path(folder).absolute()
        functions = {"initial": initial, "explore": explore, "label": label}
        optional = {"test": test, "weight": weight}
        functions |= {k: v for k, v in optional.items() if v is not None}
        for name, function in functions.items():
            if not callable(function):
                raise InvalidParameter(f"{name} must be a function, not {function!r}")
        self.initial, self.test = initial, test
        self.explore, self.label, self.weight = explore, label, weight
        self.starts = list(starts)
        if not self.starts or not all(isinstance(s, System) for s in self.starts):
            raise InvalidParameter("starts must be a list of one or more Systems")
        for name, value in (("labels", labels), ("rounds", rounds), ("steps", steps)):
            if int(value) != value or value < 1:
                raise InvalidParameter(f"{name} must be 1 or more, not {value!r}")
        self.labels, self.rounds, self.steps = int(labels), int(rounds), int(steps)
        if not 0 <= random <= 1:
            raise InvalidParameter(f"random must be from 0 to 1, not {random!r}")
        self.random = float(random)
        for name, value in (("closest", closest), ("max_grade", max_grade)):
            if name == "max_grade" and value is None:
                continue
            if not value > 0:
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
        if max_grade is None and self.random < 1:
            raise InvalidParameter(
                "max_grade=None computes no grades, and with random below 1 frames are "
                "chosen by them"
            )
        self.closest = float(closest)
        self.max_grade = None if max_grade is None else float(max_grade)
        self.target = dict(target or {})
        if set(self.target) - {"energy", "forces"} or not all(
            value > 0 for value in self.target.values()
        ):
            raise InvalidParameter(
                "target must hold positive errors for energy, forces or both, not "
                f"{target!r}"
            )
        if self.target and self.random == 0:
            raise InvalidParameter(
                "a target needs random frames, on which the errors are measured"
            )
        self.atom_energies = (
            None
            if atom_energies is None
            else {str(e): float(v) for e, v in atom_energies.items()}
        )
        self.train = Path(train)
        self.mirap = os.fspath(mirap)
        if slurm is not None and not isinstance(slurm, Slurm):
            raise InvalidParameter(f"slurm must be a Slurm, not {slurm!r}")
        self.slurm = slurm
        self.__said: set[str] = set()
        self.__input()  # a mistake in it shows at once

    # -- what the user reads

    @property
    def rounds_done(self) -> int:
        """The number of rounds that have ended: trained, run and measured."""
        k = 0
        while (self.__round(k) / "errors.json").exists():
            k += 1
        return k

    @property
    def table(self) -> pl.DataFrame:
        """A row for each round that has ended: its errors and what it did."""
        rows = [
            _read_json(self.__round(k) / "errors.json") for k in range(self.rounds_done)
        ]
        return pl.DataFrame(rows, schema=_COLUMNS)

    def model(self, round: int = -1) -> str:
        """The model file of a round.

        Parameters
        ----------
        round : int32, optional
            The round, from 0; a negative one counts from the last training.
            Default the last.

        Returns
        -------
        str
            The path of the file, for ``MIRAP``.
        """
        count = 0
        while (self.__round(count) / "train" / "trained").exists():
            count += 1
        k = round + count if round < 0 else round
        if not 0 <= k < count:
            raise InvalidParameter(f"round {round} is not trained: {count} are")
        return str(self.__round(k) / "train" / "mirap.txt")

    def frames(self, round: int | None = None) -> list[System]:
        """The labelled frames, without those of ``test``.

        Parameters
        ----------
        round : int32, optional
            Only those the model of this round was trained on. Default all, with
            those labelled since the last training.

        Returns
        -------
        list of System
            The frames with their labels as computed, and in their ``info`` the
            ``kind``: ``"initial"``, ``"random"`` or ``"grade"``.
        """
        found = []
        k = 0
        while (self.__round(k) / "to-label.xyz").exists():
            if round is not None and k > round:
                break
            found += [f for f in self.__labelled(k) if f.info["kind"] != "test"]
            k += 1
        return found

    # -- the work

    def run(self) -> None:
        """Runs the loop to its end, or goes on with it. With ``slurm`` it submits
        the jobs and waits for them.

        In a job, which runs the same script, it does the part of the job and
        then ends the process.

        Raises
        ------
        CalculationFailed
            If a step fails in a way that trying again does not mend. The message
            says what to do; the same script then goes on.
        InvalidParameter
            If the labels would not belong together, as after a change of the
            calculator, or if another process works in the folder.
        """
        if self.__part_of_a_job():
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        with _Lock(self.folder):
            while (state := self.__advance()) != _ENDED:
                if state == _WAIT:
                    time.sleep(self.slurm.poll)

    def step(self) -> bool:
        """Does the next step of the loop. With ``slurm`` it takes in what the jobs
        have done, submits the next and returns without waiting.

        Returns
        -------
        bool
            Whether the loop has ended.
        """
        if self.__part_of_a_job():
            return True
        self.folder.mkdir(parents=True, exist_ok=True)
        with _Lock(self.folder):
            state = self.__advance()
            while state == _GO and self.slurm is not None:
                state = self.__advance()
        return state == _ENDED

    def __advance(self) -> str:
        """Does one step: of a round its labels, the training, the runs, the
        grades with the choice, the labels of the chosen, the errors."""
        self.__same_atom_energies()
        k = self.rounds_done
        if k and (reason := self.__end(k - 1)):
            if self.__once(f"end-{k}: {reason}"):
                self.__say(f"the loop has ended: {reason}")
            return _ENDED
        here, after = self.__round(k), self.__round(k + 1)
        if k == 0:
            if missing := self.__missing(0, "start"):
                return self.__work(0, "start", missing)
            if not (here / "to-label.xyz").exists():
                self.__number_the_first()
                return _GO
            if missing := self.__missing(0, "label"):
                return self.__work(0, "label", missing)
        if not (here / "train" / "trained").exists():
            return self.__work(k, "train", None)
        if missing := self.__missing(k, "explore"):
            if self.__once(f"trained {k}"):
                for note in _mirap_steps.training_notes(here / "train"):
                    self.__say(f"round {k}, train: {note}")
            return self.__work(k, "explore", missing)
        if not (after / "to-label.xyz").exists():
            if not (here / "grade" / "choice.json").exists():
                if self.max_grade is not None:
                    return self.__work(k, "grade", None)
                self.__draw(k)
            self.__choose(k)
            return _GO
        if missing := self.__missing(k + 1, "label"):
            return self.__work(k + 1, "label", missing)
        self.__measure(k)
        return _GO

    # -- files

    def __round(self, k: int) -> Path:
        return self.folder / f"round-{k:03d}"

    def __result(self, k: int, step: str, item: Any) -> Path:
        """The file that tells that an item is done."""
        if step == "start":
            return self.folder / f"{item}.xyz"
        if step == "label":
            return self.__round(k) / "labels" / f"{item:05d}.xyz"
        return self.__round(k) / "runs" / f"{item:04d}.json"

    def __missing(self, k: int, step: str) -> list:
        """The items of a step that are not done. Labels that failed are."""
        if step == "start":
            items = ["initial"] + ["test"] * (self.test is not None)
        elif step == "label":
            count = _count(self.__round(k) / "to-label.xyz")
            items = list(range(count))
            failed = [
                i
                for i in items
                if self.__result(k, step, i).with_suffix(".failed").exists()
            ]
            if len(failed) > max(2, 0.2 * count):
                first = self.__result(k, step, failed[0]).with_suffix(".failed")
                raise CalculationFailed(
                    f"{len(failed)} of the {count} labels of round {k} failed, more "
                    "than a fifth: the settings are wrong, not the frames. The first: "
                    f"{first.read_text(encoding='utf-8').strip()} (delete the files "
                    f"*.failed in {first.parent} to compute them again)"
                )
            items = sorted(set(items) - set(failed))
        else:
            items = list(range(len(self.starts)))
        return [i for i in items if not self.__result(k, step, i).exists()]

    def __say(self, text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
        print(line, flush=True)
        with open(self.folder / "loop.log", "a", encoding="utf-8") as file:
            file.write(line + "\n")

    def __once(self, text: str) -> bool:
        """Whether this is the first time in this process that this is said."""
        new = text not in self.__said
        self.__said.add(text)
        return new

    # -- settings

    def __input(self) -> str:
        """The input of mirap as the user wrote it."""
        if not self.train.is_file():
            raise InvalidParameter(f"train: there is no input file {self.train}")
        text = self.train.read_text(encoding="utf-8")
        try:
            given = tomllib.loads(text)
        except tomllib.TOMLDecodeError as error:
            raise InvalidParameter(f"{self.train} is not TOML: {error}") from None
        if taken := [key for key in _OWN_KEYS if key in given.get("train", {})]:
            raise InvalidParameter(
                f"{self.train} must not give {', '.join(taken)}: the loop sets "
                f"{', '.join(_OWN_KEYS)}"
            )
        return text

    def __same_atom_energies(self) -> None:
        path = self.folder / "settings.json"
        now = {"atom_energies": self.atom_energies}
        if not path.exists():
            _write_json(path, now)
        elif (before := _read_json(path)) != now:
            raise InvalidParameter(
                f"atom_energies were {before['atom_energies']} when this loop began, "
                f"not {self.atom_energies}: its labels would not belong together"
            )

    def __same_calculator(self, calculator: Any) -> None:
        """Compares the calculator with that of the first label. It is done where
        labels are computed: a DFT cannot be made where there is no GPU."""
        path = self.folder / "calculator.json"
        # as it reads back, with lists for tuples
        now = json.loads(json.dumps(_settings(calculator)))
        if not path.exists():
            _write_json(path, now)
        before = _read_json(path)
        changed = [
            f"{key} was {before.get(key)!r} and is {now.get(key)!r}"
            for key in sorted(set(before) | set(now))
            if before.get(key) != now.get(key)
        ]
        if changed:
            raise InvalidParameter(
                "the calculator is not that of the first labels, and labels of two "
                f"kinds must not be trained on together: {'; '.join(changed)}"
            )

    # -- items and jobs

    def __work(self, k: int, step: str, items: list | None) -> str:
        """Does a step here, or sees to its jobs."""
        if self.slurm is not None:
            return self.__see_to_jobs(k, step, items)
        jobs = self.__round(k) / "jobs"
        jobs.mkdir(parents=True, exist_ok=True)
        what = f"{len(items)} to do" if items is not None else "mirap"
        self.__say(f"round {k}, {step}: {what}")
        if items is not None:
            self.__do(k, step, items)
            return _GO
        self.__prepare(k, step)
        executable = shutil.which(self.mirap)
        if executable is None:
            raise InvalidParameter(
                f"the command {self.mirap} is not found: install mirap (pip install "
                "pymirap) or give its path as mirap="
            )
        output = jobs / f"{step}.out"
        words = [sys.executable, _mirap_steps.__file__, step]
        words += [str(self.__commands_folder(k, step)), executable]
        with open(output, "w", encoding="utf-8") as file:
            status = subprocess.run(
                words, stdout=file, stderr=subprocess.STDOUT
            ).returncode
        if status:
            raise CalculationFailed(
                f"round {k}, {step} failed; the end of {output}:\n{_tail(output)}"
            )
        if step == "train" and not (self.__round(k) / "train" / "trained").exists():
            self.__say(f"round {k}, train: not at its last epoch yet, goes on")
        return _GO

    def __commands_folder(self, k: int, step: str) -> Path:
        return self.__round(k) / step

    def __do(self, k: int, step: str, items: list) -> None:
        """Does items of a step in this process."""
        if step == "start":
            for item in items:
                frames = [_bare(f).with_info(kind=item) for f in getattr(self, item)()]
                if not frames:
                    raise InvalidParameter(f"{item} gave no frames")
                write(self.__result(k, step, item), frames)
            return
        folder = self.__result(k, step, 0).parent
        folder.mkdir(parents=True, exist_ok=True)
        if step == "label":
            frames = _read_frames(self.__round(k) / "to-label.xyz")
            calculator = None
        # an item that kills its process must not stand before the others
        for item in sorted(items, key=lambda i: self.__started(k, step, i)):
            done = self.__result(k, step, item)
            mark = done.with_suffix(".started")
            if done.exists() or done.with_suffix(".failed").exists():
                continue
            if (started := self.__started(k, step, item)) >= _TRIES:
                why = f"started {started} times without a result"
                if step == "label":
                    _write_text(done.with_suffix(".failed"), why + "\n")
                else:
                    _write_json(done, {"frames": 0, "ended": why})
                mark.unlink(missing_ok=True)
                continue
            if step == "label" and calculator is None:
                calculator = self.label()
                self.__same_calculator(calculator)
            with open(mark, "a", encoding="utf-8") as file:
                now = time.strftime("%Y-%m-%dT%H:%M:%S")
                file.write(" ".join([now, *_slurm_job()]) + "\n")
            try:
                if step == "label":
                    self.__compute(frames[item], calculator, done)
                else:
                    self.__one_run(k, item, done)
            finally:
                # an error that Python sees is no kill, and is not counted
                mark.unlink(missing_ok=True)

    def __started(self, k: int, step: str, item: int) -> int:
        """How often an item was started by a process that did not live to end it.

        Slurm queues a job again, under its number, after a preemption or the
        failure of its node, not after the death of its process: a start that
        a later one of the same job followed says nothing about the item."""
        try:
            path = self.__result(k, step, item).with_suffix(".started")
            lines = path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return 0
        starts = [line.split()[1:] for line in lines]
        last: dict[str, int] = {}
        for job, restart in [*filter(None, starts), _slurm_job() or ("", 0)]:
            last[job] = max(int(restart), last.get(job, 0))
        return sum(not start or int(start[1]) == last[start[0]] for start in starts)

    def __compute(self, frame: System, calculator: Any, path: Path) -> None:
        wanted = [
            name
            for name in ("energy", "forces", "virial")
            if name in calculator.implemented
        ]
        try:
            result = calculator.compute(frame, wanted)
            write(path, result.attach(frame))
        except (MdapyError, MemoryError) as error:
            text = f"{type(error).__name__}: {error}\n"
            _write_text(path.with_suffix(".failed"), text)

    def __one_run(self, k: int, run: int, path: Path) -> None:
        """A run of ``explore``: its frames up to the first that cannot be right."""
        seed = 100_000 * k + run + 1
        start = self.starts[run].with_info(round=k, run=run, seed=seed)
        frames: list[System] = []
        ended = None
        given = None
        try:
            given = iter(self.explore(self.model(k), start))
            for frame in given:
                frame = _bare(frame)
                if ended := self.__wrong(frame, start):
                    break
                frames.append(frame)
        except (MdapyError, MemoryError) as error:
            ended = f"{type(error).__name__}: {error}"
        finally:
            if hasattr(given, "close"):
                given.close()  # a generator ends its dynamics
        # dynamics give their start first, the same in every round: it is no news,
        # and at random it would make the errors look small
        if len(frames) > 1 and _same_atoms(frames[0], start):
            del frames[0]
        if frames:
            own = {"round": k, "run": run}
            numbered = (f.with_info(**own, frame=i) for i, f in enumerate(frames))
            write(path.with_suffix(".xyz"), numbered)
        _write_json(path, {"frames": len(frames), "ended": ended})

    def __wrong(self, frame: System, start: System) -> str | None:
        """Why a frame cannot be one of a material, or None."""
        if len(frame) and len(start):
            ratio = (frame.box.volume / len(frame)) / (start.box.volume / len(start))
            if not 0.5 <= ratio <= 2.0:
                return f"the volume per atom is {ratio:.2f} times that of the start"
        near = check_frames([frame], close=self.closest)["closest"][0]
        if near < self.closest:
            return f"two atoms are at {near:.2f} of the sum of their covalent radii"
        return None

    def __see_to_jobs(self, k: int, step: str, items: list | None) -> str:
        """Submits the job of a step, waits for it, or submits what it left. The
        name of a job is the record of it: it is unique to the folder, the round,
        the step and the attempt, and only jobs of these names are looked at."""
        jobs = self.__round(k) / "jobs"
        jobs.mkdir(parents=True, exist_ok=True)
        self.__told_by_jobs(jobs, k, step)
        digest = hashlib.sha1(str(self.folder).encode()).hexdigest()[:8]
        prefix = f"mdapy-{digest}-"
        queued, why = self.slurm._queued(prefix)
        if queued is None:
            if self.__once(f"queue {k} {step}"):
                self.__say(f"the queue cannot be read, it is asked again: {why}")
            return _WAIT
        n, record = self.__last_attempt(jobs, step)
        name = f"{prefix}{k:03d}-{step}-{n}"
        path = jobs / f"{step}-{n}.json"
        if n and name in queued:
            if self.__once(name):  # started again while the job is there
                print(f"round {k}, {step}: waits for the job {name}", flush=True)
            return _WAIT
        if n and record["job"] is not None:
            # a shared file system may show the files of a job late: a job counts
            # as gone at the second look
            now = time.time()
            if record["gone"] is None:
                _write_json(path, record | {"gone": now})
                return _WAIT
            if now - record["gone"] < self.slurm.poll / 2:
                return _WAIT
            self.__say(f"round {k}, {step}: job {record['job']} ended before its work")
        if not n or record["job"] is not None:
            n += 1
        progress = self.__progress(k, step, items)
        self.__must_progress(jobs, k, step, progress)
        if items is None:
            self.__prepare(k, step)
        script = jobs / f"{step}-{n}.sh"
        path = jobs / f"{step}-{n}.json"
        tasks = 0
        if items is not None:
            kind = "explore" if step == "start" else step
            tasks = min(self.slurm.tasks[kind], len(items))
        else:
            kind = "train"
        # written before the job is submitted, as the job reads it
        record = {"items": items, "tasks": tasks, "progress": progress}
        record |= {"job": None, "gone": None, "told": False}
        _write_json(path, record)
        name = f"{prefix}{k:03d}-{step}-{n}"
        command = self.__job_command(k, step, n)
        job, why = self.slurm._submit(kind, name, command, tasks, script)
        if job is None:
            if self.__once(f"{name} {why}"):
                self.__say(f"round {k}, {step}: sbatch refused, tried again: {why}")
            return _WAIT
        _write_json(path, record | {"job": job})
        self.__once(name)
        what = "" if items is None else f", {len(items)} to do in {tasks} tasks"
        self.__say(f"round {k}, {step}: submitted job {job}{what}")
        return _WAIT

    @staticmethod
    def __last_attempt(jobs: Path, step: str) -> tuple[int, dict | None]:
        n = 0
        while (jobs / f"{step}-{n + 1}.json").exists():
            n += 1
        return n, _read_json(jobs / f"{step}-{n}.json") if n else None

    def __progress(self, k: int, step: str, items: list | None) -> list[int]:
        """What changes when a job of the step has done anything at all."""
        if items is not None:
            started = 0
            if step != "start":
                started = sum(self.__started(k, step, i) for i in items)
            return [len(items), started]
        if step == "train":
            return [_mirap_steps.last_epoch(self.__round(k) / "train")]
        return [0]

    def __must_progress(
        self, jobs: Path, k: int, step: str, progress: list[int]
    ) -> None:
        """Raises when jobs came and went and nothing changed."""
        n, _ = self.__last_attempt(jobs, step)
        same = []
        for i in range(n, 0, -1):
            record = _read_json(jobs / f"{step}-{i}.json")
            if record["job"] is None:
                continue
            if record["told"] or record["progress"] != progress:
                break
            same.append(i)
        if len(same) < _TRIES:
            return
        for i in same:
            path = jobs / f"{step}-{i}.json"
            _write_json(path, _read_json(path) | {"told": True})
        output = jobs / f"{step}-{same[0]}.0.out"
        text = (
            f"round {k}, {step}: {len(same)} jobs ended and did nothing; the end of "
            f"{output}:\n{_tail(output)}"
        )
        self.__say(text)
        raise CalculationFailed(text)

    def __told_by_jobs(self, jobs: Path, k: int, step: str) -> None:
        """Raises the error that a job wrote down, once."""
        told = sorted(jobs.glob(f"{step}-*.error"))
        if not told:
            return
        error = _read_json(told[0])
        for path in told:
            path.unlink()
        text = f"round {k}, {step}: a job failed: {error['text']}"
        self.__say(text)
        kind = InvalidParameter if error["invalid"] else CalculationFailed
        raise kind(text)

    def __job_command(self, k: int, step: str, n: int) -> str:
        """What the job runs: this script again, or the commands of mirap."""
        if step in ("train", "grade"):
            steps = self.folder / "mirap_steps.py"
            source = Path(_mirap_steps.__file__).read_text(encoding="utf-8")
            if not steps.exists() or steps.read_text(encoding="utf-8") != source:
                _write_text(steps, source)
            # the Python beside a mirap given by its path, else that of the job
            python = "python"
            if os.sep in self.mirap:
                beside = Path(self.mirap).parent / "python"
                python = str(beside) if beside.is_file() else python
            folder = str(self.__commands_folder(k, step))
            return shlex.join([python, str(steps), step, folder, self.mirap])
        script = getattr(sys.modules["__main__"], "__file__", None)
        if script is None:
            raise InvalidParameter(
                "the jobs run the script that made the loop, and there is none: write "
                "it into a file"
            )
        part = f"{_VARIABLE}={self.folder}:{k}/{step}-{n}"
        script = str(Path(script).absolute())
        return shlex.join(["env", part, "python", script, *sys.argv[1:]])

    def __part_of_a_job(self) -> bool:
        """In a job of this loop: does its part and ends the process. Else whether
        this is a job of another loop of the same script, and there is nothing to
        do here."""
        part = os.environ.get(_VARIABLE)
        if part is None:
            return False
        folder, _, part = part.rpartition(":")
        if not self.folder.is_dir() or not os.path.samefile(folder, self.folder):
            print(f"{_VARIABLE} is of {folder}, not of {self.folder}", flush=True)
            return True
        k, step, n = re.fullmatch(r"(\d+)/(\w+)-(\d+)", part).groups()
        jobs = self.__round(int(k)) / "jobs"
        record = _read_json(jobs / f"{step}-{n}.json")
        task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        items = record["items"][task :: record["tasks"]]
        items = [i for i in items if not self.__result(int(k), step, i).exists()]
        print(f"round {k}, {step}, task {task}: {len(items)} to do", flush=True)
        try:
            self.__do(int(k), step, items)
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
            if not isinstance(error, MdapyError):
                text = traceback.format_exc().strip()
            invalid = isinstance(error, InvalidParameter)
            told = {"invalid": invalid, "text": text}
            _write_json(jobs / f"{step}-{n}.{task}.error", told)
            raise
        sys.stdout.flush()
        raise SystemExit(0)

    # -- the steps this process does itself

    def __number_the_first(self) -> None:
        """The frames to label first: those of initial, then those of test."""
        frames = _read_frames(self.folder / "initial.xyz")
        if self.test is not None:
            frames += _read_frames(self.folder / "test.xyz")
        self.__write_to_label(0, frames)

    def __write_to_label(self, k: int, frames: list[System]) -> None:
        folder = self.__round(k)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "to-label.xyz"
        if frames:
            write(path, (f.with_info(id=i) for i, f in enumerate(frames)))
        else:
            _write_text(path, "")

    def __labelled(self, k: int) -> list[System]:
        """The frames of a round that have their labels."""
        return [read(p) for p in sorted((self.__round(k) / "labels").glob("*.xyz"))]

    def __shifted(self, frame: System) -> System:
        """A labelled frame with the energies of its atoms taken off."""
        if self.atom_energies is None:
            return frame
        elements = frame.table["element"].cast(str).to_list()
        unknown = set(elements) - set(self.atom_energies)
        if unknown:
            raise InvalidParameter(f"atom_energies has no {', '.join(sorted(unknown))}")
        shift = math.fsum(self.atom_energies[e] for e in elements)
        return frame.with_info(energy=frame.info["energy"] - shift)

    def __prepare(self, k: int, step: str) -> None:
        """Writes what the commands of mirap read, right before they are to run."""
        if step == "train":
            self.__prepare_training(k)
        else:
            self.__prepare_grades(k)

    def __prepare_training(self, k: int) -> None:
        """The training set and the input of a round. Once mirap has begun they
        stay as they are, as it goes on from its checkpoint."""
        folder = self.__round(k) / "train"
        if (folder / "loss.out").exists() and (folder / "input.toml").exists():
            return
        folder.mkdir(parents=True, exist_ok=True)
        frames = self.frames(k)
        if not frames:
            raise CalculationFailed(
                "no frame has a label: there is nothing to train on"
            )
        self.__one_kind_of_labels(frames)
        if self.__once(f"check {k}"):
            checks = check_frames(frames, close=self.closest)
            close = checks.filter("too_close")["frame"].to_list()
            self.__say(
                f"round {k}, train: {len(frames)} frames, {sum(map(len, frames))} "
                f"atoms; largest net force {checks['net_force'].max():.3g} eV/Å"
                + (f"; atoms too close in {len(close)} frames" if close else "")
            )
        shifted = [self.__shifted(frame) for frame in frames]
        if self.weight is not None:
            shifted = [
                s.with_info(weight=float(self.weight(f)))
                for s, f in zip(shifted, frames)
            ]
        write(folder / "train.xyz", shifted)
        text = self.__input()
        given = tomllib.loads(text)
        options = given.get("train", {})
        # mirap counts epochs: so many that the steps are those asked for
        used = 1.0 - options.get("valid_ratio", 0.0)
        if options.get("batch_atoms"):
            each = sum(map(len, frames)) * used / options["batch_atoms"]
        else:
            each = len(frames) * used / options.get("batch_size", _BATCH_SIZE)
        own = {
            "train_xyz": str(folder / "train.xyz"),
            "epochs": math.ceil(self.steps / max(each, 1.0)),
            "resume": True,
            "out_dir": str(folder),
        }
        lines = "".join(
            f"{key} = {json.dumps(v, ensure_ascii=False)}\n" for key, v in own.items()
        )
        table = re.search(r"^[ \t]*\[[ \t]*train[ \t]*\][^\n]*(?:\n|\Z)", text, re.M)
        if table:
            head = text[: table.end()]
            head += "" if head.endswith("\n") else "\n"
            text = head + lines + text[table.end() :]
        else:
            text = f"{text}\n[train]\n{lines}"
        if tomllib.loads(text) != given | {"train": options | own}:
            raise InvalidParameter(
                f"{self.train} must have its [train] table on a line of its own"
            )
        _write_text(folder / "input.toml", text)

    def __one_kind_of_labels(self, frames: list[System]) -> None:
        """The pseudopotentials of MDAPY's DFT are the same in all labels, by what
        is in the files."""
        found: dict[str, Any] = {}
        for frame in frames:
            record = frame.info.get("dft")
            kinds = record.get("pseudopotentials") if record else None
            for element, kind in (kinds or {}).items():
                if found.setdefault(element, kind) != kind:
                    raise InvalidParameter(
                        f"the labels were computed with two pseudopotentials of "
                        f"{element}: {found[element]} and {kind}"
                    )

    def __prepare_grades(self, k: int) -> None:
        """All frames of the runs in one file, and what the choice needs."""
        folder = self.__round(k) / "grade"
        if (folder / "input.json").exists():
            before = _read_json(folder / "input.json")["max_grade"]
            if (before is None) == (self.max_grade is None):
                return
        folder.mkdir(parents=True, exist_ok=True)
        run: list[int] = []
        with open_output(folder / "runs.xyz") as file:
            for r, record in self.__runs(k):
                if record["frames"]:
                    file.write((self.__round(k) / "runs" / f"{r:04d}.xyz").read_bytes())
                run += [r] * record["frames"]
        broken = [(r, x["ended"]) for r, x in self.__runs(k) if x["ended"]]
        for r, why in broken:
            self.__say(f"round {k}, run {r} ended early: {why}")
        if not run:
            why = broken[0][1] if broken else "explore gave none"
            raise CalculationFailed(
                f"no run of round {k} gave a frame: {why} (delete "
                f"{self.__round(k) / 'runs'} to run them again)"
            )
        drawn = round(self.random * self.labels)
        if self.random > 0:
            drawn = max(drawn, 1)
        options = {
            "seed": k,
            "random": drawn,
            "chosen": self.labels - drawn,
            "max_grade": self.max_grade,
            "run": run,
        }
        _write_json(folder / "input.json", options)

    def __draw(self, k: int) -> None:
        """Draws the frames where no grades are asked for, as the grade step does
        where no run is cut."""
        self.__prepare_grades(k)
        folder = self.__round(k) / "grade"
        options = _read_json(folder / "input.json")
        order = np.random.default_rng(options["seed"]).permutation(len(options["run"]))
        drawn = np.sort(order[: options["random"]]).tolist()
        _write_json(folder / "choice.json", {"random": drawn, "chosen": []})

    def __grades(self, k: int) -> tuple[np.ndarray, np.ndarray, float] | None:
        """The grade and the run of each frame, and the limit of the grade, or None
        for a round without grades."""
        folder = self.__round(k) / "grade"
        options = _read_json(folder / "input.json")
        if options["max_grade"] is None:
            return None
        grades = _mirap_steps.read_grades(folder / "grades.npz")
        return grades, np.array(options["run"]), options["max_grade"]

    def __runs(self, k: int) -> list[tuple[int, dict]]:
        paths = sorted((self.__round(k) / "runs").glob("*.json"))
        return [(int(p.stem), _read_json(p)) for p in paths]

    def __choose(self, k: int) -> None:
        """The frames to label next, from what the grades left."""
        folder = self.__round(k) / "grade"
        frames = _read_frames(folder / "runs.xyz")
        choice = _read_json(folder / "choice.json")
        drawn, chosen = choice["random"], choice["chosen"]
        kinds = ["random"] * len(drawn) + ["grade"] * len(chosen)
        picked = [frames[i].with_info(kind=x) for i, x in zip(drawn + chosen, kinds)]
        if graded := self.__grades(k):
            picked = [
                f.with_info(grade=float(graded[0][i]))
                for i, f in zip(drawn + chosen, picked)
            ]
            train = self.__round(k) / "train"
            for note in _mirap_steps.active_set_notes(train):
                self.__say(f"round {k}, grade: {note}")
        if picked:
            _write_text(self.__round(k) / "chosen.csv", _listed(picked).write_csv())
        self.__say(
            f"round {k}: {len(drawn)} frames drawn at random"
            + (f" and {len(chosen)} chosen by their grade" if self.random < 1 else "")
            + f", of {len(frames)}"
        )
        self.__write_to_label(k + 1, picked)

    def __errors(self, model: MIRAP, frames: list[System]) -> dict[str, np.ndarray]:
        """The squared errors of a model on labelled frames, frame by frame."""
        if not frames:
            none = np.zeros(0)
            return dict.fromkeys(("energy", "forces", "components"), none)
        table = predict([self.__shifted(f) for f in frames], model).table()
        components = 3.0 * table["atoms"].to_numpy()
        return {
            "energy": table["energy_error"].to_numpy() ** 2,
            "forces": table["force_rmse"].to_numpy() ** 2 * components,
            "components": components,
        }

    def __measure(self, k: int) -> None:
        """The errors of the model of a round on what it had not seen."""
        model = MIRAP(self.model(k))
        frames = self.__labelled(k + 1)
        errors = self.__errors(model, frames)
        kind = np.array([f.info["kind"] for f in frames])
        run = np.array([f.info["run"] for f in frames])
        graded = self.__grades(k)
        test = [f for f in self.__labelled(0) if f.info["kind"] == "test"]
        on_test = self.__errors(model, test)
        size, one = errors["components"], np.ones(len(frames))
        row: dict[str, Any] = {"round": k}
        trained = self.frames(k)
        row["frames"], row["atoms"] = len(trained), sum(map(len, trained))
        at = kind == "random"
        for name, counts in (("energy", one), ("forces", size)):
            part = errors[name][at], counts[at]
            row[f"random_{name}"] = _rmse(*part)
            row[f"random_{name}_error"] = _standard_error(*part, run[at])
        at = kind == "grade"
        for name, counts in (("energy", one), ("forces", size)):
            row[f"chosen_{name}"] = _rmse(errors[name][at], counts[at])
        row["test_energy"] = _rmse(on_test["energy"], np.ones(len(test)))
        row["test_forces"] = _rmse(on_test["forces"], on_test["components"])
        of_frames = np.sqrt(errors["forces"] / size)
        runs = self.__runs(k)
        row["rank"] = row["beyond"] = row["cut"] = None
        ending = ""
        grade = np.zeros(0)
        if graded:
            grades, of_run, limit = graded
            beyond = _mirap_steps.is_beyond(grades, limit)
            kept = _mirap_steps.candidates(grades, of_run, limit)
            grade = np.array([f.info["grade"] for f in frames], dtype=np.float64)
            row["rank"] = _rank_correlation(grade, of_frames)
            row["beyond"] = len(np.unique(of_run[beyond]))
            row["cut"] = 1.0 - len(kept) / len(of_run)
            ending = f", {row['beyond']} beyond grade {limit:g}"
        row["runs"] = len(runs)
        row["broken"] = sum(record["ended"] is not None for _, record in runs)
        row["labels"] = len(frames)
        row["failed"] = _count(self.__round(k + 1) / "to-label.xyz") - len(frames)
        if frames:
            listed = _listed(frames).with_columns(
                energy_error=pl.Series(np.sqrt(errors["energy"])),
                force_rmse=pl.Series(of_frames),
            )
            _write_text(self.__round(k) / "chosen.csv", listed.write_csv())
        self.__say(
            f"round {k}: on the random frames {1000 * row['random_energy']:.1f} "
            f"meV/atom and {1000 * row['random_forces']:.0f} meV/Å, {row['broken']} "
            f"runs broken{ending}"
        )
        for low, high in zip((-np.inf, *_GRADES), (*_GRADES, np.inf)):
            at = (grade > low) & (grade <= high)
            if at.any():
                self.__say(
                    f"    grade {max(low, 0):g} to {high:g}: {at.sum()} frames, "
                    f"{1000 * _rmse(errors['energy'][at], one[at]):.1f} meV/atom, "
                    f"{1000 * _rmse(errors['forces'][at], size[at]):.0f} meV/Å"
                )
        for name in ("runs.xyz", "candidates.xyz", "selected.xyz"):  # all in runs/
            (self.__round(k) / "grade" / name).unlink(missing_ok=True)
        _write_json(self.__round(k) / "errors.json", row)

    def __end(self, k: int) -> str | None:
        """Why the loop ends after round k, or None."""
        rows = self.table.rows(named=True)
        if self.target and k >= 1 and all(map(self.__good, rows[k - 1 : k + 1])):
            return "the errors were within the target in two rounds in a row"
        if k + 1 >= self.rounds:
            return f"round {k} is the last of {self.rounds}"
        if (self.__round(k + 1) / "to-label.xyz").stat().st_size == 0:
            return f"round {k} found nothing new to label"
        return None

    def __good(self, row: dict[str, Any]) -> bool:
        return (
            row["broken"] == 0
            and not row["beyond"]
            and all(
                row[f"random_{name}"] + row[f"random_{name}_error"] <= limit
                for name, limit in self.target.items()
            )
        )

    def __repr__(self) -> str:
        return f"ActiveLearning({str(self.folder)!r}, rounds_done={self.rounds_done})"


def _same_atoms(a: System, b: System) -> bool:
    return np.array_equal(a["positions"], b["positions"]) and np.array_equal(
        a.box.matrix, b.box.matrix
    )


def _count(path: Path) -> int:
    """The number of frames of a file, which may hold none."""
    if path.stat().st_size == 0:
        return 0
    with read_trajectory(path) as frames:
        return len(frames)


def _tail(path: Path, lines: int = 15) -> str:
    """The end of the output of a job."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return "(no output)"
    return "\n".join(text.splitlines()[-lines:])


def _listed(frames: list[System]) -> pl.DataFrame:
    """A row for each chosen frame: where it comes from and what it looks like."""
    closest = check_frames(frames, close=2.0)["closest"]
    return pl.DataFrame(
        {
            "id": range(len(frames)),
            "kind": [f.info["kind"] for f in frames],
            "grade": pl.Series([f.info.get("grade") for f in frames], dtype=pl.Float64),
            "run": [f.info["run"] for f in frames],
            "frame": [f.info["frame"] for f in frames],
            "atoms": [len(f) for f in frames],
            "closest": closest,
            "volume": [f.box.volume / len(f) for f in frames],
        }
    )


def _rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's, NaN where it has no meaning."""
    if len(a) < 3 or len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return math.nan
    ranks = [pl.Series(x).rank().to_numpy() for x in (a, b)]
    return float(np.corrcoef(*ranks)[0, 1])
