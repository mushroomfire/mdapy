# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Work in a folder that goes on where it was stopped, in one process or as jobs of
a cluster: what an active learning loop and a validation share.

The files of the folder are the state. A file is written under another name and
renamed, so that a file which is there is whole, and an item whose file is there is
done. A job runs the script of the user again, which finds in the environment what
part of the work is its own.
"""

import hashlib
import json
import os
import shlex
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mdapy.errors import CalculationFailed, InvalidParameter, MdapyError
from mdapy.io._files import open_output
from mdapy.mlip._slurm import Slurm

# how often an item, or a job that brings nothing, is tried
_TRIES = 3


def _write_text(path: Path, text: str) -> None:
    with open_output(path) as file:
        file.write(text.encode())


def _write_json(path: Path, value: Any) -> None:
    _write_text(path, json.dumps(value, indent=1) + "\n")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _tail(path: Path, lines: int = 15) -> str:
    """The end of the output of a job."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return "(no output)"
    return "\n".join(text.splitlines()[-lines:])


class _Lock:
    """One process that sees to the work in a folder. The file ``lock`` names it; a
    thread keeps it young, so that one left by a process that was killed is told by
    its age."""

    __RENEW = 60.0
    __OLD = 600.0

    def __init__(self, folder: Path, what: str = "loop"):
        self.__path = folder / "lock"
        self.__what = what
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
                    f"another process works on this {self.__what}, says {self.__path}: "
                    f"{' '.join(self.__path.read_text(encoding='utf-8').split())}; if "
                    "it is gone, delete the file or wait ten minutes"
                )
            self.__path.unlink(missing_ok=True)
        try:
            with open(self.__path, "x", encoding="utf-8") as file:
                file.write(f"{socket.gethostname()} {os.getpid()}\n")
        except FileExistsError:
            raise InvalidParameter(
                f"another process began to work on this {self.__what} just now"
            ) from None
        threading.Thread(target=self.__keep_young, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.__stop.set()
        self.__path.unlink(missing_ok=True)


# -- items


def _slurm_job() -> tuple[str, ...]:
    """The number of the Slurm job around this process and how often Slurm has
    queued it again, empty outside of a job."""
    job = os.environ.get("SLURM_JOB_ID")
    return (job, os.environ.get("SLURM_RESTART_COUNT") or "0") if job else ()


def _started(done: Path) -> int:
    """How often an item, told by the file that it is to give, was started by a
    process that did not live to end it.

    Slurm queues a job again, under its number, after a preemption or the
    failure of its node, not after the death of its process: a start that
    a later one of the same job followed says nothing about the item."""
    try:
        lines = done.with_suffix(".started").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return 0
    starts = [line.split()[1:] for line in lines]
    last: dict[str, int] = {}
    for job, restart in [*filter(None, starts), _slurm_job() or ("", 0)]:
        last[job] = max(int(restart), last.get(job, 0))
    return sum(not start or int(start[1]) == last[start[0]] for start in starts)


def _do_items(
    items: Sequence[Any],
    path: Callable[[Any], Path],
    work: Callable[[Any, Path], None],
    give_up: Callable[[Path, str], None],
    *,
    before: Callable[[], None] = lambda: None,
) -> None:
    """Does items in this process, each of which gives a file."""
    # an item that kills its process must not stand before the others
    for item in sorted(items, key=lambda i: _started(path(i))):
        done = path(item)
        mark = done.with_suffix(".started")
        if done.exists() or done.with_suffix(".failed").exists():
            continue
        if (started := _started(done)) >= _TRIES:
            give_up(done, f"started {started} times without a result")
            mark.unlink(missing_ok=True)
            continue
        before()
        with open(mark, "a", encoding="utf-8") as file:
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            file.write(" ".join([now, *_slurm_job()]) + "\n")
        try:
            work(item, done)
        finally:
            # an error that Python sees is no kill, and is not counted
            mark.unlink(missing_ok=True)


# -- jobs


@dataclass(frozen=True)
class _Step:
    """Work for one array of jobs: its folder of scripts and records, its name
    there, what it is called to the user and in the names of its jobs, the script of
    ``Slurm`` it takes, and its items, None for a job of one command."""

    folder: Path
    name: str
    told: str
    tag: str
    script: str
    items: list | None
    # what changes when a job of the step has done anything at all
    progress: Callable[[], list[int]]
    # what the job of an attempt runs
    command: Callable[[int], str]
    prepare: Callable[[], None] = lambda: None


def _this_script(variable: str, part: str) -> str:
    """The command that runs the script of the user again, for a part of the work."""
    script = getattr(sys.modules["__main__"], "__file__", None)
    if script is None:
        raise InvalidParameter(
            "the jobs run this script again, and there is none: write it into a file"
        )
    script = str(Path(script).absolute())
    return shlex.join(["env", f"{variable}={part}", "python", script, *sys.argv[1:]])


def _do_part(
    folder: Path, name: str, attempt: int, do: Callable[[list], None], told: str
) -> None:
    """In a job: does its items, None for a step without, and writes down the error
    that ends it."""
    record = _read_json(folder / f"{name}-{attempt}.json")
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    print(f"{told}, task {task}", flush=True)
    items = record["items"]
    try:
        do(None if items is None else items[task :: record["tasks"]])
    except Exception as error:
        text = f"{type(error).__name__}: {error}"
        if not isinstance(error, (MdapyError, MemoryError)):
            text = traceback.format_exc().strip()
        invalid = isinstance(error, InvalidParameter)
        _write_json(
            folder / f"{name}-{attempt}.{task}.error",
            {"invalid": invalid, "text": text},
        )
        raise
    sys.stdout.flush()


class _Jobs:
    """The jobs of the work in a folder.

    The name of a job is the record of it: it is unique to the folder, the step and
    the attempt, and only jobs of these names are looked at."""

    def __init__(self, slurm: Slurm, folder: Path, say: Callable[[str], None]):
        self.__slurm = slurm
        digest = hashlib.sha1(str(folder).encode()).hexdigest()[:8]
        self.__prefix = f"mdapy-{digest}-"
        self.__say = say
        self.__said: set[str] = set()

    def __once(self, text: str) -> bool:
        """Whether this is the first time in this process that this is said."""
        new = text not in self.__said
        self.__said.add(text)
        return new

    def see_to(self, step: _Step) -> None:
        """Submits the job of a step, looks whether it still runs, or submits what
        it left."""
        jobs, slurm = step.folder, self.__slurm
        jobs.mkdir(parents=True, exist_ok=True)
        self.__told_by_jobs(step)
        queued, why = slurm._queued(self.__prefix)
        if queued is None:
            if self.__once(f"queue {step.tag}"):
                self.__say(f"the queue cannot be read, it is asked again: {why}")
            return
        n, record = self.__last_attempt(step)
        name = f"{self.__prefix}{step.tag}-{n}"
        path = jobs / f"{step.name}-{n}.json"
        if n and name in queued:
            if self.__once(name):  # started again while the job is there
                print(f"{step.told}: waits for the job {name}", flush=True)
            return
        if n and record["job"] is not None:
            # a shared file system may show the files of a job late: a job counts
            # as gone at the second look
            now = time.time()
            if record["gone"] is None:
                _write_json(path, record | {"gone": now})
                return
            if now - record["gone"] < slurm.poll / 2:
                return
            self.__say(f"{step.told}: job {record['job']} ended before its work")
        if not n or record["job"] is not None:
            n += 1
        progress = step.progress()
        self.__must_progress(step, progress)
        step.prepare()
        script = jobs / f"{step.name}-{n}.sh"
        path = jobs / f"{step.name}-{n}.json"
        tasks = 0
        if step.items is not None:
            tasks = min(slurm.tasks[step.script], len(step.items))
        # written before the job is submitted, as the job reads it
        record = {"items": step.items, "tasks": tasks, "progress": progress}
        record |= {"job": None, "gone": None, "told": False}
        _write_json(path, record)
        name = f"{self.__prefix}{step.tag}-{n}"
        job, why = slurm._submit(step.script, name, step.command(n), tasks, script)
        if job is None:
            if self.__once(f"{name} {why}"):
                self.__say(f"{step.told}: sbatch refused, tried again: {why}")
            return
        _write_json(path, record | {"job": job})
        self.__once(name)
        what = (
            "" if step.items is None else f", {len(step.items)} to do in {tasks} tasks"
        )
        self.__say(f"{step.told}: submitted job {job}{what}")

    @staticmethod
    def __last_attempt(step: _Step) -> tuple[int, dict | None]:
        n = 0
        while (step.folder / f"{step.name}-{n + 1}.json").exists():
            n += 1
        return n, _read_json(step.folder / f"{step.name}-{n}.json") if n else None

    def __must_progress(self, step: _Step, progress: list[int]) -> None:
        """Raises when jobs came and went and nothing changed."""
        n, _ = self.__last_attempt(step)
        same = []
        for i in range(n, 0, -1):
            record = _read_json(step.folder / f"{step.name}-{i}.json")
            if record["job"] is None:
                continue
            if record["told"] or record["progress"] != progress:
                break
            same.append(i)
        if len(same) < _TRIES:
            return
        for i in same:
            path = step.folder / f"{step.name}-{i}.json"
            _write_json(path, _read_json(path) | {"told": True})
        output = step.folder / f"{step.name}-{same[0]}.0.out"
        text = (
            f"{step.told}: {len(same)} jobs ended and did nothing; the end of "
            f"{output}:\n{_tail(output)}"
        )
        self.__say(text)
        raise CalculationFailed(text)

    def __told_by_jobs(self, step: _Step) -> None:
        """Raises the error that a job wrote down, once."""
        told = sorted(step.folder.glob(f"{step.name}-*.error"))
        if not told:
            return
        error = _read_json(told[0])
        for path in told:
            path.unlink()
        text = f"{step.told}: a job failed: {error['text']}"
        self.__say(text)
        kind = InvalidParameter if error["invalid"] else CalculationFailed
        raise kind(text)
