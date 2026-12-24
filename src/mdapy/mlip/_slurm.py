# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The job scripts of an active learning loop or a validation on a cluster with
Slurm."""

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

from mdapy.errors import InvalidParameter

_TRAIN = "gpu.sh"


def _command(words: list[str]) -> tuple[int, str, str]:
    """The exit status, the output and the errors of a command of Slurm. The
    variables of a job this process runs in are not for the jobs it submits;
    those that say where Slurm is, SLURM_CONF and SLURM_CONF_SERVER, are."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("SLURM_") or name.startswith(("SLURM_CONF", "SLURM_JWT"))
    }
    try:
        done = subprocess.run(
            words, capture_output=True, text=True, env=environment, timeout=120
        )
    except FileNotFoundError:
        raise InvalidParameter(
            f"{words[0]} is not found: a script with slurm= runs where jobs can be "
            "submitted"
        ) from None
    except subprocess.TimeoutExpired:
        return 1, "", f"{words[0]} gave no answer in 120 s"
    return done.returncode, done.stdout, done.stderr


class Slurm:
    """The job scripts of an active learning loop or a validation.

    Parameters
    ----------
    explore : str or os.PathLike, optional
        The job script of the molecular dynamics, and of the functions
        ``initial`` and ``test``; of a ``Validation``, of the potentials. A line of it holds ``{command}``, in the place of
        what the job runs, with the environment of MDAPY active. Default gpu.sh.
    label : str or os.PathLike, optional
        The job script of the labels, alike; of a ``Validation``, of the reference.
        Default gpu.sh.
    train : str or os.PathLike, optional
        The job script of the training, one job with a GPU, which only a loop needs;
        of a loop with ``mirap`` that of its commands, with the environment of mirap
        active. Default gpu.sh.
    tasks : int32 or dict, optional
        How many jobs share the runs or the labels of a round, or the numbers of the
        potentials or of the reference, or a dict of it
        for ``"explore"`` and ``"label"``. Default 1.
    poll : float64, optional
        The seconds between two looks at the queue. Default 300.

    Raises
    ------
    InvalidParameter
        If a job script is missing or has no ``{command}``.
    """

    def __init__(
        self,
        *,
        explore: str | os.PathLike = "gpu.sh",
        label: str | os.PathLike = "gpu.sh",
        train: str | os.PathLike = _TRAIN,
        tasks: int | Mapping[str, int] = 1,
        poll: float = 300.0,
    ):
        self.explore, self.label, self.train = Path(explore), Path(label), Path(train)
        given = ("explore", "label") + ("train",) * (self.train != Path(_TRAIN))
        for name in given:
            self._check(name)
        if not isinstance(tasks, Mapping):
            tasks = {"explore": tasks, "label": tasks}
        if set(tasks) - {"explore", "label"} or not all(
            int(n) == n and n >= 1 for n in tasks.values()
        ):
            raise InvalidParameter(
                "tasks must be a positive number, or a dict of them for explore and "
                f"label, not {tasks!r}"
            )
        self.tasks = {"explore": 1, "label": 1} | {k: int(n) for k, n in tasks.items()}
        if not poll >= 0:
            raise InvalidParameter(f"poll must not be negative, not {poll!r}")
        self.poll = float(poll)

    def _check(self, name: str) -> None:
        """Refuses a job script that is not there or takes no command."""
        path = getattr(self, name)
        if not path.is_file():
            raise InvalidParameter(f"{name}: there is no job script {path}")
        if "{command}" not in path.read_text(encoding="utf-8"):
            raise InvalidParameter(
                f"the job script {path} has no line with {{command}}, in the place of "
                "what the job runs"
            )

    def _queued(self, prefix: str) -> tuple[set[str] | None, str]:
        """The names of the jobs in the queue that begin with ``prefix``, or
        None and why the queue cannot be read. No other job is ever looked at."""
        status, out, err = _command(["squeue", "--me", "--noheader", "--format=%j"])
        if status:
            return None, err.strip() or f"squeue ended with status {status}"
        names = {line.strip() for line in out.splitlines()}
        return {name for name in names if name.startswith(prefix)}, ""

    def _submit(
        self, step: str, name: str, command: str, tasks: int, script: Path
    ) -> tuple[str | None, str]:
        """Writes the job script and submits it: the number of the job, or None
        and why it was refused."""
        text = getattr(self, step).read_text(encoding="utf-8")
        script.write_text(text.replace("{command}", command), encoding="utf-8")
        output = script.with_suffix(".%a.out" if tasks else ".0.out")
        words = ["sbatch", "--parsable", f"--job-name={name}", f"--output={output}"]
        if tasks:
            words.append(f"--array=0-{tasks - 1}")
        status, out, err = _command([*words, str(script)])
        if status:
            return None, err.strip() or f"sbatch ended with status {status}"
        return out.strip().split(";")[0], ""

    def __repr__(self) -> str:
        return (
            f"Slurm(explore={str(self.explore)!r}, label={str(self.label)!r}, "
            f"train={str(self.train)!r}, tasks={self.tasks}, poll={self.poll:g})"
        )
