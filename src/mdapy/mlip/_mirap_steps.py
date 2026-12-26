# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What an active learning loop does with the commands of mirap, where it is asked
to use that program: a training, and the grades of the frames of a round with the
choice among them.

The loop copies this file into its folder, and the jobs run it with the Python
of mirap's environment, which need not have MDAPY: only the standard library
and NumPy are used.

All that the loop reads of mirap's own files is read here. mirap 1.1 tells in
``result.json`` how a training ended, in a report how the active set was built and
in a file which frames it chose; mirap 1.0 has none of them, and the same is found
from ``loss.out`` and from the frames.
"""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np


def _run(words):
    """Runs a command; its output is that of this process."""
    print("$", *words, flush=True)
    status = subprocess.run([str(word) for word in words]).returncode
    if status:
        raise SystemExit(f"{' '.join(map(str, words[:3]))} ended with status {status}")


def last_epoch(train):
    """The last epoch in the loss.out of a training, 0 before the first."""
    try:
        lines = (train / "loss.out").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return 0
    rows = [line.split() for line in lines if line.strip() and line[0] != "#"]
    return int(rows[-1][0]) if rows else 0


def read_result(train):
    """The result.json of a training, or None: of mirap 1.0, or not ended."""
    try:
        return json.loads((train / "result.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def finished(train):
    """Whether a training reached its last epoch. mirap ends with status 0 also
    where max_hours stopped it."""
    result = read_result(train)
    if result is not None:
        return result["finished"]
    with open(train / "input.toml", "rb") as file:
        return last_epoch(train) >= tomllib.load(file)["train"]["epochs"]


def read_grades(path):
    """The grade of each frame, from the file of mirap extrapolation grade."""
    with np.load(path) as file:
        return np.asarray(file["grade"], dtype=np.float64)


def training_notes(train):
    """What mirap 1.1 or train_mirap says of a training that the user should
    read."""
    notes = []
    valid = ((read_result(train) or {}).get("errors") or {}).get("valid")
    # held out frames without labels have no errors
    if valid and None not in (valid["E_rmse"], valid["F_rmse"]):
        notes.append(
            f"validation errors {valid['E_rmse']:.1f} meV/atom and "
            f"{valid['F_rmse']:.0f} meV/Å"
        )
    return notes


def active_set_notes(train):
    """What an active set of MDAPY or mirap 1.1 says that the user should read."""
    try:
        report = json.loads((train / "active.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if report["converged"]:
        return []
    return [
        "the active set did not converge: grades of its own training frames "
        f"reach {report['train_gamma_max']:.3g}"
    ]


def train(folder, mirap):
    """Trains, or goes on from the checkpoint. The file trained is written last and
    tells that all is done."""
    result = read_result(folder)
    if not (result and result["finished"]):
        _run([mirap, "train", folder / "input.toml"])
        if not finished(folder):
            print(f"epoch {last_epoch(folder)}: to be continued", flush=True)
            return
        result = read_result(folder)
    final = folder / "mirap_final.pt"
    if result is None or result["lammps_error"]:
        # mirap 1.0 says nowhere that the file is whole: it is written again
        _run([mirap, "export", final, folder / "part-mirap.txt"])
        os.replace(folder / "part-mirap.txt", folder / "mirap.txt")
    (folder / "part-trained").touch()
    os.replace(folder / "part-trained", folder / "trained")


def build_active_set(folder, mirap):
    """The environments that the grades of a model refer to: active.pt."""
    part = folder / "part-active.pt"
    build = [
        mirap,
        "extrapolation",
        "build",
        folder / "mirap_final.pt",
        folder / "train.xyz",
        "--out",
        part,
    ]
    if read_result(folder) is not None:
        build += ["--out-report", folder / "active.json"]
    _run(build)
    os.replace(part, folder / "active.pt")


def is_beyond(grade, max_grade):
    """Whether each grade is above the limit. One that is infinite, of an element
    without training atoms, is above every limit, and so is one that is no
    number."""
    return ~(np.isfinite(grade) & (grade <= max_grade))


def candidates(grade, run, max_grade):
    """The frames of each run up to and including the first beyond max_grade; a
    grade that is not a number ends the run before its frame."""
    kept = []
    for r in np.unique(run):
        frames = np.flatnonzero(run == r)
        beyond = np.flatnonzero(is_beyond(grade[frames], max_grade))
        if len(beyond):
            frames = frames[: beyond[0] + 1]
        kept.append(frames)
    kept = np.concatenate(kept)
    return kept[~np.isnan(grade[kept])]


def read_frames(path):
    """The text of each frame of an XYZ file, one after the other."""
    with open(path, encoding="utf-8") as file:
        while line := file.readline():
            yield "".join([line] + [file.readline() for _ in range(int(line) + 1)])


def chosen_frames(folder):
    """Which frames of candidates.xyz mirap extrapolation select chose."""
    if (folder / "selected.npz").exists():
        with np.load(folder / "selected.npz") as file:
            return file["index"].tolist()
    # mirap 1.0 only copies the chosen frames, as they are
    index = {text: i for i, text in enumerate(read_frames(folder / "candidates.xyz"))}
    return [index[text] for text in read_frames(folder / "selected.xyz")]


def choose(folder, grades, select):
    """Draws the random frames of a round and lets select(rest, count) choose among
    the rest. choice.json is written last and tells that all is done."""
    options = json.loads((folder / "input.json").read_text(encoding="utf-8"))
    kept = candidates(grades, np.array(options["run"]), options["max_grade"])
    rng = np.random.default_rng(options["seed"])
    drawn = np.sort(rng.permutation(kept)[: options["random"]])
    rest = np.setdiff1d(kept, drawn)
    chosen = []
    if len(rest) and options["chosen"]:
        chosen = rest[select(rest, options["chosen"])].tolist()
    part = folder / "part-choice.json"
    part.write_text(json.dumps({"random": drawn.tolist(), "chosen": chosen}))
    os.replace(part, folder / "choice.json")


def grade(folder, mirap):
    """Grades the frames of runs.xyz, draws the random ones and lets mirap choose
    among the rest."""
    trained = folder.parent / "train"
    model, active = trained / "mirap_final.pt", trained / "active.pt"
    if not active.exists():
        build_active_set(trained, mirap)
    part = folder / "part-grades.npz"
    _run([mirap, "extrapolation", "grade", model, active, folder / "runs.xyz", "--out", part])  # fmt: skip
    os.replace(part, folder / "grades.npz")

    def select(rest, count):
        wanted = set(rest.tolist())
        with open(
            folder / "candidates.xyz", "w", encoding="utf-8", newline="\n"
        ) as out:
            for i, text in enumerate(read_frames(folder / "runs.xyz")):
                if i in wanted:
                    out.write(text)
        select = [mirap, "extrapolation", "select", model, active, folder / "candidates.xyz"]  # fmt: skip
        select += ["--out", folder / "selected.xyz", "--max-frames", count]
        if read_result(trained) is not None:
            select += ["--out-grades", folder / "selected.npz"]
        _run(select)
        return chosen_frames(folder)

    choose(folder, read_grades(folder / "grades.npz"), select)


if __name__ == "__main__":
    {"train": train, "grade": grade}[sys.argv[1]](Path(sys.argv[2]), sys.argv[3])
