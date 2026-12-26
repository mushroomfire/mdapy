# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""A program with the commands and the files of mirap that learns nothing: its
model is always the same small MIRAP file, and the grade of a frame grows along
its run, infinite for an element that is not in the training set.
``behave.json`` beside it changes what it does, such as the version of mirap
whose files it writes."""

import hashlib
import json
import shutil
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def frames_of(path):
    with open(path, encoding="utf-8") as file:
        while line := file.readline():
            yield [line] + [file.readline() for _ in range(int(line) + 1)]


def number(frame, key):
    return int(frame[1].split(f" {key}=")[1].split()[0])


def grade_of(frame, scale):
    if any(line.startswith("Co") for line in frame[2:]):
        return float("inf")
    return scale * (number(frame, "frame") + 1) * (1 + 0.01 * number(frame, "run"))


def main(argv):
    behave = {"grade": 0.9, "epochs": 10**9, "die": "", "version": "1.0"}
    if (HERE / "behave.json").exists():
        behave |= json.loads((HERE / "behave.json").read_text())
    new = behave["version"] == "1.1"
    assert new or not {"--out-report", "--out-grades"} & set(argv)
    tool = argv[1] if argv[0] == "extrapolation" else argv[0]
    print("mirap", tool)
    if behave["die"] == tool:
        print("a bad argument")
        return 1
    if tool == "train":
        options = tomllib.loads(Path(argv[1]).read_text())["train"]
        out = Path(options["out_dir"])
        assert options["resume"] is True
        text = Path(options["train_xyz"]).read_bytes()
        log = out / "loss.out"
        # empty where the program was killed between opening the file and writing it
        rows = log.read_text().splitlines() if log.exists() else []
        rows = rows or ["# mirap loss.out 3"]
        first = len(rows)
        last = min(options["epochs"], first - 1 + behave["epochs"])
        rows += [f"{e} 1e-3 0.5" for e in range(first, last + 1)]
        log.write_text("\n".join(rows) + "\n")
        final = hashlib.sha1(text).hexdigest() + f" {last}"
        (out / "mirap_final.pt").write_text(final)
        # a file that a killed job may leave half written
        (out / "mirap.txt").write_text("half")
        if new:
            shutil.copyfile(HERE / "model.txt", out / "mirap.txt")
            ended = last == options["epochs"]
            result = {"finished": ended, "epoch": last, "epochs": options["epochs"]}
            result |= {"stopped": None if ended else "max_hours", "lammps_error": None}
            result["errors"] = {"valid": {"E_rmse": 3.14, "F_rmse": 45.2}}
            (out / "result.json").write_text(json.dumps(result))
    elif tool == "export":
        assert Path(argv[1]).read_text()
        shutil.copyfile(HERE / "model.txt", argv[2])
    elif tool == "build":
        Path(argv[argv.index("--out") + 1]).write_text(Path(argv[2]).read_text())
        if new:
            report = {"converged": False, "train_gamma_max": 1.3, "tol": 1.01}
            Path(argv[argv.index("--out-report") + 1]).write_text(json.dumps(report))
    elif tool == "grade":
        assert Path(argv[2]).read_text() == Path(argv[3]).read_text()
        grades = [grade_of(f, behave["grade"]) for f in frames_of(argv[4])]
        np.savez(argv[argv.index("--out") + 1], grade=np.array(grades))
    elif tool == "select":
        frames = list(frames_of(argv[4]))
        grades = np.array([grade_of(f, behave["grade"]) for f in frames])
        order = np.argsort(-grades, kind="stable")
        most = int(argv[argv.index("--max-frames") + 1])
        order = order[grades[order] > 1.01][:most]
        with open(argv[argv.index("--out") + 1], "w", encoding="utf-8") as out:
            for i in order:
                out.writelines(frames[i])
        if new:
            np.savez(
                argv[argv.index("--out-grades") + 1], index=order, grade=grades,
                grade_at_choice=grades[order],
            )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
