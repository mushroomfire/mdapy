# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""sbatch, squeue and scancel with a folder for a queue: ``queue/<id>.json`` is a
job, and the files ``refuse``, ``lose`` and ``silent`` make them fail."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(program, argv):
    queue = HERE / "queue"
    with open(HERE / "calls.log", "a") as log:
        log.write(json.dumps([program, *argv]) + "\n")
    if program == "squeue":
        if (HERE / "silent").exists():
            print(
                "slurm_load_jobs error: Unable to contact controller", file=sys.stderr
            )
            return 1
        assert argv == ["--me", "--noheader", "--format=%j"]
        for path in sorted(queue.glob("*.json")):
            print(json.loads(path.read_text())["name"])
        return 0
    assert program == "sbatch", "the loop cancels nothing"
    if (HERE / "refuse").exists():
        print("sbatch: error: QOSMaxSubmitJobPerUserLimit", file=sys.stderr)
        return 1
    options = dict(a[2:].partition("=")[::2] for a in argv if a.startswith("--"))
    assert set(options) <= {"parsable", "job-name", "output", "array"}
    number = 100 + len(list((HERE / "history").glob("*")))
    tasks = int(options["array"].split("-")[1]) + 1 if "array" in options else 0
    job = {"id": number, "name": options["job-name"], "tasks": tasks}
    job |= {"script": argv[-1], "output": options["output"]}
    (HERE / "history" / f"{number}").write_text(json.dumps(job))
    (queue / f"{number}.json").write_text(json.dumps(job))
    if (HERE / "lose").exists():  # submitted, but the answer never came
        print("sbatch: error: Socket timed out", file=sys.stderr)
        return 1
    print(f"{number};cluster")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[0]).name, sys.argv[1:]))
