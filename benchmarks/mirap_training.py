# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The time of an epoch of a MIRAP training by MDAPY and by mirap, from the
same input file on the same GPU.

    python benchmarks/mirap_training.py input FRAMES.xyz M run.toml [KEY=VALUE ...]
    python benchmarks/mirap_training.py mdapy run.toml FOLDER
    python benchmarks/mirap_training.py mirap run.toml FOLDER

input writes the file of `mirap train` that both read: the elements of the
frames, the size of the model, cutoffs of 6 and 5 Å, 5 epochs, a tenth of the frames held out, mirap
compiled, and what KEY=VALUE adds in TOML, as batch_size=128, batch_atoms=30000 or
mole_experts=false. The other two train and print a line of JSON: the versions,
the GPU, the time of each epoch in seconds as the program writes it in
loss.out, the median of those after the first (mirap compiles during the
first), the wall time of the whole call, the most memory its arrays held on
the GPU in GiB, and the errors of the held-out frames after the last epoch."""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

MODEL_KEYS = ("mole_experts", "cutoff_radial", "cutoff_angular")


def write_input(frames, preset, path, extra):
    from mdapy.io import read_trajectory

    elements = set()
    for frame in read_trajectory(frames):
        elements.update(frame["element"].tolist())
    model = {"type_names": json.dumps(sorted(elements)), "preset": f'"{preset}"',
             "cutoff_radial": "6.0", "cutoff_angular": "5.0"}  # fmt: skip
    train = {"train_xyz": f'"{Path(frames).resolve()}"', "valid_ratio": "0.1",
             "epochs": "5", "compile": "true"}  # fmt: skip
    for item in extra:
        key, value = item.split("=")
        (model if key in MODEL_KEYS else train)[key] = value
    lines = []
    for name, table in (("model", model), ("train", train)):
        lines += [f"[{name}]", *(f"{key} = {value}" for key, value in table.items())]
    Path(path).write_text("\n".join(lines) + "\n")


def run_mdapy(path, folder):
    from mdapy.mlip import _trainer, train_mirap

    part = _trainer.module()
    part.memory_peak(True)
    began = time.perf_counter()
    train_mirap(folder, settings=path)
    wall = time.perf_counter() - began
    return {"mdapy": version("mdapy")}, wall, part.memory_peak()


def run_mirap(path, folder):
    import torch
    from mirap.train import main

    text = Path(path).read_text() + f'out_dir = "{Path(folder).resolve()}"\n'
    Path(folder).mkdir(parents=True, exist_ok=True)
    given = Path(folder) / "given.toml"
    given.write_text(text)
    began = time.perf_counter()
    main([str(given)])
    wall = time.perf_counter() - began
    versions = {"mirap": version("pymirap"), "torch": torch.__version__}
    return versions, wall, torch.cuda.max_memory_allocated()


if sys.argv[1] == "input":
    write_input(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
else:
    program, path, folder = sys.argv[1:4]
    run = {"mdapy": run_mdapy, "mirap": run_mirap}[program]
    versions, wall, peak = run(path, folder)
    rows = np.loadtxt(Path(folder) / "loss.out")
    record = {"program": program, "input": Path(path).stem, **versions,
              "epochs": rows[:, -1].tolist(), "epoch": float(np.median(rows[1:, -1])),
              "wall": round(wall, 1), "memory": round(peak / 2**30, 2),
              "valid": rows[-1, 6:9].tolist()}  # fmt: skip
    print(json.dumps(record), flush=True)
