# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Makes the files of this folder with mirap: small models with random
parameters, frames, and the extrapolation grades of mirap in double precision.

    python make_files.py        (in an environment with mirap)
"""

import tempfile
from pathlib import Path

import numpy as np
import torch
from mirap import extrapolation
from mirap.common.data import read_xyz
from mirap.export import export_mirap
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import build_store, save_checkpoint

HERE = Path(__file__).parent
ELEMENTS = ["Cr", "Co", "Ni"]
BASE = {
    "type_names": ELEMENTS,
    "cutoff_radial": 5.0,
    "cutoff_angular": 4.0,
    "widths": [8, 4, 3],
    "n_basis": 6,
    "neurons": [16],
    "type_embedding_dim": 4,
}
MESSAGES = {
    "channels": 8,
    "l_max": 1,
    "widths": [8, 4],
    "probe_ranks": [2],
    "hidden": 8,
    "n_basis": 6,
}
KINDS = {
    "experts": {"neurons": [16, 12], "mole_experts": 3},
    "one_message": {"mp": MESSAGES},
    "no_linear": {"readout_linear": False},
}
CHOSEN = 8


def crystals(rng, count, constants, shakes):
    """Shaken fcc cells of 32 atoms with random elements."""
    corners = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    cells = np.stack(np.meshgrid(*[range(2)] * 3, indexing="ij"), -1).reshape(-1, 3)
    x = (cells[:, None] + corners).reshape(-1, 3)
    found = []
    for k in range(count):
        a, shake = constants[k % len(constants)], shakes[k % len(shakes)]
        positions = x * a + rng.normal(0, shake, (32, 3))
        found.append((rng.choice(ELEMENTS, 32), positions, np.eye(3) * 2 * a))
    return found


def write(path, frames):
    with open(path, "w") as file:
        for elements, positions, cell in frames:
            lattice = " ".join(f"{v:.17g}" for v in cell.ravel())
            file.write(
                f'{len(elements)}\nLattice="{lattice}" '
                'Properties=species:S:1:pos:R:3 pbc="T T T"\n'
            )
            for element, x in zip(elements, positions):
                file.write(f"{element} " + " ".join(f"{v:.17g}" for v in x) + "\n")


def save(name, frames):
    elements, positions, cells = (np.array(x) for x in zip(*frames))
    np.savez_compressed(
        HERE / f"{name}.npz", elements=elements, positions=positions, cells=cells
    )


def model(frames, kind):
    torch.manual_seed(0)
    made = MIRAPModel(MIRAPConfig(**(BASE | kind)), dtype=torch.float64).eval()
    with torch.no_grad():  # the experts start equal, and the linear part at zero
        for name, p in made.named_parameters():
            if name == "lin_w" or (
                made.cfg.mole_experts and name.startswith(("mole_", "w_hidden"))
            ):
                p.add_(0.1 * torch.randn_like(p))
    store = build_store(frames, made.cfg, torch.device("cpu"), torch.float64)
    made.calibrate([store.collate(list(range(len(frames))))])
    return made


def main():
    rng = np.random.default_rng(3)
    # so few that the rows of one_message do not span all directions
    train = crystals(rng, 10, [3.5, 3.55, 3.6], [0.05, 0.1])
    # further and further from them, and two frames twice
    new = crystals(rng, 16, [3.55, 3.4, 3.8, 3.2], [0.08, 0.15, 0.3])
    new += [new[1], new[3]]
    save("train", train)
    save("new", new)
    options = {"dtype": "float64", "device": "cpu", "batch_atoms": 4096}
    with tempfile.TemporaryDirectory() as folder:
        paths = [
            str(Path(folder) / name)
            for name in ("train.xyz", "new.xyz", "model.pt", "active.pt")
        ]
        write(paths[0], train)
        write(paths[1], new)
        for name, kind in KINDS.items():
            made = model(read_xyz(paths[0]), kind)
            save_checkpoint(paths[2], made)
            export_mirap(made, str(HERE / f"{name}.txt"))
            active = extrapolation.build_active_set(
                paths[2], paths[0], paths[3], **options
            )
            of = (paths[2], paths[3], paths[1])
            grades = extrapolation.compute_gamma(*of, per_atom=True, **options)
            chosen = extrapolation.select_structures(*of, max_frames=CHOSEN, **options)
            np.savez_compressed(
                HERE / f"{name}.npz",
                inside=grades["gamma_atoms"],
                outside=grades["gamma_res_atoms"],
                frames=grades["grade"],
                chosen=chosen["index"],
                **{e.name: e.src.numpy() for e in active.elements},
            )


if __name__ == "__main__":
    main()
