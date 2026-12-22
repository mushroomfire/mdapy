# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Small MIRAP model files for the tests: random weights (seed 0), the
descriptor scaling calibrated on the CrCoNi frames of mirap's tests.

Run with mirap installed (not in the test environment), from mirap's checkout:
    python make_models.py OUT_DIR [NAME ...]
It writes OUT_DIR/<name>.txt (and <name>.pt, the checkpoint, for the reference).
"""

import os
import sys

MIRAP = os.environ.get("MIRAP", "/Users/herrwu/mypkg/mirap")
sys.path.insert(0, os.path.join(MIRAP, "kokkos", "check"))

import make_model  # noqa: E402
import numpy as np  # noqa: E402
from make_model import PRESETS, build  # noqa: E402
from mirap.export import export_mirap  # noqa: E402
from mirap.train import save_checkpoint  # noqa: E402

BASE = dict(
    type_names=["Cr", "Co", "Ni"],
    cutoff_radial=5.0,
    cutoff_angular=4.0,
    n_basis=6,
    widths=[8, 6, 4, 4],
    probe_ranks=[2, 2, 1],
    gram_degrees=[1, 2],
    diag_degrees=[3],
    couplings=[[2, 1, 1]],
    diag_triples=[[1, 1, 2], [1, 2, 3]],
    film_modes=2,
    neurons=[16],
)
MODELS = {
    "plain": BASE,
    "per_type_cutoffs": {
        **BASE,
        "cutoff_radial_per_type": [4.8, 5.0, 4.9],
        "cutoff_angular_per_type": [3.8, 4.0, 3.9],
    },
    "zbl_takeover": {
        **BASE,
        "zbl": 2.4,
        "zbl_typewise_factor": 0.7,
        "zbl_takeover": [0.8, 1.0],
        "zbl_takeover_pairs": {"Co-Ni": [2.2, 2.6]},
    },
    "experts": {**BASE, "neurons": [16, 8], "type_embedding_dim": 4, "mole_experts": 2},
    "one_message": {
        **BASE,
        "mp": {
            "channels": 6,
            "l_max": 2,
            "widths": [6, 4, 3],
            "n_basis": 6,
            "probe_ranks": [2, 2],
            "hidden": 6,
        },
    },
    "two_messages": {
        **BASE,
        "mp": {
            "layers": [
                {
                    "channels": 6,
                    "l_max": 2,
                    "widths": [6, 4, 3],
                    "n_basis": 6,
                    "probe_ranks": [2, 2],
                    "hidden": 6,
                },
                {"channels": 4, "l_max": 1, "n_basis": 6, "hidden": 0, "cutoff": 3.6},
            ]
        },
    },
    # the descriptor of mirap's S tier, whose readout the GPU runs as generated
    # code in mixed precision (src/cuda/mirap_readouts), under a narrow net
    "tier_s": {**PRESETS["rel_S"], "neurons": [16]},
    # with the magnetic moments of the atoms (a mirap with spin models): a local
    # model with every part of the spin section, and one of scalars, without
    # quadrupoles, behind a message layer and with experts
    "magnetic": {
        **BASE,
        "cutoff_radial_per_type": [4.8, 5.0, 4.9],
        "cutoff_angular_per_type": [3.8, 4.0, 3.9],
        "zbl": 2.4,
        "zbl_typewise_factor": 0.7,
        "zbl_takeover": [0.8, 1.0],
        "spin": {"widths": [5, 3, 2], "quadrupole": 2, "geometry": 3, "cutoff": 3.9},
    },
    "magnetic_message": {
        **BASE,
        "neurons": [16, 8],
        "type_embedding_dim": 4,
        "mole_experts": 2,
        "mp": {
            "channels": 6,
            "l_max": 2,
            "widths": [6, 4, 3],
            "n_basis": 6,
            "probe_ranks": [2, 2],
            "hidden": 6,
        },
        "spin": {"widths": [4, 3], "quadrupole": 0, "geometry": 2},
    },
    # more channels and radial functions than the kernels of the GPU for mirap's
    # own sizes take, and a net of two layers
    "magnetic_wide": {
        **BASE,
        "n_basis": 10,
        "neurons": [12, 8],
        "spin": {"widths": [9, 5, 3, 2], "quadrupole": 3, "geometry": 5},
    },
}

read_xyz = make_model.read_xyz


def with_moments(path):
    """The frames of a file with random moments of up to 2.5 Bohr magnetons."""
    rng = np.random.default_rng(0)
    frames = read_xyz(path)
    for frame in frames:
        u = rng.normal(size=(frame["natoms"], 3))
        sizes = rng.uniform(0.0, 2.5, frame["natoms"])
        frame["magmoms"] = u * (sizes / np.linalg.norm(u, axis=1))[:, None]
    return frames


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    names = sys.argv[2:] or list(MODELS)
    for name in names:
        config = MODELS[name]
        make_model.read_xyz = with_moments if "spin" in config else read_xyz
        model = build(config, seed=0)
        if name == "magnetic":
            model.spin.range = [2.5, 2.5, 2.5]
        export_mirap(model.float().double(), os.path.join(out, f"{name}.txt"))
        save_checkpoint(
            os.path.join(out, f"{name}.pt"), model.float(), {"preset": name}
        )
        size = os.path.getsize(os.path.join(out, f"{name}.txt"))
        print(f"{name}: {model.num_parameters()} parameters, {size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
