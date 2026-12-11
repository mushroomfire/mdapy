# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Small MIRAP model files for the tests: random weights (seed 0), the
descriptor scaling calibrated on the CrCoNi frames of mirap's tests.

Run with mirap installed (not in the test environment), from mirap's checkout:
    python make_models.py OUT_DIR
It writes OUT_DIR/<name>.txt (and <name>.pt, the checkpoint, for the reference).
"""

import os
import sys

MIRAP = os.environ.get("MIRAP", "/Users/herrwu/mypkg/mirap")
sys.path.insert(0, os.path.join(MIRAP, "kokkos", "check"))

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
}


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, config in MODELS.items():
        model = build(config, seed=0)
        export_mirap(model.float().double(), os.path.join(out, f"{name}.txt"))
        save_checkpoint(
            os.path.join(out, f"{name}.pt"), model.float(), {"preset": name}
        )
        size = os.path.getsize(os.path.join(out, f"{name}.txt"))
        print(f"{name}: {model.num_parameters()} parameters, {size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
