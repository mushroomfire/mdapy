# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""MIRAP-X on the GPU against mirap (float64, PyTorch), energies of the atoms,
forces and virial, for each choice of what the kernels keep.

    python check.py models MODEL.pt FOLDER      the model files (with mirap)
    python check.py reference FOLDER            mirap's results (with mirap)
    python check.py kernels FOLDER              the comparison (with this MDAPY)

Two models of five elements: that of MODEL.pt and the same with a ZBL takeover.
"""

import dataclasses
import os
import sys
import warnings
from pathlib import Path

import numpy as np

ELEMENTS = ["Cr", "Co", "Ni", "O", "Al"]
MODELS = ("plain", "takeover")
# largest differences allowed: relative to the largest number of a system
ALLOWED = {"double": 1e-10, "mixed": 1e-5}
KEPT = {
    "all kept": {},
    "none kept": {"MDAPY_MIRAP_KEEP": "0"},
    "some kept, small chunks": {"MDAPY_MIRAP_KEEP": "0.4", "MDAPY_MIRAP_CHUNK": "700"},
    "own products": {"MDAPY_MIRAP_BLAS": "0"},
}


def fcc(elements, a, repeat, jitter, rng, vacuum=0.0):
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    at = np.array(
        [[i, j, k] for i in range(repeat) for j in range(repeat) for k in range(repeat)]
    )
    x = (at[:, None] + base).reshape(-1, 3) * a
    x = x + rng.normal(scale=jitter, size=x.shape)
    cell = np.diag([a * repeat, a * repeat, a * repeat + vacuum])
    return x, cell, rng.choice(elements, len(x))


def systems():
    rng = np.random.default_rng(5)
    slanted = np.array([[4.1, 0.0, 0.0], [1.3, 3.9, 0.0], [0.7, 1.1, 4.4]])
    alone = np.array(
        [
            [25.0, 25, 25],
            [35, 35, 35],
            [40.4, 35, 35],
            [10, 10, 10],
            [12, 10, 10],
            [10, 35, 10],
            [10, 37.1, 10],
            [11.5, 36, 10.5],
        ]
    )
    return {
        "alloy, 5 elements": fcc(ELEMENTS, 3.7, 3, 0.15, rng),
        "alloy, 3 elements": fcc(ELEMENTS[:3], 3.55, 3, 0.1, rng),
        "one element": fcc(["Ni"], 3.52, 2, 0.05, rng),
        "slab": fcc(ELEMENTS[:3], 3.55, 3, 0.1, rng, vacuum=12.0),
        "slanted small cell": (
            rng.random((6, 3)) @ slanted,
            slanted,
            rng.choice(ELEMENTS, 6),
        ),
        "one atom": (
            np.zeros((1, 3)),
            2.5 * (np.ones((3, 3)) - np.eye(3)) * 0.72,
            np.array(["Ni"]),
        ),
        "squeezed (ZBL, takeover)": fcc(ELEMENTS, 2.75, 3, 0.1, rng),
        # atoms alone, a pair between the two cutoffs, pairs along the axes
        "scattered": (alone, 50.0 * np.eye(3), rng.choice(ELEMENTS, 8)),
    }


def models(source, folder):
    import torch
    from mirap.export import export_mirap
    from mirap.model import MIRAPModel
    from mirap.train import load_model

    torch.set_grad_enabled(False)
    plain = load_model(source, dtype=torch.float64)
    cfg = dataclasses.replace(plain.cfg, zbl_takeover=[0.75, 1.1])
    other = MIRAPModel(cfg, dtype=torch.float64)
    other.load_state_dict(plain.state_dict())
    for name, model in zip(MODELS, (plain, other)):
        export_mirap(model, str(folder / f"{name}.txt"), ELEMENTS)
        torch.save(
            {"config": dataclasses.asdict(model.cfg), "state_dict": model.state_dict()},
            folder / f"{name}.pt",
        )


def reference(folder):
    import torch
    from ase import Atoms
    from mirap.calculator import MIRAPCalculator, build_store

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in MODELS:
        calculator, out = (
            MIRAPCalculator(folder / f"{name}.pt", device=device, dtype=torch.float64),
            {},
        )
        for k, (x, cell, elements) in enumerate(systems().values()):
            atoms = Atoms(
                list(elements), positions=x, cell=cell, pbc=True, calculator=calculator
            )
            out[f"{k}_forces"] = atoms.get_forces()
            out[f"{k}_energies"] = calculator.results["energies"]
            # (the calculator gives the upper triangle of its virial alone)
            w = calculator.efv(
                build_store(
                    [
                        {
                            "natoms": len(x),
                            "species": list(elements),
                            "positions": x,
                            "cell": cell,
                        }
                    ],
                    calculator.model.cfg,
                    calculator.device,
                    torch.float64,
                ).collate([0]),
                create_graph=False,
            )[2]
            out[f"{k}_virial"] = w.detach().cpu().numpy().reshape(-1, 3, 3).sum(0)
        np.savez(folder / f"{name}.npz", **out)
        print("mirap:", name, "done", flush=True)


def kernels(folder):
    import mdapy
    from mdapy.calculators import MIRAP

    failed = False
    for name in MODELS:
        ref = np.load(folder / f"{name}.npz")
        for precision, allowed in ALLOWED.items():
            for choice, settings in KEPT.items():
                for key in (
                    "MDAPY_MIRAP_KEEP",
                    "MDAPY_MIRAP_CHUNK",
                    "MDAPY_MIRAP_BLAS",
                ):
                    os.environ.pop(key, None)
                os.environ.update(settings)
                pot = MIRAP(folder / f"{name}.txt", device="cuda", precision=precision)
                for k, (label, (x, cell, elements)) in enumerate(systems().items()):
                    s = mdapy.System(x, mdapy.Box(cell)).with_columns(element=elements)
                    r = pot.compute(
                        s, ("energy", "atomic_energies", "forces", "virial")
                    )
                    e, f, w = (
                        ref[f"{k}_{v}"] for v in ("energies", "forces", "virial")
                    )
                    got = (
                        np.asarray(r.atomic_energies),
                        np.asarray(r.forces),
                        np.asarray(r.virial),
                    )
                    d = [
                        abs(got[0] - e).max(),
                        abs(got[1] - f).max(),
                        abs(got[2] - w).max(),
                    ]
                    scale = [
                        max(1, abs(e).max()),
                        max(1, abs(f).max()),
                        max(1, abs(w).max()),
                    ]
                    e2 = got[2]
                    bad = any(not a <= allowed * b for a, b in zip(d, scale))
                    failed |= bad
                    print(
                        f"{name:9s}{precision:7s}{choice:25s}{label:26s} E_i {d[0]:.1e} eV  F {d[1]:.1e} eV/A "
                        f"(largest {scale[1]:.2g})  W {d[2]:.1e} eV (largest {scale[2]:.2g}, antisymmetric "
                        f"{abs(e2 - e2.T).max() / 2:.1e})"
                        f"{'  FAILED' if bad else ''}",
                        flush=True,
                    )
    print("FAILED" if failed else "PASS")
    return failed


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    task, *rest = sys.argv[1:]
    target = Path(rest[-1])
    target.mkdir(exist_ok=True)
    if task == "models":
        models(rest[0], target)
    else:
        sys.exit({"reference": reference, "kernels": kernels}[task](target))
