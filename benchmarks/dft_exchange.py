# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The exchange interactions of bcc iron from flat spin spirals, the runs of
"Exchange interactions" in docs/dft/verification.md: a = 2.84 Å, PBE, Fe_std
of PseudoDojo (in the folder MDAPY_PSEUDO_DIR), Gaussian smearing of 0.1 eV,
a tolerance of 1e-8 eV.

    python benchmarks/dft_exchange.py iron FOLDER MESH K [ENCUT]
    python benchmarks/dft_exchange.py planewaves FOLDER K ENCUT
    python benchmarks/dft_exchange.py report FOLDER

iron runs exchange on a mesh of MESH wave vectors and K k-points along each
vector, at ENCUT eV (1200), and writes FOLDER/exchange_MESH_K[_ENCUT].log (a
line per spiral), .json (its numbers) and .pkl (the Exchange). planewaves
gives the energies of the six spirals of the stiffness along [100] in three
ways: each spin on the plane waves within the cutoff at its own wave vectors
against the ferromagnet, the same against the spiral with every moment along
z, and both spins on the plane waves of k against the ferromagnet. report
prints the table of every exchange_*.json of FOLDER."""

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.properties import _magnetism
from mdapy.properties.magnetism import exchange

A = 2.84  # Å
HARTREE, BOHR = 27.211386245988, 0.529177210903


def iron() -> mdapy.System:
    cell = A / 2 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1.0]])
    # the inputs, checked before any field: the volume and the nearest neighbour
    assert abs(abs(np.linalg.det(cell)) - 11.4532) < 1e-3
    assert abs(np.linalg.norm(cell, axis=1).min() - 2.4595) < 1e-3
    return mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])


def calculator(k: int, encut: float, **options) -> DFT:
    pseudo = os.path.join(os.environ["MDAPY_PSEUDO_DIR"], "Fe_std.upf")
    settings = dict(kpoints=(k, k, k), smearing="gaussian", sigma=0.1, tolerance=1e-8,
                    magmoms={"Fe": 2.2}, pseudopotentials={"Fe": pseudo})  # fmt: skip
    settings.update(options)
    return DFT(encut, **settings)


def run_iron(folder: Path, mesh: int, k: int, encut: float) -> None:
    tag = f"{mesh}_{k}" + ("" if encut == 1200.0 else f"_{encut:.0f}")
    start = time.time()
    result = exchange(iron(), calculator(k, encut), mesh=mesh,
                      log=folder / f"exchange_{tag}.log")  # fmt: skip
    with open(folder / f"exchange_{tag}.pkl", "wb") as f:
        pickle.dump(result, f)
    numbers = {
        "mesh": mesh, "k": k, "encut": encut, "wall": time.time() - start,
        "spirals": result.spirals.to_dict(as_series=False),
        "shells": result.shells.to_dict(as_series=False),
        "stiffness": result.stiffness.tolist(), "stiffness_error": result.stiffness_error,
        "curie_mean_field": result.curie_mean_field, "curie_rpa": result.curie_rpa,
        "moment": result.moment, "moment_change": result.moment_change,
    }  # fmt: skip
    (folder / f"exchange_{tag}.json").write_text(json.dumps(numbers))
    print(result.shells.head(6))
    print(f"D {result.stiffness[0, 0]:.1f} +- {result.stiffness_error:.1f} meV Å², "
          f"T_C {result.curie_mean_field:.0f} and {result.curie_rpa:.0f} K")  # fmt: skip


def planewaves(folder: Path, k: int, encut: float) -> None:
    system = iron()
    reciprocal = 2 * np.pi * np.linalg.inv(system.box.matrix).T
    _, cartesian = _magnetism._point_group(system, np.array([2.2]))
    directions, steps = _magnetism._stiffness_waves(reciprocal, cartesian)
    waves = np.outer(steps, directions[0]) @ np.linalg.inv(reciprocal)
    # one density cutoff for every run, that of the longest spiral of a mesh (H)
    longest = np.linalg.norm(np.array([0.5, -0.5, 0.5]) @ reciprocal) * BOHR
    ecutrho = max(
        4 * encut, 0.5 * (np.sqrt(8 * encut / HARTREE) + longest) ** 2 * HARTREE
    )
    dft = calculator(k, encut, ecutrho=ecutrho)
    with_zero = np.vstack([np.zeros((1, 3)), waves])
    own = dft._spirals(system, with_zero)
    of_k = dft._spirals(system, with_zero, centred=np.ones(len(with_zero), dtype=bool))
    rows = []
    for i, q in enumerate(waves):
        along = calculator(k, encut, ecutrho=ecutrho, magmoms=[[0.0, 0.0, 2.2]],
                           spin_spiral=tuple(q), symmetry=False)  # fmt: skip
        along_z = float(along.compute(system).energy)
        rows.append({
            "q": float(steps[i]),
            "own": 1e3 * (own[i + 1]["energy"] - own[0]["energy"]),
            "own_against_z": 1e3 * (own[i + 1]["energy"] - along_z),
            "of_k": 1e3 * (of_k[i + 1]["energy"] - of_k[0]["energy"]),
        })  # fmt: skip
        print(rows[-1], flush=True)
    numbers = {"k": k, "encut": encut, "ferromagnet": own[0]["energy"], "spirals": rows}
    (folder / f"planewaves_{k}_{encut:.0f}.json").write_text(json.dumps(numbers))


def report(folder: Path) -> None:
    print("| mesh | k | cutoff (eV) | J1 | J2 | J3 | J4 | D | fits | T_C mean field | "
          "T_C RPA | moment | change |")  # fmt: skip
    for path in sorted(folder.glob("exchange_*.json")):
        r = json.loads(path.read_text())
        j = (r["shells"]["J"] + [float("nan")] * 4)[:4]
        print(f"| {r['mesh']} | {r['k']} | {r['encut']:.0f} | "
              + " | ".join(f"{x:.2f}" for x in j)
              + f" | {r['stiffness'][0][0]:.0f} | {r['stiffness_error']:.0f} | "
              f"{r['curie_mean_field']:.0f} | {r['curie_rpa']:.0f} | {r['moment']:.3f} | "
              f"{100 * r['moment_change']:.0f} % |")  # fmt: skip


if __name__ == "__main__":
    command, target = sys.argv[1], Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)
    if command == "iron":
        cutoff = float(sys.argv[5]) if len(sys.argv) > 5 else 1200.0
        run_iron(target, int(sys.argv[3]), int(sys.argv[4]), cutoff)
    elif command == "planewaves":
        planewaves(target, int(sys.argv[3]), float(sys.argv[4]))
    elif command == "report":
        report(target)
    else:
        raise SystemExit(__doc__)
