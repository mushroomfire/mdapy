# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Labels of a training set per GPU-hour: MDAPY against pw.x of Quantum
ESPRESSO 7.6 on the same GPU, on small cells made as for a machine-learned
potential (generate_structures, seed 0: bulk cells of 2 to 32 atoms, a fifth
of them slabs and clusters), each label an energy, forces and stress.

    python benchmarks/dft_labels.py prepare FOLDER COUNT              # no GPU
    python benchmarks/dft_labels.py mdapy FOLDER FAMILY LABEL [FIRST LAST] [--at-once N]
    python benchmarks/dft_labels.py qe FOLDER FAMILY LABEL OUTPUTS    # read pw.x
    python benchmarks/dft_labels.py report FOLDER

prepare writes COUNT cells of each family, FOLDER/cells-FAMILY.json, and the
input of pw.x for each, FOLDER/qe/FAMILY-i.in, with its default mixing
(plain, 0.7; 0.3 with spin, where 0.7 diverges) and FAMILY-i-tf.in with its
local Thomas-Fermi screening (0.3). The families, with the pseudopotentials
in FOLDER/pseudo and their suggested cutoffs:

    al      SSSP's PAW Al (pslibrary), 30 / 240 Ry, no spin
    crconi  SSSP's ultrasoft Cr, Co, Ni (GBRV), 45 / 360 Ry, 1 muB per atom
    feni    pslibrary's PAW Fe and Ni with semicore, 71 / 496 Ry, 1 muB per atom

Both codes take the same k-points (a Gamma-centred mesh of |b_i| / 0.25 1/Å,
2 pi included), Gaussian smearing of 0.1 eV, the same number of bands (the
rule of both, written into the input), and stop at 1e-6 eV per cell (pw.x's
conv_thr, MDAPY's tolerance) within 100 steps (300 for local-TF). mdapy runs
the calculator's defaults on the GPU of the process and appends one JSON line
per cell to FOLDER/results/FAMILY-mdapy-LABEL.jsonl, the wall time of each
label from the calculator's creation to its result; with --at-once N, N
threads of the process share the GPU, each taking the next cell as it
finishes one, every cell with a calculator of its own (N = 1, the default,
labels one cell after another); qe reads the outputs
OUTPUTS/FAMILY-i.out (and -tf.out, run where the first failed) into
FOLDER/results/FAMILY-qe-LABEL.jsonl; report prints, for each family and
label, the labels converged, the GPU-hours (the span of the batch when the
cells ran side by side) and labels per GPU-hour, counting the failed runs,
and the largest energy difference against the first MDAPY label.
"""

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

RY = 13.605693122994  # eV
HARTREE = 27.211386245988  # eV
BOHR = 0.529177210903  # Å
KSPACING = 0.25  # 1/Å
SIGMA = 0.1  # eV
TOLERANCE = 1e-6  # eV per cell

FAMILIES = {
    "al": dict(
        elements=["Al"], volume=(14.0, 19.0), magmoms=None, cutoffs=(30, 240),
        pseudo={"Al": "Al.pbe-n-kjpaw_psl.1.0.0.UPF"},
    ),
    "crconi": dict(
        elements=["Cr", "Co", "Ni"], volume=(10.0, 13.5), magmoms=1.0, cutoffs=(45, 360),
        pseudo={"Cr": "cr_pbe_v1.5.uspp.F.UPF", "Co": "Co_pbe_v1.2.uspp.F.UPF", "Ni": "ni_pbe_v1.4.uspp.F.UPF"},
    ),
    "feni": dict(
        elements=["Fe", "Ni"], volume=(10.0, 13.0), magmoms=1.0, cutoffs=(71, 496),
        pseudo={"Fe": "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", "Ni": "Ni.pbe-spn-kjpaw_psl.1.0.0.UPF"},
    ),
}  # fmt: skip


def valence_of(path: Path) -> float:
    text = path.read_text(errors="ignore")
    m = re.search(r'z_valence\s*=\s*"\s*([-+0-9.EeDd]+)', text) or re.search(
        r"([-+0-9.EeDd]+)\s+Z valence", text
    )
    return float(m.group(1).replace("D", "E").replace("d", "e"))


def mesh_of(cell: np.ndarray) -> list[int]:
    b = 2 * math.pi * np.linalg.inv(cell).T
    return [max(1, math.ceil(float(np.linalg.norm(v)) / KSPACING - 1e-8)) for v in b]


def bands_of(electrons: float) -> int:
    # both codes' rule for smearing
    return max(math.ceil(1.2 * electrons / 2), math.ceil(electrons / 2) + 4)


def prepare(folder: Path, count: int) -> None:
    from mdapy.mlip import generate_structures

    (folder / "qe").mkdir(parents=True, exist_ok=True)
    for name, f in FAMILIES.items():
        made = generate_structures(f["elements"], count, volume=f["volume"], seed=0)
        cells = []
        for s in made.structures:
            t = s.table
            cells.append({
                "box": np.asarray(s.box.matrix).tolist(), "origin": np.asarray(s.box.origin).tolist(),
                "positions": np.asarray(t["positions"].to_list()).tolist(),
                "elements": t["element"].to_list(), "pbc": [bool(b) for b in s.box.pbc],
            })  # fmt: skip
        (folder / f"cells-{name}.json").write_text(json.dumps(cells))
        valence = {e: valence_of(folder / "pseudo" / p) for e, p in f["pseudo"].items()}
        for i, c in enumerate(cells):
            write_qe(folder, name, i, c, valence)
        sizes = [len(c["elements"]) for c in cells]
        print(name, len(cells), "cells,", sum(sizes), "atoms, largest", max(sizes))


def write_qe(folder: Path, name: str, i: int, c: dict, valence: dict) -> None:
    f = FAMILIES[name]
    cell, el = np.array(c["box"]), c["elements"]
    frac = (np.array(c["positions"]) - np.array(c["origin"])) @ np.linalg.inv(cell)
    kinds = [e for e in f["elements"] if e in el]
    electrons = sum(valence[e] for e in el)
    ecut, erho = f["cutoffs"]
    spin, beta = "", 0.7
    if f["magmoms"]:
        beta = 0.3
        spin = ", nspin = 2, " + ", ".join(
            f"starting_magnetization({k + 1}) = {f['magmoms'] / valence[e]:.10f}" for k, e in enumerate(kinds)
        )  # fmt: skip
    mesh = mesh_of(cell)
    lines = [
        "&control", '  calculation = "scf", pseudo_dir = "PSEUDO", outdir = "./tmp",',
        "  tprnfor = .true., tstress = .true., disk_io = 'none'", "/", "&system",
        f"  ibrav = 0, nat = {len(el)}, ntyp = {len(kinds)}, ecutwfc = {ecut}, ecutrho = {erho}, nbnd = {bands_of(electrons)},",
        f"  occupations = 'smearing', smearing = 'gaussian', degauss = {SIGMA / RY:.10f}{spin}", "/",
        "&electrons", f"  conv_thr = {TOLERANCE / RY:.4e}, mixing_beta = {beta}, electron_maxstep = 100", "/",
        "ATOMIC_SPECIES", *[f"{e} 1.0 {f['pseudo'][e]}" for e in kinds],
        "CELL_PARAMETERS angstrom", *[" ".join(f"{x:.12f}" for x in r) for r in cell],
        "ATOMIC_POSITIONS crystal", *[f"{e} " + " ".join(f"{x:.12f}" for x in p) for e, p in zip(el, frac)],
        "K_POINTS automatic", " ".join(map(str, mesh)) + " 0 0 0",
    ]  # fmt: skip
    text = "\n".join(lines) + "\n"
    (folder / "qe" / f"{name}-{i}.in").write_text(text)
    tf = text.replace(
        f"mixing_beta = {beta}", "mixing_mode = 'local-TF', mixing_beta = 0.3"
    )
    (folder / "qe" / f"{name}-{i}-tf.in").write_text(
        tf.replace("electron_maxstep = 100", "electron_maxstep = 300")
    )


def run_mdapy(
    folder: Path, name: str, label: str, first: int, last: int | None, at_once: int = 1
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from mdapy import Box, System
    from mdapy.calculators import DFT

    f = FAMILIES[name]
    cells = json.loads((folder / f"cells-{name}.json").read_text())
    out = folder / "results" / f"{name}-mdapy-{label}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    ecut, erho = f["cutoffs"]
    lock = threading.Lock()
    start = time.perf_counter()

    def label_one(i: int) -> None:
        c = cells[i]
        system = System(np.array(c["positions"]), Box(np.array(c["box"]), c["origin"], c["pbc"]), elements=c["elements"])  # fmt: skip
        pseudos = {
            e: str(folder / "pseudo" / f["pseudo"][e]) for e in set(c["elements"])
        }
        magmoms = (
            None if not f["magmoms"] else {e: f["magmoms"] for e in set(c["elements"])}
        )
        began = time.perf_counter()
        row = {
            "index": i,
            "atoms": len(c["elements"]),
            "kpoints": mesh_of(np.array(c["box"])),
            "at_once": at_once,
        }
        dft = None
        try:
            dft = DFT(ecut * RY, ecutrho=erho * RY, pseudopotentials=pseudos, magmoms=magmoms,
                      kspacing=KSPACING, smearing="gaussian", sigma=SIGMA, tolerance=TOLERANCE)  # fmt: skip
            r = dft.compute(system, ("energy", "forces", "virial"))
            row.update(converged=True, energy_ev=float(r.energy), steps=int(dft.last["iterations"]),
                       forces=np.asarray(r.forces).round(6).tolist(), stress=np.asarray(r.stress).round(6).tolist())  # fmt: skip
            if f["magmoms"]:
                row["magnetization"] = float(dft.last["magnetization"])
        # not converged, or out of memory with many cells at once
        except Exception as error:
            row.update(converged=False, error=f"{type(error).__name__}: {error}"[:200])
        if dft is not None and dft.last and "gpu_memory" in dft.last:
            row["gpu_memory"] = dft.last["gpu_memory"]
        ended = time.perf_counter()
        # the cell's own time, and its span within the batch (the cells of a batch overlap when at_once > 1)
        row.update(
            seconds=round(ended - began, 2),
            began=round(began - start, 2),
            ended=round(ended - start, 2),
        )
        with lock:
            print(json.dumps({k: v for k, v in row.items() if k not in ("forces", "stress", "gpu_memory")}), flush=True)  # fmt: skip
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    indices = range(first, len(cells) if last is None else last)
    if at_once == 1:
        for i in indices:
            label_one(i)
    else:
        # each thread takes the next cell as it finishes one, every cell with a calculator of its own
        with ThreadPoolExecutor(at_once) as pool:
            list(pool.map(label_one, indices))
    print(
        f"batch of {len(indices)} cells, {at_once} at once: {time.perf_counter() - start:.1f} s",
        flush=True,
    )


def seconds_of(text: str) -> float:
    m = re.search(r"PWSCF\s*:.*CPU\s+(.*?)\s*WALL", text)
    if m is None:
        return float("nan")
    value, total = m.group(1).replace(" ", ""), 0.0
    for amount, unit in re.findall(r"([\d.]+)([hms])", value):
        total += float(amount) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total


def read_qe(folder: Path, name: str, label: str, outputs: Path) -> None:
    cells = json.loads((folder / f"cells-{name}.json").read_text())
    out = folder / "results" / f"{name}-qe-{label}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(len(cells)):
        row = {
            "index": i,
            "atoms": len(cells[i]["elements"]),
            "seconds": 0.0,
            "runs": [],
        }
        for tag in ("", "-tf"):
            path = outputs / f"{name}-{i}{tag}.out"
            if not path.exists():
                continue
            text = path.read_text(errors="ignore")
            ok = "convergence has been achieved" in text
            row["seconds"] += seconds_of(text)
            row["runs"].append({"mixing": tag or "default", "converged": ok})
            if ok:
                steps = re.search(r"convergence has been achieved in\s+(\d+)", text)
                row.update(converged=True, mixing=tag or "default", steps=int(steps.group(1)),
                           energy_ev=float(re.findall(r"!\s+total energy\s+=\s+(\S+)\s+Ry", text)[-1]) * RY)  # fmt: skip
                m = re.findall(r"total magnetization\s+=\s+(\S+)", text)
                if m:
                    row["magnetization"] = float(m[-1])
                break
        row.setdefault("converged", False)
        rows.append(row)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(name, label, sum(r["converged"] for r in rows), "of", len(rows), "converged")


def report(folder: Path) -> None:
    print("| Family | Code, hardware | At once | Converged | GPU-hours | Labels per GPU-hour | ΔE against MDAPY, largest (meV/atom) |")  # fmt: skip
    print("|---|---|---:|---:|---:|---:|---:|")
    for name in FAMILIES:
        files = sorted((folder / "results").glob(f"{name}-*.jsonl"))
        tables = {
            p.stem[len(name) + 1 :]: [json.loads(x) for x in p.read_text().splitlines()]
            for p in files
        }
        ours = next((v for k, v in sorted(tables.items()) if k.startswith("mdapy")), [])
        reference = {r["index"]: r for r in ours if r.get("converged")}
        for key, rows in tables.items():
            done = [r for r in rows if r.get("converged")]
            at_once = max(r.get("at_once", 1) for r in rows)
            # cells side by side share the GPU: the batch's span, not the sum of their times
            if at_once > 1:
                hours = (
                    max(r["ended"] for r in rows) - min(r["began"] for r in rows)
                ) / 3600
            else:
                hours = sum(r["seconds"] for r in rows) / 3600
            de = [abs(r["energy_ev"] - reference[r["index"]]["energy_ev"]) / r["atoms"] * 1000
                  for r in done if r["index"] in reference]  # fmt: skip
            print(f"| {name} | {key} | {at_once} | {len(done)} of {len(rows)} | {hours:.3f} | {len(done) / hours:.1f} "
                  f"| {max(de) if de else float('nan'):.2e} |")  # fmt: skip


if __name__ == "__main__":
    command, folder = sys.argv[1], Path(sys.argv[2])
    if command == "prepare":
        prepare(folder, int(sys.argv[3]))
    elif command == "mdapy":
        args = sys.argv[5:]
        at_once = 1
        if "--at-once" in args:
            k = args.index("--at-once")
            at_once = int(args[k + 1])
            del args[k : k + 2]
        span = [int(x) for x in args[:2]]
        run_mdapy(folder, sys.argv[3], sys.argv[4], span[0] if span else 0, span[1] if len(span) > 1 else None, at_once)  # fmt: skip
    elif command == "qe":
        read_qe(folder, sys.argv[3], sys.argv[4], Path(sys.argv[5]))
    else:
        report(folder)
