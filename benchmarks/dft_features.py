# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The newer parts of MDAPY's plane-wave DFT against Quantum ESPRESSO 7.6 on the
same input: the response to an electric field (epsilon_inf and the Born
effective charges against ph.x), the hybrid HSE06 on a mesh of k-points (the
total energy and the band gap on the mesh against pw.x), and spin-orbit
coupling (the magnetic anisotropy energy of iron, cobalt and nickel against
pw.x with lspinorb). PseudoDojo 0.4 PBE standard, scalar-relativistic and, for
spin-orbit coupling, fully relativistic, at the cutoffs of their normal hints;
both codes take every k-point of each mesh, without symmetry.

    python benchmarks/dft_features.py prepare FOLDER          # pseudopotentials, cases, inputs of QE
    python benchmarks/dft_features.py mdapy FOLDER [CASE ...]  # MDAPY on the GPU
    python benchmarks/dft_features.py qe FOLDER CASE           # reads FOLDER/qe/CASE*.out (and ph.x's tensors)
    python benchmarks/dft_features.py report FOLDER

The inputs of Quantum ESPRESSO are FOLDER/qe/CASE.in (and CASE-ph.in, run
after it in the same folder, or CASE-001.in and CASE-111.in, the two
directions of the moments); each runs in a folder of its own with ./tmp, and
its output goes to FOLDER/qe/CASE.out (CASE-001.out ...), pw.x's
data-file-schema.xml to CASE.xml and ph.x's tensors.xml to CASE-tensors.xml.
"""

import json
import math
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

BOHR = 0.529177210903  # Å
HARTREE = 27.211386245988  # eV
RY = 0.5 * HARTREE
SR = "https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz"
FR = "https://www.pseudo-dojo.org/pseudos/nc-fr-04_pbe_standard_upf.tgz"
HINTS = "https://raw.githubusercontent.com/PseudoDojo/ONCVPSP-PBE-PDv0.4/master/standard.djson"
TIGHT = 1e-14  # Ry, conv_thr of pw.x; MDAPY's tolerances below


def fcc(a):
    return 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])


def cases() -> dict:
    zincblende = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    rocksalt = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    out = {}
    # the response to a field: a shifted mesh, without Gamma
    for name, a, symbols, frac in (
        ("Si", 5.431, ["Si", "Si"], zincblende), ("C", 3.567, ["C", "C"], zincblende),
        ("SiC", 4.36, ["Si", "C"], zincblende), ("BN", 3.615, ["B", "N"], zincblende),
        ("AlAs", 5.66, ["Al", "As"], zincblende), ("MgO", 4.21, ["Mg", "O"], rocksalt),
        ("LiF", 4.03, ["Li", "F"], rocksalt), ("NaCl", 5.64, ["Na", "Cl"], rocksalt),
    ):  # fmt: skip
        out[f"eps-{name}"] = dict(
            kind="dielectric", cell=fcc(a), symbols=symbols, frac=frac, mesh=[6, 6, 6]
        )
    # HSE06 on a Gamma-centred mesh, q the same mesh
    for name, a, symbols, frac in (
        ("Si", 5.431, ["Si", "Si"], zincblende), ("C", 3.567, ["C", "C"], zincblende),
        ("SiC", 4.36, ["Si", "C"], zincblende), ("MgO", 4.21, ["Mg", "O"], rocksalt),
        ("LiF", 4.03, ["Li", "F"], rocksalt),
    ):  # fmt: skip
        out[f"hse-{name}"] = dict(
            kind="hse", cell=fcc(a), symbols=symbols, frac=frac, mesh=[3, 3, 3]
        )
    # spin-orbit coupling: the energy with the moments along two directions
    third = 1.0 / math.sqrt(3.0)
    out["soc-Fe"] = dict(kind="soc", cell=2.83 * (0.5 * (np.ones((3, 3)) - 2 * np.eye(3))), symbols=["Fe"],
                         frac=np.zeros((1, 3)), mesh=[12, 12, 12], moment=2.5,
                         directions={"001": [0, 0, 1], "111": [third, third, third]})  # fmt: skip
    out["soc-Ni"] = dict(kind="soc", cell=fcc(3.52), symbols=["Ni"], frac=np.zeros((1, 3)), mesh=[12, 12, 12],
                         moment=0.7, directions={"001": [0, 0, 1], "111": [third, third, third]})  # fmt: skip
    a, c = 2.507, 4.07
    hcp = np.array([[a, 0, 0], [-0.5 * a, 0.5 * math.sqrt(3) * a, 0], [0, 0, c]])
    out["soc-Co"] = dict(kind="soc", cell=hcp, symbols=["Co", "Co"], frac=np.array([[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]]),
                         mesh=[12, 12, 8], moment=1.7, directions={"001": [0, 0, 1], "100": [1, 0, 0]})  # fmt: skip
    return out


def download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=600) as response:
            path.write_bytes(response.read())
    return path


def unpack(tgz: Path, folder: Path, suffix: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz) as t:
        for member in t.getmembers():
            if member.isfile() and member.name.endswith(".upf"):
                (folder / (Path(member.name).stem + suffix)).write_bytes(
                    t.extractfile(member).read()
                )


def meshes(mesh, shifted: bool) -> np.ndarray:
    """Every k-point of a mesh, fractions, the third index fastest."""
    n = np.array(mesh)
    k = np.indices(mesh).reshape(3, -1).T + (0.5 if shifted else 0.0)
    return k / n


def prepare(folder: Path) -> None:
    pseudo = folder / "pseudo"
    unpack(download(SR, folder / "downloads" / "sr.tgz"), pseudo, ".upf")
    unpack(download(FR, folder / "downloads" / "fr.tgz"), pseudo, "_fr.upf")
    hints = json.loads(download(HINTS, pseudo / "standard.djson").read_text())[
        "pseudos_metadata"
    ]
    (folder / "cases").mkdir(parents=True, exist_ok=True)
    (folder / "qe").mkdir(parents=True, exist_ok=True)
    for name, case in cases().items():
        elements = list(dict.fromkeys(case["symbols"]))
        suffix = "_fr.upf" if case["kind"] == "soc" else ".upf"
        cutoff = max(float(hints[e]["hints"]["normal"]["ecut"]) for e in elements)
        record = {
            "name": name, "kind": case["kind"], "cell": np.asarray(case["cell"]).tolist(), "symbols": case["symbols"],
            "frac": np.asarray(case["frac"]).tolist(), "mesh": case["mesh"], "cutoff_hartree": cutoff,
            "pseudopotentials": {e: e + suffix for e in elements}, "moment": case.get("moment"),
            "directions": case.get("directions"),
        }  # fmt: skip
        (folder / "cases" / f"{name}.json").write_text(json.dumps(record, indent=1))
        for label, text in qe_inputs(record, folder.resolve()).items():
            (folder / "qe" / f"{name}{label}.in").write_text(text)
    print(f"prepared {folder}: {len(cases())} cases")


def qe_inputs(case: dict, folder: Path) -> dict:
    """The inputs of pw.x (and ph.x) of a case, by the suffix of their names;
    each runs in a folder of its own (qe/NAME), the pseudopotentials those of
    FOLDER/pseudo."""
    cell = np.array(case["cell"])
    elements = list(dict.fromkeys(case["symbols"]))
    species = "\n".join(f"{e} 1.0 {case['pseudopotentials'][e]}" for e in elements)
    positions = "\n".join(
        f"{s} {x:.12f} {y:.12f} {z:.12f}"
        for s, (x, y, z) in zip(case["symbols"], case["frac"])
    )
    rows = "\n".join(" ".join(f"{v:.12f}" for v in row) for row in cell)
    ecut = 2.0 * case["cutoff_hartree"]
    common = (
        f"&system\n  ibrav = 0, nat = {len(case['symbols'])}, ntyp = {len(elements)}, ecutwfc = {ecut}, "
        f"ecutrho = {4 * ecut}, nosym = .true., noinv = .true.{{system}}\n/\n"
        f"&electrons\n  conv_thr = {TIGHT}, mixing_beta = 0.3, electron_maxstep = 300\n/\n"
        f"ATOMIC_SPECIES\n{species}\nCELL_PARAMETERS angstrom\n{rows}\nATOMIC_POSITIONS crystal\n{positions}\n"
    )
    head = f"&control\n  calculation = 'scf', pseudo_dir = '{folder / 'pseudo'}', outdir = './tmp', tprnfor = .true.\n/\n"
    kind = case["kind"]
    if kind == "dielectric":
        k = meshes(case["mesh"], True)
        points = (
            f"K_POINTS crystal\n{len(k)}\n"
            + "\n".join(f"{a:.12f} {b:.12f} {c:.12f} 1.0" for a, b, c in k)
            + "\n"
        )
        pw = head + common.format(system="") + points
        ph = ("phonons\n&inputph\n  prefix = 'pwscf', outdir = './tmp', fildyn = 'dyn', epsil = .true., "
              "trans = .false., tr2_ph = 1e-18\n/\n0.0 0.0 0.0\n")  # fmt: skip
        return {"": pw, "-ph": ph}
    if kind == "hse":
        n1, n2, n3 = case["mesh"]
        system = (f", input_dft = 'hse', nqx1 = {n1}, nqx2 = {n2}, nqx3 = {n3}, x_gamma_extrapolation = .false., "
                  "exxdiv_treatment = 'none', nbnd = 12")  # fmt: skip
        return {
            "": head
            + common.format(system=system)
            + f"K_POINTS automatic\n{n1} {n2} {n3} 0 0 0\n"
        }
    out = {}
    n1, n2, n3 = case["mesh"]
    for label, direction in case["directions"].items():
        d = np.array(direction, dtype=float) / np.linalg.norm(direction)
        theta, phi = math.degrees(math.acos(d[2])), math.degrees(math.atan2(d[1], d[0]))
        valence = valence_of(folder, case, elements[0])
        system = (", noncolin = .true., lspinorb = .true., occupations = 'smearing', smearing = 'mv', "
                  f"degauss = {0.1 / RY:.10f}, starting_magnetization(1) = {case['moment'] / valence:.10f}, "
                  f"angle1(1) = {theta:.10f}, angle2(1) = {phi:.10f}")  # fmt: skip
        out[f"-{label}"] = (
            head
            + common.format(system=system)
            + f"K_POINTS automatic\n{n1} {n2} {n3} 0 0 0\n"
        )
    return out


def valence_of(folder: Path, case: dict, element: str) -> float:
    text = (folder / "pseudo" / case["pseudopotentials"][element]).read_text()
    return float(re.search(r'z_valence="\s*([-+.\dEe]+)', text).group(1))


def mdapy(folder: Path, names: list[str]) -> None:
    from mdapy.calculators._dft import scf
    from mdapy.calculators._dft.upf import read_upf

    (folder / "results").mkdir(parents=True, exist_ok=True)
    for path in sorted((folder / "cases").glob("*.json")):
        case = json.loads(path.read_text())
        if names and case["name"] not in names:
            continue
        elements = list(dict.fromkeys(case["symbols"]))
        pps = [
            read_upf(folder / "pseudo" / case["pseudopotentials"][e]) for e in elements
        ]
        kinds = [elements.index(s) for s in case["symbols"]]
        cell = np.array(case["cell"]) / BOHR
        frac = np.array(case["frac"])
        tight = dict(
            energy_tolerance=1e-12,
            density_tolerance=1e-14,
            max_iterations=300,
            symmetry=False,
        )
        began = time.perf_counter()
        row = {"case": case["name"], "code": "MDAPY"}
        if case["kind"] == "dielectric":
            r = scf.run(cell, frac, kinds, pps, case["cutoff_hartree"], kgrid=tuple(case["mesh"]),
                        offset=(0.5, 0.5, 0.5), dielectric=True, stress=False, **tight)  # fmt: skip
            row.update(converged=bool(r["converged"] and r["dielectric_converged"]),
                       epsilon=np.asarray(r["dielectric"]).tolist(), born=np.asarray(r["born_charges"]).tolist(),
                       energy_ev=float(r["energy"]) * HARTREE)  # fmt: skip
        elif case["kind"] == "hse":
            r = scf.run(cell, frac, kinds, pps, case["cutoff_hartree"], kgrid=tuple(case["mesh"]), functional="hse",
                        bands=12, stress=False, gamma=False, **tight)  # fmt: skip
            e = np.asarray(r["eigenvalues"]) * HARTREE
            occupied = int(round(sum(pps[k].valence for k in kinds) / 2))
            row.update(converged=bool(r["converged"]), energy_ev=float(r["energy"]) * HARTREE,
                       top=float(e[:, occupied - 1].max()), bottom=float(e[:, occupied].min()))  # fmt: skip
        else:
            energies = {}
            for label, direction in case["directions"].items():
                d = np.array(direction, dtype=float) / np.linalg.norm(direction)
                r = scf.run(cell, frac, kinds, pps, case["cutoff_hartree"], kgrid=tuple(case["mesh"]),
                            smearing="marzari-vanderbilt", sigma=0.1 / HARTREE, spin_orbit=True,
                            magmoms=np.tile(case["moment"] * d, (len(kinds), 1)), stress=False, **tight)  # fmt: skip
                energies[label] = float(r["energy"]) * HARTREE
                row.setdefault("converged", True)
                row["converged"] = row["converged"] and bool(r["converged"])
                row[f"magnetization_{label}"] = np.asarray(r["magnetization"]).tolist()
            row["energies_ev"] = energies
        row["seconds"] = round(time.perf_counter() - began, 1)
        print(
            json.dumps({k: v for k, v in row.items() if k not in ("born",)}), flush=True
        )
        (folder / "results" / f"{case['name']}-mdapy.json").write_text(json.dumps(row))


def eigenvalues_of(xml: str) -> np.ndarray:
    """The eigenvalues (K, bands) in eV of pw.x's data-file-schema.xml."""
    blocks = re.findall(r"<eigenvalues[^>]*>(.*?)</eigenvalues>", xml, re.S)
    return np.array([[float(x) for x in b.split()] for b in blocks]) * HARTREE


def qe(folder: Path, name: str) -> None:
    case = json.loads((folder / "cases" / f"{name}.json").read_text())
    out = folder / "qe"
    row = {"case": name, "code": "Quantum ESPRESSO"}

    def energy(text):
        return (
            float(re.findall(r"^!\s+total energy\s+=\s+([-\d.]+) Ry", text, re.M)[-1])
            * RY
        )

    if case["kind"] == "soc":
        energies, converged = {}, True
        for label in case["directions"]:
            text = (out / f"{name}-{label}.out").read_text()
            converged = converged and "convergence has been achieved" in text
            energies[label] = energy(text)
        row.update(converged=converged, energies_ev=energies)
    else:
        text = (out / f"{name}.out").read_text()
        row.update(
            converged="convergence has been achieved" in text, energy_ev=energy(text)
        )
        version = re.search(r"Program PWSCF v\.(\S+)", text)
        row["version"] = version.group(1) if version else None
        if case["kind"] == "hse":
            e = eigenvalues_of((out / f"{name}.xml").read_text())
            electrons = float(
                re.search(r"number of electrons\s+=\s+([\d.]+)", text).group(1)
            )
            occupied = int(round(electrons / 2))
            row.update(
                top=float(e[:, occupied - 1].max()), bottom=float(e[:, occupied].min())
            )
        else:
            tensors = (out / f"{name}-tensors.xml").read_text()

            def values(tag):
                found = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", tensors, re.S)
                return np.array([float(x) for x in found.group(1).split()])

            atoms = len(case["symbols"])
            row["epsilon"] = (
                values("DIELECTRIC_CONSTANT").reshape((3, 3), order="F").tolist()
            )
            row["born"] = (
                values("EFFECTIVE_CHARGES_EU")
                .reshape((3, 3, atoms), order="F")
                .transpose(2, 0, 1)
                .tolist()
            )
    (folder / "results").mkdir(parents=True, exist_ok=True)
    (folder / "results" / f"{name}-qe.json").write_text(json.dumps(row))
    print(json.dumps(row)[:300])


def report(folder: Path) -> None:
    rows = {}
    for path in sorted((folder / "results").glob("*.json")):
        r = json.loads(path.read_text())
        rows.setdefault(r["case"], {})[r["code"]] = r
    print("**The response to an electric field** (ε∞ and Z*, a 6×6×6 mesh without Γ)\n")
    print(
        "| Crystal | ε∞ MDAPY | ε∞ ph.x | largest Δε | Z* of the first atom, MDAPY | Z*, ph.x | largest ΔZ* |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, r in rows.items():
        if not name.startswith("eps-") or len(r) < 2:
            continue
        m, q = r["MDAPY"], r["Quantum ESPRESSO"]
        em, eq = np.array(m["epsilon"]), np.array(q["epsilon"])
        zm, zq = np.array(m["born"]), np.array(q["born"])
        print(
            f"| {name[4:]} | {np.trace(em) / 3:.6f} | {np.trace(eq) / 3:.6f} | {np.abs(em - eq).max():.1e} | "
            f"{np.trace(zm[0]) / 3:+.6f} | {np.trace(zq[0]) / 3:+.6f} | {np.abs(zm - zq).max():.1e} |"
        )
    print("\n**HSE06** (a 3×3×3 mesh through Γ, q on the same mesh)\n")
    print("| Crystal | gap MDAPY (eV) | gap pw.x (eV) | Δgap (meV) | ΔE (meV/atom) |")
    print("|---|---:|---:|---:|---:|")
    for name, r in rows.items():
        if not name.startswith("hse-") or len(r) < 2:
            continue
        m, q = r["MDAPY"], r["Quantum ESPRESSO"]
        gm, gq = m["bottom"] - m["top"], q["bottom"] - q["top"]
        print(
            f"| {name[4:]} | {gm:.5f} | {gq:.5f} | {1e3 * (gm - gq):+.3f} | {1e3 * (m['energy_ev'] - q['energy_ev']) / 2:+.4f} |"
        )
    print("\n**Spin-orbit coupling** (the magnetic anisotropy energy, μeV per atom)\n")
    print("| Crystal | directions | MDAPY | pw.x | difference |")
    print("|---|---|---:|---:|---:|")
    for name, r in rows.items():
        if not name.startswith("soc-") or len(r) < 2:
            continue
        m, q = r["MDAPY"]["energies_ev"], r["Quantum ESPRESSO"]["energies_ev"]
        a, b = list(m)
        atoms = len(
            json.loads((folder / "cases" / f"{name}.json").read_text())["symbols"]
        )
        dm, dq = 1e6 * (m[b] - m[a]) / atoms, 1e6 * (q[b] - q[a]) / atoms
        print(f"| {name[4:]} | {b} − {a} | {dm:+.2f} | {dq:+.2f} | {dm - dq:+.2f} |")


if __name__ == "__main__":
    command, folder = sys.argv[1], Path(sys.argv[2])
    if command == "prepare":
        prepare(folder)
    elif command == "mdapy":
        mdapy(folder, sys.argv[3:])
    elif command == "qe":
        qe(folder, sys.argv[3])
    else:
        report(folder)
