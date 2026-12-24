# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Time and memory of MIRAP-X on crystals of CrCoNi (fcc, 4 CELLS^3 atoms), and
its energy at constant energy.

    python speed.py MODEL.txt CELLS ...         a force call and a step of dynamics
    python speed.py MODEL.txt drift CELLS PS    NVE from 600 K
    python speed.py MODEL.txt largest CELLS ... upwards until the memory ends
    python speed.py MODEL.txt profile CELLS     50 steps, for kernels.py

Memory: that of the process on the GPU as nvidia-smi gives it (with the 300 to
500 MiB of the CUDA context).
"""

import os
import statistics
import subprocess
import sys
import time

import numpy as np

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import MIRAP
from mdapy.simulation import MolecularDynamics


def memory():
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    ).stdout
    rows = [line.split(",") for line in out.splitlines()]
    own = [float(m) for pid, m in rows if pid.strip() == str(os.getpid())]
    return (own or [float(m) for _, m in rows] or [float("nan")])[0] / 1024


def alloy(cells):
    s = random_alloy(
        build_crystal("fcc", 3.50, elements="Ni", repeat=cells),
        {"Cr": 1, "Co": 1, "Ni": 1},
        seed=1,
    )
    x = np.asarray(s["positions"]) + np.random.default_rng(0).normal(
        scale=0.01, size=(len(s), 3)
    )
    return s.with_columns(positions=x)


def call(path, cells, precision, calls=12):
    pot, s = MIRAP(path, device="cuda", precision=precision), alloy(cells)
    n = len(s)
    for _ in range(3):
        pot.compute(s, ("energy", "forces"))
    t = []
    for _ in range(calls):
        t0 = time.perf_counter()
        r = pot.compute(s, ("energy", "forces"))
        t.append(1e3 * (time.perf_counter() - t0))
    ms = statistics.median(t)
    print(
        f"{n} atoms, {precision}: {ms:.2f} ms a call ({min(t):.2f} to {max(t):.2f}), {n / ms:.2f} katom step/s, "
        f"{memory():.2f} GiB; E/atom {r.energy / n:.6f}",
        flush=True,
    )


def steps(path, cells, count=40):
    pot, s = MIRAP(path, device="cuda"), alloy(cells)
    with MolecularDynamics(s, pot, timestep=0.001) as md:
        md.velocities(300, seed=1)
        md.run(10)
        t0 = time.perf_counter()
        md.run(count)
        ms = 1e3 * (time.perf_counter() - t0) / count
        print(
            f"{len(s)} atoms, dynamics: {ms:.2f} ms a step, {len(s) / ms:.2f} katom step/s, {memory():.2f} GiB",
            flush=True,
        )


def drift(path, cells, ps):
    s = alloy(cells)
    for precision in ("mixed", "double"):
        with MolecularDynamics(
            s, MIRAP(path, device="cuda", precision=precision), timestep=0.001
        ) as md:
            md.velocities(600, seed=1)
            md.run(int(ps * 1000), thermo=20)
            t, e = (
                np.asarray(md.thermo["time"]),
                np.asarray(md.thermo["total_energy"]) / len(s),
            )
        late = t > 0.2 * t[-1]
        slope = np.polyfit(t[late], 1e6 * e[late], 1)[0]
        print(
            f"NVE, {len(s)} atoms, {precision}: {slope:.3f} ueV/atom/ps after {0.2 * t[-1]:.2f} ps, spread "
            f"{1e6 * np.std(e[late]):.2f} ueV/atom",
            flush=True,
        )


if __name__ == "__main__":
    path, *rest = sys.argv[1:]
    if rest[0] == "drift":
        drift(path, int(rest[1]), float(rest[2]))
    elif rest[0] == "profile":
        steps(path, int(rest[1]))
    elif rest[0] == "largest":
        for c in map(int, rest[1:]):
            try:
                call(path, c, "mixed", calls=3)
            except Exception as error:
                print(f"{4 * c**3} atoms: {str(error)[:200]}", flush=True)
                break
    else:
        for c in map(int, rest):
            call(path, c, os.environ.get("PRECISION", "mixed"))
            steps(path, c)
