# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Parallel tempering against LAMMPS's temper, which needs LAMMPS with MPI and
the REPLICA package, one partition a replica: an argon crystal of Lennard-Jones
at four temperatures, the mean energies and the shares of the exchanges accepted
the same within their statistical errors. MDAPY_LAMMPS_NEB gives the command that
starts it, with {n} for the number of processes, such as
``mpirun -np {n} /path/to/lmp``."""

import os
import subprocess

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.simulation import ParallelTempering

COMMAND = os.environ.get("MDAPY_LAMMPS_NEB")
pytestmark = pytest.mark.skipif(
    not COMMAND, reason="MDAPY_LAMMPS_NEB names no MPI LAMMPS with REPLICA"
)

TEMPERATURES, STEPS, EVERY = (40.0, 44.0, 48.5, 53.5), 80000, 20
INPUT = """units metal
atom_style atomic
lattice fcc 5.35
region box block 0 3 0 3 0 3
create_box 1 box
create_atoms 1 box
mass 1 39.948
pair_style lj/cut 7.5
pair_coeff 1 1 0.0104 3.4
timestep 0.004
variable t world {temperatures}
variable seed world 11 12 13 14
velocity all create $t ${{seed}} dist gaussian mom yes
fix 1 all nve
fix 2 all langevin $t $t 0.2 ${{seed}} zero yes
thermo_style custom step pe
thermo_modify norm no format float %.10g
thermo {every}
temper {steps} {every} $t 2 0 4711
"""


def error(x):
    """The error of a mean, from 20 blocks."""
    blocks = x[: len(x) // 20 * 20].reshape(20, -1).mean(axis=1)
    return blocks.std(ddof=1) / np.sqrt(20)


def table(path, columns):
    lines = [line.split() for line in path.read_text().splitlines()]
    start = next(i for i, parts in enumerate(lines) if parts[:1] == ["Step"])
    rows = []
    for parts in lines[start + 1 :]:
        if len(parts) != columns:
            break
        rows.append([float(p) for p in parts])
    return np.array(rows)


def lammps(tmp_path):
    """The energies at each temperature, and whether each two neighbors traded
    at each of their attempts."""
    count = len(TEMPERATURES)
    (tmp_path / "in.temper").write_text(
        INPUT.format(
            temperatures=" ".join(map(str, TEMPERATURES)), steps=STEPS, every=EVERY
        )
    )
    command = COMMAND.format(n=count).split() + [
        "-partition", f"{count}x1", "-in", "in.temper", "-screen", "none",
    ]  # fmt: skip
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, timeout=1800)
    # the temperature of each partition after the exchange at each step
    level = table(tmp_path / "log.lammps", count + 1)[:, 1:].astype(int)
    logs = [table(tmp_path / f"log.lammps.{k}", 2)[:, 1] for k in range(count)]
    mine = np.stack(logs, axis=1)[1:]  # at step EVERY, 2 EVERY, ...
    before, after = level[:-1], level[1:]
    energies = np.empty_like(mine)
    np.put_along_axis(energies, before, mine, axis=1)
    at, then = np.argsort(before, axis=1), np.argsort(after, axis=1)
    traded = [
        (at[low % 2 :: 2, low] != then[low % 2 :: 2, low]).astype(float)
        for low in range(count - 1)
    ]
    return energies, traded


def test_argon_as_lammps(tmp_path):
    energies, traded = lammps(tmp_path)
    argon = build_crystal("fcc", 5.35, elements="Ar", repeat=(3, 3, 3))
    potential = LennardJones({"Ar": (0.0104, 3.4)}, 7.5)
    pt = ParallelTempering(argon, potential, TEMPERATURES, timestep=0.004, seed=3)
    pt.run(STEPS, exchange_every=EVERY, thermo=EVERY, thermostat_damping=0.2)
    skipped = 200
    for k, t in enumerate(TEMPERATURES):
        rows = pt.thermo.filter(pt.thermo["target"] == t)
        a, b = rows["potential_energy"].to_numpy()[skipped:], energies[skipped:, k]
        assert abs(a.mean() - b.mean()) < 4 * np.hypot(error(a), error(b))
        assert a.std() == pytest.approx(b.std(), rel=0.08)
    for share, b in zip(pt.exchanges["acceptance"], traded):
        assert 0.2 < share < 0.9
        assert share == pytest.approx(b.mean(), abs=4 * 2**0.5 * error(b))
