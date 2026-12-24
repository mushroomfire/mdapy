# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Run under mpirun on two processes or four: processes without atoms in
MDAPY's dynamics and minimizations on the processor, against one process.
check_gpu_empty.py checks the same on GPUs.

across, apart: two crystals across the box from each other, near enough to be
    the ghosts of the two processes without atoms or not; four processes
left: the last atoms of a process leave it in the run and stay its ghosts

Prints "ok" on the first process, or raises.

    MDAPY_NUM_THREADS=1 mpirun -np 4 python tests/mpi/check_empty.py
"""

import tempfile
from pathlib import Path

import numpy as np
from mpi4py import MPI

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, ZBL, LennardJones, Morse, Overlay
from mdapy.simulation import MolecularDynamics, _domain, minimize

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
world = _domain.world
# the bricks stay even, however the atoms crowd into some of them
_domain._UNEVEN = np.inf

lj = LennardJones({"Cu": (0.4, 2.3)}, 5.0)
POTENTIALS = {
    "EAM": EAM.zhou(["Cu"]),
    "Lennard-Jones": lj,
    "Morse": Morse({"Cu": (0.3429, 1.3588, 2.866)}, 5.5),
    # of other elements: the atoms and the ghosts computed as a system
    "whole": Overlay([lj, ZBL(["Cu", "Ni"], 1.0, 2.0)]),
}


def crystal():
    x = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 4, 4))["positions"]
    return x + np.random.default_rng(7).normal(scale=0.05, size=x.shape)


def across(gap):
    x, thick = crystal() + [1.0, gap / 2, gap / 2], 4 * 3.6 + gap
    both = np.concatenate([x, x + [0.0, thick, thick]])
    box = mdapy.Box(np.diag([9.2, 2 * thick, 2 * thick]), pbc=(False,) * 3)
    return mdapy.System(both, box, elements="Cu")


def leaving():
    x = crystal()
    x += np.array([1.0, 1.0, 39.7]) - x.min(axis=0)
    box = mdapy.Box(np.diag([14.0, 20.0, 80.0]), pbc=(False,) * 3)
    v = np.random.default_rng(1).normal(scale=2.0, size=x.shape) + [0, 0, 25.0]
    return mdapy.System(x, box, elements="Cu").with_columns(velocities=v)


def run(system, potential, restart):
    with MolecularDynamics(system, potential, timestep=0.001) as md:
        for _ in md.iterate(
            60, save_every=60, thermo=10, restart=restart, restart_every=30
        ):
            pass
        relaxed = minimize(system, potential, max_force=1e-9, max_steps=20).system
        thermo = [np.stack(md.thermo[c].to_numpy()) for c in md.thermo.columns]
        return [md.system["positions"], md.system["velocities"],
                relaxed["positions"], *thermo]  # fmt: skip


kinds = {"left": leaving()}
if size == 4:
    kinds |= {"across": across(1.0), "apart": across(60.0)}
held = []
borders = _domain.Bricks.borders


def counted(self, *args):
    out = borders(self, *args)
    held.append((self.local, len(out[1]) - self.local))
    return out


_domain.Bricks.borders = counted
folder = Path(comm.bcast(tempfile.mkdtemp() if rank == 0 else None, root=0))
for name, potential in POTENTIALS.items():
    for kind, system in kinds.items():
        held.clear()
        split = run(system, potential, folder / "split.restart")
        every = comm.allgather(list(held))
        if kind == "left":  # the process below the middle had the last plane
            one = every[size // 2 - 1]
            assert one[0][0] > 0 and one[-1][0] == 0 and one[-1][1] > 0, one
        else:
            half = len(system) // 2
            assert [h[0][0] for h in every] == [half, 0, 0, half], every
            assert [h[0][1] > 0 for h in every[1:3]] == [kind == "across"] * 2
        if rank == 0:
            _domain.world = lambda: None
            try:
                alone = run(system, potential, folder / "alone.restart")
            finally:
                _domain.world = world
            for a, b in zip(split, alone):
                np.testing.assert_allclose(
                    a, b, rtol=1e-9, atol=1e-8, err_msg=f"{name} {kind}"
                )
        comm.Barrier()
if rank == 0:
    print("ok", size, "processes")
