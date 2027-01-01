# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Electrons in real time on several processes, run by mpirun with mpi4py (on
one GPU where there is no other), against one: silicon in a laser pulse, its
k-points shared by two and three processes, whose files one process goes on
from; the same with atoms that move; and a proton that crosses aluminium with
both spins, its density passed device to device and through the host. Run as a
script under mpirun, it writes what the first process gets."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mdapy import System
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import (
    LaserPulse,
    electronic_stopping,
    laser_excitation,
)  # fmt: skip

from dft import espresso, gpu

PULSE = LaserPulse(6.0, field=2.0, duration=0.001, polarization=(0, 0, 1))


def pulse(comm=None, **options):
    cell = 0.5 * 5.43 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    silicon = System(np.array([[0, 0, 0], [0.26, 0.24, 0.25]]) @ cell, cell,
                     elements=["Si"] * 2)  # fmt: skip
    dft = DFT(170, pseudopotentials={"Si": espresso.pseudo("Si_std.upf")}, kpoints=(2, 2, 2),
              functional="lda_pw", smearing="fixed", sigma=0.0, tolerance=1e-9, comm=comm)  # fmt: skip
    r = laser_excitation(silicon, dft, PULSE, after=0.0002, **options)
    last = "excited_electrons" if r.positions is None else "velocities"
    return {"energies": r.energies, "current": r.current, last: getattr(r, last)}


def moving(comm=None):
    return pulse(comm, move_atoms=True)


def proton(comm=None):
    a = 4.05
    fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    metal = System(a * np.vstack([fcc, [[0.25, 0.3, 0.2]]]), a * np.eye(3),
                   elements=["Al"] * 4 + ["H"])  # fmt: skip
    files = {e: espresso.pseudo(f"{e}_std.upf") for e in ("Al", "H")}
    dft = DFT(170, pseudopotentials=files, kpoints=(2, 1, 1), functional="lda_pw",
              magmoms={"H": 0.5, "Al": 0.0}, tolerance=1e-8, comm=comm)  # fmt: skip
    r = electronic_stopping(metal, dft, [2.5e4], (1, 0, 0), distance=1.5, skip=0.2)
    return {"gains": r.gains[0], "forces": r.forces[0]}


CASES = {"pulse": pulse, "moving": moving, "proton": proton}

if __name__ == "__main__":  # under mpirun
    from mpi4py import MPI

    out, case, transport, folder = sys.argv[1:]
    scf._GROUP_TRANSPORT = transport
    options = {"restart": folder} if folder else {}
    found = CASES[case](MPI.COMM_WORLD, **options)
    if MPI.COMM_WORLD.Get_rank() == 0:
        np.savez(out, **found)
    sys.exit()

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)


@pytest.mark.parametrize(
    ("case", "ranks", "transport"),
    [
        ("pulse", 2, "auto"),
        ("pulse", 3, "host"),
        ("moving", 2, "auto"),
        ("proton", 2, "device"),
    ],
)
def test_as_one_process(tmp_path, case, ranks, transport):
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("no mpirun")
    pytest.importorskip("mpi4py")
    one = CASES[case]()
    out, tests = tmp_path / "found.npz", str(Path(__file__).resolve().parents[1])
    folder = tmp_path / "restart" if case == "pulse" else ""
    env = {**os.environ,
           "PYTHONPATH": os.pathsep.join(filter(None, [tests, os.environ.get("PYTHONPATH")]))}  # fmt: skip
    subprocess.run([mpirun, "-np", str(ranks), "--oversubscribe", sys.executable, __file__, str(out),
                    case, transport, str(folder)], env=env, check=True, timeout=1800)  # fmt: skip
    with np.load(out) as many:
        for name, value in one.items():
            np.testing.assert_allclose(many[name], value, rtol=0, err_msg=name,
                                       atol=1e-6 * max(1.0, np.nanmax(np.abs(value))))  # fmt: skip
    if folder:  # the ground state of all, on one
        with np.load(folder / "ground.npz") as ground:
            assert {f"bands_{i}" for i in range(ground["occupations"].shape[1])} <= set(ground.files)  # fmt: skip
        (folder / "pulse.npz").unlink()
        again = pulse(restart=folder)
        np.testing.assert_allclose(again["energies"], one["energies"], atol=1e-6)


def test_more_processes_than_k_points():
    class Many:
        def Get_size(self):  # noqa: N802
            return 99

        def Get_rank(self):  # noqa: N802
            return 0

        def Allreduce(self, *_):  # noqa: N802
            raise AssertionError

    dft_of = DFT(170, pseudopotentials={"Al": espresso.pseudo("Al_std.upf")}, kpoints=(2, 2, 2),
                 gpu=0, comm=Many())  # fmt: skip
    metal = System(np.zeros((1, 3)), 2.03 * (1 - np.eye(3)), elements=["Al"])
    with pytest.raises(InvalidParameter, match="99 are more than the"):
        laser_excitation(metal, dft_of, PULSE)
    with pytest.raises(InvalidParameter, match="99 are more than the 8 of"):
        dft_of._real_time(metal)
