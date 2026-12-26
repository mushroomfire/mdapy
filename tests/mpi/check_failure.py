# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The end of the work of several processes of which one fails, by mpirun:
check_failure.py CASE. alone: process 1 fails while the others wait for it in a
sum, as out of the memory of its GPU: the job ends with an error. every: all
fail, each with its own error. late: process 1 fails after the last sum, and
the others know. phonons: process 1 fails at its wave vector of the phonons, of
a DFT that computes nothing. log: the main process cannot write the log.
gpu: the GPU refuses memory to process 1 at the start of a dynamics there.
gpu x: the same in the first stage of MIRAP-X, before the processes exchange.
"dynamics|beads|minimize|neb start|middle|every": the potential of process 1
fails at its first forces or at some later step, or that of every process."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import DFT, EAM
from mdapy.core import _together
from mdapy.core._together import together
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure
from mdapy.simulation import MolecularDynamics, minimize, neb

sys.path.insert(0, str(Path(__file__).parents[1]))


class Nothing(DFT):
    """One atom whose response is none, and out of memory on process 1."""

    def __init__(self, comm):
        self.comm, self.smearing = comm, "fixed"
        # the settings that a response asks for
        self.functional, self.excitation, self.total_magnetization = "pbe", None, None
        self.constrain_moments, self.charge, self.dipole_correction = False, 0.0, None
        self.spin_orbit, self.spin_spiral = False, None

    def _fixed_density(self, system):
        return {"fermi": 0.0, "spins": 1, "bands": 4, "moments": None, "mesh": (1, 1, 1), "hubbard": None,
                "positions": np.zeros((1, 3)), "pseudos": [SimpleNamespace(ultrasoft=False)]}  # fmt: skip

    def _dynamical(self, fixed, counts, q, **given):
        if self.comm.Get_rank() == 1:
            raise MemoryError("no memory on process 1")
        return np.zeros((3, 3), dtype=complex)


comm, case = MPI.COMM_WORLD, sys.argv[1]
_together._FAILURE_WAIT = 1.0
rank = comm.Get_rank()


class Failing(EAM):
    """Copper, out of memory at a computation of forces."""

    calls, last = 0, 0  # last: the computation that fails, 0 for none

    def __count(self):
        Failing.calls += 1
        if Failing.calls == Failing.last:
            raise MemoryError(f"no memory on process {rank}")

    def compute(self, *args, **kwargs):
        self.__count()
        return super().compute(*args, **kwargs)

    def _split(self, *args, **kwargs):
        self.__count()
        return super()._split(*args, **kwargs)


def simulate(what, when):
    if when == "every" or rank == 1:
        Failing.last = {"start": 1, "middle": 9, "every": 9}[when]
    copper = Failing.zhou(["Cu"])
    assert type(copper) is Failing
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
    x = crystal["positions"]
    if what in ("dynamics", "beads"):
        beads = 3 if what == "beads" else 1
        with MolecularDynamics(crystal, copper, timestep=0.002, beads=beads) as md:
            md.velocities(300, seed=1)
            md.run(50, ensemble="nvt", thermostat="langevin", temperature=300, seed=2)
    elif what == "minimize":
        noise = np.random.default_rng(0).normal(0, 0.1, x.shape)
        minimize(crystal.with_columns(positions=x + noise), copper, max_force=1e-6)
    else:
        near = int(np.argsort(np.linalg.norm(x - x[0], axis=1))[1])
        moved, kept = x.copy(), np.arange(len(x)) != 0
        moved[near] = x[0]
        neb(crystal.filter(kept), crystal.with_columns(positions=moved).filter(kept),
            copper, images=6, max_force=1e-6)  # fmt: skip
    raise AssertionError(f"{case}: no failure after {Failing.calls} computations")


with together(comm):
    pass
try:
    if case == "phonons":
        atom = mdapy.System(np.zeros((1, 3)), mdapy.Box(5.0), elements=["Al"])
        structure = electronic_structure(atom, Nothing(comm))
        structure.phonons((3, 1, 1), symmetry=False)
    elif case == "log":
        crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
        MolecularDynamics(crystal, EAM.zhou(["Cu"]), log="/no/such/folder/md.log")
    elif case == "gpu":
        from mdapy.calculators import _gpu

        crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
        eam = EAM.zhou(["Cu"], device="cuda")  # its tables are on the GPU already
        if rank == 1:
            _gpu.cuda()._refuse_beyond(1)
        with MolecularDynamics(crystal, eam) as md:
            md.run(5)
    elif case == "gpu x":
        from mdapy.calculators import MIRAP, _gpu
        from mdapy.simulation._domain_device import DomainDeviceAtoms

        from calculators.mirap_files_of_any_size import write_mirap

        crystal = build_crystal("fcc", 3.56, elements="Ni", repeat=(12, 12, 12))
        path = Path(tempfile.mkdtemp()) / "x.txt"
        x = MIRAP(
            write_mirap(path, [8, 6, 4], [3, 2], [16], equivariant={}), device="cuda"
        )
        evaluate = DomainDeviceAtoms._evaluate

        def refused(self, *args):
            if rank == 1:
                _gpu.cuda()._refuse_beyond(1)
            return evaluate(self, *args)

        DomainDeviceAtoms._evaluate = refused
        with MolecularDynamics(crystal, x) as md:
            md.run(5)
        raise AssertionError("no memory was refused")
    elif " " in case:
        simulate(*case.split())
    with together(comm):
        if case == "every" or (case == "alone" and rank == 1):
            raise MemoryError(f"no memory on process {rank}")
        comm.allreduce(1)
        if rank == 1:
            raise MemoryError("no memory on process 1")
except (MemoryError, RuntimeError, InvalidParameter) as error:
    text = str(error)
for line in comm.gather(text) or []:
    print(line, flush=True)
