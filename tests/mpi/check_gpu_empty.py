# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Run under mpirun on a machine with a GPU, on two processes or four: the
processes that hold no atoms, for every potential MDAPY splits on GPUs.

forces: two crystals across the box from each other, near enough to be the
    ghosts of the processes without atoms (across) or not (apart), the energy,
    the forces and the virial against those of one process, in double
    precision and in mixed; four processes
left: a run in which the last atoms of a process leave it and stay its
    ghosts, against the run of one process, and that computation again

Prints the largest differences and "ok" on the first process, or raises.
Arguments choose among forces, left and the names of the potentials.

    MDAPY_NUM_THREADS=1 mpirun -np 4 python tests/mpi/check_gpu_empty.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from mpi4py import MPI

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import (
    ADP,
    EAM,
    MEAM,
    MIRAP,
    NEP,
    LennardJones,
    StillingerWeber,
    Tersoff,
)
from mdapy.simulation import MolecularDynamics, _domain, _domain_device
from mdapy.simulation._domain_device import DomainDeviceAtoms

sys.path.insert(0, str(Path(__file__).parents[1]))
from calculators.meam_files import CASES as MEAMS  # noqa: E402
from calculators.meam_files import write_library, write_parameters  # noqa: E402
from calculators.mirap_files_of_any_size import write_mirap  # noqa: E402
from calculators.nep_files import write_nep  # noqa: E402
from calculators.potential_files import write_adp, write_sw, write_tersoff  # noqa: E402

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
world = _domain.world
# the bricks stay even, however the atoms crowd into some of them
_domain._UNEVEN = _domain_device._UNEVEN = np.inf
files = Path(tempfile.mkdtemp())
miraps = Path(__file__).parents[1] / "calculators" / "mirap_files"
names, lines = MEAMS["copper and nickel, l12"][:2]
meam = write_library(files / "library.meam"), names, write_parameters(
    files / "x.meam", lines
)  # fmt: skip

# each with its elements, the lattice, its constant and the cells of a crystal
FCC, DIAMOND = ("fcc", 3.6, (2, 4, 4)), ("diamond", 5.43, (2, 3, 3))
POTENTIALS = {
    "EAM": (lambda **o: EAM.zhou(["Cu"], **o), ("Cu",), FCC),
    "ADP": (lambda **o: ADP(write_adp(files / "CuNi.adp"), **o), ("Cu", "Ni"), FCC),
    "MEAM": (lambda **o: MEAM(*meam, **o), ("Cu", "Ni"), FCC),
    "LJ": (lambda **o: LennardJones({"Cu": (0.4, 2.3)}, 5.0, **o), ("Cu",), FCC),
    "NEP": (lambda **o: NEP(write_nep(files / "nep.txt", zbl="universal"), **o),
            ("Cu", "Ni"), FCC),
    "SW": (lambda **o: StillingerWeber(write_sw(files / "SiGe.sw", ("Si", "Ge")), **o),
           ("Si", "Ge"), DIAMOND),
    "Tersoff": (
        lambda **o: Tersoff(write_tersoff(files / "SiC.tersoff", ("Si", "C")), **o),
        ("Si", "C"), DIAMOND),
    "MIRAP": (lambda **o: MIRAP(miraps / "experts.txt", **o), ("Cr", "Co", "Ni"), FCC),
    "MIRAP, a message": (lambda **o: MIRAP(miraps / "one_message.txt", **o),
                         ("Cr", "Co", "Ni"), FCC),
    "MIRAP, two messages": (lambda **o: MIRAP(miraps / "two_messages.txt", **o),
                            ("Cr", "Co", "Ni"), FCC),
    "MIRAP-X": (lambda **o: MIRAP(write_mirap(files / "x.txt", [8, 6, 4], [3, 2], [16],
                                              equivariant={}), **o),
                ("Cr", "Co", "Ni"), FCC),
}  # fmt: skip


def shaken(lattice):
    structure, a, repeat = lattice
    x = build_crystal(structure, a, elements="Cu", repeat=repeat)["positions"]
    return x + np.random.default_rng(7).normal(scale=0.08, size=x.shape)


def of_elements(x, box, elements, **columns):
    rng = np.random.default_rng(3)
    return mdapy.System(x, mdapy.Box(np.diag(box), pbc=(False,) * 3)).with_columns(
        element=list(rng.choice(elements, len(x))), **columns
    )


def across(elements, lattice, gap):
    """Two crystals, the second beyond the first by gap (Å) along y and z: of
    four processes two hold no atoms."""
    _, a, repeat = lattice
    x, thick = shaken(lattice) + [1.0, gap / 2, gap / 2], repeat[1] * a + gap
    both = np.concatenate([x, x + [0.0, thick, thick]])
    return of_elements(both, [repeat[0] * a + 2.0, 2 * thick, 2 * thick], elements)


def leaving(elements, lattice):
    """A crystal flying along z, its last plane 0.3 Å before the middle of the
    box, where the processes cut it."""
    x = shaken(lattice)
    x += np.array([1.0, 1.0, 39.7]) - x.min(axis=0)
    velocities = np.random.default_rng(1).normal(scale=2.0, size=x.shape)
    return of_elements(
        x, [14.0, 20.0, 80.0], elements, velocities=velocities + [0, 0, 25.0]
    )


def split(system, potential):
    """The energy, the forces and the virial of the atoms split among the
    processes, and the atoms and the ghosts of each."""
    x, zero = np.array(system["positions"]), np.zeros((len(system), 3))
    calculator = _domain._for_parts(potential, system.table)
    atoms = DomainDeviceAtoms(comm, calculator, system, x, zero, np.ones(len(x)), 1.0,
                              None, None, system.box)  # fmt: skip
    energy, virial = atoms.compute(system.table, system.box, True, True)
    # what an adaptive time step reads, of a process with nothing too
    assert atoms.step_limit(0.1) > 0.0 and not atoms.velocities.any()
    held = comm.allgather((atoms._local, atoms._atoms.size - atoms._local))
    return (energy, atoms.forces, virial), held


def gaps(a, b):
    return [abs(a[0] - b[0]), *(np.abs(x - y).max() for x, y in zip(a[1:], b[1:]))]


failed = []


def forces(name, make, elements, lattice):
    assert size == 4
    for precision in ("double", "mixed"):
        potential = make(device="cuda", precision=precision)
        for kind, gap in (("across", 1.0), ("apart", 60.0)):
            system = across(elements, lattice, gap)
            parts, held = split(system, potential)
            assert [m for m, _ in held] == [len(system) // 2, 0, 0, len(system) // 2]
            assert [g > 0 for _, g in held[1:3]] == [kind == "across"] * 2
            if rank:
                continue
            one = potential.compute(system, ("energy", "forces", "virial"))
            assert np.abs(one.forces).max() > 0.05, name
            wrong = gaps(parts, (one.energy, one.forces, one.virial))
            print(f"{name} {precision} {kind}: energy {wrong[0]:.1e} eV, forces "
                  f"{wrong[1]:.1e} eV/Å, virial {wrong[2]:.1e} eV", flush=True)  # fmt: skip
            bound = 1e-8
            if precision == "mixed":  # the rounding of one process
                exact = make(device="cuda", precision="double").compute(
                    system, ("energy", "forces", "virial")
                )
                bound = max(1e-3, 3 * max(gaps(
                    (one.energy, one.forces, one.virial),
                    (exact.energy, exact.forces, exact.virial))))  # fmt: skip
            if not max(wrong) < bound:
                failed.append((name, precision, kind))


def run(system, potential):
    with MolecularDynamics(system, potential, timestep=0.001) as md:
        md.run(60, thermo=10)
        return md.system, md.thermo


def left(name, make, elements, lattice):
    potential = make(device="cuda", precision="double")
    system = leaving(elements, lattice)
    held = []
    update = DomainDeviceAtoms._update

    def spy(self, *args):
        out = update(self, *args)
        held.append((self._local, self._atoms.size - self._local))
        return out

    DomainDeviceAtoms._update = spy
    try:
        a, thermo = run(system, potential)
    finally:
        DomainDeviceAtoms._update = update
    # the process below the middle of the box had the last plane
    every = comm.allgather(held)[size // 2 - 1]
    assert every[0][0] > 0 and every[-1][0] == 0 and every[-1][1] > 0, every
    if rank:
        return
    _domain.world = lambda: None
    try:
        b, alone = run(system, potential)
    finally:
        _domain.world = world
    wrong = [np.abs(np.asarray(a[k]) - np.asarray(b[k])).max()
             for k in ("positions", "velocities")]  # fmt: skip
    wrong += [np.abs(np.stack(thermo[k].to_numpy()) - np.stack(alone[k].to_numpy())).max()
              for k in ("potential_energy", "temperature")]  # fmt: skip
    print(f"{name} left at step {[m for m, _ in every].index(0)}: positions "
          f"{wrong[0]:.1e} Å, velocities {wrong[1]:.1e} Å/ps, energy {wrong[2]:.1e} eV, "
          f"temperature {wrong[3]:.1e} K", flush=True)  # fmt: skip
    if not max(wrong) < 1e-6:
        failed.append((name, "left"))


chosen = set(sys.argv[1:])
for name, arguments in POTENTIALS.items():
    if chosen & set(POTENTIALS) and name not in chosen:
        continue
    if size == 4 and ("forces" in chosen or "left" not in chosen):
        forces(name, *arguments)
    if "left" in chosen or "forces" not in chosen:
        left(name, *arguments)
    comm.Barrier()
if rank == 0:
    assert not failed, failed
    print("ok", size, "processes")
