# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Run under mpirun on a machine with a GPU: the energy, the forces and the
virial of the atoms split among the processes, a GPU each, against those of
one process, for the potentials that compute the atoms of a process alone:
in slanted boxes, in boxes thinner than twice the cutoff along the vectors
that are not cut, in bricks thinner than the cutoff, which pass ghosts on, and
with processes that hold no atoms; in double precision
and in mixed. With MIRAP the energy and the virial of every atom too. Prints
the largest differences and "ok" on the first process, or raises.

    MDAPY_NUM_THREADS=1 mpirun -np 4 python tests/mpi/check_gpu_forces.py [POTENTIAL ...]
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from mpi4py import MPI

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP, NEP, LennardJones, StillingerWeber, Tersoff
from mdapy.simulation import _domain
from mdapy.simulation._domain_device import DomainDeviceAtoms

sys.path.insert(0, str(Path(__file__).parents[1]))
from calculators.mirap_files_of_any_size import write_mirap  # noqa: E402
from calculators.nep_files import write_nep  # noqa: E402
from calculators.potential_files import write_sw, write_tersoff  # noqa: E402

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
files = Path(tempfile.mkdtemp())
miraps = Path(__file__).parents[1] / "calculators" / "mirap_files"

# each with its elements, the lattice and its constant
POTENTIALS = {
    f"MIRAP {name}": (
        lambda name=name, **o: MIRAP(miraps / f"{name}.txt", **o),
        elements,
        ("fcc", 3.56),
    )
    for name, elements in (
        ("plain", ("Cr", "Co", "Ni")),
        ("per_type_cutoffs", None),
        ("zbl_takeover", None),
        ("experts", ("Cr", "Co", "Ni")),
        ("tier_s", None),
        ("one_message", None),
        ("two_messages", None),
    )
} | {
    "MIRAP-X": (
        lambda **o: MIRAP(write_mirap(files / "x.txt", [8, 6, 4], [3, 2], [16],
                                      equivariant={"layers": 3}), **o),
        ("Cr", "Co", "Ni"), ("fcc", 3.56),
    ),
    "EAM": (lambda **o: EAM.zhou(["Cu"], **o), ("Cu",), ("fcc", 3.615)),
    "Lennard-Jones": (
        lambda **o: LennardJones({"Cu": (0.4, 2.3)}, 5.0, **o), ("Cu",), ("fcc", 3.615),
    ),
    "NEP": (
        lambda **o: NEP(write_nep(files / "nep.txt", zbl="universal"), **o),
        ("Cu", "Ni"), ("fcc", 3.6),
    ),
    "Stillinger-Weber": (
        lambda **o: StillingerWeber(write_sw(files / "SiGe.sw", ("Si", "Ge")), **o),
        ("Si", "Ge"), ("diamond", 5.43),
    ),
    "Tersoff": (
        lambda **o: Tersoff(write_tersoff(files / "SiC.tersoff", ("Si", "C")), **o),
        ("Si", "C"), ("diamond", 5.43),
    ),
}  # fmt: skip
if sys.argv[1:]:
    POTENTIALS = {name: POTENTIALS[name] for name in sys.argv[1:]}


def shaken(system, elements):
    rng = np.random.default_rng(7)
    x = system["positions"] + rng.normal(scale=0.08, size=(len(system), 3))
    return mdapy.System(x, system.box).with_columns(
        element=list(rng.choice(elements, len(system)))
    )


def block(lattice, thick, tilt=0.0, pbc=(True, True, True)):
    """A crystal at least so thick (Å) along each vector, slanted by tilt."""
    structure, a = lattice
    repeat = tuple(int(np.ceil(t / a)) for t in thick)
    crystal = build_crystal(structure, a, elements="Cu", repeat=repeat)
    h = crystal.box.matrix.copy()
    h[1, 0] += tilt * h[0, 0]
    h[2, 0] -= tilt * h[0, 0]
    h[2, 1] += tilt * h[1, 1]
    return crystal.with_box(mdapy.Box(h, pbc=pbc), scale_positions=True)


def across(lattice, gap):
    """Two crystals, the second beyond the first by gap along y and z: of
    four processes two hold no atoms."""
    crystal = block(lattice, (7.0, 14.0, 14.0))
    x, size = crystal["positions"] + 0.5, crystal.box.matrix[1, 1] + gap
    both = np.concatenate([x, x + [0.0, size, size]])
    h = np.diag([crystal.box.matrix[0, 0] + 1.0, 2 * size, 2 * size])
    return mdapy.System(both, mdapy.Box(h, pbc=(False,) * 3))


SYSTEMS = {
    "cube": lambda lattice, c: block(lattice, (4 * c,) * 3),
    "slanted": lambda lattice, c: block(lattice, (4 * c,) * 3, tilt=0.25),
    # cut along z alone; along x and y an atom meets another through two images
    "thin": lambda lattice, c: block(lattice, (c + 1.2, c + 1.2, 10 * c)),
    # and of four processes into bricks thinner than the cutoff
    "passed": lambda lattice, c: block(lattice, (c + 1.2, c + 1.2, 3 * c)),
    "slab": lambda lattice, c: block(lattice, (3 * c, 3 * c, 5 * c),
                                     pbc=(True, True, False)),
    "across": lambda lattice, c: across(lattice, 1.0),
}  # fmt: skip


def split(system, potential):
    """The energy and the virial, and of every atom the forces, the energies
    and the virials, of the atoms split among the processes; and the ghosts
    of this process and its atoms."""
    x, zero = np.array(system["positions"]), np.zeros((len(system), 3))
    calculator = _domain._for_parts(potential, system.table)
    atoms = DomainDeviceAtoms(comm, calculator, system, x, zero, np.ones(len(x)), 1.0,
                              None, None, system.box)  # fmt: skip
    energy, virial = atoms.compute(system.table, system.box, True, True)
    m, held = atoms._local, atoms._atoms
    bricks = atoms._bricks
    thick = np.linalg.det(bricks.h) / np.linalg.norm(np.cross(bricks.h[0], bricks.h[1]))
    passes = bricks.counts[2] == 4 and thick / 4 < bricks.reach
    forces = atoms.forces
    rows = [np.zeros(len(x)), np.zeros((len(x), 3, 3))]
    if isinstance(potential, MIRAP):  # the virials of the atoms, not their sum alone
        atoms._evaluate(atoms._potential, atoms._sub_box, True, True, True)
        for out, values in zip(rows, (held.energies(), held.virials())):
            out[atoms._ids] = values[:m]
            comm.Allreduce(MPI.IN_PLACE, out)
    return energy, virial, forces, *rows, (m, held.size - m, passes)


worst, failed, empty = {}, [], 0  # empty: the bricks with ghosts alone
for name, (make, elements, lattice) in POTENTIALS.items():
    for precision in ("double", "mixed"):
        potential = make(device="cuda", precision=precision)
        chosen = elements or tuple(potential.elements)
        for kind, build in SYSTEMS.items():
            system = shaken(build(lattice, potential.cutoff), chosen)
            energy, virial, forces, energies, virials, held = split(system, potential)
            empty += held[0] == 0 and held[1] > 0
            assert kind != "passed" or size != 4 or held[2], (
                name,
                "no ghosts passed on",
            )
            if rank:
                continue
            wanted = ("energy", "forces", "virial", "atomic_energies", "atomic_virials")
            one = potential.compute(system, wanted)
            assert np.abs(one.forces).max() > 0.05, (name, kind)
            gaps = [abs(energy - one.energy) / len(system),
                    np.abs(forces - one.forces).max(),
                    np.abs(virial - one.virial).max() / len(system)]  # fmt: skip
            if "MIRAP" in name:
                gaps += [np.abs(energies - one.atomic_energies).max(),
                         np.abs(virials - one.atomic_virials).max()]  # fmt: skip
            bound = 1e-9
            if precision == "mixed":
                # the rounding of single precision on one process, larger in the
                # stiff potentials: the distance of its forces from double
                exact = make(device="cuda", precision="double")
                rounding = np.abs(
                    one.forces - exact.compute(system, ("forces",)).forces
                ).max()
                bound = max(2e-4, 3 * rounding)
                if max(gaps) > 1e-4:
                    print(f"{name} {kind}: {max(gaps):.1e}, the rounding of one "
                          f"process {rounding:.1e}, the largest force "
                          f"{np.abs(one.forces).max():.1f} eV/Å")  # fmt: skip
            if not max(gaps) < bound:
                failed.append((name, precision, kind, [float(g) for g in gaps]))
            key = name.split()[0], precision
            worst[key] = np.maximum(
                worst.get(key, 0.0), np.pad(gaps, (0, 5 - len(gaps)))
            )
empty = comm.allreduce(empty)
assert size != 4 or empty > 0
if rank == 0:
    for (name, precision), gaps in worst.items():
        print(f"{name} {precision}: largest differences in the energy "
              f"{gaps[0]:.1e} eV/atom, a force {gaps[1]:.1e} eV/Å, the virial "
              f"{gaps[2]:.1e} eV/atom, that of an atom {gaps[4]:.1e} eV")  # fmt: skip
    assert not failed, failed
    print("ok", size, "processes")
