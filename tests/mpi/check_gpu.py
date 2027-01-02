# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Run under mpirun on a machine with a GPU: each process computes the forces
of its atoms and ghosts on a GPU, the steps on the processor, and gives the
run of one process on the GPU, to the rounding of the forces. The first
process runs each case again alone and compares. Prints "ok" on the first
process, or raises.

    MDAPY_NUM_THREADS=1 mpirun -np 2 python tests/mpi/check_gpu.py [CASE ...]
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from mpi4py import MPI

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP, NEP, LennardJones, StillingerWeber, Tersoff
from mdapy.simulation import MolecularDynamics, _domain
from mdapy.simulation._controls import _HeatField
from mdapy.simulation._domain_device import DomainDeviceAtoms
from mdapy.simulation.controls import Deform, ForceBias, Hold, Langevin, Move

sys.path.insert(0, str(Path(__file__).parents[1]))
from calculators.mirap_files_of_any_size import write_mirap  # noqa: E402
from calculators.nep_files import write_nep  # noqa: E402
from calculators.potential_files import write_sw, write_tersoff  # noqa: E402

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
world = _domain.world


def copper(repeat=10, pbc=(True, True, True)):
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(repeat,) * 3)
    return crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=pbc))


def mixed(elements, p=None, structure=("diamond", 5.43, 8)):
    structure, a, repeat = structure
    system = build_crystal(structure, a, elements=elements[0], repeat=(repeat,) * 3)
    rng = np.random.default_rng(0)
    return system.with_columns(element=list(rng.choice(elements, len(system), p=p)))


crystal = copper()
z = crystal["positions"][:, 2]
bottom, top = z < z.min() + 2.0, z > z.max() - 2.0
eam = EAM.zhou(["Cu"], device="cuda", precision="double")
lj = LennardJones({"Cu": (0.4, 2.3)}, 5.0, device="cuda", precision="double")
files = Path(tempfile.mkdtemp())
sige, sic = mixed(("Si", "Ge")), mixed(("Si", "C"), p=[0.8, 0.2])
sw = StillingerWeber(write_sw(files / "SiGe.sw", ("Si", "Ge")), device="cuda",
                     precision="double")  # fmt: skip
tersoff = Tersoff(write_tersoff(files / "SiC.tersoff", ("Si", "C")), device="cuda",
                  precision="double")  # fmt: skip
nep = NEP(write_nep(files / "nep.txt", zbl="universal"), device="cuda",
          precision="double")  # fmt: skip
cuni = mixed(("Cu", "Ni"), structure=("fcc", 3.6, 12))
heat = _HeatField((2e-4, 0.0, 1e-4))
# MIRAP as NEP, its experts merged for the composition of all the atoms; with
# message layers in stages, their features sent to the ghosts
miraps = Path(__file__).parents[1] / "calculators" / "mirap_files"
mirap = MIRAP(miraps / "experts.txt", device="cuda", precision="double")
message = MIRAP(miraps / "one_message.txt", device="cuda", precision="double")
messages = MIRAP(miraps / "two_messages.txt", device="cuda", precision="double")
# the kernels of MIRAP-X keep intermediate values as the memory allows
equivariant = MIRAP(write_mirap(files / "x.txt", [8, 6, 4], [3, 2], [16], equivariant={}),
                    device="cuda", precision="double")  # fmt: skip
crconi = mixed(("Cr", "Co", "Ni"), p=[0.5, 0.3, 0.2], structure=("fcc", 3.56, 9))
# a film in a box twice as thick: the faces of the bricks move to share it
matrix = crystal.box.matrix.copy()
matrix[2, 2] *= 2.0
film = crystal.with_box(mdapy.Box(matrix))


def leaning(system):
    matrix = system.box.matrix.copy()
    matrix[1, 0], matrix[2, 1] = 0.15 * matrix[0, 0], -0.15 * matrix[1, 1]
    return system.with_box(mdapy.Box(matrix), scale_positions=True)


def held(system):
    z = system["positions"][:, 2]
    return {"controls": [Hold(z < z.min() + 1.0)]}


slanted, alloy = leaning(crystal), leaning(crconi)


def rod(system, cutoff):
    """A crystal cut into bricks along z alone, and across it so thin that an
    atom meets several images of another."""
    a = 3.6
    across, along = int(np.ceil((cutoff + 1.5) / a)), int(np.ceil(8 * cutoff / a))
    cut = build_crystal("fcc", a, elements="Cu", repeat=(across, across, along))
    assert cut.box.matrix[0, 0] < 2.0 * (cutoff + 1.0)
    counts = _domain.grid(comm.Get_size(), cut.box.matrix, np.ones(3, dtype=bool))
    assert tuple(counts) == (1, 1, comm.Get_size())
    elements = np.random.default_rng(1).choice(sorted(set(system["element"])), len(cut))
    return cut.with_columns(element=list(elements))


CASES = {
    "nve": (crystal, eam, {}),
    # atoms on the slanted faces of the box, on which side they are by
    # rounding, and their ghosts: at the start, and to the end where held
    "slanted": (slanted, eam, {}),
    "slanted held": (slanted, eam, held(slanted)),
    "slanted held message": (alloy, message, held(alloy)),
    "slanted held x": (alloy, equivariant, held(alloy)),
    "film": (film, eam, {"ensemble": "nvt", "temperature": 300}),
    "npt": (crystal, eam, {"ensemble": "npt", "temperature": 300, "pressure": 1.0}),
    # the ghosts and the lists kept while the box changes shape, and in a box
    # whose vectors that are not cut are periodic within the reach of the ghosts
    "slanted npt": (slanted, eam, {"ensemble": "npt", "temperature": 300,
                                   "pressure": 0.0, "barostat": "tri"}),
    "npt tri": (crystal, eam, {"ensemble": "npt", "temperature": 300, "pressure": 1.0,
                               "barostat": "tri"}),
    "shear": (crystal, eam, {"ensemble": "nvt", "temperature": 300,
                             "controls": [Deform(xy=0.5, zz=-0.3)]}),
    "shear held": (crystal, eam, {"ensemble": "nvt", "temperature": 300, "controls": [
        Hold(bottom), Deform(xy=0.5, zz=-0.3)]}),
    "npt rod": (rod(crystal, eam.cutoff), eam,
                {"ensemble": "npt", "temperature": 300, "pressure": 0.0,
                 "barostat": "aniso"}),
    "npt rod message": (rod(crconi, message.cutoff), message,
                        {"ensemble": "npt", "temperature": 600, "pressure": 0.0,
                         "barostat": "aniso"}),
    # atoms of two masses, whose noise gives up shares by mass
    "langevin": (crystal.with_columns(
                     mass=np.where(np.arange(len(crystal)) % 3 == 0, 254.184, 63.546)),
                 eam, {"ensemble": "nvt", "temperature": 400,
                                "thermostat": "langevin", "seed": 5,
                                "keep_momentum": True}),
    "groups": (crystal, eam, {"controls": [Hold(bottom), Move(top, (0, 0, 0.5)),
                                           Langevin(~(bottom | top), 300.0, seed=9)]}),
    "deform": (crystal, eam, {"ensemble": "nvt", "temperature": 300,
                              "controls": [Deform(xx=1e-3)]}),
    # between the steps, moves drawn towards the forces
    "force bias": (crystal, eam, {"ensemble": "nvt", "temperature": 300, "controls": [
        Hold(bottom), ForceBias(every=10, moves=4, max_move=0.1, mask=~(bottom | top),
                                seed=3, name="mc")]}),
    "lj": (crystal, lj, {"ensemble": "nvt", "temperature": 300}),
    # the atoms of each process the centres, the forces on the ghosts sent back
    "sw": (sige, sw, {"ensemble": "npt", "temperature": 600, "pressure": 0.0}),
    "sw heat": (sige, sw, {"ensemble": "nvt", "temperature": 600, "controls": [heat]}),
    "tersoff": (sic, tersoff, {"ensemble": "npt", "temperature": 600, "pressure": 0.0}),
    "tersoff heat": (sic, tersoff, {"ensemble": "nvt", "temperature": 600,
                                    "controls": [heat]}),
    # and the virials, which the atoms of NEP gather from their neighbors
    "nep": (cuni, nep, {"ensemble": "npt", "temperature": 600, "pressure": 0.0}),
    "nep heat": (cuni, nep, {"ensemble": "nvt", "temperature": 600, "controls": [heat]}),
    "mirap": (crconi, mirap, {"ensemble": "npt", "temperature": 600, "pressure": 0.0}),
    "mirap heat": (crconi, mirap, {"ensemble": "nvt", "temperature": 600,
                                   "controls": [heat]}),
    "mirap message": (crconi, message, {"ensemble": "npt", "temperature": 600,
                                        "pressure": 0.0}),
    "mirap message heat": (crconi, message, {"ensemble": "nvt", "temperature": 600,
                                             "controls": [heat]}),
    "mirap messages": (crconi, messages, {"ensemble": "npt", "temperature": 600,
                                          "pressure": 0.0}),
    "mirap x": (crconi, equivariant, {"ensemble": "npt", "temperature": 600,
                                      "pressure": 0.0}),
}  # fmt: skip
if sys.argv[1:]:
    CASES = {name: CASES[name] for name in sys.argv[1:]}


def run(crystal, potential, options):
    with MolecularDynamics(crystal, potential, timestep=0.002) as md:
        md.velocities(300, seed=1)
        md.run(40, thermo=10, **options)
        return md.system, md.thermo


def at_every_step(system, potential, options, name):
    """run, the forces of each step compared with those of one GPU at the
    same positions, as an error of some steps may hardly show at the end."""
    evaluate, steps = DomainDeviceAtoms._evaluate, []

    def kept(self, *args):
        evaluate(self, *args)
        steps.append((self.positions, self.forces, self._bricks.h, self._bricks.lo))

    DomainDeviceAtoms._evaluate = kept
    try:
        out = run(system, potential, options)
    finally:
        DomainDeviceAtoms._evaluate = evaluate
    assert len(steps) > 40, name
    if rank == 0:
        for k, (x, forces, h, lo) in enumerate(steps):
            now = system.with_columns(positions=x).with_box(mdapy.Box(h, origin=lo))
            error = np.abs(potential.compute(now).forces - forces).max()
            assert error < 1e-8, f"{name}: the forces of computation {k} off by {error}"
    return out


def compare(a, b, name):
    (sa, ta), (sb, tb) = a, b
    d = (sa["positions"] - sb["positions"]) @ np.linalg.inv(sb.box.matrix)
    d -= np.round(d)
    assert np.abs(d @ sb.box.matrix).max() < 1e-7, name
    np.testing.assert_allclose(
        sa["velocities"], sb["velocities"], atol=1e-6, err_msg=name
    )
    np.testing.assert_allclose(sa.box.matrix, sb.box.matrix, atol=1e-8, err_msg=name)
    for column in ("temperature", "potential_energy", "pressure", "volume"):
        np.testing.assert_allclose(ta[column], tb[column], rtol=1e-8, atol=1e-8,
                                   err_msg=f"{name} {column}")  # fmt: skip


for name, (system, potential, options) in CASES.items():
    follow = name.startswith("slanted")
    split = (at_every_step(system, potential, options, name) if follow
             else run(system, potential, options))  # fmt: skip
    if rank == 0:
        _domain.world = lambda: None
        try:
            compare(split, run(system, potential, options), name)
        finally:
            _domain.world = world
    comm.Barrier()

# a restart file written after 20 of the 40 steps, read by as many processes
path = comm.bcast(str(files / "md.restart"))
for name in ("langevin", "npt tri", "npt rod message", "mirap", "mirap message"):
    if name not in CASES:
        continue
    system, potential, options = CASES[name]
    with MolecularDynamics(system, potential, timestep=0.002) as md:
        md.velocities(300, seed=1)
        frames = md.iterate(40, save_every=10, thermo=10, restart=path,
                            restart_every=20, **options)  # fmt: skip
        for frame in frames:
            if frame.info["timestep"] >= 30:
                break
        frames.close()
    comm.Barrier()
    again = MolecularDynamics.load(path, potential)
    assert again.step == 20, (name, again.step)
    again.resume()
    continued = again.system, again.thermo
    whole = run(system, potential, options)
    if rank == 0:
        compare(continued, whole, f"{name} restarted")
    comm.Barrier()
if rank == 0:
    print("ok", comm.Get_size(), "processes")
