# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""MDAPY's own dynamics with a LAMMPS calculator, engine="mdapy": what the
LAMMPS engine refuses runs there, as the same run with MDAPY's EAM of the same
file, to the rounding of the forces of the two. Skipped where LAMMPS is not
installed."""

import io

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS, LennardJones, Overlay
from mdapy.errors import InvalidParameter
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import (
    AddForce,
    ElectronicStopping,
    Hold,
    Switch,
    TwoTemperature,
    Wall,
)

pytest.importorskip("lammps")


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    """Zhou's Cu-Ni EAM, in MDAPY and in LAMMPS, from one file."""
    path = tmp_path_factory.mktemp("eam") / "CuNi.eam.alloy"
    EAM.zhou(["Cu", "Ni"]).write(path)
    lmp = LAMMPS(f"pair_style eam/alloy\npair_coeff * * {path} Cu Ni", ["Cu", "Ni"])
    return EAM(path), lmp


def copper(open_z=False, elements="Cu"):
    """108 displaced atoms of copper, warm; open along z with room above."""
    system = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    rng = np.random.default_rng(3)
    system = system.with_columns(
        positions=system["positions"] + rng.normal(0, 0.03, (len(system), 3)),
        velocities=rng.normal(0, 3.0, (len(system), 3)),
    )
    if elements != "Cu":
        system = system.with_columns(
            element=np.where(np.arange(len(system)) % 2 == 0, "Cu", "Ni")
        )
    if open_z:
        matrix = system.box.matrix.copy()
        matrix[2, 2] += 8.0
        system = system.with_columns(positions=system["positions"] + [0, 0, 2.0])
        system = system.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
    return system


def gap(a, b):
    """The largest differences of the positions (up to images) and
    velocities of two systems."""
    d = a.box.to_fractional(a["positions"]) - b.box.to_fractional(b["positions"])
    d -= np.round(d) * a.box.pbc
    return (
        np.abs(d @ a.box.matrix).max(),
        np.abs(a["velocities"] - b["velocities"]).max(),
    )


def same_run(potentials, system, steps, controls=None, beads=1, **options):
    """The run with LAMMPS's forces in MDAPY's dynamics and with MDAPY's
    EAM, and the two final systems; the LAMMPS engine refuses it."""
    eam, lmp = potentials
    out = []
    for potential, engine in ((lmp, "mdapy"), (eam, None)):
        with MolecularDynamics(system, potential, beads=beads, engine=engine) as md:
            md.run(steps, controls=controls() if controls else None, **options)
            out.append(md.system)
    return out


TT = dict(cells=(1, 1, 1), conductivity=100.0, coupling=1e17, temperature=1000.0)
STOPPING = {"Cu": ([1e-3, 1e3], [1.0, 2.0])}

# a run the LAMMPS engine refuses, what the refusal says, and the system
REFUSED = {
    "movable": (lambda: None, {}, "movable column", "held"),
    "switch": (
        lambda: Switch(LennardJones({"Cu": (0.4, 2.3)}, 5.0), stop=0.5),
        {},
        "a Switch",
        "plain",
    ),
    "tables": (
        lambda: TwoTemperature(
            TT["cells"],
            ([300.0, 3000.0], [3e4, 9e4]),
            TT["conductivity"],
            TT["coupling"],
            temperature=TT["temperature"],
            seed=1,
        ),
        {},
        "changes with the temperature",
        "plain",
    ),  # fmt: skip
    "stopping": (
        lambda: [
            TwoTemperature(
                TT["cells"],
                3e4,
                TT["conductivity"],
                TT["coupling"],
                temperature=TT["temperature"],
                seed=1,
            ),
            ElectronicStopping(STOPPING, min_energy=0.01),
        ],
        {},
        "ElectronicStopping",
        "plain",
    ),  # fmt: skip
    "two masses": (
        lambda: TwoTemperature(
            TT["cells"],
            3e4,
            TT["conductivity"],
            TT["coupling"],
            temperature=TT["temperature"],
            seed=1,
        ),
        {},
        "one mass",
        "alloy",
    ),  # fmt: skip
    "moving wall": (
        lambda: Wall(side="high", velocity=-1.0),
        {},
        "moving wall",
        "open",
    ),
    "many controls": (
        lambda: [
            AddForce(np.ones(108, dtype=bool), (0.0, 0.0, 1e-4)) for _ in range(25)
        ],
        {},
        "at most 24",
        "plain",
    ),
}


def system_of(kind):
    if kind == "held":
        system = copper()
        movable = np.ones((len(system), 3), dtype=bool)
        movable[::3, 2] = False
        return system.with_columns(movable=movable)
    if kind == "alloy":
        return copper(elements="CuNi")
    return copper(open_z=kind == "open")


@pytest.mark.parametrize("name", list(REFUSED))
def test_what_lammps_refuses_runs_in_mdapy(potentials, name):
    controls, options, match, kind = REFUSED[name]
    system = system_of(kind)
    _, lmp = potentials
    with pytest.raises(InvalidParameter, match=match) as refused:
        with MolecularDynamics(system, lmp) as md:
            md.run(1, controls=controls(), **options)
    assert 'engine="mdapy"' in str(refused.value)
    a, b = same_run(potentials, system, 40, controls, **options)
    dx, dv = gap(a, b)
    assert dx < 1e-9 and dv < 1e-8


def test_the_same_dynamics_with_the_forces_of_lammps(potentials):
    """A thermostat and a barostat: MDAPY's dynamics with LAMMPS's forces is
    that with MDAPY's EAM; it runs in MDAPY, which its log says, and has no
    LAMMPS of its own."""
    _, lmp = potentials
    system = copper()
    a, b = same_run(
        potentials, system, 60, ensemble="npt", temperature=400.0, pressure=0.0
    )
    dx, dv = gap(a, b)
    assert dx < 1e-9 and dv < 1e-8
    assert np.abs(a.box.matrix - b.box.matrix).max() < 1e-10
    log = io.StringIO()
    with MolecularDynamics(system, lmp, engine="mdapy", log=log) as md:
        assert "# engine: MDAPY on the processor" in log.getvalue()
        for reach in (lambda: md.lammps, lambda: md.command("run 0")):
            with pytest.raises(InvalidParameter, match="the LAMMPS engine"):
                reach()
    for engine in (None, "lammps"):
        with MolecularDynamics(system, lmp, engine=engine) as md:
            assert md.lammps is not None


def test_path_integrals_with_the_forces_of_lammps(potentials):
    _, lmp = potentials
    system = copper()
    with pytest.raises(InvalidParameter, match="path-integral"):
        MolecularDynamics(system, lmp, beads=2)
    a, b = same_run(potentials, system, 20, beads=2, temperature=300.0)
    dx, dv = gap(a, b)
    assert dx < 1e-9 and dv < 1e-8


def test_a_restart_with_the_forces_of_lammps(potentials, tmp_path):
    """A run saved in MDAPY's dynamics with a LAMMPS calculator goes on from
    its file as if it had not stopped."""
    _, lmp = potentials
    system = copper()
    with MolecularDynamics(system, lmp, engine="mdapy") as md:
        md.run(10, ensemble="nvt", temperature=500.0)
        md.run(20, ensemble="nvt", temperature=500.0)
        whole = md.system
    with MolecularDynamics(system, lmp, engine="mdapy") as md:
        md.run(10, ensemble="nvt", temperature=500.0)
        md.save(tmp_path / "md.restart")
    with MolecularDynamics.load(tmp_path / "md.restart", lmp) as md:
        md.run(20, ensemble="nvt", temperature=500.0)
        dx, dv = gap(md.system, whole)
    assert dx < 1e-10 and dv < 1e-10


def test_errors(potentials):
    eam, lmp = potentials
    system = copper()
    with pytest.raises(InvalidParameter, match='engine must be "mdapy" or "lammps"'):
        MolecularDynamics(system, lmp, engine="gpu")
    with pytest.raises(InvalidParameter, match="needs a LAMMPS calculator"):
        MolecularDynamics(system, eam, engine="lammps")
    with MolecularDynamics(system, lmp) as md:
        with pytest.raises(InvalidParameter, match='engine="mdapy"'):
            md.save("never.restart")

    class Processes:  # a communicator of two processes, which the check stops at
        def Get_size(self):
            return 2

        def Get_rank(self):
            return 0

    for potential in (lmp, Overlay([lmp, LennardJones({"Cu": (1e-6, 2.3)}, 3.0)])):
        with pytest.raises(InvalidParameter, match="on one process"):
            MolecularDynamics(system, potential, engine="mdapy", comm=Processes())
    turned = mdapy.Box([[30.0, 9.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]])
    flat = mdapy.System(
        [[8.0, 5.0, 5.0]], mdapy.Box(turned.matrix, pbc=(False, True, True)),
        elements="Cu",
    )  # fmt: skip
    for controls, match in (
        ([Wall("x")], "takes any box"),
        ([Hold(np.ones(1, dtype=bool), directions="x")], "takes any box"),
    ):
        with MolecularDynamics(flat, lmp) as md:
            with pytest.raises(InvalidParameter, match=match):
                md.run(1, controls=controls)
        with MolecularDynamics(flat, lmp, engine="mdapy") as md:
            md.run(2, controls=controls)
