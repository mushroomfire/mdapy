# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""A box deformed at constant rates: in MDAPY and in LAMMPS (fix deform 1
with erate or trate, remap x, and the barostat on the lengths left) the same
runs step by step, with the constants of LAMMPS and the masses of the
potential file, also with atoms held, which go with the box; the lengths and tilts as the rates give them; the errors."""

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, _gpu
from mdapy.errors import InvalidParameter
from mdapy.simulation import MolecularDynamics
from mdapy.simulation import _integrator as integrator
from mdapy.simulation.controls import Deform, Hold, Move
from simulation.test_controls import gap, potentials, run, slab  # noqa: F401

from calculators.gpu_stand_in import stand_in


@pytest.fixture
def lammps_constants(monkeypatch):
    monkeypatch.setattr(integrator, "_KB", 8.617343e-5)
    monkeypatch.setattr(integrator, "_MVV2E", 1.0364269e-4)
    monkeypatch.setattr(integrator, "_FTM2V", 1.0 / 1.0364269e-4)
    monkeypatch.setattr(integrator, "_GPA_TO_EV_PER_A3", 1e4 / 1.6021765e6)
    monkeypatch.setattr(integrator, "_EV_PER_A3_TO_GPA", 1.6021765e6 / 1e4)


CASES = [
    (Deform(xx=0.05), {"ensemble": "nve"}),
    (Deform(xx=0.05, zz=-0.02), {"ensemble": "nvt", "temperature": 300}),
    (Deform(yy=-0.05, kind="true"), {"ensemble": "nvt", "temperature": 300}),
    (Deform(xy=0.1, yz=-0.05), {"ensemble": "nvt", "temperature": 300}),
    (
        Deform(xx=0.05),
        {"ensemble": "npt", "temperature": 300, "pressure": 0.0, "barostat": "aniso"},
    ),
    (
        Deform(xx=0.05),
        {"ensemble": "npt", "temperature": 300, "pressure": 1.0, "barostat": "iso"},
    ),
    (Deform(xx=0.05, yy=0.05), {"ensemble": "nph", "pressure": 0.0}),
]


@pytest.mark.parametrize("deform, options", CASES)
def test_the_same_runs_as_lammps(potentials, lammps_constants, deform, options):  # noqa: F811
    eam, lmp = potentials
    if lmp is None:
        pytest.skip("LAMMPS is not installed")
    system, *_ = slab()
    out = []
    for potential in (lmp, eam):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.run(
                300,
                thermo=100,
                controls=deform,
                thermostat_damping=0.2,
                barostat_damping=2.0,
                **options,
            )
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    dx, dv = gap(a, b)
    assert dx < 1e-10 and dv < 1e-9
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=1e-10)
    for column in ("temperature", "potential_energy", "volume"):
        np.testing.assert_allclose(ta[column], tb[column], rtol=1e-10)
    np.testing.assert_allclose(ta["pressure"], tb["pressure"], rtol=0, atol=1e-8)


def test_the_box_follows_the_rates(potentials):  # noqa: F811
    eam, _ = potentials
    system, *_ = slab(tilt=0.3)
    h0 = system.box.matrix.copy()
    dt, steps = 0.002, 100
    with MolecularDynamics(system, eam, timestep=dt) as md:
        md.run(steps, controls=Deform(xx=0.05, zz=-0.03, xy=0.1))
        once = md.system.box.matrix
        md.run(steps, controls=Deform(yy=0.02, kind="true"))
        twice = md.system.box.matrix
    t = steps * dt
    np.testing.assert_allclose(once[0, 0], h0[0, 0] * (1 + 0.05 * t), rtol=1e-14)
    np.testing.assert_allclose(once[2, 2], h0[2, 2] * (1 - 0.03 * t), rtol=1e-14)
    np.testing.assert_allclose(once[1, 0], h0[1, 0] + 0.1 * h0[1, 1] * t, atol=1e-13)
    np.testing.assert_allclose(once[2, 0], h0[2, 0], atol=1e-13)  # left
    # the next run starts from the box it finds
    np.testing.assert_allclose(twice[1, 1], once[1, 1] * np.exp(0.02 * t), rtol=1e-13)
    np.testing.assert_allclose(twice[0, 0], once[0, 0], rtol=1e-14)


def test_atoms_of_a_movable_column_go_with_the_box(potentials):  # noqa: F811
    """Those of a movable column: at the same place in the box, with no velocity,
    and along the free directions as the others."""
    eam, _ = potentials
    system = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    movable = np.ones((len(system), 3), dtype=bool)
    movable[:20], movable[20:40, 1] = False, False
    with MolecularDynamics(
        system.with_columns(movable=movable), eam, timestep=0.002
    ) as md:
        md.velocities(300, seed=1)
        md.run(100, controls=Deform(xx=0.1, yy=-0.05))
        after = md.system
    np.testing.assert_allclose(np.diag(after.box.matrix)[:2] / 10.845, [1.02, 0.99])
    moved = after.box.to_fractional(after["positions"]) - system.box.to_fractional(
        system["positions"]
    )
    moved -= np.round(moved)
    assert np.abs(moved[~movable]).max() < 1e-13
    assert np.abs(moved[movable]).min() > 1e-7
    assert not after["velocities"][~movable].any()


@pytest.mark.parametrize("directions", ["xyz", "z"])
@pytest.mark.parametrize(
    "deform, options",
    [
        (Deform(xx=0.05, zz=-0.02), {"ensemble": "nve"}),
        (Deform(yy=-0.05, kind="true"), {"ensemble": "nvt", "temperature": 300}),
        (Deform(xy=0.1, xz=-0.05), {"ensemble": "nvt", "temperature": 300}),
    ],
)
def test_held_atoms_as_in_lammps(
    potentials,  # noqa: F811
    lammps_constants,
    deform,
    options,
    directions,
):
    """fix setforce and velocity set beside fix deform with remap x."""
    eam, lmp = potentials
    if lmp is None:
        pytest.skip("LAMMPS is not installed")
    system, bottom, *_ = slab()
    controls = [Hold(bottom, directions=directions), deform]
    (a, ta), (b, tb) = (
        run(p, system, 300, controls, thermostat_damping=0.2, **options)
        for p in (lmp, eam)
    )
    dx, dv = gap(a, b)
    assert dx < 1e-10 and dv < 1e-9
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=1e-10)
    for column in ("temperature", "potential_energy", "kinetic_energy"):
        np.testing.assert_allclose(ta[column], tb[column], rtol=1e-10)
    np.testing.assert_allclose(ta["pressure"], tb["pressure"], rtol=0, atol=1e-8)


NPT = {"ensemble": "npt", "temperature": 300, "pressure": 0.0}


@pytest.mark.parametrize(
    "deform, options",
    [
        (Deform(xx=0.1, yy=-0.05), {"ensemble": "nve"}),
        (Deform(xx=0.1, zz=0.05, kind="true"), {"ensemble": "nvt", "temperature": 300}),
        (Deform(xy=0.2, yz=-0.1, xx=0.1), {"ensemble": "nvt", "temperature": 300}),
        (Deform(xx=0.1), {**NPT, "barostat": "aniso"}),
        (Deform(xx=0.1), {**NPT, "barostat": "iso"}),
        (Deform(zz=0.1, yy=0.1), {**NPT, "thermostat": "langevin", "seed": 3}),
    ],
)
def test_held_atoms_go_with_the_box(potentials, deform, options):  # noqa: F811
    """Those of a Hold are at their affine positions, those of the box at the
    end, with no velocity; a movable column gives the same run to the bit."""
    eam, _ = potentials
    system, bottom, top, _ = slab()
    velocities = system["velocities"].copy()
    velocities[bottom], velocities[top, 2] = 0.0, 0.0
    system = system.with_columns(velocities=velocities)
    movable = np.ones((len(system), 3), dtype=bool)
    movable[bottom], movable[top, 2] = False, False
    (a, ta), (b, tb) = (
        run(eam, start, 100, [*holds, deform], **options)
        for start, holds in (
            (system, [Hold(bottom), Hold(top, directions="z")]),
            (system.with_columns(movable=movable), []),
        )
    )
    for column in ("positions", "velocities"):
        np.testing.assert_array_equal(a[column], b[column])
    np.testing.assert_array_equal(a.box.matrix, b.box.matrix)
    for column in ta.columns:
        x, y = (np.stack(t[column].to_numpy()) for t in (ta, tb))
        np.testing.assert_array_equal(x, y)
    shift = a.box.to_fractional(a["positions"]) - system.box.to_fractional(
        system["positions"]
    )
    shift -= np.round(shift)
    assert np.abs(shift[bottom]).max() < 1e-13
    assert np.abs(shift[top, 2]).max() < 1e-13  # the third vector alone has a z
    assert np.abs(shift[~bottom][:, :2]).max() > 1e-4
    assert not a["velocities"][~movable].any()


def test_an_atom_held_along_the_shear(potentials):  # noqa: F811
    """Held along x and free along y in a box sheared along x: a step moves it
    along x by the growth of the tilt times its place along y at that step."""
    eam, _ = potentials
    system, bottom, *_ = slab()
    dt, rate = 0.002, 0.5
    with MolecularDynamics(system, eam, timestep=dt) as md:
        md.run(
            50, save_every=1, controls=[Hold(bottom, directions="x"), Deform(xy=rate)]
        )
        frames = md.frames
    for before, after in zip(frames, frames[1:]):
        x, y = (f["positions"][bottom] for f in (before, after))
        y = y - np.round(after.box.to_fractional(y - x)) @ after.box.matrix
        d = y[:, 0] - x[:, 0] - rate * dt * y[:, 1]
        assert np.abs(d).max() < 1e-11


def test_held_atoms_take_no_work_but_that_of_the_box(potentials):  # noqa: F811
    """At constant energy the energy grows by the work of the box alone, the
    virial times the strain, held atoms in it: the difference falls with the
    time step, as the box changes after the forces of a step, and the two time
    steps together leave none. With no atom free the energy is that of the
    crystal strained."""
    eam, _ = potentials
    system, bottom, *_ = slab()
    h = np.diag(system.box.matrix).copy()
    errors = []
    for dt, steps in ((0.002, 50), (0.001, 100)):
        with MolecularDynamics(system, eam, timestep=dt) as md:
            md.run(
                steps, thermo=1, save_every=1,
                controls=[Hold(bottom), Deform(xx=0.2, zz=-0.1)],
            )  # fmt: skip
            frames, energy = md.frames, md.thermo["total_energy"].to_numpy()
        power = []  # of the virial, eV/ps
        for frame in frames:
            virial = np.diag(eam.compute(frame).virial)
            rates = np.array([0.2, 0.0, -0.1]) * h / np.diag(frame.box.matrix)
            power.append(-virial @ rates)
        power = np.array(power)
        work = dt * (power.sum() - 0.5 * (power[0] + power[-1]))
        assert work > 1.0
        errors.append(energy[-1] - energy[0] - work)
    assert abs(errors[0]) < 0.05
    assert abs(2 * errors[1] - errors[0]) < 2e-3

    every = np.ones(len(system), dtype=bool)
    with MolecularDynamics(system, eam, timestep=0.002) as md:
        md.run(
            20, thermo=20, save_every=1, controls=[Hold(every), Deform(xx=0.5, xy=0.2)]
        )
        frames, thermo = md.frames, md.thermo
    # a row has the energy of the forces of its step, before the box changes
    strained = system.with_box(frames[-2].box, scale_positions=True)
    np.testing.assert_allclose(
        thermo["total_energy"][-1], eam.compute(strained).energy, rtol=1e-13
    )


def test_on_the_gpu(monkeypatch):
    """The deformation on the GPU, its module stood in for on the processor:
    the runs of the processor, atoms held in them."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
    hold = Hold(system["positions"][:, 2] < 1.0)
    out = []
    for device in ("cuda", "cpu"):
        with MolecularDynamics(
            system, EAM.zhou(["Cu"], device=device), timestep=0.002
        ) as md:
            md.velocities(300, seed=1)
            md.run(
                40,
                controls=[hold, Deform(xx=0.5, zz=-0.2, xy=1.0)],
                ensemble="nvt",
                temperature=300,
            )
            md.run(20, controls=Deform(yy=0.5, kind="true"), ensemble="nve")
            out.append(md.system)
    a, b = out
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a["positions"], b["positions"], atol=1e-9)
    np.testing.assert_allclose(a["velocities"], b["velocities"], atol=1e-8)


def test_errors(potentials):  # noqa: F811
    eam, lmp = potentials
    system, bottom, *_ = slab()
    with pytest.raises(InvalidParameter, match="not zero"):
        Deform()
    with pytest.raises(InvalidParameter, match="finite"):
        Deform(xx=np.nan)
    with pytest.raises(InvalidParameter, match="kind"):
        Deform(xx=0.1, kind="log")
    assert (
        repr(Deform(xx=0.1, xy=-0.2)) == "Deform(xx=0.1, xy=-0.2, kind='engineering')"
    )
    turned = system.with_box(system.box.matrix[[1, 0, 2]], scale_positions=True)
    for potential in (eam, lmp):
        if potential is None:
            continue
        with MolecularDynamics(system, potential) as md:
            with pytest.raises(InvalidParameter, match="one Deform"):
                md.run(1, controls=[Deform(xx=0.1), Deform(yy=0.1)])
            with pytest.raises(InvalidParameter, match="moved by a Move"):
                md.run(1, controls=[Deform(xx=0.1), Move(bottom, (0.1, 0, 0))])
            with pytest.raises(InvalidParameter, match="engineering rates only"):
                md.run(1, controls=Deform(xy=0.1, kind="true"))
            with pytest.raises(InvalidParameter, match='"iso" or "aniso"'):
                md.run(
                    1,
                    ensemble="nph",
                    pressure=0.0,
                    barostat="tri",
                    controls=Deform(xx=0.1),
                )
            with pytest.raises(InvalidParameter, match='"iso" or "aniso"'):
                md.run(1, ensemble="nph", pressure=0.0, controls=Deform(xy=0.1))
            with pytest.raises(InvalidParameter, match="no length"):
                md.run(
                    1,
                    ensemble="nph",
                    pressure=0.0,
                    controls=Deform(xx=0.1, yy=0.1, zz=0.1),
                )
            md.run(2, controls=Deform(xx=0.1))  # usable after the refusals
        with MolecularDynamics(turned, potential) as md:
            with pytest.raises(InvalidParameter, match="first vector is along x"):
                md.run(1, controls=Deform(xx=0.1))
        sheet = system.with_box(mdapy.Box(system.box.matrix, pbc=(True, True, False)))
        with MolecularDynamics(sheet, potential) as md:
            md.velocities(300, seed=1)
            with pytest.raises(InvalidParameter, match="sheet"):
                md.run(1, ensemble="nph", pressure=0.0, controls=Deform(xx=0.1))
            for deform in (Deform(zz=0.1), Deform(xz=0.1)):
                with pytest.raises(InvalidParameter, match="periodic lengths only"):
                    md.run(1, controls=deform)
            md.run(2, controls=Deform(xx=0.1, xy=0.1))  # in the plane
