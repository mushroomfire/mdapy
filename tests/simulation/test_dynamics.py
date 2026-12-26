# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Molecular dynamics against the same runs written as LAMMPS input.
Skipped where LAMMPS is not installed."""

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty
from mdapy.simulation import MolecularDynamics

from calculators.eam_files import write_setfl

lammps = pytest.importorskip("lammps")


@pytest.fixture(scope="module")
def setfl(tmp_path_factory):
    return write_setfl(tmp_path_factory.mktemp("eam") / "CuNi.eam.alloy")


@pytest.fixture(scope="module")
def potential(setfl):
    return LAMMPS(f"pair_style eam/alloy\npair_coeff * * {setfl} Cu Ni", ["Cu", "Ni"])


def crystal(seed=0):
    system = build_crystal("fcc", 3.4, elements="Cu", repeat=(3, 3, 3))
    rng = np.random.default_rng(seed)
    kinds = rng.choice(["Cu", "Ni"], len(system))
    return system.with_columns(
        element=kinds,
        positions=system["positions"] + rng.normal(0, 0.05, (len(system), 3)),
    )


def plain_lammps(tmp_path, system, setfl, commands):
    """Final positions and velocities (by id) of a run written as LAMMPS input."""
    data = tmp_path / "start.data"
    mdapy.io.write(data, system, atom_style="atomic", elements=["Cu", "Ni"])
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lmp.commands_string(
            f"""
            units metal
            atom_style atomic
            atom_modify map array
            read_data {data}
            pair_style eam/alloy
            pair_coeff * * {setfl} Cu Ni
            {commands}
            """
        )
        n = len(system)
        x = np.ctypeslib.as_array(lmp.gather_atoms("x", 1, 3)).reshape(n, 3).copy()
        v = np.ctypeslib.as_array(lmp.gather_atoms("v", 1, 3)).reshape(n, 3).copy()
        return x, v
    finally:
        lmp.close()


def test_the_same_run_as_lammps(tmp_path, setfl, potential):
    system = crystal()
    commands = """
        timestep 0.002
        velocity all create 600.0 7 dist gaussian mom yes rot no loop all
        fix 1 all nvt temp 300.0 500.0 0.2
        run 300
        unfix 1
        fix 1 all nve
        run 100
    """
    x, v = plain_lammps(tmp_path, system, setfl, commands)
    with MolecularDynamics(system, potential, timestep=0.002) as md:
        md.velocities(600, seed=7)
        md.run(300, ensemble="nvt", temperature=(300, 500), thermo=70)
        md.run(100, thermo=30)
        final = md.system
        assert (
            md.step == 400
            and repr(md) == f"MolecularDynamics({len(system)} atoms, step 400)"
        )
    # both wrapped into the box, which may differ in the last digit
    lengths = np.diag(final.box.matrix)
    apart = final["positions"] - x
    np.testing.assert_allclose(
        apart - np.round(apart / lengths) * lengths, 0, atol=1e-9
    )
    np.testing.assert_allclose(final["velocities"], v, atol=1e-9)
    assert final.info == {"timestep": 400, "time": pytest.approx(0.8)}
    assert repr(md) == f"MolecularDynamics({len(system)} atoms, closed)"


def test_a_fix_of_ones_own_runs_in_pieces_as_in_one_run(tmp_path, setfl, potential):
    """A fix that plans the whole run at its setup, as deform does, stretches
    the box in the pieces of a run as in one run of LAMMPS."""
    system = crystal()
    commands = """
        timestep 0.002
        velocity all create 300.0 3 dist gaussian mom yes rot no loop all
        fix pull all deform 1 x erate 0.05 remap x
        fix 1 all nvt temp 300.0 300.0 0.2
        run 300
    """
    x, v = plain_lammps(tmp_path, system, setfl, commands)
    with MolecularDynamics(system, potential, timestep=0.002) as md:
        md.velocities(300, seed=3)
        md.command("fix pull all deform 1 x erate 0.05 remap x")
        md.run(300, ensemble="nvt", temperature=300, thermo=70)
        final, thermo = md.system, md.thermo
    lengths = np.diag(final.box.matrix)
    assert lengths[0] == pytest.approx(3 * 3.4 * (1 + 0.05 * 0.6), rel=1e-12)
    apart = final["positions"] - x
    np.testing.assert_allclose(
        apart - np.round(apart / lengths) * lengths, 0, atol=1e-9
    )
    np.testing.assert_allclose(final["velocities"], v, atol=1e-9)
    # the box grows steadily along the run
    assert np.all(np.diff(thermo["volume"].to_numpy()) > 0)


def test_thermo_and_frames(potential):
    system = crystal()
    calls = []
    with MolecularDynamics(system, potential) as md:
        md.velocities(300, seed=1)
        md.run(
            250,
            ensemble="nvt",
            temperature=300,
            thermo=100,
            save_every=125,
            progress=lambda done, total: calls.append((done, total)),
        )
        md.run(100, ensemble="nve", thermo=100)
        thermo, frames = md.thermo, md.frames
    assert thermo["step"].to_list() == [0, 100, 200, 250, 350]
    assert thermo.columns == [
        "step", "time", "temperature", "potential_energy", "kinetic_energy",
        "total_energy", "pressure", "volume", "stress",
    ]  # fmt: skip
    assert thermo["time"].to_list() == pytest.approx([0, 0.1, 0.2, 0.25, 0.35])
    assert thermo["temperature"][0] == pytest.approx(300, rel=1e-9)
    np.testing.assert_allclose(
        thermo["total_energy"], thermo["potential_energy"] + thermo["kinetic_energy"]
    )
    # the pressure is minus a third of the trace of the stress
    stress = np.stack(thermo["stress"].to_numpy())
    np.testing.assert_allclose(
        thermo["pressure"], -stress[:, :3].mean(axis=1), rtol=1e-9
    )
    assert [f.info["timestep"] for f in frames] == [0, 125, 250]
    assert calls[-1] == (250, 250) and [c[0] for c in calls] == sorted(
        c[0] for c in calls
    )


def test_iterate_in_lammps(potential):
    """The frames of run, read one at a time; a run broken off is a run of
    the steps it ran, whose fix goes away, so that the next run is the same
    (each fix nvt starts its thermostat anew)."""
    system = crystal()
    with MolecularDynamics(system, potential) as kept:
        kept.velocities(300, seed=1)
        kept.run(100, ensemble="nvt", temperature=300, save_every=50)
        kept.run(20, ensemble="nvt", temperature=300)
        kept.run(20, ensemble="nvt", temperature=300)
        frames, final = kept.frames, kept.system
    with MolecularDynamics(system, potential) as md:
        md.velocities(300, seed=1)
        given = list(md.iterate(100, save_every=50, ensemble="nvt", temperature=300))
        assert [f.info for f in given] == [f.info for f in frames]
        for a, b in zip(given, frames, strict=True):
            np.testing.assert_array_equal(a["positions"], b["positions"])
            np.testing.assert_array_equal(a["velocities"], b["velocities"])
        for frame in md.iterate(100, save_every=20, ensemble="nvt", temperature=300):
            if frame.info["timestep"] == 120:
                break
        assert md.step == 120
        md.run(20, ensemble="nvt", temperature=300)
        np.testing.assert_allclose(
            md.system["positions"], final["positions"], atol=1e-9
        )
        frames = md.iterate(10, save_every=5)
        next(frames)
        with pytest.raises(InvalidParameter, match="being read"):
            md.command("run 1")


def test_the_time_when_the_time_step_changes(potential):
    """The time LAMMPS has run, also after the timestep command and with a
    time step that fix dt/reset adapts, as for cascades."""
    with MolecularDynamics(crystal(), potential) as md:
        md.velocities(300, seed=1)
        md.run(100, thermo=100)  # 0.1 ps at 1 fs
        md.command("timestep 0.002")
        md.run(100, thermo=50, save_every=100)  # 0.2 ps at 2 fs
        md.command("fix adapt all dt/reset 1 NULL 0.0005 0.001 units box")
        md.run(50, thermo=50)
        thermo, frames = md.thermo, md.frames
        elapsed = md.lammps.get_thermo("time")
    assert thermo["time"].to_list()[:4] == pytest.approx([0, 0.1, 0.2, 0.3])
    assert frames[-1].info["time"] == pytest.approx(0.3)
    # shorter steps than 1 fs, no longer the step times one time step
    assert thermo["time"][-1] == pytest.approx(elapsed)
    assert 0.3 < thermo["time"][-1] < 0.3 + 50 * 0.0005


def test_the_pressure_of_the_potential(potential):
    # at rest, the stress of LAMMPS is the virial of mdapy's EAM
    system = crystal()
    eam = EAM(potential.pair.split()[-3])
    expected = eam.compute(system, ("virial",)).stress
    with MolecularDynamics(system, potential) as md:
        md.run(0)
        stress = np.array(md.thermo["stress"][0])
    voigt = [
        expected[a, b] for a, b in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    ]
    np.testing.assert_allclose(stress, voigt, atol=1e-6)


@pytest.mark.parametrize(
    "matrix",
    [
        [[3.1, 4.2, 0], [-4.0, 3.0, 0.5], [0.3, -0.2, 7.0]],  # rotated
        [[10.2, 0, 0], [0, 0, 10.2], [0, 10.2, 0]],  # left-handed
    ],
)
def test_any_orientation_of_the_box(potential, matrix):
    # the same atoms in a box rotated, or with two vectors swapped, run alike
    system = crystal()
    rotation = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    rotation *= np.sign(np.linalg.det(rotation))
    matrix = np.asarray(matrix, dtype=float)
    if np.linalg.det(matrix) < 0:  # the same box, its vectors in another order
        turned = system.with_box(mdapy.Box(system.box.matrix[[0, 2, 1]]))
        rotation = np.eye(3)
    else:
        turned = system.with_box(
            mdapy.Box(
                system.box.matrix @ rotation.T, origin=system.box.origin @ rotation.T
            )
        ).with_columns(positions=system["positions"] @ rotation.T)
    results = []
    for start in (system, turned):
        with MolecularDynamics(start, potential, timestep=0.002) as md:
            md.velocities(400, seed=5)
            md.run(100, ensemble="npt", temperature=400, pressure=1.0, barostat="tri")
            results.append(md.system)
    ours, theirs = results
    np.testing.assert_allclose(
        theirs["positions"] + theirs["image"] @ theirs.box.matrix,
        (ours["positions"] + ours["image"] @ ours.box.matrix) @ rotation.T,
        atol=1e-6,
    )
    assert theirs.box.volume == pytest.approx(ours.box.volume, rel=1e-9)


def test_velocities_of_the_system(potential):
    # atoms of a perfect crystal at rest stay put; given velocities move them
    system = build_crystal("fcc", 3.3, elements="Cu", repeat=(3, 3, 3))
    with MolecularDynamics(system, potential) as md:
        md.run(20)
        np.testing.assert_allclose(
            md.system["positions"], system["positions"], atol=1e-12
        )
    moving = system.with_columns(velocities=np.tile([1.0, 0.0, 0.0], (len(system), 1)))
    with MolecularDynamics(moving, potential) as md:
        md.run(20)
        shift = md.system["positions"] + md.system["image"] @ system.box.matrix
        np.testing.assert_allclose(
            shift - system["positions"],
            np.broadcast_to([0.02, 0, 0], (len(system), 3)),
            atol=1e-12,
        )


def test_a_cluster(potential):
    system = build_crystal("fcc", 3.4, elements="Cu", repeat=(2, 2, 2))
    cluster = system.with_box(mdapy.Box(20.0, pbc=False))
    with MolecularDynamics(cluster, potential) as md:
        md.velocities(100, seed=3)
        md.run(50, ensemble="nvt", temperature=100)
        assert not md.system.box.pbc.any()
        assert md.thermo["total_energy"].len() == 2


def test_atoms_outside_the_box_along_a_direction_not_periodic(potential):
    """A sheet whose atoms lie on the face of the box, some a little below it,
    as after a run: every atom stays, where it was, in a box grown to it."""
    slab = build_crystal("fcc", 3.4, elements="Cu", repeat=(3, 3, 2))
    sheet = slab.with_box(mdapy.Box(slab.box.matrix, pbc=(True, True, False)))
    z = sheet["positions"][:, 2].copy()
    z[0] = -0.05
    sheet = sheet.with_columns(
        positions=np.column_stack([sheet["positions"][:, :2], z])
    )
    with MolecularDynamics(sheet, potential) as md:
        assert md.lammps.get_natoms() == len(sheet)
        np.testing.assert_allclose(
            md.system["positions"], sheet["positions"], atol=1e-9
        )
        md.run(0)  # the box grows to the atoms as the run sets up
        assert md.system.box.origin[2] <= -0.05


def test_lammps_leaving_out_atoms(potential, monkeypatch):
    from mdapy.simulation import _dynamics

    class Fewer:
        """LAMMPS that holds an atom fewer than it was given."""

        def __init__(self, lmp):
            self.lmp = lmp

        def __getattr__(self, name):
            return getattr(self.lmp, name)

        def get_natoms(self):
            return self.lmp.get_natoms() - 1

    real = _dynamics._lammps
    monkeypatch.setattr(_dynamics, "_lammps", lambda *a, **k: Fewer(real(*a, **k)))
    with pytest.raises(InvalidParameter, match="holds 107 of the 108 atoms"):
        MolecularDynamics(crystal(), potential)


@pytest.mark.parametrize(
    "matrix",
    [
        [[7.2, 0, 0], [0, 7.2, 0], [0, 0, 7.2]],
        [[7.2, 0, 0], [0, 0, 7.2], [0, 7.2, 0]],  # left-handed
    ],
)
def test_the_barostat_in_the_plane(potential, matrix):
    """The first two vectors stretch alike towards the pressure, the third stays."""
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 2))
    system = system.with_box(mdapy.Box(matrix), scale_positions=True)
    with MolecularDynamics(system, potential) as md:
        md.velocities(100, seed=3)
        md.run(
            300,
            ensemble="npt",
            temperature=50,
            pressure=2.0,
            barostat="xy",
            barostat_damping=0.1,
        )
        box = md.system.box.matrix
    start = np.array(matrix)
    assert np.linalg.norm(box[2]) == pytest.approx(7.2, rel=1e-9)
    first, second = np.linalg.norm(box[0]) / 7.2, np.linalg.norm(box[1]) / 7.2
    assert first == pytest.approx(second, rel=1e-9) and first != pytest.approx(1.0)
    np.testing.assert_allclose(box / [[first], [second], [1.0]], start, atol=1e-6)


def test_the_barostat_in_the_plane_at_constant_enthalpy(potential):
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 2))
    with MolecularDynamics(system, potential) as md:
        md.velocities(100, seed=3)
        md.run(100, ensemble="nph", pressure=2.0, barostat="xy", barostat_damping=0.1)
        box = md.system.box.matrix
    assert box[2, 2] == pytest.approx(system.box.matrix[2, 2], rel=1e-9)
    assert box[0, 0] == pytest.approx(box[1, 1], rel=1e-9)
    assert box[0, 0] != pytest.approx(system.box.matrix[0, 0])


def test_the_barostat_in_the_plane_needs_it_periodic(potential):
    system = crystal().with_box(
        mdapy.Box(crystal().box.matrix, pbc=(True, False, True))
    )
    with MolecularDynamics(system, potential) as md:
        with pytest.raises(InvalidParameter, match="first two vectors"):
            md.run(1, ensemble="npt", temperature=1, pressure=0.0, barostat="xy")


def test_cancel(potential):
    token = mdapy.CancelToken()
    with MolecularDynamics(crystal(), potential) as md:
        md.velocities(300, seed=1)
        with pytest.raises(Cancelled):
            md.run(
                1000,
                ensemble="nve",
                thermo=10,
                progress=lambda d, t: d >= 50 and token.cancel(),
                cancel=token,
            )
        assert 50 <= md.step < 1000
        md.run(10)  # the run's fix is gone: another run works


def test_commands_and_the_instance(potential):
    with MolecularDynamics(crystal(), potential) as md:
        md.command("variable n equal count(all)")
        assert md.lammps.extract_variable("n") == 108
        with pytest.raises(InvalidParameter, match="LAMMPS"):
            md.command("no_such_command")
    with pytest.raises(InvalidParameter, match="closed"):
        md.lammps


@pytest.mark.parametrize(
    "options, message",
    [
        ({"steps": -1}, "steps must not be negative"),
        ({"ensemble": "brownian"}, "ensemble must be one of"),
        ({"ensemble": "nvt"}, "nvt needs a temperature"),
        ({"ensemble": "npt", "temperature": 300}, "npt needs a pressure"),
        ({"ensemble": "nph"}, "nph needs a pressure"),
        ({"barostat": "w"}, "barostat must be one of"),
        ({"thermo": 0}, "thermo and save_every must be positive"),
        ({"save_every": 0}, "thermo and save_every must be positive"),
        ({"ensemble": "nvt", "temperature": (1, 2, 3)}, "temperature must be"),
    ],
)
def test_invalid_runs(potential, options, message):
    with MolecularDynamics(crystal(), potential) as md:
        with pytest.raises(InvalidParameter, match=message):
            md.run(**({"steps": 10} | options))


def test_invalid_setups(potential):
    system = crystal()
    with pytest.raises(InvalidParameter, match="MDAPY calculator"):
        MolecularDynamics(system, object())
    with pytest.raises(InvalidParameter, match="timestep"):
        MolecularDynamics(system, potential, timestep=0)
    with pytest.raises(MissingProperty, match="element"):
        MolecularDynamics(system.drop("element"), potential)
    with pytest.raises(InvalidParameter, match="no atom type has the elements"):
        MolecularDynamics(system.with_columns(element="Fe"), potential)
    with MolecularDynamics(system, potential) as md:
        with pytest.raises(InvalidParameter, match="temperature must not be negative"):
            md.velocities(-1, seed=1)
        with pytest.raises(InvalidParameter, match="seed must be positive"):
            md.velocities(300, seed=0)
    cluster = system.with_box(mdapy.Box(30.0, pbc=False))
    with MolecularDynamics(cluster, potential) as md:
        with pytest.raises(InvalidParameter, match="periodic in every direction"):
            md.run(10, ensemble="npt", temperature=300, pressure=0, barostat="aniso")
    broken = LAMMPS("pair_style zero 3.0\npair_coeff * *", ["Cu"])
    object.__setattr__(broken, "pair", "pair_style nonsense")
    with pytest.raises(InvalidParameter, match="LAMMPS"):
        MolecularDynamics(system.with_columns(element="Cu"), broken)


def test_pressure_units(potential):
    # npt at 2 GPa compresses the crystal: its pressure averages near 2 GPa
    with MolecularDynamics(crystal(), potential, timestep=0.002) as md:
        md.velocities(200, seed=2)
        md.run(3000, ensemble="npt", temperature=100, pressure=2.0, thermo=50)
        late = md.thermo.filter(md.thermo["step"] > 1500)
    assert late["pressure"].mean() == pytest.approx(2.0, abs=0.3)
    assert units.BAR_TO_GPA == 1e-4


def test_nph_keeps_the_pressure_and_the_enthalpy(potential):
    with MolecularDynamics(crystal(), potential, timestep=0.001) as md:
        md.velocities(300, seed=4)
        md.run(2000, ensemble="nph", pressure=1.0, thermo=20)
        thermo = md.thermo
    half = thermo[len(thermo) // 2 :]
    assert half["pressure"].mean() == pytest.approx(1.0, abs=1.0)
    enthalpy = (
        half["total_energy"].to_numpy()
        + units.GPA_TO_EV_PER_A3 * half["volume"].to_numpy()
    )
    assert np.ptp(enthalpy) / len(crystal()) < 5e-3


class _Comm:
    """The communicator of one process of several, as mpi4py's."""

    def __init__(self, rank, sent=None):
        self.rank, self.sent = rank, sent

    def bcast(self, data, root=0):
        assert root == 0
        return data if self.rank == 0 else self.sent


class _Lammps:
    def __init__(self, size, comm=None):
        self.size, self.comm = size, comm

    def extract_setting(self, name):
        assert name == "world_size"
        return self.size

    def get_mpi_comm(self):
        return self.comm


def test_a_file_written_by_lammps_is_read_on_the_main_process_and_sent(tmp_path):
    from mdapy.simulation._dynamics import _read_written

    path = tmp_path / "values.txt"
    path.write_text("# step value\n10 1.5\n")
    np.testing.assert_array_equal(_read_written(_Lammps(1), path), [[10, 1.5]])
    main = _read_written(_Lammps(4, _Comm(0)), path)
    np.testing.assert_array_equal(main, [[10, 1.5]])
    # another process, whose own folder holds nothing, gets what the main read
    missing = tmp_path / "missing.txt"
    other = _read_written(_Lammps(4, _Comm(1, sent=main)), missing)
    np.testing.assert_array_equal(other, main)
    # an error of the main process reaches every process
    with pytest.raises(FileNotFoundError):
        _read_written(_Lammps(4, _Comm(0)), missing)
    with pytest.raises(FileNotFoundError):
        _read_written(_Lammps(4, _Comm(1, sent=FileNotFoundError("missing"))), path)
    with pytest.raises(InvalidParameter, match="needs mpi4py"):
        _read_written(_Lammps(4, None), path)


def test_a_log_of_lammps(setfl, tmp_path):
    """The log of the LAMMPS engine names LAMMPS, its processes and switches;
    its rows read back as the thermodynamic state."""
    potential = LAMMPS(
        f"pair_style eam/alloy\npair_coeff * * {setfl} Cu Ni",
        ["Cu", "Ni"],
        cmdargs=["-nocite"],
    )
    path = tmp_path / "md.log"
    with MolecularDynamics(crystal(), potential, timestep=0.002, log=path) as md:
        md.velocities(300, seed=1)
        md.run(40, ensemble="nvt", temperature=300, thermo=20)
        thermo = md.thermo
    text = path.read_text(encoding="utf-8")
    assert "# engine: LAMMPS " in text and "1 process, -nocite" in text
    rows = np.loadtxt(path)
    np.testing.assert_allclose(
        rows[:, 2], thermo["temperature"].to_numpy(), rtol=0, atol=5.0001e-4
    )


def test_restart_files_are_of_runs_in_mdapy(tmp_path, potential):
    with MolecularDynamics(crystal(), potential) as md:
        with pytest.raises(InvalidParameter, match="write_restart"):
            md.save(tmp_path / "md.restart")
        with pytest.raises(InvalidParameter, match="write_restart"):
            md.run(10, restart=tmp_path / "md.restart", restart_every=5)


def test_masses_that_lammps_does_not_take(potential):
    """LAMMPS moves the atoms with the masses of the potential's file or of the
    elements: a column of others is refused, one of another table is taken; with
    MDAPY's own dynamics the velocities have the masses of the column."""
    system = crystal()
    with MolecularDynamics(system, potential) as md:
        kinds = md.lammps.numpy.extract_atom("type")[: len(system)]
        taken = md.lammps.numpy.extract_atom("mass").ravel()[-2:][kinds - 1]
        ids = md.lammps.numpy.extract_atom("id")[: len(system)].copy()
    taken = taken[np.argsort(ids)]
    with MolecularDynamics(system.with_columns(mass=1.004 * taken), potential) as md:
        md.velocities(300, seed=1)
        md.run(2)
    heavy = taken.copy()
    heavy[5] *= 1.02
    with pytest.raises(
        InvalidParameter, match="the mass column gives atom 5, .*engine"
    ):
        MolecularDynamics(system.with_columns(mass=heavy), potential)
    heavy = system.with_columns(mass=4 * taken)
    with MolecularDynamics(heavy, potential, engine="mdapy") as md:
        md.velocities(300, seed=1)
        v = md.system["velocities"]
        kinetic = 2 * taken @ (v**2).sum(axis=1) * units.AMU_A2_PER_PS2_TO_EV
        thermal = 1.5 * (len(system) - 1) * units.BOLTZMANN * 300
        assert kinetic == pytest.approx(thermal, rel=1e-9)
