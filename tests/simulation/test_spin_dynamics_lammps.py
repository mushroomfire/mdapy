# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamics of magnetic moments in MDAPY against LAMMPS's SPIN package,
step by step: fix nve/spin with pair spin/exchange, fix precession/spin and
the damping of fix langevin/spin at 0 K, on a lattice that is held and on
one that moves. Skipped where LAMMPS or its SPIN package is not installed.

What is mapped, since LAMMPS turns a unit spin of angular momentum hbar and
MDAPY a moment of m Bohr magnetons:

- LAMMPS counts a pair once, MDAPY twice: a of spin/exchange is twice a of
  MDAPY in the energy and the forces.
- LAMMPS's precession is that of moments of g = 2 Bohr magnetons. With other
  moments on a held lattice, the a of LAMMPS is 4 a / m; its K is 2 K / m.
- LAMMPS's Zeeman rate is m times that of the field with its own Bohr
  magneton, 5.78901e-5 eV/T: its field is B mu_B / (5.78901e-5 m).
- LAMMPS turns a spin by the Cayley transform of its rotation, with hbar of
  its metal units: both set in MDAPY for these runs.
- LAMMPS takes the pull of an easy axis and the damping where a turn
  starts, MDAPY at its middle: the start set in MDAPY for these runs.
- At 0 K fix langevin/spin leaves out the factor 1 / (1 + alpha²) of the
  damped precession, which it applies with the random field only: its
  moments run (1 + alpha²) times faster than those of the equation of
  Landau, Lifshitz and Gilbert that MDAPY follows at every temperature. On a
  held lattice LAMMPS gets a time step that much shorter; with a lattice
  that moves the two cannot be compared with damping."""

import math

import numpy as np
import pytest

import mdapy.simulation._integrator as integrator
import mdapy.simulation._spins as spins_module
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import Morse, Overlay, SpinHamiltonian
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, SpinLangevin

lammps = pytest.importorskip("lammps")
DOUBLE_2D = lammps.LAMMPS_DOUBLE_2D

LAMMPS_MU_B = 5.78901e-5
MASS = 55.845
A, B, D, CUTOFF = 0.01363, 0.2171, 1.841, 3.5
MORSE = (0.4174, 1.3885, 2.845)
MORSE_CUTOFF = 4.5


def _has_spin() -> bool:
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        return "SPIN" in lmp.installed_packages
    finally:
        lmp.close()


pytestmark = pytest.mark.skipif(not _has_spin(), reason="LAMMPS without SPIN")


@pytest.fixture
def as_lammps(monkeypatch):
    """LAMMPS's constants and its turn of a spin in MDAPY's dynamics."""
    monkeypatch.setattr(integrator, "_MVV2E", 1.0364269e-4)
    monkeypatch.setattr(integrator, "_FTM2V", 1.0 / 1.0364269e-4)
    monkeypatch.setattr(spins_module, "HBAR", 4.135667403e-3 / (2.0 * math.pi))
    monkeypatch.setattr(spins_module, "CAYLEY", True)
    monkeypatch.setattr(spins_module, "PASSES", 0)


def _iron(moment: float, seed: int, spread: float = 0.0):
    """bcc iron with moments tilted at random about z, the atoms displaced
    by spread, with velocities when they are."""
    rng = np.random.default_rng(seed)
    system = build_crystal("bcc", 2.8665, elements="Fe", repeat=(4, 4, 4))
    n = len(system)
    e = np.tile([0.0, 0.0, 1.0], (n, 1)) + 0.6 * rng.normal(size=(n, 3))
    e /= np.linalg.norm(e, axis=1)[:, None]
    columns = {"magmoms": moment * e, "mass": np.full(n, MASS)}
    if spread:
        columns["positions"] = system["positions"] + spread * rng.normal(size=(n, 3))
        columns["velocities"] = 2.0 * rng.normal(size=(n, 3))
    return system.with_columns(**columns)


def _lammps_run(system, steps, dt, commands, moving):
    """The spins, positions, velocities and potential energy after each step
    of a run of LAMMPS with those commands."""
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        n = len(system)
        length = [float(v) for v in np.diag(system.box.matrix)]
        lmp.commands_string(
            "units metal\natom_style spin\natom_modify map array sort 0 0.0\n"
            "boundary p p p\n"
            f"region box block 0 {length[0]!r} 0 {length[1]!r} 0 {length[2]!r}\n"
            f"create_box 1 box\nmass 1 {MASS!r}"
        )
        x = np.asarray(system["positions"], dtype=float)
        v = (
            np.asarray(system["velocities"], dtype=float)
            if "velocities" in system.table.columns
            else np.zeros((n, 3))
        )
        lmp.create_atoms(
            n, list(range(1, n + 1)), [1] * n, x.ravel().tolist(), v.ravel().tolist()
        )
        magmoms = np.asarray(system["magmoms"], dtype=float)
        size = np.linalg.norm(magmoms, axis=1)
        sp = lmp.numpy.extract_atom("sp", dtype=DOUBLE_2D, nelem=n, dim=4)
        ids = lmp.numpy.extract_atom("id")[:n]
        assert np.array_equal(ids, np.arange(1, n + 1))
        sp[:n, :3] = magmoms / size[:, None]
        sp[:n, 3] = size
        lmp.commands_string(
            commands
            + "\nneighbor 1.0 bin\nneigh_modify every 1 delay 0 check yes\n"
            + f"fix integrate all nve/spin lattice {'moving' if moving else 'frozen'}\n"
            + f"timestep {dt!r}\nthermo_style custom step pe ke\nrun 0 post no"
        )
        out = []
        for _ in range(steps):
            lmp.command("run 1 pre no post no")
            out.append(
                (
                    lmp.numpy.extract_atom("sp", dtype=DOUBLE_2D, nelem=n, dim=4)[
                        :n, :3
                    ].copy(),
                    lmp.numpy.extract_atom("x")[:n].copy(),
                    lmp.numpy.extract_atom("v")[:n].copy(),
                    lmp.get_thermo("pe"),
                )
            )
        return out
    finally:
        lmp.close()


def _mdapy_run(system, potential, steps, dt, controls):
    md = MolecularDynamics(system, potential, timestep=dt)
    out = []
    for frame in md.iterate(steps, save_every=1, thermo=1, controls=controls):
        out.append(frame)
    energies = md.thermo["potential_energy"].to_numpy()
    return [
        (
            frame["magmoms"] / np.linalg.norm(frame["magmoms"], axis=1)[:, None],
            frame["positions"],
            frame["velocities"],
            energy,
        )
        for frame, energy in zip(out[1:], energies[1:])
    ]


def _unwrapped(x, reference, length):
    return x - length * np.round((x - reference) / length)


@pytest.mark.parametrize(
    "moment, anisotropy, field, damping",
    [
        (2.0, 0.0, (0.0, 0.0, 0.0), 0.0),
        (2.2, 0.0, (0.0, 0.0, 0.0), 0.0),
        (2.0, 2.0e-3, (30.0, -50.0, 80.0), 0.0),
        (2.2, -1.5e-3, (0.0, 40.0, 0.0), 0.0),
        (2.0, 0.0, (0.0, 0.0, 0.0), 0.05),
        (2.2, 1.0e-3, (10.0, 20.0, 60.0), 0.3),
    ],
)
def test_held_lattice_follows_lammps(as_lammps, moment, anisotropy, field, damping):
    system = _iron(moment, seed=1)
    steps, dt = 200, 1.0e-3
    axis = np.array([1.0, 2.0, -1.0]) / math.sqrt(6.0)
    spin = SpinHamiltonian(
        (A, B, D), CUTOFF, offset=False, anisotropy=anisotropy, axis=axis, field=field
    )
    controls = [Hold(np.ones(len(system), dtype=bool))]
    if damping:
        controls.append(SpinLangevin(0.0, damping))
    ours = _mdapy_run(system, spin, steps, dt, controls)
    scale = 2.0 / moment  # of every energy that turns the spins of LAMMPS
    b = np.asarray(field)
    size = float(np.linalg.norm(b))
    commands = (
        f"pair_style spin/exchange {CUTOFF!r}\n"
        f"pair_coeff * * exchange {CUTOFF!r} {2.0 * A * scale!r} {B!r} {D!r}\n"
    )
    terms = []
    if size:
        h = size * units.BOHR_MAGNETON / (LAMMPS_MU_B * moment)
        terms.append("zeeman {!r} {!r} {!r} {!r}".format(h, *(b / size).tolist()))
    if anisotropy:
        terms.append(
            "anisotropy {!r} {!r} {!r} {!r}".format(anisotropy * scale, *axis.tolist())
        )
    if damping and not terms:  # fix langevin/spin needs one before it
        terms.append("zeeman 0.0 0.0 0.0 1.0")
    if terms:
        commands += f"fix field all precession/spin {' '.join(terms)}\n"
    if damping:
        commands += f"fix bath all langevin/spin 0.0 {damping!r} 21\n"
    theirs = _lammps_run(
        system, steps, dt / (1.0 + damping * damping), commands, moving=False
    )
    worst = max(np.abs(a[0] - b[0]).max() for a, b in zip(ours, theirs))
    print("held lattice, largest difference of a spin:", worst)
    assert worst < 1e-10
    # the spins did turn
    assert np.abs(ours[-1][0] - ours[0][0]).max() > 0.1


@pytest.mark.parametrize("offset", [True, False])
def test_moving_lattice_follows_lammps(as_lammps, offset):
    system = _iron(2.0, seed=2, spread=0.03)
    steps, dt = 200, 1.0e-3
    field = (0.0, 0.0, 25.0)
    spin = SpinHamiltonian(
        (A, B, D), CUTOFF, offset=offset, anisotropy=1.0e-3, field=field
    )
    potential = Overlay([Morse({"Fe": MORSE}, MORSE_CUTOFF), spin])
    ours = _mdapy_run(system, potential, steps, dt, [])
    h = 25.0 * units.BOHR_MAGNETON / (LAMMPS_MU_B * 2.0)
    commands = (
        f"pair_style hybrid/overlay morse {MORSE_CUTOFF!r} spin/exchange {CUTOFF!r}\n"
        "pair_coeff * * morse {!r} {!r} {!r}\n".format(*MORSE)
        + f"pair_coeff * * spin/exchange exchange {CUTOFF!r} {2.0 * A!r} {B!r} {D!r} "
        f"offset {'yes' if offset else 'no'}\n"
        f"fix field all precession/spin zeeman {h!r} 0.0 0.0 1.0 "
        "anisotropy 0.001 0.0 0.0 1.0\nfix_modify field energy yes\n"
    )
    theirs = _lammps_run(system, steps, dt, commands, moving=True)
    length = np.diag(system.box.matrix)
    worst = np.zeros(4)
    for (e, x, v, energy), (e_l, x_l, v_l, energy_l) in zip(ours, theirs):
        worst = np.maximum(
            worst,
            [
                np.abs(e - e_l).max(),
                np.abs(_unwrapped(x, x_l, length) - x_l).max(),
                np.abs(v - v_l).max(),
                abs(energy - energy_l),
            ],
        )
    print("moving lattice, largest differences (spin, x, v, energy):", worst)
    assert (worst < [1e-10, 1e-10, 1e-9, 1e-9]).all()
    assert np.abs(ours[-1][0] - ours[0][0]).max() > 0.1
    assert np.abs(ours[-1][1] - ours[0][1]).max() > 0.01


def test_the_lammps_engine_takes_no_bath_of_moments():
    from mdapy.calculators import LAMMPS

    system = build_crystal("bcc", 2.8665, elements="Fe", repeat=(3, 3, 3))
    potential = LAMMPS(
        "pair_style morse 4.5\npair_coeff * * 0.4174 1.3885 2.845", ["Fe"]
    )
    with MolecularDynamics(system, potential) as md:
        with pytest.raises(
            Exception,
            match=r"a SpinLangevin needs MDAPY's own dynamics, where the magnetic "
            r"moments move, and a potential that gives their fields: add one to "
            r"the potential of LAMMPS, Overlay\(\[LAMMPS\(...\), "
            r"SpinHamiltonian\(...\)\]\), which runs in MDAPY's dynamics",
        ):
            md.run(1, controls=[SpinLangevin(100.0, 0.1)])
