# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Force-bias Monte Carlo against fix tfmc of LAMMPS, whose random numbers are
others: single moves from the same forces, and the energy that long moves keep,
which is far from that of molecular dynamics and so tells the rule."""

import importlib.util

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import force_bias_monte_carlo
from mdapy.units import BOLTZMANN

_MASSES = {"Cu": 64.0, "Ni": 4.0}  # far apart, so that the fourth root shows


def has_tfmc():
    if importlib.util.find_spec("lammps") is None:
        return False
    import lammps

    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        return lmp.has_style("fix", "tfmc")
    finally:
        lmp.close()


pytestmark = pytest.mark.skipif(
    not has_tfmc(), reason="needs LAMMPS with its package MC"
)


@pytest.fixture(scope="module")
def alloy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("eam")
    EAM.zhou(["Cu", "Ni"]).write(folder / "alloy")
    lattice = build_crystal("fcc", 3.57, repeat=(5, 5, 5))
    system = random_alloy(lattice, {"Cu": 0.5, "Ni": 0.5}, seed=1)
    shake = np.random.default_rng(0).normal(scale=0.08, size=(len(system), 3))
    masses = np.array([_MASSES[e] for e in system["element"]])
    system = system.with_columns(positions=system["positions"] + shake, mass=masses)
    return folder, system, EAM(folder / "alloy")


def in_lammps(folder, system, temperature, step, seed):
    """LAMMPS with the atoms and fix tfmc."""
    import lammps

    data = folder / f"alloy{seed}.data"
    mdapy.io.write(data, system.select("element", "positions"), elements=["Cu", "Ni"])
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    lmp.commands_string(f"""
units metal
atom_style atomic
atom_modify map array
read_data {data}
pair_style eam/alloy
pair_coeff * * {folder / "alloy"} Cu Ni
mass 1 {_MASSES["Cu"]}
mass 2 {_MASSES["Ni"]}
fix move all tfmc {step} {temperature} {seed}""")
    return lmp


def test_one_move(alloy):
    """Moves from the same forces, each less the mean and over the width that the
    density gives for its force: of both programs the mean is 0 and the variance
    1, for each element, at forces with F D of some kT."""
    folder, system, potential = alloy
    temperature, step, n = 150.0, 0.1, len(system)
    forces = potential.compute(system).forces
    light = np.asarray(system["mass"]) == _MASSES["Ni"]
    reach = np.where(light, step, step * (4 / 64) ** 0.25)[:, None]
    g = np.abs(forces) * reach / (2 * BOLTZMANN * temperature)
    assert np.median(g) > 1
    mean = np.sign(forces) * reach * (1 / np.tanh(g) - 1 / g) / 2
    width = reach * np.sqrt(
        (1 / g**2 - 1 / np.sinh(np.minimum(g, 300)) ** 2) / 4 + 1 / 12
    )
    side = np.diag(system.box.matrix)
    mine, theirs = [], []
    for seed in range(1, 31):
        out = force_bias_monte_carlo(
            system,
            potential,
            temperature=temperature,
            moves=1,
            max_move=step,
            seed=seed,
        ).system["positions"]
        mine.append(out)
        lmp = in_lammps(folder, system, temperature, step, seed * 7919)
        try:
            lmp.command("run 1 post no")
            order = np.argsort(lmp.numpy.extract_atom("id")[:n])
            theirs.append(np.array(lmp.numpy.extract_atom("x")[:n])[order])
        finally:
            lmp.close()
    for places in (mine, theirs):
        d = np.array(places) - system["positions"]
        d -= side * np.round(d / side)
        assert (np.abs(d) <= reach * (1 + 1e-9)).all()
        z = (d - mean) / width
        for which in (light, ~light):
            count = z[:, which].size
            assert abs(z[:, which].mean()) < 4.5 / count**0.5
            assert z[:, which].var() == pytest.approx(1, abs=0.03)


def test_energy_of_long_moves(alloy):
    """The mean energy that moves of 0.15 Å keep at 300 K, several runs of each
    judged by the errors over the runs; and well above the energy of short ones."""
    folder, system, potential = alloy
    temperature, step, runs = 300.0, 0.15, 5
    unit = 1.5 * len(system) * BOLTZMANN * temperature
    mine, theirs, short = [], [], []
    for seed in range(1, runs + 1):
        for length, to in ((step, mine), (0.04, short)):
            records = force_bias_monte_carlo(
                system, potential, temperature=temperature, moves=2500, max_move=length,
                record_every=10, seed=seed,
            ).records  # fmt: skip
            to.append(records["energy"][100:].mean() / unit)
        lmp = in_lammps(folder, system, temperature, step, seed * 7919)
        try:
            lmp.command("run 1000 post no")
            energies = []
            for _ in range(150):
                lmp.command("run 10 post no")
                energies.append(lmp.get_thermo("pe"))
            theirs.append(np.mean(energies) / unit)
        finally:
            lmp.close()
    error = np.sqrt((np.var(mine, ddof=1) + np.var(theirs, ddof=1)) / runs)
    assert abs(np.mean(mine) - np.mean(theirs)) < 4 * error
    assert np.mean(mine) - np.mean(short) > 20 * error
