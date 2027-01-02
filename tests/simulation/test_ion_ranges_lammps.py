# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Ions through a film of silicon against LAMMPS, in which every atom moves but only
the pairs of the ion with an atom have a potential: how the ions leave, and the energy
of each atom that they hit."""

import importlib.util
import math

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.simulation.ion_ranges import Layer
from simulation.ion_scattering import Zbl
from simulation.test_ion_ranges import kernel, shoot

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("lammps") is None, reason="needs LAMMPS"
)

A, PLANES, MASS = 5.431, 8, 28.085


def in_lammps(folder, start, beam, energy):
    """The position, the velocity of the ion behind the film in Å/ps, and the kinetic
    energies of the atoms with their sites."""
    import lammps

    zbl = Zbl(14, 14)
    r = np.linspace(0.01, zbl.cutoff, 50_000)
    rows = np.column_stack([np.arange(1, 50_001), r, *zbl(r)])
    with open(folder / "pair", "w") as out:
        out.write(f"# Si\n\nSI\nN 50000 R 0.01 {zbl.cutoff!r}\n\n")
        np.savetxt(out, rows, fmt="%d %.15g %.15g %.15g")
    unit = 1.0364269e-4  # amu Å²/ps² in eV
    speed = math.sqrt(2 * energy / (MASS * unit)) * np.asarray(beam)
    side, height = 6, PLANES // 4
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lmp.commands_string(f"""
units metal
atom_style atomic
atom_modify map array
boundary p p s
lattice custom {A} a1 1 0 0 a2 0 1 0 a3 0 0 1 &
  basis 0 0 0.125 basis 0.5 0.5 0.125 basis 0.25 0.25 0.375 basis 0.75 0.75 0.375 &
  basis 0 0.5 0.625 basis 0.5 0 0.625 basis 0.25 0.75 0.875 basis 0.75 0.25 0.875
region all block -{side} {side} -{side} {side} -2 {height + 3}
create_box 2 all
create_atoms 1 single {start[0]} {start[1]} {start[2]} units box
region film block INF INF INF INF 0 {height - 0.01}
create_atoms 2 region film
mass * {MASS}
pair_style hybrid table linear 50000
pair_coeff 1 2 table {folder / "pair"} SI
pair_coeff 1 1 none
pair_coeff 2 2 none
velocity all set 0 0 0
group ion id 1
velocity ion set {speed[0]} {speed[1]} {speed[2]} units box
neighbor 1.0 bin
neigh_modify every 1 delay 0 check yes
fix 1 all nve
fix 2 all dt/reset 1 1e-9 0.001 0.002 units box
""")
        count = lmp.extract_global("natoms")
        site = np.array(lmp.gather_atoms("x", 1, 3)).reshape(count, 3)
        for _ in range(400):
            lmp.command("run 100 post no")
            x = np.array(lmp.gather_atoms("x", 1, 3)).reshape(count, 3)
            if x[0, 2] > height * A + zbl.cutoff:
                break
        v = np.array(lmp.gather_atoms("v", 1, 3)).reshape(count, 3)
        kinetic = 0.5 * MASS * unit * (v**2).sum(1)
        return v[0], kinetic, site
    finally:
        lmp.close()


@pytest.mark.parametrize(
    "start, beam, energy",
    [
        ((0.7, 0.3), (0.3, 0.1, 1.0), 3000.0),
        ((2.1, 3.3), (0.0, 0.0, 1.0), 3000.0),
        ((1.1, 1.9), (0.2, 0.3, 1.0), 10000.0),
    ],
)
def test_the_same_flight(tmp_path, start, beam, energy):
    beam = np.array(beam) / np.linalg.norm(beam)
    crystal = build_crystal("diamond", A, elements="Si")
    film = Layer(crystal, thickness=PLANES * A / 4)
    place = np.array([*start, -4.3])
    ends, fate, recoils, _ = shoot(kernel(film), place, beam, energy, threshold=1.0)
    assert fate[0] == 2
    velocity, kinetic, site = in_lammps(tmp_path, place, beam, energy)
    ion = 0.5 * MASS * 1.0364269e-4 * velocity @ velocity
    # the steps of 0.1 of the distance give an atom up to 0.4 % too much, and each hard hit
    # enlarges the error of the path; both fall as the square of the step
    given = energy - ion
    assert ends[0, 6] == pytest.approx(ion, abs=0.012 * given)
    # half of that of the energy for the momentum given
    turn = 0.0075 * math.sqrt(given / energy)
    assert ends[0, 3:6] == pytest.approx(velocity / np.linalg.norm(velocity), abs=turn)
    hit = np.flatnonzero(kinetic > 1.0)[1:]
    hit = hit[np.lexsort(site[hit].round(2).T)]
    mine = recoils[np.lexsort(recoils[:, :3].round(2).T)]
    assert len(mine) == len(hit) >= 3
    assert np.allclose(mine[:, :3], site[hit], atol=1e-6)
    assert np.allclose(mine[:, 6], kinetic[hit], rtol=0.015)
