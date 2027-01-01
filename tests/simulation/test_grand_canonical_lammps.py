# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Atoms that come and go, and virtual insertions, against fix gcmc and fix widom of
LAMMPS, at the same chemical potential."""

import importlib.util
import math

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.thermodynamics import insertion_chemical_potential
from mdapy.simulation.monte_carlo import grand_canonical_monte_carlo

from calculators.eam_files import PARAMETERS, write_setfl

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("lammps") is None, reason="needs LAMMPS"
    ),
    pytest.mark.long_dynamics,
]

_TEMPERATURE = 3000.0
_KT = units.BOLTZMANN * _TEMPERATURE


def of_lammps(folder, system, fix, steps, warm, value):
    """The mean of a value of a fix over steps, and its error from ten blocks."""
    import lammps

    mdapy.io.write(folder / "start.data", system, elements=["Cu", "Ni"])
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        if not lmp.has_package("MC"):
            pytest.skip("LAMMPS has no package MC")
        lmp.commands_string(f"""
units metal
atom_style atomic
atom_modify map array
read_data {folder / "start.data"}
pair_style eam/alloy
pair_coeff * * {folder / "alloy"} Cu Ni
group gas type 2
{fix}
run {warm} post no""")
        out = []
        for _ in range(steps):
            lmp.command("run 1 post no")
            out.append(value(lmp))
        blocks = np.reshape(out, (10, -1)).mean(axis=1)
        return np.mean(out), blocks.std(ddof=1) / math.sqrt(10)
    finally:
        lmp.close()


def test_against_lammps(tmp_path, monkeypatch):
    """Nickel in a wide rigid crystal of copper, so many that they feel each other.
    The embedding energy of an atom alone is zero here: fix gcmc leaves it behind
    when it takes an atom out, and with the 5.4 eV of the file of the other tests it
    found 51 atoms in place of 6."""
    for p in PARAMETERS.values():
        monkeypatch.setitem(p, "E0", p["A"] * p["rho_e"] ** 2)
    write_setfl(tmp_path / "alloy")
    potential = EAM(tmp_path / "alloy")
    crystal = build_crystal("fcc", 4.6, elements="Cu", repeat=(3, 3, 3))
    free = insertion_chemical_potential(
        [crystal] * 50, potential, "Ni", _TEMPERATURE, trials=2000, min_distance=1.0
    )
    theirs = of_lammps(
        tmp_path, crystal,
        f"fix w all widom 1 2000 2 7 {_TEMPERATURE}",
        100, 0, lambda lmp: lmp.extract_fix("w", 0, 1, 0),
    )  # fmt: skip
    volume = crystal.box.volume
    # its first number is -kT ln of the mean of exp(-dU / kT)
    length = units.PLANCK / math.sqrt(
        2 * math.pi * 58.6934 * units.AMU_A2_PER_PS2_TO_EV * _KT
    )
    mine = free.chemical_potential + _KT * math.log(volume / length**3)
    print("insertions", mine, free.error, "LAMMPS", theirs)
    assert abs(mine - theirs[0]) < 4.5 * math.hypot(free.error, theirs[1])

    mu = free.chemical_potential + _KT * math.log(8.0)
    result = grand_canonical_monte_carlo(
        crystal, potential, element="Ni", chemical_potential=mu,
        temperature=_TEMPERATURE, rounds=3000, equilibration=100, min_distance=1.0,
        seed=3,
    )  # fmt: skip
    atoms, error = of_lammps(
        tmp_path, crystal,
        f"fix g gas gcmc 1 200 0 2 11 {_TEMPERATURE} {mu!r} 0.0 overlap_cutoff 1.0",
        300, 50, lambda lmp: lmp.get_natoms() - len(crystal),
    )  # fmt: skip
    print("atoms", result.atoms, result.atoms_error, "LAMMPS", atoms, error)
    assert abs(result.atoms - atoms) < 4.5 * math.hypot(result.atoms_error, error)
    assert abs(atoms - 8.0) > 0.5  # they do feel each other
