# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Chemical potential differences against LAMMPS: fix atom/swap changes the
elements of single atoms at a given difference, by whole energies; the numbers
of atoms it finds in equilibrium are those that the free energies of MDAPY
at fixed compositions give."""

import importlib.util

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.elements import atomic_masses
from mdapy.properties.thermodynamics import chemical_potential_difference
from mdapy.simulation.monte_carlo import swap_monte_carlo
from mdapy.units import BOLTZMANN

from calculators.eam_files import write_setfl

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("lammps") is None, reason="needs LAMMPS"
)

_TEMPERATURE = 1500.0
_KT = BOLTZMANN * _TEMPERATURE


def nickel_of_lammps(folder, system, difference, seed):
    """The number of nickel atoms after every 32 attempts at this chemical
    potential of nickel minus that of copper."""
    import lammps

    data = folder / f"start{seed}.data"
    mdapy.io.write(data, system, elements=["Cu", "Ni"])
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        if not lmp.has_style("fix", "atom/swap"):
            pytest.skip("LAMMPS without the package MC")
        lmp.commands_string(f"""
units metal
atom_style atomic
atom_modify map array
read_data {data}
pair_style eam/alloy
pair_coeff * * {folder / "alloy"} Cu Ni
fix change all atom/swap 1 32 {seed} {_TEMPERATURE} ke no semi-grand yes types 1 2 mu 0.0 {difference!r}
run 100""")
        counts = []
        for _ in range(600):
            lmp.command("run 1 pre no post no")
            types = lmp.numpy.extract_atom("type")[: len(system)]
            counts.append(int(np.count_nonzero(types == 2)))
        return np.array(counts)
    finally:
        lmp.close()


# with 9 nickel atoms the changes from nickel to copper alone are far less certain
# than both ways together, which are used
@pytest.mark.filterwarnings("ignore:the chemical potential difference")
def test_the_composition_at_a_chemical_potential_difference(tmp_path):
    write_setfl(tmp_path / "alloy")
    potential = EAM(tmp_path / "alloy")
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
    n = len(crystal)
    # the atoms off their places, so that the changes are not all alike
    crystal = mdapy.System(
        box=crystal.box,
        positions=crystal["positions"]
        + np.random.default_rng(2).normal(scale=0.08, size=(n, 3)),
        elements=crystal["element"],
    )
    counts = np.arange(9, n, 15)
    excess, errors = [], []
    for nickel in counts:
        names = np.array(["Cu"] * n)
        names[np.random.default_rng(nickel).permutation(n)[:nickel]] = "Ni"
        system, frames = crystal.with_columns(element=names), []
        for k in range(160):
            system = swap_monte_carlo(
                system, potential, temperature=_TEMPERATURE, swaps=300, seed=k
            ).system
            frames.append(system)
        result = chemical_potential_difference(
            frames[10:], potential, ("Cu", "Ni"), _TEMPERATURE
        )
        errors.append(result.error)
        # LAMMPS leaves out the masses
        excess.append(
            result.excess - 1.5 * _KT * np.log(np.divide(*atomic_masses(["Cu", "Ni"])))
        )
    curve = np.polynomial.Polynomial.fit(counts / n, excess, 4)
    assert max(errors) < 1e-3
    assert np.ptp(curve(counts / n)) > 0.05  # the difference does depend on x

    # the probability of each number of nickel atoms at a given difference
    m = np.arange(n)
    step = curve((m + 0.5) / n) - _KT * np.log((n - m) / (m + 1))
    free = np.concatenate([[0.0], np.cumsum(step)])
    for aim in (0.3, 0.7):
        difference = float(curve(aim) + _KT * np.log(aim / (1 - aim)))
        weights = (difference * np.arange(n + 1) - free) / _KT
        weights = np.exp(weights - weights.max())
        expected = weights @ np.arange(n + 1) / weights.sum()
        means = []
        for seed in range(6):
            names = np.array(["Cu"] * n)
            names[: int(aim * n)] = "Ni"
            start = crystal.with_columns(element=names)
            means.append(
                nickel_of_lammps(tmp_path, start, difference, 11 + seed).mean()
            )
        error = np.std(means, ddof=1) / np.sqrt(len(means))
        print(f"{np.mean(means):.2f} +- {error:.2f} in LAMMPS, {expected:.2f} here")
        assert error < 0.5
        assert abs(np.mean(means) - expected) < 3 * error + 0.2
