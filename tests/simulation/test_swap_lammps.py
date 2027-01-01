# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Monte Carlo of swaps against fix atom/swap of LAMMPS, which computes the
whole energy for each attempt: averages in equilibrium."""

import importlib.util

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.neighbor import NeighborList
from mdapy.simulation.monte_carlo import swap_monte_carlo

from calculators.eam_files import write_setfl

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("lammps") is None, reason="needs LAMMPS"
)

_TEMPERATURE = 1500.0
_SEEDS = 12


def of_lammps(folder, system, seed, equilibration, samples, between):
    """The energies and the elements (1 or 2) of samples between attempts
    apart."""
    import lammps

    data = folder / f"alloy{seed}.data"
    mdapy.io.write(data, system, elements=["Cu", "Ni"])
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lmp.commands_string(f"""
units metal
atom_style atomic
atom_modify map array
read_data {data}
pair_style eam/alloy
pair_coeff * * {folder / "alloy"} Cu Ni
fix swap all atom/swap 1 {between} {100 + seed} {_TEMPERATURE} types 1 2 ke no
run {equilibration // between}""")
        energies, types = [], []
        for _ in range(samples):
            lmp.command("run 1 post no")
            energies.append(lmp.get_thermo("pe"))
            types.append(np.array(lmp.numpy.extract_atom("type")[: len(system)]))
            ids = np.array(lmp.numpy.extract_atom("id")[: len(system)])
            types[-1] = types[-1][np.argsort(ids)]
        return np.array(energies), np.array(types)
    finally:
        lmp.close()


def test_equilibrium_of_fix_atom_swap(tmp_path):
    """108 atoms shaken off their places: twelve independent runs of each from
    random arrangements. The means of the energy, of its square about a common
    value (its fluctuation) and of the share of unlike nearest neighbors are
    judged by the standard errors over the runs."""
    write_setfl(tmp_path / "alloy")
    potential = EAM(tmp_path / "alloy")
    lattice = build_crystal("fcc", 3.6, repeat=(3, 3, 3))
    near = NeighborList.build(lattice, 3.0)
    shaken = np.random.default_rng(0).normal(scale=0.08, size=(len(lattice), 3))
    lattice = lattice.with_columns(positions=lattice["positions"] + shaken)

    def unlike(kinds):
        return np.mean(kinds[..., near.i] != kinds[..., near.j])

    start, mine, theirs, shares = [], [], [], []
    for seed in range(_SEEDS):
        system = random_alloy(lattice, {"Cu": 0.5, "Ni": 0.5}, seed=seed)
        start.append(potential.compute(system).energy)
        energies, types = of_lammps(tmp_path, system, seed, 1500, 40, 100)
        theirs.append(energies)
        warm = swap_monte_carlo(
            system, potential, temperature=_TEMPERATURE, swaps=5_000, seed=seed
        )
        seen, share = [], []
        for k in range(40):
            warm = swap_monte_carlo(
                warm.system, potential, temperature=_TEMPERATURE, swaps=1_000,
                record_every=100, seed=1000 * (seed + 1) + k,
            )  # fmt: skip
            seen.append(warm.records["energy"][1:].to_numpy())
            share.append(unlike(warm.system["element"]))
        mine.append(np.concatenate(seen))
        shares.append((np.mean(share), unlike(types)))
    mine, theirs, shares = np.array(mine), np.array(theirs), np.array(shares)
    center = 0.5 * (mine.mean() + theirs.mean())

    def of_runs(energies, share):
        square = ((energies - center) ** 2).mean(axis=1)
        return np.stack([energies.mean(axis=1), square, share])

    ours, other = of_runs(mine, shares[:, 0]), of_runs(theirs, shares[:, 1])
    difference = ours.mean(axis=1) - other.mean(axis=1)
    error = np.sqrt((ours.var(axis=1, ddof=1) + other.var(axis=1, ddof=1)) / _SEEDS)
    print("LAMMPS", other.mean(axis=1), "difference", difference, "error", error)
    print("in standard errors", difference / error)
    assert (np.abs(difference) < 4.0 * error).all()
    # what is compared is known far better than the energy gained by swapping
    assert np.mean(start) - theirs.mean() > 100.0 * error[0]
    assert error[1] < 0.25 * other[1].mean() and error[2] < 0.01
