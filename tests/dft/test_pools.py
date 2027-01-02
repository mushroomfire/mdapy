# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Pools of processes over the pairs of spin and k-point, run by mpirun with
mpi4py (all on one GPU here), against one process: silicon without spin,
iron of PAW with spin (free, at a fixed total moment and in a charged cell), the
dielectric response of silicon carbide, norm-conserving and of PAW, HSE06 of
silicon on four k-points and of oxygen with spin on two, two and three
pools, the three of them holding different numbers of pairs. Band groups, where the processes are more than
the pairs: the processes of a pool share the plane waves of its bands, with
the real bands of Gamma (silicon), complex ones (silicon at another
k-point, aluminium of PAW with the preconditioner of the local density of
states) and spin (iron of PAW at one k-point: two pools of two at four
processes, a group of three at three), r2SCAN (silicon at Gamma), HSE06
(silicon at Gamma and at a k-point, oxygen with spin at Gamma), spinors
(triplet CH2 of noncollinear spin, tilted, and gold with spin-orbit
coupling), and a
second run of silicon from the bands of a first, kept in a state, and excited states, whose
orbitals are followed by overlaps summed over the processes; their data passing device to device (by
MDAPY's mailboxes, also with every sum of three processes in two passes or the eigenvectors of every
Rayleigh-Ritz made in parts, one by each process, and by NCCL where there are as many GPUs as processes), and
through the host. The energy, the eigenvalues, the forces, the stress and the
magnetization. Run as a script under mpirun, it writes what rank 0 gets."""

import json
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu, public

BOHR = 0.529177210903


def cases():
    si = read_upf(espresso.pseudo("Si_std.upf"))
    c = read_upf(espresso.pseudo("C_std.upf"))
    fe = read_upf(espresso.pseudo("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"))
    o = read_upf(espresso.pseudo("O_std.upf"))
    paw = [
        read_upf(espresso.pseudo("pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF")),
        read_upf(public.path("C.pbe-n-kjpaw_psl.1.0.0.UPF")),
    ]
    h, b, s = 5.431 / 2 / BOHR, 2.87 / 2 / BOHR, 4.36 / 2 / BOHR
    return {
        "the dielectric response of silicon carbide": dict(
            cell=[[0, s, s], [s, 0, s], [s, s, 0]], positions=[[0, 0, 0], [0.26, 0.23, 0.255]], kinds=[0, 1],
            pseudos=[si, c], cutoff=12.0, kgrid=(2, 2, 2), offset=(0.5, 0.5, 0.5), bands=8, dielectric=True,
            stress=False,
        ),
        "the dielectric response of silicon carbide of PAW": dict(
            cell=[[0, s, s], [s, 0, s], [s, s, 0]], positions=[[0, 0, 0], [0.26, 0.23, 0.255]], kinds=[0, 1],
            pseudos=paw, cutoff=14.0, density_cutoff=56.0, kgrid=(2, 2, 2), offset=(0.5, 0.5, 0.5), bands=8,
            dielectric=True, stress=False,
        ),
        "silicon": dict(
            cell=[[0, h, h], [h, 0, h], [h, h, 0]], positions=[[0, 0, 0], [0.26, 0.25, 0.24]], kinds=[0, 0],
            pseudos=[si], cutoff=10.0, kgrid=(2, 2, 2), functional="pbe_pw",
        ),
        "silicon of HSE06": dict(
            cell=[[0, h, h], [h, 0, h], [h, h, 0]], positions=[[0, 0, 0], [0.26, 0.25, 0.24]], kinds=[0, 0],
            pseudos=[si], cutoff=8.0, kgrid=(2, 2, 1), functional="hse",
        ),
        # on a density grid of four times the cutoff the residual does not
        # settle below 1e-14 at 20 of 32 positions of the molecule; of six
        # times it does at all eight tried
        "oxygen of HSE06 with spin": dict(
            cell=np.diag([6.5, 7.0, 7.5]), positions=[[0.2, 0.5, 0.5], [0.2 + 2.28 / 6.5, 0.52, 0.49]], kinds=[0, 0],
            pseudos=[o], cutoff=25.0, density_cutoff=150.0, kgrid=(2, 1, 1), functional="hse", smearing="gaussian", sigma=0.005,
            magmoms=[1.0, 1.0], stress=False,
        ),
        "iron": dict(
            cell=[[-b, b, b], [b, -b, b], [b, b, -b]], positions=[[0, 0, 0]], kinds=[0], pseudos=[fe],
            cutoff=15.0, density_cutoff=120.0, kgrid=(2, 2, 2), smearing="gaussian", sigma=0.02, magmoms=[2.5],
        ),
        "iron of a charged cell": dict(
            cell=[[-b, b, b], [b, -b, b], [b, b, -b]], positions=[[0, 0, 0]], kinds=[0], pseudos=[fe],
            cutoff=15.0, density_cutoff=120.0, kgrid=(2, 2, 2), smearing="gaussian", sigma=0.02, magmoms=[2.5],
            charge=0.6,
        ),
        "iron at a fixed total moment": dict(
            cell=[[-b, b, b], [b, -b, b], [b, b, -b]], positions=[[0, 0, 0]], kinds=[0], pseudos=[fe],
            cutoff=15.0, density_cutoff=120.0, kgrid=(2, 2, 2), smearing="gaussian", sigma=0.02, magmoms=[2.5],
            total_magnetization=2.0,
        ),
    }  # fmt: skip


def groups():
    si = read_upf(espresso.pseudo("Si_std.upf"))
    al = read_upf(espresso.pseudo("pslibrary/Al.pbe-n-kjpaw_psl.1.0.0.UPF"))
    fe = read_upf(espresso.pseudo("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"))
    o = read_upf(espresso.pseudo("O_std.upf"))
    au = read_upf(espresso.pseudo("pd-fr/Au-sp_r.upf"))
    cu = read_upf(espresso.pseudo("sssp/Cu.paw.z_11.ld1.psl.v1.0.0-low.upf"))
    c, hydrogen = (
        read_upf(espresso.pseudo("C_std.upf")),
        read_upf(espresso.pseudo("H_std.upf")),
    )
    box = np.diag([10.0, 9.5, 9.0])  # triplet CH2, two electrons more of one spin
    carbon = np.array([5.0, 4.6, 4.4])
    bond = [
        1.08 / BOHR * np.array([x * np.sin(np.radians(67)), np.cos(np.radians(67)), z])
        for x, z in ((1, 0.05), (-1, -0.03))
    ]
    ch2 = np.array([carbon, carbon + bond[0], carbon + bond[1]]) / np.diag(box)
    a, h, b = 5.431 / BOHR, 4.05 / 2 / BOHR, 2.87 / 2 / BOHR
    shear = np.array([[1.0, 0.02, 0.0], [0.0, 1.0, -0.01], [0.0, 0.0, 1.0]])
    fcc = (
        0.5
        * 4.08
        / BOHR
        * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
        @ shear
    )
    gold = np.vstack([fcc[0], fcc[1], 2 * fcc[2]])
    # copper: the fcc cell doubled along its first vector, its atoms displaced
    pair = 3.61 / 2 / 0.529177210903 * np.array([[0, 2, 2], [1, 0, 1], [1, 1, 0]])
    pair_sites = np.array([[0, 0, 0], [0.5, 0, 0]]) + np.random.default_rng(4).uniform(
        -0.01, 0.01, (2, 3)
    )
    cubic = (
        np.array(
            [
                [0, 0, 0],
                [0, 2, 2],
                [2, 0, 2],
                [2, 2, 0],
                [1, 1, 1],
                [1, 3, 3],
                [3, 1, 3],
                [3, 3, 1],
            ]
        )
        / 4
    )
    cubic = cubic + np.random.default_rng(0).normal(scale=0.01, size=cubic.shape)
    excited = dict(
        cell=np.diag([14.0, 8.0, 8.0]), positions=[[0.25, 0.5, 0.4], [0.25, 0.5, 0.6], [0.75, 0.5, 0.4125], [0.75, 0.5, 0.5875]],
        kinds=[0] * 4, pseudos=[hydrogen], cutoff=15.0, smearing="fixed", total_magnetization=0.0,
        functional="pbe_pw", excitation={("down", 0): -1.0, ("down", 1): 1.0},
    )  # fmt: skip
    return {
        "silicon at Gamma": dict(
            cell=np.eye(3) * a, positions=cubic, kinds=[0] * 8, pseudos=[si], cutoff=8.0, gamma=True,
            functional="pbe_pw",
        ),
        "silicon at a k-point": dict(
            cell=[[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]], positions=[[0, 0, 0], [0.26, 0.25, 0.24]],
            kinds=[0, 0], pseudos=[si], cutoff=10.0, kpoints=[[0.25, 0.125, 0.0]], weights=[1.0], functional="pbe_pw",
        ),
        "aluminium of PAW": dict(
            cell=[[0, h, h], [h, 0, h], [h, h, 0]], positions=[[0.01, 0, 0]], kinds=[0], pseudos=[al],
            cutoff=12.0, density_cutoff=96.0, kpoints=[[0.25, 0.125, 0.0]], weights=[1.0], smearing="gaussian",
            sigma=0.02, preconditioner="ldos",
        ),
        "silicon at Gamma of r2SCAN": dict(
            cell=np.eye(3) * a, positions=cubic, kinds=[0] * 8, pseudos=[si], cutoff=8.0, gamma=True,
            functional="r2scan",
        ),
        "silicon at Gamma again": dict(
            cell=np.eye(3) * a, positions=cubic, kinds=[0] * 8, pseudos=[si], cutoff=8.0, gamma=True,
            functional="pbe_pw", then=cubic + 0.004,
        ),
        "silicon at Gamma of HSE06": dict(
            cell=np.eye(3) * a, positions=cubic, kinds=[0] * 8, pseudos=[si], cutoff=8.0, gamma=True,
            functional="hse",
        ),
        "silicon at a k-point of HSE06": dict(
            cell=[[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]], positions=[[0, 0, 0], [0.26, 0.25, 0.24]],
            kinds=[0, 0], pseudos=[si], cutoff=10.0, kpoints=[[0.25, 0.125, 0.0]], weights=[1.0], functional="hse",
        ),
        # an excited field that swings, each process taking the same part of
        # the new exchange
        "formaldehyde excited of HSE06": dict(
            cell=np.diag([11.0, 10.0, 9.5]), positions=np.array([[5.5, 5.0, 4.0], [5.5, 5.0, 6.28], [5.5, 6.78, 2.89], [5.5, 3.22, 2.89]]) / [11.0, 10.0, 9.5],
            kinds=[0, 1, 2, 2], pseudos=[c, o, hydrogen], cutoff=20.0, density_cutoff=160.0, gamma=True, functional="hse",
            smearing="fixed", total_magnetization=0.0, excitation={("down", 0): -1.0, ("down", 1): 1.0}, stress=False,
            energy_tolerance=1e-9, density_tolerance=1e-10,
        ),
        "oxygen at Gamma of HSE06 with spin": dict(
            cell=np.diag([8.5, 8.0, 8.5]), positions=[[0.3, 0.5, 0.5], [0.3 + 2.28 / 8.5, 0.52, 0.49]], kinds=[0, 0],
            pseudos=[o], cutoff=25.0, gamma=True, functional="hse", smearing="gaussian", sigma=0.005,
            magmoms=[1.0, 1.0], stress=False,
            # the rounding of the exchange holds the residual at some 1e-14
            energy_tolerance=1e-10, density_tolerance=1e-11,
        ),
        "triplet CH2 of noncollinear spin, tilted, at one k-point": dict(
            cell=box, positions=ch2, kinds=[0, 1, 1], pseudos=[c, hydrogen], cutoff=20.0, kpoints=[[0.25, 0.0, 0.0]],
            weights=[1.0], smearing="gaussian", sigma=0.002, magmoms=[[1.2, 0.0, 1.6], [0, 0, 0], [0, 0, 0]],
            energy_tolerance=1e-11, density_tolerance=1e-12,
        ),
        "gold with spin-orbit coupling at one k-point": dict(
            cell=gold, positions=[[0.0, 0.0, 0.0], [0.01, -0.02, 0.51]], kinds=[0, 0], pseudos=[au], cutoff=15.0,
            kpoints=[[0.25, 0.25, 0.25]], weights=[1.0], smearing="gaussian", sigma=0.01, spin_orbit=True,
        ),
        # DFT+U with an overlap: the projectors S phi of the rows of each process
        "copper of PAW with U at one k-point": dict(
            cell=pair, positions=pair_sites, kinds=[0, 0], pseudos=[cu], cutoff=15.0, density_cutoff=90.0,
            kpoints=[[0.25, 0.125, 0.0]], weights=[1.0], smearing="gaussian", sigma=0.01,
            hubbard={0: ("3D", 4.0 / 27.211386245988)},
        ),
        "copper of PAW with U at Gamma": dict(
            cell=pair, positions=pair_sites, kinds=[0, 0], pseudos=[cu], cutoff=15.0, density_cutoff=90.0,
            gamma=True, smearing="gaussian", sigma=0.01, hubbard={0: ("3D", 4.0 / 27.211386245988)},
        ),
        "iron at one k-point": dict(
            cell=[[-b, b, b], [b, -b, b], [b, b, -b]], positions=[[0, 0, 0]], kinds=[0], pseudos=[fe],
            cutoff=15.0, density_cutoff=120.0, kpoints=[[0.25, 0.125, 0.0]], weights=[1.0], smearing="gaussian",
            sigma=0.02, magmoms=[2.5],
        ),
        "iron of a charged cell at one k-point": dict(
            cell=[[-b, b, b], [b, -b, b], [b, b, -b]], positions=[[0, 0, 0]], kinds=[0], pseudos=[fe],
            cutoff=15.0, density_cutoff=120.0, kpoints=[[0.25, 0.125, 0.0]], weights=[1.0], smearing="gaussian",
            sigma=0.02, magmoms=[2.5], charge=-0.4,
        ),
        "iron at one k-point at a fixed total moment": dict(
            cell=[[-b, b, b], [b, -b, b], [b, b, -b]], positions=[[0, 0, 0]], kinds=[0], pseudos=[fe],
            cutoff=15.0, density_cutoff=120.0, kpoints=[[0.25, 0.125, 0.0]], weights=[1.0], smearing="gaussian",
            sigma=0.02, magmoms=[2.5], total_magnetization=2.0,
        ),
        # an excited state: the overlaps with the orbitals followed, the hole
        # below the level of the other molecule, real bands and complex ones
        "two hydrogen molecules, one excited": dict(
            excited, gamma=True,
        ),
        "two hydrogen molecules, one excited, of complex bands": dict(
            excited, gamma=False,
        ),
        "carbon monoxide of PAW, excited": dict(
            cell=np.diag([8.5, 8.5, 9.5]), positions=[[0.5, 0.49, 0.38], [0.51, 0.5, 0.61]], kinds=[0, 1],
            pseudos=[read_upf(espresso.pseudo("sssp/C.pbe-n-kjpaw_psl.1.0.0.UPF")),
                     read_upf(espresso.pseudo("sssp/O.pbe-n-kjpaw_psl.0.1.UPF"))],
            cutoff=20.0, density_cutoff=160.0, smearing="fixed", total_magnetization=0.0,
            excitation={("down", 0): -0.15, ("down", 1): 0.15},  # its partner near: a level turned
        ),
    }  # fmt: skip


def parts():
    """Cases of a band group whose Rayleigh-Ritz goes beyond the 64 rows that
    MDAPY solves on the host, so that each process makes a part of its
    eigenvectors: silicon with 40 bands at Gamma and at a k-point, in double
    precision from the start (the steps in single precision, which GPUs of
    little double precision take first, have no band group)."""
    every = groups()
    return {
        f"{name} of 40 bands": dict(every[name], bands=40, precision="double")
        for name in ("silicon at Gamma", "silicon at a k-point")
    }


def chosen(which):
    """The cases of a way to run."""
    if which == "groups-parts":
        return parts()
    return groups() if which.startswith("groups") else cases()


def run(case, comm=None):
    c = dict(case)
    then, state = c.pop("then", None), None
    cell, positions = (
        np.array(c.pop("cell"), dtype=float),
        np.array(c.pop("positions"), dtype=float),
    )
    arguments = (c.pop("kinds"), c.pop("pseudos"), c.pop("cutoff"))
    # the tolerances of the case, if it has its own
    options = {
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-14,
        "symmetry": False,
        "comm": comm,
        **c,
    }
    if then is not None:  # the second run from the bands of the first
        state = gpu.module().State()
        scf.run(cell, positions, *arguments, state=state, **options)
        positions = np.array(then, dtype=float)
    r = scf.run(cell, positions, *arguments, state=state, **options)
    assert r["converged"]
    keys = (
        "energy",
        "forces",
        "strain_derivative",
        "eigenvalues",
        "magnetization",
        "iterations",
        "occupations",
        "spin_fermi_levels",
        "followed_bands",
        "followed_overlaps",
    )
    if "dielectric" in r:
        keys += ("dielectric", "born_charges")
    return {k: np.asarray(r[k]).tolist() for k in keys if k in r}


def electronic(comm=None):
    """The electronic structure of silicon carbide through the calculator:
    the dielectric response, energies, a band structure, densities of states
    with and without projections, the populations, unfolded bands, the
    phonons by perturbation theory, the populations of the bonds, and the exact
    exchange and the correlation of the random-phase approximation."""
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    cell = 0.5 * 4.36 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    system = mdapy.System(np.array([[0.0, 0.0, 0.0], [0.26, 0.23, 0.255]]) @ cell,
                          mdapy.Box(cell), elements=["Si", "C"])  # fmt: skip
    files = {"Si": espresso.pseudo("Si_std.upf"), "C": espresso.pseudo("C_std.upf")}
    dft = DFT(12 * 27.211386245988, kpoints=(2, 2, 2), smearing="fixed",
              pseudopotentials=files, tolerance=1e-9, comm=comm)  # fmt: skip
    structure = electronic_structure(system, dft)
    response = structure.dielectric(2)
    k = [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0.1, 0.2, 0.3], [0.25, 0, 0.5]]
    path = [[("G", [0, 0, 0]), ("X", [0.5, 0, 0.5])]]
    dos = structure.dos(3, sigma=0.2)
    projected = structure.projected_dos(2, sigma=0.2)
    unfolded = structure.unfold(system, path, points=5)
    correlated = structure.rpa(2, exchange_mesh=2, frequencies=4)
    with warnings.catch_warnings():  # the mesh is small
        warnings.simplefilter("ignore", UserWarning)
        loss = structure.energy_loss(
            [[0.8, 0.0, 0.0], [0.3, 0.2, 0.1]], [5.0, 20.0], mesh=2
        )
        # on the mesh, beyond it, and Γ alone, whose bands are real
        lone = [
            structure.gw([[0, 0, 0], [0.5, 0, 0]]),
            structure.gw([[0.3, 0.1, 0]], bands=[3, 4]),
            structure.gw([0, 0, 0], bands=[3, 4], mesh=1),
        ]
    # the bands of HSE06, in the exchange of those that all processes hold
    hse = DFT(8 * 27.211386245988, kpoints=(2, 1, 1), smearing="fixed", functional="hse",
              pseudopotentials=files, tolerance=1e-9, comm=comm)  # fmt: skip
    return {
        "hybrid": electronic_structure(system, hse).energies(k, bands=6).tolist(),
        "dielectric": response.epsilon.tolist(),
        "born_charges": response.born_charges.tolist(),
        "density": float(np.abs(structure.density().values).sum()),
        "energies": structure.energies(k).tolist(),
        "bands": structure.band_structure(path, points=7).energies.tolist(),
        "dos": dos.dos.tolist(),
        "projected": projected.projected.tolist(),
        "populations": structure.populations().populations.tolist(),
        "unfolded": unfolded.weights.tolist(),
        "phonons": structure.phonons(2).force_constants.tolist(),
        "cohp": structure.cohp(2.0, 3, sigma=0.2).cohp.tolist(),
        "rpa": [correlated.exchange, *correlated.correlations.tolist()],
        "energy_loss": loss.loss.tolist(),
        "gw": np.concatenate(
            [
                x.ravel()
                for one in lone
                for x in (one.energies, one.exchange, one.errors)
            ]
        ).tolist(),
    }


def grown(comm=None):
    """Iron and aluminium whose first count of bands is too small, for its
    moment (from the start again) and for its smearing (from the density of
    the field before): what every process ends with."""
    import mdapy
    from mdapy.calculators import DFT

    b, a = 2.87, 4.04
    iron = mdapy.System(b * np.array([[0, 0, 0], [0.5, 0.5, 0.5], [1, 0, 0], [1.5, 0.5, 0.5]]),
                        mdapy.Box(b * np.diag([2.0, 1.0, 1.0])), elements=["Fe"] * 4)  # fmt: skip
    aluminium = mdapy.System(np.zeros((1, 3)), mdapy.Box(0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])),
                             elements=["Al"])  # fmt: skip
    files = {"Fe": espresso.pseudo("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"),
             "Al": espresso.pseudo("Al_std.upf")}  # fmt: skip
    default, out = scf.bands_by_default, {}
    for name, system, count, options in (
        ("Fe", iron, 39, dict(kpoints=(1, 2, 2), sigma=0.3, magmoms={"Fe": 3.0}, max_iterations=300)),
        ("Al", aluminium, 4, dict(kpoints=(3, 3, 3), smearing="fermi-dirac", sigma=1.0)),
    ):  # fmt: skip
        scf.bands_by_default = lambda *a, count=count: count
        try:
            dft = DFT(20 * 27.211386245988, pseudopotentials={name: files[name]},
                      tolerance=1e-9, comm=comm, **options)  # fmt: skip
            energy = dft.compute(system).energy
        finally:
            scf.bands_by_default = default
        mine = [dft.last["bands"], energy, dft.last["electrons_above"]]
        out[name] = [mine] if comm is None else comm.allgather(mine)
    return out


if __name__ == "__main__":  # under mpirun: the results of rank 0
    from mpi4py import MPI

    if sys.argv[2] == "electronic":
        out = electronic(MPI.COMM_WORLD)
        if MPI.COMM_WORLD.Get_rank() == 0:
            Path(sys.argv[1]).write_text(json.dumps(out))
        sys.exit(0)
    if sys.argv[2] == "grown":
        out = grown(MPI.COMM_WORLD)
        if MPI.COMM_WORLD.Get_rank() == 0:
            Path(sys.argv[1]).write_text(json.dumps(out))
        sys.exit(0)
    if sys.argv[2] == "groups-host":
        scf._GROUP_TRANSPORT = "host"
    elif sys.argv[2] == "groups-nccl":  # a GPU for each process
        scf._GROUP_TRANSPORT = "nccl"
        _gpu = gpu.module()
        _gpu.set_device(MPI.COMM_WORLD.Get_rank() % _gpu.device_count())
    elif sys.argv[2] == "groups":
        scf._GROUP_TRANSPORT = "device"
    elif sys.argv[2] == "groups-scatter":  # every sum in two passes
        scf._GROUP_TRANSPORT = "device"
        gpu.module().set_group_scatter(0)
    elif sys.argv[2] == "groups-parts":  # every Rayleigh-Ritz in parts
        scf._GROUP_TRANSPORT = "device"
        gpu.module().set_eigh_parts(0)
    every = chosen(sys.argv[2])
    out = {name: run(case, MPI.COMM_WORLD) for name, case in every.items()}
    out["parts made"] = gpu.module().eigh_parts_made()
    if MPI.COMM_WORLD.Get_rank() == 0:
        Path(sys.argv[1]).write_text(json.dumps(out))
    sys.exit(0)


_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)


@pytest.mark.parametrize(
    ("ranks", "which"),
    [
        (2, "pools"),
        (3, "pools"),
        (2, "groups"),
        (3, "groups"),
        (4, "groups"),
        (3, "groups-scatter"),
        (3, "groups-parts"),
        (3, "groups-host"),
        (2, "groups-nccl"),
        (4, "groups-nccl"),
    ],
)
def test_pools_agree_with_one_process(tmp_path, ranks, which):
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("no mpirun")
    pytest.importorskip("mpi4py")
    if which == "groups-nccl" and (
        _dft.device_count() < ranks or not _dft.nccl_available()
    ):
        pytest.skip(
            f"NCCL takes {ranks} GPUs and the library (pip install nvidia-nccl-cu12)"
        )
    # skips without the pseudopotentials
    every = chosen(which)
    out = tmp_path / "pools.json"
    tests = str(Path(__file__).resolve().parents[1])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, [tests, os.environ.get("PYTHONPATH")])
        ),
    }
    subprocess.run([mpirun, "-np", str(ranks), "--oversubscribe", sys.executable, __file__, str(out), which],
                   env=env, check=True, timeout=1800)  # fmt: skip
    pooled = json.loads(out.read_text())
    assert (pooled["parts made"] > 0) == (which == "groups-parts")
    for name, case in every.items():
        one, many = run(case), pooled[name]
        assert many["energy"] == pytest.approx(one["energy"], abs=1e-10), name
        # the field of HSE06 of a band group, its exchange made again every
        # step from bands whose sums run in another order, stops within its
        # tolerance some steps from where one process stops: the energy,
        # variational, as close, what is first order in the bands to 1e-5
        # (silicon at Gamma on four GPUs by NCCL: forces 1.6e-7 apart, 2.3e-9
        # at a density tolerance of 1e-17)
        group = which.startswith("groups")
        loose = 1000.0 if group and "HSE06" in name else 1.0
        # the bands that hold electrons, the forces and the stress, of first
        # order in the field: those of a band group, whose sums run in
        # another order, the levels and the forces to 1e-8, the strain
        # derivative, of the energy of the whole cell, to 1e-6 (copper of PAW
        # with U on three: levels 4.3e-9, forces 4.2e-9 of 8.1e-3, strain
        # derivative 2.7e-7 of 0.43; 3.4e-10, 3.1e-10 and 3.1e-8 at a density
        # tolerance of 1e-17); empty bands the solver takes to a residual of
        # 1e-2 alone, their eigenvalues to some 1e-4
        first = 1e-8 if group else 1e-9
        held = np.asarray(one["occupations"]) > 1e-3
        mine, theirs = np.asarray(many["eigenvalues"]), np.asarray(one["eigenvalues"])
        np.testing.assert_allclose(mine[held], theirs[held], rtol=0,
                                   atol=loose * first, err_msg=f"{name} eigenvalues")  # fmt: skip
        np.testing.assert_allclose(mine[~held], theirs[~held], rtol=0, atol=1e-3, err_msg=f"{name} empty bands")  # fmt: skip
        for key, tolerance in [
            ("forces", loose * first),
            ("strain_derivative", 1e-6 if group else 1e-9),
            ("dielectric", loose * 1e-9),
            ("born_charges", loose * 1e-9),
        ]:
            if key not in one:
                continue
            np.testing.assert_allclose(
                many[key], one[key], rtol=0, atol=tolerance, err_msg=f"{name} {key}"
            )
        assert many["magnetization"] == pytest.approx(
            one["magnetization"], abs=loose * 1e-9
        ), name
        # of a fixed total moment the Fermi level of each spin
        assert ("spin_fermi_levels" in one) == ("total_magnetization" in case), name
        if "spin_fermi_levels" in one:
            np.testing.assert_allclose(many["spin_fermi_levels"], one["spin_fermi_levels"],
                                       rtol=0, atol=first, err_msg=f"{name} Fermi levels")  # fmt: skip
        assert ("followed_bands" in one) == ("excitation" in case), name
        if "followed_bands" in one:
            assert many["followed_bands"] == one["followed_bands"], name
            np.testing.assert_allclose(many["followed_overlaps"], one["followed_overlaps"],
                                       rtol=0, atol=1e-6, err_msg=f"{name} overlaps")  # fmt: skip


def test_the_electronic_structure(tmp_path):
    """ElectronicStructure with a DFT of three processes against one: the
    dielectric response over three pools of the eight wave vectors of its
    mesh; the bands at other wave vectors, energies, a band structure,
    densities of states, projections, populations and unfolding, each
    process a block of them (of five wave vectors, 1, 2 and 2); the phonons
    by perturbation theory, each process the wave vectors of its turn."""
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("no mpirun")
    pytest.importorskip("mpi4py")
    out = tmp_path / "electronic.json"
    tests = str(Path(__file__).resolve().parents[1])
    env = {**os.environ,
           "PYTHONPATH": os.pathsep.join(filter(None, [tests, os.environ.get("PYTHONPATH")]))}  # fmt: skip
    subprocess.run([mpirun, "-np", "3", "--oversubscribe", sys.executable, __file__, str(out), "electronic"],
                   env=env, check=True, timeout=1800)  # fmt: skip
    many, one = json.loads(out.read_text()), electronic()
    assert many.keys() == one.keys()
    for key in one:
        # the states themselves, solved in other passes from other starts, to
        # the tolerance of the bands: their projections to 1e-7
        loose = key in (
            "projected",
            "populations",
            "unfolded",
            "phonons",
            "hybrid",
            "rpa",
            "energy_loss",
            "gw",
        )
        np.testing.assert_allclose(many[key], one[key], rtol=0, atol=1e-7 if loose else 1e-9, err_msg=key)  # fmt: skip


def test_the_processes_take_as_many_more_bands(tmp_path):
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("no mpirun")
    pytest.importorskip("mpi4py")
    out = tmp_path / "grown.json"
    tests = str(Path(__file__).resolve().parents[1])
    env = {**os.environ,
           "PYTHONPATH": os.pathsep.join(filter(None, [tests, os.environ.get("PYTHONPATH")]))}  # fmt: skip
    subprocess.run([mpirun, "-np", "3", "--oversubscribe", sys.executable, __file__, str(out), "grown"],
                   env=env, check=True, timeout=1800)  # fmt: skip
    many, one = json.loads(out.read_text()), grown()
    for name, first in (("Fe", 39), ("Al", 4)):
        bands, energy, above = one[name][0]
        assert bands > first and len(many[name]) == 3, name
        for found in many[name]:
            assert found[0] == bands, name
            assert found[1] == pytest.approx(energy, abs=1e-7), name
            assert found[2] == pytest.approx(above, abs=1e-6), name


class Partner:
    """Process 0 of two, the other answering as this one does: what this one
    gathers twice over, what it sums twice, and the failure it is given."""

    def __init__(self, failure=None):
        self.failure = failure

    def Get_size(self):  # noqa: N802
        return 2

    def Get_rank(self):  # noqa: N802
        return 0

    def Allreduce(self, *args):  # noqa: N802
        raise AssertionError("not called by the bands")

    def Dup(self):  # noqa: N802
        return self

    def Free(self):  # noqa: N802
        pass

    def Iallreduce(self, mine, total):  # noqa: N802
        total[...] = mine
        return self

    def Wait(self):  # noqa: N802
        pass

    def allgather(self, x):
        return [x, self.failure] if x is None or isinstance(x, str) else [x, x]

    def allreduce(self, x):
        return 2 * x


def test_the_blocks_of_two_processes():
    """The bands at other k-points of process 0 of two: the first half of
    the k-points its block, the eigenvalues of the processes in their order,
    what its passes fill summed over them, and the failure of the other
    failing it too."""
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.errors import CalculationFailed

    cell = 0.5 * 4.36 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    system = mdapy.System(np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell,
                          mdapy.Box(cell), elements=["Si", "C"])  # fmt: skip
    options = dict(kpoints=(2, 2, 2), smearing="fixed", gpu=0,
                   pseudopotentials={"Si": espresso.pseudo("Si_std.upf"), "C": espresso.pseudo("C_std.upf")})  # fmt: skip
    alone = DFT(12 * 27.211386245988, **options)
    ground = alone._fixed_density(system)
    k = np.array([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0.1, 0.2, 0.3]])
    whole = alone._bands(ground, k)
    firsts, filled = [], np.zeros(len(k))

    def on_pass(first, state):
        firsts.append(first)
        filled[first] = 1.0

    half = DFT(12 * 27.211386245988, comm=Partner(), **options)
    e = half._bands(ground, k, on_pass=on_pass, shared=(filled,))
    assert firsts == [0] and filled.tolist() == [2.0, 0.0, 0.0, 0.0]
    np.testing.assert_allclose(e[:, :2], whole[:, :2], atol=1e-8)
    np.testing.assert_array_equal(
        e[:, 2:], e[:, :2]
    )  # the other's block, as this one's
    failing = DFT(
        12 * 27.211386245988,
        comm=Partner("4 bands did not converge at the k-points 2 to 3"),
        **options,
    )
    with pytest.raises(CalculationFailed, match="k-points 2 to 3"):
        failing._bands(ground, k)


def test_the_phonons_of_two_processes(monkeypatch):
    """Phonons by perturbation theory of process 0 of two: the wave vectors
    of its turn alone, and the failure of the other failing it too, with the
    kind of its error, as its own failure does once the other has heard of
    it."""
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.errors import CalculationFailed, InvalidParameter
    from mdapy.properties.electronic import electronic_structure

    cell = 0.5 * 5.43 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    system = mdapy.System(np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell,
                          mdapy.Box(cell), elements=["Si", "Si"])  # fmt: skip
    options = dict(kpoints=(2, 2, 2), smearing="fixed", gpu=0,
                   pseudopotentials={"Si": espresso.pseudo("Si_std.upf")})  # fmt: skip
    dft = DFT(10 * 27.211386245988, **options)
    structure = electronic_structure(system, dft)
    whole = structure.phonons(1, symmetry=False).force_constants
    # one wave vector, the turn of this process; the other sends the same
    dft.comm = Partner()
    np.testing.assert_allclose(structure.phonons(1, symmetry=False).force_constants, whole, atol=1e-9)  # fmt: skip
    for kind in (CalculationFailed, InvalidParameter):
        dft.comm = Partner(f"{kind.__name__}: of the other")
        with pytest.raises(kind, match="of the other"):
            structure.phonons(1, symmetry=False)

    def failing(*args, **kwargs):
        raise CalculationFailed("of this one")

    dft.comm = Partner()
    monkeypatch.setattr(dft, "_dynamical", failing)
    with pytest.raises(CalculationFailed, match="of this one"):
        structure.phonons(1, symmetry=False)
