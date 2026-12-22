# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Grain boundary energies against LAMMPS, from the same start with the same
potential. Skipped where LAMMPS is not installed."""

import os
from pathlib import Path

import pytest

import mdapy
from mdapy.build import GrainBoundary, TwinBoundary, build_bicrystal, build_crystal
from mdapy.calculators import EAM, Tersoff
from mdapy.properties.defects import grain_boundary_energy
from mdapy.simulation import minimize

from calculators.eam_files import write_setfl

lammps = pytest.importorskip("lammps")
POTENTIALS = Path(os.environ.get("LAMMPS_POTENTIALS", "no such directory"))

# Tersoff, Phys. Rev. B 38, 9902 (1988), for silicon, as LAMMPS reads it
SILICON = """Si Si Si 3.0 1.0 1.7322 1.0039e5 16.218 -0.59826 0.78734 1.0999e-6 1.7322
471.18 2.85 0.15 2.4799 1830.8
"""


def in_lammps(tmp_path, system, pair, element):
    """The energy and the box that LAMMPS relaxes the system to, with the third box
    vector free."""
    data = tmp_path / "in.data"
    mdapy.io.write(data, system)
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lmp.commands_string(
            f"""
units metal
atom_style atomic
box tilt large
read_data {data}
{pair} {element}
fix relax all box/relax z 0.0 xz 0.0 yz 0.0 vmax 0.002 nreset 100
min_style cg
min_modify norm max
"""
        )
        for _ in range(8):
            lmp.command("minimize 0.0 1.0e-8 100000 1000000")
        lo, hi, *_ = lmp.extract_box()
        return lmp.get_thermo("pe"), hi[2] - lo[2]
    finally:
        lmp.close()


def compare(tmp_path, unit, calculator, pair, boundary, **options):
    """The energies in J/m² and the excess volumes in Å of a start, relaxed by both."""
    element = unit.table["element"][0]
    start = build_bicrystal(unit, boundary, thickness=20, **options)
    ours = minimize(
        start,
        calculator,
        cell="c",
        max_force=1e-7,
        max_stress=1e-6,
        max_steps=100000,
    )
    assert ours.converged
    energy, height = in_lammps(tmp_path, start, pair, element)
    bulk = calculator.compute(unit).energy / len(unit)
    volume = unit.box.volume / len(unit)
    height_of = ours.system.box.matrix[2, 2]
    area = 2 * start.box.volume / start.box.matrix[2, 2]
    n = len(start)
    j = mdapy.units.EV_PER_A2_TO_J_PER_M2
    return (
        ((ours.energy - n * bulk) / area * j, (energy - n * bulk) / area * j),
        (
            (height_of * area / 2 - n * volume) / area,
            (height * area / 2 - n * volume) / area,
        ),
    )


@pytest.mark.parametrize(
    "axis, sigma, plane, removed",
    [
        ((0, 0, 1), 5, (3, 1, 0), 2),
        ((0, 0, 1), 5, (2, 1, 0), 1),
        ((1, 1, 0), 11, (1, -1, 3), 0),
        ((0, 0, 1), 5, (0, 0, 1), 0),
    ],
)
def test_copper_as_lammps(tmp_path, axis, sigma, plane, removed):
    path = write_setfl(tmp_path / "CuNi.eam.alloy")
    calculator = EAM(path)
    box = minimize(
        build_crystal("fcc", 3.29, elements="Cu"),
        calculator,
        cell="isotropic",
        max_stress=1e-7,
    ).system.box
    unit = build_crystal("fcc", box.matrix[0, 0], elements="Cu")
    energies, volumes = compare(
        tmp_path,
        unit,
        calculator,
        f"pair_style eam/alloy\npair_coeff * * {path}",
        GrainBoundary(axis, sigma, plane),
        removed=removed,
        translation=(0.2, 0.3),
    )
    assert energies[0] == pytest.approx(energies[1], abs=1e-6)
    assert volumes[0] == pytest.approx(volumes[1], abs=1e-5)
    assert energies[0] > 0.05


@pytest.mark.parametrize(
    "axis, sigma, plane", [((1, 1, 0), 9, (2, -2, 1)), ((0, 0, 1), 5, (3, 1, 0))]
)
def test_silicon_as_lammps(tmp_path, axis, sigma, plane):
    path = tmp_path / "Si.tersoff"
    path.write_text(SILICON)
    calculator = Tersoff(path)
    unit = build_crystal("diamond", 5.431979, elements="Si")
    energies, volumes = compare(
        tmp_path,
        unit,
        calculator,
        f"pair_style tersoff\npair_coeff * * {path}",
        GrainBoundary(axis, sigma, plane),
    )
    assert energies[0] == pytest.approx(energies[1], abs=1e-5)
    assert volumes[0] == pytest.approx(volumes[1], abs=1e-4)


@pytest.mark.parametrize(
    "plane", [(1, 0, -1, 2), (1, 1, -2, 1), (1, 0, -1, 1), (1, 1, -2, 2)]
)
def test_twins_as_lammps(tmp_path, plane):
    """With a smooth potential: that of Zhou jumps at its cutoff, where the line search of
    LAMMPS ends early."""
    path = write_setfl(tmp_path / "CuNi.eam.alloy")
    calculator = EAM(path)
    unit = minimize(
        build_crystal("hcp", 2.33, elements="Cu"),
        calculator,
        cell="axes",
        max_stress=1e-7,
        max_force=1e-8,
    ).system
    energies, volumes = compare(
        tmp_path,
        unit,
        calculator,
        f"pair_style eam/alloy\npair_coeff * * {path}",
        TwinBoundary(plane),
        translation=(0.2, 0.3),
    )
    assert energies[0] == pytest.approx(energies[1], abs=1e-6)
    assert volumes[0] == pytest.approx(volumes[1], abs=1e-5)
    assert energies[0] > 0.1


@pytest.mark.skipif(
    not (POTENTIALS / "Cu_mishin1.eam.alloy").exists(),
    reason="needs LAMMPS_POTENTIALS, the folder of the potentials of LAMMPS",
)
@pytest.mark.parametrize("plane, published", [((3, 1, 0), 0.9047), ((2, 1, 0), 0.951)])
def test_the_published_kites_as_lammps(tmp_path, plane, published):
    path = POTENTIALS / "Cu_mishin1.eam.alloy"
    calculator = EAM(path)
    box = minimize(
        build_crystal("fcc", 3.615, elements="Cu"),
        calculator,
        cell="isotropic",
        max_stress=1e-7,
    ).system.box
    unit = build_crystal("fcc", box.matrix[0, 0], elements="Cu")
    boundary = GrainBoundary((0, 0, 1), 5, plane)
    found = grain_boundary_energy(unit, boundary, calculator, thickness=20)
    energies, _ = compare(
        tmp_path,
        unit,
        calculator,
        f"pair_style eam/alloy\npair_coeff * * {path}",
        boundary,
        removed=found.removed,
        translation=found.translation,
    )
    print(plane, energies)
    assert energies[0] == pytest.approx(energies[1], abs=1e-6)
    assert energies[0] == pytest.approx(published, abs=6e-4)
