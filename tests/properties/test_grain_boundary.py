# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Grain boundary energies: the twin by three routes, the search against each of its
starts, and the published energies where their potentials are at hand."""

import os
from pathlib import Path

import numpy as np
import pytest

from mdapy import units
from mdapy.build import (
    GrainBoundary,
    TwinBoundary,
    build_bicrystal,
    build_crystal,
    twin_lamellae,
)
from mdapy.calculators import EAM, Tersoff
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties import _grain_boundary
from mdapy.properties.defects import grain_boundary_energy, stacking_fault_energy
from mdapy.simulation import minimize

from calculators.eam_files import write_setfl

TWIN = GrainBoundary((1, 1, 0), 3, (1, -1, 1))
KITES = GrainBoundary((0, 0, 1), 5, (3, 1, 0))
POTENTIALS = Path(os.environ.get("LAMMPS_POTENTIALS", "no such directory"))


def relaxed(structure, element, calculator, a):
    """The cubic cell at the lattice constant of the calculator."""
    cell = minimize(
        build_crystal(structure, a, elements=element),
        calculator,
        cell="isotropic",
        max_stress=1e-7,
    ).system
    return build_crystal(structure, cell.box.matrix[0, 0], elements=element)


@pytest.fixture(scope="module")
def copper():
    calculator = EAM.zhou(["Cu"])
    return calculator, relaxed("fcc", "Cu", calculator, 3.615)


@pytest.mark.parametrize("smooth", [True, False])
def test_the_coherent_twin_by_other_routes(copper, tmp_path, smooth):
    """Sigma 3 (111) against twin_lamellae and the stacking fault: exactly with a potential
    that ends smoothly; that of Zhou steps by some 1e-6 eV/Å² at the fifth shell of fcc,
    whichever way the atoms come there."""
    calculator, unit = copper
    if smooth:
        calculator = EAM(write_setfl(tmp_path / "CuNi.eam.alloy"))
        unit = relaxed("fcc", "Cu", calculator, 3.29)
    result = grain_boundary_energy(unit, TWIN, calculator, thickness=20, max_force=1e-4)
    a = unit.box.matrix[0, 0]
    axes = [(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
    layers = build_crystal("fcc", a, elements="Cu", orientation=axes)
    twins = minimize(
        twin_lamellae(layers, 18),
        calculator,
        cell="c",
        max_force=1e-4,
        max_stress=1e-3,
    )
    bulk = calculator.compute(unit).energy / 4
    box = twins.system.box
    area = 2 * box.volume / box.matrix[2, 2]
    energy = (twins.energy - len(twins.system) * bulk) / area
    assert result.energy_ev == pytest.approx(energy, abs=1e-8 if smooth else 1e-5)
    assert result.energy == pytest.approx(
        result.energy_ev * units.EV_PER_A2_TO_J_PER_M2, rel=1e-12
    )
    volume = (box.volume - len(twins.system) * a**3 / 4) / area
    assert result.excess_volume == pytest.approx(volume, abs=1e-3)
    # an intrinsic stacking fault is two twin boundaries side by side: about twice
    slab = build_crystal("fcc", a, elements="Cu", orientation=axes, repeat=(1, 1, 6))
    fault = stacking_fault_energy(slab, calculator, [a / np.sqrt(6), 0, 0], points=2)
    assert 2 * result.energy == pytest.approx(fault.energy[1], rel=0.2)
    assert result.converged and result.fraction == 0.0


def test_the_search(copper):
    """Sigma 5 (310): the result is the least of the starts, each of which is the energy
    of its bicrystal, and does not depend on the thickness."""
    calculator, unit = copper
    result = grain_boundary_energy(unit, KITES, calculator, thickness=20)
    assert result.energy == pytest.approx(np.nanmin(result.energies), abs=1e-3)
    assert result.thickness_change == pytest.approx(
        result.energy - np.nanmin(result.energies), abs=1e-3
    )
    count = len(result.energies)
    assert result.translations.shape == (count, 2) and count > 20
    assert result.removals.shape == result.excess_volumes.shape == (count,)
    assert not result.energies.flags.writeable
    assert result.area == pytest.approx(
        unit.box.matrix[0, 0] ** 2 * np.sqrt(2.5), rel=1e-9
    )

    bulk = calculator.compute(unit).energy / 4
    k = int(np.nanargmin(result.energies))
    for thickness in (15, 25):
        start = build_bicrystal(
            unit,
            KITES,
            thickness=thickness,
            translation=result.translations[k],
            removed=int(result.removals[k]),
        )
        other = minimize(start, calculator, cell="c", max_steps=5000)
        assert other.converged
        energy = (other.energy - len(start) * bulk) / (2 * result.area)
        assert energy * units.EV_PER_A2_TO_J_PER_M2 == pytest.approx(
            result.energy, abs=2e-3
        )
    # the relaxed structure holds its energy, volume and grains
    system = result.system
    energy = calculator.compute(system).energy - len(system) * bulk
    assert energy / (2 * result.area) == pytest.approx(result.energy_ev, abs=1e-9)
    volume = system.box.volume - len(system) * unit.box.volume / 4
    assert volume / (2 * result.area) == pytest.approx(result.excess_volume, abs=1e-9)
    assert set(system["grain"]) == {0, 1}
    # built with the translation found, it relaxes to the same place
    again = minimize(
        build_bicrystal(
            unit, KITES, translation=result.translation, removed=result.removed
        ),
        calculator,
        cell="c",
        max_steps=5000,
    )
    energy = (again.energy - len(again.system) * bulk) / (2 * result.area)
    assert energy <= result.energy_ev + 1e-3


def test_a_crystal_out_of_minimize(copper):
    """The energies and virials that minimize leaves on the atoms, alike but for their
    last digits, do not tell them apart."""
    calculator, unit = copper
    cell = minimize(unit, calculator, cell="isotropic").system
    assert "atomic_virials" in cell.table.columns
    options = {"thickness": 12, "spacing": 2.0}
    one = grain_boundary_energy(unit, KITES, calculator, **options)
    other = grain_boundary_energy(cell, KITES, calculator, **options)
    assert len(other.energies) == len(one.energies) and other.removals.any()
    assert other.energy == pytest.approx(one.energy, abs=1e-6)
    built = build_bicrystal(cell, KITES)
    assert set(built.table.columns) == {"positions", "element", "grain"}


def test_the_energy_is_smooth_in_the_translation(copper):
    """The potentials of Zhou end near the fifth shell of fcc: the energy of the grains
    apart, against the translation and their distance, has no steps."""
    calculator, unit = copper
    start = build_bicrystal(unit, KITES, removed=2, thickness=20)
    upper = np.asarray(start["grain"]) == 1

    def energies(steps, direction):
        out = []
        for s in steps:
            moved = start["positions"] + np.outer(upper, s * np.array(direction))
            out.append(calculator.compute(start.with_columns(positions=moved)).energy)
        return np.array(out)

    steps = np.linspace(0.0, 1.0, 201)
    for direction in ((1.0, 0, 0), (0, 1.0, 0)):
        change = np.diff(energies(steps, direction))
        assert np.abs(np.diff(change)).max() < 0.05 * np.abs(change).max()


def test_atoms_of_a_part_of_a_plane(copper):
    calculator, unit = copper
    result = grain_boundary_energy(
        unit, KITES, calculator, repeat=(2, 1), spacing=2.0, thickness=16
    )
    one = grain_boundary_energy(unit, KITES, calculator, thickness=16)
    assert result.area == pytest.approx(2 * one.area)
    assert set(result.removals % 2) == {0, 1}
    # the search of the larger cell holds that of the smaller
    assert result.energy <= one.energy + 2e-3
    assert result.fraction in (0.0, 0.5)


def test_a_compound():
    """Ordered Ni3Al: no atoms are removed, and of the cuts only those that keep the
    composition are tried."""
    calculator = EAM.zhou(["Ni", "Al"])
    unit = build_crystal("l1_2", 3.6, elements=("Ni", "Al"))
    box = minimize(unit, calculator, cell="isotropic", max_stress=1e-6).system.box
    unit = build_crystal("l1_2", box.matrix[0, 0], elements=("Ni", "Al"))
    boundary = GrainBoundary((0, 0, 1), 5, (2, 1, 0))
    result = grain_boundary_energy(
        unit, boundary, calculator, thickness=20, spacing=1.5
    )
    assert result.converged and 0.3 < result.energy < 1.0
    assert (result.removals == 0).all() and result.removed == 0
    names = result.system.table["element"].to_list()
    assert names.count("Ni") == 3 * names.count("Al")


@pytest.mark.filterwarnings("ignore:the energy of the boundary changes")
def test_a_crystal_under_stress_is_named(copper):
    calculator, unit = copper
    a = 1.01 * unit.box.matrix[0, 0]
    stretched = build_crystal("fcc", a, elements="Cu")
    with pytest.warns(UserWarning, match="the stress of the crystal is"):
        grain_boundary_energy(stretched, TWIN, calculator, thickness=12, spacing=3.0)


def test_an_energy_that_changes_with_the_thickness(copper, monkeypatch):
    """The search in thin grains finds an energy too low: the next lowest are tried in
    thick grains, and where all differ the result says so."""
    calculator, unit = copper
    relax = _grain_boundary._Search.relaxed
    lowered = []

    def thin(self, system, force, stress):
        energy, volume, out, done = relax(self, system, force, stress)
        if system.box.matrix[2, 2] < 35:
            lowered.append(energy)
            energy -= 0.3
        return energy, volume, out, done

    monkeypatch.setattr(_grain_boundary._Search, "relaxed", thin)
    with pytest.warns(UserWarning, match="raise the thickness"):
        result = grain_boundary_energy(
            unit, TWIN, calculator, thickness=12, spacing=1.5
        )
    assert not result.converged
    assert result.thickness_change == pytest.approx(0.3, abs=0.01)
    assert result.energy == pytest.approx(min(lowered), abs=0.005)


def test_starts_that_fail(copper, monkeypatch):
    calculator, unit = copper
    relax = _grain_boundary._Search.relaxed

    def failing(limit):
        def out(self, system, force, stress):
            if system.box.matrix[2, 2] > limit:
                raise CalculationFailed("the forces are not finite")
            return relax(self, system, force, stress)

        return out

    options = {"thickness": 12, "spacing": 3.0}
    monkeypatch.setattr(_grain_boundary._Search, "relaxed", failing(0.0))
    with pytest.raises(CalculationFailed, match="no start of the search"):
        grain_boundary_energy(unit, TWIN, calculator, **options)
    monkeypatch.setattr(_grain_boundary._Search, "relaxed", failing(35.0))
    with pytest.raises(CalculationFailed, match="twice the thickness"):
        grain_boundary_energy(unit, TWIN, calculator, **options)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"spacing": 0.0}, "spacing must be positive"),
        ({"thickness": -1.0}, "thickness must be positive"),
        ({"max_force": 0.0}, "max_force must be positive"),
        (
            {"crystal": build_crystal("zincblende", 5.0, elements=("Ni", "Al"))},
            "no inversion center",
        ),
        (
            {
                "crystal": build_crystal("cscl", 2.9, elements=("Ni", "Al")),
                "boundary": GrainBoundary((0, 0, 1), 5, (1, 0, 0)),
            },
            "the composition of the grains",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:the stress of the crystal")
def test_what_is_refused(change, message):
    arguments = {
        "crystal": build_crystal("fcc", 3.52, elements="Ni"),
        "boundary": KITES,
        "thickness": 12.0,
    }
    with pytest.raises(InvalidParameter, match=message):
        grain_boundary_energy(
            **{**arguments, **change}, calculator=EAM.zhou(["Ni", "Al"])
        )


# ----- published energies -------------------------------------------------------


def test_silicon_as_published(tmp_path):
    """Sigma 5 (310) of silicon with the potential of Tersoff, Phys. Rev. B 38, 9902
    (1988): 0.63 J/m² for the zigzag structure, Lazebnykh and Mysovsky, arXiv:1308.3802,
    table I, from the start with which a search with a spacing of 0.35 Å finds it."""
    path = tmp_path / "Si.tersoff"
    path.write_text(
        "Si Si Si 3.0 1.0 1.7322 1.0039e5 16.218 -0.59826 0.78734 1.0999e-6 1.7322 "
        "471.18 2.85 0.15 2.4799 1830.8\n"
    )
    calculator = Tersoff(path)
    unit = relaxed("diamond", "Si", calculator, 5.43)
    a = unit.box.matrix[0, 0]
    start = build_bicrystal(
        unit,
        KITES,
        thickness=20,
        translation=(a / 2, a * np.sqrt(2.5) / 4),
        removed=2,
    )
    result = minimize(start, calculator, cell="c", max_force=1e-3, max_stress=2e-3)
    assert result.converged
    bulk = calculator.compute(unit).energy / len(unit)
    energy = (result.energy - len(start) * bulk) / (2 * a**2 * np.sqrt(2.5))
    assert energy * units.EV_PER_A2_TO_J_PER_M2 == pytest.approx(0.63, abs=5e-3)


@pytest.mark.skipif(
    not (POTENTIALS / "Cu_mishin1.eam.alloy").exists(),
    reason="needs LAMMPS_POTENTIALS, the folder of the potentials of LAMMPS",
)
@pytest.mark.parametrize(
    "plane, energy, volume", [((3, 1, 0), 0.9047, 0.316), ((2, 1, 0), 0.951, 0.322)]
)
def test_copper_as_published(plane, energy, volume):
    """The normal kites of sigma 5 in copper, Frolov et al., Nat. Commun. 4, 1899
    (2013), table 1, with the potential of Mishin et al. (2001)."""
    calculator = EAM(POTENTIALS / "Cu_mishin1.eam.alloy")
    unit = relaxed("fcc", "Cu", calculator, 3.615)
    boundary = GrainBoundary((0, 0, 1), 5, plane)
    result = grain_boundary_energy(unit, boundary, calculator, max_force=1e-4)
    assert result.energy == pytest.approx(energy, abs=6e-4)
    assert result.excess_volume == pytest.approx(volume, abs=3e-3)


@pytest.mark.skipif(
    not (POTENTIALS / "Zr_mm.eam.fs").exists(),
    reason="needs LAMMPS_POTENTIALS, the folder of the potentials of LAMMPS",
)
@pytest.mark.parametrize(
    "plane, energy",
    [
        ((1, 0, -1, 1), 0.150),
        ((1, 1, -2, 2), 0.209),
        ((1, 0, -1, 2), 0.264),
        ((1, 1, -2, 1), 0.144),
    ],
)
def test_the_twins_of_zirconium_as_published(plane, energy):
    """MacKain et al., arXiv:1705.02196, table I, with the potential 3 of Mendelev and
    Ackland, Philos. Mag. Lett. 87, 349 (2007)."""
    calculator = EAM(POTENTIALS / "Zr_mm.eam.fs")
    unit = minimize(
        build_crystal("hcp", 3.232, c=5.16, elements="Zr"),
        calculator,
        cell="axes",
        max_stress=1e-5,
    ).system
    result = grain_boundary_energy(
        unit, TwinBoundary(plane), calculator, thickness=20, spacing=1.0
    )
    assert result.energy == pytest.approx(energy, abs=1.5e-3)
    assert result.converged


@pytest.mark.skipif(
    not (POTENTIALS / "Mg_mm.eam.fs").exists(),
    reason="needs LAMMPS_POTENTIALS, the folder of the potentials of LAMMPS",
)
def test_twin_boundaries_that_vanish_in_thin_grains():
    """The boundaries {10-12} of magnesium move so easily that in thin grains some meet,
    and leave the perfect crystal or one thin slab, of 0.090 J/m² with grains of both 15
    and 30 Å: not the energy of a boundary."""
    calculator = EAM(POTENTIALS / "Mg_mm.eam.fs")
    unit = minimize(
        build_crystal("hcp", 3.18, c=5.18, elements="Mg"),
        calculator,
        cell="axes",
        max_stress=1e-5,
    ).system
    boundary = TwinBoundary((1, 0, -1, 2))
    with pytest.warns(UserWarning, match="raise the thickness"):
        thin = grain_boundary_energy(
            unit, boundary, calculator, thickness=15, spacing=1.4
        )
    thick = grain_boundary_energy(unit, boundary, calculator, spacing=1.4)
    assert np.nanmin(thin.energies) < 1e-3 < 0.1 < np.nanmin(thick.energies)
    assert thick.converged and not thin.converged
    assert thin.energy == pytest.approx(thick.energy, abs=2e-3)


def test_grains_swept_by_a_boundary(copper, monkeypatch):
    calculator, unit = copper
    start = build_bicrystal(unit, KITES, thickness=20)
    x, grain = start["positions"], np.asarray(start["grain"])
    whole = _grain_boundary._whole
    nearest = unit.box.matrix[0, 0] / np.sqrt(2)
    # grains that slide, over a box vector too, are whole
    shift = np.outer(grain == 1, [0.7, 40.0, 0.4])
    slid = start.with_columns(positions=start.box.wrap(x + shift)[0])
    assert whole(start, slid, nearest)
    # as a boundary turns the crystal it passes
    z = x[grain == 1, 2]
    for upto, left in ((0.3, True), (0.8, False)):
        passed = (grain == 1) & (x[:, 2] < z.min() + upto * np.ptp(z))
        shear = np.outer(passed * (x[:, 2] - z.min()), [0.0, 0.3, 0.0])
        swept = start.with_columns(positions=x + shear)
        assert whole(start, swept, nearest) is left
    monkeypatch.setattr(_grain_boundary, "_whole", lambda *_: False)
    with pytest.raises(CalculationFailed, match="two boundaries of the box met"):
        grain_boundary_energy(unit, TWIN, calculator, thickness=12, spacing=3.0)


def test_a_twin_of_magnesium():
    calculator = EAM.zhou(["Mg"])
    unit = minimize(
        build_crystal("hcp", 3.2, c=5.2, elements="Mg"),
        calculator,
        cell="axes",
        max_stress=1e-5,
    ).system
    result = grain_boundary_energy(
        unit, TwinBoundary((1, 0, -1, 2)), calculator, thickness=16, spacing=1.5
    )
    assert result.converged and 0.05 < result.energy < 0.3
    assert result.area == pytest.approx(
        unit.box.matrix[0, 0]
        * np.hypot(np.sqrt(3) * unit.box.matrix[0, 0], unit.box.matrix[2, 2])
    )
