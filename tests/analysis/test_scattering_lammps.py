# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Powder diffraction against LAMMPS compute xrd (the DIFFRACTION package),
which sums over the same wave vectors of the box with the form factors of
the International Tables, and electron diffraction against compute saed,
which takes the same vectors on the Ewald sphere with the same scattering
factors. Skipped where LAMMPS is not installed."""

import numpy as np
import pytest

import mdapy
from mdapy.analysis import ElectronDiffraction, PowderDiffraction
from mdapy.build import build_crystal, random_alloy
from mdapy.elements import SYMBOLS

lammps = pytest.importorskip("lammps")


def test_the_pattern_as_compute_xrd(tmp_path):
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
    alloy = random_alloy(crystal, {"Cu": 0.6, "Ni": 0.4}, seed=1)
    shake = np.random.default_rng(0).normal(0, 0.1, (len(alloy), 3))
    alloy = alloy.with_columns(positions=alloy["positions"] + shake)
    low, high, bins, wavelength = 20.0, 80.0, 120, 1.5406
    data = tmp_path / "in.data"
    mdapy.io.write(data, alloy, elements=["Cu", "Ni"])
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lmp.commands_string(
            f"""units metal
atom_style atomic
boundary p p p
read_data {data}
mass * 60.0
compute xrd all xrd {wavelength} Cu Ni 2Theta {low} {high} c 1 1 1 LP 1
run 0
"""
        )
        nodes = lmp.numpy.extract_compute(
            "xrd", lammps.LMP_STYLE_GLOBAL, lammps.LMP_TYPE_ARRAY
        ).copy()
    finally:
        lmp.close()
    angle, intensity = nodes[:, 0], nodes[:, 1]  # 2θ in degrees, per node
    edges = np.linspace(low, high, bins + 1)
    which = np.searchsorted(edges, angle, side="right") - 1
    inside = (which >= 0) & (which < bins)
    theirs = np.bincount(which[inside], intensity[inside], bins)
    ours = PowderDiffraction(wavelength, (low, high), bins).compute(alloy).intensity
    # the same reflections in the same bins; the intensities differ by the
    # form factors, those of the International Tables there
    np.testing.assert_array_equal(
        ours > 1e-6 * ours.max(), theirs > 1e-6 * theirs.max()
    )
    seen = theirs > 1e-3 * theirs.max()
    np.testing.assert_allclose(ours[seen], theirs[seen], rtol=3e-3)


def compute_saed(data, elements, pattern):
    """The intensities of compute saed in its order, l slowest, then k, then
    h; its dR_Ewald is half the thickness of the shell."""
    zone = " ".join(repr(float(v)) for v in pattern.zone_axis)
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lmp.commands_string(
            f"""units metal
atom_style atomic
boundary p p p
read_data {data}
mass * 60.0
compute saed all saed {pattern.wavelength!r} {" ".join(elements)} Kmax {pattern.k_max} Zone {zone} dR_Ewald {pattern.thickness / 2}
run 0
"""
        )
        return lmp.numpy.extract_compute(
            "saed", lammps.LMP_STYLE_GLOBAL, lammps.LMP_TYPE_VECTOR
        ).copy()
    finally:
        lmp.close()


def in_lammps_order(result):
    order = np.lexsort((result.hkl[:, 0], result.hkl[:, 1], result.hkl[:, 2]))
    return result.intensity[order]


@pytest.mark.parametrize(
    "zone, k_max, thickness",
    [((0, 0, 1), 1.7, 0.01), ((1, 1, 0), 2.0, 0.02), ((1, 2, 3), 1.2, 0.03)],
)
def test_the_pattern_as_compute_saed(tmp_path, zone, k_max, thickness):
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(5, 5, 4))
    alloy = random_alloy(crystal, {"Cu": 0.6, "Ni": 0.4}, seed=1)
    shake = np.random.default_rng(0).normal(0, 0.1, (len(alloy), 3))
    alloy = alloy.with_columns(positions=alloy["positions"] + shake)
    data = tmp_path / "in.data"
    mdapy.io.write(data, alloy, elements=["Cu", "Ni"])
    pattern = ElectronDiffraction(zone, k_max=k_max, thickness=thickness)
    theirs = compute_saed(data, ["Cu", "Ni"], pattern)
    ours = in_lammps_order(pattern.compute(alloy))
    assert len(ours) == len(theirs) > 400
    np.testing.assert_allclose(ours, theirs, rtol=1e-11, atol=1e-13 * theirs.max())


def test_the_factors_of_every_element_as_compute_saed(tmp_path):
    """One atom in a cubic box scatters f(s)² at every vector: the factors of
    the 98 elements up to s = 2 1/Å, those of Rb and Cs to 2e-6, as LAMMPS
    rounds b4 of Rb to 130.451 and of Cs to 136.778."""
    pattern = ElectronDiffraction((0, 0, 1), k_max=4.0, thickness=0.5)
    for z in range(1, 99):
        atom = build_crystal("sc", 3.0, elements=SYMBOLS[z])
        data = tmp_path / f"{z}.data"
        mdapy.io.write(data, atom, elements=[SYMBOLS[z]])
        theirs = compute_saed(data, [SYMBOLS[z]], pattern)
        result = pattern.compute(atom)
        assert np.linalg.norm(result.k, axis=1).max() > 3.9
        rtol = 2e-6 if SYMBOLS[z] in ("Rb", "Cs") else 1e-12
        np.testing.assert_allclose(
            in_lammps_order(result), theirs, rtol=rtol, err_msg=SYMBOLS[z]
        )
