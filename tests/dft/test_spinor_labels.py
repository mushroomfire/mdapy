# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Hirshfeld's and Bader's charges and moments of spinors, and computations
started from the ground state of spinors, on the GPU. Without spin-orbit
coupling moments tilted together are the collinear field turned: the charges
are those of the collinear field and the moments its moments along the
direction, to the convergence of the fields. A field of spinors saved and
started from again reaches its energy in fewer steps, of noncollinear iron
and of gold with spin-orbit coupling without magnetization (whose density
keeps its four functions)."""

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import ground

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

HARTREE = 27.211386245988
THETA, PHI = np.radians(40.0), np.radians(30.0)
AXIS = np.array(
    [np.sin(THETA) * np.cos(PHI), np.sin(THETA) * np.sin(PHI), np.cos(THETA)]
)


def iron():
    """Two atoms of bcc iron, one off its site."""
    a = 2.83
    return mdapy.System(np.array([[0.0, 0.0, 0.0], [1.47, 1.39, 1.44]]), mdapy.Box(a),
                        elements=["Fe", "Fe"])  # fmt: skip


def options(**more):
    return dict(kpoints=(3, 3, 3), smearing="gaussian", sigma=0.02 * HARTREE, functional="lda_pw",
                tolerance=1e-10, mixing=0.3, symmetry=False,
                pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")}, **more)  # fmt: skip


def test_tilted_iron_has_the_charges_and_moments_of_the_collinear_turned():
    gpu.device()
    labels = dict(hirshfeld=True, bader=True)
    collinear = DFT(20 * HARTREE, **options(magmoms={"Fe": 2.5}, **labels))
    tilted = DFT(20 * HARTREE, **options(magmoms={"Fe": tuple(2.5 * AXIS)}, **labels))
    a, b = collinear.compute(iron()), tilted.compute(iron())
    print(f"\nHirshfeld moments {collinear.last['hirshfeld_moments'].round(5).tolist()}, Bader "
          f"{collinear.last['bader_moments'].round(5).tolist()}")  # fmt: skip
    assert b.energy == pytest.approx(a.energy, abs=1e-7)
    for name in ("hirshfeld", "bader"):
        np.testing.assert_allclose(tilted.last[f"{name}_charges"], collinear.last[f"{name}_charges"],
                                   atol=1e-6)  # fmt: skip
        moments = tilted.last[f"{name}_moments"]
        assert moments.shape == (2, 3)
        np.testing.assert_allclose(
            moments, collinear.last[f"{name}_moments"][:, None] * AXIS, atol=1e-5
        )
        # the columns of the result
        np.testing.assert_allclose(b.per_atom[f"{name}_moment"], moments)
    np.testing.assert_allclose(
        tilted.last["bader_volumes"], collinear.last["bader_volumes"], atol=1e-6
    )


def test_gold_without_magnetism_has_no_moments():
    gpu.device()
    a = 4.08 / 2
    gold = mdapy.System(np.zeros((1, 3)), mdapy.Box(np.array([[0, a, a], [a, 0, a], [a, a, 0]])),
                        elements=["Au"])  # fmt: skip
    dft = DFT(15 * HARTREE, kpoints=(3, 3, 3), smearing="gaussian", sigma=0.27, spin_orbit=True,
              pseudopotentials={"Au": espresso.pseudo("pd-fr/Au-sp_r.upf")}, hirshfeld=True,
              bader=True)  # fmt: skip
    result = dft.compute(gold)
    assert "hirshfeld_moments" not in dft.last and "bader_moments" not in dft.last
    # one atom: its charge is zero
    assert (
        abs(dft.last["hirshfeld_charges"][0]) < 1e-6
        and abs(dft.last["bader_charges"][0]) < 1e-4
    )
    assert "hirshfeld_moment" not in result.per_atom


@pytest.mark.parametrize("case", ["noncollinear iron", "gold with spin-orbit"])
def test_a_computation_of_spinors_started_from_its_ground_state(case, tmp_path):
    gpu.device()
    if case == "noncollinear iron":
        system, settings = iron(), options(magmoms={"Fe": tuple(2.5 * AXIS)})
        cutoff = 20 * HARTREE
    else:
        a = 4.08 / 2
        system = mdapy.System(np.zeros((1, 3)), mdapy.Box(np.array([[0, a, a], [a, 0, a], [a, a, 0]])),
                              elements=["Au"])  # fmt: skip
        settings = dict(kpoints=(3, 3, 3), smearing="gaussian", sigma=0.27, spin_orbit=True,
                        tolerance=1e-10, pseudopotentials={"Au": espresso.pseudo("pd-fr/Au-sp_r.upf")})  # fmt: skip
        cutoff = 15 * HARTREE
    cold = DFT(cutoff, **settings)
    first = cold.compute(system)
    path = tmp_path / "spinors.npz"
    cold.save(path)
    assert ground.read(path)["density"].shape[0] == 4
    warm = DFT(cutoff, start=path, **settings)
    again = warm.compute(system)
    print(f"\n{case}: {cold.last['iterations']} steps cold, {warm.last['iterations']} warm, "
          f"E {again.energy - first.energy:.1e} eV")  # fmt: skip
    assert again.energy == pytest.approx(first.energy, abs=1e-7)
    assert warm.last["iterations"] <= cold.last["iterations"] / 2


def test_the_record_names_the_gradient_correction_of_spinors():
    """Noncollinear PBE takes the multi-collinear gradient correction, with
    spin-orbit coupling and moments that start parallel the signed size of m
    about their axis; the record of each label says which, LDA nothing."""
    gpu.device()
    tilted = dict(
        options(magmoms={"Fe": tuple(2.5 * AXIS)}), kpoints=(2, 2, 2), tolerance=1e-6
    )
    dft = DFT(15 * HARTREE, **dict(tilted, functional="pbe_pw"))
    result = dft.compute(iron())
    record = result.info["dft"]
    constants = _dft.noncollinear_constants
    assert record["noncollinear_gga"] == {
        "form": "multicollinear", "below": 0.3, "above": 0.5, "pairs": constants["pairs"]
    }  # fmt: skip
    assert constants["pairs"] == 256
    # the label of spinors keeps the moments of the spheres as vectors
    assert result.attach(iron())["sphere_moment"].shape == (2, 3)
    lda = DFT(15 * HARTREE, **tilted)
    assert "noncollinear_gga" not in lda.compute(iron()).info["dft"]
    relativistic = dict(tilted, functional="pbe_pw", spin_orbit=True,
                        pseudopotentials={"Fe": espresso.pseudo("pd-fr/Fe-sp_r.upf")})  # fmt: skip
    dft = DFT(15 * HARTREE, **relativistic)
    record = dft.compute(iron()).info["dft"]
    assert record["noncollinear_gga"]["form"] == "axis"
    np.testing.assert_allclose(record["noncollinear_gga"]["axis"], AXIS, atol=1e-12)
    assert record["noncollinear_gga"]["terms"] == constants["terms"]
