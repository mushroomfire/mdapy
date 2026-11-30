# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Pulay stress of the plane waves: silicon at a low cutoff, its energies
at a fixed cutoff over nine volumes equal to those of pw.x 7.6 run live, whose
fit gives the pressure -dE/dV of energies at a fixed cutoff; the virial of a
fixed basis misses it by the Pulay stress, which the correction takes away;
the derivative given as a number does what its estimate does; nothing more
without the virial; the errors."""

import numpy as np
import pytest

import mdapy
from mdapy.errors import InvalidParameter

from dft import espresso, gpu

BOHR = 0.529177210903
HARTREE = 27.211386245988
GPA = 160.21766208
ENCUT = 250.0  # eV, well below what PseudoDojo's silicon wants: a large Pulay stress
SCALES = 1 + np.linspace(-0.02, 0.02, 9)
FRACTIONS = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])


def cell(scale):
    h = 5.431 / 2 * scale
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


def silicon(scale):
    c = cell(scale)
    return mdapy.System(FRACTIONS @ c, mdapy.Box(c), elements=["Si", "Si"])


def dft(**options):
    from mdapy.calculators import DFT

    return DFT(ENCUT, kpoints=(6, 6, 6), smearing="fixed", functional="pbe_pw",
               tolerance=1e-9, symmetry=False,
               pseudopotentials={"Si": espresso.pseudo("Si_std.upf")}, **options)  # fmt: skip


def test_the_correction_gives_the_pressure_of_a_fixed_cutoff():
    _dft = gpu.device()
    file = espresso.pseudo("Si_std.upf")
    kpoints, weights = _dft.monkhorst_pack([6, 6, 6], [0.0, 0.0, 0.0], True)
    ours, theirs, volumes = [], [], []
    for scale in SCALES:
        system = silicon(scale)
        ours.append(dft().compute(system, ("energy", "forces")).energy)
        qe = espresso.run(cell(scale) / BOHR, FRACTIONS, ["Si", "Si"], {"Si": file},
                          ENCUT / HARTREE, kpoints, weights, conv_thr=1e-12)  # fmt: skip
        theirs.append(qe["energy"] * HARTREE)
        volumes.append(system.box.volume)
    ours, theirs, volumes = np.array(ours), np.array(theirs), np.array(volumes)
    print(
        f"\nmax |E - E_QE| = {np.abs(ours - theirs).max():.1e} eV over {len(SCALES)} volumes"
    )
    assert np.abs(ours - theirs).max() < 1e-5
    # -dE/dV at the middle volume, of a cubic through QE's energies
    fit = np.polyfit(volumes - volumes[4], theirs, 3)
    reference = -fit[2] * GPA
    plain = dft()
    p_fixed = np.trace(
        plain.compute(silicon(1.0), ("energy", "forces", "virial")).virial
    )
    corrected = dft(basis_correction=True)
    result = corrected.compute(silicon(1.0), ("energy", "forces", "virial"))
    p_corrected = np.trace(result.virial)
    p_fixed, p_corrected = (p / (3 * volumes[4]) * GPA for p in (p_fixed, p_corrected))
    derivative = corrected.last["basis_derivative"]
    print(f"P: -dE/dV {reference:.4f}, fixed basis {p_fixed:.4f}, corrected {p_corrected:.4f} GPa; "
          f"dE/dln(encut) {derivative:.4f} eV/atom")  # fmt: skip
    # the fixed basis misses most of the pressure of a fixed cutoff, the
    # correction most of what is missed
    assert abs(p_fixed - reference) > 0.3
    assert abs(p_corrected - reference) < 0.25 * abs(p_fixed - reference)
    assert derivative < 0
    np.testing.assert_allclose(
        corrected.last["basis_correction"],
        -2 / 3 * derivative * 2 * np.eye(3),
        rtol=1e-12,
    )
    assert corrected.last["parameters"]["arguments"]["basis_correction"] is True
    # the derivative given as a number: the same virial, no more fields
    given = dft(basis_correction=derivative)
    again = given.compute(silicon(1.0), ("energy", "forces", "virial"))
    np.testing.assert_allclose(again.virial, result.virial, rtol=0, atol=1e-8)
    assert given.last["basis_derivative"] == derivative
    # without the virial nothing is added
    given.compute(silicon(1.0), ("energy", "forces"))
    assert "basis_derivative" not in given.last


@pytest.mark.parametrize("value", ["auto", float("nan"), None])
def test_errors(value):
    from mdapy.calculators import DFT

    with pytest.raises(InvalidParameter, match="basis_correction must be"):
        DFT(300.0, basis_correction=value)
