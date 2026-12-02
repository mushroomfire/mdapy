# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Spinors in single precision on the GPU. The solver of single precision on
a Hamiltonian of spinors, with spin-orbit and without, against the
eigenvalues of its matrix in NumPy to the rounding of single precision. In
mixed precision the first steps of the field in single precision, the last
in double, reach the energy, forces, stress and magnetization of double
precision throughout: gold with spin-orbit coupling off its sites, tetragonal
iron with spin-orbit magnetized along x, and two atoms of iron with
noncollinear moments without it."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu
from dft.hamiltonians import setup, spin_orbit_reference, spinor_reference

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
THETA, PHI = np.radians(40.0), np.radians(30.0)
AXIS = np.array(
    [np.sin(THETA) * np.cos(PHI), np.sin(THETA) * np.sin(PHI), np.cos(THETA)]
)


def gold():
    a = 4.08 / BOHR
    cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    cell = np.vstack([cell[0], cell[1], 2 * cell[2]])
    return cell, np.array([[0.0, 0.0, 0.0], [0.01, -0.02, 0.51]])


def tetragonal():
    a = 2.83 / BOHR
    bcc = 0.5 * a * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
    return bcc @ np.diag([1.0, 1.0, 1.1]), np.zeros((1, 3))


def pair():
    a = 2.83 / BOHR
    return np.diag([a, a, a]), np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.51]])


@pytest.mark.parametrize("spin_orbit", [False, True])
def test_the_solver_of_single_precision_on_spinors(spin_orbit):
    gpu.device()
    k, cutoff = [0.1, 0.2, 0.3], 3.0
    # a small D, as of real projectors: the rounding of single precision on
    # the largest |H_GG| is then the floor (a large random D rounds above it)
    h, *parts = setup(
        k, cutoff=cutoff, nonlocal_=1e-3, spinor=True, spin_orbit=spin_orbit
    )
    _, matrix = (spin_orbit_reference if spin_orbit else spinor_reference)(h, *parts, k)
    count = 8
    exact = np.linalg.eigvalsh(matrix)[:count]
    rng = np.random.default_rng(3)
    guess = rng.normal(size=(count, h.rows)) + 1j * rng.normal(size=(count, h.rows))
    # the rounding of single precision on the largest |H_GG|, as the field takes it
    floor = 2.4e-7 * 2 * cutoff
    e, v, _, converged, residual = _dft.davidson(
        h, guess, tolerance=4 * floor, single=True
    )
    print(f"\nspin-orbit {spin_orbit}: {converged} converged, eigenvalues "
          f"{np.abs(e - exact).max():.1e} from NumPy's, residual {residual:.1e}")  # fmt: skip
    assert converged == count and residual < 4 * floor
    np.testing.assert_allclose(e, exact, rtol=0, atol=2 * floor)
    norms = np.linalg.norm(h.apply(v) - e[:, None] * v, axis=1)
    assert norms.max() < 6 * floor


CASES = {
    # the cell, the file, the cutoff, the options
    "gold with spin-orbit": (gold, "pd-fr/Au-sp_r.upf", 15.0, dict(spin_orbit=True, kgrid=(3, 3, 2))),
    "iron with spin-orbit along x": (tetragonal, "pd-fr/Fe-sp_r.upf", 18.0,
                                     dict(spin_orbit=True, magmoms=[[2.5, 0.0, 0.0]], kgrid=(4, 4, 4),
                                          functional="lda_pw")),
    "noncollinear iron": (pair, "Fe_std.upf", 16.0,
                          dict(magmoms=[[0.0, 0.0, 2.0], 2.0 * AXIS], kgrid=(2, 2, 2), functional="lda_pw")),
}  # fmt: skip


@pytest.mark.parametrize("case", list(CASES))
def test_mixed_precision_of_spinors(case):
    gpu.device()
    make, name, cutoff, options = CASES[case]
    cell, fractions = make()
    pp = read_upf(espresso.pseudo(name))
    args = (cell, fractions, [0] * len(fractions), [pp], cutoff)
    common = dict(smearing="gaussian", sigma=0.01, energy_tolerance=1e-11, density_tolerance=1e-13,
                  beta=0.3, max_iterations=300, stress=True, symmetry=False, **options)  # fmt: skip
    double = scf.run(*args, **common)
    mixed = scf.run(*args, precision="mixed", **common)
    assert double["converged"] and mixed["converged"]
    assert "single" not in double and 0 < sum(mixed["single"]) < len(mixed["single"])
    assert mixed["single"][-1] == 0  # the end in double precision
    print(f"\n{case}: {sum(mixed['single'])} of {len(mixed['single'])} steps single, "
          f"E {mixed['energy'] - double['energy']:.1e} Ha, forces "
          f"{np.abs(mixed['forces'] - double['forces']).max():.1e}, strain derivative "
          f"{np.abs(mixed['strain_derivative'] - double['strain_derivative']).max():.1e}, M "
          f"{np.abs(np.asarray(mixed['magnetization']) - double['magnetization']).max():.1e}")  # fmt: skip
    assert mixed["energy"] == pytest.approx(double["energy"], abs=1e-9)
    np.testing.assert_allclose(mixed["forces"], double["forces"], atol=2e-6)
    np.testing.assert_allclose(
        mixed["strain_derivative"], double["strain_derivative"], atol=2e-6
    )
    # noncollinear moments: their angles relax slowly (a soft mode), and two
    # fields stop 2e-5 apart in the magnetization where the energy agrees to
    # 1e-13
    soft = "noncollinear" in case
    np.testing.assert_allclose(
        mixed["magnetization"], double["magnetization"], atol=5e-5 if soft else 1e-6
    )
