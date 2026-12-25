# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""HSE06 with PAW datasets (pslibrary 1.0.0): the pair densities augmented as
those of ultrasoft species, the exchange inside the spheres of the atoms by
the one-center Fock kernel of the all-electron less the pseudo partial waves
(bare Coulomb, valence alone, as pw.x 7.6), and the semilocal part of HSE06
in the one-center terms. Against pw.x run live on the same cell, dataset,
cutoffs and grids: silicon of two atoms, one moved, and fcc aluminium with a
smearing on 2 x 2 x 2, what HSE06 adds to PBE and the levels, and the triplet
dimer with spin; the forces and the strain derivative of silicon against
differences of the energy."""

import numpy as np
import pytest

from mdapy.calculators._dft import paw, scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu, paw_reference

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903


def fcc(a):
    h = a / 2 / BOHR
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


SILICON = (fcc(5.431), np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]]), "Si", None)
# the atom off the points of the grid, and with it the centres of inversion:
# HSE06 keeps its short-range exchange where the gradient vanishes, which
# Quantum ESPRESSO drops (test_hse.test_moved_off_the_grid)
ALUMINIUM = (fcc(4.05), np.array([[0.013, 0.027, 0.041]]), "Al", ("gaussian", 0.01))


def exact(n):
    """pw.x's q mesh of the exchange, without the extrapolation and the
    regularization of q = 0, so that both codes take pi / omega^2 there."""
    return (
        f"input_dft = 'hse', nqx1 = {n}, nqx2 = {n}, nqx3 = {n}, "
        "x_gamma_extrapolation = .false., exxdiv_treatment = 'none'"
    )


@pytest.mark.parametrize("crystal", [SILICON, ALUMINIUM], ids=["Si", "Al"])
def test_against_pw(crystal):
    cell, positions, element, smearing = crystal
    file = espresso.pseudo(f"pslibrary/{element}.pbe-n-kjpaw_psl.1.0.0.UPF")
    pp = read_upf(file)
    cutoff = 12.0
    full, weights = (
        np.asarray(x) for x in _dft.monkhorst_pack([2] * 3, [0.0] * 3, False)
    )
    symbols = [element] * len(positions)
    run = dict(conv_thr=1e-12, threads=8, extra=f", ecutrho = {16 * cutoff:.10f}")
    args = (cell, positions, symbols, {element: file}, cutoff, full, weights)
    args += smearing or ()
    qe_pbe = espresso.run(*args, **run)
    qe_hse = espresso.run(*args, **dict(run, extra=run["extra"] + ", " + exact(2)))
    options = dict(kgrid=(2, 2, 2), symmetry=False, stress=False, energy_tolerance=1e-12, density_tolerance=1e-14,
                   density_cutoff=8 * cutoff, grid=qe_hse["grid"], smooth_grid=qe_hse["smooth_grid"])  # fmt: skip
    if smearing is not None:
        options.update(smearing=smearing[0], sigma=smearing[1])
    kinds = [0] * len(positions)
    pbe = scf.run(cell, positions, kinds, [pp], cutoff, functional="pbe_pw", **options)
    hse = scf.run(cell, positions, kinds, [pp], cutoff, functional="hse", **options)
    assert (
        hse["converged"] and abs(hse["exchange_energy"] - hse["exchange_ace"]) < 1e-10
    )
    # what HSE06 adds over PBE in each, 9.3 and 4.2 hartree with the
    # short-range PBE exchange of the cores in the spheres: 5e-13 and 8e-13
    # apart
    assert hse["energy"] - pbe["energy"] == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"], abs=1e-9
    )
    # the occupied levels, of the bands both have (pw.x takes the occupied
    # ones alone for an insulator; it converges the empty ones loosely, 1e-5)
    theirs = np.asarray(qe_hse["eigenvalues"])
    width = min(np.asarray(hse["eigenvalues"]).shape[-1], theirs.shape[-1])
    mine = np.asarray(hse["eigenvalues"])[..., :width]
    occupied = np.asarray(hse["occupations"])[..., :width] > 1e-3
    np.testing.assert_allclose(mine[occupied], theirs[..., :width][occupied], atol=1e-7)


def test_silicon_dimer_with_spin_against_pw():
    """Triplet Si2 in a box at Gamma (complex bands), the one-center exchange
    of each spin from its own projections: what HSE06 adds to PBE, with the
    rounded gamma of QE's spin-polarized PBE taken out of both (on the grid
    and in the spheres), the moment and the shift of the occupied levels."""
    cell = np.diag([11.0, 9.0, 9.5])
    positions = np.array([[0.31, 0.5, 0.5], [0.3 + 4.245 / 11.0, 0.51, 0.5]])
    file = espresso.pseudo("pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    pp = read_upf(file)
    cutoff = 12.0
    run = dict(conv_thr=1e-12, magmoms=[1.0, 1.0], beta=0.3, threads=8,
               extra=f", ecutrho = {16 * cutoff:.10f}")  # fmt: skip
    args = (cell, positions, ["Si"] * 2, {"Si": file}, cutoff, [[0.0, 0.0, 0.0]], [1.0], "gaussian", 0.005)  # fmt: skip
    qe_pbe = espresso.run(*args, **run)
    qe_hse = espresso.run(*args, **dict(run, extra=run["extra"] + ", " + exact(1)))
    options = dict(kgrid=(1, 1, 1), symmetry=False, stress=False, energy_tolerance=1e-11, density_tolerance=1e-13,
                   density_cutoff=8 * cutoff, grid=qe_hse["grid"], smooth_grid=qe_hse["smooth_grid"],
                   smearing="gaussian", sigma=0.005, magmoms=[1.0, 1.0])  # fmt: skip
    pbe = scf.run(cell, positions, [0, 0], [pp], cutoff, functional="pbe_pw", **options)
    hse = scf.run(cell, positions, [0, 0], [pp], cutoff, functional="hse", **options)
    assert hse["converged"] and hse["magnetization"] == pytest.approx(2.0, abs=1e-8)

    def rounded(r):
        return espresso.rounded_gamma(
            r, cell, positions, [0, 0], [pp], 8 * cutoff
        ) + paw_reference.rounded_gamma(paw.onecenter(pp, True), r["becsum"])

    # 4.8e-9 apart; 1.8e-8 with the rounded gamma left in
    assert hse["energy"] + rounded(hse) - pbe["energy"] - rounded(pbe) == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"], abs=2e-8
    )
    # the levels of a molecule move with the mean of the potential, alike for
    # both functionals: with the exact exchange 1.2e-7 more
    # the bands that both have: their default counts differ with a moment
    width = min(np.shape(r["eigenvalues"])[-1] for r in (hse, qe_hse))

    def shift(r, q):
        ours, theirs = (np.asarray(x["eigenvalues"])[..., :width] for x in (r, q))
        return ours - theirs

    occupied = np.asarray(hse["occupations"]) > 1e-3
    assert not occupied[..., width:].any()
    occupied = occupied[..., :width]
    np.testing.assert_allclose(
        shift(hse, qe_hse)[occupied], shift(pbe, qe_pbe)[occupied], atol=2e-6
    )


def test_silicon_derivatives_against_differences():
    """The forces, with the one-center exchange in the strengths of the
    projectors, and the strain derivative, whose part of the volume leaves the
    one-center exchange out, against central differences of the energy."""
    cell, positions, element, _ = SILICON
    pp = read_upf(espresso.pseudo(f"pslibrary/{element}.pbe-n-kjpaw_psl.1.0.0.UPF"))
    cutoff = 12.0
    options = dict(kgrid=(2, 2, 2), symmetry=False, energy_tolerance=1e-12, density_tolerance=1e-14,
                   density_cutoff=8 * cutoff, functional="hse")  # fmt: skip
    r = scf.run(cell, positions, [0, 0], [pp], cutoff, stress=True, **options)
    assert r["converged"]
    fixed = dict(options, grid=r["grid"], smooth_grid=r["smooth_grid"], stress=False)
    # the forces with their sum (see test_hse_ultrasoft): 5.1e-8 and 2.5e-8
    raw = np.asarray(r["forces"]) + np.asarray(r["net_force"])
    step, inverse = 1e-3, np.linalg.inv(cell)
    for atom, d in [(1, 2), (0, 1)]:
        energies = []
        for sign in (1, -1):
            moved = positions.copy()
            moved[atom] += sign * step * inverse[d]
            energies.append(
                scf.run(cell, moved, [0, 0], [pp], cutoff, **fixed)["energy"]
            )
        assert raw[atom, d] == pytest.approx(
            -(energies[0] - energies[1]) / (2 * step), abs=5e-7
        )
    # five points of a strain at fixed Miller indices: 2.3e-7 and 1.8e-7, as
    # PBE of these PAW datasets (1.8e-7 along xy)
    step = 5e-4
    for a, b in [(0, 0), (0, 1)]:
        e = np.zeros((3, 3))
        e[a, b] += 0.5 * step
        e[b, a] += 0.5 * step
        p1, m1, p2, m2 = (
            scf.run(cell @ (np.eye(3) + s * e), positions, [0, 0], [pp], cutoff, basis_cell=cell,
                    **fixed)["energy"]
            for s in (1, -1, 2, -2)
        )  # fmt: skip
        fd = (8 * (p1 - m1) - (p2 - m2)) / (12 * step)
        assert r["strain_derivative"][a][b] == pytest.approx(fd, abs=5e-7)
