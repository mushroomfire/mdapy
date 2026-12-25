# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""HSE06 with ultrasoft pseudopotentials (pslibrary 1.0.0): the pair densities
of two bands augmented on the sphere of 4 cutoff centred on G = 0, as pw.x 7.6
(whose ecutfock is that sphere with ultrasoft species), against pw.x run live
on the same cell, pseudopotential, cutoffs and grids: silicon of two atoms, one
moved, at Gamma and on 2 x 2 x 2 (pairs at k - k' != 0), what HSE06 adds to
PBE and the levels, and the triplet dimer with spin; the forces and the strain
derivative against differences of the energy (pw.x has neither with
ultrasoft species); and what it refuses."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
SILICON = "pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF"


def silicon():
    h = 5.431 / 2 / BOHR
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    return cell, np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])


def exact(n):
    """pw.x's q mesh of the exchange, without the extrapolation and the
    regularization of q = 0, so that both codes take pi / omega^2 there."""
    return (
        f"input_dft = 'hse', nqx1 = {n}, nqx2 = {n}, nqx3 = {n}, "
        "x_gamma_extrapolation = .false., exxdiv_treatment = 'none'"
    )


@pytest.mark.parametrize("n", [1, 2])
def test_silicon_against_pw(n):
    cell, positions = silicon()
    file = espresso.pseudo(SILICON)
    pp = read_upf(file)
    cutoff = 10.0
    full, weights = (
        np.asarray(x) for x in _dft.monkhorst_pack([n] * 3, [0.0] * 3, False)
    )
    run = dict(conv_thr=1e-12, threads=8, extra=f", ecutrho = {16 * cutoff:.10f}")
    args = (cell, positions, ["Si"] * 2, {"Si": file}, cutoff, full, weights)
    qe_pbe = espresso.run(*args, **run)
    qe_hse = espresso.run(*args, **dict(run, extra=run["extra"] + ", " + exact(n)))
    options = dict(kgrid=(n, n, n), symmetry=False, stress=False, energy_tolerance=1e-12, density_tolerance=1e-14,
                   density_cutoff=8 * cutoff, grid=qe_hse["grid"], smooth_grid=qe_hse["smooth_grid"])  # fmt: skip
    pbe = scf.run(cell, positions, [0, 0], [pp], cutoff, functional="pbe_pw", **options)
    hse = scf.run(cell, positions, [0, 0], [pp], cutoff, functional="hse", **options)
    assert (
        hse["converged"] and abs(hse["exchange_energy"] - hse["exchange_ace"]) < 1e-10
    )
    # what the exact exchange adds over the PBE of each: 1.8e-13 hartree on
    # 2 x 2 x 2, the levels to 1.5e-8
    assert hse["energy"] - pbe["energy"] == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"], abs=1e-9
    )
    mine = np.asarray(hse["eigenvalues"])[..., :4]
    theirs = np.asarray(qe_hse["eigenvalues"])[..., :4]
    np.testing.assert_allclose(mine, theirs, atol=1e-7)


def test_silicon_dimer_with_spin_against_pw():
    """Triplet Si2 in a box at Gamma (complex bands), spin up and down each
    with its own exact exchange: what HSE06 adds to PBE, with the rounded gamma
    of QE's spin-polarized PBE taken out of both, the moment and the shift of
    the occupied levels."""
    cell = np.diag([11.0, 9.0, 9.5])
    positions = np.array([[0.31, 0.5, 0.5], [0.3 + 4.245 / 11.0, 0.51, 0.5]])
    file = espresso.pseudo(SILICON)
    pp = read_upf(file)
    cutoff = 10.0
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
        return espresso.rounded_gamma(r, cell, positions, [0, 0], [pp], 8 * cutoff)

    # 1.9e-10 apart; 3.7e-9 with the rounded gamma left in
    assert hse["energy"] + rounded(hse) - pbe["energy"] - rounded(pbe) == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"], abs=2e-9
    )
    # the levels of a molecule move with the mean of the potential, alike for
    # both functionals: with the exact exchange 2.9e-7 more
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
    """The forces, with the strengths of the projectors in the exchange of each
    band and the augmentation moving with its atom, and the strain derivative,
    with the augmentation charges changing in the strain, against central
    differences of the energy."""
    cell, positions = silicon()
    pp = read_upf(espresso.pseudo(SILICON))
    cutoff = 10.0
    options = dict(kgrid=(2, 2, 2), symmetry=False, energy_tolerance=1e-12, density_tolerance=1e-14,
                   density_cutoff=8 * cutoff, functional="hse")  # fmt: skip
    r = scf.run(cell, positions, [0, 0], [pp], cutoff, stress=True, **options)
    assert r["converged"]
    fixed = dict(options, grid=r["grid"], smooth_grid=r["smooth_grid"], stress=False)
    # the forces less their sum, which the cut spheres leave (3e-5 here)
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
    # five points of a strain at fixed Miller indices: 1.0e-8 and 1.6e-8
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
        assert r["strain_derivative"][a][b] == pytest.approx(fd, abs=1e-7)


def test_what_it_refuses():
    cell, positions = silicon()
    pp = read_upf(espresso.pseudo(SILICON))
    paw = read_upf(espresso.pseudo("pslibrary/Al.pbe-n-kjpaw_psl.1.0.0.UPF"))
    with pytest.raises(ValueError, match="PAW pseudopotentials with spinors"):
        scf.run(
            np.eye(3) * 7.6,
            np.zeros((1, 3)),
            [0],
            [paw],
            12.0,
            functional="hse",
            gamma=True,
        )
    for given in (
        dict(gamma=True),
        dict(magmoms=[[0.0, 0.0, 1.0]] * 2),
        dict(hubbard={0: (0, 0.1)}),
    ):
        with pytest.raises(
            ValueError, match="ultrasoft or PAW pseudopotentials with spinors"
        ):
            scf.run(cell, positions, [0, 0], [pp], 10.0, functional="hse", **given)


def with_and_without(*args, **options):
    # on the grids of the symmetric run: with symmetry the density's may be
    # larger, and the short-range PBE exchange of HSE06 moves with it by 1e-4
    # hartree in pw.x as here (silicon on 30 and 32 points a side)
    a = scf.run(*args, functional="hse", symmetry=True, **options)
    grids = dict(grid=a["grid"], smooth_grid=a["smooth_grid"])
    b = scf.run(*args, functional="hse", symmetry=False, **grids, **options)
    assert a["converged"] and b["converged"]
    assert a["operations"] > 1 and b["operations"] == 1
    assert len(a["kpoints"]) < len(b["kpoints"])
    return a, b


def test_silicon_symmetry_against_the_whole_mesh():
    """The irreducible k-points, the bands of every other wave vector of the
    mesh the images of theirs and the projections of each image made at its
    own wave vector, against the whole mesh solved: diamond silicon, whose
    operations hold fractional translations, the energy, the levels and the
    strain derivative; with an atom moved along [111] (C3v), the forces."""
    h = 5.431 / 2 / BOHR
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    pp = read_upf(espresso.pseudo(SILICON))
    diamond = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    options = dict(kgrid=(3, 3, 3), energy_tolerance=1e-12, density_tolerance=1e-14,
                   density_cutoff=8 * 10.0)  # fmt: skip
    a, b = with_and_without(cell, diamond, [0, 0], [pp], 10.0, stress=True, **options)
    print(f"\nSi: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} k-points, "
          f"E {a['energy'] - b['energy']:.1e} Ha, exchange {a['exchange_energy'] - b['exchange_energy']:.1e}, "
          f"strain derivative {np.abs(a['strain_derivative'] - b['strain_derivative']).max():.1e}")  # fmt: skip
    # the fields end at 1e-12 a step: the exact exchange, not stationary in
    # the bands, 5.7e-9 apart, the strain derivative 6.3e-8, the levels 2.9e-8
    # (7.4e-10 and 1.2e-9 at 1e-14); the energies 5.8e-10 at either (pw.x
    # with and without symmetry 8e-13, norm-conserving here 2e-14): open
    assert a["energy"] == pytest.approx(b["energy"], abs=2e-9)
    assert a["exchange_energy"] == pytest.approx(b["exchange_energy"], abs=2e-8)
    np.testing.assert_allclose(
        a["strain_derivative"], b["strain_derivative"], atol=2e-7
    )
    full = np.asarray(b["kpoints"])
    mesh = scf._exchange_mesh(dict(symmetry=True, basis_cell=None, magmoms=None, spin_orbit=False, cell=cell,
                                   positions=diamond, kinds=[0, 0], cutoff=10.0, density_cutoff=80.0,
                                   grid=a["grid"], smooth_grid=a["smooth_grid"]), full)  # fmt: skip
    ours = np.asarray(a["eigenvalues"]).reshape(len(a["kpoints"]), -1)[mesh["owner"]]
    whole = np.asarray(b["eigenvalues"]).reshape(len(full), -1)
    np.testing.assert_allclose(ours[:, :4], whole[:, :4], atol=5e-8)
    moved = diamond + [0.01, 0.01, 0.01]
    moved[0] = 0.0
    a, b = with_and_without(cell, moved, [0, 0], [pp], 10.0, stress=False, **options)
    print(f"\nSi moved: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} "
          f"k-points, E {a['energy'] - b['energy']:.1e} Ha, forces "
          f"{np.abs(a['forces'] - b['forces']).max():.1e} of {np.abs(b['forces']).max():.1e}")  # fmt: skip
    assert np.abs(b["forces"]).max() > 1e-3
    assert a["energy"] == pytest.approx(b["energy"], abs=2e-9)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-7)
