# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""DFT+U of Dudarev with ultrasoft and PAW pseudopotentials, on Quantum
ESPRESSO's atomic projectors S phi: two displaced atoms of copper with the PAW
dataset of pslibrary and U = 4 eV on the 3d, and nickel with the ultrasoft
dataset of pslibrary and spin, against pw.x run live (the energy, the Hubbard
energy, the traces of the occupations, the forces, the stress, the moments and
the occupied eigenvalues, and the bands at the density of the field); the
forces and the strain derivative against differences of the energy, which hold
the change of S phi through the projectors of the other atoms; the real bands
at Gamma, the symmetry of the crystal and U = 0.

The pseudo-orbital is normalized as pw.x does on reading the file (<chi|S|chi>
= 1 where the file's is off by more than 1e-6: the 3d of this nickel by
1.3e-5, of this copper by 3e-6); with the file's the occupations differed by
2.6e-5 of their value and the Hubbard energy by 1e-5 hartree. With it the
Hubbard energy agrees to 1e-8 hartree, the traces to the five decimals pw.x
prints, the energy as without U (copper 1e-8, nickel 2e-11)."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
EV = 1 / 27.211386245988  # hartree
U = 4.0 * EV
TIGHT = dict(functional="pbe_pw", density_tolerance=1e-14, energy_tolerance=1e-12)
COPPER = "sssp/Cu.paw.z_11.ld1.psl.v1.0.0-low.upf"
NICKEL = "pslibrary/Ni.pbe-spn-rrkjus_psl.1.0.0.UPF"
# fcc, its primitive cell doubled along the first vector
PAIR = np.array([[0, 2, 2], [1, 0, 1], [1, 1, 0]]) / 2
SITES = np.array([[0, 0, 0], [0.5, 0, 0]])
DISPLACED = SITES + np.random.default_rng(4).uniform(-0.01, 0.01, (2, 3))


def copper(positions=DISPLACED, cell=None, kgrid=2, u=U, **options):
    """Two atoms of copper, PAW, 20 Ha and a density cutoff of six times it."""
    pp = read_upf(espresso.pseudo(COPPER))
    cell = 3.61 / BOHR * PAIR if cell is None else cell
    return scf.run(
        cell, positions, [0, 0], [pp], 20.0, kgrid=(kgrid,) * 3, smearing="gaussian",
        sigma=0.005, density_cutoff=120.0, hubbard=None if u is None else {0: ("3D", u)},
        **{**TIGHT, "max_iterations": 200, **options},
    )  # fmt: skip


def nickel(cell, positions, magmoms, kgrid, u=U, **options):
    """Nickel with spin, ultrasoft, 25 Ha and a density cutoff of eight times
    it; the mixing of a cell of several atoms gentle, as this dataset needs."""
    pp = read_upf(espresso.pseudo(NICKEL))
    return scf.run(
        cell, positions, [0] * len(positions), [pp], 25.0, kgrid=kgrid, smearing="gaussian",
        sigma=0.01, density_cutoff=200.0, magmoms=magmoms,
        hubbard=None if u is None else {0: ("3D", u)},
        **{**TIGHT, "max_iterations": 300, **options},
    )  # fmt: skip


def linked(names, folder):
    """The files of names (by element) in one folder, as pw.x reads them."""
    out = {}
    for el, name in names.items():
        source = espresso.pseudo(name)
        out[el] = folder / source.name
        out[el].symlink_to(source)
    return out


def test_paw_against_qe(tmp_path):
    files = linked({"Cu": COPPER}, tmp_path)
    cell = 3.61 / BOHR * PAIR
    kpoints, weights = _dft.monkhorst_pack([2, 2, 2], [0.0, 0.0, 0.0], True)
    qe = espresso.run(
        cell, DISPLACED, ["Cu", "Cu"], files, 20.0, kpoints, weights, "gaussian", 0.005,
        conv_thr=1e-12, beta=0.3, maxstep=300, hubbard={"Cu": ("3d", U)},
        extra=", ecutrho = 240.0",
    )  # fmt: skip
    r = copper(grid=qe["grid"], smooth_grid=qe["smooth_grid"], symmetry=False)
    assert r["converged"]
    assert r["energy"] == pytest.approx(qe["energy"], abs=1e-7)
    assert r["hubbard_energy"] == pytest.approx(qe["hubbard_energy"], abs=5e-8)
    traces = np.array([[np.trace(x) for x in m] for m in r["hubbard_occupations"]])
    np.testing.assert_allclose(traces, qe["hubbard_traces"][:, :1] / 2, atol=1e-5)
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=1e-6)
    stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
    np.testing.assert_allclose(stress, qe["stress"], atol=3e-7)
    width = qe["eigenvalues"].shape[-1]
    held = r["occupations"][..., :width] > 1e-6
    np.testing.assert_allclose(
        r["eigenvalues"][..., :width][held], qe["eigenvalues"][held], atol=2e-7
    )


def test_ultrasoft_with_spin_against_qe(tmp_path):
    files = linked({"Ni": NICKEL}, tmp_path)
    h = 3.52 / 2 / BOHR
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    positions = np.zeros((1, 3))
    kpoints, weights = _dft.monkhorst_pack([4, 4, 4], [0.0, 0.0, 0.0], True)
    qe = espresso.run(
        cell, positions, ["Ni"], files, 25.0, kpoints, weights, "gaussian", 0.01,
        conv_thr=1e-11, magmoms=[0.7], beta=0.3, maxstep=300, hubbard={"Ni": ("3d", U)},
        extra=", ecutrho = 400.0",
    )  # fmt: skip
    pp = read_upf(files["Ni"])
    r = nickel(cell, positions, [0.7], (4, 4, 4), grid=qe["grid"], smooth_grid=qe["smooth_grid"],
               symmetry=False)  # fmt: skip
    assert r["converged"]
    gamma = espresso.rounded_gamma(r, cell, positions, [0], [pp], 200.0)
    assert r["energy"] + gamma == pytest.approx(qe["energy"], abs=1e-8)
    assert r["hubbard_energy"] == pytest.approx(qe["hubbard_energy"], abs=5e-8)
    traces = np.array([[np.trace(x) for x in m] for m in r["hubbard_occupations"]])
    np.testing.assert_allclose(traces, qe["hubbard_traces"][:, :2], atol=1e-5)
    assert r["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-6)
    stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
    np.testing.assert_allclose(stress, qe["stress"], atol=3e-7)


def _differences(run, positions, cell, r):
    """d E / d (the first fractional coordinate of atom 0) and d E / d
    epsilon_xy by central differences of two steps each, extrapolated, at the
    grids (and the basis) of r."""
    common = dict(grid=r["grid"], smooth_grid=r["smooth_grid"], symmetry=False)

    def moved(h):
        p = np.array(positions, dtype=float)
        p[0, 0] += h
        return run(p, cell, **common)["energy"]

    def strained(e):
        strain = np.zeros((3, 3))
        strain[0, 1] = strain[1, 0] = e / 2
        return run(positions, cell @ (np.eye(3) + strain), basis_cell=cell, **common)["energy"]  # fmt: skip

    def extrapolated(f, h):
        coarse = (f(2 * h) - f(-2 * h)) / (4 * h)
        fine = (f(h) - f(-h)) / (2 * h)
        return (4 * fine - coarse) / 3

    return extrapolated(moved, 1e-3), extrapolated(strained, 5e-4)


@pytest.mark.parametrize("kind", ["paw", "ultrasoft"])
def test_forces_and_strain_against_differences(kind):
    """The terms of S phi moving with the projectors of the other atoms and
    straining with them: the part of U of the forces and of the strain
    derivative (with U less without) against that of central differences of
    the energy, at a fixed basis for the strain; nickel without spin, whose S
    phi is the same. (Without U the semicore ultrasoft nickel parts from its
    differences by 5e-4 at this cutoff, the same with U: the part of U holds
    the new terms alone.)"""
    if kind == "paw":
        cell = 3.61 / BOHR * PAIR

        def run(u):
            return lambda p, c, **options: copper(p, c, u=u, **options)
    else:
        cell = 3.52 / BOHR * PAIR

        def run(u):
            return lambda p, c, **options: nickel(c, p, None, (2, 4, 4), u=u, **options)

    parts = []
    for u in (U, None):
        r = run(u)(DISPLACED, cell, symmetry=False)
        assert r["converged"]
        force, strain = _differences(run(u), DISPLACED, cell, r)
        parts.append(
            (-r["forces"][0] @ cell[0], r["strain_derivative"][0, 1], force, strain)
        )
    (fa, sa, ff, sf), (fa0, sa0, ff0, sf0) = parts
    assert fa - fa0 == pytest.approx(ff - ff0, abs=1e-5)
    assert sa - sa0 == pytest.approx(sf - sf0, abs=1e-5)
    if kind == "paw":  # and whole, where the differences of the dataset allow
        assert fa == pytest.approx(ff, abs=3e-6)
        assert sa == pytest.approx(sf, abs=3e-6)


def test_bands_at_the_density_against_qe(tmp_path):
    """Bands at the density of the field of copper with U, on a path and at a
    general wave vector, against pw.x's bands run."""
    files = linked({"Cu": COPPER}, tmp_path)
    cell = 3.61 / BOHR * PAIR
    kpoints, weights = _dft.monkhorst_pack([2, 2, 2], [0.0, 0.0, 0.0], True)
    path = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [0.13, 0.27, -0.41]]
    )
    count = 16
    qe = espresso.run(
        cell, SITES, ["Cu", "Cu"], files, 20.0, kpoints, weights, "gaussian", 0.005,
        conv_thr=1e-12, beta=0.3, maxstep=300, hubbard={"Cu": ("3d", U)},
        extra=", ecutrho = 240.0", band_kpoints=path, band_count=count,
    )  # fmt: skip
    common = dict(grid=qe["grid"], smooth_grid=qe["smooth_grid"], symmetry=False)
    r = copper(SITES, **common)
    assert r["converged"]
    p = copper(SITES, kpoints=path, bands=count + 4, max_iterations=1, davidson_iterations=300,
               stress=False, gamma=False, start_density=r["density"], start_becsum=r["becsum"],
               first_tolerance=1e-7, first_held=count, **common)  # fmt: skip
    assert p["unconverged"][0] == 0
    np.testing.assert_allclose(
        p["eigenvalues"][..., :count], qe["band_eigenvalues"], atol=2e-6
    )


def test_real_bands_at_gamma():
    real, complex_ = (copper(kgrid=1, gamma=g, symmetry=False) for g in (True, False))
    assert real["gamma"] and not complex_["gamma"]
    assert real["energy"] == pytest.approx(complex_["energy"], abs=1e-9)
    assert real["hubbard_energy"] == pytest.approx(complex_["hubbard_energy"], abs=1e-8)
    np.testing.assert_allclose(real["forces"], complex_["forces"], atol=1e-8)
    # to the convergence of the field, as the bands start from different random parts
    np.testing.assert_allclose(
        real["strain_derivative"], complex_["strain_derivative"], atol=1e-7
    )


def test_symmetry_changes_nothing():
    on, off = (copper(SITES, symmetry=s) for s in (True, False))
    assert on["operations"] > 1
    assert on["energy"] == pytest.approx(off["energy"], abs=1e-9)
    assert on["hubbard_energy"] == pytest.approx(off["hubbard_energy"], abs=1e-7)
    for a, b in zip(on["hubbard_occupations"], off["hubbard_occupations"]):
        np.testing.assert_allclose(
            np.linalg.eigvalsh(a), np.linalg.eigvalsh(b), atol=1e-6
        )


def test_no_u_is_the_plain_run():
    with_zero, plain = copper(u=0.0, symmetry=False), copper(u=None, symmetry=False)
    assert with_zero["energy"] == pytest.approx(plain["energy"], abs=1e-9)
    np.testing.assert_allclose(with_zero["forces"], plain["forces"], atol=1e-8)
    np.testing.assert_allclose(
        with_zero["strain_derivative"], plain["strain_derivative"], atol=1e-8
    )
