# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""r2SCAN with PAW datasets: diamond without spin and iron with spin in
sheared cells, the strain derivative and the forces against central
differences of the energy at a fixed basis, also with DFT+U; the bands on a
grid of their own, coarser than that of the density, against those on the grid
of the density, which is exact (their density and kinetic energy density hold
no component beyond twice their largest wave vector); the symmetry of the
crystal, the real bands of Gamma and the bands at a fixed density against the
plain run; adaptive damping and mixed precision. The one-center terms by
themselves are in test_core_kinetic.py."""

import warnings

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import gpu, public

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
EV = 1 / 27.211386245988  # hartree
SHEAR = np.array([[1.01, 0.02, 0.0], [0.02, 0.98, 0.01], [0.0, 0.01, 1.0]])
TIGHT = dict(density_tolerance=1e-14, energy_tolerance=1e-12, functional="r2scan", max_iterations=200)  # fmt: skip
H = 3.567 / 2 / BOHR
DIAMOND = np.array([[0, H, H], [H, 0, H], [H, H, 0]])
SITES = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])
CASES = {
    "diamond": (DIAMOND @ SHEAR, SITES, "C.pbe-n-kjpaw_psl.1.0.0.UPF", 15.0, dict(kgrid=(2, 2, 2))),
    "iron": (2.87 / BOHR * np.eye(3) @ SHEAR, np.array([[0.01, -0.02, 0.0], [0.51, 0.49, 0.52]]),
             "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", 20.0,
             dict(kgrid=(2, 2, 2), smearing="gaussian", sigma=0.01, magmoms=[2.5, 2.5])),
}  # fmt: skip


def run(case, cell=None, positions=None, **changed):
    first, sites, name, cutoff, options = CASES[case]
    options = {"symmetry": False, "density_cutoff": 8 * cutoff, **options, **TIGHT, **changed}  # fmt: skip
    cell, positions = first if cell is None else cell, sites if positions is None else positions  # fmt: skip
    r = scf.run(cell, np.asarray(positions), [0] * len(sites), [read_upf(public.path(name))], cutoff, **options)  # fmt: skip
    assert r["converged"] or options["max_iterations"] == 1
    return r


@pytest.mark.parametrize("case, hubbard", [("diamond", None), ("iron", None), ("iron", {0: ("3D", 2.0 * EV)})])  # fmt: skip
def test_against_differences(case, hubbard):
    cell, positions = CASES[case][:2]
    options = {} if hubbard is None else {"hubbard": hubbard}
    r = run(case, **options)
    if case == "iron":
        assert r["magnetization"] > 4.0

    def energy(strain=None, move=None):
        x = positions.copy()
        if move is not None:
            x[0] += np.linalg.solve(cell.T, move)
        strained = cell if strain is None else cell @ (np.eye(3) + strain)
        return run(case, strained, x, grid=r["grid"], basis_cell=cell, stress=False, **options)["energy"]  # fmt: skip

    def slope(change, h):
        """Of the central differences of steps h and h / 2, without the part
        of h^2, which is 7e-7 for the forces of iron at h = 1e-3."""
        wide, narrow = ((change(d) - change(-d)) / (2 * d) for d in (h, h / 2))
        return (4 * narrow - wide) / 3

    every = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
    for a, b in every if case == "diamond" else every[::3]:
        unit = np.zeros((3, 3))
        unit[a, b] += 0.5
        unit[b, a] += 0.5
        fd = slope(lambda h: energy(strain=h * unit), 2e-4)
        print(f"\n{case} strain {a}{b} {r['strain_derivative'][a][b]:.9f} {r['strain_derivative'][a][b] - fd:.1e}")  # fmt: skip
        assert r["strain_derivative"][a][b] == pytest.approx(fd, abs=1e-7 if hubbard is None else 2e-7)  # fmt: skip
    # the force before the mean of the forces is taken out
    fd = -slope(lambda h: energy(move=np.array([h, 0.0, 0.0])), 2e-3)
    force = r["forces"][0][0] + r["net_force"][0]
    print(f"{case} force {force:.9f} {force - fd:.1e}")
    assert force == pytest.approx(fd, abs=2e-8)


def same(a, b, energy=1e-9, fields=1e-7):
    print(f"\nE {a['energy'] - b['energy']:.1e} F {np.abs(np.subtract(a['forces'], b['forces'])).max():.1e} "
          f"S {np.abs(np.subtract(a['strain_derivative'], b['strain_derivative'])).max():.1e}")  # fmt: skip
    assert a["energy"] == pytest.approx(b["energy"], abs=energy)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=fields)
    np.testing.assert_allclose(
        a["strain_derivative"], b["strain_derivative"], atol=fields
    )


@pytest.mark.parametrize("case", list(CASES))
def test_the_grid_of_the_bands(case):
    two = run(case)
    one = run(case, grid=two["grid"], smooth_grid=two["grid"])
    assert two["kinetic_density"].shape == two["density"].shape
    same(two, one)
    for key in ("density", "kinetic_density"):
        scale = np.abs(one[key]).max()
        np.testing.assert_allclose(two[key], one[key], atol=1e-7 * scale)


def test_kinetic_density_of_a_gga_on_two_grids():
    """That of PBE too, by itself: on the grid of the density."""
    options = dict(functional="pbe_pw", kinetic=True)
    two = run("diamond", **options)
    one = run("diamond", grid=two["grid"], smooth_grid=two["grid"], **options)
    assert two["kinetic_density"].shape == one["kinetic_density"].shape
    np.testing.assert_allclose(
        two["kinetic_density"], one["kinetic_density"], atol=1e-7
    )
    assert two["kinetic_density"].min() > -1e-3 and two["kinetic_density"].mean() > 0.01


def test_symmetry_and_real_bands():
    perfect = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    plain = run("diamond", DIAMOND, perfect, kgrid=(3, 3, 3))
    reduced = run("diamond", DIAMOND, perfect, kgrid=(3, 3, 3), symmetry=True)
    assert len(reduced["eigenvalues"]) < len(plain["eigenvalues"])
    # the quadrature of the directions does not have the symmetry of the crystal
    same(reduced, plain, energy=1e-6, fields=1e-5)
    real, whole = (run("diamond", kgrid=(1, 1, 1), gamma=g) for g in (True, False))
    same(real, whole)


def test_bands_at_a_fixed_density():
    r = run("diamond")
    fixed = dict(max_iterations=1, first_tolerance=1e-10, davidson_iterations=300, stress=False,
                 start_density=r["density"], start_tau=r["kinetic_density"], start_becsum=r["becsum"])  # fmt: skip
    again = run("diamond", **fixed)
    np.testing.assert_allclose(again["eigenvalues"][:, :4], r["eigenvalues"][:, :4], atol=1e-7)  # fmt: skip


@pytest.mark.parametrize("case", list(CASES))
def test_adaptive_damping_and_mixed_precision(case):
    plain = run(case)
    for changed in ({"adaptive_damping": True}, {"precision": "mixed"}):
        r = run(case, **changed)
        print(f"\n{case} {changed} {len(r['accuracy'])} steps, plain {len(plain['accuracy'])}, E {r['energy'] - plain['energy']:.1e}")  # fmt: skip
        assert r["energy"] == pytest.approx(plain["energy"], abs=1e-8)


def test_the_calculator():
    """Without a word about the core, whose kinetic energy density is made; the
    bands at the density of the field, and the electron localization function."""
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    a = 3.567
    diamond = System(np.array([[0.0, 0.0, 0.0], [a / 4, a / 4, a / 4]]), Box(DIAMOND * BOHR),
                     elements=["C", "C"])  # fmt: skip
    dft = DFT(400.0, kpoints=(2, 2, 2), functional="r2scan", tolerance=1e-9,
              pseudopotentials={"C": public.path("C.pbe-n-kjpaw_psl.1.0.0.UPF")})  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = dft.compute(diamond, ("energy", "forces", "virial"))
    np.testing.assert_allclose(result.forces, 0.0, atol=1e-6)
    structure = electronic_structure(diamond, dft)
    levels = structure.energies([0.0, 0.0, 0.0], bands=5)[0]
    # the top of the valence bands threefold, the gap above
    assert np.ptp(levels[1:4]) < 1e-4 < 1.0 < levels[4] - levels[3]
    elf = structure.elf().values
    assert 0.0 <= elf.min() and 0.9 < elf.max() <= 1.0


def test_an_ultrasoft_file_is_refused():
    pp = read_upf(public.path("Al.pbe-n-rrkjus_psl.1.0.0.UPF"))
    with pytest.raises(ValueError, match="ultrasoft pseudopotential of Al does not.*give a PAW"):  # fmt: skip
        scf.run(DIAMOND, SITES[:1], [0], [pp], 15.0, functional="r2scan")
