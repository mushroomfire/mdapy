# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""dE/d epsilon of a homogeneous strain at fixed Miller indices: against
central differences of the energy of strained cells whose plane waves are
chosen by the cell at rest (the same Miller indices and FFT grid), without and
with spin, and against Quantum ESPRESSO run live for silicon, aluminium and
iron in sheared cells. The correction for the change of the potential in the
last step: against differences of the energy at an input density off the field,
and in fields stopped at the default tolerance."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
TIGHT = dict(density_tolerance=1e-15, energy_tolerance=1e-13, functional="pbe_pw")
SHEAR = np.array([[1.01, 0.02, 0.0], [0.02, 0.98, 0.01], [0.0, 0.01, 1.0]])
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]


def fcc(a):
    h = a / 2 / BOHR
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


def differences(cell, positions, pp, cutoff, grid, step=1e-4, **options):
    """dE/d epsilon by central differences at the basis of cell."""

    def energy(strain):
        return scf.run(cell @ (np.eye(3) + strain), positions, [0] * len(positions), [pp],
                       cutoff, grid=grid, basis_cell=cell, stress=False, **options,
                       **TIGHT, symmetry=False)["energy"]  # fmt: skip

    out = np.zeros((3, 3))
    for a, b in PAIRS:
        e = np.zeros((3, 3))
        e[a, b] += 0.5 * step
        e[b, a] += 0.5 * step
        out[a, b] = out[b, a] = (energy(e) - energy(-e)) / (2 * step)
    return out


def test_silicon_against_its_differences():
    cell = fcc(5.431) @ SHEAR
    positions = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    r = scf.run(
        cell, positions, [0, 0], [pp], 12.0, kgrid=(2, 2, 2), **TIGHT, symmetry=False
    )
    np.testing.assert_allclose(
        r["strain_derivative"], r["strain_derivative"].T, atol=1e-14
    )
    fd = differences(cell, positions, pp, 12.0, r["grid"], kgrid=(2, 2, 2))
    np.testing.assert_allclose(r["strain_derivative"], fd, atol=5e-8)


def test_iron_with_spin_against_its_differences():
    a = 2.87 / BOHR
    cell = np.diag([a, a, a]) @ SHEAR
    positions = np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.5]])
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    options = dict(kgrid=(2, 2, 2), smearing="gaussian", sigma=0.01, magmoms=[2.5, 2.5])
    r = scf.run(cell, positions, [0, 0], [pp], 16.0, **options, **TIGHT, symmetry=False)
    fd = differences(cell, positions, pp, 16.0, r["grid"], **options)
    np.testing.assert_allclose(r["strain_derivative"], fd, atol=2e-7)


@pytest.mark.parametrize("case", ["Si", "Al", "Fe", "Fe with spin"])
def test_against_qe(case):
    element, spin = case.split()[0], case.endswith("spin")
    magmoms, smearing = ([2.5] if spin else None), "gaussian"
    if element == "Si":
        cell, cutoff, kgrid, smearing = fcc(5.431) @ SHEAR, 15.0, 3, "fixed"
        positions = [[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]]
    elif element == "Al":
        cell, positions, cutoff, kgrid = fcc(4.05) @ SHEAR, [[0.0, 0.0, 0.0]], 12.0, 4
    else:
        h = 2.87 / 2 / BOHR
        cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]]) @ SHEAR
        positions, cutoff, kgrid = [[0.0, 0.0, 0.0]], 20.0, 3
    symbols = [element] * len(positions)
    files = {element: espresso.pseudo(f"{element}_std.upf")}
    kpoints, weights = _dft.monkhorst_pack([kgrid] * 3, [0.0, 0.0, 0.0], True)
    qe = espresso.run(cell, positions, symbols, files, cutoff, kpoints, weights, smearing,
                      0.01, conv_thr=1e-14, magmoms=magmoms, beta=0.3)  # fmt: skip
    r = scf.run(cell, positions, [0] * len(positions), [read_upf(files[element])], cutoff,
                kgrid=(kgrid,) * 3, smearing=smearing, sigma=0.01, grid=qe["grid"],
                magmoms=magmoms, **TIGHT, symmetry=False)  # fmt: skip
    # QE's stress is -(1/Omega) dE/d epsilon. With spin, QE's PBE correlation
    # takes a rounded gamma, which moves its gradient term by about 1e-5 (0.02
    # kbar here); test_iron_with_spin_against_its_differences checks ours
    stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
    np.testing.assert_allclose(stress, qe["stress"], atol=1e-7 if spin else 1e-8)


# a cell of each kind of pseudopotential, atoms off their sites
KINDS = {
    "norm-conserving": ("Si", "Si_std.upf", 12.0, dict(kgrid=(2, 2, 2))),
    "ultrasoft": ("Al", "pslibrary/Al.pbe-n-rrkjus_psl.1.0.0.UPF", 10.0,
                  dict(kgrid=(2, 2, 2), smearing="gaussian", sigma=0.01)),
    "PAW": ("Cu", "sssp/Cu.paw.z_11.ld1.psl.v1.0.0-low.upf", 18.0,
            dict(kgrid=(2, 2, 2), smearing="gaussian", sigma=0.01)),
    "GBRV": ("Ni", "gbrv/ni_pbe_v1.4.uspp.F.UPF", 20.0,
             dict(kgrid=(4, 4, 4), smearing="gaussian", sigma=0.005)),
    "norm-conserving with spin": ("Fe", "Fe_std.upf", 20.0,
                                  dict(kgrid=(3, 3, 3), smearing="gaussian", sigma=0.01,
                                       magmoms=[2.5, 2.5])),
}  # fmt: skip


def of_kind(kind):
    element, file, cutoff, options = KINDS[kind]
    pp = read_upf(espresso.pseudo(file))
    if element == "Fe":
        cell = np.diag([2.87 / BOHR] * 3) @ SHEAR
        positions = np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.5]])
    else:
        cell = fcc({"Si": 5.431, "Al": 4.05, "Cu": 3.63, "Ni": 3.52}[element]) @ SHEAR
        positions = np.array([[0.0, 0.0, 0.0]])
        if element == "Si":
            positions = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])
    return cell, positions, [0] * len(positions), [pp], cutoff, options


@pytest.mark.parametrize("kind", KINDS)
def test_the_default_tolerance(kind):
    """The stress of a field stopped at the default tolerance of DFT, 1e-6 eV, is
    that of the converged one to 0.01 GPa; that of GBRV's nickel without the
    correction for V_out - V_in is off by ten times what it is with it."""
    cell, *rest, options = of_kind(kind)
    options = dict(options, functional="pbe_pw", symmetry=False)
    gpa = 29421.02648438959 / abs(np.linalg.det(cell))  # hartree / bohr^3

    def stress(tolerance, **more):
        return gpa * scf.run(cell, *rest, **options, density_tolerance=tolerance,
                             energy_tolerance=tolerance, **more)["strain_derivative"]  # fmt: skip

    tight = stress(1e-13)
    plain, corrected = (
        np.abs(stress(1e-6 / 27.211386, correct_forces=c) - tight).max()
        for c in (False, True)
    )
    print(f"\n{kind}: {plain:.4f} without, {corrected:.4f} GPa with it")
    assert corrected < 0.01
    if kind == "GBRV":
        assert plain > 10 * corrected


@pytest.mark.parametrize("kind", ["norm-conserving", "ultrasoft"])
def test_the_correction_against_differences(kind):
    """At an input density moved off the field by d, one step: the derivative
    of the energy of Harris and Foulkes as that density moves with the strain by
    the change of the free atoms, the path the correction takes, whose rest is
    of second order in d."""
    cell, positions, kinds, pseudos, cutoff, options = of_kind(kind)
    options = dict(options, functional="pbe_pw", symmetry=False)
    field = scf.run(cell, positions, kinds, pseudos, cutoff, **options,
                    density_tolerance=1e-14, energy_tolerance=1e-12)  # fmt: skip
    grid = tuple(field["grid"])
    miller = _dft.sphere(cell, [0.0, 0.0, 0.0], 4 * cutoff, grid)[0]

    def atoms(of):  # electrons of each plane wave, on the grid
        n = scf.first_density(
            scf.form_factors(of, pseudos, miller)[2], positions, kinds, pseudos, miller
        )[0]
        return scf.on_grid(np.asarray(n), miller, grid) * abs(np.linalg.det(of))

    volume = abs(np.linalg.det(cell))
    rest = atoms(cell)
    moved = field["density"] * volume

    def step(strain, d, **more):
        of = cell @ (np.eye(3) + strain)
        start = (moved + d * (rest - moved) + atoms(of) - rest) / abs(np.linalg.det(of))
        return scf.run(of, positions, kinds, pseudos, cutoff, **options, grid=grid,
                       basis_cell=cell, start_density=start, first_tolerance=1e-9,
                       max_iterations=1, **more)  # fmt: skip

    zero, h, rests, sizes = np.zeros((3, 3)), 1e-4, [], []
    for d in (0.02, 0.01):
        ours = step(zero, d)["strain_derivative"]
        plain = step(zero, d, correct_forces=False)["strain_derivative"]
        fd = np.zeros((3, 3))
        for a, b in PAIRS:
            e = np.zeros((3, 3))
            e[a, b] += 0.5 * h
            e[b, a] += 0.5 * h
            up, down = (step(s, d, stress=False)["energy"] for s in (e, -e))
            fd[a, b] = fd[b, a] = (up - down) / (2 * h)
        rests.append(np.abs(ours - fd).max())
        sizes.append(np.abs(plain - fd).max())
    print(f"\n{kind}: off by {rests}, without the correction by {sizes}")
    # first order without it, second with it
    assert sizes[0] == pytest.approx(2 * sizes[1], rel=0.1)
    assert rests[0] < 0.1 * sizes[0]
    assert rests[1] < 0.4 * rests[0] or rests[1] < 2e-6
