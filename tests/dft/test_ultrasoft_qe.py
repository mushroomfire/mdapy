# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Ultrasoft pseudopotentials (pslibrary 1.0.0, made by ld1.x, and GBRV's in
files of version 1, their augmentation charges pseudized inside rinner)
against Quantum ESPRESSO run live, on one grid (ecutrho = 4 ecutwfc) and on two
(8 ecutwfc): silicon, aluminium with a smearing, iron with spin, and tungsten
of GBRV. The energy and its terms,
the occupied eigenvalues, the Fermi level, the magnetization and the forces;
the forces also against differences of the energy. Nickel of GBRV at 106 % of
its volume, whose moment is lost unless the first moments are held: the
state of Quantum ESPRESSO, below the one without spin."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
TIGHT = dict(functional="pbe_pw", density_tolerance=1e-14, energy_tolerance=1e-12)


def fcc(a):
    h = a / 2 / BOHR
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


CASES = {
    "Si": (fcc(5.431), [[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]], "pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF",
           "fixed", (3, 3, 3), None),
    "Al": (fcc(4.05), [[0.0, 0.0, 0.0]], "pslibrary/Al.pbe-n-rrkjus_psl.1.0.0.UPF", "gaussian", (4, 4, 4), None),
    "Fe": (np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) * 2.87 / 2 / BOHR, [[0.0, 0.0, 0.0]],
           "pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF", "gaussian", (3, 3, 3), [2.5]),
    # GBRV of version 1, from SSSP 1.3
    "W": (np.eye(3) * 3.17 / BOHR, [[0.0, 0.0, 0.0], [0.52, 0.5, 0.49]],
          "sssp/W_pbe_v1.2.uspp.F.UPF", "gaussian", (3, 3, 3), None),
}  # fmt: skip


@pytest.mark.parametrize(
    ("case", "dual"),
    [("Si", 4.0), ("Si", 8.0), ("Al", 8.0), ("Fe", 8.0), ("W", 8.0)],
)
def test_against_qe(case, dual):
    cell, positions, name, smearing, kgrid, magmoms = CASES[case]
    cutoff = 15.0
    files = {case: espresso.pseudo(name)}
    pp = read_upf(files[case])
    kpoints, weights = _dft.monkhorst_pack(list(kgrid), [0.0, 0.0, 0.0], True)
    # the magnetic iron plateaus near 1e-7 Ry for 70 to 400 steps of pw.x, as
    # its transforms happen to round: on one thread, 0.1 s a step against 1.4
    # on four, as many steps as it takes
    qe = espresso.run(
        cell, positions, [case] * len(positions), files, cutoff, kpoints, weights, smearing,
        0.01, conv_thr=1e-11 if magmoms else 1e-14, magmoms=magmoms, beta=0.3,
        maxstep=2000 if magmoms else 400, extra=f", ecutrho = {2 * dual * cutoff:.10f}",
        threads=1 if magmoms else 4,
    )  # fmt: skip
    r = scf.run(
        cell, positions, [0] * len(positions), [pp], cutoff, kgrid=kgrid, smearing=smearing,
        sigma=0.01, grid=qe["grid"], smooth_grid=qe["smooth_grid"],
        density_cutoff=dual * cutoff, magmoms=magmoms, **TIGHT, symmetry=False
    )  # fmt: skip
    assert r["converged"] and tuple(r["smooth_grid"]) == qe["smooth_grid"]
    n = len(positions)
    if magmoms is None:
        assert r["energy"] == pytest.approx(qe["energy"], abs=1e-7 * n)
        # GBRV's charges pseudized inside rinner reach far in G: their
        # transforms move charge between the parts by 1.5e-7 per atom against
        # QE's, the energy staying within 1e-8
        parts = 3e-7 if name.startswith("sssp/") else 1e-7
        for key in ["band", "hartree", "xc", "ewald"]:
            assert r[key] == pytest.approx(qe[key], abs=parts * n), key
        eigen = 1e-7
    else:
        # QE's spin-polarized PBE takes a rounded gamma (test_spin.py)
        gamma = espresso.rounded_gamma(r, cell, positions, [0], [pp], dual * cutoff)
        assert r["energy"] + gamma == pytest.approx(qe["energy"], abs=1e-7 * n)
        assert r["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-6)
        eigen = 1e-6
    width = qe["eigenvalues"].shape[-1]
    held = r["occupations"][..., :width] > 1e-6
    np.testing.assert_allclose(
        r["eigenvalues"][..., :width][held], qe["eigenvalues"][held], atol=eigen
    )
    assert r["fermi"] == pytest.approx(qe["fermi"], abs=eigen)
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=1e-7)


def test_held_moments_keep_the_moment_of_expanded_nickel():
    # nickel of GBRV at 106 % of its volume: a magnetization mixed from the
    # first steps falls to none, the state without spin; held while the total
    # density settles, it is that of Quantum ESPRESSO
    name = "gbrv/ni_pbe_v1.4.uspp.F.UPF"
    files = {"Ni": espresso.pseudo(name)}
    pp = read_upf(files["Ni"])
    cell, positions, cutoff = fcc(3.52 * 1.06 ** (1 / 3)), [[0.0, 0.0, 0.0]], 22.5
    kpoints, weights = _dft.monkhorst_pack([4, 4, 4], [0.0, 0.0, 0.0], True)
    qe = espresso.run(
        cell, positions, ["Ni"], files, cutoff, kpoints, weights, "fermi-dirac", 0.00225,
        conv_thr=1e-12, magmoms=[0.7], beta=0.3, maxstep=400,
        extra=f", ecutrho = {16 * cutoff:.10f}",
    )  # fmt: skip
    common = dict(
        kgrid=(4, 4, 4), smearing="fermi-dirac", sigma=0.00225, grid=qe["grid"],
        smooth_grid=qe["smooth_grid"], density_cutoff=8 * cutoff, beta=0.4,
        magnetic_beta=1.0, stress=False, symmetry=False, **TIGHT,
    )  # fmt: skip
    held = scf.run(cell, positions, [0], [pp], cutoff, magmoms=[0.7], **common)
    assert held["converged"] and held["held"].sum() >= 1
    gamma = espresso.rounded_gamma(held, cell, positions, [0], [pp], 8 * cutoff)
    assert held["energy"] + gamma == pytest.approx(qe["energy"], abs=1e-7)
    assert held["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-6)
    assert held["absolute_magnetization"] == pytest.approx(
        qe["absolute_magnetization"], abs=1e-4
    )
    assert held["magnetization"] > 0.5
    # the state without spin lies well above
    plain = scf.run(cell, positions, [0], [pp], cutoff, **common)
    assert held["energy"] < plain["energy"] - 1e-3


def test_forces_against_differences():
    cell, positions, name, _, _, _ = CASES["Si"]
    positions = np.array(positions)
    pp = read_upf(espresso.pseudo(name))

    def run(x):
        return scf.run(cell, x, [0, 0], [pp], 12.0, kgrid=(2, 2, 2), smearing="fixed",
                       density_cutoff=96.0, **TIGHT, symmetry=False)  # fmt: skip

    r = run(positions)
    raw = r["forces"] + r["net_force"]
    step = 2e-3
    for d in range(3):
        energies = []
        for sign in (1, -1):
            moved = positions.copy()
            moved[0] += sign * step * np.linalg.inv(cell)[d]
            energies.append(run(moved)["energy"])
        assert raw[0, d] == pytest.approx(
            -(energies[0] - energies[1]) / (2 * step), abs=2e-7
        )


SHEAR = np.array([[1.01, 0.02, 0.0], [0.02, 0.98, 0.01], [0.0, 0.01, 1.0]])
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]


@pytest.mark.parametrize("case", ["Si", "Fe"])
def test_stress(case):
    """dE/d epsilon against differences of strained cells at a fixed basis, and
    against QE but for iron: pw.x does not always converge sheared ultrasoft
    iron with spin (the stress of PAW iron is compared in test_paw_qe)."""
    cell, positions, name, smearing, kgrid, magmoms = CASES[case]
    cell = cell @ SHEAR
    cutoff = 12.0 if case == "Si" else 15.0
    pp = read_upf(espresso.pseudo(name))
    options = dict(kgrid=kgrid if case == "Fe" else (2, 2, 2), smearing=smearing, sigma=0.01,
                   density_cutoff=8 * cutoff, magmoms=magmoms, functional="pbe_pw",
                   density_tolerance=1e-15, energy_tolerance=1e-13)  # fmt: skip
    r = scf.run(
        cell, positions, [0] * len(positions), [pp], cutoff, **options, symmetry=False
    )
    assert r["converged"]

    def energy(strain):
        return scf.run(cell @ (np.eye(3) + strain), positions, [0] * len(positions), [pp], cutoff,
                       grid=r["grid"], smooth_grid=r["smooth_grid"], basis_cell=cell, stress=False,
                       **options, symmetry=False)["energy"]  # fmt: skip

    step = 1e-4
    fd = np.zeros((3, 3))
    for a, b in PAIRS:
        e = np.zeros((3, 3))
        e[a, b] += 0.5 * step
        e[b, a] += 0.5 * step
        fd[a, b] = fd[b, a] = (energy(e) - energy(-e)) / (2 * step)
    np.testing.assert_allclose(r["strain_derivative"], fd, atol=1e-7)
    if magmoms:
        return
    files = {case: espresso.pseudo(name)}
    kpoints, weights = _dft.monkhorst_pack(
        list(options["kgrid"]), [0.0, 0.0, 0.0], True
    )
    qe = espresso.run(cell, positions, [case] * len(positions), files, cutoff, kpoints, weights,
                      smearing, 0.01, conv_thr=1e-14, beta=0.3, maxstep=400,
                      extra=f", ecutrho = {16 * cutoff:.10f}")  # fmt: skip
    ours = scf.run(cell, positions, [0] * len(positions), [pp], cutoff, grid=qe["grid"],
                   smooth_grid=qe["smooth_grid"], **options, symmetry=False)  # fmt: skip
    stress = -ours["strain_derivative"] / abs(np.linalg.det(cell))
    np.testing.assert_allclose(stress, qe["stress"], atol=3e-8)


@pytest.mark.parametrize("order", [("Si", "C"), ("C", "Si")])
def test_norm_conserving_and_paw_atoms_together(order, tmp_path):
    # silicon of PseudoDojo (norm-conserving) with carbon of pslibrary (PAW):
    # the occupations of the projectors hold the pairs of every atom, those of
    # silicon too, and the augmentation of carbon reads its own wherever the
    # atoms stand; against Quantum ESPRESSO in either order
    names = {"Si": "Si_std.upf", "C": "sssp/C.pbe-n-kjpaw_psl.1.0.0.UPF"}
    files = {}
    for el, name in names.items():
        files[el] = tmp_path / espresso.pseudo(name).name
        files[el].symlink_to(espresso.pseudo(name))
    pps = {el: read_upf(f) for el, f in files.items()}
    cell = fcc(4.36)
    where = {"Si": [0.0, 0.0, 0.0], "C": [0.26, 0.24, 0.25]}
    positions = [where[el] for el in order]
    cutoff = 20.0
    kpoints, weights = _dft.monkhorst_pack([3, 3, 3], [0.0, 0.0, 0.0], True)
    qe = espresso.run(
        cell, positions, list(order), files, cutoff, kpoints, weights, conv_thr=1e-13,
        extra=f", ecutrho = {16 * cutoff:.10f}",
    )  # fmt: skip
    r = scf.run(
        cell, positions, [0, 1], [pps[el] for el in order], cutoff, kgrid=(3, 3, 3),
        grid=qe["grid"], smooth_grid=qe["smooth_grid"], density_cutoff=8 * cutoff,
        symmetry=False, **TIGHT,
    )  # fmt: skip
    assert r["converged"]
    assert r["energy"] == pytest.approx(qe["energy"], abs=2e-7)
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=2e-7)
    stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
    np.testing.assert_allclose(stress, qe["stress"], atol=1e-7)
