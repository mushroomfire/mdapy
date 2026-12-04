# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The self-consistent field of r2SCAN: against Quantum ESPRESSO's pw.x built
with libxc (MDAPY_PW_LIBXC names it), silicon without spin and iron with spin
in sheared cells, the energy, forces, stress, eigenvalues and magnetization;
the strain derivative and the forces against central differences of the energy
at a fixed basis (the forces before their mean is taken out: the grid makes
r2SCAN feel where the atoms are against it, more than PBE); the real bands of
Gamma and the symmetry of a crystal against the plain path; and what it
refuses."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
SHEAR = np.array([[1.01, 0.02, 0.0], [0.02, 0.98, 0.01], [0.0, 0.01, 1.0]])
TIGHT = dict(density_tolerance=1e-15, energy_tolerance=1e-13, functional="r2scan")


def fcc(a):
    h = a / 2 / BOHR
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


@pytest.mark.parametrize("case", ["Si", "Fe with spin"])
def test_against_pw(case):
    if case == "Si":
        cell, positions, element = (
            fcc(5.431) @ SHEAR,
            [[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]],
            "Si",
        )
        cutoff, smearing, magmoms = 15.0, "fixed", None
    else:
        h = 2.87 / 2 / BOHR
        cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]]) @ SHEAR
        positions, element, cutoff, smearing, magmoms = (
            [[0.0, 0.0, 0.0]],
            "Fe",
            20.0,
            "gaussian",
            [2.5],
        )
    files = {element: espresso.pseudo(f"{element}_std.upf")}
    kpoints, weights = _dft.monkhorst_pack([3] * 3, [0.0, 0.0, 0.0], True)
    qe = espresso.run(cell, positions, [element] * len(positions), files, cutoff, kpoints, weights, smearing,
                      0.01, conv_thr=1e-14, magmoms=magmoms, beta=0.3, extra="input_dft = 'r2scan'",
                      libxc=True)  # fmt: skip
    r = scf.run(cell, np.array(positions), [0] * len(positions), [read_upf(files[element])], cutoff,
                kgrid=(3, 3, 3), smearing=smearing, sigma=0.01, grid=qe["grid"], magmoms=magmoms,
                symmetry=False, **TIGHT)  # fmt: skip
    assert r["converged"]
    assert r["energy"] == pytest.approx(qe["energy"], abs=1e-7)
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=5e-8)
    stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
    np.testing.assert_allclose(stress, qe["stress"], atol=2e-8)
    # the occupied bands, which pw.x converges tightly (the empty ones of
    # smearing more loosely)
    mine, theirs = np.asarray(r["eigenvalues"]), np.asarray(qe["eigenvalues"])
    width = min(mine.shape[-1], theirs.shape[-1])
    occupied = np.asarray(r["occupations"])[..., :width] > 1e-3
    np.testing.assert_allclose(
        mine[..., :width][occupied], theirs[..., :width][occupied], atol=1e-7
    )
    if magmoms is not None:
        assert r["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-7)


def test_against_differences():
    cell = fcc(5.431) @ SHEAR
    positions = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    options = dict(kgrid=(2, 2, 2), symmetry=False, **TIGHT)
    r = scf.run(cell, positions, [0, 0], [pp], 15.0, **options)

    def energy(strain=None, move=None):
        x = positions.copy()
        if move is not None:
            x[0] += np.linalg.solve(cell.T, move)
        strained = cell if strain is None else cell @ (np.eye(3) + strain)
        return scf.run(strained, x, [0, 0], [pp], 15.0, grid=r["grid"], basis_cell=cell, stress=False,
                       **options)["energy"]  # fmt: skip

    step = 1e-4
    fd = np.zeros((3, 3))
    for a, b in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]:
        e = np.zeros((3, 3))
        e[a, b] += 0.5 * step
        e[b, a] += 0.5 * step
        fd[a, b] = fd[b, a] = (energy(strain=e) - energy(strain=-e)) / (2 * step)
    np.testing.assert_allclose(r["strain_derivative"], fd, atol=2e-8)
    # the force on the first atom along x, before the mean of the forces (the
    # net force of the grid) is taken out; to the convergence of the fields of
    # three runs, whose bands start from different random parts
    d = 1e-3
    along = np.array([d, 0.0, 0.0])
    slope = -(energy(move=along) - energy(move=-along)) / (2 * d)
    assert r["forces"][0][0] + r["net_force"][0] == pytest.approx(slope, abs=3e-9)


def test_real_bands_and_symmetry():
    """Silicon in its perfect cell: at Gamma the real bands equal the complex
    ones, stress too; on a mesh, the symmetry of the crystal (its k-points
    and the kinetic energy density made symmetric) equals the plain path."""
    cell = fcc(5.431)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    real = scf.run(
        cell,
        positions,
        [0, 0],
        [pp],
        12.0,
        kgrid=(1, 1, 1),
        gamma=True,
        symmetry=False,
        **TIGHT,
    )
    complex_ = scf.run(cell, positions, [0, 0], [pp], 12.0, kgrid=(1, 1, 1), gamma=False, symmetry=False,
                       **TIGHT)  # fmt: skip
    assert real["energy"] == pytest.approx(complex_["energy"], abs=1e-10)
    # to the convergence of the field, as the bands start from different random parts
    np.testing.assert_allclose(
        real["strain_derivative"], complex_["strain_derivative"], atol=1e-8
    )
    plain = scf.run(
        cell, positions, [0, 0], [pp], 12.0, kgrid=(3, 3, 3), symmetry=False, **TIGHT
    )
    reduced = scf.run(
        cell, positions, [0, 0], [pp], 12.0, kgrid=(3, 3, 3), symmetry=True, **TIGHT
    )
    assert len(reduced["eigenvalues"]) < len(plain["eigenvalues"])  # fewer k-points
    assert reduced["energy"] == pytest.approx(plain["energy"], abs=1e-10)
    np.testing.assert_allclose(
        reduced["strain_derivative"], plain["strain_derivative"], atol=1e-8
    )


def test_what_r2scan_refuses():
    cell = fcc(5.431)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    si = read_upf(espresso.pseudo("Si_std.upf"))
    paw = read_upf(espresso.pseudo("pslibrary/Al.pbe-n-kjpaw_psl.1.0.0.UPF"))
    with pytest.raises(ValueError, match="r2scan takes none of ultrasoft or PAW"):
        scf.run(fcc(4.05), positions[:1], [0], [paw], 12.0, kgrid=(2, 2, 2), **TIGHT)
    with pytest.raises(ValueError, match="r2scan takes none of adaptive_damping"):
        scf.run(
            cell,
            positions,
            [0, 0],
            [si],
            12.0,
            kgrid=(2, 2, 2),
            adaptive_damping=True,
            **TIGHT,
        )
    with pytest.raises(ValueError, match="noncollinear spin"):
        scf.run(cell, positions, [0, 0], [si], 12.0, kgrid=(2, 2, 2), symmetry=False,
                magmoms=[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], **TIGHT)  # fmt: skip


def test_the_calculator():
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.errors import InvalidParameter
    from mdapy.properties.electronic import electronic_structure

    a = 5.431
    silicon = System(np.array([[0.0, 0.0, 0.0], [a / 4, a / 4, a / 4]]),
                     Box(np.array([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])),
                     elements=["Si", "Si"])  # fmt: skip
    files = {"Si": espresso.pseudo("Si_std.upf")}
    dft = DFT(400.0, kpoints=(2, 2, 2), functional="r2scan", pseudopotentials=files)
    result = dft.compute(silicon, ("energy", "forces", "virial"))
    pbe = DFT(400.0, kpoints=(2, 2, 2), pseudopotentials=files).compute(silicon)
    assert result.energy != pytest.approx(pbe.energy, abs=0.1)
    assert dft.last["provenance"]["functional"] == "r2scan"
    # the bands at the density and kinetic energy density of the field
    structure = electronic_structure(silicon, dft)
    gamma = structure.energies([0.0, 0.0, 0.0], bands=4)
    assert gamma.shape == (1, 4) and np.isfinite(gamma).all()
    with pytest.raises(InvalidParameter, match="wave vectors must be"):
        structure.energies([0.0, 0.0])


def test_bands_at_a_fixed_density():
    """One pass of the bands at the density and the kinetic energy density of
    a field gives its eigenvalues; Thomas and Fermi's tau instead does not."""
    cell = fcc(5.431)
    positions = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    options = dict(kgrid=(2, 2, 2), symmetry=False, **TIGHT)
    r = scf.run(cell, positions, [0, 0], [pp], 12.0, **options)
    assert r["kinetic_density"].shape == r["density"].shape
    fixed = dict(options, max_iterations=1, first_tolerance=1e-10, davidson_iterations=300,
                 start_density=r["density"], stress=False)  # fmt: skip
    again = scf.run(
        cell, positions, [0, 0], [pp], 12.0, start_tau=r["kinetic_density"], **fixed
    )
    # the occupied bands, which the field converges tightly
    np.testing.assert_allclose(
        again["eigenvalues"][:, :4], r["eigenvalues"][:, :4], atol=1e-8
    )
    guess = scf.run(cell, positions, [0, 0], [pp], 12.0, **fixed)
    assert np.abs(guess["eigenvalues"][:, :4] - r["eigenvalues"][:, :4]).max() > 1e-4
    with pytest.raises(ValueError, match="first kinetic energy density"):
        scf.run(cell, positions, [0, 0], [pp], 12.0, start_tau=np.zeros(5), **fixed)
