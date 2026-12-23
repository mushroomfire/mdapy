# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""HSE06 on the irreducible k-points of the symmetry on the GPU: the exchange
sums over the whole mesh, the bands of each wave vector the image of those
of its irreducible one (rotated, moved by the fractional translation of the
operation, conjugated by time reversal). Against the whole mesh without
symmetry: silicon in the diamond structure, whose operations hold
fractional translations, the energy, the levels and the strain derivative;
silicon with an atom moved along [111], the forces; a crystal of triplet O2,
with spin. On the processor, the images of the mesh."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

BOHR = 0.529177210903
DIAMOND = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])


def silicon():
    a = 5.431 / BOHR
    return 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])


def test_the_images_of_the_mesh():
    """Each wave vector of the mesh is s R^T k + G0 of its irreducible k."""
    full = np.stack(np.meshgrid(*[np.arange(3) / 3] * 3, indexing="ij"), -1).reshape(
        -1, 3
    )
    arguments = dict(symmetry=True, basis_cell=None, magmoms=None, spin_orbit=False, cell=silicon(),
                     positions=DIAMOND, kinds=[0, 0])  # fmt: skip
    mesh = scf._exchange_mesh(arguments, full)
    first = np.unique(mesh["owner_index"])
    k = full[first][mesh["owner"]]
    r = mesh["rotation"].reshape(-1, 3, 3)
    image = mesh["sign"][:, None] * np.einsum("qji,qj->qi", r, k) + mesh["shift"]
    np.testing.assert_allclose(image, full, atol=1e-12)
    assert len(first) < len(full) and np.abs(mesh["translation"]).max() > 0.1
    # each irreducible k-point is its own image by the identity
    assert (mesh["sign"][first] == 1).all() and not mesh["shift"][first].any()
    assert scf._exchange_mesh(dict(arguments, symmetry=False), full) is None
    # spinors take the whole mesh: their images are not those of bands of one component
    assert scf._exchange_mesh(dict(arguments, spin_orbit=True), full) is None
    assert (
        scf._exchange_mesh(dict(arguments, magmoms=[[0.0, 0.0, 1.0]] * 2), full) is None
    )


def with_and_without(*args, **options):
    gpu.device()
    a, b = (
        scf.run(*args, functional="hse", symmetry=s, **options) for s in (True, False)
    )
    assert a["converged"] and b["converged"]
    assert a["operations"] > 1 and b["operations"] == 1
    assert len(a["kpoints"]) < len(b["kpoints"])
    return a, b


def test_silicon():
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    # the strain derivative is of first order in the bands, off by some 1e-8
    # at a residual of 1e-15, by 1e-11 where both runs are at 1e-16
    a, b = with_and_without(silicon(), DIAMOND, [0, 0], [pp], 10.0, kgrid=(3, 3, 3), stress=True,
                            energy_tolerance=1e-12, density_tolerance=1e-15)  # fmt: skip
    print(f"\nSi: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} k-points, "
          f"E {a['energy'] - b['energy']:.1e} Ha, exchange {a['exchange_energy'] - b['exchange_energy']:.1e}, "
          f"strain derivative {np.abs(a['strain_derivative'] - b['strain_derivative']).max():.1e}")  # fmt: skip
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-10)
    # the exact exchange is not stationary in the bands: first order in their
    # convergence, 1e-10 apart on one GPU, 2e-10 on another
    assert a["exchange_energy"] == pytest.approx(b["exchange_energy"], abs=1e-9)
    np.testing.assert_allclose(
        a["strain_derivative"], b["strain_derivative"], atol=1e-8
    )
    # the levels of every k-point of the mesh: those of its irreducible one
    full = np.asarray(b["kpoints"])
    mesh = scf._exchange_mesh(dict(symmetry=True, basis_cell=None, magmoms=None, spin_orbit=False, cell=silicon(),
                                   positions=DIAMOND, kinds=[0, 0]), full)  # fmt: skip
    ours = np.asarray(a["eigenvalues"]).reshape(len(a["kpoints"]), -1)[mesh["owner"]]
    whole = np.asarray(b["eigenvalues"]).reshape(len(full), -1)
    np.testing.assert_allclose(ours[:, :4], whole[:, :4], atol=1e-8)


def test_silicon_moved_along_111():
    """An atom moved along [111]: the operations of C3v, the forces along it."""
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    positions = DIAMOND + [0.01, 0.01, 0.01]
    positions[0] = 0.0
    a, b = with_and_without(silicon(), positions, [0, 0], [pp], 10.0, kgrid=(3, 3, 3), stress=False,
                            energy_tolerance=1e-12, density_tolerance=1e-14)  # fmt: skip
    print(f"\nSi moved: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} "
          f"k-points, E {a['energy'] - b['energy']:.1e} Ha, forces "
          f"{np.abs(a['forces'] - b['forces']).max():.1e} of {np.abs(b['forces']).max():.1e}")  # fmt: skip
    assert np.abs(b["forces"]).max() > 1e-3
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-10)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-8)


def test_oxygen_with_spin():
    """Triplet O2 in an orthorhombic cell, the molecule along x: the mirror
    planes of the cell and time reversal reduce the mesh of three along x;
    each spin's exchange with itself."""
    cell = np.diag([6.5, 7.0, 7.5])
    positions = np.array([[0.4, 0.5, 0.5], [0.4 + 2.28 / 6.5, 0.5, 0.5]])
    pp = read_upf(espresso.pseudo("O_std.upf"))
    a, b = with_and_without(cell, positions, [0, 0], [pp], 30.0, kgrid=(3, 1, 1), magmoms=[1.0, 1.0],
                            smearing="gaussian", sigma=0.005, stress=False, energy_tolerance=1e-11,
                            density_tolerance=1e-14)  # fmt: skip
    print(f"\nO2: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} k-points, "
          f"E {a['energy'] - b['energy']:.1e} Ha, M {a['magnetization'] - b['magnetization']:.1e}")  # fmt: skip
    assert abs(b["magnetization"]) > 1.0
    # the outer loop of the hybrid ends at 1e-11 a step: 1e-10 apart
    assert a["energy"] == pytest.approx(b["energy"], abs=5e-10)
    assert a["magnetization"] == pytest.approx(b["magnetization"], abs=1e-8)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-8)
