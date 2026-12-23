# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The fields of the electronic structure on the grid: the density, the
magnetization, the electrostatic potential, the kinetic energy density and
the electron localization function against pp.x 7.6 run live after pw.x on
the same input (plot_num 0, 6, 11, 22 and 8), point by point on the same
grid, silicon and iron with spin; the density integrates to the valence
electrons and the magnetization to that of the field. Without a GPU, a
VolumetricField of a Gaussian: its integral and the surface where it crosses
a level, around its center."""

import math

import numpy as np
import pytest

import mdapy
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import VolumetricField, electronic_structure

from dft import espresso, gpu

BOHR = 0.529177210903
HARTREE = 27.211386245988
RY = HARTREE / 2


def test_a_gaussian_field():
    box = mdapy.Box(
        [[8.0, 0.0, 0.0], [1.0, 7.0, 0.0], [0.5, 0.5, 9.0]], origin=[1.0, -2.0, 0.5]
    )
    counts = (40, 36, 44)
    frac = np.stack(np.meshgrid(*[np.arange(n) / n for n in counts], indexing="ij"), -1)
    center = np.array([0.4, 0.55, 0.5])
    # periodic: the Gaussian and its images in the cells around
    values = np.zeros(counts)
    for shift in np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(
        -1, 3
    ):
        apart = (frac - center + shift) @ box.matrix
        values += np.exp(-np.square(apart).sum(-1) / (2 * 0.8**2))
    values *= 3.0 / (2 * math.pi * 0.8**2) ** 1.5
    field = VolumetricField(values=values, box=box, unit="e/Å^3")
    assert field.integral() == pytest.approx(3.0, rel=1e-6)
    assert not field.values.flags.writeable
    # a sphere around the center, of the radius where the Gaussian has the level
    level = 0.05
    mesh = field.isosurface(level)
    vertices = np.asarray(mesh.vertices)
    middle = box.origin + center @ box.matrix
    np.testing.assert_allclose(vertices.mean(axis=0), middle, atol=0.02)
    radius = 0.8 * math.sqrt(2 * math.log(3.0 / (2 * math.pi * 0.64) ** 1.5 / level))
    distances = np.linalg.norm(vertices - middle, axis=1)
    np.testing.assert_allclose(distances, radius, atol=0.05)


@pytest.fixture(scope="module")
def silicon():
    _dft = gpu.device()
    from mdapy.calculators import DFT

    file = espresso.pseudo("Si_std.upf")
    h = 5.431 / 2
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    fractions = np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])
    system = mdapy.System(fractions @ cell, mdapy.Box(cell), elements=["Si", "Si"])
    dft = DFT(encut=12 * HARTREE, kpoints=(2, 2, 2), smearing="fixed", functional="pbe_pw",
              tolerance=1e-10, pseudopotentials={"Si": file}, symmetry=False)  # fmt: skip
    structure = electronic_structure(system, dft)
    kpoints, weights = _dft.monkhorst_pack([2, 2, 2], [0.0, 0.0, 0.0], True)
    qe = espresso.run(cell / BOHR, fractions, ["Si", "Si"], {"Si": file}, 12.0, kpoints,
                      weights, conv_thr=1e-14, plots=(0, 11, 8, 22))  # fmt: skip
    assert dft.last["grid"] == qe["grid"]
    return structure, qe


def test_silicon_against_pp(silicon):
    structure, qe = silicon
    density = structure.density()
    assert density.values.shape == qe["plots"][0].shape and density.unit == "e/Å^3"
    worst = np.abs(density.values * BOHR**3 - qe["plots"][0]).max()
    print(
        f"\nSi density: max |n - n_QE| = {worst:.1e} e/bohr^3 of {qe['plots'][0].max():.3f}"
    )
    # the two fields to their own tolerances
    assert worst < 1e-7
    assert density.integral() == pytest.approx(8.0, abs=1e-8)
    potential = structure.electrostatic_potential()
    reference = qe["plots"][11] * RY
    worst = np.abs(potential.values - reference).max()
    print(
        f"Si potential: max |V - V_QE| = {worst:.1e} eV over {np.ptp(reference):.1f} eV"
    )
    assert worst < 1e-5 and potential.unit == "eV"
    with pytest.raises(InvalidParameter, match="no spin"):
        structure.magnetization()


def test_silicon_kinetic_density_and_elf_against_pp(silicon):
    structure, qe = silicon
    tau = structure.kinetic_energy_density()
    # pp.x's sum of f |grad psi|^2 in Ry per bohr^3, twice ours in hartree
    reference = qe["plots"][22] / 2 * HARTREE / BOHR**3
    worst = np.abs(tau.values - reference).max()
    print(f"\nSi tau: max |t - t_QE| = {worst:.1e} eV/Å^3 of {reference.max():.2f}")
    assert worst < 1e-6 * reference.max() and tau.unit == "eV/Å^3"
    elf = structure.elf()
    worst = np.abs(elf.values - qe["plots"][8]).max()
    print(f"Si ELF: max |ELF - ELF_QE| = {worst:.1e}")
    assert worst < 1e-6 and 0.0 <= elf.values.min() and elf.values.max() <= 1.0


@pytest.mark.parametrize("symmetry", [True, False])
def test_kinetic_density_on_two_grids(symmetry):
    """With PAW the bands are on a coarser grid than the density: their kinetic
    energy density is on that of the density, and the same as with the bands on
    the finer grid, as it has no component beyond twice their cutoff."""
    gpu.device()
    from mdapy.calculators._dft import scf
    from mdapy.calculators._dft.upf import read_upf

    h = 5.431 / 2 / BOHR
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    x = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    pp = read_upf(espresso.pseudo("pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF"))
    options = dict(kgrid=(2, 2, 2), density_cutoff=96.0, density_tolerance=1e-12,
                   energy_tolerance=1e-10, kinetic=True, symmetry=symmetry)  # fmt: skip
    two = scf.run(cell, x, [0, 0], [pp], 12.0, **options)
    one = scf.run(cell, x, [0, 0], [pp], 12.0, grid=two["grid"], smooth_grid=two["grid"], **options)  # fmt: skip
    tau, expected = two["kinetic_density"], one["kinetic_density"]
    assert tau.shape == expected.shape == two["density"].shape
    print(f"\ntwo grids: max |t - t_1| = {np.abs(tau - expected).max():.1e} of {expected.max():.3f}")  # fmt: skip
    np.testing.assert_allclose(tau, expected, atol=1e-6 * expected.max())


@pytest.mark.parametrize(
    "file, cutoffs",
    [
        ("Si_std.upf", (14.0, 56.0)),
        ("pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF", (12.0, 96.0)),
        ("pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF", (12.0, 96.0)),
    ],
    ids=["norm-conserving", "ultrasoft", "PAW"],
)
def test_the_potential_at_the_atoms(file, cutoffs):
    """The same at the two atoms of silicon, which an inversion exchanges, and
    after a step between the points of the grid, with each kind of
    pseudopotential; without the average as well."""
    gpu.device()
    from mdapy.calculators import DFT

    path = espresso.pseudo(file)
    h = 5.431 / 2
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    found = []
    for step in ([0.0, 0.0, 0.0], [0.013, 0.031, -0.022]):
        x = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) + step
        system = mdapy.System(x @ cell, mdapy.Box(cell), elements=["Si", "Si"])
        dft = DFT(encut=cutoffs[0] * HARTREE, ecutrho=cutoffs[1] * HARTREE,
                  kpoints=(2, 2, 2), smearing="fixed", tolerance=1e-9,
                  pseudopotentials={"Si": path}, symmetry=False)  # fmt: skip
        potential = electronic_structure(system, dft).electrostatic_potential()
        found += [potential.at(system["positions"], w) for w in (0.5, 0.0)]
    still, moved = np.array(found[:2]), np.array(found[2:])
    print(f"\n{file}: {still[0, 0]:.4f} eV, between the atoms "
          f"{np.abs(np.ptp(still, axis=1)).max():.1e}, after a step "
          f"{np.abs(moved - still).max():.1e} eV")  # fmt: skip
    assert np.ptp(still, axis=1).max() < 1e-5
    # but for what the exchange-correlation energy on the grid feels of the step
    assert np.abs(moved - still).max() < 1e-3


def test_iron_magnetization_against_pp():
    _dft = gpu.device()
    from mdapy.calculators import DFT

    file = espresso.pseudo("Fe_std.upf")
    h = 2.87 / 2
    cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]])
    system = mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])
    dft = DFT(encut=25 * HARTREE, kpoints=(3, 3, 3), smearing="gaussian", sigma=0.01 * HARTREE,
              functional="pbe_pw", tolerance=1e-10, pseudopotentials={"Fe": file},
              magmoms={"Fe": 2.5}, symmetry=False)  # fmt: skip
    structure = electronic_structure(system, dft)
    kpoints, weights = _dft.monkhorst_pack([3, 3, 3], [0.0, 0.0, 0.0], True)
    qe = espresso.run(cell / BOHR, [[0.0, 0.0, 0.0]], ["Fe"], {"Fe": file}, 25.0, kpoints,
                      weights, "gaussian", 0.01, conv_thr=1e-14, magmoms=[2.5], beta=0.3,
                      maxstep=300, plots=(6, 8, 22))  # fmt: skip
    assert dft.last["grid"] == qe["grid"]
    m = structure.magnetization()
    worst = np.abs(m.values * BOHR**3 - qe["plots"][6]).max()
    print(f"\nFe magnetization: max |m - m_QE| = {worst:.1e} muB/bohr^3")
    # QE's spin-polarized PBE takes a rounded constant (test_spin.py)
    assert worst < 1e-7 and m.unit == "muB/Å^3"
    assert m.integral() == pytest.approx(dft.last["magnetization"], abs=1e-8)
    # both spins: the kinetic energy density and the ELF of the two
    tau = structure.kinetic_energy_density().values
    reference = qe["plots"][22] / 2 * HARTREE / BOHR**3
    print(
        f"Fe tau: max |t - t_QE| = {np.abs(tau - reference).max():.1e} eV/Å^3 of {reference.max():.0f}"
    )
    assert np.abs(tau - reference).max() < 1e-6 * reference.max()
    elf = structure.elf().values
    print(f"Fe ELF: max |ELF - ELF_QE| = {np.abs(elf - qe['plots'][8]).max():.1e}")
    assert np.abs(elf - qe["plots"][8]).max() < 1e-6


def test_a_field_at_points():
    """A sum of waves, between the points of the grid and in a cell without right
    angles: each goes down by exp(-width^2 G^2 / 2), whatever the grid."""
    box = mdapy.Box(
        [[4.0, 0, 0], [1.0, 5.0, 0], [-0.5, 0.8, 6.0]], origin=[1.0, 2.0, -1.0]
    )
    waves = np.array([[0, 0, 0], [1, 0, 0], [-1, 2, 1], [0, 3, -2]])
    sizes, phases = [0.7, 1.0, -0.4, 0.2], [0.0, 0.3, 1.1, -2.0]
    reciprocal = 2 * np.pi * np.linalg.inv(box.matrix).T

    def exact(x, width):
        g = waves @ reciprocal
        down = np.exp(-0.5 * width**2 * (g**2).sum(axis=1))
        return np.cos((x - box.origin) @ g.T + phases) @ (sizes * down)

    points = np.random.default_rng(0).uniform(-9, 9, (7, 3))
    for shape in ((8, 9, 10), (7, 12, 5)):
        n = np.stack(np.meshgrid(*(np.arange(k) / k for k in shape), indexing="ij"), -1)
        values = exact(n @ box.matrix + box.origin, 0.0)
        field = VolumetricField(values=values, box=box, unit="eV")
        for width in (0.0, 0.5, 1.3):
            np.testing.assert_allclose(
                field.at(points, width), exact(points, width), atol=1e-13
            )
        assert field.at(points)[0] == pytest.approx(exact(points, 0.5)[0])
        assert field.at([[1.0, 2.0, -1.0]], 0)[0] == pytest.approx(values[0, 0, 0])
    with pytest.raises(InvalidParameter, match="positions are"):
        field.at([0.0, 0.0, 0.0])
    with pytest.raises(InvalidParameter, match="width must be 0 or more"):
        field.at(points, -1.0)
