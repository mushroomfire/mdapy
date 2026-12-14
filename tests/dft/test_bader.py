# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Bader's partition. Without a GPU, of two Gaussians of one width, whose
basins meet on the plane through the saddle across their axis: the electrons
of each against error functions, converging as the grid is refined, in an
orthogonal cell and in a skewed one, and the same in another basis of the
same grid; a moment shared likewise; every electron in a basin or the vacuum;
a maximum away from the atoms reported and given to the nearest; the faces of
the cell of a point of the grid."""

import math

import numpy as np
import pytest

from mdapy.calculators._dft import bader

from dft import critic2, espresso, gpu

L, T, WIDTH = 8.0, 6.0, 0.6
CENTERS = np.array([[2.5, T / 2, T / 2], [5.0, T / 2, T / 2]])
AMOUNTS = (3.0, 1.0)


def _gaussians(cell, grid, centers=CENTERS, amounts=AMOUNTS):
    """Gaussians of WIDTH at centers (bohr) on the grid of the cell, with
    their periodic images."""
    inverse = np.linalg.inv(cell)
    points = np.stack(np.meshgrid(*[np.arange(n) / n for n in grid], indexing="ij"), -1)
    images = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    out = np.zeros(grid)
    for q, c in zip(amounts, centers):
        f = points - c @ inverse
        f -= np.round(f)
        for image in images:
            d = (f + image) @ cell
            out += q * np.exp(-(d * d).sum(-1) / (2 * WIDTH**2))
    return out / (2 * math.pi * WIDTH**2) ** 1.5


def _exact(amounts=AMOUNTS):
    """Of Gaussians of amounts at CENTERS, what is in the basin of the first
    of the density: between the minima of the profile of the density along x,
    the planes of zero flux, in the periodic cell."""
    x = np.linspace(0.0, L, 400001)
    density = [
        (q, c[0] + k * L) for q, c in zip(AMOUNTS, CENTERS) for k in range(-2, 3)
    ]
    terms = [(q, c[0] + k * L) for q, c in zip(amounts, CENTERS) for k in range(-2, 3)]
    profile = sum(q * np.exp(-((x - c) ** 2) / (2 * WIDTH**2)) for q, c in density)
    a, b = CENTERS[0, 0], CENTERS[1, 0]
    left = x[np.argmin(np.where(x > b, profile, np.inf))] - L
    right = x[np.argmin(np.where((x > a) & (x < b), profile, np.inf))]

    def cdf(u):
        return 0.5 * (1.0 + math.erf(u / math.sqrt(2.0)))

    return sum(
        q * (cdf((right - c) / WIDTH) - cdf((left - c) / WIDTH)) for q, c in terms
    )


@pytest.mark.parametrize(
    "cell", [np.diag([L, T, T]), np.array([[L, 0, 0], [0, T, 0], [L, T, T]])]
)
def test_two_gaussians(cell):
    exact = _exact()
    errors = []
    for grid in ((64, 48, 48), (128, 96, 96)):
        rho = _gaussians(cell, grid)
        found = bader.partition(
            rho, rho[None], cell, CENTERS @ np.linalg.inv(cell) % 1.0, vacuum=-1.0
        )
        total = rho.sum() * abs(np.linalg.det(cell)) / rho.size
        np.testing.assert_allclose(found["sums"][:, 0].sum(), total, atol=1e-12)
        assert found["volumes"].sum() == pytest.approx(
            abs(np.linalg.det(cell)), rel=1e-12
        )
        assert len(found["nonnuclear"]) == 0
        errors.append(abs(found["sums"][0, 0] - exact))
    print(f"\nthe first basin, {exact:.6f} electrons: errors {errors}")
    # the error falls at least three times for half the spacing
    assert errors[1] < 5e-4 and errors[0] > 3.0 * errors[1]


def test_another_basis_of_the_grid_gives_the_same_basins():
    grid = (64, 48, 48)
    first = np.diag([L, T, T])
    other = np.array([[L, 0, 0], [0, T, 0], [0, T, T]])  # the same points
    found = []
    for cell in (first, other):
        rho = _gaussians(cell, grid)
        found.append(
            bader.partition(rho, rho[None], cell, CENTERS @ np.linalg.inv(cell) % 1.0)
        )
    np.testing.assert_allclose(found[0]["sums"], found[1]["sums"], atol=1e-12)


def test_a_moment_shared_with_the_basins():
    cell, grid = np.diag([L, T, T]), (96, 72, 72)
    rho = _gaussians(cell, grid)
    # a moment of 0.5 on the first Gaussian and -0.25 on the second, of the
    # same shape: its basins split it as they split the density
    moment = _gaussians(cell, grid, amounts=(0.5, -0.25))
    found = bader.partition(rho, np.array([rho, moment]), cell, CENTERS / [L, T, T])
    expected = _exact(amounts=(0.5, -0.25))
    assert found["sums"][0, 1] == pytest.approx(expected, abs=5e-4)
    total = moment.sum() * L * T * T / moment.size
    # every bit of it in a basin or the vacuum
    found_total = found["sums"][:, 1].sum() + found["vacuum"][1]
    assert found_total == pytest.approx(total, abs=1e-12)


def test_the_vacuum_and_a_maximum_away_from_the_atoms():
    cell, grid = np.diag([L, T, T]), (64, 48, 48)
    centers = np.vstack([CENTERS, [[4.25, T / 2 + 2.0, T / 2]]])
    rho = _gaussians(cell, grid, centers=centers, amounts=(3.0, 1.0, 0.5))
    found = bader.partition(rho, rho[None], cell, CENTERS / [L, T, T], vacuum=1e-4)
    # the third maximum, 2 bohr from the axis, is reported; its basin goes to
    # the nearest atom, the second
    np.testing.assert_allclose(
        found["nonnuclear"], [[4.25 / L, (T / 2 + 2.0) / T, 0.5]], atol=1e-12
    )
    assert found["sums"][1, 0] > 1.2
    # what is below the vacuum is in no basin, and nothing is lost
    point = L * T * T / rho.size
    assert found["vacuum_volume"] == pytest.approx(np.count_nonzero(rho < 1e-4) * point)
    assert found["vacuum"][0] == pytest.approx(rho[rho < 1e-4].sum() * point)
    assert found["sums"][:, 0].sum() + found["vacuum"][0] == pytest.approx(
        rho.sum() * point
    )


def test_the_faces_of_the_cell_of_a_point():
    offsets, weights = bader.grid_neighbors(np.diag([2.0, 3.0, 4.0]), (20, 20, 40))
    # steps of 0.1, 0.15 and 0.1: area over distance of each face
    expected = {
        (1, 0, 0): 0.15 * 0.1 / 0.1,
        (0, 1, 0): 0.1 * 0.1 / 0.15,
        (0, 0, 1): 0.1 * 0.15 / 0.1,
    }
    assert len(offsets) == 6
    for offset, weight in zip(map(tuple, offsets), weights):
        key = tuple(abs(o) for o in offset)
        assert weight == pytest.approx(expected[key])
    skewed = np.array([[1.0, 0.0, 0.0], [0.5, 0.9, 0.0], [0.2, 0.3, 1.4]])
    offsets, weights = bader.grid_neighbors(skewed, (10, 10, 10))
    step = skewed / 10
    distances = np.linalg.norm(offsets @ step, axis=1)
    # the pyramids on the faces fill the cell: sum a d / 6 = its volume
    assert (weights * distances**2).sum() / 6 == pytest.approx(abs(np.linalg.det(step)))
    assert len(offsets) == 14


def test_the_charges_of_a_field_with_cores():
    cell, grid = np.diag([L, T, T]), (64, 48, 48)
    fractions = CENTERS / [L, T, T]
    up = _gaussians(cell, grid, amounts=(2.0, 0.4))
    down = _gaussians(cell, grid, amounts=(1.0, 0.6))
    # narrow cores of 2 electrons on each atom, on the Miller indices of the
    # box, per unit volume of the cell
    m = np.stack(
        np.meshgrid(*[np.fft.fftfreq(n, 1.0 / n) for n in grid], indexing="ij"), -1
    )
    miller = m.reshape(-1, 3).astype(np.int32)
    g2 = np.square(miller @ (2 * math.pi * np.linalg.inv(cell).T)).sum(axis=1)
    core = 2.0 * np.exp(-g2 * 0.3**2 / 2) / np.prod(np.diag(cell))
    core_f = np.array([core, core])
    valence = np.array([4.0, 2.0])
    found = bader.analyze(
        np.array([up, down]), cell, fractions, [0, 1], valence, miller, core_f
    )
    # the same partition on the reference with the cores made in real space
    width = 0.3
    reference = up + down
    for c in CENTERS:
        d = (
            np.stack(np.meshgrid(*[np.arange(n) / n for n in grid], indexing="ij"), -1)
            @ cell
            - c
        )
        d -= np.round(d / np.diag(cell)) * np.diag(cell)
        reference += (
            2.0
            * np.exp(-(d * d).sum(-1) / (2 * width**2))
            / (2 * math.pi * width**2) ** 1.5
        )
    expected = bader.partition(
        reference, np.array([up + down, up - down]), cell, fractions
    )
    np.testing.assert_allclose(
        found["charges"], valence - expected["sums"][:, 0], atol=1e-9
    )
    np.testing.assert_allclose(found["moments"], expected["sums"][:, 1], atol=1e-9)
    np.testing.assert_allclose(found["volumes"], expected["volumes"], atol=1e-9)
    assert found["vacuum_electrons"] == pytest.approx(expected["vacuum"][0])
    # spinors (n, mx, my, mz), the magnetization along an axis: the same
    # charges, the moments along it; without magnetization none
    axis = np.array([0.6, 0.0, 0.8])
    turned = np.array([up + down, *(a * (up - down) for a in axis)])
    spinors = bader.analyze(turned, cell, fractions, [0, 1], valence, miller, core_f)
    np.testing.assert_allclose(spinors["charges"], found["charges"], atol=1e-12)
    np.testing.assert_allclose(
        spinors["moments"], found["moments"][:, None] * axis, atol=1e-12
    )
    turned[1:] = 0.0
    unmagnetized = bader.analyze(
        turned, cell, fractions, [0, 1], valence, miller, core_f
    )
    assert unmagnetized["moments"] is None
    np.testing.assert_allclose(unmagnetized["charges"], found["charges"], atol=1e-12)
    # without spin and without cores
    plain = bader.analyze(up + down, cell, fractions, [0, 1], valence)
    assert plain["moments"] is None
    alone = bader.partition(up + down, (up + down)[None], cell, fractions)
    np.testing.assert_allclose(
        plain["charges"], valence - alone["sums"][:, 0], atol=1e-12
    )


@pytest.mark.parametrize(
    ("cell", "tolerance"),
    [(np.diag([L, T, T]), 1e-8), (np.array([[L, 0, 0], [0, T, 0], [L, T, T]]), 2e-5)],
)
def test_against_critic2(cell, tolerance):
    grid = (64, 48, 48)
    rho = _gaussians(cell, grid)
    ours = bader.partition(
        rho, rho[None], cell, CENTERS @ np.linalg.inv(cell) % 1.0, vacuum=-1.0
    )
    volumes, electrons = critic2.yt(rho, rho, cell, [1, 1], CENTERS)
    print(f"\nagainst critic2's YT: {np.abs(ours['sums'][:, 0] - electrons).max():.1e} electrons, "
          f"{np.abs(ours['volumes'] - volumes).max():.1e} bohr^3")  # fmt: skip
    np.testing.assert_allclose(
        ours["sums"][:, 0], electrons, rtol=0, atol=tolerance * 4
    )
    np.testing.assert_allclose(ours["volumes"], volumes, rtol=10 * tolerance)


# -- with a GPU ---------------------------------------------------------------

BOHR = 0.529177210903
HARTREE = 27.211386245988


def test_silicon_carbide():
    _dft = gpu.device()
    from mdapy.build import build_crystal
    from mdapy.calculators import DFT
    from mdapy.calculators._dft import scf
    from mdapy.properties.electronic import BaderResult, electronic_structure

    files = {"Si": espresso.pseudo("Si_std.upf"), "C": espresso.pseudo("C_std.upf")}
    system = build_crystal("zincblende", 4.36, elements=["Si", "C"])
    dft = DFT(30 * HARTREE, kpoints=(2, 2, 2), smearing="fixed", pseudopotentials=files,
              tolerance=1e-8, bader=True)  # fmt: skip
    result = dft.compute(system)
    structure = electronic_structure(system, dft)
    found = structure.bader()
    assert isinstance(found, BaderResult) and found.moments is None
    np.testing.assert_allclose(
        result.per_atom["bader_charge"], found.charges, atol=1e-10
    )
    np.testing.assert_allclose(dft.last["bader_volumes"], found.volumes, atol=1e-10)
    # of each computation and of the electronic structure the same columns
    ours, theirs = result.attach(system), system.with_columns(found)
    for name in ("bader_charge", "bader_volume"):
        np.testing.assert_allclose(ours[name], theirs[name], atol=1e-10)
    print(f"\nSiC: charges {found.charges[[0, 2]]}, volumes {found.volumes[[0, 2]]} Å³")
    # silicon gives carbon its electrons; the atoms of a kind alike; a
    # neutral cell without vacuum
    si = np.array(system.table["element"].to_list()) == "Si"
    assert (found.charges[si] > 2.0).all() and (found.charges[~si] < -2.0).all()
    np.testing.assert_allclose(found.charges[si], found.charges[si][0], atol=1e-6)
    assert found.charges.sum() == pytest.approx(0.0, abs=1e-6)
    assert found.volumes.sum() == pytest.approx(system.box.volume, rel=1e-12)
    assert found.vacuum_volume == 0.0 and len(found.nonnuclear) == 0
    # critic2's YT on the same field and reference, the cores made apart on the GPU
    cell = system.box.matrix / BOHR
    grid = dft.last["grid"]
    fractions = system.box.to_fractional(system["positions"]) % 1.0
    rho = np.asarray(dft._fixed_density(system)["density"])
    from mdapy.calculators._dft.upf import read_upf

    pseudos = [read_upf(files["Si"]), read_upf(files["C"])]
    kinds = np.array([0 if s else 1 for s in si], dtype=np.int32)
    miller, _, _, _ = _dft.sphere(cell, [0.0, 0.0, 0.0], 4 * 30.0, tuple(grid))
    core = _dft.structure_sum(np.ascontiguousarray(miller, dtype=np.int32), fractions, kinds,
                              np.ones(len(kinds)), np.ascontiguousarray(scf.form_factors(cell, pseudos, miller)[1]))  # fmt: skip
    box = np.zeros(tuple(grid), dtype=complex)
    box[tuple(np.mod(miller, grid).T)] = core
    reference = rho + np.fft.ifftn(box).real * box.size
    volumes, electrons = critic2.yt(
        reference, rho, cell, [14 if s else 6 for s in si], fractions @ cell
    )
    theirs = 4.0 - electrons
    print(f"against critic2's YT: {np.abs(found.charges - theirs).max():.1e} e, "
          f"{np.abs(found.volumes / BOHR**3 - volumes).max():.1e} bohr^3")  # fmt: skip
    np.testing.assert_allclose(found.charges, theirs, atol=5e-8)
    np.testing.assert_allclose(found.volumes / BOHR**3, volumes, rtol=1e-8)


def test_iron_with_spin():
    gpu.device()
    from mdapy.build import build_crystal
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    system = build_crystal("bcc", 2.83, elements="Fe")
    dft = DFT(1100.0, kpoints=(4, 4, 4), smearing="gaussian", sigma=0.1,
              pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")}, magmoms={"Fe": 2.5},
              bader=True)  # fmt: skip
    result = dft.compute(system)
    found = electronic_structure(system, dft).bader()
    print(f"\nFe: moments {found.moments}, charges {found.charges}")
    # the moments add up to the magnetization, the two atoms alike
    assert found.moments.sum() == pytest.approx(dft.last["magnetization"], abs=1e-6)
    assert found.moments[0] == pytest.approx(found.moments[1], abs=1e-6)
    np.testing.assert_allclose(found.charges, 0.0, atol=1e-6)
    np.testing.assert_allclose(
        result.per_atom["bader_moment"], dft.last["bader_moments"]
    )
    np.testing.assert_array_equal(
        system.with_columns(found)["bader_moment"], found.moments
    )
