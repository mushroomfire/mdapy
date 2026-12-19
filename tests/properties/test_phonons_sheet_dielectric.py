# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The non-analytic correction of a polar sheet, Phonons.with_dielectric of
a sheet: against the exact dynamical matrix of a sheet of springs and point
dipoles, the dipoles summed over the whole lattice by Ewald's method (erf and
erfc, independent of the Gaussian the correction takes), from the force
constants of its supercell; no splitting at Γ, and the longitudinal optical
branch rising from it as first-order perturbation gives it, screened by the
sheet; the height of the box and the dielectric tensor of that height; the
group velocities against differences of the frequencies."""

import math

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.properties._phonons import _NAC_FACTOR, _THZ, Phonons, _lattice_points

A = 2.5
HEIGHT = 15.0
PLANE = np.array(
    [[A, 0.0, 0.0], [-A / 2, A * math.sqrt(3) / 2, 0.0], [0.0, 0.0, HEIGHT]]
)
FRACTIONAL = np.array([[0.0, 0.0, 0.5], [1 / 3, 2 / 3, 0.5]])
MASSES = np.array([10.81, 14.007])
MATRIX = np.diag([6, 6, 1])
# charges of fields in the plane only, the sum rule exact
BORN = np.array([np.diag([1.5, 1.5, 0.0]), -np.diag([1.5, 1.5, 0.0])])
LENGTH = 7.6  # Å, the screening length of the sheet


def epsilon(height, length=LENGTH):
    """The dielectric tensor of the sheet in a periodic box of this height."""
    return np.diag([1 + 2 * length / height, 1 + 2 * length / height, 1.3])


def springs(q):
    """(2, 2, 3, 3) the dynamical matrix of harmonic springs between the atoms
    of the sheet closer than 4 Å, not mass-weighted, eV/Å², at the Cartesian q
    (with 2 pi, 1/Å): the acoustic sum rule exact."""
    radial = 30 * np.array([[2.0, 5.0], [5.0, 3.0]])
    tangential = 30 * np.array([[0.3, 0.6], [0.6, 0.4]])
    out = np.zeros((2, 2, 3, 3), dtype=complex)
    positions = FRACTIONAL @ PLANE
    shifts = np.stack(
        np.meshgrid(np.arange(-3, 4), np.arange(-3, 4), [0], indexing="ij"), -1
    )
    shifts = shifts.reshape(-1, 3) @ PLANE
    for i in range(2):
        for j in range(2):
            for shift in shifts:
                d = positions[j] + shift - positions[i]
                r = np.linalg.norm(d)
                if 1e-8 < r < 4.0:
                    u = d / r
                    k = np.exp(-r) * (radial[i, j] * np.outer(u, u)
                                      + tangential[i, j] * (np.eye(3) - np.outer(u, u)))  # fmt: skip
                    out[i, j] -= k * np.exp(1j * q @ d)
                    out[i, i] += k
    return out


def _hessians(d, f1, f2):
    """(R, 2, 2) the in-plane Hessians of a radial f at d (R, 2), from f'(r)
    and f''(r) there."""
    r = np.linalg.norm(d, axis=1)
    u = d / r[:, None]
    outer = u[:, :, None] * u[:, None, :]
    return f2(r)[:, None, None] * outer + (f1(r) / r)[:, None, None] * (
        np.eye(2) - outer
    )


def dipoles(q, screen=0.9):
    """(2, 2, 3, 3) the dynamical matrix, not mass-weighted, eV/Å², of point
    dipoles Z u of the atoms, of energy -p_i grad grad (1/r) p_j, summed over
    the lattice at the Cartesian q (with 2 pi, 1/Å) by Ewald's method with
    erf(L r) / r in reciprocal space (2 pi / A sum_G K K erfc(|K| / 2L) / |K|)
    and erfc(L r) / r in real space, the acoustic sum rule exact."""
    erfc = np.vectorize(math.erfc)

    def gauss(r):
        return 2 * screen / math.sqrt(math.pi) * np.exp(-((screen * r) ** 2))

    # f = erfc(L r) / r: f' = -(g r + erfc) / r^2, f'' = 2 L^2 g + 2 (g r + erfc) / r^3
    def f1(r):
        return -(gauss(r) * r + erfc(screen * r)) / r**2

    def f2(r):
        return 2 * screen**2 * gauss(r) + 2 * (gauss(r) * r + erfc(screen * r)) / r**3

    cell, area = PLANE[:2, :2], abs(np.linalg.det(PLANE[:2, :2]))
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    positions = (FRACTIONAL @ PLANE)[:, :2]
    grid = np.stack(
        np.meshgrid(np.arange(-12, 13), np.arange(-12, 13), indexing="ij"), -1
    ).reshape(-1, 2)

    def sums(k):
        """(2, 2, 2, 2) -sum_R e^{i k d} grad grad (1/r)(d), d = R + tau_j - tau_i."""
        out = np.zeros((2, 2, 2, 2), dtype=complex)
        for i in range(2):
            for j in range(2):
                tau = positions[j] - positions[i]
                d = grid @ cell + tau
                d = d[np.linalg.norm(d, axis=1) > 1e-8]
                out[i, j] -= np.einsum(
                    "r,rab->ab", np.exp(1j * d @ k), _hessians(d, f1, f2)
                )
                big = grid @ reciprocal + k
                size = np.linalg.norm(big, axis=1)
                keep = size > 1e-12
                out[i, j] += 2 * np.pi / area * np.einsum(
                    "g,ga,gb->ab",
                    erfc(size[keep] / (2 * screen)) / size[keep] * np.exp(-1j * (grid[keep] @ reciprocal) @ tau),
                    big[keep],
                    big[keep],
                )  # fmt: skip
                if i == j:  # not the atom itself
                    out[i, j] -= 4 * screen**3 / (3 * math.sqrt(math.pi)) * np.eye(2)
        return out

    def couple(s):
        return np.einsum("ima,ijmn,jnb->ijab", BORN[:, :2, :], s, BORN[:, :2, :])

    out = couple(sums(q[:2]))
    still = couple(sums(np.zeros(2))).sum(axis=1)
    for i in range(2):
        out[i, i] -= still[i]
    return _NAC_FACTOR * out


def exact(q_cart):
    """Frequencies in THz of the springs and dipoles at the Cartesian q."""
    d = springs(q_cart) + dipoles(q_cart)
    d = d / np.sqrt(np.outer(MASSES, MASSES))[:, :, None, None]
    values = np.linalg.eigvalsh(d.transpose(0, 2, 1, 3).reshape(6, 6))
    return np.sign(values) * np.sqrt(np.abs(values)) * _THZ


def supercell_constants():
    """(2, 2 S, 3, 3) the force constants of the supercell of MATRIX of the
    springs and dipoles, from their dynamical matrices at its wave vectors."""
    lattice = _lattice_points(MATRIX)
    reciprocal = 2 * np.pi * np.linalg.inv(PLANE).T
    qs = lattice @ np.linalg.inv(MATRIX).T  # fractions of the reciprocal vectors
    atoms = (lattice[:, None, :] + FRACTIONAL[None]) @ PLANE  # (S, 2, 3)
    positions = FRACTIONAL @ PLANE
    constants = np.zeros((2, len(lattice), 2, 3, 3))
    for q in qs:
        q_cart = q @ reciprocal
        d = springs(q_cart) + dipoles(q_cart)
        for i in range(2):
            phase = np.exp(-1j * (atoms - positions[i]) @ q_cart)  # (S, 2)
            constants[i] += (phase[:, :, None, None] * d[i][None]).real / len(qs)
    return constants.reshape(2, -1, 3, 3)


def sheet(height=HEIGHT):
    box = PLANE.copy()
    box[2, 2] = height
    positions = FRACTIONAL @ PLANE
    return System(positions, Box(box, pbc=(True, True, False)), elements=["B", "N"])


@pytest.fixture(scope="module")
def phonons():
    plain = Phonons(sheet(), MATRIX, supercell_constants(), MASSES)
    return plain, plain.with_dielectric(epsilon(HEIGHT, 0.0), BORN)


def test_against_the_exact_sheet(phonons):
    plain, polar = phonons
    reciprocal = 2 * np.pi * np.linalg.inv(PLANE).T
    worst_plain = worst = 0.0
    for q in ([0.0, 0.0, 0.0], [1 / 6, 0.0, 0.0], [1 / 3, 1 / 6, 0.0], [0.5, 0.0, 0.0],
              [0.01, 0.0, 0.0], [0.03, 0.02, 0.0], [0.07, 0.0, 0.0], [0.13, -0.05, 0.0],
              [0.27, 0.11, 0.0], [0.41, 0.36, 0.0]):  # fmt: skip
        expected = exact(np.asarray(q) @ reciprocal)
        worst = max(worst, np.abs(polar.frequencies(q) - expected).max())
        worst_plain = max(worst_plain, np.abs(plain.frequencies(q) - expected).max())
    print(
        f"\nlargest error: {worst:.2e} THz with the correction, {worst_plain:.2e} without"
    )
    assert worst < 3e-3 and worst_plain > 0.3


def test_no_splitting_at_gamma(phonons):
    plain, polar = phonons
    # the optical modes those of the plain sheet; the acoustic ones zero, to
    # the square root of the rounding of the eigenvalues (1e-6 THz, which
    # differs from build to build)
    at = plain.frequencies([0.0, 0.0, 0.0])
    for direction in (None, [1.0, 0.0, 0.0], [0.3, 0.8, 0.0]):
        polar_at = polar.frequencies([0.0, 0.0, 0.0], direction=direction)
        np.testing.assert_allclose(polar_at[3:], at[3:], atol=1e-6)
        assert np.abs(polar_at[:3]).max() < 1e-5
    assert np.abs(at[:3]).max() < 1e-5


@pytest.mark.parametrize("length", [0.0, LENGTH])
def test_the_optical_branch_from_gamma(length):
    """First-order perturbation of the in-plane optical modes at Γ:
    omega_LO^2 = omega^2 + e^2/(4 pi eps0) 4 pi^2 / A |k| sum_i |k.Z_i|^2 /
    M_i / (1 + 2 pi r |k|), k without 2 pi."""
    plain = Phonons(sheet(), MATRIX, supercell_constants(), MASSES)
    polar = plain.with_dielectric(epsilon(HEIGHT, length), BORN)
    area = abs(np.linalg.det(PLANE[:2, :2]))
    gamma = (plain.frequencies([0.0, 0.0, 0.0]) / _THZ) ** 2
    for along in (np.array([1.0, 0.0, 0.0]), np.array([0.6, 0.8, 0.0])):
        weight = sum(
            (along @ BORN[i]) @ (along @ BORN[i]) / MASSES[i] for i in range(2)
        )
        for size in (5e-5, 2e-4):
            q = size * along @ PLANE.T  # k = q inv(cell)^T
            values = (polar.frequencies(q) / _THZ) ** 2
            rise = (
                _NAC_FACTOR
                * 4
                * np.pi**2
                / area
                * size
                * weight
                / (1 + 2 * np.pi * length * size)
            )
            # the in-plane optical pair at Γ is the highest
            assert values[-1] - gamma[-1] == pytest.approx(rise, rel=2e-3)
            assert values[-2] == pytest.approx(gamma[-2], abs=1e-3 * rise)


def test_height_of_the_box():
    """A taller box of the same sheet, its dielectric tensor that of the
    taller periodic box: the same phonons."""
    constants = supercell_constants()
    low = Phonons(sheet(), MATRIX, constants, MASSES).with_dielectric(
        epsilon(HEIGHT), BORN
    )
    tall = Phonons(sheet(25.0), MATRIX, constants, MASSES).with_dielectric(
        epsilon(25.0), BORN
    )
    q = np.array([[0.01, 0.0, 0.0], [0.13, -0.05, 0.0], [0.27, 0.11, 0.0]])
    np.testing.assert_allclose(tall.frequencies(q), low.frequencies(q), atol=1e-9)
    assert not np.allclose(
        Phonons(sheet(), MATRIX, constants, MASSES).with_dielectric(epsilon(25.0), BORN).frequencies(q),
        low.frequencies(q),
        atol=1e-4,
    )  # fmt: skip


def test_group_velocities_against_differences(phonons):
    _, polar = phonons
    q = np.array([0.13, -0.05, 0.0])
    v = polar.group_velocities(q, symmetry=False)
    reciprocal = 2 * np.pi * np.linalg.inv(PLANE).T
    h = 1e-5
    for d in range(2):
        step = h * np.linalg.solve(reciprocal.T, np.eye(3)[d])
        f = (polar.frequencies(q + step) - polar.frequencies(q - step)) / (2 * h)
        real = polar.frequencies(q) > 1e-3
        np.testing.assert_allclose(
            v[real, d], 2 * np.pi * f[real], atol=1e-5 * np.abs(v).max()
        )
    assert np.abs(v[:, 2]).max() < 1e-9
