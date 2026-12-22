# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The zero-field splitting of orbitals of Gaussians, without the DFT: two
distant spins against point dipoles; p_x and p_y of one atom against the
integral done by hand; orbitals up and down of mixed Gaussians at any places
against the sum over the occupied orbitals with the closed form of every
integral of four Gaussians; three p orbitals of spin 3/2 against zero; the
trace, a rotation, a shift, and mixing the occupied orbitals; boxes and
cutoffs; the triplet levels of two spins from their 4 x 4 Hamiltonian; and
in exact spin algebra, the part of the spin polarization that is the
contamination of a determinant. On the orbitals of the DFT, and against PyZFS,
in tests/dft/test_zero_field_splitting.py."""

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy import units
from mdapy.errors import InvalidParameter
from mdapy.properties import _zero_field
from mdapy.properties._zero_field import _DIPOLAR, _occupied, _principal, _spin_spin

GAUSS = np.array([1.0, 0.7, 0.8])  # exponents 1 / (2 s^2) of the mixed orbitals


def waves(cell, cutoff):
    """The plane waves of |G| below a cutoff in 1/Å, and their G."""
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    most = np.ceil(cutoff * np.linalg.norm(cell, axis=1) / (2 * np.pi)).astype(int)
    miller = np.array(list(itertools.product(*[range(-n, n + 1) for n in most])))
    g = miller @ reciprocal
    kept = np.linalg.norm(g, axis=1) < cutoff
    return miller[kept].astype(np.int32), g[kept]


def gaussian(g, cell, center, alpha, axis=None):
    """The coefficients of exp(-alpha r^2), times r_axis, about a center."""
    c = (np.pi / alpha) ** 1.5 * np.exp(-np.square(g).sum(axis=1) / (4 * alpha))
    if axis is not None:
        c = c * -1j * g[:, axis] / (2 * alpha)
    phase = np.exp(-1j * g @ np.asarray(center, dtype=float))
    return c * phase / math.sqrt(abs(np.linalg.det(cell)))


def orthonormal(rows):
    """Löwdin's orthonormal functions of rows, and the matrix that makes them."""
    values, vectors = np.linalg.eigh(rows.conj() @ rows.T)
    mix = (vectors.conj() / np.sqrt(values)) @ vectors.T
    return mix @ rows, mix


def p_shell(cell, center, alpha, cutoff, axes=(0, 1, 2)):
    miller, g = waves(cell, cutoff)
    rows = np.stack([gaussian(g, cell, center, alpha, a) for a in axes])
    return miller, orthonormal(rows)[0]


def none(orbitals):
    return np.zeros((0, orbitals.shape[1]), dtype=complex)


def test_the_constant():
    # 52.04 MHz nm^3 of two free electrons
    assert _DIPOLAR / 1000 == pytest.approx(52.041, abs=2e-3)
    assert units.BOHR_MAGNETON > 0


def test_two_distant_spins_are_point_dipoles():
    cell = np.diag([12.0, 12.5, 12.0])
    miller, g = waves(cell, 14.0)
    axis = np.array([2.0, 1.0, 2.0]) / 3
    distance, alpha = 3.6, 3.0
    centers = [6.0 + sign * distance / 2 * axis for sign in (-1, 1)]
    up = np.stack([gaussian(g, cell, c, alpha) for c in centers])
    up, _ = orthonormal(up)
    r = _spin_spin(up, none(up), miller, cell)
    # -(3/2) C / R^3, along the line between them
    assert r.D == pytest.approx(-1.5 * _DIPOLAR / distance**3, rel=1e-5)
    assert abs(r.E) < 1e-5 * abs(r.D)
    assert abs(r.axes[2] @ axis) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(
        r.tensor, _DIPOLAR / (2 * distance**3) * (np.eye(3) - 3 * np.outer(axis, axis)),
        atol=2e-5 * abs(r.D),
    )  # fmt: skip
    assert r.spin == 1.0 and r.spin_squared == 2.0
    np.testing.assert_array_equal(r.tensor, r.unpaired)
    with pytest.raises(ValueError, match="read-only"):
        r.tensor[0, 0] = 1.0


@pytest.mark.parametrize("lengths", [(9.0, 9.0, 9.0), (8.0, 9.0, 13.0)])
def test_p_orbitals_of_one_atom(lengths):
    # (x1 y2 - y1 x2) exp(-(r1^2 + r2^2) / (2 s^2)) in relative coordinates:
    # <(r^2 - 3 z^2) / r^5> = 8 pi / (15 (2 pi)^(3/2) s^3)
    s = 0.8
    cell = np.diag(lengths)
    miller, up = p_shell(cell, [4.1, 4.4, 5.0], 1 / (2 * s * s), 9.0, axes=(0, 1))
    r = _spin_spin(up, none(up), miller, cell)
    exact = 8 * np.pi / (15 * (2 * np.pi) ** 1.5 * s**3)
    assert r.D == pytest.approx(0.75 * _DIPOLAR * exact, rel=1e-5)
    assert abs(r.E) < 1e-5 * r.D
    np.testing.assert_allclose(np.abs(r.axes[2]), [0, 0, 1], atol=1e-6)
    # the sum over the images, 1/L^5 away in a cube, 1/L^3 in another box
    images = _spin_spin(up, none(up), miller, cell, periodic=True)
    assert abs(images.D / r.D - 1) > 1e-3


def erf_tensor(p, q, apart):
    """int int exp(-p r1^2) exp(-q |r2 - apart|^2) K_ab(r1 - r2), closed form:
    K is -d_a d_b (1/r) without its trace, and of two Gaussians 1/r gives
    erf(sqrt(rho) R) / R."""
    rho = p * q / (p + q)
    front = (np.pi**2 / (p * q)) ** 1.5
    r = np.linalg.norm(apart)
    if r < 1e-3:  # V'' - V'/R of the series, (2 sqrt(rho/pi)) (4/5) rho^2 R^2 / 1
        value = 2 * math.sqrt(rho / np.pi) * 0.8 * rho**2 * np.outer(apart, apart)
        return -front * (value - np.eye(3) * np.trace(value) / 3)
    x = math.sqrt(rho) * r
    e = 2 * math.sqrt(rho / np.pi) * math.exp(-x * x)
    first = e / r - math.erf(x) / r**2
    second = -2 * rho * e - 2 * e / r**2 + 2 * math.erf(x) / r**3
    unit = apart / r
    return -front * (second - first / r) * (np.outer(unit, unit) - np.eye(3) / 3)


def by_hand(centers, alphas, up, down):
    """The tensor (MHz) as the sum over the pairs of occupied orbitals, real
    combinations of s Gaussians, + for equal and - for opposite spins, from
    every integral of four Gaussians."""
    n = len(alphas)
    products = {}
    for i, j in itertools.product(range(n), repeat=2):
        total = alphas[i] + alphas[j]
        middle = (alphas[i] * centers[i] + alphas[j] * centers[j]) / total
        gap = np.square(centers[i] - centers[j]).sum()
        products[i, j] = (
            total,
            middle,
            math.exp(-alphas[i] * alphas[j] / total * gap),
        )
    integrals = np.zeros((n, n, n, n, 3, 3))
    for (i, j), (p, a, x) in products.items():
        for (k, m), (q, b, y) in products.items():
            integrals[i, j, k, m] = x * y * erf_tensor(p, q, a - b)
    orbitals = [(1, c) for c in up] + [(-1, c) for c in down]
    out = np.zeros((3, 3))
    for (s, a), (t, b) in itertools.combinations(orbitals, 2):
        direct = np.einsum("i,j,k,m,ijkmxy->xy", a, a, b, b, integrals)
        exchange = np.einsum("i,j,k,m,ijkmxy->xy", a, b, a, b, integrals)
        out += s * t * (direct - exchange)
    spin = abs(len(up) - len(down)) / 2
    return _DIPOLAR / (2 * spin * (2 * spin - 1)) * out


@pytest.mark.parametrize(("ups", "downs"), [(3, 1), (4, 1), (2, 4)])
def test_mixed_orbitals_against_every_integral(ups, downs, monkeypatch):
    # few orbitals on the grid at a time, in blocks
    monkeypatch.setattr(_zero_field, "_MEMORY", 2.5 * 16 * 80**3)
    rng = np.random.default_rng(5)
    cell = np.array([[10.0, 0.0, 0.0], [0.8, 10.0, 0.0], [0.0, -0.5, 10.5]])
    centers = 5.0 + rng.uniform(-0.9, 0.9, size=(5, 3))
    alphas = rng.uniform(1.2, 2.0, size=5)
    miller, g = waves(cell, 11.0)
    rows = np.stack(
        [gaussian(g, cell, c, a) for c, a in zip(centers, alphas, strict=True)]
    )
    _, mix = orthonormal(rows)
    turned = [np.linalg.qr(rng.normal(size=(5, 5)))[0] for _ in range(2)]
    # orbitals down close to those up, and apart from them by any angle
    turned[1] = np.linalg.qr(turned[0] + 0.3 * turned[1])[0]
    up, down = turned[0].T[:ups] @ mix.real, turned[1].T[:downs] @ mix.real
    exact = by_hand(centers, alphas, up, down)
    r = _spin_spin(up @ rows, down @ rows, miller, cell)
    size = np.abs(exact).max()
    np.testing.assert_allclose(r.tensor, exact, atol=2e-5 * size)
    assert np.trace(r.tensor) == pytest.approx(0.0, abs=1e-9 * size)
    np.testing.assert_array_equal(r.tensor, r.tensor.T)
    # S^2 of a determinant: S (S + 1) + N_down - sum of the squares of the overlaps
    overlaps = (up @ rows).conj() @ (down @ rows).T
    spin = abs(ups - downs) / 2
    assert r.spin == spin
    assert r.spin_squared == pytest.approx(
        spin * (spin + 1) + min(ups, downs) - np.square(np.abs(overlaps)).sum()
    )
    assert np.abs(r.unpaired - r.tensor).max() > 0.01 * size

    # any mixing of the occupied orbitals of a spin leaves it
    def unitary(n):
        return np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]

    # and a shift of the atoms, across the faces of the cell
    shift = np.exp(-1j * g @ np.array([4.0, 3.0, -2.0]))
    mixed = _spin_spin(
        unitary(ups) @ up @ rows * shift, unitary(downs) @ down @ rows * shift, miller, cell
    )  # fmt: skip
    np.testing.assert_allclose(mixed.tensor, r.tensor, atol=1e-7 * size)
    np.testing.assert_allclose(mixed.unpaired, r.unpaired, atol=1e-7 * size)


def test_a_rotation_turns_the_tensor():
    rng = np.random.default_rng(2)
    cell = np.eye(3) * 10.0
    miller, g = waves(cell, 10.0)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    offsets = rng.uniform(-0.8, 0.8, size=(4, 3))
    found = []
    for r in (np.eye(3), turn):
        rows = [
            gaussian(g, cell, 5.0 + r @ o, a)
            for o, a in zip(offsets, [1, 1.3, 1.5, 1.8], strict=True)
        ]
        both, _ = orthonormal(np.stack(rows))
        down = orthonormal(both[:1] + 0.2 * both[3:])[0]
        found.append(_spin_spin(both[:3], down, miller, cell))
    plain, turned = found
    np.testing.assert_allclose(
        turned.tensor, turn @ plain.tensor @ turn.T, atol=1e-4 * abs(plain.D)
    )
    assert turned.D == pytest.approx(plain.D, rel=1e-4)
    assert turned.E == pytest.approx(plain.E, abs=1e-4 * abs(plain.D))
    assert 0 <= plain.E / plain.D <= 1 / 3


def test_a_spherical_shell_has_none():
    # p_x p_y p_z of one atom, spin 3/2: no direction is distinguished
    cell = np.diag([9.0, 9.5, 11.0])
    miller, up = p_shell(cell, [4.0, 4.0, 5.0], 1.0, 9.0)
    r = _spin_spin(up, none(up), miller, cell)
    two = _spin_spin(up[:2], none(up), miller, cell)
    assert r.spin == 1.5 and r.spin_squared == 3.75
    assert np.abs(r.tensor).max() < 2e-5 * two.D


def test_boxes_and_cutoffs():
    """Of a pair of Gaussians 1.5 Å apart: to the value of free space as the box
    grows, faster than any power, with the images as a power; and as the
    cutoff grows."""
    alpha, distance = 2.0, 1.5
    exact = by_hand(
        np.array([[0, 0, 0], [0, 0, distance]]), [alpha, alpha],
        *(m @ np.eye(2) for m in (two_gaussians(alpha, distance), np.zeros((0, 2)))),
    )[2, 2]  # fmt: skip

    def error(length, cutoff, periodic=False):
        cell = np.diag([length, length, length])
        miller, g = waves(cell, cutoff)
        rows = [gaussian(g, cell, [length / 2, length / 2, z], alpha) for z in (0, distance)]  # fmt: skip
        up, _ = orthonormal(np.stack(rows))
        found = _spin_spin(up, none(up), miller, cell, periodic=periodic)
        return abs(found.tensor[2, 2] / exact - 1)

    cut = [error(length, 11.0) for length in (5.0, 6.0, 8.0)]
    assert cut[0] > 10 * cut[1] and cut[2] < 1e-6
    images = [error(length, 11.0, True) for length in (6.0, 8.0, 12.0)]
    assert images[0] > images[1] > images[2] > 1e-4
    # 1/L^5 in cubes
    assert math.log(images[1] / images[2]) / math.log(1.5) == pytest.approx(5, abs=0.5)
    coarse = [error(8.0, cutoff) for cutoff in (4.0, 6.0, 9.0)]
    assert coarse[0] > 10 * coarse[1] and coarse[2] < 1e-5


def two_gaussians(alpha, distance):
    """The coefficients of Löwdin's two orbitals of two s Gaussians."""
    own = (np.pi / (2 * alpha)) ** 1.5
    overlap = own * np.array([[1, math.exp(-alpha * distance**2 / 2)]] * 2)
    overlap[1] = overlap[1, ::-1]
    values, vectors = np.linalg.eigh(overlap)
    return (vectors / np.sqrt(values)) @ vectors.T


SPIN = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]) / 2


def spins(count):
    """(count, 3, 2^count, 2^count) the spin operators of electrons."""
    out = []
    for i in range(count):
        for s in SPIN:
            m = np.eye(1)
            for j in range(count):
                m = np.kron(m, s if i == j else np.eye(2))
            out.append(m)
    return np.array(out).reshape(count, 3, 2**count, 2**count)


def test_the_levels_of_a_triplet():
    """C s_1 K s_2 of two electrons in an antisymmetric orbital, all four spin
    states: its triplet levels are those of S . D . S, (D/3 +- E, -2D/3), and
    the singlet stays at zero."""
    rng = np.random.default_rng(1)
    k = rng.normal(size=(3, 3))
    k = k + k.T
    k -= np.eye(3) * np.trace(k) / 3
    s = spins(2)
    levels = np.linalg.eigvalsh(np.einsum("ab,aij,bjk->ik", k, s[0], s[1]))
    d, e, axes = _principal(k / 2)  # D_ab = C / (2 S (2 S - 1)) <K_ab>, S = 1
    np.testing.assert_allclose(
        levels, np.sort([0, d / 3 + e, d / 3 - e, -2 * d / 3]), atol=1e-12
    )
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(axes) == pytest.approx(1.0)
    assert 0 <= e / d <= 1 / 3


@pytest.mark.parametrize("count", [2, 3, 4])
def test_the_contamination_of_the_polarization(count):
    """Unpaired spins A polarize a closed pair by the exchange V_A (s_1 - s_2) . s_A
    and meet it by the dipolar u_A (s_1 - s_2) Q s_A. To first order in V the
    determinant has every A with every B, the exact state no A = B, where
    the quadrupole of a spin 1/2 is zero: (2S - 1) / (2S) of it for
    equivalent spins, nothing for one that both polarizes and reads."""
    s = spins(count + 2)
    t = s[0] - s[1]
    quadrupole = np.array([-1, -1, 2])
    aligned = np.eye(2**count)[0]
    singlet = np.kron(np.array([0, 1, -1, 0]) / math.sqrt(2), aligned)
    triplet = np.kron(np.array([0, 1, 1, 0]) / math.sqrt(2), aligned)

    def ratio(v, u):
        exchange = sum(x * t[k] @ s[a + 2, k] for a, x in enumerate(v) for k in range(3))  # fmt: skip
        dipolar = sum(
            x * quadrupole[k] * t[k] @ s[a + 2, k]
            for a, x in enumerate(u) for k in range(3)
        )  # fmt: skip
        first = -exchange @ singlet  # t takes the singlet to triplets, one gap above
        exact = 2 * (singlet @ dipolar @ first).real
        in_determinant = triplet * (triplet @ first)
        return exact / (2 * (singlet @ dipolar @ in_determinant).real)

    spin = count / 2
    assert ratio([1.0] * count, [1.0] * count) == pytest.approx(
        (2 * spin - 1) / (2 * spin)
    )
    alone = [1.0] + [0.0] * (count - 1)
    assert ratio(alone, alone) == pytest.approx(0.0, abs=1e-12)


def field(**changes):
    """What a self-consistent field at Gamma of spin 1 says of itself."""
    plain = SimpleNamespace(ultrasoft=False, paw=None)
    state = dict(spins=2, pseudos=[plain], kpoints=np.zeros((1, 3)),
                 occupations=np.array([[[1, 1, 1, 0]], [[1, 0, 0, 0]]], dtype=float))  # fmt: skip
    return state | changes


def test_what_it_takes():
    up, down = _occupied(field())
    assert up.tolist() == [0, 1, 2] and down.tolist() == [0]
    for changes, message in [
        ({"spins": 1}, "collinear spins"),
        ({"spins": 4}, "collinear spins"),
        ({"pseudos": [SimpleNamespace(ultrasoft=True, paw=None)]}, "norm-conserving"),
        ({"pseudos": [SimpleNamespace(ultrasoft=True, paw=1)]}, "norm-conserving"),
        ({"kpoints": np.zeros((2, 3))}, "Γ alone, not 2"),
        ({"kpoints": np.full((1, 3), 0.5)}, "Γ alone"),
        ({"occupations": np.array([[[1, 1, 0.9]], [[1, 0, 0]]])}, "full or empty"),
        ({"occupations": np.array([[[1, 1]], [[1, 0]]])}, "a spin below 1"),
        ({"occupations": np.array([[[1, 1]], [[1, 1]]])}, "a spin below 1"),
    ]:
        with pytest.raises(InvalidParameter, match=message):
            _occupied(field(**changes))


def test_pairs_of_small_eigenvalues_drop_out(monkeypatch):
    # two unpaired electrons, two closed pairs opened by 3 mrad: a pair acts on the
    # unpaired electrons, but not measurably on another pair
    cell = np.diag([8.0, 8.0, 8.5])
    miller, g = waves(cell, 8.0)
    rows = np.stack(
        [gaussian(g, cell, [4.0, 4.0, z], 1.0) for z in (2.8, 3.5, 4.2, 4.9, 5.6, 6.2)]
    )
    basis = orthonormal(rows)[0]
    angle = 0.0015
    up, down = (
        math.cos(angle) * basis[:2] + sign * math.sin(angle) * basis[2:4]
        for sign in (1, -1)
    )
    up = np.concatenate([up, basis[4:]])
    whole = _spin_spin(up, down, miller, cell)
    monkeypatch.setattr(_zero_field, "_MEMORY", 2.5 * 16 * 45**3)
    blocks = _spin_spin(up, down, miller, cell)
    np.testing.assert_allclose(blocks.tensor, whole.tensor, atol=1e-9 * abs(whole.D))
    monkeypatch.setattr(_zero_field, "_LEAST", 0.0)
    every = _spin_spin(up, down, miller, cell)
    np.testing.assert_allclose(blocks.tensor, every.tensor, atol=2e-5 * abs(whole.D))
    assert abs(whole.D - whole.unpaired @ [0, 0, 1] @ [0, 0, 1.5]) > 1e-4 * abs(whole.D)
