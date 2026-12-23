# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The GGA of noncollinear spins: the gradient correction of exchange averaged
over the directions of the sphere (multi-collinear) where zeta = |m| / N is
below 0.3, that of the densities along m above 0.5, the two weighted between; of
HSE06 that of PBE less a quarter of its short-range exchange of each spin,
within the wider tolerances of hse_factor. At points, in each of the three: the
quadrature against Gauss-Legendre of NumPy; collinear moments, of either sign,
give the collinear functional and its derivatives; the derivatives against
central differences, at a node of m and of small gradients too; a rotation of
the spins changes nothing but the directions of dE/dm. On the grid, zeta
reaching all three: the potentials the derivatives of the energy, densities
whose m changes sign; collinear m(r) = s(r) u, s of both signs, the energy and
the potentials of two spins; a rotation of the spins; the part of GGA in dE/d
epsilon against differences of strained cells."""

import math

import numpy as np
import pytest

from dft import gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

CUTOFF = 12.0  # hartree, of the density
ORDER = 16  # the default order of the directions
# |m| / N of the multi-collinear correction, of the switch and of the
# collinear one along m
REGIONS = {
    "multi-collinear": (0.0, 0.3),
    "switch": (0.3, 0.5),
    "collinear": (0.5, 0.97),
}


def hse_factor(functional, factor):
    """How much wider the tolerances of HSE06 are. The short-range exchange
    of Quantum ESPRESSO (pbexsr), which MDAPY follows, takes a Taylor series
    of EG below s = 0.08 that parts from the full form by 2.3e-7 there: the
    directions of the multi-collinear average that cross it part HSE06 of
    noncollinear spins from that of collinear ones by ~1e-9 in the energy and
    ~1e-6 in the potentials of the gradients (measured: 1.1e-9 and 1.3e-6,
    nothing where zeta > 0.5), and finite differences across it by the jump
    over the step. The wider tolerances still hold every term of the form to
    O(1e-5), far below what a wrong term gives."""
    return factor if functional == "hse" else 1.0


def rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def points(count, seed, polarization=(0.0, 0.3), core=False):
    """Random noncollinear points: rho (4, n), core (n) or None, the
    gradients of N (3, n) and of m (9, n), |m| / N within polarization."""
    rng = np.random.default_rng(seed)
    n = rng.uniform(0.01, 0.5, count)
    direction = rng.normal(size=(3, count))
    direction /= np.linalg.norm(direction, axis=0)
    c = rng.uniform(0.0, 0.05, count) if core else None
    total = n + (0.0 if c is None else c)
    m = direction * rng.uniform(*polarization, count) * total
    gn = rng.normal(size=(3, count)) * total
    gm = rng.normal(size=(9, count)) * 0.3 * total
    return np.vstack([n, m]), c, gn, gm


def evaluate(rho, core, gn, gm, functional="pbe", order=ORDER):
    return _dft.noncollinear_gga(functional, rho, core, gn, gm, order)


def test_the_directions_are_gauss_legendre():
    d = _dft.multicollinear_directions(ORDER)
    assert d.shape == (ORDER // 2 * 2 * ORDER, 4)
    assert d[:, 3].sum() == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(np.linalg.norm(d[:, :3], axis=1), 1.0, atol=1e-15)
    t, w = np.polynomial.legendre.leggauss(ORDER)
    upper = t > 0
    np.testing.assert_allclose(
        np.unique(d[:, 2].round(14)), np.sort(t[upper]).round(14)
    )
    # the average over the sphere of x^a y^b z^c, pairs (e, -e) counting both
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b, c = 2 * rng.integers(0, 4, 3)
        exact = (
            math.gamma((a + 1) / 2) * math.gamma((b + 1) / 2) * math.gamma((c + 1) / 2)
            / math.gamma((a + b + c + 3) / 2) / (4 * math.pi) * 2
        )  # fmt: skip
        mean = (d[:, 3] * d[:, 0] ** a * d[:, 1] ** b * d[:, 2] ** c).sum()
        assert mean == pytest.approx(exact, rel=1e-13, abs=1e-16)
    with pytest.raises(ValueError, match="even"):
        _dft.multicollinear_directions(7)


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("functional", ["pbe", "pbe_pw", "pbesol", "hse"])
@pytest.mark.parametrize("with_core", [False, True])
def test_collinear_moments_give_the_collinear_functional(region, functional, with_core):
    count = 400
    rho, core, gn, _ = points(count, 1, core=with_core)
    rng = np.random.default_rng(2)
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    # m = s u with s of both signs
    total = rho[0] + (0.0 if core is None else core)
    s = rng.uniform(*REGIONS[region], count) * rng.choice([-1.0, 1.0], count) * total
    gs = rng.normal(size=(3, count)) * 0.3 * total
    rho[1:] = u[:, None] * s
    gm = (u[:, None, None] * gs[None]).reshape(9, count)
    f, vn, vm, hn, hm = evaluate(rho, core, gn, gm, functional)
    gu, gd = 0.5 * (gn + gs), 0.5 * (gn - gs)
    spins = np.stack([0.5 * (total + s), 0.5 * (total - s)], axis=1)
    sigma = np.stack([(gu * gu).sum(0), (gu * gd).sum(0), (gd * gd).sum(0)], axis=1)
    f2, v2, vs2 = _dft.xc(functional, spins, sigma)
    hu = 2 * vs2[:, 0] * gu + vs2[:, 1] * gd
    hd = 2 * vs2[:, 2] * gd + vs2[:, 1] * gu
    k = hse_factor(functional, 1e4)
    kh = hse_factor(functional, 1e6)  # the potentials of the gradients
    np.testing.assert_allclose(f, f2, rtol=1e-12 * k, atol=1e-16 * k)
    np.testing.assert_allclose(
        vn, 0.5 * (v2[:, 0] + v2[:, 1]), rtol=1e-11 * k, atol=1e-14 * k
    )
    np.testing.assert_allclose(
        vm, u[:, None] * 0.5 * (v2[:, 0] - v2[:, 1]), rtol=1e-10 * k, atol=1e-13 * k
    )
    np.testing.assert_allclose(hn, 0.5 * (hu + hd), rtol=1e-11 * kh, atol=1e-14 * kh)
    np.testing.assert_allclose(
        hm.reshape(3, 3, count),
        u[:, None, None] * 0.5 * (hu - hd)[None],
        rtol=1e-10 * kh / 10,
        atol=1e-13 * kh / 10,
    )


@pytest.mark.parametrize("functional", ["pbe", "hse"])
def test_the_collinear_functional_in_a_vacuum(functional):
    """Densities down to the threshold and below zero, and moments larger
    than the density, as ringing leaves them: along one direction the
    collinear functional, whose energy is odd. The potentials of HSE06 are
    looser where a spin density is 5e-9 to 5e-8: its form cancels there and
    its collinear potential is itself rounded to 2.5e-8 hartree."""
    rng = np.random.default_rng(8)
    count = 600
    n = 10 ** rng.uniform(-9, -3, count) * rng.choice([1.0, -1.0], count)
    s = np.abs(n) * rng.uniform(0.55, 1.6, count) * rng.choice([1.0, -1.0], count)
    size = np.abs(n) ** (4 / 3)
    gn, gs = (rng.normal(size=(3, count)) * size for _ in range(2))
    u = np.array([1.0, 2.0, -2.0]) / 3
    rho = np.vstack([n, u[:, None] * s])
    gm = (u[:, None, None] * gs[None]).reshape(9, count)
    f, vn, vm, hn, _ = evaluate(rho, None, gn, gm, functional)
    gu, gd = 0.5 * (gn + gs), 0.5 * (gn - gs)
    spins = np.stack([0.5 * (n + s), 0.5 * (n - s)], axis=1)
    sigma = np.stack([(gu * gu).sum(0), (gu * gd).sum(0), (gd * gd).sum(0)], axis=1)
    f2, v2, vs2 = _dft.xc(functional, spins, sigma)
    assert np.abs(f2).min() > 0
    small = ((np.abs(spins) > 5e-9) & (np.abs(spins) < 5e-8)).any(axis=1)
    loose = small if functional == "hse" else np.zeros(count, bool)
    hu = 2 * vs2[:, 0] * gu + vs2[:, 1] * gd
    hd = 2 * vs2[:, 2] * gd + vs2[:, 1] * gu
    np.testing.assert_allclose(f, f2, rtol=1e-8)
    for found, expected in ((vn, 0.5 * (v2[:, 0] + v2[:, 1])), (vm, u[:, None] * 0.5 * (v2[:, 0] - v2[:, 1])),
                            (hn, 0.5 * (hu + hd))):  # fmt: skip
        off = np.abs(found - expected).reshape(-1, count).max(axis=0)
        size = np.abs(expected).max()
        assert off[~loose].max() < 1e-8 * size and off.max() < 1e-7
    g = evaluate(-rho, None, gn, gm, functional)
    np.testing.assert_allclose(g[0], -f, rtol=1e-12)
    np.testing.assert_allclose(g[2], vm, rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize("region", ["node", "flat", *REGIONS])
@pytest.mark.parametrize("functional", ["pbe", "hse"])
def test_the_derivatives_against_differences(region, functional):
    count = 24
    rho, core, gn, gm = points(count, 3, REGIONS.get(region, (0.0, 0.3)), core=True)
    if region == "node":  # m zero, its gradient not: the walls between moments
        rho[1:] = 0.0
    if region == "flat":  # small gradients, s near 1e-3: the second derivatives by s^2
        gn, gm = 1e-3 * gn, 1e-3 * gm
    inputs = [rho[:1], rho[1:], gn, gm]  # n, m, grad N, grad m
    analytic = evaluate(rho, core, gn, gm, functional)[1:]  # vn, vm, hn, hm
    for which, values in enumerate(inputs):
        for row in range(len(values)):
            step = 1e-4 * np.maximum(np.abs(values[row]), 1e-2 * rho[0])
            energies = []
            for k in (1, -1, 2, -2):
                moved = [x.copy() for x in inputs]
                moved[which][row] += k * step
                energies.append(
                    evaluate(
                        np.vstack(moved[:2]), core, moved[2], moved[3], functional
                    )[0]
                )
            p1, m1, p2, m2 = energies
            numeric = (8 * (p1 - m1) - (p2 - m2)) / (12 * step)
            expected = analytic[which].reshape(-1, count)[row]
            # flat: the rounding of the energies over the small steps,
            # eps |f| / step ~ 2e-10
            atol = 1e-9 if region == "flat" else 1e-10
            k = hse_factor(functional, 100.0)
            np.testing.assert_allclose(numeric, expected, rtol=1e-7 * k, atol=atol * k)


@pytest.mark.parametrize("functional", ["pbe", "hse"])
def test_a_rotation_of_the_spins(functional):
    count = 200
    rho, core, gn, gm = points(count, 4, (0.0, 0.97), core=True)
    r = rotation(5)
    turned = np.vstack([rho[:1], r @ rho[1:]])
    gm_turned = np.einsum("kl,ljn->kjn", r, gm.reshape(3, 3, count)).reshape(9, count)
    f, vn, vm, hn, hm = evaluate(rho, core, gn, gm, functional)
    f2, vn2, vm2, hn2, hm2 = evaluate(turned, core, gn, gm_turned, functional)
    k = hse_factor(functional, 1e4)
    kh = hse_factor(functional, 1e6)  # the potentials of the gradients
    np.testing.assert_allclose(f2, f, rtol=1e-13 * k, atol=1e-17 * k)
    np.testing.assert_allclose(vn2, vn, rtol=1e-12 * k, atol=1e-15 * k)
    np.testing.assert_allclose(hn2, hn, rtol=1e-12 * kh, atol=1e-15 * kh)
    np.testing.assert_allclose(vm2, r @ vm, rtol=1e-11 * k, atol=1e-14 * k)
    np.testing.assert_allclose(
        hm2.reshape(3, 3, count),
        np.einsum("kl,ljn->kjn", r, hm.reshape(3, 3, count)),
        rtol=1e-11 * kh / 10,
        atol=1e-14 * kh / 10,
    )


def test_only_gradient_functionals():
    rho, core, gn, gm = points(4, 6)
    with pytest.raises(ValueError, match="multi-collinear"):
        evaluate(rho, core, gn, gm, "lda_pw")


# --- on the grid


def cell():
    rng = np.random.default_rng(3)
    return np.diag([8.0, 9.0, 10.0]) + rng.uniform(-1.0, 1.0, (3, 3))


def waves(grid, seed, amplitude, modes=8, reach=2):
    """A sum of a few cosines of low Fourier components, Miller indices up to
    reach, well inside the sphere, of mean zero."""
    rng = np.random.default_rng(seed)
    j = np.stack(np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij"), axis=-1)
    values = np.zeros(tuple(grid))
    for _ in range(modes):
        m = rng.integers(-reach, reach + 1, 3)
        if not m.any():
            m[0] = 1
        values += (
            amplitude
            / modes
            * np.cos(2 * math.pi * (j @ m) + rng.uniform(0, 2 * math.pi))
        )
    return values


def noncollinear(grid, seed, mean=0.05, polarization=0.25):
    """n of the mean, each component of m changing sign, |m| / n up to
    about polarization."""
    n = mean * (1.0 + waves(grid, seed, 0.3))
    m = [waves(grid, seed + 1 + k, polarization * mean) for k in range(3)]
    return np.stack([n, *m])


def run(a, rho, core=None, functional="pbe"):
    return _dft.potentials_noncollinear(a, CUTOFF, functional, rho, core)


def zeta(rho, core=None):
    return np.linalg.norm(rho[1:], axis=0) / (rho[0] + (0.0 if core is None else core))


@pytest.mark.parametrize("polarization", [0.25, 0.7])
@pytest.mark.parametrize("with_core", [False, True])
@pytest.mark.parametrize("functional", ["pbe", "hse"])
def test_the_potentials_are_the_derivatives_of_the_energy(
    polarization, with_core, functional
):
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)
    rho = noncollinear(grid, 10, polarization=polarization)
    assert (rho[1:] > 0).any(axis=(1, 2, 3)).all() and (rho[1:] < 0).any(
        axis=(1, 2, 3)
    ).all()
    core = 0.02 * (1.0 + waves(grid, 9, 0.3)) if with_core else None
    # the switch and the collinear correction too
    assert zeta(rho, core).max() > (0.45 if polarization > 0.5 else 0.0)
    hxc, _, _ = run(a, rho, core, functional)
    dv = abs(np.linalg.det(a)) / np.prod(grid)
    for c in range(4):
        delta = np.zeros_like(rho)
        delta[c] = waves(grid, 20 + c, 0.05 * rho[0].mean())
        eps = 1e-3
        plus, minus = (
            run(a, rho + eps * delta, core, functional)[1],
            run(a, rho - eps * delta, core, functional)[1],
        )
        numeric = (plus[0] + plus[1] - minus[0] - minus[1]) / (2 * eps)
        analytic = dv * (hxc[c] * delta[c]).sum()
        assert abs(analytic) > 1e-7  # a change the energy feels
        # HSE06: points of the grid crossing s = 0.08 (measured 1.2e-6)
        k = hse_factor(functional, 10.0)
        assert numeric == pytest.approx(analytic, rel=1e-6 * k, abs=5e-12 * k)


@pytest.mark.parametrize("polarization", [0.25, 0.9])
@pytest.mark.parametrize("with_core", [False, True])
def test_collinear_m_of_both_signs_gives_two_spins(polarization, with_core):
    # m = s u, s changing sign: the energy and the potentials of the spins
    # up and down, (n +- s) / 2; the gradients of |m| would have a kink
    # where s does
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)
    n = 0.05 * (1.0 + waves(grid, 30, 0.3))
    s = waves(grid, 31, polarization * 0.05)
    assert (s > 0).any() and (s < 0).any()
    u = np.array([1.0, -2.0, 2.0]) / 3.0
    core = 0.02 * (1.0 + waves(grid, 9, 0.3)) if with_core else None
    total = n + (0.0 if core is None else core)
    assert (np.abs(s) / total).max() > (0.45 if polarization > 0.5 else 0.0)
    hxc, (eh, exc, density), _ = run(
        a, np.stack([n, *(u[:, None, None, None] * s)]), core
    )
    hxc2, (eh2, exc2, density2) = _dft.potentials(
        a, CUTOFF, "pbe", np.stack([0.5 * (n + s), 0.5 * (n - s)]), core
    )
    assert eh == pytest.approx(eh2, rel=1e-13)
    assert exc == pytest.approx(exc2, rel=1e-12)
    assert density == pytest.approx(density2, rel=1e-11)
    scale = np.abs(hxc2).max()
    np.testing.assert_allclose(hxc[0], 0.5 * (hxc2[0] + hxc2[1]), atol=1e-11 * scale)
    np.testing.assert_allclose(
        hxc[1:], u[:, None, None, None] * 0.5 * (hxc2[0] - hxc2[1]), atol=1e-11 * scale
    )


def test_a_rotation_of_the_spins_on_the_grid():
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)
    rho = noncollinear(grid, 40, polarization=0.7)
    assert zeta(rho).max() > 0.5
    r = rotation(41)
    turned = np.vstack([rho[:1], np.einsum("kl,l...->k...", r, rho[1:])])
    hxc, e, strain = run(a, rho)
    hxc2, e2, strain2 = run(a, turned)
    np.testing.assert_allclose(e2, e, rtol=1e-12)
    np.testing.assert_allclose(strain2, strain, rtol=1e-11, atol=1e-15)
    scale = np.abs(hxc).max()
    np.testing.assert_allclose(hxc2[0], hxc[0], atol=1e-12 * scale)
    np.testing.assert_allclose(
        hxc2[1:], np.einsum("kl,l...->k...", r, hxc[1:]), atol=1e-12 * scale
    )


def test_the_strain_derivative_against_differences():
    # strained cells with the densities of the same grid values over the
    # determinant; dE_xc/d epsilon = delta (E_xc - int V_xc n + B . m) + the
    # part of GGA, int V_H n = 2 E_H
    a = cell()
    grid = _dft.fft_grid(a, CUTOFF)
    rho = noncollinear(grid, 50, polarization=0.7)
    assert zeta(rho).max() > 0.5
    _, (eh, exc, density), gga = run(a, rho)
    voigt = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    analytic = np.array(gga) + np.array([1, 1, 1, 0, 0, 0]) * (exc - (density - 2 * eh))
    assert np.abs(gga).max() > 1e-4
    h = 1e-4
    for d, (i, j) in enumerate(voigt):
        e = np.zeros((3, 3))
        e[i, j] = e[j, i] = h if i != j else h
        energies = []
        for sign in (1, -1):
            strain = np.eye(3) + sign * e
            energies.append(run(a @ strain, rho / np.linalg.det(strain))[1][1])
        numeric = (energies[0] - energies[1]) / (2 * h)
        expected = analytic[d] * (2 if i != j else 1)
        assert numeric == pytest.approx(expected, rel=1e-7, abs=1e-11)
