# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The exchange-correlation functionals of the plane-wave DFT on the GPU against
libxc, point by point: the energy per volume and its derivatives by the spin
densities and by the products of their gradients, for LDA with both sets of
constants of Perdew and Wang and for PBE and PBEsol, polarized and not; and
the one energy of every density: odd, the same with spin and without, its first
and second derivatives those of its differences, where the density is small,
negative or more than fully polarized too."""

import math

import numpy as np
import pytest

from dft import gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

PARTS = {
    "lda_pw": ["lda_x", "lda_c_pw"],
    "lda_pw_mod": ["lda_x", "lda_c_pw_mod"],
    "pbe": ["gga_x_pbe", "gga_c_pbe"],
    "pbesol": ["gga_x_pbe_sol", "gga_c_pbe_sol"],
}


def points(n=2000, seed=0, polarized=True):
    rng = np.random.default_rng(seed)
    total = 10 ** rng.uniform(-3, 1, n)
    zeta = rng.uniform(-0.95, 0.95, n) if polarized else np.zeros(n)
    rho = np.stack([total * (1 + zeta) / 2, total * (1 - zeta) / 2], axis=1)
    # gradients of each spin density, of reduced gradients up to about 3
    scale = rho * np.cbrt(rho) * rng.uniform(0.05, 3.0, (n, 1))
    gu = rng.normal(size=(n, 3)) * scale[:, :1]
    gd = (
        gu * (rho[:, 1:] / rho[:, :1])
        if not polarized
        else rng.normal(size=(n, 3)) * scale[:, 1:]
    )
    sigma = np.stack([(gu * gu).sum(1), (gu * gd).sum(1), (gd * gd).sum(1)], axis=1)
    return rho, sigma


# the derivatives by sigma in the potential of each spin when both spins have
# the same gradient, which is all a calculation without spin uses
SHARE = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]])


def libxc(name, rho, sigma):
    pylibxc = pytest.importorskip("pylibxc")
    f = np.zeros(len(rho))
    v = np.zeros_like(rho)
    vs = np.zeros_like(sigma)
    for part in PARTS[name]:
        func = pylibxc.LibXCFunctional(part, "polarized")
        out = func.compute({"rho": rho.ravel(), "sigma": sigma.ravel()})
        f += out["zk"].ravel() * rho.sum(axis=1)
        v += out["vrho"].reshape(-1, 2)
        if "vsigma" in out:
            vs += out["vsigma"].reshape(-1, 3)
    return f, v, vs


@pytest.mark.parametrize("name", list(PARTS))
@pytest.mark.parametrize("polarized", [True, False])
def test_against_libxc(name, polarized):
    rho, sigma = points(polarized=polarized)
    f, v, vs = _dft.xc(name, rho, sigma, polarized=polarized)
    ef, ev, evs = libxc(name, rho, sigma)
    np.testing.assert_allclose(f, ef, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(v, ev, rtol=1e-9, atol=1e-12)
    if name.startswith("pbe"):
        if not polarized:
            vs, evs = vs @ SHARE, evs @ SHARE
        np.testing.assert_allclose(vs, evs, rtol=1e-9, atol=1e-12)
    else:
        assert not vs.any()


GGA = ("pbe", "pbe_pw", "pbesol", "pbesol_pw", "hse")


def wide(n=3000, seed=0, least=-8.0):
    """Densities from 10^least to 10, of either sign and a |zeta| up to 1.6 (a
    negative minority density), away from its kinks at 0 and 1, and gradients
    whose squares are 1e-10 to 1e3 of n^(8/3) of each spin."""
    rng = np.random.default_rng(seed)
    total = 10 ** rng.uniform(least, 1, n) * rng.choice([1.0, -1.0], n)
    zeta = np.concatenate(
        [rng.uniform(0.05, 0.95, n // 2), rng.uniform(1.05, 1.6, n - n // 2)]
    ) * rng.choice([1.0, -1.0], n)
    rho = np.stack([total * (1 + zeta) / 2, total * (1 - zeta) / 2], axis=1)
    size = np.abs(rho) ** (4 / 3) * 10 ** rng.uniform(-5, 1.5, (n, 2))
    cosine = rng.uniform(-0.9, 0.9, n)
    sigma = np.stack([size[:, 0] ** 2, cosine * size[:, 0] * size[:, 1], size[:, 1] ** 2], axis=1)  # fmt: skip
    return rho, sigma


def test_the_cut_and_names():
    rho = np.array([[1e-12, 1e-12], [0.5, 0.0], [0.3, 0.2], [-0.3, -0.2]])
    sigma = np.zeros((4, 3))
    f, v, vs = _dft.xc("pbe", rho, sigma, threshold=1e-10)
    assert f[0] == 0.0 and not v[0].any()  # below the threshold
    assert f[1] < 0.0 and np.isfinite(v[1]).all()  # a fully polarized point
    # without a gradient PBE is its LDA
    lda = _dft.xc("lda_pw_mod", rho, sigma)
    np.testing.assert_allclose(f[1:], lda[0][1:], rtol=1e-14)
    with pytest.raises(ValueError, match="no functional"):
        _dft.xc("b3lyp", rho, sigma)


@pytest.mark.parametrize("name", ["lda_pw", *GGA])
def test_odd_in_the_density(name):
    """E(-n) = -E(n) at the same gradients: ringing about zero cancels. The
    derivatives to rounding: with the spins' roles changed the sums of a GPU
    (fused multiply-adds) round differently in the last digit."""
    rho, sigma = wide()
    f, v, vs = _dft.xc(name, rho, sigma)
    g, w, ws = _dft.xc(name, -rho, sigma)
    np.testing.assert_allclose(g, -f, rtol=1e-12)
    np.testing.assert_allclose(w, v, rtol=1e-14)
    np.testing.assert_allclose(ws, -vs, rtol=1e-14)


def cancels(rho):
    """Where a spin density has the terms of HSE06's published form cancel: its
    potential there is rounded to 1e-7 (median) to 2e-5 of itself, to 4e-8 and
    less elsewhere, which differences of it multiply."""
    return ((np.abs(rho) > 5e-9) & (np.abs(rho) < 5e-8)).any(axis=1)


def steps(name, rho, sigma, i, size):
    """The two sides of a step of input i, relative to size, and its length."""
    sides = []
    for sign in (1.0, -1.0):
        x = np.concatenate([rho, sigma], axis=1)
        x[:, i] += sign * size
        sides.append(
            (x[:, i], *_dft.xc(name, x[:, :2], np.ascontiguousarray(x[:, 2:])))
        )
    (a, *plus), (b, *minus) = sides
    return a - b, plus, minus


@pytest.mark.parametrize("name", ["lda_pw", *GGA])
def test_derivatives_against_differences(name):
    """The potentials against differences of the energy, and the second
    derivatives against differences of the potentials, over densities from
    1e-8 to 10 of either sign: there is one smooth energy, without thresholds
    of the density above 1e-10 nor of the gradient. The median and the
    ninety-ninth percentile, as rounding ends in the differences of a few
    points; HSE06 without the densities where its form cancels, and with the
    rounding of its energy below 1e-6, 1e-13 to 1e-10 of it."""
    rho, sigma = wide()
    digits = 1e-12 if name == "hse" else 1e-15
    if name == "hse":
        kept = ~cancels(rho)
        assert kept.sum() > 2000
        rho, sigma = rho[kept], sigma[kept]
    _, v, vs = _dft.xc(name, rho, sigma)
    first = np.concatenate([v, vs], axis=1)
    second = _dft.xc_second(name, rho, sigma)
    assert np.isfinite(first).all() and np.isfinite(second).all()
    inputs = 5 if name != "lda_pw" else 2
    assert second.shape == (inputs, len(rho), 5)
    least = np.minimum(sigma[:, 0], sigma[:, 2])
    for i in range(inputs):
        size = 1e-3 * (np.abs(rho[:, i]) if i < 2 else least if i == 3 else sigma[:, i - 2])  # fmt: skip
        length, plus, minus = steps(name, rho, sigma, i, size)
        found = (plus[0] - minus[0]) / length
        rounding = digits * np.abs(plus[0]) / length
        held = rounding < 1e-6 * np.abs(first[:, i])
        assert held.sum() > 50
        off = np.abs(found - first[:, i])[held] / np.abs(first[held, i])
        assert np.median(off) < 1e-6 and np.quantile(off, 0.99) < 1e-4
        for j, (a, b) in enumerate(zip(np.concatenate(plus[1:], axis=1).T,
                                       np.concatenate(minus[1:], axis=1).T)):  # fmt: skip
            expected = second[i, :, j]
            held = digits * np.abs(a) / length < 1e-6 * np.abs(expected)
            if held.sum() < 100:
                continue
            off = np.abs((a - b) / length - expected)[held] / np.abs(expected[held])
            assert np.median(off) < 1e-5, (i, j)
            assert np.quantile(off, 0.99) < 2e-2, (i, j)


@pytest.mark.parametrize("name", ["lda_pw", *GGA])
def test_second_derivatives_are_finite(name):
    """From the threshold up, at no gradient and at huge ones, of spins that
    are equal, empty or negative; and those by the density and by the gradient
    alike of both spins are the sums."""
    n = 10 ** np.linspace(-9.7, 1.5, 4000)
    for ratio in (0.0, 1e-20, 1e-6, 1.0, 1e6):
        for down in (1.0, 0.0, -1e-6, -0.5):
            rho = np.stack([n, down * n], axis=1)
            g = ratio * n ** (8 / 3)
            sigma = np.stack([g, 0.5 * g, g], axis=1)
            by = _dft.xc_second(name, rho, sigma)
            assert np.isfinite(by).all(), (ratio, down)
            both = _dft.xc_second(name, rho, sigma, polarized=False)
            np.testing.assert_allclose(both[0], by[0] + by[1], rtol=1e-12, atol=1e-300)
            if name != "lda_pw":
                np.testing.assert_allclose(both[1], by[2] + by[3] + by[4], rtol=1e-12, atol=1e-300)  # fmt: skip


def test_the_minority_potential_goes_through_zero():
    """The potential of a spin where its density passes from a little to
    nothing to a little less than nothing, without a jump: a correlation held
    at full polarization there would change it by 0.2 hartree."""
    down = np.array([1e-9, 1e-12, 0.0, -1e-12, -1e-9])
    rho = np.stack([np.full(5, 0.3), down], axis=1)
    v = _dft.xc("lda_pw", rho, np.zeros((5, 3)))[1]
    assert np.ptp(v[:, 1]) < 5e-3 and np.ptp(v[1:4, 1]) < 5e-4
    np.testing.assert_allclose(v[:, 0], v[2, 0], atol=1e-8)


@pytest.mark.parametrize("name", ["lda_pw", *GGA])
def test_the_whole_density_through_zero(name):
    """Where the spins cancel and leave a moment, the energy is zero and it and
    the potentials pass continuously from a little more to a little less than
    no density, with either spin the positive one, and stay of the size of
    n_s^(1/3): a polarization without a bound would let them diverge. LDA's
    are linear in n there. With a GGA the gradient term n H goes to -n e(|n|),
    e the correlation energy of PW92 of full polarization, which at low
    density is -(a1 / b4) x^2 (1 - (b3 / b4) x + O(x^2)), x = rs^(-1/2): the
    potentials change by (4/3) (a1 / b4) x^2 (1 - (9/8) (b3 / b4) x), the same
    on both sides, and what is left is 48 n^(1/3) of that."""
    a1, b3, b4 = 0.20548, 3.3662, 0.62517  # PW92, full polarization
    t = np.array([1e-9, 1e-11, 0.0, -1e-11, -1e-9])
    for a in (1e-2, 1e-5, 1e-7):
        for up in (a, -a):
            rho = np.stack([up * (1 + t), -up * (1 - t)], axis=1)
            g = (a ** (4 / 3)) ** 2
            sigma = np.repeat([[g, 0.3 * g, g]], len(t), axis=0)
            f, v, _ = _dft.xc(name, rho, sigma)
            assert np.abs(f).max() < 1e-8 * a ** (4 / 3)
            assert abs(f[2]) < 1e-12 * a ** (4 / 3)
            assert np.abs(v).max() < 5.0 * a ** (1 / 3)
            np.testing.assert_allclose(v[2, 0], v[2, 1], rtol=1e-10)
            off = np.delete(v - v[2], 2, axis=0)
            if name == "lda_pw":
                assert np.abs(off).max() < 1e-8 * a ** (1 / 3)
                continue
            n = np.abs(np.delete(rho.sum(axis=1), 2))[:, None]
            x = np.cbrt(4 * math.pi / 3 * n) ** 0.5
            found = off / (4 / 3 * a1 / b4 * x**2)
            rest = np.abs(found - (1 - 9 / 8 * b3 / b4 * x))
            assert (rest < 50 * np.cbrt(n) + 1e-4).all()  # 1e-4: rounding of HSE06
            if a == 1e-7:  # so few that the growth by 100 of n nears 100^(1/3)
                growth = off[[0, 3]] / off[[1, 2]] / 100 ** (1 / 3)
                assert (growth > 0.98).all() and (growth < 1.0).all()


@pytest.mark.parametrize("name", GGA)
def test_the_gradient_in_the_limit_of_none(name):
    """vs, by which a change of the density with a gradient enters where the
    density has none, is that of a small gradient."""
    rho = np.array([[0.2, 0.2], [0.2, 0.05], [1e-3, 2e-3], [1e-7, 1e-7]])
    small = np.repeat(1e-8 * rho.min(axis=1)[:, None] ** (8 / 3), 3, axis=1)
    none, few = (_dft.xc(name, rho, s)[2] for s in (0.0 * small, small))
    assert (np.abs(none[:, 1]) > 0).all()
    np.testing.assert_allclose(few, none, rtol=1e-5)


def test_without_spin_as_with():
    """The same energy and derivatives, bit for bit: a density without spin is
    given as two halves, and those of the sum are of the density alone."""
    rng = np.random.default_rng(4)
    n = 10 ** rng.uniform(-9, 1, 200) * rng.choice([1.0, -1.0], 200)
    g2 = (np.abs(n) ** (4 / 3) * rng.uniform(0.0, 3.0, 200)) ** 2
    rho = np.stack([n / 2, n / 2], axis=1)
    sigma = np.stack([g2 / 4, g2 / 4, g2 / 4], axis=1)
    for name in GGA:
        f, v, vs = _dft.xc(name, rho, sigma)
        np.testing.assert_array_equal(vs[:, 0], vs[:, 2])
        np.testing.assert_allclose(v[:, 0], v[:, 1], rtol=1e-13)
        a = _dft.xc(name, rho, sigma, polarized=False)
        for x, y in zip(a, (f, v, vs)):
            np.testing.assert_array_equal(x, y)


def kinetic(rho, sigma, seed=1):
    """tau of each spin above its von Weizsaecker bound, alpha from 0 to 5."""
    rng = np.random.default_rng(seed)
    weizsaecker = sigma[:, [0, 2]] / (8 * rho)
    uniform = 0.3 * (6 * np.pi**2) ** (2 / 3) * rho ** (5 / 3)
    return weizsaecker + uniform * rng.uniform(0.0, 5.0, rho.shape)


@pytest.mark.parametrize("polarized", [True, False])
def test_r2scan_against_libxc(polarized):
    """r2SCAN against libxc's MGGA_X_R2SCAN and MGGA_C_R2SCAN, of the spin
    densities, the products of their gradients and the kinetic energy
    densities: the energy and every derivative."""
    rho, sigma = points(polarized=polarized)
    pylibxc = pytest.importorskip("pylibxc")
    tau = kinetic(rho, sigma)
    if not polarized:
        tau[:, 1] = tau[:, 0]
    f, v, vs, vt = _dft.xc("r2scan", rho, sigma, tau=tau, polarized=polarized)
    ef = np.zeros(len(rho))
    ev, evs, evt = np.zeros_like(rho), np.zeros_like(sigma), np.zeros_like(tau)
    for part in ("mgga_x_r2scan", "mgga_c_r2scan"):
        func = pylibxc.LibXCFunctional(part, "polarized")
        out = func.compute(
            {"rho": rho.ravel(), "sigma": sigma.ravel(), "tau": tau.ravel()}
        )
        ef += out["zk"].ravel() * rho.sum(axis=1)
        ev += out["vrho"].reshape(-1, 2)
        evs += out["vsigma"].reshape(-1, 3)
        evt += out["vtau"].reshape(-1, 2)
    np.testing.assert_allclose(f, ef, rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(v, ev, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(vt, evt, rtol=1e-8, atol=1e-12)
    if not polarized:
        vs, evs = vs @ SHARE, evs @ SHARE
    np.testing.assert_allclose(vs, evs, rtol=1e-9, atol=1e-12)


def test_r2scan_thresholds():
    """Small values as Quantum ESPRESSO gives them to libxc: nothing below a
    density of 1e-12, the exchange of an empty spin none, tau and sigma at
    their floors; r2SCAN is refused by the kernel of LDA and GGA."""
    rho = np.array([[4e-13, 4e-13], [0.3, 0.0], [0.3, 0.2]])
    sigma = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.0]])
    tau = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.0]])
    f, v, vs, vt = _dft.xc("r2scan", rho, sigma, tau=tau)
    assert f[0] == 0.0 and not v[0].any() and not vt[0].any()
    assert np.isfinite(
        np.concatenate([f[1:], v[1:].ravel(), vs[1:].ravel(), vt[1:].ravel()])
    ).all()
    # the empty spin of the second point gives no exchange: its sigma enters
    # through |grad n|^2 of the correlation alone, as s_ud does twice
    assert vs[1, 2] == pytest.approx(vs[1, 1] / 2, rel=1e-14)
    floor = _dft.xc("r2scan", rho, sigma, tau=np.maximum(tau, 1e-10))
    np.testing.assert_allclose(f, floor[0], rtol=1e-14)
    with pytest.raises(ValueError, match="meta-GGA"):
        _dft.xc("r2scan", rho, sigma)
