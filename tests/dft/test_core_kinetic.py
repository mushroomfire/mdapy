# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The kinetic energy densities of a PAW dataset for a meta-GGA, on the
processor: of full shells against closed forms, of the frozen core of datasets
against the von Weizsaecker bound, its smooth counterpart, what is refused; of
the partial waves against their gradients on directions; the strengths of the
one-center reference against differences of its energy, and PBE through it
against the divergence form; r2SCAN of the reference against its limits. With
the GPU, its strengths and energies against the reference, and PBE by the weak
form."""

import dataclasses
import math

import numpy as np
import pytest

from mdapy.calculators._dft import core_kinetic, paw
from mdapy.calculators._dft.core_spin import slope
from mdapy.calculators._dft.upf import read_upf

from dft import gpu, paw_reference, public, r2scan_reference

CARBON = "C.pbe-n-kjpaw_psl.1.0.0.UPF"
IRON = "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"


def meta_xc(name):
    return lambda rho, sigma, tau: r2scan_reference.xc(name, rho, sigma, tau)


def gpu_xc(name, spins):
    """The functional on the GPU, with its thresholds: name of a GGA."""
    _dft = gpu.module()

    def xc(rho, sigma, tau):
        return *_dft.xc(name, np.ascontiguousarray(rho), np.ascontiguousarray(sigma),
                        polarized=spins == 2, signed_gradient=spins == 2)[:3], 0 * tau  # fmt: skip

    return xc


def occupations(pp, spins):
    """Those of the free atom, those of a random positive matrix added."""
    rng = np.random.default_rng(7)
    b = paw.initial_becsum(pp, spins, 0.5 if spins == 2 else 0.0)
    count = sum(2 * p.angular + 1 for p in pp.projectors)
    i, j = np.triu_indices(count)
    for s in range(spins):
        a = rng.normal(size=(count, 3)) * 0.04
        b[s] += np.where(i == j, 1.0, 2.0) * (a @ a.T)[i, j]
    return b, rng.normal(size=b.shape) * 0.01


def test_full_shells():
    """1s and 2p of a nucleus of charge 3: tau = Z^2 n / 2 of 1s; of the
    closed 2p shell, R = c r exp(-Z r / 2), 6 / (8 pi) (R'^2 + 2 R^2 / r^2)."""
    r = np.exp(np.arange(2400) * 0.0075) * 1e-6
    z = 3.0
    s = 2 * z**1.5 * r * np.exp(-z * r)
    c = z**2.5 / math.sqrt(24)
    p = c * r**2 * np.exp(-z * r / 2)
    n, tau = core_kinetic.orbitals_density(r, [(1, 0)], [s])
    np.testing.assert_allclose(n, 2 * z**3 / math.pi * np.exp(-2 * z * r), rtol=1e-12)
    inside = (r > 1e-4) & (r < 8)
    np.testing.assert_allclose(tau[inside], z**2 / 2 * n[inside], rtol=1e-4)
    _, tau = core_kinetic.orbitals_density(r, [(2, 1)], [p])
    front = (c * np.exp(-z * r / 2)) ** 2
    exact = 6 / (8 * math.pi) * front * ((1 - z * r / 2) ** 2 + 2)
    np.testing.assert_allclose(tau[inside], exact[inside], rtol=1e-4)


@pytest.mark.parametrize("name", [CARBON, IRON])
def test_core_of_a_dataset(name):
    pp = read_upf(public.path(name))
    tau, smooth = core_kinetic.core_kinetic(pp, "pbe")
    r, n = pp.r, pp.paw.ae_core
    # not at the nucleus, where the slope of the relativistic 1s diverges
    seen = (r > 0.01) & (n > 1e-4)
    bound = slope(n, r)[seen] ** 2 / (8 * n[seen])
    if name == CARBON:  # one orbital: the bound itself
        np.testing.assert_allclose(tau[seen], bound, rtol=2e-3)
    else:
        assert (tau[seen] > bound * (1 - 1e-3)).all()
        assert (tau[seen] > 1.05 * bound).any()
    # the smooth one joins where the pseudo core charge does, and stays above
    # the bound of that charge where it is made
    apart = np.abs(pp.core - n) > 1e-6 * n
    join = np.flatnonzero(apart & (n > 1e-10))[-1] + 1
    assert 0.5 < r[join] < 1.0
    np.testing.assert_array_equal(smooth[join:], tau[join:])
    below = slope(pp.core, r)[:join] ** 2 / (8 * pp.core[:join])
    assert (smooth[:join] > below - 0.01 * smooth[0]).all()
    assert smooth[0] < 0.1 * tau[0]
    # its value, slope and bend there, from its polynomial inside
    c = np.polyfit(r[:join:20] ** 2, smooth[:join:20], 2)
    x = r[join]
    first = slope(tau, r)
    assert c @ [x**4, x**2, 1] == pytest.approx(tau[join], rel=1e-8)
    assert c @ [4 * x**3, 2 * x, 0] == pytest.approx(first[join], rel=1e-8)
    assert c @ [12 * x**2, 2, 0] == pytest.approx(slope(first, r)[join], rel=1e-8)


def test_without_a_core():
    hydrogen = read_upf(public.path("H.pbe-kjpaw_psl.1.0.0.UPF"))
    for tau in core_kinetic.core_kinetic(hydrogen, "pbe"):
        assert tau.shape == hydrogen.r.shape and not tau.any()
    carbon = read_upf(public.path(CARBON))
    tau, smooth = core_kinetic.core_kinetic(
        dataclasses.replace(carbon, core=None), "pbe"
    )
    assert tau.any() and not smooth.any()
    # a pseudo core charge that is the core charge
    same = dataclasses.replace(carbon, core=carbon.paw.ae_core)
    tau, smooth = core_kinetic.core_kinetic(same, "pbe")
    np.testing.assert_array_equal(tau, smooth)


def test_the_dataset_with_its_core():
    carbon = read_upf(public.path(CARBON))
    made = core_kinetic.dataset(carbon, "pbe")
    tau, smooth = core_kinetic.core_kinetic(carbon, "pbe")
    np.testing.assert_array_equal(made.paw.ae_core_tau, tau)
    np.testing.assert_array_equal(made.core_tau, smooth)
    assert made.projectors is carbon.projectors and carbon.core_tau is None
    # the same one as long as that of the file lives
    assert core_kinetic.dataset(carbon, "pbe") is made
    assert core_kinetic.dataset(made, "pbe") is made
    key = id(carbon)
    del carbon
    assert key not in core_kinetic._DATASETS


def test_a_core_that_is_not_that_of_the_dataset():
    carbon = read_upf(public.path(CARBON))
    r = carbon.r
    other = dataclasses.replace(carbon.paw, ae_core=carbon.paw.ae_core * (1 + 0.01 * np.cos(9 * r)))  # fmt: skip
    with pytest.raises(ValueError, match="do not give the core charge"):
        core_kinetic.core_kinetic(dataclasses.replace(carbon, paw=other), "pbe")
    with pytest.raises(ValueError, match="no core of closed shells"):
        core_kinetic.core_kinetic(dataclasses.replace(carbon, valence=3.0), "pbe")


def test_partial_waves_against_their_gradients():
    """1/2 sum becsum grad(phi_a) . grad(phi_b) on the directions, from the
    gradients of each partial wave, against its expansion in harmonics."""
    pp = read_upf(public.path(IRON))
    data = paw.onecenter(core_kinetic.dataset(pp, "pbe"), True, True)
    b, _ = occupations(pp, 1)
    r, y = data["r"], data["ylm"]
    n = pp.paw.augmentation_points
    functions = [(p, beta.angular**2 + m) for p, beta in enumerate(pp.projectors)
                 for m in range(2 * beta.angular + 1)]  # fmt: skip
    i, j = np.triu_indices(len(functions))
    for kind, waves in (("ae", pp.paw.ae_waves), ("ps", pp.paw.ps_waves)):
        c = np.zeros((data["l2"], data["ae"].shape[0]))
        for p, pair in enumerate(data["pair"]):
            c[:, pair] += b[0, p] * data["coef"][p]
        ells = [math.isqrt(lm) for lm in range(data["l2"])]
        found = np.einsum(
            "xl,lq,qlr->xr", y[:, : data["l2"]], c, data[kind + "_tau"][:, ells, :]
        )
        radial = slope(waves[:, :n] / r[:n], r[:n]) * r[:n]
        across = waves[:, :n] / r[:n]
        parts = [
            np.stack([y[:, lm, None] * radial[p] for p, lm in functions]),
            np.stack([data["dylmt"][:, lm, None] * across[p] for p, lm in functions]),
            np.stack([data["dylmp"][:, lm, None] * across[p] for p, lm in functions]),
        ]
        direct = sum(
            0.5 * np.einsum("p,pxr,pxr->xr", b[0], g[i], g[j], optimize=True)
            for g in parts
        )
        np.testing.assert_allclose(found[:, :n], direct, atol=1e-11 * np.abs(direct).max())  # fmt: skip
        assert not found[:, n:].any()


@pytest.mark.parametrize("spins", [1, 2])
@pytest.mark.parametrize("functional", ["r2scan", "pbe"])
def test_strengths_are_the_derivatives(spins, functional):
    pp = read_upf(public.path(CARBON))
    meta = functional == "r2scan"
    data = paw.onecenter(core_kinetic.dataset(pp, "pbe"), True, meta)
    b, x = occupations(pp, spins)
    xc = meta_xc(functional)
    _, d = paw_reference.weak(data, b, xc)
    h = 1e-3
    up, down = (paw_reference.weak(data, b + s * h * x, xc)[0]["total"] for s in (1, -1))  # fmt: skip
    assert (d * x).sum() == pytest.approx((up - down) / (2 * h), abs=1e-10)


def test_pbe_as_by_the_divergence():
    """PBE through the weak form: the energy of the divergence form, and its
    strengths to the error of that form."""
    pp = read_upf(public.path(CARBON))
    data = paw.onecenter(pp, True)
    b, _ = occupations(pp, 2)
    e, d = paw_reference.weak(data, b, meta_xc("pbe"))

    def xc(rho, sigma, polarized, signed):
        return r2scan_reference.xc("pbe", rho, sigma, np.zeros_like(rho))[:3]

    expected = np.zeros_like(d)
    for kind, sign in (("ae", 1.0), ("ps", -1.0)):
        rho = paw_reference.densities(data, b, kind)
        energy, v = paw_reference._xc(data, rho, data[kind + "_core"], "pbe", xc)
        assert e["xc_" + kind] == pytest.approx(energy, abs=1e-12)
        ells = [math.isqrt(lm) for lm in range(data["l2"])]
        f = data["ae"][:, None, :] if kind == "ae" else data["ps"][:, ells, :]
        f = np.broadcast_to(f, (f.shape[0], data["l2"], len(data["r"])))
        integral = np.einsum("slr,qlr,r->slq", v, f, data["inner"])
        expected += sign * np.einsum("pl,slp->sp", data["coef"], integral[..., data["pair"]])  # fmt: skip
    np.testing.assert_allclose(d, expected, atol=1e-5)


def test_the_reference_functional():
    """r2SCAN of the uniform gas: exchange of Slater, correlation of Perdew and
    Wang; the exact exchange of the hydrogen atom, -5/16 hartree, which one
    orbital gives to a few 1e-4; PBE has no tau."""
    n = np.array([0.002, 0.03, 0.8])
    half = np.stack([n / 2] * 2, 1)
    tau = 0.15 * (3 * math.pi**2) ** (2 / 3) * n ** (5 / 3)
    f = r2scan_reference.xc("r2scan", half, np.zeros((3, 3)), np.stack([tau] * 2, 1))[0]
    lda = r2scan_reference._energy("lda", n / 2, n / 2, 0 * n, 0 * n, 0 * n)
    np.testing.assert_allclose(f, lda, rtol=2e-6)
    r = np.exp(np.arange(2400) * 0.0075) * 1e-6
    density = np.exp(-2 * r) / math.pi
    e = r2scan_reference._exchange(density + 0j, 4 * density**2 + 0j, density / 2 + 0j)
    exchange = (4 * math.pi * r**3 * 0.0075 * e.real).sum()
    assert exchange == pytest.approx(-0.3125, abs=5e-4)
    vt = r2scan_reference.xc("pbe", half, np.zeros((3, 3)), np.stack([tau] * 2, 1))[3]
    assert not vt.any()


@pytest.mark.parametrize("spins", [1, 2])
@pytest.mark.parametrize("name, functional", [(CARBON, "r2scan"), (IRON, "r2scan"), (CARBON, "pbe"), (IRON, "pbe")])  # fmt: skip
def test_gpu_against_reference(name, functional, spins):
    """Two atoms of different occupations, atom by atom: the exchange and
    correlation by the weak form of the reference, the Hartree terms those of
    PBE."""
    _dft = gpu.device()
    pp = read_upf(public.path(name))
    meta = functional == "r2scan"
    data = paw.onecenter(core_kinetic.dataset(pp, "pbe"), True, meta)
    xc = meta_xc(functional) if meta else gpu_xc(functional, spins)
    width = data["functions"]
    first, x = occupations(pp, spins)
    atoms = [first, first + x]
    one = _dft.OneCenter([data], [0, 0], [width, width], spins, functional, weak=True)
    e, d = one.compute(np.ascontiguousarray(np.concatenate(atoms, axis=1)))
    count = first.shape[1]
    found = {"xc_ae": 0.0, "xc_ps": 0.0}
    zero = lambda rho, sigma, polarized, signed: (np.zeros(len(rho)), 0 * rho, 0 * sigma)  # fmt: skip # noqa: E731
    plain = paw.onecenter(pp, True)
    hartree = {"hartree_ae": 0.0, "hartree_ps": 0.0}
    for i, b in enumerate(atoms):
        parts, expected = paw_reference.weak(data, b, xc)
        coulomb, more = paw_reference.onecenter(plain, b, "pbe", zero)
        for k in found:
            found[k] += parts[k]
        for k in hartree:
            hartree[k] += coulomb[k]
        part = d[:, i * count : (i + 1) * count]
        scale = np.abs(expected + more).max()
        print(f"\n{name} {functional} {spins} D {np.abs(part - expected - more).max() / scale:.1e}")  # fmt: skip
        np.testing.assert_allclose(part, expected + more, rtol=0, atol=1e-11 * scale)
    for k, value in {**found, **hartree}.items():
        assert e[k] == pytest.approx(value, rel=1e-11, abs=1e-11), k


@pytest.mark.parametrize("spins", [1, 2])
def test_gpu_pbe_as_by_the_divergence(spins):
    _dft = gpu.device()
    pp = read_upf(public.path(IRON))
    data = paw.onecenter(pp, True)
    b, _ = occupations(pp, spins)
    b = np.ascontiguousarray(b)
    (e, d), (e_weak, d_weak) = (
        _dft.OneCenter([data], [0], [data["functions"]], spins, "pbe", weak=w).compute(
            b
        )  # fmt: skip
        for w in (False, True)
    )
    print(f"\nPBE {spins} {np.abs(d - d_weak).max():.1e} of {np.abs(d).max():.2f}")
    assert e_weak["total"] == pytest.approx(e["total"], abs=1e-11)
    # QE's divergence cuts the field's harmonics at lmax_rho + 2; the gap falls with more
    np.testing.assert_allclose(d_weak, d, rtol=0, atol=5e-4 * np.abs(d).max())


def test_gpu_refuses():
    _dft = gpu.device()
    pp = read_upf(public.path(CARBON))
    data = paw.onecenter(pp, True)
    with pytest.raises(ValueError, match="takes the kinetic energy densities"):
        _dft.OneCenter([data], [0], [data["functions"]], 1, "r2scan")
    with pytest.raises(ValueError, match="collinear spins"):
        _dft.OneCenter([data], [0], [data["functions"]], 4, "pbe", weak=True)
