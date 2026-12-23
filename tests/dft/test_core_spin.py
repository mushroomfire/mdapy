# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The spin density of the frozen cores, without a GPU: the finite elements
on the hydrogen-like atoms of Schroedinger and of Dirac, the density at a
nucleus of Thomson's radius, the functionals against libxc's values and their
limits, the exchange integrals of hydrogen-like orbitals, and the core orbitals
of a model atom against a solver of its own in Laguerre functions."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.calculators._dft import core_spin, paw
from mdapy.calculators._dft.core_spin import CoreSpin
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import CalculationFailed

from dft import public

DX = 0.0125


def mesh(z, reach=60.0):
    r = np.exp(np.arange(-9.0, math.log(reach * z), DX)) / z
    return r[: len(r) - 1 + len(r) % 2]


def shape(name, r):
    """Densities of a spin up and down, all positive, and their slopes."""
    a, b = 0.3 * np.exp(-1.1 * r), 0.2 * np.exp(-0.8 * r * r)
    return a, b, -1.1 * a, -1.6 * r * b


@pytest.mark.parametrize(
    "z, relativistic", [(1, False), (14, False), (14, True), (79, True)]
)
def test_hydrogen_like_atoms(z, relativistic):
    # 1s and 2p of Schroedinger, 1s of Dirac: c^2 (s - 1), s = sqrt(1 - (z / c)^2)
    r, light = mesh(z), core_spin.LIGHT
    s = math.sqrt(1 - (z / light) ** 2)
    for n, ell in ((1, 0),) if relativistic else ((1, 0), (2, 0), (2, 1)):
        points, w, f, df = core_spin.elements(
            r, z, 40.0 / z, s - 1 if relativistic else ell
        )
        x = r[points]
        measure, potential, e = w * x * x, -z / x, -0.5 * z * z
        make = np.linalg.inv(np.linalg.cholesky((f * measure) @ f.T))
        f, df = make @ f, make @ df
        for _ in range(30 if relativistic else 1):
            mass = 1 + (e - potential) / (2 * light**2) if relativistic else 1.0
            h = 0.5 * (df * measure / mass) @ df.T + (f * measure * potential) @ f.T
            h += 0.5 * ell * (ell + 1) * (f * w / mass) @ f.T
            values, vectors = np.linalg.eigh(h)
            e = values[n - ell - 1]
        expected = light**2 * (s - 1) if relativistic else -0.5 * z * z / n**2
        assert e == pytest.approx(expected, rel=2e-6)
        if ell == 0 and not relativistic:  # |psi(0)|^2 = z^3 / (pi n^3)
            density = np.zeros(len(r))
            density[points] = (vectors[:, n - 1] @ f) ** 2 / (4 * math.pi)
            contact = density @ core_spin.contact_weights(r, r * DX, z, False)
            assert contact == pytest.approx(z**3 / (math.pi * n**3), rel=1e-4)


def test_contact_weights():
    # the mean over Thomson's sphere of r^(2s - 2) exp(-2 z r), against a sum of
    # its own in log r from far below the mesh
    for z in (1, 30, 80):
        r = mesh(z)
        power = 2 * math.sqrt(1 - (z / core_spin.LIGHT) ** 2) - 2
        half = 0.5 * z / core_spin.LIGHT**2
        x = np.exp(np.linspace(-90, math.log(50 / z), 400001))
        f = x ** (power + 1) * np.exp(-2 * z * x) * half / (x + half) ** 2
        expected = np.trapezoid(f, np.log(x))
        weights = core_spin.contact_weights(r, r * DX, z, True)
        assert (r**power * np.exp(-2 * z * r)) @ weights == pytest.approx(
            expected, rel=2e-4
        )
    # a constant is its own mean
    r = mesh(1)
    assert core_spin.contact_weights(r, r * DX, 1, True).sum() == pytest.approx(
        1, rel=1e-3
    )


def test_functionals():
    # the uniform electron gas of Perdew and Wang (rs = 2, both polarizations),
    # and the exchange of a density of one spin, 2^(1/3) of that of none
    n = 3 / (4 * math.pi * 2.0**3)
    zero = 0.0
    exchange = -0.75 * (3 / math.pi) ** (1 / 3) * n ** (1 / 3)
    para = core_spin._energy("lda_pw", n / 2, n / 2, zero, zero, zero) / n
    ferro = (
        core_spin._energy("lda_pw", n * (1 - 1e-12), n * 1e-12, zero, zero, zero) / n
    )
    assert para - exchange == pytest.approx(-0.04476, abs=2e-5)
    assert ferro - 2 ** (1 / 3) * exchange == pytest.approx(-0.02390, abs=5e-5)
    # without gradients the others are LDA, "hse" less a quarter of the exchange
    assert core_spin._energy(
        "pbe", n / 2, n / 2, zero, zero, zero
    ) / n == pytest.approx(para)
    assert core_spin._energy(
        "hse", n / 2, n / 2, zero, zero, zero
    ) / n == pytest.approx(para - exchange / 4)
    # exchange of PBE at s = 1, 1 + kappa - kappa / (1 + mu / kappa); correlation
    # vanishes at great gradients
    for name, mu in (("pbe", 0.2195149727645171), ("pbesol", 10 / 81)):
        s2 = 1.0
        g = s2 * 4 * (3 * math.pi**2) ** (2 / 3) * n ** (8 / 3) / 4
        e = [core_spin._energy(k, n / 2, n / 2, x * g, x * g, x * g) / n
             for k in (name, "hse") for x in (1.0, 1e8)]  # fmt: skip
        factor = 1.804 - 0.804 / (1 + mu * s2 / 0.804)
        assert e[1] == pytest.approx(1.804 * exchange, rel=1e-4)
        if name == "pbe":
            assert e[0] - e[2] == pytest.approx(factor * exchange / 4)


@pytest.mark.parametrize("name", ["lda_pw", "pbe", "pbesol_pw", "hse"])
def test_potentials_are_the_derivatives(name):
    r = np.linspace(0.05, 3, 30)
    up, down, du, dd = shape(name, r)
    found = core_spin.potentials(name, up, down, du, dd)
    h = 1e-5

    def energy(a, b, c, d):
        return core_spin._energy(name, a, b, c * c, c * d, d * d)

    values = [up, down, du, dd]
    for i, derivative in enumerate(found):
        step = h * np.abs(values[i])
        plus = [v + step * (i == j) for j, v in enumerate(values)]
        minus = [v - step * (i == j) for j, v in enumerate(values)]
        numeric = (energy(*plus) - energy(*minus)) / (2 * step)
        np.testing.assert_allclose(derivative, numeric, rtol=1e-6, atol=1e-9)


def test_shells():
    assert core_spin.shells(0) == []
    assert core_spin.shells(2) == [(1, 0)]
    assert core_spin.shells(10) == [(1, 0), (2, 0), (2, 1)]
    assert core_spin.shells(28)[-1] == (3, 2)
    assert core_spin.shells(46)[-1] == (4, 2)
    assert core_spin.shells(60)[-1] == (4, 3)  # of 5d metals, 5s and 5p valence
    assert core_spin.shells(54)[-1] == (5, 1)
    assert core_spin.shells(68)[-1] == (4, 3)
    for wrong in (1, 5, 11, 47, 500):
        with pytest.raises(ValueError, match="closed shells"):
            core_spin.shells(wrong)


class Waves:
    """A model atom of charge z on a mesh: 1s2 (and 2s2 2p6) of hydrogen-like
    orbitals for the core of the file, and two valence functions, of an s and a
    p shell."""

    def __init__(self, z, core, functional, relativistic=False):
        self.r = r = mesh(z)
        self.z, self.name = z, functional
        s = 2 * z**1.5 * r * np.exp(-z * r)
        t = z - 2.5
        s2 = t**1.5 / math.sqrt(2) * r * (1 - t * r / 2) * np.exp(-t * r / 2)
        p2 = t**2.5 / math.sqrt(24) * r * r * np.exp(-t * r / 2)
        square = 2 * s**2 + (2 * s2**2 + 6 * p2**2 if core == 10 else 0)
        self.core = square / (4 * math.pi * r * r)
        a, b = 1.7, 1.4
        # smaller in the core than outside, but not zero there
        waves = np.array([r * (0.3 + r * r) * np.exp(-a * r), r * r * np.exp(-b * r)])
        waves /= np.sqrt((waves**2 * r * DX).sum(axis=1))[:, None]
        self.waves = waves
        valence = z - core
        occupations = np.array([2.0, valence - 2.0])
        functions = [(0, 0)] + [(1, m) for m in range(3)]
        pairs = [(i, j) for i in range(4) for j in range(i, 4)]
        self.diagonal = [pairs.index((i, i)) for i in range(4)]
        coef = np.zeros((len(pairs), 1))
        radial = [(0, 0), (0, 1), (1, 1)]
        for k, (i, j) in enumerate(pairs):
            coef[k, 0] = (i == j) / math.sqrt(4 * math.pi)
        pair = np.array(
            [radial.index((functions[i][0], functions[j][0])) for i, j in pairs]
        )
        data = {
            "coef": coef, "pair": pair, "ae_core": self.core,
            "ae": np.array([waves[p] * waves[q] for p, q in radial]),
        }  # fmt: skip
        pp = SimpleNamespace(
            element="X", r=r, rab=r * DX, valence=float(valence), atom=occupations @ waves**2,
            projectors=[SimpleNamespace(angular=0), SimpleNamespace(angular=1)],
            paw=SimpleNamespace(
                relativistic=relativistic, augmentation_points=len(r) + 1,
                occupations=occupations, ae_waves=waves,
            ),
        )  # fmt: skip
        self.occupations = occupations
        self.object = CoreSpin(pp, data, z, functional)

    def becsum(self, up, down):
        """Of occupations (s, p) of each spin, the p shared by its three."""
        out = np.zeros((1, 2, 10))
        for spin, (s, p) in enumerate((up, down)):
            out[0, spin, self.diagonal] = [s, p / 3, p / 3, p / 3]
        return out


def reference(model, shells, up, down, count=30):
    """The spin density of the core at the nucleus and the sum of the absolute
    values of its shells, without relativity, in
    Laguerre functions r^l exp(-a r) L_k^(2l + 2)(2 a r) on the points of Gauss
    and Laguerre's rule: the potential of the free atom, the exchange and
    correlation of the valence and the core's own spin."""
    z, r = model.z, model.r
    a = 0.75 * z
    x, w = np.polynomial.legendre.leggauss(1500)
    edge = 10.0
    x = edge * ((x + 1) / 2) ** 2  # denser at the nucleus
    w = edge * w * np.sqrt(x / edge)

    def interpolate(f):
        return np.interp(np.log(x), np.log(r), f)

    window = model.object.window

    def density(occupations):
        square = (
            occupations[0] * model.waves[0] ** 2 + occupations[1] * model.waves[1] ** 2
        )
        return square / (4 * math.pi * r * r)

    free = density(model.occupations)
    m = window * (density(up) - density(down))
    total = window * (density(up) + density(down)) + (1 - window) * free + model.core
    dt, dm = (interpolate(np.gradient(f, np.log(r)) / r) for f in (total, m))
    core, free, m, total = (interpolate(f) for f in (model.core, free, m, total))
    charge = 4 * math.pi * (core + free) * x * x * w
    hartree = np.cumsum(charge) / x + np.cumsum((charge / x)[::-1])[::-1] - charge / x
    bases = {}
    for ell in {s[1] for s in shells}:
        t, rows = 2 * a * x, [np.ones_like(x)]
        alpha = 2 * ell + 2
        rows.append(1 + alpha - t)
        for k in range(1, count - 1):
            rows.append(
                ((2 * k + 1 + alpha - t) * rows[k] - (k + alpha) * rows[k - 1])
                / (k + 1)
            )
        f = np.array(rows) * x**ell * np.exp(-a * x)
        f /= np.sqrt((f * f * w * x * x).sum(1))[:, None]
        low = np.zeros_like(f)  # dL_k/dt = -L_(k-1)^(alpha + 1), the sum of those below
        lower = np.array(rows)
        low[1:] = -np.cumsum(lower, axis=0)[:-1]
        scale = np.sqrt(((lower * x**ell * np.exp(-a * x)) ** 2 * w * x * x).sum(1))[
            :, None
        ]
        df = (
            2 * a * low * x**ell + lower * ((ell / x) * x**ell - a * x**ell)
        ) * np.exp(-a * x)
        bases[ell] = f, df / scale

    def coulomb(big, f):
        g = f * w
        inner, outer = (
            np.cumsum(g * x**big),
            np.cumsum((g / x ** (big + 1))[::-1])[::-1],
        )
        return (inner - 0.5 * g * x**big) / x ** (big + 1) + (
            outer - 0.5 * g / x ** (big + 1)
        ) * x**big

    squares = {
        (0, 0, 0): 1.0,
        (0, 1, 1): 1 / 3,
        (1, 0, 1): 1 / 3,
        (1, 1, 0): 1 / 3,
        (1, 1, 2): 2 / 15,
    }  # fmt: skip  (l, l', L): (3j)^2

    def operator(ell, own, other):  # minus the exchange with a full shell
        f, out = bases[ell][0], 0.0
        for (i, j, big), square in squares.items():
            if (i, j) == (ell, other):
                v = np.array([coulomb(big, g * own * x * x) for g in f])
                out = out - (2 * other + 1) * square * (f * own * w * x * x) @ v.T
        return out

    hybrid = model.name == "hse"
    waves = [interpolate(v / r) for v in model.waves]
    orbitals = [{s: 0 * x for s in shells}, {s: 0 * x for s in shells}]
    spin, slope_spin = 0 * x, 0 * x
    value = 0.0
    for _ in range(40):
        v = core_spin.potentials(
            model.name, 0.5 * (total + m + spin), 0.5 * (total - m - spin),
            0.5 * (dt + dm + slope_spin), 0.5 * (dt - dm - slope_spin),
        )  # fmt: skip
        spin, slope_spin, contacts, after = 0 * x, 0 * x, dict.fromkeys(shells, 0.0), []
        for i, sign in ((0, 1.0), (1, -1.0)):
            made = {}
            for n, ell in shells:
                f, df = bases[ell]
                local = (hartree - z / x + v[i]) * w * x * x + 0.5 * ell * (ell + 1) * w
                cross = (df * v[2 + i] * w * x * x) @ f.T
                h = 0.5 * (df * w * x * x) @ df.T + (f * local) @ f.T + cross + cross.T
                if hybrid:
                    for other, own in orbitals[i].items():
                        h += 0.25 * operator(ell, own, other[1])
                    for other, share in enumerate((up, down)[i]):
                        h += (
                            0.25
                            * share
                            / (2 * other + 1)
                            * operator(ell, waves[other], other)
                        )
                c = np.linalg.eigh(h)[1][:, n - ell - 1]
                made[n, ell] = c @ f
                share = sign * (2 * ell + 1) / (4 * math.pi)
                spin = spin + share * made[n, ell] ** 2
                slope_spin = slope_spin + 2 * share * made[n, ell] * (c @ df)
                if ell == 0:  # to the nucleus by the cusp
                    contacts[n, ell] += (
                        share * made[n, ell][0] ** 2 * (1 + 2 * z * x[0])
                    )
            after.append(made)
        orbitals = after
        before, value = value, sum(contacts.values())
        if abs(value - before) < 1e-6 * abs(value):
            break
    return value, sum(abs(c) for c in contacts.values())


def linear(r, potential, v, w, z, count=800):
    """The density at the nucleus of a 1s orbital without relativity in the
    potential (v, w) of core_spin.potentials, by linear elements up to 10 bohr
    on nodes denser at the nucleus."""
    nodes = 10 * (np.arange(count + 1) / count) ** 2
    h = np.diff(nodes)
    g, weights = np.polynomial.legendre.leggauss(4)
    q = (nodes[:-1, None] + h[:, None] * (g + 1) / 2).ravel()
    dq = (h[:, None] * weights / 2).ravel() * q * q
    k = np.repeat(np.arange(count), 4)
    f, df = np.zeros((count, len(q))), np.zeros((count, len(q)))
    b = np.tile((1 + g) / 2, count)
    at = np.arange(len(q))
    f[k, at], df[k, at] = 1 - b, -1 / h[k]
    inside = k + 1 < count  # the last node is zero
    f[k[inside] + 1, at[inside]], df[k[inside] + 1, at[inside]] = (
        b[inside],
        1 / h[k[inside]],
    )
    v, w = (np.interp(np.log(q), np.log(r), y) * dq for y in (potential + v, w))
    cross = (df * w) @ f.T
    make = np.linalg.inv(np.linalg.cholesky((f * dq) @ f.T))
    h = make @ (0.5 * (df * dq) @ df.T + (f * v) @ f.T + cross + cross.T) @ make.T
    return (make.T @ np.linalg.eigh(h)[1][:, 0])[0] ** 2 / (4 * math.pi)


def test_where_core_and_valence_meet():
    # a sharp step of the gradient potential, too sharp for few polynomials
    model = Waves(7, 2, "pbe")
    inner, r = model.object, model.r
    becsum = model.becsum((1.1, 3.0), (0.9, 0.0))
    spin = inner.spin_density(becsum)[0]
    up, down = (becsum @ inner.spherical)[0]
    m = inner.window * (up - down) + spin
    n = inner.window * (up + down) + (1 - inner.window) * inner.free + inner.core
    a, b = 0.5 * (n + m), 0.5 * (n - m)
    v = core_spin.potentials("pbe", a, b, np.gradient(a, np.log(r)) / r,
                             np.gradient(b, np.log(r)) / r)  # fmt: skip
    charge = 4 * math.pi * (inner.core + inner.free) * r * r * r * DX
    inside, outside = np.cumsum(charge), np.cumsum((charge / r)[::-1])[::-1]
    potential = (inside - 0.5 * charge) / r + outside - 0.5 * charge / r - 7 / r
    expected = linear(r, potential, v[0], v[2], 7) - linear(r, potential, v[1], v[3], 7)
    assert spin @ inner.contact == pytest.approx(expected, rel=3e-3)


@pytest.mark.parametrize(
    "z, core, functional", [(7, 2, "lda_pw"), (14, 10, "pbe"), (14, 10, "hse")]
)  # fmt: skip
def test_core_of_a_model_atom(z, core, functional):
    model = Waves(z, core, functional)
    inner = model.object
    p = (z - core) - 2.0
    up, down = (1.1, p), (0.9, 0.0)
    found = (inner.spin_density(model.becsum(up, down)) @ inner.contact)[0]
    expected, shells = reference(model, inner.shells, up, down)
    # the shells, 1s and 2s, have opposite signs
    assert shells > 0.01 and abs(found - expected) < 0.006 * shells
    # the other spin, none, and the electrons of the core
    turned = inner.spin_density(model.becsum(down, up)) @ inner.contact
    assert turned[0] == pytest.approx(-found, rel=1e-6)
    none = inner.spin_density(model.becsum((1.0, p / 2), (1.0, p / 2)))
    assert np.abs(none @ inner.contact).max() < 1e-9
    norms = [(o * o * inner.r * DX).sum() for o in inner.orbitals]
    np.testing.assert_allclose(norms, 1.0, rtol=1e-6)


def test_relativity_strengthens_the_contact():
    values = []
    for relativistic in (False, True):
        model = Waves(14, 10, "pbe", relativistic)
        m = model.object.spin_density(model.becsum((1.0, 2.0), (1.0, 0.0)))
        values.append((m @ model.object.contact)[0])
    assert 1.0 < values[1] / values[0] < 1.15


def test_exchange_integrals():
    # of hydrogen-like orbitals: <1s 1s | 1s 1s> = 5 z / 8, <1s 2p | 2p 1s> = 112 z / 6561
    z = 7
    model = Waves(z, 2, "hse")
    inner, r = model.object, model.r
    s = 2 * z**1.5 * r * np.exp(-z * r)
    p = z**2.5 / math.sqrt(24) * r * r * np.exp(-z * r / 2)
    c = (inner.bases[0][0] * inner.measure) @ (s / r)[inner.points]
    assert c @ c == pytest.approx(1, abs=1e-6)
    assert c @ inner.exchange(0, s, s, 0) @ c == pytest.approx(-5 * z / 8, rel=1e-6)
    assert c @ inner.exchange(0, p, p, 1) @ c == pytest.approx(
        -112 * z / 6561, rel=1e-6
    )


def test_no_core():
    r = mesh(1)
    waves = np.array([2 * r * np.exp(-r)])
    data = {"coef": np.array([[1 / math.sqrt(4 * math.pi)]]), "pair": np.array([0]),
            "ae": waves**2, "ae_core": 0 * r}  # fmt: skip
    pp = SimpleNamespace(
        element="X", r=r, rab=r * DX, valence=1.0, atom=waves[0] ** 2, projectors=[SimpleNamespace(angular=0)],
        paw=SimpleNamespace(relativistic=True, augmentation_points=len(r) // 2,
                            occupations=np.array([1.0]), ae_waves=waves),
    )  # fmt: skip
    inner = CoreSpin(pp, data, 1, "pbe")
    assert inner.shells == [] and not inner.spin_density(np.ones((2, 2, 1))).any()
    # 1s of hydrogen, 1 / pi
    assert inner.spherical[0] @ inner.contact == pytest.approx(1 / math.pi, rel=1e-3)


@pytest.mark.parametrize(
    "name, z, contact", [("N.pbe-n-kjpaw_psl.1.0.0.UPF", 7, -0.4426),
                         ("Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", 26, None)]
)  # fmt: skip
def test_cores_of_datasets(name, z, contact):
    pp = read_upf(public.path(name))
    data = paw.onecenter(pp, False)
    inner = CoreSpin(pp, data, z, "pbe")
    r, rab = inner.r, inner.rab
    core = sum(2 * (2 * ell + 1) * (o / r) ** 2 / (4 * math.pi)
               for (_, ell), o in zip(inner.shells, inner.orbitals))  # fmt: skip
    # the core orbitals solved here against the core density of the file
    assert 4 * math.pi * (core * r * r * rab).sum() == pytest.approx(
        z - pp.valence, rel=1e-4
    )
    assert core @ inner.contact == pytest.approx(inner.core @ inner.contact, rel=3e-3)
    off = 4 * math.pi * (np.abs(core - inner.core) * r * r * rab).sum()
    assert off < 5e-5 * (z - pp.valence)  # 1e-4 and more without v_xc in the mass
    if contact is None:
        return
    # three 2p electrons up: the 1s shell of an all-electron radial atom, in
    # 1/bohr^3 (of ld1.x of Quantum ESPRESSO 7.6 the same to 0.0002)
    functions = [(p, b.angular) for p, b in enumerate(pp.projectors)
                 for _ in range(2 * b.angular + 1)]  # fmt: skip
    pairs = [(i, j) for i in range(len(functions)) for j in range(i, len(functions))]
    becsum = np.zeros((1, 2, len(pairs)))
    for i, (p, ell) in enumerate(functions):
        if pp.paw.occupations[p] > 0:
            becsum[0, :, pairs.index((i, i))] = (1.0, 1.0) if ell == 0 else (1.0, 0.0)
    spin = inner.spin_density(becsum)[0]
    assert spin @ inner.contact == pytest.approx(contact, rel=0.02)


def test_a_core_that_does_not_stand_still(monkeypatch):
    model = Waves(7, 2, "pbe")
    becsum = model.becsum((1.1, 3.0), (0.9, 0.0))
    with pytest.raises(CalculationFailed, match="core of X is not finite"):
        model.object.spin_density(becsum * np.nan)
    monkeypatch.setattr(core_spin, "_STEPS", 2)
    with pytest.raises(
        CalculationFailed, match="core of X at the nucleus still changes .* 2 steps"
    ):
        model.object.spin_density(becsum)


def test_many_atoms_of_a_heavy_core_stand_still():
    """The rounding of the density at a heavy nucleus is no failure."""
    pp = read_upf(public.path("Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"))
    inner = CoreSpin(pp, paw.onecenter(pp, False), 26, "pbe")
    size = sum(2 * b.angular + 1 for b in pp.projectors)
    pairs = [(i, j) for i in range(size) for j in range(i, size)]
    ells = [b.angular for b in pp.projectors for _ in range(2 * b.angular + 1)]
    becsum = np.zeros((12, 2, len(pairs)))
    rng = np.random.default_rng(0)
    for i, ell in enumerate(ells):
        if ell == 2:
            becsum[:, 0, pairs.index((i, i))] = 0.5
            becsum[:, 1, pairs.index((i, i))] = 0.5 * rng.random(12)
    contact = inner.spin_density(becsum) @ inner.contact
    assert np.isfinite(contact).all() and (contact < 0).all()


def test_hyperfine_refuses_r2scan():
    from mdapy.errors import InvalidParameter
    from mdapy.properties._hyperfine import _hyperfine

    with pytest.raises(InvalidParameter, match="take no r2scan yet"):
        _hyperfine({}, [], "r2scan")
