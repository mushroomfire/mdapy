# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The fine structure of X-ray absorption: the self energy against its integral, the
scattering by a well against the closed form, paths against products of free propagators
projected on spheres, sums over pairs written out, and the invariances of the whole."""

import math
import os
import re
import subprocess

import numpy as np
import pytest

import mdapy
from mdapy import Box, System, _core
from mdapy.analysis.xray import EXAFS, EXAFSResult, _fine_structure, _muffin_tins
from mdapy.build import build_crystal
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList
from mdapy.properties._free_atoms import free_atom, orbital
from mdapy.visualization import plot

native = _core.analysis
LIGHT = 137.035999084
ENERGY = 3.80998211  # eV Å^2


# ----- the electron gas -----


def self_energy(k, fermi, table=False):
    k, fermi = (np.array(x, float, ndmin=2) for x in np.broadcast_arrays(k, fermi))
    return native.self_energy(k, fermi, table)[0]


def integral_of_self_energy(k, kf):
    """That of the plasmon, the energy slightly off the real axis and taken to it."""
    square = 4 * kf**3 / (3 * math.pi)
    q = (np.arange(3_000_000) + 0.5) * 15 * (k + kf) / 3_000_000
    w = np.sqrt(square + kf**2 * q**2 / 3 + q**4 / 4)
    low, high = (k - q) ** 2, (k + q) ** 2

    def at(eta):
        e = 0.5 * k**2 + 1j * eta
        above = np.where(
            high > kf**2,
            -np.log((e - w - high / 2) / (e - w - np.maximum(low, kf**2) / 2)),
            0,
        )
        e = e.conjugate()
        below = np.where(
            low < kf**2,
            -np.log((e + w - np.minimum(high, kf**2) / 2) / (e + w - low / 2)),
            0,
        )
        return (square / (2 * math.pi * k) * (above + below) / (w * q)).sum() * q[0] * 2

    return 2 * at(1e-3) - at(2e-3)


@pytest.mark.parametrize("rs", [1.5, 3.0])
@pytest.mark.parametrize("x", [1.3, 1.9, 3.0, 8.0])
def test_the_self_energy_is_its_integral(rs, x):
    kf = (9 * math.pi / 4) ** (1 / 3) / rs
    k = x * kf
    log = math.log((x + 1) / (x - 1))
    exchange = -kf / math.pi * (1 + (1 - x * x) / (2 * x) * log)
    found = self_energy(k, kf)[0]
    expected = exchange + integral_of_self_energy(k, kf)
    assert found.real == pytest.approx(expected.real, abs=2e-5)
    assert found.imag == pytest.approx(expected.imag, abs=2e-5)


def test_the_loss_begins_with_the_plasmon():
    """Below the energy of a plasmon above the Fermi level nothing is lost; then it is
    the integral over the plasmons that energy and momentum allow."""
    kf = 0.9
    square = 4 * kf**3 / (3 * math.pi)
    start = math.sqrt(kf**2 + 2 * math.sqrt(square))
    assert np.all(self_energy(np.linspace(kf * 1.001, start, 20), kf).imag == 0)
    for k in (1.8, 3.0, 7.0):
        q = (np.arange(2_000_000) + 0.5) * 2 * k / 2_000_000
        w = np.sqrt(square + kf**2 * q**2 / 3 + q**4 / 4)
        left = k**2 - 2 * w  # the square of the momentum after the loss
        allowed = left > np.maximum((k - q) ** 2, kf**2)
        loss = square / (2 * k) * np.sum(allowed / (q * w)) * 2 * q[0]
        assert self_energy(k, kf)[0].imag == pytest.approx(-loss, rel=1e-4)


def test_the_self_energy_at_the_fermi_level():
    """It is near the potential of exchange and correlation of the electron gas."""
    for rs in (2.0, 4.0):
        kf = (9 * math.pi / 4) ** (1 / 3) / rs
        density = np.array([kf**3 / (3 * math.pi**2)])
        known = _muffin_tins._exchange_correlation(density)[0]
        assert self_energy(kf * (1 + 1e-9), kf)[0].real == pytest.approx(
            known, rel=0.06
        )


def test_the_table_of_the_self_energy():
    rng = np.random.default_rng(0)
    kf = (9 * math.pi / 4) ** (1 / 3) / np.exp(rng.uniform(-1.0, 2.3, 3000))
    k = np.sqrt(kf**2 + rng.uniform(0.2, 10, 3000) ** 2)
    exact = self_energy(k, kf) - self_energy(kf * (1 + 1e-9), kf).real
    change = np.abs(self_energy(k, kf, table=True) - exact)
    assert np.percentile(change, 99) < 1e-3  # hartree
    assert change.max() < 5e-3


# ----- a muffin tin -----


def hankel(l, z):  # noqa: E741
    """The outgoing spherical Hankel function by its finite sum."""
    f = math.factorial
    terms = sum(
        f(l + m) / (f(m) * f(l - m)) * (1j / (2 * z)) ** m for m in range(l + 1)
    )
    return (-1j) ** (l + 1) * np.exp(1j * z) / z * terms


def bessel(l, z):  # noqa: E741
    return 0.5 * (hankel(l, z) + np.conj(hankel(l, np.conj(z))))


def slope(f, l, z):  # noqa: E741
    """The derivative of z f_l(z)."""
    lower = f(l - 1, z) if l else {hankel: 1j * f(0, z), bessel: np.cos(z) / z}[f]
    return z * lower - l * f(l, z)


def well(inside, outside, radius, kappas, steps=900, weight=None):
    """The amplitudes of a flat complex well by the kernel."""
    r, stretch, step = _muffin_tins._mesh(1e-5, radius, 8.0)
    momentum = np.sqrt(outside * (2 + outside / LIGHT**2))
    return native.muffin_tin_scattering(
        radius=r, stretch=stretch, step=step, charge=0.0,
        kinetic=np.broadcast_to(inside[:, None], (len(inside), len(r))).copy(),
        outside=outside, momentum=momentum, kappas=np.array(kappas, np.int32),
        weight=np.zeros(0) if weight is None else weight(r),
    )  # fmt: skip


def test_a_flat_well_scatters_as_its_closed_form():
    """Both components of the Dirac equation are continuous at the edge."""
    radius = 2.4
    outside = 0.5 * np.array([1.5, 3.0, 5.0, 9.0]) ** 2 + 0.05j
    inside = outside + 2.0 + 0.1j
    kappas = [-1, 1, -2, 2, -3, 4, -5]
    t, overlap = well(inside, outside, radius, kappas)
    assert overlap.shape == (0, len(kappas))
    q = np.sqrt(inside * (2 + inside / LIGHT**2))
    p = np.sqrt(outside * (2 + outside / LIGHT**2))
    for c, kappa in enumerate(kappas):
        l = kappa if kappa > 0 else -kappa - 1  # noqa: E741
        z = q * radius
        large = z * bessel(l, z)
        small = (q * slope(bessel, l, z) + kappa * large / radius) / (
            2 + inside / LIGHT**2
        )
        ratio = (-kappa * large / radius + (2 + outside / LIGHT**2) * small) / large
        z = p * radius
        known = (
            1j * (ratio * z * bessel(l, z) - p * slope(bessel, l, z))
            / (ratio * z * hankel(l, z) - p * slope(hankel, l, z))
        )  # fmt: skip
        np.testing.assert_allclose(t[:, c], known, atol=3e-7)


def test_a_real_well_loses_nothing_and_no_well_scatters_nothing():
    outside = 0.5 * np.linspace(0.4, 9, 30) ** 2 + 0j
    kappas = [*range(-20, 0), *range(1, 20)]
    t, _ = well(outside + 3.0, outside, 2.0, kappas)
    np.testing.assert_allclose(np.abs(1 + 2j * t), 1, atol=1e-10)
    t, _ = well(outside, outside, 2.0, kappas)
    assert np.abs(t).max() < 1e-6


def test_the_overlap_with_a_free_wave():
    outside = 0.5 * np.array([1.0, 2.0, 6.0]) ** 2 + 0j
    radius = 3.0
    _, overlap = well(
        outside, outside, radius, [-1, -3], weight=lambda r: np.exp(-r) * r
    )
    p = np.sqrt(outside * (2 + outside / LIGHT**2))
    r = (np.arange(200_000) + 0.5) * radius / 200_000
    for c, l in enumerate((0, 2)):  # noqa: E741
        z = np.outer(p, r)
        known = (z * bessel(l, z) * r * np.exp(-r)).sum(axis=1) * r[0] * 2
        np.testing.assert_allclose(overlap[:, c], known, rtol=1e-5)


def test_the_orbital_of_an_atom():
    """Two 1s orbitals are the density of helium."""
    atom = free_atom("He")
    large = orbital(atom, "1s", 1)
    density = 4 * np.pi * atom.r**2 * atom.density
    inside = density > 1e-6
    np.testing.assert_allclose(2 * large[inside] ** 2, density[inside], rtol=1e-3)


# ----- paths -----


def harmonics(top, v):
    """Orthonormal functions on the sphere for l = 0 to top, (top + 1)^2 of them."""
    x, y, z = (v / np.linalg.norm(v, axis=-1, keepdims=True)).T
    sine, angle = np.sqrt(np.maximum(1 - z * z, 0)), np.arctan2(y, x)
    out = []
    for l in range(top + 1):  # noqa: E741
        for m in range(-l, l + 1):
            a = abs(m)
            before, now = 0 * z, sine**a * math.sqrt(1 / (4 * math.pi))
            for i in range(1, a + 1):
                now = now * math.sqrt((2 * i + 1) / (2 * i))
            for j in range(a + 1, l + 1):
                c = math.sqrt((4 * j * j - 1) / (j * j - a * a))
                d = math.sqrt(((j - 1) ** 2 - a * a) / (4 * (j - 1) ** 2 - 1))
                before, now = now, c * (z * now - d * before)
            out.append(now * np.exp(1j * m * angle))
    return np.array(out)


def propagator(bond, p, top):
    """The wave h_l Y_lm of an atom around the next: its parts j_l Y_lm there, by the
    integral over a small sphere."""
    size = 0.8
    x, w = np.polynomial.legendre.leggauss(20)
    phi = np.arange(40) * 2 * np.pi / 40
    sine = np.sqrt(1 - x * x)[:, None]
    ball = np.stack(
        [sine * np.cos(phi), sine * np.sin(phi), np.broadcast_to(x[:, None], (20, 40))],
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(w, 40) * 2 * np.pi / 40
    at = bond + size * ball
    far = np.linalg.norm(at, axis=1)
    order = np.repeat(np.arange(top + 1), 2 * np.arange(top + 1) + 1)
    waves = harmonics(top, at) * np.array([1j**n * hankel(n, p * far) for n in order])
    local = harmonics(top, ball).conj() * weights
    small = np.array([1j**n * bessel(n, p * size) for n in order])
    return 1j * (local @ waves.T) / small[:, None]


def exact_path(points, ts, final, p):
    """The closed path over points from and to the absorber: the trace of the product
    of propagators and amplitudes, divided by the 2 l + 1 of the final wave."""
    top = len(ts[0]) - 1
    order = np.repeat(np.arange(top + 1), 2 * np.arange(top + 1) + 1)
    stops = [np.zeros(3), *points, np.zeros(3)]
    product = np.diag((order == final).astype(complex))
    for a, b, t in zip(stops[:-1], stops[1:], [*ts, np.ones(top + 1)]):
        product = (t[order, None] * propagator(b - a, p, top)) @ product
    return np.trace(product[order == final][:, order == final]) / (2 * final + 1)


def all_paths(places, kinds, t, final, p, longest):
    """Every path over two and three atoms, kinds[i] the row of t and the last row the
    absorber."""
    stops = [*places, np.zeros(3)]
    rows = [*kinds, len(t) - 1]
    n, found = len(places), []
    sequences = [(i, j) for i in range(n) for j in range(n) if i != j]
    sequences += [
        (i, j, k) for i in range(n) for j in range(n + 1) for k in range(n)
        if i != j and j != k
    ]  # fmt: skip
    for path in sequences:
        points = [stops[i] for i in path]
        line = np.array([np.zeros(3), *points, np.zeros(3)])
        if 0.5 * np.linalg.norm(np.diff(line, axis=0), axis=1).sum() <= longest:
            found.append(exact_path(points, [t[rows[i]] for i in path], final, p))
    return np.array(found)


def kernel_paths(
    places, kinds, t, finals, momentum, longest, *, starts=None, **options
):
    """The kernel with amplitudes t (kinds, K, L) at the momenta of the result."""
    momentum = np.asarray(momentum, complex)
    given = {
        "probes": np.zeros(1, np.int32), "fade": 1e-9, "weakest": 0.0, "bin": 1e-4,
        "blocks": 1, "fine": momentum, "interpolation": np.eye(len(momentum)),
    }  # fmt: skip
    values, two, three = native.scattering_paths(
        starts=np.array([0, len(places)] if starts is None else starts),
        positions=np.asarray(places, float), kinds=np.array(kinds, np.int32),
        t=np.asarray(t, complex), momentum=momentum,
        final_waves=np.array(list(finals), np.int32),
        finals=np.array([np.broadcast_to(f, len(momentum)) for f in finals.values()],
                        complex),
        longest=longest, **(given | options),
    )  # fmt: skip
    return values, two, three


PLACES = np.array([[2.3, 0.4, 0.3], [0.2, 2.5, -0.5], [1.4, 1.1, 2.0]])


def some_amplitudes(waves, momenta, seed=3, top=8):
    """(3, K, L) exp(i delta) sin(delta) of random phase shifts up to a wave."""
    rng = np.random.default_rng(seed)
    delta = np.zeros((3, momenta, top))
    delta[:, :, :waves] = rng.uniform(-1.2, 1.2, (3, momenta, waves))
    return np.exp(1j * delta) * np.sin(delta)


@pytest.mark.parametrize("final", [0, 1])
def test_paths_of_s_and_p_waves_are_exact(final):
    """The six terms of the separable propagator are all there are for l <= 1."""
    momentum = [3.0 + 0.05j, 6.0 + 0.1j]
    t = some_amplitudes(2, 2)
    kinds = [0, 1, 0]
    for longest in (4.3, 8.0):  # two atoms alone, then three
        found, two, three = kernel_paths(
            PLACES, kinds, t, {final: 1.0}, momentum, longest
        )
        assert two > 0 and (three > 0) == (longest > 5)
        for k, p in enumerate(momentum):
            known = all_paths(PLACES, kinds, t[:, k, :2], final, p, longest).sum()
            assert abs(found[0, k] - known) < 2e-6 * abs(known)


def test_paths_of_higher_waves():
    """For more waves, and for a d wave at the absorber, the terms left out are of the
    second order in 1 / (p r) at least: they fall fast with the distance."""
    momentum = [8.0 + 0.02j]
    t = some_amplitudes(4, 1)
    for final in (1, 2):
        change = []
        for scale in (1, 2, 4):
            places = scale * PLACES
            found, _, _ = kernel_paths(
                places, [0, 1, 0], t, {final: 1.0}, momentum, 4.3 * scale, bin=1e-5
            )
            known = all_paths(
                places, [0, 1, 0], t[:, 0, :4], final, momentum[0], 4.3 * scale
            )
            change.append(abs(found[0, 0] - known.sum()) / np.linalg.norm(known))
        assert (
            change[0] < 0.02 and change[1] < change[0] / 3 and change[2] < change[1] / 3
        )


def test_paths_turn_and_permute_with_the_atoms():
    rng = np.random.default_rng(5)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    momentum = [5.0 + 0.1j]
    t = some_amplitudes(6, 1)
    places = np.vstack([PLACES, [-1.9, 1.5, 0.4], [0.1, -0.2, -2.6]])
    kinds = np.array([0, 1, 0, 1, 1])
    options = ({1: 0.7, 2: 0.3j}, momentum, 6.5)
    found = kernel_paths(places, kinds, t, *options)[0]
    turned = kernel_paths(places @ turn.T, kinds, t, *options)[0]
    np.testing.assert_allclose(turned, found, rtol=1e-6)
    # a path walked backwards differs only by the terms left out
    order = rng.permutation(5)
    other = kernel_paths(places[order], kinds[order], t, *options)[0]
    np.testing.assert_allclose(other, found, rtol=0.05)
    # two final waves are the sum of each
    parts = [kernel_paths(places, kinds, t, {w: f}, *options[1:])[0]
             for w, f in options[0].items()]  # fmt: skip
    np.testing.assert_allclose(sum(parts), found, rtol=1e-10)


def test_bins_blocks_fading_and_the_choice_of_paths():
    momentum = [4.0 + 0.1j, 9.0 + 0.1j]
    t = some_amplitudes(5, 2)
    rng = np.random.default_rng(1)
    places = rng.normal(size=(24, 3))
    places *= (2.2 + 1.2 * rng.random((24, 1))) / np.linalg.norm(places, axis=1)[
        :, None
    ]
    kinds = rng.integers(0, 2, 24)
    options = ({1: 1.0}, momentum, 5.5)
    each = [
        kernel_paths(places[i : i + 4], kinds[i : i + 4], t, *options)[0][0]
        for i in range(0, 24, 4)
    ]
    starts = np.arange(0, 25, 4)
    mean = kernel_paths(places, kinds, t, *options, starts=starts)[0]
    np.testing.assert_allclose(mean[0], np.mean(each, axis=0), rtol=1e-9)
    blocks = kernel_paths(places, kinds, t, *options, starts=starts, blocks=3)[0]
    np.testing.assert_allclose(blocks[1], np.mean(each[2:4], axis=0), rtol=1e-9)
    # a path between two bins is shared by them: an error of the square of the width
    coarse = kernel_paths(places, kinds, t, *options, starts=starts, bin=0.002)[0]
    np.testing.assert_allclose(coarse, mean, atol=2e-3 * np.abs(mean).max())
    # one path fades with the squared cosine of its place before the end
    full, two, three = kernel_paths(PLACES[:2], [0, 0], t, {1: 1.0}, momentum, 4.3)
    assert (two, three) == (1, 0)
    line = np.array([np.zeros(3), *PLACES[:2], np.zeros(3)])
    half = 0.5 * np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    faded = kernel_paths(PLACES[:2], [0, 0], t, {1: 1.0}, momentum, 4.3, fade=1.0)[0]
    share = math.cos(0.5 * math.pi * (half - 3.3)) ** 2
    np.testing.assert_allclose(faded, share * full, rtol=1e-3)
    # the stronger half of the paths is most of the sum
    _, two, three = kernel_paths(places, kinds, t, *options, starts=starts)
    _, fewer, less = kernel_paths(
        places, kinds, t, *options, starts=starts, weakest=1e-3
    )
    assert fewer < two and less < three


def test_the_kernels_refuse_arrays_that_do_not_fit():
    momentum = [4.0 + 0.1j]
    t = some_amplitudes(2, 1)
    with pytest.raises(ValueError, match="atoms"):
        kernel_paths(PLACES, [0, 0], t, {1: 1.0}, momentum, 5.0)
    with pytest.raises(ValueError, match="amplitudes"):
        kernel_paths(PLACES, [0, 0, 0], t, {3: 1.0}, momentum, 5.0)
    with pytest.raises(ValueError, match="kind"):
        kernel_paths(PLACES, [0, 0, 7], t, {1: 1.0}, momentum, 5.0)
    with pytest.raises(ValueError, match="blocks"):
        kernel_paths(PLACES, [0, 0, 0], t, {1: 1.0}, momentum, 5.0, blocks=2)
    with pytest.raises(ValueError, match="positive"):
        native.self_energy(np.zeros((1, 1)), np.ones((1, 1)), False)


# ----- single scattering -----


@pytest.mark.parametrize("final", [0, 1, 2])
def test_single_scattering_is_the_path_over_one_atom(final):
    t = some_amplitudes(4, 2, top=4)[0]
    p = np.array([2.0 + 0.1j, 7.0 + 0.05j])
    bond = np.array([1.5, -1.2, 1.9])
    r = np.linalg.norm(bond)
    found = _fine_structure._amplitude(t, p, np.array([r]), final)[0]
    found = found * np.exp(2j * p * r) / r**2
    for k in range(2):
        known = exact_path([bond], [t[k]], final, p[k])
        assert found[k] == pytest.approx(known, rel=1e-9)


def test_far_away_it_is_the_amplitude_of_plane_waves():
    t = some_amplitudes(4, 1, top=4)[0]
    p, r = np.array([6.0 + 0j]), np.array([4000.0])
    back = np.sum((-1.0) ** np.arange(4) * (2 * np.arange(4) + 1) * t[0])
    for final in (0, 1, 2):
        found = _fine_structure._amplitude(t, p, r, final)[0, 0]
        assert found == pytest.approx((-1) ** final * back / p[0] ** 2, rel=3e-3)


def dimer(distance=2.3, elements=("Al", "Al")):
    return System(
        [[5.0, 5, 5], [5 + distance, 5, 5]],
        Box(np.eye(3) * 12, pbc=(False,) * 3),
        elements=list(elements),
    )


def disordered(seed=0, repeat=3, spread=0.08, elements="Al"):
    crystal = build_crystal("fcc", 4.05, elements="Al", repeat=(repeat,) * 3)
    rng = np.random.default_rng(seed)
    x = crystal["positions"] + rng.normal(0, spread, (len(crystal), 3))
    symbols = rng.choice(list(elements.split()), len(crystal)).tolist()
    return System(x, crystal.box, elements=symbols)


@pytest.fixture
def found(monkeypatch):
    """What the muffin tins gave in the last calculation."""
    kept = {}
    original = _muffin_tins.scattering

    def scattering(*args):
        kept["of"] = original(*args)
        return kept["of"]

    monkeypatch.setattr(_muffin_tins, "scattering", scattering)
    return kept


def test_single_scattering_is_the_sum_over_pairs(found):
    frame = disordered(elements="Al O")
    cutoff = 5.0
    result = EXAFS("Al", cutoff=cutoff, multiple_scattering=False).compute(frame)
    of = found["of"]
    momentum = of.momentum / _muffin_tins.BOHR
    assert of.elements == ("Al", "O")
    pairs = NeighborList.build(frame, cutoff)
    first = np.repeat(np.arange(len(frame)), np.diff(pairs.offsets))
    symbols = frame["element"]
    at = np.arange(12, 64, 8)  # every 2 1/Å: points of both meshes of k
    for s, other in enumerate(of.elements):
        use = (symbols[first] == "Al") & (symbols[pairs.j] == other)
        r = np.asarray(pairs.distances)[use]
        value = of.finals[0][at] * _fine_structure._amplitude(
            of.t[s][at], momentum[at], r, 1
        )
        value = value * np.exp(2j * np.outer(r, momentum[at])) / r[:, None] ** 2
        fade = np.where(r > 4.0, np.cos(0.5 * np.pi * (r - 4.0)) ** 2, 1)
        known = (fade @ value).imag / (symbols == "Al").sum()
        np.testing.assert_allclose(
            result.partial[other][5 * at], known, atol=3e-4 * np.abs(known).max()
        )
    np.testing.assert_allclose(sum(result.partial.values()), result.single, atol=1e-15)
    np.testing.assert_array_equal(result.chi, result.single)
    assert not result.chi_error.any() and result.num_absorbers == 0


def test_the_phase_and_the_loss_of_a_pair():
    """chi of a pair oscillates as sin(2 k r + phase) and falls with the mean free path:
    the ratio at two distances."""
    near, far = (
        EXAFS("Al", cutoff=6, multiple_scattering=False).compute(dimer(r))
        for r in (2.6, 2.61)
    )
    for result in (near, far):
        spectrum = result.transform(window=(3, 15))
        peak = spectrum.r[np.abs(spectrum.chi_r).argmax()]
        assert 1.9 < peak < 2.6  # the phase shifts move it below the distance
    assert np.all((near.mean_free_path[60:] > 4) & (near.mean_free_path[60:] < 80))


# ----- the whole -----


def test_a_crystal_by_all_its_paths(found):
    """One absorber of a small cluster: single scattering and every path of the kernel
    without the choice of the strong ones."""
    frame = disordered(repeat=2)
    few = EXAFS("Al", cutoff=4.6, tolerance=0, absorbers=8).compute(frame)
    usual = EXAFS("Al", cutoff=4.6, absorbers=8).compute(frame)
    weight = few.k**2
    window = few.k > 3
    size = np.abs(weight * (few.chi - few.single))[window].max()
    assert np.abs(weight * (usual.chi - few.chi))[window].max() < 0.15 * size
    assert np.abs(weight * (few.chi - few.single))[window].max() > 0.02


def test_rotation_order_threads_and_frames():
    frame = disordered(repeat=2)
    method = EXAFS("Al", cutoff=4.6)
    known = method.compute(frame)
    assert known.num_absorbers == len(frame) == 32 and not known.chi_error.any()
    turn = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    turned = System(
        frame["positions"] @ turn.T, Box(frame.box.matrix @ turn.T),
        elements=frame["element"].tolist(),
    )  # fmt: skip
    np.testing.assert_allclose(method.compute(turned).chi, known.chi, atol=1e-9)
    order = np.random.default_rng(3).permutation(32)
    other = System(frame["positions"][order], frame.box, elements=["Al"] * 32)
    size = np.abs(known.chi[60:]).max()
    np.testing.assert_allclose(
        method.compute(other).chi[60:], known.chi[60:], atol=3e-3 * size
    )
    threads = mdapy.get_num_threads()
    try:
        mdapy.set_num_threads(1)
        one = method.compute(frame)
        mdapy.set_num_threads(3)
        three = method.compute(frame)
    finally:
        mdapy.set_num_threads(threads)
    np.testing.assert_array_equal(one.chi, three.chi)
    # frames that can be read once; twice the same is the same
    twice = method.compute(iter([frame, frame]))
    assert twice.num_frames == 2 and twice.num_absorbers == 64
    np.testing.assert_allclose(twice.chi, known.chi, atol=1e-12)


def test_absorbers_are_drawn_fairly_in_one_pass():
    """Each absorber of all frames is as likely, whatever the sizes of the frames, and
    the drawn neighborhoods are those of their atoms."""
    frames = [
        disordered(seed=s, repeat=r, elements="Al Cu")
        for s, r in ((1, 3), (2, 2), (3, 4))
    ]
    sizes = np.array([(f["element"] == "Al").sum() for f in frames])
    places = [
        {round(float(np.sort(v)[:3].sum()), 9): n for v in _distances(f, "Al", 4.0)}
        for n, f in enumerate(frames)
    ]
    share = np.zeros(3)
    for seed in range(60):
        sample = _fine_structure._Sample("Al", 10, seed)
        for frame in frames:
            sample.read(frame, 4.0)
        assert len(sample.drawn) == 10
        for _, around, symbols in sample.drawn:
            assert len(around) == len(symbols)
            r = np.linalg.norm(around, axis=1)
            key = round(float(np.sort(r)[:3].sum()), 9)
            share[[n for n in range(3) if key in places[n]]] += 1
    expected = 600 * sizes / sizes.sum()
    assert np.all(np.abs(share - expected) < 4 * np.sqrt(expected))


def _distances(frame, element, cutoff):
    pairs = NeighborList.build(frame, cutoff)
    return [
        np.asarray(pairs.distances)[a:b]
        for a, b, e in zip(pairs.offsets, pairs.offsets[1:], frame["element"])
        if e == element
    ]


def test_the_error_is_that_of_the_choice_of_absorbers():
    frame = disordered(repeat=4, spread=0.12)
    known = EXAFS("Al", cutoff=4.4, absorbers=10**6).compute(frame)
    assert known.num_absorbers == len(frame)
    window = known.k > 3
    ratios = []
    for seed in range(8):
        part = EXAFS("Al", cutoff=4.4, absorbers=40, seed=seed).compute(frame)
        assert part.num_absorbers == 40
        np.testing.assert_array_equal(part.single, known.single)
        ratios.append(((part.chi - known.chi) / part.chi_error)[window])
    assert np.sqrt(np.mean(np.square(ratios))) == pytest.approx(1, abs=0.25)


def test_amplitude_and_the_shift_of_the_energy():
    frame = dimer()
    known = EXAFS("Al", cutoff=5, k_max=12).compute(frame)
    half = EXAFS("Al", cutoff=5, k_max=12, amplitude=0.5).compute(frame)
    np.testing.assert_allclose(half.chi, 0.5 * known.chi, rtol=1e-12)
    for shift in (5.0, -5.0):
        moved = EXAFS("Al", cutoff=5, k_max=11, energy_shift=shift).compute(frame)
        # k = 0 lies shift above the Fermi level
        inner = np.sqrt(np.maximum(moved.k**2 + shift / ENERGY, 0))
        window = moved.k > 3
        expected = np.interp(inner, known.k, known.chi)
        np.testing.assert_allclose(moved.chi[window], expected[window], atol=2e-4)
    assert moved.chi[0] == 0 and moved.chi[20] == 0  # below the Fermi level


def test_the_width_of_the_hole_shortens_the_path():
    frame = dimer()
    sharp, broad = (
        EXAFS("Al", cutoff=5, core_hole_width=w).compute(frame) for w in (0.0, 5.0)
    )
    k = sharp.k[100]
    change = 1 / broad.mean_free_path[100] - 1 / sharp.mean_free_path[100]
    assert change == pytest.approx(0.5 * 5.0 / (2 * ENERGY * k), rel=0.03)
    assert EXAFS("Cu").core_hole_width == pytest.approx(1.73, abs=0.01)
    assert EXAFS("Ca").core_hole_width == pytest.approx(0.75)
    assert EXAFS("Hg", "L3").core_hole_width == pytest.approx(5.4)


def test_the_edges_of_the_second_shell(found):
    """At L2 and L3 the electron goes mostly to d waves, at L1 to p as at K."""
    frame = dimer(2.7)
    spectra = {}
    for edge in ("L1", "L2", "L3"):
        spectra[edge] = EXAFS("Al", edge, cutoff=5).compute(frame)
        of = found["of"]
        parts = np.abs(of.finals)[:, 12:] / np.abs(
            1 + 2j * of.t[-1][12:, of.final_waves].T
        )
        np.testing.assert_allclose(parts.sum(axis=0), 1, rtol=1e-12)
        if edge == "L1":
            assert of.final_waves.tolist() == [1]
        else:
            assert of.final_waves.tolist() == [2, 0]
            assert np.all(parts[1] < 0.1) and np.all(parts[1] > 0)
    window = spectra["L2"].k > 4
    lower, upper = spectra["L2"].chi[window], spectra["L3"].chi[window]
    assert np.abs(lower - upper).max() < 0.1 * np.abs(upper).max()


def test_the_default_cutoff():
    """2.5 times the mean distance to the nearest neighbor, hydrogen apart."""
    nickel = build_crystal("rocksalt", 4.05, elements=("Al", "O"), repeat=(2, 2, 2))
    single = {"multiple_scattering": False}
    assert EXAFS("Al", **single).compute(nickel).cutoff == pytest.approx(2.5 * 2.025)
    # oxygen with two hydrogens near and an aluminum farther
    box = Box(np.eye(3) * 15, pbc=(False,) * 3)
    places = [[5.0, 5, 5], [5.96, 5, 5], [5, 5.96, 5], [5, 5, 6.9]]
    water = System(places, box, elements=["O", "H", "H", "Al"])
    result = EXAFS("O", **single).compute(water)
    assert result.cutoff == pytest.approx(2.5 * 1.9)
    assert set(result.partial) == {"Al", "H", "O"} and not result.partial["O"].any()
    assert (
        np.abs(result.partial["H"][60:]).max() < np.abs(result.partial["Al"][60:]).max()
    )
    alone = System(places[:3], box, elements=["O", "H", "H"])
    assert EXAFS("O", **single).compute(alone).cutoff == pytest.approx(2.5 * 0.96)
    # the first frame with absorbers decides, and frames without any count as atoms only
    empty = System([[1.0, 1, 1], [3.4, 1, 1]], box, elements=["Al", "Al"])
    mixed = EXAFS("O", **single).compute([empty, water])
    assert mixed.cutoff == pytest.approx(2.5 * 1.9) and mixed.num_frames == 2


def test_a_cutoff_for_longer_paths_warns():
    frame = dimer()
    with pytest.warns(UserWarning, match="four and more atoms"):
        EXAFS("Al", cutoff=6.5).compute(frame)


def test_atoms_without_neighbors():
    frame = dimer(20.0)
    with pytest.raises(InvalidParameter, match="no atom is within"):
        EXAFS("Al").compute(frame)
    assert not EXAFS("Al", cutoff=5).compute(frame).chi.any()


def test_refusals():
    frame = dimer()
    with pytest.raises(InvalidParameter, match="no atom of Cu"):
        EXAFS("Cu").compute(frame)
    with pytest.raises(InvalidParameter, match="no atom of Cu"):
        EXAFS("Cu").compute([])
    with pytest.raises(InvalidParameter, match="0.3 Å apart"):
        EXAFS("Al").compute(dimer(0.3))
    with pytest.raises(MissingProperty, match="element"):
        EXAFS("Al").compute(System([[0.0, 0, 0]], np.eye(3) * 9))
    for message, options in {
        "element": {"element": "H"},
        "edge must": {"edge": "M5"},
        "no L3 edge": {"element": "C", "edge": "L3"},
        "k_max": {"k_max": 25},
        "cutoff": {"cutoff": 0.5},
        "absorbers": {"absorbers": 0},
        "amplitude": {"amplitude": 0.0},
        "energy_shift": {"energy_shift": math.nan},
        "core_hole_width": {"core_hole_width": -1.0},
        "tolerance": {"tolerance": 0.5},
        "seed": {"seed": -1},
    }.items():
        with pytest.raises(InvalidParameter, match=message):
            EXAFS(**({"element": "Al"} | options))


def test_progress_and_cancel():
    frame = disordered(repeat=2)
    seen = []
    method = EXAFS("Al", cutoff=4.2)
    method.compute(
        [frame, frame], progress=lambda done, total: seen.append((done, total))
    )
    assert seen[:2] == [(1, 0), (2, 0)] and seen[-1] == (64, 64)
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        method.compute(frame, cancel=token)
    token = mdapy.CancelToken()
    with pytest.raises(Cancelled):
        method.compute(frame, cancel=token, progress=lambda done, total: token.cancel())
    assert repr(method).startswith("EXAFS('Al', 'K', k_max=16, cutoff=4.2")


# ----- the transform and the file -----


def made(chi, k=None):
    k = np.arange(321) * 0.05 if k is None else k
    return EXAFSResult(k=k, chi=chi(k), chi_error=0 * k, single=chi(k), partial={},
                       mean_free_path=0 * k + 9, element="Al", edge="K", cutoff=5.0,
                       num_absorbers=1, num_frames=1)  # fmt: skip


@pytest.mark.parametrize("kind, taper", [("hanning", 1.0), ("kaiser-bessel", 3.0)])
def test_the_transform_of_a_wave(kind, taper):
    """sin(2 k r) / k^2 has its peak at r, as high as half the area of the window."""
    wave = made(lambda k: np.sin(2 * k * 2.2) / np.maximum(k, 0.05) ** 2)
    spectrum = wave.transform(2, (3, 14), taper=taper, kind=kind)
    size = np.abs(spectrum.chi_r)
    assert spectrum.r[size.argmax()] == pytest.approx(2.2, abs=0.01)
    area = spectrum.window.sum() * 0.05
    assert size.max() == pytest.approx(area / (2 * math.sqrt(math.pi)), rel=0.01)
    assert spectrum.window.max() == pytest.approx(1)
    assert spectrum.window[20] == 0 and spectrum.weight == 2
    # the two halves of the square of the wave are alike in k and in r (Parseval)
    r = np.linspace(-40, 40, 4001)
    value = wave.k**2 * wave.chi * spectrum.window
    full = np.exp(2j * np.outer(r, wave.k)) @ value * 0.05 / math.sqrt(math.pi)
    assert np.sum(np.abs(full) ** 2) * (r[1] - r[0]) == pytest.approx(
        np.sum(value**2) * 0.05, rel=1e-3
    )


def test_the_windows():
    flat = made(lambda k: 0 * k)
    window = flat.transform(0, (4, 12), taper=2.0).window
    assert window[60] == pytest.approx(0, abs=1e-12)  # k = 3
    assert window[80] == pytest.approx(0.5) and window[240] == pytest.approx(0.5)
    assert np.all(window[100:221] == 1)
    window = flat.transform(0, (4, 12), taper=2.0, kind="kaiser-bessel").window
    assert window[80] == pytest.approx(1 / np.i0(2.0)) and window[79] == 0
    for message, options in {
        "weight": {"weight": 4},
        "kind": {"kind": "box"},
        "taper must be positive": {"taper": 0},
        "wider": {"taper": 20.0},
        "window": {"window": (3, 30)},
        "increasing": {"window": "k"},
    }.items():
        with pytest.raises(InvalidParameter, match=message):
            flat.transform(**options)


def test_the_file(tmp_path):
    result = EXAFS("Al", cutoff=5).compute(dimer())
    result.write(tmp_path / "al.chi")
    text = (tmp_path / "al.chi").read_text()
    assert text.startswith("# EXAFS of the K edge of Al, computed by MDAPY")
    table = np.loadtxt(tmp_path / "al.chi")
    np.testing.assert_allclose(table[:, 0], result.k, atol=1e-4)
    for column, values in ((1, result.chi), (2, result.chi_error), (3, result.single)):
        np.testing.assert_allclose(table[:, column], values, rtol=1e-7, atol=1e-12)


def test_the_plots():
    result = EXAFS("Al", cutoff=5).compute(dimer())
    with plot.style():
        ax = plot.fine_structure(result, weight=3)
        line = ax.lines[0].get_xydata()
        np.testing.assert_allclose(line[:, 1], result.k**3 * result.chi)
        assert "k" in ax.get_xlabel() and "3" in ax.get_ylabel()
        ax = plot.fine_structure(result.transform(weight=1))
        line = ax.lines[0].get_xydata()
        np.testing.assert_allclose(line[:, 1], np.abs(result.transform(weight=1).chi_r))
        assert "-2" in ax.get_ylabel()


# ----- another program -----


@pytest.mark.skipif(
    "MDAPY_FEFF8L" not in os.environ, reason="MDAPY_FEFF8L names no feff8l.sh"
)
def test_copper_against_feff8l(tmp_path, found):
    """The first shell of copper: amplitude and phase of FEFF8L at k from 4 to 16."""
    crystal = build_crystal("fcc", 3.61, elements="Cu", repeat=(2, 2, 2))
    pairs = NeighborList.build(crystal, 7.0)
    near = slice(pairs.offsets[0], pairs.offsets[1])
    x = crystal["positions"]
    around = (
        x[pairs.j[near]] - x[0] + np.asarray(pairs.shifts[near]) @ crystal.box.matrix
    )
    lines = [
        "EDGE K", "S02 0", "CONTROL 1 1 1 1 1 1", "PRINT 1 0 0 0 0 3", "EXCHANGE 0",
        "RPATH 3", "EXAFS 20", "NLEG 2", "POTENTIALS", "0 29 Cu", "1 29 Cu", "ATOMS",
        "0 0 0 0", *(f"{a:.5f} {b:.5f} {c:.5f} 1" for a, b, c in around), "END",
    ]  # fmt: skip
    (tmp_path / "feff.inp").write_text("\n".join(lines) + "\n")
    subprocess.run(["bash", os.environ["MDAPY_FEFF8L"]], cwd=tmp_path, check=True,
                   capture_output=True)  # fmt: skip
    text = (tmp_path / "feff0001.dat").read_text().splitlines()
    width = float(re.search(r"Gam_ch=\s*(\S+)", "\n".join(text))[1])
    begin = next(n for n, line in enumerate(text) if "real[2*phc]" in line)
    k, central, size, phase, factor, path, _ = np.loadtxt(text[begin + 1 :]).T
    r = 3.61 / math.sqrt(2)
    EXAFS("Cu", core_hole_width=width, multiple_scattering=False).compute(crystal)
    of = found["of"]
    at = np.arange(16, 65, 4)  # k = 4, 5 ... 16
    p = of.momentum[at] / _muffin_tins.BOHR
    ours = (
        of.finals[0][at]
        * _fine_structure._amplitude(of.t[0][at], p, np.array([r]), 1)[0]
    )
    ours = ours * 0.25 * at * np.exp(2j * (p - 0.25 * at) * r)
    theirs = [
        np.interp(0.25 * at, k, size * factor * np.exp(-2 * r / path) * part)
        for part in (np.cos(central + phase), np.sin(central + phase))
    ]
    ratio = ours / (theirs[0] + 1j * theirs[1])
    np.testing.assert_allclose(np.abs(ratio), 1, atol=0.05)
    assert np.abs(np.angle(ratio)).max() < 0.15
