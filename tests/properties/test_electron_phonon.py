# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The integrals of the electron-phonon coupling without the DFT. The sum
over pairs of states of one energy against its closed form for free electrons,
at q and averaged over the cell of q = 0; fixed widths against the product of
two Gaussians; the change of the basis of degenerate bands; the couplings of
the modes against the trace, which needs no mode. The coupling with a constant
matrix element against the formula of Lin, Zhigilei and Celli in
properties/_hot_electrons.py and Allen's limit, the integrals of the spectral
function, the table in a two-temperature model. The matrix elements themselves
in tests/dft/test_electron_phonon.py, on a GPU."""

import math

import numpy as np
import pytest

from mdapy import units
from mdapy.build import build_crystal
from mdapy.errors import InvalidParameter
from mdapy.properties import _dynamical, _electron_phonon, _electronic, _hot_electrons
from mdapy.properties._phonons import _mesh, _symmetry
from mdapy.properties.electronic import ElectronPhononCoupling
from mdapy.properties.phonons import primitive_cell
from mdapy.simulation.controls import TwoTemperature


def free(k):
    """|k|^2 of the nearest image of k in units of a cubic reciprocal cell."""
    k = k - np.rint(k)
    return (k**2).sum(axis=1)[:, None]


LEVEL = 0.05  # a sphere of radius 0.2236, far from the border of the zone


@pytest.mark.parametrize("q", [(0.25, 0.0, 0.0), (0.125, 0.25, 0.125)])
def test_free_electrons(q):
    """The integral over k of delta(k^2 - E) delta(|k + q|^2 - E) is pi / (2
    q), of any E above (q / 2)^2."""
    counts = np.array([40, 40, 40])
    q = np.array(q)
    k = _mesh(counts) + _electron_phonon.offsets(3)[2] / counts
    first, second = free(k) - LEVEL, free(k + q) - LEVEL
    # widths of this scale of energies, not the least one in eV
    slopes = [_electron_phonon.slopes(e, counts) for e in (first, second)]
    apart = np.linalg.norm(slopes[0][:, :, None] - slopes[1][:, None], axis=-1)
    middle = 0.5 * np.linalg.norm(slopes[0][:, :, None] + slopes[1][:, None], axis=-1)
    apart, middle = np.maximum(apart, 1e-4), np.maximum(middle, 1e-4)
    exact = math.pi / (2 * np.linalg.norm(q))
    grid = 0.001 * np.arange(-40, 41)
    ones = np.ones((len(k), 1, 1))
    found = _electron_phonon.strength(first, second, ones, apart, middle, grid)
    inside = grid + LEVEL > 1.6 * (np.linalg.norm(q) / 2) ** 2
    np.testing.assert_allclose(found[inside], exact, rtol=0.03)
    # one element d = (1, 2i): the tensor at the Fermi level
    d = np.array([1.0, 2.0j])[None, :, None, None] * np.ones((len(k), 1, 1, 1))
    tensor = _electron_phonon.fermi_tensor(first, second, d, apart, middle)
    np.testing.assert_allclose(tensor, tensor.conj().T, atol=1e-12)
    np.testing.assert_allclose(tensor[0, 0], found[40], rtol=1e-6)
    np.testing.assert_allclose(tensor / tensor[0, 0], [[1, 2j], [-2j, 4]], atol=1e-12)


def test_pieces_of_pairs(monkeypatch):
    rng = np.random.default_rng(4)
    first, second = rng.normal(size=(2, 30, 3))
    squares, apart, middle = rng.random((3, 30, 3, 3)) + 0.05
    grid = np.linspace(-2, 2, 101)
    whole = _electron_phonon.strength(first, second, squares, apart, middle, grid)
    monkeypatch.setattr(_electron_phonon, "_PAIRS", 500)
    pieces = _electron_phonon.strength(first, second, squares, apart, middle, grid)
    np.testing.assert_allclose(pieces, whole, rtol=1e-12)
    # against the sum over every pair and energy
    a, b = first[:, :, None], second[:, None, :]
    dense = [
        (squares * np.exp(-(((a - b) / apart) ** 2) - (((a + b) / 2 - e) / middle) ** 2)
         / (math.pi * apart * middle)).sum() / 30
        for e in grid
    ]  # fmt: skip
    np.testing.assert_allclose(whole, dense, atol=1e-6)
    # no pair of one energy, and energies away from all of them
    far = _electron_phonon.strength(first, second + 100, squares, apart, middle, grid)
    away = _electron_phonon.strength(first, second, squares, apart, middle, grid + 50)
    assert not far.any() and not away.any()


def test_widths():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(2, 6, 2, 3))
    # sigma: the product of a Gaussian of e_n and one of e_m
    apart, middle = _electron_phonon.widths(a, b, 0.3)
    x, y = rng.normal(size=2)
    ours = _electron_phonon._gaussian(x - y, apart) * _electron_phonon._gaussian(
        (x + y) / 2, middle
    )
    product = math.exp(-(x**2 + y**2) / 0.09) / (math.pi * 0.09)
    np.testing.assert_allclose(ours, product, rtol=1e-12)
    # the change over a step, and never less than the least
    apart, middle = _electron_phonon.widths(a, a, None)
    diagonal = np.arange(2)
    assert (apart[:, diagonal, diagonal] == _electron_phonon._NARROWEST).all()
    np.testing.assert_allclose(
        middle[:, diagonal, diagonal], 0.7 * np.linalg.norm(a, axis=-1)
    )
    # q = 0: the Gaussian at its top is the mean of delta(v . q) over a ball
    v, radius = np.array([[[0.0, 0.0, 700.0]]]), 1.7
    top = _electron_phonon._gaussian(
        0.0, _electron_phonon.widths(v, v, None, radius)[0]
    )
    assert top.item() == pytest.approx(3 / (4 * 700.0 * radius), rel=1e-6)


def test_slopes_of_a_mesh():
    counts = np.array([12, 10, 8])
    k = _mesh(counts)
    e = np.cos(2 * np.pi * k @ np.array([1, 0, 1]))[:, None]
    exact = -np.sin(2 * np.pi * k @ np.array([1, 0, 1]))
    found = _electron_phonon.slopes(e, counts)[:, 0]
    np.testing.assert_allclose(found[:, 0], exact * np.sin(2 * np.pi / 12), atol=1e-12)
    np.testing.assert_allclose(found[:, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(found[:, 2], exact * np.sin(2 * np.pi / 8), atol=1e-12)


def test_the_basis_of_degenerate_bands():
    rng = np.random.default_rng(6)

    def unitary():
        return np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]

    first = np.array([[0.01, 0.01, 0.4]])
    second = np.array([[-0.3, 0.02, 0.02]])
    d = rng.normal(size=(1, 6, 3, 3)) + 1j * rng.normal(size=(1, 6, 3, 3))
    left, right = np.eye(3, dtype=complex), np.eye(3, dtype=complex)
    left[:2, :2], right[1:, 1:] = unitary(), unitary()
    turned = np.einsum("na,kpnm,mb->kpab", left, d, right)
    width = np.full((1, 3, 3), 0.2)
    one, two = (_electron_phonon.fermi_tensor(first, second, x, width, width) for x in (d, turned))  # fmt: skip
    np.testing.assert_allclose(one, two, atol=1e-12)
    assert np.linalg.eigvalsh(one).min() > -1e-12


def hermitian(rng, size):
    x = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    return x @ x.conj().T


def test_the_modes_against_the_trace():
    """The sum over the modes of lambda omega^2 needs no mode: the trace of W
    / M over the density of states."""
    rng = np.random.default_rng(7)
    masses = np.array([27.0, 60.0])
    w, matrix = hermitian(rng, 6), hermitian(rng, 6) + np.eye(6)
    f, coupling = _electron_phonon.mode_couplings(w, matrix, masses, 0.4)
    assert (np.diff(f) > 0).all() and (coupling > 0).all()
    omega2 = (2 * math.pi * f) ** 2 * units.AMU_A2_PER_PS2_TO_EV
    trace = (np.diag(w).real / np.repeat(masses, 3)).sum() / 0.4
    assert (coupling * omega2).sum() == pytest.approx(trace, rel=1e-12)
    # an unstable mode and one that is still couple nothing
    f, coupling = _electron_phonon.mode_couplings(
        w, np.diag([-1.0, 0.0, 1, 2, 3, 4]).astype(complex), masses, 0.4
    )
    assert f[0] < 0 and (coupling[:2] == 0).all() and (coupling[2:] > 0).all()


def test_the_translations_at_gamma():
    rng = np.random.default_rng(9)
    masses = np.array([27.0, 60.0, 12.0])
    d = rng.normal(size=(5, 9, 4, 4)) + 1j * rng.normal(size=(5, 9, 4, 4))
    left = _electron_phonon.without_translations(d, masses)
    assert np.abs(left.reshape(5, 3, 3, 4, 4).sum(axis=1)).max() < 1e-12
    # a mode that keeps the center of mass has the coupling it had
    move = rng.normal(size=(3, 3))
    move = (move - (masses[:, None] * move).sum(axis=0) / masses.sum()).reshape(9)
    np.testing.assert_allclose(
        np.einsum("p,kpnm->knm", move, left),
        np.einsum("p,kpnm->knm", move, d),
        atol=1e-12,
    )
    # of one atom nothing is left
    assert not _electron_phonon.without_translations(d[:, :3], masses[:1]).any()


def test_stars():
    crystal = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
    rotations = _symmetry(crystal, None).rotations
    stars = _dynamical.stars(np.array([4, 4, 4]), rotations)
    # the eight stars of the 4 x 4 x 4 mesh of fcc
    counts = np.bincount(stars)
    assert sorted(counts[counts > 0]) == [1, 3, 4, 6, 6, 8, 12, 24]
    np.testing.assert_array_equal(
        np.unique(stars), _dynamical.irreducible(np.array([4, 4, 4]), rotations)
    )
    # of time reversal alone: q and -q
    pairs = _dynamical.stars(np.array([3, 1, 1]), np.eye(3, dtype=int)[None])
    np.testing.assert_array_equal(pairs, [0, 1, 1])


FERMI = 8.0
VOLUME = 16.6


def result(constant=2e-3, top=45.0):
    """Free electrons with a matrix element that does not change: strengths
    as the square of the density of states."""
    e = np.linspace(-FERMI - 1.0, top, 6001)
    dos = 0.4 * np.sqrt(np.clip(1 + e / FERMI, 0.0, None))
    rng = np.random.default_rng(8)
    return ElectronPhononCoupling(
        phonons=None,
        wave_vectors=np.zeros((4, 3)),
        frequencies=np.concatenate([[[0.0, 0.0, 0.0]], 3 + 5 * rng.random((3, 3))]),
        mode_couplings=np.concatenate([[[0.0, 0.0, 0.0]], rng.random((3, 3))]),
        fermi_density=0.4,
        energies=e,
        strengths=constant * (dos / 0.4) ** 2,
        dos_energies=e,
        dos=dos,
        volume=VOLUME,
        mesh=np.array([8, 8, 8], dtype=np.int32),
    )


def test_a_constant_matrix_element():
    r = result()
    assert r.coupling_moment == pytest.approx(4 * 2e-3 / 0.4 * 1e6, rel=1e-5)
    t = np.array([300.0, 3000.0, 10000.0, 20000.0])
    mu = _electronic._thermal(r.dos_energies, r.dos, t)[3]
    old = _hot_electrons._coupling(r.dos_energies, r.dos, t, mu, 0.0)
    old = _hot_electrons._coupling_si(old, r.coupling_moment, VOLUME)
    np.testing.assert_allclose(r.coupling(t), old, rtol=1e-5)
    # Allen's constant at low temperature
    hbar = _hot_electrons._HBAR
    allen = math.pi * units.BOLTZMANN * r.coupling_moment * 1e-6 * 0.4 / hbar / VOLUME
    allen *= units.ELEMENTARY_CHARGE * 1e30
    assert r.coupling(300.0)[0] == pytest.approx(allen, rel=1e-4)


def test_the_spectral_function():
    r = result()
    f = np.linspace(0.01, 12.0, 4000)
    a2f = r.spectral_function(f, sigma=0.02)
    assert a2f.shape == f.shape and (a2f >= 0).all()
    assert 2 * np.trapezoid(a2f / f, f) == pytest.approx(r.coupling_constant, rel=1e-4)
    second = (r.mode_couplings * r.frequencies**2).sum(axis=1).mean()
    assert 2 * np.trapezoid(a2f * f, f) == pytest.approx(second, rel=1e-4)
    with pytest.raises(InvalidParameter, match="sigma"):
        r.spectral_function(f, sigma=0.0)


def test_the_table():
    r = result()
    t, g = r.table([5000.0, 300.0, 5000.0])
    np.testing.assert_array_equal(t, [300.0, 5000.0])
    np.testing.assert_array_equal(g, r.coupling(t))
    TwoTemperature((1, 1, 4), (t, 100.0 * t), 200.0, (t, g))
    with pytest.raises(InvalidParameter, match="two or more"):
        r.table([300.0, 300.0])
    for wrong in ([0.0], [-1.0], [np.nan], [[300.0]]):
        with pytest.raises(InvalidParameter, match="must be positive"):
            r.coupling(wrong)
    with pytest.raises(InvalidParameter, match="higher temperature"):
        r.coupling(60000.0)
    # the bands reach the energies of the coupling, not those of the density
    with pytest.raises(InvalidParameter, match="higher temperature"):
        result(top=3.0).coupling(3000.0)
