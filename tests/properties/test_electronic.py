# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The sums of the electronic density of states over the energies on a mesh,
without the DFT: the linear tetrahedron method against the dense sum over
every tetrahedron and energy of the phonons' code, the Gaussians against a
loop over every state, each band integrating to 1. Against dos.x of Quantum
ESPRESSO in tests/dft/test_dos.py, through the calculator in
tests/dft/test_electronic.py. The thermal properties of the electrons of a
density of states against Sommerfeld's results, their thermodynamic
identities, and a gap; against the self-consistent Fermi-Dirac occupations
of the DFT in tests/dft/test_electronic.py. The warning of the phonons of a
metal whose wave vectors the mesh of the electrons does not hold, with a
calculator that computes nothing."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.calculators._dft import loader
from mdapy.errors import InvalidParameter
from mdapy.properties import _electronic
from mdapy.properties._phonons import _mesh, _tetrahedra, _tetrahedron_dos
from mdapy.properties.electronic import ElectronicStructure
from mdapy.properties.phonons import primitive_cell

COUNTS = np.array([5, 4, 6])
RECIPROCAL = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])


def bands():
    """(2, K, 5) smooth periodic bands on the mesh, ascending, the second
    spin shifted."""
    k = _mesh(COUNTS)
    e = [
        b + np.cos(2 * np.pi * k[:, 0])
        + 0.5 * (b + 1) * np.cos(2 * np.pi * (k[:, 1] + k[:, 2]))
        for b in range(5)
    ]  # fmt: skip
    up = np.sort(np.stack(e, axis=-1), axis=-1)
    return np.stack([up, up + 0.3 * np.sin(2 * np.pi * k[:, 2:]) ** 2])


@pytest.mark.parametrize("pairs", [1 << 21, 1000])
def test_tetrahedra_against_the_dense_sum(monkeypatch, pairs):
    # a few pairs at a time, as many pieces as that takes
    monkeypatch.setattr(_electronic, "_PAIRS", pairs)
    e = bands()
    grid = np.linspace(-3.0, 9.0, 2001)
    ours = _electronic._tetrahedron_sum(e, COUNTS, RECIPROCAL, grid)
    corners = _tetrahedra(COUNTS, RECIPROCAL)
    dense = np.zeros_like(ours)
    for s in range(2):
        for b in range(5):
            dense[s] += _tetrahedron_dos(e[s][corners, b], grid).sum(axis=0)
    dense /= len(corners)
    np.testing.assert_allclose(ours, dense, rtol=0, atol=1e-13)
    # each band integrates to 1, to the error of the trapezoids
    np.testing.assert_allclose(np.trapezoid(ours, grid, axis=1), 5.0, atol=2e-3)


def test_flat_bands_and_energies_outside():
    e = np.zeros((1, COUNTS.prod(), 2))
    e[..., 1] = 1.0
    grid = np.linspace(-1.0, 2.0, 31)
    # a band of one energy has no width: no density, and no division by zero
    flat = _electronic._tetrahedron_sum(e, COUNTS, RECIPROCAL, grid)
    assert np.isfinite(flat).all() and not flat.any()
    # nothing at energies away from every band
    away = _electronic._tetrahedron_sum(
        bands(), COUNTS, RECIPROCAL, np.linspace(20.0, 30.0, 11)
    )
    assert away.shape == (2, 11) and not away.any()


def test_gaussians_against_every_state():
    e = bands()
    k = e.shape[1]
    rng = np.random.default_rng(3)
    weights = rng.random(k)
    weights /= weights.sum()
    grid = np.linspace(-3.0, 9.0, 1201)
    sigma = 0.15
    ours = _electronic._gaussian_sum(e, weights, grid, sigma)
    brute = np.zeros_like(ours)
    for s in range(2):
        for i in range(k):
            for b in range(5):
                x = (grid - e[s, i, b]) / sigma
                brute[s] += weights[i] * np.exp(-0.5 * x * x)
    brute /= sigma * np.sqrt(2 * np.pi)
    np.testing.assert_allclose(ours, brute, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.trapezoid(ours, grid, axis=1), 5.0, atol=1e-6)


KB = units.BOLTZMANN
TEMPERATURES = np.array([0.0, 10.0, 300.0, 1000.0, 3000.0])


def test_the_electrons_of_a_flat_density_of_states():
    # Sommerfeld's results hold exactly: U = pi^2/6 g (kT)^2, S = C = pi^2/3 g k^2 T
    e = np.linspace(-15.0, 15.0, 3001)
    energy, entropy, capacity, mu = _electronic._thermal(
        e, np.full_like(e, 0.7), TEMPERATURES
    )
    t = TEMPERATURES[1:]
    np.testing.assert_allclose(
        energy[1:], np.pi**2 / 6 * 0.7 * (KB * t) ** 2, rtol=1e-7
    )
    np.testing.assert_allclose(entropy[1:], np.pi**2 / 3 * 0.7 * KB**2 * t, rtol=1e-7)
    # the window of 20 kT leaves out e^-20 of the integral of x^2 f (1 - f)
    np.testing.assert_allclose(capacity[1:], np.pi**2 / 3 * 0.7 * KB**2 * t, rtol=1e-6)
    np.testing.assert_allclose(mu, 0.0, atol=1e-12)
    assert energy[0] == entropy[0] == capacity[0] == 0.0


def test_free_electrons_at_low_temperatures():
    # g = sqrt(e + E_F): mu = -pi^2/6 (kT)^2 g'/g and C = pi^2/3 g k^2 T to
    # leading order in T
    fermi = 5.0
    e = np.linspace(-fermi - 1.0, 15.0, 8001)
    g = np.sqrt(np.clip(e + fermi, 0.0, None))
    t = np.array([10.0, 100.0])
    _, _, capacity, mu = _electronic._thermal(e, g, t)
    slope = 0.5 / fermi
    np.testing.assert_allclose(mu, -(np.pi**2) / 6 * (KB * t) ** 2 * slope, rtol=1e-4)
    np.testing.assert_allclose(
        capacity, np.pi**2 / 3 * np.sqrt(fermi) * KB**2 * t, rtol=1e-4
    )


@pytest.mark.parametrize("t", [300.0, 1500.0])
def test_the_thermodynamic_identities_of_the_electrons(t):
    # S = -dF/dT and C = dU/dT of a density of states with structure, by
    # central differences
    e = np.linspace(-6.0, 15.0, 8001)
    g = np.clip(1 + 0.5 * np.sin(3 * e) + 0.3 * np.cos(7 * e), 0.0, None) * (e > -5)
    h = 0.01 * t
    around = np.array([t - h, t, t + h])
    energy, entropy, capacity, _ = _electronic._thermal(e, g, around)
    free = energy - around * entropy
    assert -(free[2] - free[0]) / (2 * h) == pytest.approx(entropy[1], rel=1e-5)
    assert (energy[2] - energy[0]) / (2 * h) == pytest.approx(capacity[1], rel=1e-4)


def test_the_electrons_of_a_gap():
    # bands alike on both sides of a gap of 2 eV: the chemical potential in its
    # middle, the free energy of the few electrons across it
    e = np.linspace(-10.0, 12.0, 22001)
    g = ((e < 0) | (e >= 2.0)) * 1.0
    t = np.array([300.0, 3000.0])
    energy, entropy, _, mu = _electronic._thermal(e, g, t)
    assert mu[1] == pytest.approx(1.0, abs=1e-3)
    # the Fermi level at the bottom of the upper bands: down to the middle
    mirrored = ((e <= -2.0) | (e > 0)) * 1.0
    assert _electronic._thermal(e, mirrored, t)[3, 1] == pytest.approx(-1.0, abs=1e-3)
    assert abs(energy[0] - t[0] * entropy[0]) < 1e-15
    # electrons and holes, each e^(-G/2kT) kT per eV of states
    kt = KB * t[1]
    assert energy[1] - t[1] * entropy[1] == pytest.approx(
        -2 * kt * kt * np.exp(-1.0 / kt), rel=0.05
    )


def test_states_missing_above_the_bands():
    e = np.linspace(-5.0, 1.0, 100)
    with pytest.raises(_electronic._Short):
        _electronic._thermal(e, np.ones(100), np.array([1000.0]))


def test_a_mesh_that_does_not_hold_the_phonons(monkeypatch, tmp_path):
    monkeypatch.setenv("MDAPY_PSEUDO_DIR", str(tmp_path))
    monkeypatch.setattr(loader, "module", lambda: None)  # no GPU: nothing runs
    system = primitive_cell(build_crystal("fcc", 3.615, elements="Cu"))
    fixed = {"fermi": 0.0, "spins": 1, "bands": 10, "moments": None, "hubbard": None,
             "pseudos": [SimpleNamespace(functional="PBE", ultrasoft=False)],
             "mesh": (4, 4, 4), "positions": np.zeros((1, 3)), "grid": (8, 8, 8)}  # fmt: skip
    monkeypatch.setattr(DFT, "_fixed_density", lambda self, system: fixed)
    monkeypatch.setattr(DFT, "_dynamical", lambda *a, **k: np.zeros((3, 3), complex))
    metal = ElectronicStructure(
        system, DFT(500.0, kpoints=(4, 4, 4), smearing="gaussian", sigma=0.1)
    )
    insulator = ElectronicStructure(
        system, DFT(500.0, kpoints=(4, 4, 4), smearing="fixed")
    )
    for repeats, mesh in ((3, None), ((2, 2, 3), None), (2, 3), (8, None)):
        with pytest.warns(UserWarning, match="not a multiple") as caught:
            metal.phonons(repeats, mesh=mesh, symmetry=False)
        # one warning, at the line of the caller
        assert [w.filename for w in caught] == [__file__]
    with pytest.warns(UserWarning, match="not a multiple") as caught:
        with pytest.raises(InvalidParameter, match="mesh must be"):
            metal.electron_phonon(3, mesh=0)  # stops after the warning
    assert [w.filename for w in caught] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for repeats, mesh in ((2, None), ((4, 1, 2), None), (3, 6)):
            metal.phonons(repeats, mesh=mesh, symmetry=False)
        insulator.phonons(3, symmetry=False)
