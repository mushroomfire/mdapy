# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Hot electrons without the DFT: the thermal properties and the
electron-phonon coupling of a density of states. The free-electron gas of
aluminium from Sommerfeld's expansion at 1000 K to the classical gas at a
million, its coupling against the closed form, and its heat capacity per
volume, γT with γ = 91 J/(m³ K²); a flat density of states, whose coupling
does not change, and one with a step against Fermi functions; the electrons
kept, and nothing excited across a gap at low temperature; the Fermi level at
zero temperature of the electrons a density holds when hot; the tables of
the two-temperature model; the bands a temperature needs. On the densities of
states that Lin, Zhigilei and Celli (2008) distribute, their own tables of
the heat capacity and of the coupling of aluminium, copper and nickel.
Through the DFT in tests/dft/test_hot_electrons.py."""

import math
import types

import numpy as np
import pytest

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.calculators._dft import calculator, loader
from mdapy.errors import InvalidParameter
from mdapy.properties import _electronic, _hot_electrons
from mdapy.properties.electronic import (
    HotElectrons,
    electronic_structure,
    hot_electrons,
)
from mdapy.simulation.controls import TwoTemperature

from dft import public

KB = units.BOLTZMANN
# CODATA 2018, here alone: the kernels take no mass
HBAR_SI = 1.054571817e-34
ELECTRON_MASS = 9.1093837015e-31
VOLUME = 4.05**3 / 4  # Å³ per atom of aluminium
ELECTRONS = 3.0
DENSITY = ELECTRONS / VOLUME * 1e30  # 1/m³
FERMI = (
    HBAR_SI**2
    * (3 * math.pi**2 * DENSITY) ** (2 / 3)
    / (2 * ELECTRON_MASS)
    / units.ELEMENTARY_CHARGE
)  # eV, 11.65
T_FERMI = FERMI / KB


def free_electrons(top):
    """The density of states per atom of the free electrons of aluminium at
    energies from the Fermi level, to top eV."""
    e = np.concatenate([[-FERMI - 1.0], np.arange(-FERMI, top, 5e-3)])
    g = 1.5 * ELECTRONS * np.sqrt(np.clip(e + FERMI, 0.0, None)) / FERMI**1.5
    return e, g


def test_free_electrons_from_sommerfeld_to_the_classical_gas():
    # T << T_F: C = (pi^2/2) N k T/T_F [1 - (3 pi^2/10) (T/T_F)^2] and
    # mu = E_F [1 - (pi^2/12) (T/T_F)^2]
    e, g = free_electrons(60.0)
    t = np.array([1000.0, 3000.0])
    _, _, capacity, mu = _electronic._thermal(e, g, t)
    x = t / T_FERMI
    np.testing.assert_allclose(
        capacity / KB,
        0.5 * math.pi**2 * ELECTRONS * x * (1 - 0.3 * math.pi**2 * x * x),
        rtol=2e-4,
    )
    assert capacity[0] / KB == pytest.approx(0.1094, abs=1e-4)
    np.testing.assert_allclose(mu, -FERMI * math.pi**2 / 12 * x * x, rtol=2e-3)
    # T >> T_F: the classical gas, C = 3/2 N k, and its chemical potential with
    # the first quantum correction, mu/kT = ln z + z / 2^(3/2), z = 4 / (3
    # sqrt(pi)) (T_F/T)^(3/2)
    hot = np.array([1e6])
    e, g = free_electrons(22 * KB * hot[0])
    _, _, capacity, mu = _electronic._thermal(e, g, hot)
    assert capacity[0] / KB == pytest.approx(1.5 * ELECTRONS, rel=5e-3)
    assert capacity[0] / KB < 1.5 * ELECTRONS
    z = 4 / (3 * math.sqrt(math.pi)) * (T_FERMI / hot[0]) ** 1.5
    assert (mu[0] + FERMI) / (KB * hot[0]) == pytest.approx(
        math.log(z) + z / 2**1.5, abs=1e-3
    )


def test_the_coupling_of_free_electrons_is_its_closed_form():
    # g^2 is linear in the energy: its integral with -df/de is
    # g(E_F)^2 kT ln(1 + e^(mu/kT)) / E_F, mu from the bottom of the band
    e, g = free_electrons(120.0)
    t = np.array([0.0, 300.0, 5000.0, 20000.0, 50000.0])
    mu = _electronic._thermal(e, g, t)[3]
    integral = _hot_electrons._coupling(e, g, t, mu, 0.0)
    at_fermi = 1.5 * ELECTRONS / FERMI
    kt = KB * t[1:]
    expected = at_fermi * kt * np.log1p(np.exp((mu[1:] + FERMI) / kt)) / FERMI
    assert integral[0] == pytest.approx(at_fermi, rel=1e-6)
    np.testing.assert_allclose(integral[1:], expected, rtol=1e-5)
    assert integral[-1] / integral[0] < 0.9  # it falls as mu does
    # in W/(m3 K): pi hbar k lambda<omega^2> g(E_F) per volume, 2.85e17 with
    # the moment of aluminium in the tables of Lin, Zhigilei and Celli, 185.9 meV^2
    moment = 185.9e-6 * units.ELEMENTARY_CHARGE**2 / HBAR_SI**2  # 1/s^2
    per_volume = 1.5 * DENSITY / (FERMI * units.ELEMENTARY_CHARGE)  # 1/(J m^3)
    si = math.pi * HBAR_SI * units.BOLTZMANN_SI * moment * per_volume
    ours = _hot_electrons._coupling_si(integral[:1], 185.9, VOLUME)[0]
    assert ours == pytest.approx(si, rel=1e-6)
    assert ours == pytest.approx(2.85e17, rel=2e-3)


def test_a_flat_density_of_states_and_one_with_a_step():
    t = np.array([0.0, 500.0, 5000.0, 30000.0])
    e = np.arange(-80.0, 80.0, 1e-3)
    flat = np.full_like(e, 0.7)
    mu = _electronic._thermal(e, flat, t)[3]
    np.testing.assert_allclose(
        _hot_electrons._coupling(e, flat, t, mu, 0.0), 0.7, rtol=1e-8
    )  # -df/de beyond 20 kT, 2 e^-20, is left out
    # a below a step 1.5 eV above the Fermi level, b above it, the model of
    # Lin, Zhigilei and Celli turned over: the electrons kept by mu, found
    # here by bisection of the closed form, and the integral of g^2 (-df/de),
    # a^2 [1 - f(step)] + b^2 f(step)
    a, b, step = 0.4, 3.0, 1.5
    stepped = np.where(e < step, a, b)
    _, _, _, mu = _electronic._thermal(e, stepped, t)
    integral = _hot_electrons._coupling(e, stepped, t, mu, 0.0)
    assert integral[0] == pytest.approx(a)
    for i in range(1, len(t)):
        kt = KB * t[i]

        def kept(m):
            above = kt * np.logaddexp(0.0, (m - step) / kt)  # the integral of f
            return a * (m - above) + b * above

        low, high = -40.0, 40.0
        for _ in range(200):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if kept(middle) < 0 else (low, middle)
        assert mu[i] == pytest.approx(low, abs=2e-3)
        f = 1.0 / (np.exp((step - low) / kt) + 1.0)
        assert integral[i] == pytest.approx((a * a * (1 - f) + b * b * f) / a, rel=2e-3)
    assert mu[-1] < -0.5 and integral[-1] > 2 * a  # the states above push mu down


@pytest.mark.parametrize("t", [800.0, 20000.0])
def test_the_electrons_are_kept_and_the_identities_hold(t):
    # the chemical potential keeps the electrons; S = -dF/dT and C = dE/dT =
    # T dS/dT by central differences
    e = np.arange(-40.0, 60.0, 2e-3)
    g = np.clip(1 + 0.5 * np.sin(0.9 * e) + 0.3 * np.cos(2.3 * e), 0.0, None)
    g = g * (e > -30)
    h = 0.01 * t
    around = np.array([t - h, t, t + h])
    energy, entropy, capacity, mu = _electronic._thermal(e, g, around)
    fine = 1e-4 * np.arange(-400000, 600001)
    dos = np.interp(fine, e, g)
    x = (fine - mu[1]) / (KB * t)
    full = np.where(fine < 0, 1.0, np.where(fine > 0, 0.0, 0.5))
    kept = np.trapezoid(dos * (_hot_electrons._occupation(x) - full), fine)
    assert abs(kept) < 1e-7  # of the 30 electrons below the Fermi level
    free = energy - around * entropy
    assert -(free[2] - free[0]) / (2 * h) == pytest.approx(entropy[1], rel=1e-4)
    assert (energy[2] - energy[0]) / (2 * h) == pytest.approx(capacity[1], rel=1e-4)
    assert t * (entropy[2] - entropy[0]) / (2 * h) == pytest.approx(
        capacity[1], rel=1e-4
    )


def test_nothing_is_excited_across_a_gap_at_low_temperature():
    # states up to the Fermi level and from 2 eV above it
    e = 1e-3 * np.arange(-10000, 12001)
    g = ((e < -1e-9) | (e > 2.0 - 1e-9)) * 1.0
    t = np.array([200.0, 3000.0])
    _, entropy, capacity, _ = _electronic._thermal(e, g, t)
    # e^(-1 eV / kT) of the states within kT of the edges: 2e-2 at 3000 K; at
    # 200 K e^-58, below the rounding of the occupations, 1e-16, within which
    # the chemical potential is found
    assert 0 <= entropy[0] < 1e-12 * KB and 0 <= capacity[0] < 1e-12 * KB
    assert entropy[1] > 1e-3 * KB and capacity[1] > 1e-3 * KB
    with pytest.raises(InvalidParameter, match="zero at the Fermi level"):
        _hot_electrons._coupling(e, g, np.array([300.0]), np.zeros(1), 1.0)


def test_the_fermi_level_at_zero_temperature_of_hot_electrons():
    # the free electrons at 30 000 K, their energies from their chemical
    # potential: the Fermi level of as many electrons at zero temperature is
    # where it was, -mu above
    e, g = free_electrons(80.0)
    t = 30000.0
    mu = _electronic._thermal(e, g, np.array([t]))[3, 0]
    assert mu < -0.5
    cold = _hot_electrons._cold_fermi(e - mu, g, KB * t)
    assert cold == pytest.approx(-mu, abs=2e-4)
    # and the coupling from there is that from the Fermi level
    a = _hot_electrons._coupling(e - mu, g, np.array([t]), np.zeros(1), cold)
    b = _hot_electrons._coupling(e, g, np.array([t]), np.array([mu]), 0.0)
    assert a[0] == pytest.approx(b[0], rel=1e-4)
    # a flat density: no shift
    flat = np.arange(-60.0, 60.0, 1e-2)
    assert _hot_electrons._cold_fermi(flat, np.ones_like(flat), 2.0) == pytest.approx(
        0.0, abs=1e-6
    )


def test_a_density_of_states_that_ends_too_low():
    e, g = free_electrons(5.0)
    with pytest.raises(_hot_electrons._Short):
        _hot_electrons._coupling(e, g, np.array([20000.0]), np.zeros(1), 0.0)
    with pytest.raises(_hot_electrons._Short):
        _hot_electrons._cold_fermi(e, g, 1.0)


def hot_free_electrons(coupling=True):
    e, g = free_electrons(120.0)
    t = np.array([300.0, 20000.0, 5000.0])
    energy, entropy, capacity, mu = _electronic._thermal(e, g, t)
    integral = _hot_electrons._coupling(e, g, t, mu, 0.0)
    return HotElectrons(
        method="fixed-dos",
        temperatures=t,
        free_energy=energy - t * entropy,
        energy=energy,
        entropy=entropy,
        heat_capacity=capacity,
        chemical_potential=mu,
        volume=VOLUME,
        coupling=_hot_electrons._coupling_si(integral, 185.9, VOLUME)
        if coupling
        else None,
    )


def test_the_tables_of_the_two_temperature_model():
    hot = hot_free_electrons()
    temperatures, capacity = hot.table("heat_capacity")
    np.testing.assert_array_equal(temperatures, [300.0, 5000.0, 20000.0])
    # gamma T at 300 K, gamma = pi^2 n k^2 / (2 E_F) = 91.0 J/(m3 K2), in SI
    gamma = (
        math.pi**2
        * DENSITY
        * units.BOLTZMANN_SI**2
        / (2 * FERMI * units.ELEMENTARY_CHARGE)
    )
    assert gamma == pytest.approx(91.0, abs=0.05)
    assert capacity[0] == pytest.approx(gamma * 300.0, rel=1e-4)
    assert capacity[1] == pytest.approx(
        hot.heat_capacity[2] * units.ELEMENTARY_CHARGE / (VOLUME * 1e-30)
    )
    _, coupling = hot.table("coupling")
    np.testing.assert_array_equal(coupling, hot.coupling[[0, 2, 1]])
    assert coupling[0] == pytest.approx(2.85e17, rel=2e-3)
    # they are what TwoTemperature takes
    control = TwoTemperature(
        (1, 1, 4),
        hot.table("heat_capacity"),
        100.0,
        hot.table("coupling"),
        temperature=300.0,
    )
    assert control.tables and "coupling=table of 3" in repr(control)
    # read only, and the tables copies
    with pytest.raises(ValueError, match="read-only"):
        hot.heat_capacity[0] = 1.0
    capacity[0] = 0.0
    assert hot.table("heat_capacity")[1][0] > 0
    with pytest.raises(InvalidParameter, match="one of"):
        hot.table("conductivity")
    with pytest.raises(InvalidParameter, match="give coupling_moment"):
        hot_free_electrons(coupling=False).table("coupling")
    one = HotElectrons("fixed-dos", *(np.array([300.0]),) * 6, volume=VOLUME)
    with pytest.raises(InvalidParameter, match="two or more"):
        one.table("heat_capacity")


def test_the_bands_of_a_temperature():
    # the free electrons of aluminium: bands per atom that leave 1e-5 in the
    # highest, from the chemical potential of the gas and the count of its
    # states: 6.6 at 20 000 K, 17.4 at 50 000 K, 40.1 at 100 000 K
    e, g = free_electrons(22 * KB * 1e5)
    states = VOLUME * calculator._FREE_STATES
    assert states * FERMI**1.5 == pytest.approx(ELECTRONS / 2, rel=1e-6)
    for t, exact in ((2e4, 6.6), (5e4, 17.4), (1e5, 40.1)):
        kt = KB * t
        mu = _electronic._thermal(e, g, np.array([t]))[3, 0] + FERMI
        needed = states * (mu + kt * math.log(1e5)) ** 1.5
        assert needed == pytest.approx(exact, abs=0.05)
        # the first count, of a cell of 8 atoms, holds them: mu is at most E_F
        first = calculator._hot_bands(8 * ELECTRONS, 8 * VOLUME, kt * math.log(1e5))
        assert 8 * needed <= first < 8 * needed * 1.25 + 3
    # cold electrons: as few as the electrons fill, and two
    assert calculator._hot_bands(24.0, 8 * VOLUME, KB * 10.0 * math.log(1e5)) == 15
    # more bands from those of a field: eigenvalues that end 10 eV below
    # where the occupation is 1e-5
    reach = 2.0 * math.log(1e5)
    top = 30.0 + reach - 10.0
    eigenvalues = np.linspace(0.0, top, 40)[None, :] + np.zeros((3, 1))
    more = calculator._more_hot_bands(40, eigenvalues, 30.0, 8 * VOLUME, reach)
    depth = (40 / (8 * states)) ** (2 / 3)
    exact = 8 * states * ((depth + 10.0) ** 1.5 - depth**1.5)
    assert 40 + exact < more <= 40 + 1.1 * exact + 1
    # and at least a twentieth more, or two, where they almost reach
    assert calculator._more_hot_bands(40, eigenvalues + 9.999, 30.0, 8.0, reach) == 42
    assert calculator._more_hot_bands(400, np.zeros((1, 400)), -1e3, 8.0, reach) == 420


LZC = "https://compmat.org/electron-phonon-coupling/"


@pytest.mark.parametrize(
    ("metal", "lattice", "per_cell", "highest"),
    [("Al", 4.05, 4, 25000.0), ("Cu", 3.615, 4, 20000.0), ("Ni", 3.52, 4, 15000.0)],
)
def test_the_tables_of_lin_zhigilei_and_celli(metal, lattice, per_cell, highest):
    """Their densities of states, per atom from the Fermi level, and the
    tables of C_e (1e5 J/(m3 K)) and G (1e17 W/(m3 K)) they made from them
    with the electron temperature (1e4 K), as the authors distribute them:
    the coupling over that at 300 K within 0.5 %, and the heat capacity per
    atom over theirs per volume the volume of an atom, the same at every
    temperature within 1.5 % and that of the lattice constant within 0.5 %.
    Their densities end 20 to 27 eV above the Fermi level, so the integrals
    here reach 10 kT, and the temperatures stop where that is."""
    dos, capacity, coupling = (
        np.loadtxt(public.path(name))
        for name in (f"DOS-50K/DOS_{metal}.dat", f"Ce_{metal}.dat", f"G_{metal}.dat")
    )
    e, g = dos.T
    t = np.array([300.0, 1000.0, 5000.0, 10000.0, 15000.0, 20000.0, 25000.0])
    t = t[t <= highest]
    reach = pytest.MonkeyPatch()
    reach.setattr(_electronic, "_REACH", 10.0)
    reach.setattr(_hot_electrons, "_LEAST", 10.0)
    try:
        _, _, ours, mu = _electronic._thermal(e, g, t)
        integral = _hot_electrons._coupling(e, g, t, mu, 0.0)
    finally:
        reach.undo()
    theirs = np.interp(t / 1e4, *coupling.T)
    np.testing.assert_allclose(integral / integral[0], theirs / theirs[0], rtol=5e-3)
    volume = ours * units.ELEMENTARY_CHARGE / (np.interp(t / 1e4, *capacity.T) * 1e5)
    # nickel at 300 K 1.2 %: the peak of its d states at the Fermi level on
    # their energies 10 meV apart
    np.testing.assert_allclose(volume * 1e30, np.median(volume) * 1e30, rtol=1.5e-2)
    assert np.median(volume) * 1e30 == pytest.approx(lattice**3 / per_cell, rel=5e-3)


def test_a_fixed_total_moment_is_refused(monkeypatch):
    """total_magnetization gives each spin a Fermi level of its own, and these
    take one of both: refused, by hot_electrons before any field."""
    monkeypatch.setattr(loader, "module", lambda: types.SimpleNamespace())
    crystal = build_crystal("bcc", 2.87, elements="Fe")
    fields = []

    def field(self, system):
        fields.append(system)
        return {"fermi": 0.0, "spins": 2, "bands": 8, "moments": None}

    monkeypatch.setattr(DFT, "_fixed_density", field)
    dft = DFT(
        300.0,
        pseudopotentials={"Fe": __file__},
        magmoms={"Fe": 2.0},
        total_magnetization=4.0,
    )
    for method in ("fixed-dos", "self-consistent"):
        with pytest.raises(InvalidParameter, match="hot electrons .* one Fermi level"):
            hot_electrons(crystal, dft, 5000.0, method=method)
    assert not fields
    with pytest.raises(InvalidParameter, match="thermal .* one Fermi level"):
        electronic_structure(crystal, dft).thermal([300.0])
    assert len(fields) == 1
