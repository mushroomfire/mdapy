# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import polars as pl
import pytest

from mdapy import elements
from mdapy.errors import InvalidParameter


def test_symbol_table_layout():
    s = elements.SYMBOLS
    assert len(s) == 119  # "X" plus elements 1-118
    assert s[0] == "X"
    assert len(set(s)) == len(s)
    for z, symbol in [(1, "H"), (6, "C"), (26, "Fe"), (79, "Au"), (118, "Og")]:
        assert s[z] == symbol


# IUPAC 2016 standard atomic weights (abridged values for H, C, O, Cu).
@pytest.mark.parametrize(
    "symbol, mass",
    [
        ("H", 1.008),
        ("C", 12.011),
        ("O", 15.999),
        ("Al", 26.9815385),
        ("Fe", 55.845),
        ("Cu", 63.546),
        ("W", 183.84),
        ("Au", 196.966569),
        ("U", 238.02891),
    ],
)
def test_atomic_weights(symbol, mass):
    assert elements.atomic_masses([symbol])[0] == mass


def test_atomic_masses_table_is_read_only_and_positive():
    m = elements.ATOMIC_MASSES
    assert m.shape == (119,) and m[0] == 0.0
    assert np.all(m[1:] > 0)
    with pytest.raises(ValueError):
        m[1] = 2.0


def test_atomic_numbers_round_trip():
    z = elements.atomic_numbers(elements.SYMBOLS)
    np.testing.assert_array_equal(z, np.arange(119))


def test_masses_by_symbol_and_by_number_agree():
    z = np.arange(1, 119)
    symbols = [elements.SYMBOLS[i] for i in z]
    np.testing.assert_array_equal(
        elements.atomic_masses(symbols), elements.atomic_masses(z)
    )
    assert elements.atomic_masses([]).shape == (0,)


@pytest.mark.parametrize("bad", [["Cu", "CU"], ["Xx"], [1]])
def test_atomic_numbers_rejects_non_symbols(bad):
    with pytest.raises(InvalidParameter, match="unknown chemical symbol"):
        elements.atomic_numbers(bad)


def test_atomic_numbers_of_one_text():
    with pytest.raises(InvalidParameter, match=r"not the text 'Cu'; write \['Cu'\]"):
        elements.atomic_numbers("Cu")


@pytest.mark.parametrize(
    "bad, named", [(["X"], "'X'"), ([0], "'X'"), ([119], "119"), ([-1], "-1")]
)
def test_atomic_masses_rejects_unknown_elements(bad, named):
    """The message names the symbol where there is one, as X for 0."""
    with pytest.raises(
        InvalidParameter, match=f"no atomic weight for element {named}$"
    ):
        elements.atomic_masses(bad)


STABLE = [elements.SYMBOLS[z] for z in range(1, 84) if z not in (43, 61)]


def test_element_from_mass_recovers_every_stable_element():
    assert len(STABLE) == 81 and "Bi" in STABLE and "Tc" not in STABLE
    # and the radioactive elements with a standard atomic weight
    for symbol in STABLE + ["Th", "Pa", "U"]:
        m = elements.atomic_masses([symbol])[0]
        assert elements.element_from_mass(m) == symbol
        assert elements.element_from_mass(m + 0.009) == symbol
        assert elements.element_from_mass(m - 0.009) == symbol


def test_no_two_stable_elements_are_within_twice_the_tolerance():
    m = elements.atomic_masses(STABLE + ["Th", "Pa", "U"])
    gaps = np.abs(m[:, None] - m[None, :])[~np.eye(len(m), dtype=bool)]
    assert gaps.min() > 0.02


@pytest.mark.parametrize("mass", [0.5, 1000.0, 63.6])
def test_element_from_mass_without_match(mass):
    with pytest.raises(InvalidParameter, match="matches 0 elements"):
        elements.element_from_mass(mass)


def test_radioactive_elements_need_explicit_candidates():
    po = elements.atomic_masses(["Po"])[0]
    with pytest.raises(InvalidParameter, match="matches 0 elements"):
        elements.element_from_mass(po, tolerance=0.001)
    assert elements.element_from_mass(po, candidates=["Po", "Fe"]) == "Po"
    # 209Po and Bi differ by 0.002 amu.
    with pytest.raises(InvalidParameter, match=r"2 elements .* \['Bi', 'Po'\]"):
        elements.element_from_mass(po, candidates=["Bi", "Po"])


def test_element_dtype_physical_value_is_atomic_number():
    symbols = list(elements.SYMBOLS)
    s = pl.Series("element", symbols, dtype=elements.ELEMENT_DTYPE)
    np.testing.assert_array_equal(s.to_physical().to_numpy(), np.arange(119))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.Series("element", ["Zz"], dtype=elements.ELEMENT_DTYPE)


def test_xray_form_factors_count_the_electrons_at_q_zero():
    z = np.arange(1, 99)
    f = elements.xray_form_factors(z, 0.0)
    assert f.shape == (98,)
    np.testing.assert_allclose(f, z, atol=0.04)  # neutral atoms
    q = np.linspace(0.0, 4 * np.pi * 6, 50)
    curves = elements.xray_form_factors(["H", "Cu", "W"], q)
    assert curves.shape == (3, 50)
    assert (np.diff(curves, axis=1) < 1e-9).all()  # falling with q
    np.testing.assert_array_equal(curves[1], elements.xray_form_factors([29], q)[0])


def test_xray_form_factors_as_ase_transcribes_them():
    """ASE carries the coefficients of twelve elements, typed independently.
    Two have typing errors that put f(0) away from the number of electrons:
    oxygen a2 = 2.5088111 and a3 = 0.637053 for 2.508818 and 0.637853
    (f(0) = 7.9989), copper c = -3.774477 for -3.254477 (f(0) = 28.47)."""
    waasmaier = pytest.importorskip("ase.utils.xrdebye").waasmaier
    s = np.linspace(0.0, 6.0, 61)
    fixed = {"O": {2: 2.508818, 4: 0.637853}, "Cu": {10: -3.254477}}
    for symbol, abc in waasmaier.items():
        abc = list(abc)
        for k, value in fixed.get(symbol, {}).items():
            assert abs(abc[k] - value) > 1e-6  # still wrong there
            abc[k] = value
        theirs = abc[10] + sum(
            abc[2 * k] * np.exp(-abc[2 * k + 1] * s**2) for k in range(5)
        )
        ours = elements.xray_form_factors([symbol], 4 * np.pi * s)[0]
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-5, err_msg=symbol)


@pytest.mark.parametrize("bad", [["Es"], [0], ["X"], [99]])
def test_xray_form_factors_of_unknown_elements(bad):
    with pytest.raises(InvalidParameter, match="no X-ray form factor"):
        elements.xray_form_factors(bad, 1.0)


@pytest.mark.parametrize("q", [-0.1, 80.0, np.nan, [1.0, np.inf]])
def test_xray_form_factors_out_of_range(q):
    with pytest.raises(InvalidParameter, match="wave numbers must be from 0 to 75.40"):
        elements.xray_form_factors(["Cu"], q)


def test_electron_form_factors_as_mott_bethe():
    """The scattering factor of electrons follows from the form factor of
    X-rays by the Mott-Bethe formula, f_e = (Z - f_x) / (8π² a0 s²): the fits
    of Peng et al. and of Waasmaier and Kirfel agree with it to within 4 %
    for s from 0.25 to 1 1/Å, hydrogen to within 16 %."""
    bohr = 0.529177210544
    s = np.linspace(0.25, 1.0, 40)
    z = np.arange(1, 99)
    electron = elements.electron_form_factors(z, 4 * np.pi * s)
    assert electron.shape == (98, 40)
    for k, number in enumerate(z):
        xray = elements.xray_form_factors([number], 4 * np.pi * s)[0]
        mott = (number - xray) / (8 * np.pi**2 * bohr * s**2)
        rtol = 0.16 if number == 1 else 0.04
        np.testing.assert_allclose(electron[k], mott, rtol=rtol, err_msg=str(number))
    q = np.linspace(0.0, 4 * np.pi * 2, 50)
    curves = elements.electron_form_factors(z, q)
    assert (np.diff(curves, axis=1) < 1e-9).all()  # falling with q
    assert elements.electron_form_factors(["Cu"], 0.0).shape == (1,)
    np.testing.assert_array_equal(
        elements.electron_form_factors(["Cu", "W"], q), curves[[28, 73]]
    )


@pytest.mark.parametrize("bad", [["Es"], [0], ["X"], [99]])
def test_electron_form_factors_of_unknown_elements(bad):
    with pytest.raises(InvalidParameter, match="no electron scattering factor"):
        elements.electron_form_factors(bad, 1.0)


@pytest.mark.parametrize("q", [-0.1, 26.0, np.nan, [1.0, np.inf]])
def test_electron_form_factors_out_of_range(q):
    with pytest.raises(InvalidParameter, match="wave numbers must be from 0 to 25.13"):
        elements.electron_form_factors(["Cu"], q)


def test_wide_electron_form_factors_as_other_fits():
    """The fits for any angle agree with those of Peng et al. from s of 0.25 to
    1 1/Å to within 4.5 %, but for hydrogen, whose fit by five Gaussians is off,
    and beyond them with the form factors of X-rays by the Mott-Bethe formula."""
    s = np.linspace(0.25, 1.0, 40)
    z = np.arange(1, 99)
    wide = elements.electron_form_factors(z, 4 * np.pi * s, parametrization="lobato")
    peng = elements.electron_form_factors(z, 4 * np.pi * s)
    np.testing.assert_allclose(wide[0], peng[0], rtol=0.15)
    np.testing.assert_allclose(wide[1:], peng[1:], rtol=0.045)
    bohr = 0.529177210544
    s = np.linspace(1.0, 6.0, 40)
    for number in (6, 13, 29, 47, 79, 92):
        xray = elements.xray_form_factors([number], 4 * np.pi * s)[0]
        mott = (number - xray) / (8 * np.pi**2 * bohr * s**2)
        ours = elements.electron_form_factors(
            [number], 4 * np.pi * s, parametrization="lobato"
        )[0]
        np.testing.assert_allclose(ours, mott, rtol=5e-3, err_msg=str(number))


def test_wide_electron_form_factors_far_out():
    """Far out every nucleus scatters alone: Z / (8π² a0 s²), and the curves
    fall all the way."""
    z = np.arange(1, 119)
    q = np.array([1e5])
    nucleus = z / (8 * np.pi**2 * 0.529177210544 * (q / (4 * np.pi)) ** 2)
    far = elements.electron_form_factors(z, q, parametrization="lobato")[:, 0]
    np.testing.assert_allclose(far, nucleus, rtol=1e-4)
    curves = elements.electron_form_factors(
        z, np.linspace(0.0, 80.0, 400), parametrization="lobato"
    )
    assert (np.diff(curves, axis=1) < 0).all()
    for bad, message in ((119, "no electron"), (0, "no electron")):
        with pytest.raises(InvalidParameter, match=message):
            elements.electron_form_factors([bad], 1.0, parametrization="lobato")
    for q in (-1.0, np.inf):
        with pytest.raises(InvalidParameter, match="finite and at least 0"):
            elements.electron_form_factors(["Cu"], q, parametrization="lobato")
    with pytest.raises(InvalidParameter, match='"peng" or "lobato"'):
        elements.electron_form_factors(["Cu"], 1.0, parametrization="kirkland")


def test_neutron_scattering_lengths():
    lengths = elements.neutron_scattering_lengths(
        ["H", "H", "O", "Ni", "V", "Au"], [None, 2, None, 62, None, None]
    )
    # deuterium and hydrogen of opposite sign; vanadium near zero; gold of one
    # isotope, 197
    np.testing.assert_allclose(lengths, [-3.7409, 6.6681, 5.8037, -8.7, -0.443, 7.9])
    np.testing.assert_array_equal(
        elements.neutron_scattering_lengths([1, 8]),
        elements.neutron_scattering_lengths(["H", "O"]),
    )
    assert elements.neutron_scattering_lengths([]).shape == (0,)


def test_neutron_scattering_lengths_unknown():
    with pytest.raises(
        InvalidParameter, match="no neutron scattering length for Tc: give"
    ):
        elements.neutron_scattering_lengths(["Tc"])
    with pytest.raises(InvalidParameter, match="no neutron scattering length for H-5"):
        elements.neutron_scattering_lengths(["H"], [5])
    with pytest.raises(InvalidParameter, match="one mass number"):
        elements.neutron_scattering_lengths(["H", "O"], [2])
    with pytest.raises(
        InvalidParameter, match="no neutron scattering length for element 'X'"
    ):
        elements.neutron_scattering_lengths(["X"])


def test_mass_variances():
    """Of natural isotopes from their masses and parts in NIST's database, and
    of mixtures from all the isotopes in them."""
    isotopes = {
        "Cu": [(62.92959772, 0.6915), (64.92778970, 0.3085)],
        "Si": [
            (27.97692653465, 0.92223),
            (28.97649466490, 0.04685),
            (29.973770136, 0.03092),
        ],
        "Ga": [(68.9255735, 0.60108), (70.92470258, 0.39892)],
        "Al": [(26.98153853, 1.0)],
    }

    def variance(parts):
        masses, shares = np.array(
            [(m, c * f) for name, c in parts.items() for m, f in isotopes[name]]
        ).T
        shares = shares / shares.sum()
        mean = shares @ masses
        return shares @ (masses / mean - 1) ** 2

    np.testing.assert_allclose(
        elements.mass_variances(list(isotopes)),
        [variance({name: 1.0}) for name in isotopes],
        rtol=1e-4,
    )
    mixtures = [{"Cu": 0.25, "Al": 0.75}, {"Si": 3, "Ga": 1}]
    np.testing.assert_allclose(
        elements.mass_variances(mixtures), [variance(m) for m in mixtures], rtol=1e-4
    )
    assert elements.mass_variances([]).shape == (0,)
    with pytest.raises(InvalidParameter, match="Tc has no natural isotopes"):
        elements.mass_variances(["Cu", "Tc"])
    with pytest.raises(InvalidParameter, match="Pu has no natural isotopes"):
        elements.mass_variances(["Pu"])
    for bad in ({}, {"Cu": 0.0}, {"Cu": 1.0, "Al": -0.5}):
        with pytest.raises(InvalidParameter, match="must be positive"):
            elements.mass_variances([bad])
