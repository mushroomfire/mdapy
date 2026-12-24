# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electrons above the bands of a hot field as a free gas: against sums
over the plane waves of a box, its limits and derivatives, and the fields of
carbon, aluminium and copper against many more bands."""

import os
import warnings

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.calculators import DFT
from mdapy.calculators._dft import calculator, free_gas

from dft import espresso, gpu, public

MASS = {"C": 12.011, "Al": 26.982, "Cu": 63.546}


def box_levels(side, mesh, top):
    """(K, B) the lowest levels of free electrons in a periodic cube on a
    mesh of k-points off Gamma, up to about an energy."""
    m = int(np.ceil(np.sqrt(2 * top) * side / (2 * np.pi))) + 2
    g = np.stack(np.meshgrid(*[np.arange(-m, m + 1)] * 3, indexing="ij"), -1)
    g = g.reshape(-1, 3)
    k = (np.arange(mesh) + 0.5) / mesh - 0.5 + 0.13 / mesh
    k = np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)
    levels = 0.5 * (2 * np.pi / side) ** 2 * ((g[None] + k[:, None]) ** 2).sum(-1)
    count = int((levels < top).sum(axis=1).max())
    return np.sort(levels, axis=1)[:, :count]


def filled(levels, electrons, kt):
    """The free energy, -TS and the chemical potential of levels of equal
    k-points, two electrons each."""
    low, high = levels.min() - 50 * kt, levels.max() + 50 * kt
    for _ in range(200):
        mu = 0.5 * (low + high)
        held = np.exp(-np.logaddexp(0.0, (levels - mu) / kt))
        low, high = (
            (mu, high) if 2 * held.sum() / len(levels) < electrons else (low, mu)
        )
    potential = -2 * kt * np.logaddexp(0.0, (mu - levels) / kt).sum() / len(levels)
    energy = 2 * (held * levels).sum() / len(levels)
    free = potential + mu * electrons
    return free, free - energy, mu


def test_the_free_gas_against_the_plane_waves_of_a_box():
    """What the levels above the lowest add, summed one by one, with a bottom
    of the states that is not zero."""
    side, kt, electrons = 7.0, 0.7, 20.0
    levels = box_levels(side, 6, 30 * kt)
    everything = filled(levels, electrons, kt)
    for bands in (90, 160):
        lowest = levels[:, :bands]
        cut = filled(lowest, electrons, kt)
        free, term, pressure, held = free_gas.correction(
            lowest[None] - 0.4, np.ones(len(levels)), cut[2] - 0.4, side**3, kt
        )
        assert held == pytest.approx(electrons, rel=0.01)
        assert free == pytest.approx(everything[0] - cut[0], rel=0.03)
        assert term == pytest.approx(everything[1] - cut[1], rel=0.03)
        assert pressure == pytest.approx(2 * (free - term) / (3 * side**3), rel=1e-12)


def test_the_entropy_and_the_pressure_are_derivatives():
    n, volume, kt, pairs, h = 30.0, 300.0, 0.7, 280.0, 1e-4

    def free(v, t):
        return free_gas.missing(n, v, t, pairs)[0]

    _, term, pressure = free_gas.missing(n, volume, kt, pairs)
    slope = (free(volume, kt * (1 + h)) - free(volume, kt * (1 - h))) / (2 * h)
    assert term == pytest.approx(slope, rel=1e-6)
    slope = free(volume * (1 + h), kt) - free(volume * (1 - h), kt)
    assert pressure == pytest.approx(-slope / (2 * h * volume), rel=1e-6)


def test_the_correction_goes_with_the_bands_and_the_temperature():
    volume, kt = 300.0, 0.7
    sizes = [free_gas.missing(32.0, volume, kt, n)[0] for n in (100, 200, 400, 800)]
    assert all(a < b <= 0 for a, b in zip(sizes, sizes[1:]))
    assert abs(sizes[-1]) < 1e-6 * abs(sizes[0])
    cold = free_gas.missing(32.0, volume, 0.01, 100)
    assert np.abs(cold).max() < 1e-11
    # a thin gas, classical, and states that are almost full
    thin = free_gas.missing(0.01, volume, 5.0, 100)
    assert thin[0] < 0 < thin[2]
    full = free_gas.missing(199.0, volume, kt, 100)
    assert full[0] < sizes[0]
    for electrons, pairs in ((0.0, 10), (20.0, 10)):
        with pytest.raises(ValueError, match="fit in its lowest states"):
            free_gas.missing(electrons, volume, kt, pairs)


def test_the_correction_of_spins():
    """Two equal spins are the field without spin to the last bit, spinors
    but for the rounding; a spin without electrons adds nothing."""
    levels = box_levels(7.0, 2, 8.0)[:, :100] - 0.3
    weights, volume, kt = np.array([1, 2, 1, 1, 2, 1, 1, 1.0]), 343.0, 0.7
    plain = free_gas.correction(levels[None], weights, 0.6, volume, kt)
    both = np.stack([levels, levels])
    assert free_gas.correction(both, weights, [0.6, 0.6], volume, kt) == plain
    spinors = np.repeat(levels, 2, axis=1)[None]
    found = free_gas.correction(spinors, weights, 0.6, volume, kt, spinors=True)
    np.testing.assert_allclose(found, plain, rtol=1e-9)
    one = free_gas.correction(both, weights, [0.6, np.nan], volume, kt)
    np.testing.assert_allclose(one, np.array(plain) / 2, rtol=1e-12)


def crystal(element, density):
    """Four atoms of a cube of fcc, or eight of diamond, off their sites."""
    sites = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    if element == "C":
        sites = np.vstack([sites, sites + 0.25])
    a = (len(sites) * MASS[element] / (density * 0.602214076)) ** (1 / 3)
    off = np.random.default_rng(5).normal(scale=0.12, size=sites.shape)
    return mdapy.System(sites * a + off, mdapy.Box([a] * 3), elements=[element] * len(sites))  # fmt: skip


def hot(folder, kt, encut=600.0, **more):
    options = dict(pseudopotentials=folder, kpoints=(1, 1, 1), functional="pbe_pw",
                   electron_temperature=kt / units.BOLTZMANN, symmetry=False)  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the cores above 5 eV
        return DFT(encut, **{**options, **more})


def measured(dft, system):
    """The free energy, the energy (eV per atom) and the pressure (GPa)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = dft.compute(system, ("energy", "forces", "virial"))
    pressure = np.trace(result.virial) / (3 * system.box.volume)
    return np.array(
        [result.energy / len(system), (result.energy - result.entropy_term) / len(system),
         pressure * units.EV_PER_A3_TO_GPA]
    )  # fmt: skip


@pytest.fixture(scope="module")
def folder():
    gpu.device()
    for element in MASS:
        espresso.pseudo(f"{element}_std.upf")
    return os.environ["MDAPY_PSEUDO_DIR"]


@pytest.mark.parametrize(
    ("element", "density", "encut"), [("C", 8.5, 800.0), ("Al", 5.4, 800.0), ("Cu", 17.9, 1200.0)]
)  # fmt: skip
def test_against_many_more_bands(folder, monkeypatch, element, density, encut):
    system = crystal(element, density)
    dft = hot(folder, 20.0, encut)
    found, last = measured(dft, system), dft.last
    gas = last["free_gas"]
    assert 1e-5 < last["top_occupation"] <= 1e-4
    monkeypatch.setattr(calculator, "_HOT_TOP_OCCUPATION", 1e-7)
    more = hot(folder, 20.0, encut)
    expected = measured(more, system)
    assert more.last["bands"] > 1.5 * last["bands"]
    n = len(system)
    left = found - expected
    without = left - [gas["free_energy"] / n, gas["energy"] / n, gas["pressure"]]
    print(f"\n{element}: {last['bands']} of {more.last['bands']} bands, gas of {gas['electrons']:.2f} electrons; "
          f"left F {left[0] * 1e3:.2f} U {left[1] * 1e3:.2f} meV/atom P {left[2]:.3f} GPa, "
          f"without it {without[0] * 1e3:.2f} {without[1] * 1e3:.2f} {without[2]:.3f}")  # fmt: skip
    assert (np.abs(left) < 0.2 * np.abs(without)).all()
    assert abs(left[1]) < 0.03
    assert abs(left[2]) < 5e-4 * expected[2]
    if element == "Cu":  # the bound electrons are no part of the gas
        assert gas["electrons"] < 60


def test_paw_datasets_keep_more_bands(folder, monkeypatch):
    files = {"C": public.path("C.pbe-n-kjpaw_psl.1.0.0.UPF")}
    system = crystal("C", 3.515)
    dft = hot(files, 20.0, 1000.0)
    found = measured(dft, system)
    assert dft.last["top_occupation"] <= 1e-5
    monkeypatch.setattr(calculator, "_TOP_OCCUPATION", 1e-7)
    expected = measured(hot(files, 20.0, 1000.0), system)
    assert found[1] == pytest.approx(expected[1], abs=5e-3)
    assert found[2] == pytest.approx(expected[2], rel=1e-4)


def test_what_the_calculator_reports(folder, tmp_path):
    system = crystal("Al", 2.7)
    dft = hot(folder, 12.0, 400.0, log=tmp_path / "dft.log")
    result = dft.compute(system, ("energy", "forces", "virial"))
    gas = dft.last["free_gas"]
    assert set(gas) == {"free_energy", "energy", "entropy", "pressure", "electrons"}
    assert gas["free_energy"] == pytest.approx(gas["energy"] + gas["entropy"])
    assert gas["free_energy"] < 0 < gas["pressure"]
    assert result.entropy_term == dft.last["entropy"]
    assert "as a free gas" in (tmp_path / "dft.log").read_text()
    # without a moment two spins are the state without
    spins = hot(folder, 12.0, 400.0, magmoms=[0.0] * 4, bands=dft.last["bands"])
    assert spins.compute(system).energy == pytest.approx(result.energy, abs=1e-5)
    both = spins.last["free_gas"]
    assert both["free_energy"] == pytest.approx(gas["free_energy"], abs=1e-6)
    # below 3 eV the bands alone
    cool = hot(folder, 2.9, 400.0)
    cool.compute(system)
    assert cool.last["free_gas"] is None
    assert cool.last["top_occupation"] <= 1e-5


def test_what_is_not_tested_says_so(folder):
    system = crystal("Al", 2.7)
    dft = hot(folder, 12.0, 600.0, charge=0.5)
    with pytest.warns(UserWarning, match=r"left out of the energy.*with charge"):
        dft.compute(system)
    assert dft.last["free_gas"] is None
    assert dft.last["top_occupation"] <= 1e-5
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # told once
        dft.compute(system)
