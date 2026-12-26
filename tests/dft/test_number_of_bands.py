# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The bands that DFT takes by default with a smearing: iron at a large moment
fills more bands of one spin than its electrons without spin do, which the
first moments count; where electrons still belong above the bands, more are
added, and the energy is that with many bands and that of the smaller cell; a
highest band that is full with none above it is enough. A wide smearing of
aluminium. The free field after the relaxation of the moments takes more
bands too. Bands given that are too few are warned of."""

import warnings

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

HARTREE = 27.211386245988


def iron(cells, **settings):
    """The energy per atom (eV), its moment, last and the warnings of cells
    cubes of ferromagnetic PAW iron along x on the same wave vectors; the
    calculator and the system."""
    cube = np.array([[0.0, 0.0, 0.0], [1.435, 1.435, 1.435]])
    positions = np.concatenate([cube + [2.87 * i, 0.0, 0.0] for i in range(cells)])
    system = mdapy.System(
        positions, mdapy.Box(2.87 * np.diag([cells, 1.0, 1.0])), elements=["Fe"] * (2 * cells)
    )  # fmt: skip
    files = {"Fe": espresso.pseudo("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF")}
    dft = DFT(20 * HARTREE, kpoints=(2 // cells, 2, 2), sigma=0.3, magmoms={"Fe": 3.0},
              max_iterations=100, tolerance=1e-8, pseudopotentials=files, **settings)  # fmt: skip
    return (*measure(dft, system), dft, system)


def measure(dft, system):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        energy = dft.compute(system).energy / len(system)
    few = [str(w.message) for w in caught if "Give more bands" in str(w.message)]
    return energy, dft.last.get("magnetization", 0.0) / len(system), dict(dft.last), few


@pytest.fixture
def first_count(monkeypatch):
    """The first count of bands set by hand."""
    return lambda count: monkeypatch.setattr(scf, "bands_by_default", lambda *a: count)


def test_a_large_moment_takes_more_bands(first_count, tmp_path):
    small, moment, _, _, _, _ = iron(1, bands=30)
    assert moment > 3.5  # a spin of the four atoms fills 4 (8 + 1.8) = 39.2 bands
    log = tmp_path / "iron.log"
    energy, found, last, few, _, _ = iron(2, log=log)
    # (64 + 4 x 3) / 2 and four, enough at once
    assert (
        last["provenance"]["bands"] == 42 and not few and last["electrons_above"] < 1e-6
    )
    assert "bands from here" not in log.read_text()
    assert energy == pytest.approx(small, abs=1e-5)
    assert found == pytest.approx(moment, abs=1e-4)
    # the count of the electrons alone ends in another state, found out
    first_count(39)
    grown, found, last, few, dft, system = iron(2, log=log)
    assert (
        last["provenance"]["bands"] > 39 and last["electrons_above"] < 1e-6 and not few
    )
    assert "bands from here, from the start again" in log.read_text()
    assert last["parameters"]["arguments"]["bands"] == last["provenance"]["bands"]
    assert grown == pytest.approx(energy, abs=1e-6)
    assert found == pytest.approx(moment, abs=1e-4)
    # the next computation starts with as many
    again, _, last_again, _ = measure(dft, system)
    assert last_again["provenance"]["bands"] == last["provenance"]["bands"]
    assert again == pytest.approx(energy, abs=1e-6)


def test_a_stack_at_an_ordinary_moment(first_count):
    """Three close-packed layers of iron at 2.7 Bohr magnetons an atom: at
    Gamma the d bands of spin up and an s band are full, 10 bands an atom
    with the semicore, of which 1.2 N/2 is 9.6."""
    a = 2.57
    cell = a * np.array([[1, 0, 0], [-0.5, 3**0.5 / 2, 0], [0, 0, 6**0.5]])
    sites = np.array([[0, 0, 0], [1 / 3, 2 / 3, 1 / 3], [2 / 3, 1 / 3, 2 / 3]])
    system = mdapy.System(sites @ cell, mdapy.Box(cell), elements=["Fe"] * 3)
    options = dict(kpoints=(5, 5, 3), sigma=0.136, magmoms={"Fe": 2.5}, tolerance=1e-8, max_iterations=300,
                   pseudopotentials={"Fe": espresso.pseudo("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF")})  # fmt: skip
    many, moment, _, _ = measure(DFT(25 * HARTREE, bands=39, **options), system)
    assert 2.4 < moment < 3.0
    energy, _, _, few = measure(DFT(25 * HARTREE, bands=29, **options), system)
    assert energy > many + 1e-3 and len(few) == 1
    for count in (None, 29):
        if count is not None:
            first_count(count)
        energy, found, last, few = measure(DFT(25 * HARTREE, **options), system)
        assert last["provenance"]["bands"] >= 30 and not few
        assert energy == pytest.approx(many, abs=1e-6)
        assert found == pytest.approx(moment, abs=1e-4)


def test_too_few_bands_that_do_not_converge(first_count):
    """33 bands of four atoms, which do not converge in 100 steps: more are
    taken before the error."""
    energy, _, _, _, _, _ = iron(2, bands=60)
    first_count(33)
    found, _, last, few, _, _ = iron(2)
    assert last["provenance"]["bands"] >= 40 and not few
    assert found == pytest.approx(energy, abs=1e-6)


def test_a_full_highest_band_may_be_enough(first_count):
    energy, _, _, _, _, _ = iron(2, bands=60)
    first_count(40)
    found, _, last, few, _, _ = iron(2)
    assert (
        last["provenance"]["bands"] == 40 and last["top_occupation"] > 0.9 and not few
    )
    assert found == pytest.approx(energy, abs=1e-6)


@pytest.mark.parametrize("smearing", ["gaussian", "fermi-dirac"])
@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_a_wide_smearing(smearing, sigma):
    cell = 4.04 * np.eye(3)
    sites = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]) @ cell
    system = mdapy.System(sites, mdapy.Box(cell), elements=["Al"] * 4)
    options = dict(kpoints=(4, 4, 4), smearing=smearing, sigma=sigma, tolerance=1e-8,
                   pseudopotentials={"Al": espresso.pseudo("Al_std.upf")})  # fmt: skip
    many = 260 if sigma == 3.0 and smearing == "fermi-dirac" else 120
    energy, _, last, few = measure(DFT(20 * HARTREE, **options), system)
    assert last["provenance"]["bands"] > 10 and not few
    enough, _, _, _ = measure(DFT(20 * HARTREE, bands=many, **options), system)
    assert energy == pytest.approx(enough, abs=5e-6)


def test_more_bands_after_the_relaxation_of_the_moments(monkeypatch, tmp_path):
    """The free field that ends a relaxation of the moments, with electrons
    that belong above its bands: more bands from the density it reached, not
    from the first moments."""
    h = 2.83 / 2
    system = mdapy.System(np.zeros((1, 3)), mdapy.Box(h * (1 - 2 * np.eye(3))), elements=["Fe"])  # fmt: skip
    options = dict(kpoints=(4, 4, 4), magmoms={"Fe": 2.5},
                   pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")})  # fmt: skip
    energy, moment, last, few = measure(DFT(680.0, bands=30, **options), system)
    assert not few and "moment_relaxation" not in last
    run, calls = scf.run, []

    def short(*args, **kwargs):
        r = run(*args, **kwargs)
        if not calls:
            r = dict(r, converged=False)  # the field that the relaxation takes up
        held = bool(calls) and "constraint" in calls[-1][0]
        if held and "constraint" not in kwargs:  # the free field that ends it
            r = dict(r, electrons_above=0.5)
        calls.append((kwargs, r))
        return r

    monkeypatch.setattr(scf, "run", short)
    log = tmp_path / "iron.log"
    dft = DFT(680.0, relax_moments=True, log=log, **options)
    found, m, last, few = measure(dft, system)
    assert last["moment_relaxation"]["returned"] == "free" and not few
    (_, before), (more, _) = calls[-2:]
    assert more["bands"] == last["provenance"]["bands"] > before["bands"]
    np.testing.assert_array_equal(more["start_density"], before["density"])
    text = log.read_text()
    assert (
        f"{last['provenance']['bands']} bands from here" in text
        and "start again" not in text
    )
    assert found == pytest.approx(energy, abs=1e-6)
    assert m == pytest.approx(moment, abs=1e-3)


def test_the_default_count_of_bands():
    count = scf.bands_by_default
    assert count(64, "gaussian") == 39 and count(3, "gaussian") == 6
    assert count(64, "fixed") == 36 and count(8, "fixed", np.array([2.0, 0.0])) == 8
    # the spin with more electrons, of four atoms of 3 Bohr magnetons, and four
    assert count(64, "gaussian", np.full(4, 3.0)) == 42
    assert count(64, "gaussian", np.full(4, -3.0)) == 42
    assert count(64, "gaussian", np.array([3.0, -3.0, 3.0, -3.0])) == 39
    # spinors: a vector of each atom, one electron in each band
    assert count(64, "gaussian", np.full((4, 3), 3.0)) == 39


def test_too_few_bands_given_are_warned_of():
    energy, _, last, few, _, _ = iron(1, bands=19)
    assert last["provenance"]["bands"] == 19 and last["electrons_above"] > 1e-3
    assert len(few) == 1 and "the 19 bands are too few" in few[0]
    enough, _, _, none, _, _ = iron(1, bands=30)
    assert not none and energy > enough
