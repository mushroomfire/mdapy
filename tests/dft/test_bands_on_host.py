# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The bands kept on the host: each (spin, k-point) copied to the GPU while it
is solved or added up, and back. The copies are exact, so a run gives the
numbers of the bands on the GPU to the last bit: norm-conserving silicon on
host threads and on one (in single and then double precision, with the
kinetic energy density), ultrasoft aluminium with the preconditioner of the
local density of states, PAW iron with spin, spinors of iron with spin-orbit
coupling, and runs that start from the bands of the one before. The GPU then
holds the bands of one k-point instead of all of them; the state keeps them
on the host and gives them as on the GPU. A hybrid and the responses, which
need every band on the GPU, are refused."""

import os

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.calculators._dft.calculator import HARTREE
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import InvalidParameter

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
MIB = 1 << 20
KEYS = (
    "forces",
    "strain_derivative",
    "eigenvalues",
    "becsum",
    "magnetization",
    "kinetic_density",
)


def fcc(a):
    h = a / 2 / BOHR
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


def bcc(a):
    h = a / 2 / BOHR
    return np.array([[-h, h, h], [h, -h, h], [h, h, -h]])


def shifted(n):
    k = (np.indices((n, n, n)).reshape(3, -1).T + 0.5) / n
    return {"kpoints": k, "weights": np.full(len(k), 1 / len(k))}


SILICON = (fcc(5.431), [[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]], "Si_std.upf", 12.0,
           {"smearing": "fixed", "kgrid": (4, 4, 4)})  # fmt: skip
CASES = {
    # cell, fractions, file, cutoff, options
    "silicon-threads": SILICON[:4] + ({**SILICON[4], "kpoint_threads": 4},),
    "silicon-mixed": SILICON[:4] + ({**SILICON[4], "kpoint_threads": 1, "precision": "mixed", "kinetic": True},),
    "aluminium-us": (fcc(4.04), [[0.0, 0.0, 0.0]], "pslibrary/Al.pbe-n-rrkjus_psl.1.0.0.UPF", 12.0,
                     {"smearing": "gaussian", "sigma": 0.01, "kgrid": (4, 4, 4), "preconditioner": "ldos"}),
    "iron-paw": (bcc(2.87), [[0.0, 0.0, 0.0]], "pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", 15.0,
                 {"smearing": "gaussian", "sigma": 0.01, "magmoms": [2.5], "kgrid": (4, 4, 4)}),
    "iron-spin-orbit": (bcc(2.83) @ np.diag([1.0, 1.0, 1.1]), [[0.0, 0.0, 0.0]], "pd-fr/Fe-sp_r.upf", 18.0,
                        {"smearing": "gaussian", "sigma": 0.01, "magmoms": [[0.0, 0.0, 2.5]], "spin_orbit": True,
                         "functional": "lda_pw", "beta": 0.3, **shifted(2)}),
}  # fmt: skip


def run(case, fractions=None, **extra):
    cell, base, name, cutoff, options = CASES[case]
    options = {"functional": "pbe_pw", **options, **extra}
    pp = read_upf(espresso.pseudo(name))
    given = base if fractions is None else fractions
    return scf.run(
        cell, given, [0] * len(given), [pp], cutoff, energy_tolerance=1e-11, density_tolerance=1e-13,
        max_iterations=300, symmetry=False, **options,
    )  # fmt: skip


def same(host, device):
    assert host["converged"] and device["converged"]
    assert host["iterations"] == device["iterations"]
    assert host["energy"] == device["energy"]
    for key in KEYS:
        if key in device:
            np.testing.assert_array_equal(host[key], device[key])


@pytest.mark.parametrize("case", list(CASES))
def test_the_numbers_of_the_bands_on_the_gpu(case):
    same(run(case, bands_on_host=True), run(case))


@pytest.mark.parametrize("case", ["silicon-threads", "iron-spin-orbit"])
def test_a_start_from_the_bands_of_the_run_before(case):
    """Two runs on one state, the atoms moved between them, either way of
    keeping the bands in each; the second starts from the bands of the first."""
    fractions = np.asarray(CASES[case][1], dtype=float)
    moved = fractions + 0.003
    runs = {}
    for first, second in ((False, False), (True, True), (True, False), (False, True)):
        state = _dft.State()
        a = run(case, fractions, state=state, bands_on_host=first)
        b = run(case, moved, state=state, bands_on_host=second)
        runs[first, second] = (a, b)
    for key, (a, b) in runs.items():
        same(a, runs[False, False][0])
        same(b, runs[False, False][1])


def test_less_memory_on_the_gpu():
    """Silicon on a 6 x 6 x 6 mesh: the bands of all its k-points stay on the
    GPU, or those of one at a time; the state gives the bands of each
    k-point alike. The bands on the host first: the state of the other run,
    kept for the comparison, holds its bands on the GPU."""
    kept = {}
    for host in (True, False):
        state = _dft.State()
        r = run(
            "silicon-threads",
            kgrid=(6, 6, 6),
            kpoint_threads=1,
            state=state,
            bands_on_host=host,
        )
        assert r["converged"]
        kept[host] = (int(r["memory"]["in_use"][-1]), state)
        kpoints = len(r["eigenvalues"])
    (on_gpu, device), (on_host, host) = kept[False], kept[True]
    assert kpoints > 100
    size = 0
    for k in range(kpoints):
        miller, psi = device.bands(0, k)
        miller_host, psi_host = host.bands(0, k)
        np.testing.assert_array_equal(miller_host, miller)
        np.testing.assert_array_equal(psi_host, psi)
        size += psi.nbytes
    largest = max(device.bands(0, k)[1].nbytes for k in range(kpoints))
    assert on_gpu - on_host > size - 2 * largest - MIB


@pytest.fixture(scope="module")
def folder():
    espresso.pseudo("Si_std.upf")
    return os.environ["MDAPY_PSEUDO_DIR"]


def test_what_needs_every_band_on_the_gpu(folder):
    with pytest.raises(ValueError, match="kept on the host"):
        run("silicon-threads", dielectric=True, bands_on_host=True)
    with pytest.raises(ValueError, match="kept on the host"):
        run("silicon-threads", phonon={"q": [0.0, 0.0, 0.0]}, bands_on_host=True)
    with pytest.raises(InvalidParameter, match="bands_on_host"):
        DFT(12 * HARTREE, functional="hse", bands_on_host=True, pseudopotentials=folder)


def test_the_calculator(folder):
    cell, fractions = fcc(5.431) * BOHR, np.array(SILICON[1])
    system = mdapy.System(fractions @ cell, mdapy.Box(cell), elements=["Si", "Si"])
    settings = dict(encut=12 * HARTREE, kpoints=(3, 3, 3), smearing="fixed", functional="pbe_pw",
                    tolerance=1e-10, pseudopotentials=folder)  # fmt: skip
    device = DFT(**settings)
    host = DFT(bands_on_host=True, **settings)
    properties = ("energy", "forces", "virial")
    a, b = device.compute(system, properties), host.compute(system, properties)
    assert b.energy == a.energy
    np.testing.assert_array_equal(b.forces, a.forces)
    np.testing.assert_array_equal(b.virial, a.virial)
    assert host.last["parameters"]["arguments"]["bands_on_host"] is True
    assert device.last["parameters"]["arguments"]["bands_on_host"] is False
