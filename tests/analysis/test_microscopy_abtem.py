# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Electron microscopy against abTEM, where it is installed
(``pip install abtem==1.1.0``; it is not in the CI)."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis.microscopy import (
    ConvergentBeamDiffraction,
    Detector,
    Lens,
    ScanningMicroscopy,
    TransmissionMicroscopy,
    _multislice,
)

abtem = pytest.importorskip("abtem")
ase = pytest.importorskip("ase")

SIDE, STEP, LAYERS = 7.0, 1.8, 6
#: points of abTEM along a side: its potentials miss 21 % of the waves of 5 1/Å at
#: 0.05 Å between the points, and 0.4 % at a tenth of that
POINTS = 1200


@pytest.fixture(scope="module", autouse=True)
def double_precision():
    with abtem.config.set({"precision": "float64", "device": "cpu"}):
        yield


@pytest.fixture
def sample(rng, monkeypatch):
    """Atoms on planes, here and in abTEM, with the scattering factors of 2014 of
    abTEM in both."""
    factors = abtem.parametrizations.LobatoParametrization()

    def same(elements, q, parametrization):
        k2 = (np.asarray(q) / (2 * np.pi)) ** 2
        return np.array([factors.scattering_factor(e)(k2) for e in elements])

    monkeypatch.setattr(_multislice, "electron_form_factors", same)
    plane = np.repeat(np.arange(LAYERS), 6)
    xy = rng.random((len(plane), 2)) * SIDE
    elements = np.array(["Al", "Cu", "Au"])[rng.integers(0, 3, len(plane))]
    system = mp.System(
        positions=np.c_[xy, STEP * (LAYERS - 1 - plane)],
        box=mp.Box((SIDE, SIDE, STEP * LAYERS), pbc=(True, True, False)),
        elements=elements,
    )
    # the first plane of abTEM is at the smallest z, each in the middle of a slice
    atoms = ase.Atoms(
        symbols=elements,
        positions=np.c_[xy, STEP * (plane + 0.5)],
        cell=[SIDE, SIDE, STEP * LAYERS],
        pbc=True,
    )
    potential = abtem.Potential(
        atoms,
        gpts=POINTS,
        slice_thickness=STEP,
        projection="infinite",
        parametrization=factors,
    )
    return system, potential


@pytest.fixture
def rng():
    return np.random.default_rng(11)


def spectrum(wave, kx, ky, step, wavelength):
    """The waves of an exit wave of abTEM as ours, without its last propagation."""
    array = np.asarray(wave.compute().array)
    waves = np.fft.fftshift(np.fft.fft2(array)).T / array.size
    middle, columns, rows = POINTS // 2, len(kx) // 2, len(ky) // 2
    waves = waves[
        middle - rows : middle + rows + 1, middle - columns : middle + columns + 1
    ]
    k2 = kx**2 + ky[:, None] ** 2
    along = np.sqrt(wavelength**-2 - k2) - 1 / wavelength
    return waves * np.exp(-2j * np.pi * step * along)


def test_exit_wave_and_image_as_abtem(sample):
    system, potential = sample
    result = TransmissionMicroscopy(
        200, k_max=16.0, slice_thickness=STEP, precision="double"
    ).compute(system)
    ours = result.amplitudes[0, 0]
    wave = abtem.PlaneWave(energy=200e3).multislice(potential)
    theirs = spectrum(wave, result.kx, result.ky, STEP, result.wavelength)
    theirs = theirs * np.exp(1j * np.angle(np.vdot(theirs, ours)))
    k = np.hypot(result.kx, result.ky[:, None])
    for low in (0.0, 1.0, 2.0, 4.0):
        shell = (k >= low) & (k < low + 1)
        change = np.linalg.norm((ours - theirs)[shell])
        assert change < 1.5e-2 * np.linalg.norm(ours[shell])

    # the same exit wave through both lenses: every convention of the aberrations
    lens = Lens(
        defocus=70.0, spherical=5e6, aperture=22.0,
        aberrations={"C12": (40.0, 25.0), "C21": (900.0, 70.0), "C23": (600.0, -15.0)},
    )  # fmt: skip
    ctf = abtem.CTF(
        energy=200e3, defocus=70.0, Cs=5e6, semiangle_cutoff=22.0, soft=False,
        C12=40.0, phi12=np.radians(25.0), C21=900.0, phi21=np.radians(70.0),
        C23=600.0, phi23=np.radians(-15.0),
    )  # fmt: skip
    image = result.image(lens)
    points = len(image.x)
    grid = np.zeros((points, points), dtype=complex)
    middle = len(result.kx) // 2
    order = np.arange(-middle, middle + 1)
    grid[np.ix_(order, order)] = ours.T
    exit_wave = abtem.Waves(
        np.fft.ifft2(grid, norm="forward"), energy=200e3, extent=SIDE
    )
    theirs = np.asarray(exit_wave.apply_ctf(ctf).intensity().compute().array).T
    assert np.ptp(theirs) > 0.5
    np.testing.assert_allclose(image.intensity, theirs, atol=1e-6)


def test_convergent_beam_as_abtem(sample):
    system, potential = sample
    lens = Lens(aperture=20.0, defocus=60.0)
    pattern = ConvergentBeamDiffraction(
        lens, 200, (3.0, 2.0), k_max=12.0, slice_thickness=STEP, precision="double"
    ).compute(system)
    probe = abtem.Probe(energy=200e3, semiangle_cutoff=20.0, defocus=60.0, soft=False)
    wave = probe.multislice(potential, scan=np.array([[3.0, 2.0]]))
    array = np.asarray(wave.compute().array).reshape(POINTS, POINTS)
    theirs = np.abs(np.fft.fftshift(np.fft.fft2(array)).T) ** 2
    theirs = theirs / theirs.sum()
    middle, half = POINTS // 2, len(pattern.kx) // 2
    kept = slice(middle - half, middle + half + 1)
    theirs = theirs[kept, kept]
    ours = pattern.intensity[0]
    assert np.abs(ours - theirs).max() < 1e-2 * ours.max()


def band_limited(system, limit):
    """The potentials of the planes without the waves beyond a limit (1/Å), as an
    array of abTEM."""
    factors = abtem.parametrizations.LobatoParametrization()
    k = np.fft.fftfreq(POINTS, SIDE / POINTS)
    square = k[:, None] ** 2 + k**2
    x, y, z = np.asarray(system["positions"]).T
    names = np.asarray(system["element"].to_list())
    plane = LAYERS - 1 - np.rint(z / STEP).astype(int)
    potential = np.zeros((LAYERS, POINTS, POINTS))
    for layer, element in {*zip(plane.tolist(), names.tolist(), strict=True)}:
        here = (plane == layer) & (names == element)
        waves = np.exp(-2j * np.pi * np.outer(k, x[here]))
        waves = waves @ np.exp(-2j * np.pi * np.outer(y[here], k))
        waves *= factors.scattering_factor(element)(square) * (square < limit**2)
        # h^2 / (2 pi m e) in V Å^2
        potential[layer] += np.fft.ifft2(waves).real * 47.8780 * POINTS**2 / SIDE**2
    return abtem.PotentialArray(potential, slice_thickness=STEP, sampling=SIDE / POINTS)


# With the waves of the potentials ending where ours do (2.75 k_max), the signals are
# the same; those beyond, which abTEM has, are 0.7 % of the signal at large angles.
@pytest.mark.parametrize(
    ("limited", "tolerance"), [(True, 1e-3), (False, 0.02)], ids=["limited", "full"]
)
def test_scan_as_abtem(sample, limited, tolerance):
    system, potential = sample
    if limited:
        potential = band_limited(system, 33.0)
    detectors = {"bf": Detector(0, 12), "haadf": Detector(60, 180)}
    scan = ScanningMicroscopy(
        Lens(aperture=20.0, defocus=30.0), detectors, 200, region=(1, 2, 5.5, 5),
        step=1.5, k_max=12.0, slice_thickness=STEP, precision="double",
    ).compute(system)  # fmt: skip
    x, y = (axis.ravel() for axis in np.meshgrid(scan.x, scan.y))
    probe = abtem.Probe(energy=200e3, semiangle_cutoff=20.0, defocus=30.0, soft=False)
    waves = probe.multislice(potential, scan=np.c_[x, y]).compute().array
    half = 70
    k = np.arange(-half, half + 1) / SIDE
    middle = slice(POINTS // 2 - half, POINTS // 2 + half + 1)
    for i, wave in enumerate(np.asarray(waves)):
        theirs = np.abs(np.fft.fftshift(np.fft.fft2(wave)).T) ** 2
        theirs = (theirs / theirs.sum())[middle, middle]
        at = np.unravel_index(i, (len(scan.y), len(scan.x)))
        for name, detector in detectors.items():
            weights = detector._weights(k, k, scan.wavelength)[0]
            signal = scan.signals[name][0][at]
            assert signal == pytest.approx((weights * theirs).sum(), rel=tolerance)
        mass = [(theirs * k).sum(), (theirs * k[:, None]).sum()]
        np.testing.assert_allclose(
            scan.center_of_mass[(0, slice(None), *at)], mass, atol=0.01
        )
