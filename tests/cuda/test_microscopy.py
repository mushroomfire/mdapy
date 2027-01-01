# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Electron microscopy on the GPU: the same as on the processor.
Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis.microscopy import (
    BondingPotential,
    ConvergentBeamDiffraction,
    Detector,
    Lens,
    ScanningMicroscopy,
    TransmissionMicroscopy,
    _scanning,
)
from mdapy.calculators import _gpu
from mdapy.properties.electronic import VolumetricField
from mdapy.transform import replicate

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)


def alloy(size, atoms, elements=("C", "Cu", "Au"), seed=1):
    rng = np.random.default_rng(seed)
    return mp.System(
        positions=rng.random((atoms, 3)) * size,
        box=size,
        elements=np.array(elements)[rng.integers(0, len(elements), atoms)],
    )


@pytest.mark.parametrize("precision, tolerance", [("double", 1e-11), ("mixed", 2e-6)])
@pytest.mark.parametrize(
    "size, k_max, atoms, elements",
    [
        # grids of 2 (3 reach + 1) and more points, by all radices: 64 x 98,
        # 90 x 140, 150 x 324, 750 x 35, and one element or several
        ((10.0, 16.0, 21.0), 1.0, 150, ("C", "Cu", "Au")),
        ((14.6, 23.0, 5.0), 1.0, 60, ("Al",)),
        ((12.0, 26.5, 9.0), 2.0, 100, ("Ni", "Al")),
        ((61.0, 5.5, 4.0), 2.0, 60, ("W",)),
    ],
)
def test_waves_as_on_the_processor(size, k_max, atoms, elements, precision, tolerance):
    system = alloy(size, atoms, elements)
    options = {"k_max": k_max, "precision": precision, "depths": [2.0, size[2]]}
    cpu = TransmissionMicroscopy(200, tilt=(3, -2), **options).compute(system)
    gpu = TransmissionMicroscopy(200, tilt=(3, -2), device="cuda", **options)
    ours = gpu.compute(system).amplitudes
    assert ours.dtype == cpu.amplitudes.dtype
    np.testing.assert_allclose(ours, cpu.amplitudes, atol=tolerance)
    np.testing.assert_array_equal(ours, gpu.compute(system).amplitudes)


@pytest.mark.parametrize("precision, tolerance", [("double", 1e-11), ("mixed", 2e-6)])
@pytest.mark.parametrize("repeat, tilt", [((3, 2, 3), (3, -2)), ((1, 6, 1), (0, 0))])
def test_bonds_as_on_the_processor(repeat, tilt, precision, tolerance):
    """With bonds of no symmetry: a site for each of the atoms of a cell."""
    rng = np.random.default_rng(4)
    box = mp.Box([5.1, 4.3, 6.2])
    cell = mp.System(
        [[0.3, 0.4, 0.5], [2.9, 1.1, 2.6], [1.2, 3.0, 4.4], [3.9, 3.3, 3.1]],
        box,
        elements=["Mg", "O", "O", "Ti"],
    )
    # a few waves of any phases, without a mean
    series = np.zeros((40, 36, 48), dtype=complex)
    some = np.ix_(*[np.r_[0:5, -4:0]] * 3)
    size = 0.02 * rng.normal(size=(2, 9, 9, 9))
    series[some] = size[0] + 1j * size[1]
    series[0, 0, 0] = 0.0
    change = np.fft.ifftn(series, norm="forward").real
    bonding = BondingPotential(
        cell, VolumetricField(values=change, box=box, unit="e/Å^3")
    )
    sample = replicate(cell, repeat)
    moved = mp.System(
        np.asarray(sample["positions"]) + rng.normal(0, 0.05, (len(sample), 3)),
        sample.box,
        elements=sample["element"].tolist(),
    )
    options = {"k_max": 2.5, "precision": precision, "tilt": tilt}
    plain = TransmissionMicroscopy(200, **options).compute(moved).amplitudes
    cpu = TransmissionMicroscopy(200, bonding=bonding, **options).compute(moved)
    gpu = TransmissionMicroscopy(200, bonding=bonding, device="cuda", **options)
    ours = gpu.compute(moved).amplitudes
    assert np.abs(plain - cpu.amplitudes).max() > 1e-3
    np.testing.assert_allclose(ours, cpu.amplitudes, atol=tolerance)
    np.testing.assert_array_equal(ours, gpu.compute(moved).amplitudes)


def test_image_as_on_the_processor():
    system = alloy((12.0, 15.0, 10.0), 90)
    waves = [
        TransmissionMicroscopy(k_max=3.0, precision="double", device=d).compute(system)
        for d in ("cpu", "cuda")
    ]
    lens = Lens(
        defocus=300.0, spherical=5e6, aperture=20.0, focal_spread=40.0,
        angular_spread=0.3, aberrations={"C12": (40.0, 20.0), "C23": (900.0, 5.0)},
    )  # fmt: skip
    done = []
    cpu, gpu = (
        w.image(lens, progress=lambda a, b: done.append((a, b))).intensity
        for w in waves
    )
    np.testing.assert_allclose(gpu, cpu, atol=1e-10)
    assert done[-1][0] == done[-1][1] > 64
    token = mp.CancelToken()
    token.cancel()
    with pytest.raises(mp.errors.Cancelled):
        waves[1].image(lens, cancel=token)


def test_convergent_beam_as_on_the_processor():
    system = alloy((20.0, 18.0, 15.0), 200, ("Al", "Cu"))
    options = {"k_max": 3.0, "vibrations": 0.02, "samples": 2, "precision": "double"}
    lens = Lens(aperture=12.0, defocus=40.0)
    cpu, gpu = (
        ConvergentBeamDiffraction(lens, 200, (4.0, 9.0), device=d, **options)
        .compute(system)
        .intensity
        for d in ("cpu", "cuda")
    )
    np.testing.assert_allclose(gpu, cpu, atol=1e-13)


@pytest.mark.parametrize("precision, tolerance", [("double", 1e-12), ("mixed", 2e-6)])
@pytest.mark.parametrize("window, region", [(9.0, True), (50.0, True), (50.0, False)])
def test_scan_as_on_the_processor(window, region, precision, tolerance, monkeypatch):
    system = alloy((21.0, 16.0, 12.0), 250, ("Al", "Cu"))
    lens = Lens(aperture=20.0, defocus=30.0, aberrations={"C12": (20.0, 30.0)})
    options = {
        "k_max": 4.0,
        "window": window,
        # the whole sample goes through as beams, a region as probes
        "region": (15.0, 1.0, 24.0, 5.0) if region else None,
        "patterns": 30.0,
        "depths": [5.0, 12.0],
        "vibrations": 0.02,
        "samples": 2,
        "precision": precision,
    }
    detectors = {"adf": (40, 95), "parts": Detector(5, 25, 4)}
    cpu, gpu = (
        ScanningMicroscopy(lens, detectors, device=d, **options).compute(system)
        for d in ("cpu", "cuda")
    )
    for name in detectors:
        np.testing.assert_allclose(gpu.signals[name], cpu.signals[name], atol=tolerance)
    np.testing.assert_allclose(gpu.center_of_mass, cpu.center_of_mass, atol=tolerance)
    np.testing.assert_allclose(gpu.patterns, cpu.patterns, atol=1e-6)
    # few probes and few planes at a time
    monkeypatch.setattr(_scanning, "_memory", lambda grid: (7, 4 * grid.bytes_of_plane))
    few = ScanningMicroscopy(lens, detectors, device="cuda", **options).compute(system)
    np.testing.assert_array_equal(few.signals["adf"], gpu.signals["adf"])
