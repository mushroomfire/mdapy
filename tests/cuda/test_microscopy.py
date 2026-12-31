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
    ConvergentBeamDiffraction,
    Lens,
    TransmissionMicroscopy,
)
from mdapy.calculators import _gpu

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
