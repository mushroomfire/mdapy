# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The picture of a flat detector on the GPU: the same as on the processor.
Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis.xray import DetectorDiffraction, FlatDetector, XrayBeam
from mdapy.calculators import _gpu
from mdapy.errors import Cancelled

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

FCC = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])


def crystal(repeats, seed=1, elements=("Al", "Cu"), shift=0.1, turn=0.0):
    """Shaken sites of fcc with elements at random."""
    rng = np.random.default_rng(seed)
    cells = np.stack(np.meshgrid(*map(np.arange, repeats), indexing="ij"), axis=-1)
    x = (cells.reshape(-1, 1, 3) + FCC).reshape(-1, 3) * 4.0
    x += rng.normal(0, shift, x.shape)
    c, s = np.cos(turn), np.sin(turn)
    matrix = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    names = np.array(elements)[rng.integers(0, len(elements), len(x))]
    box = np.diag(np.array(repeats) * 4.0) @ matrix
    return mp.System(positions=x @ matrix, box=box, elements=names)


DETECTOR = FlatDetector(
    60.0, 2.0, (37, 50), center=(20.3, 9.1), tilt=(12.0, -7.0), rotation=20.0
)
BEAM = XrayBeam(
    10.0, bandwidth=0.01, divergence=(3.0, 2.0), direction=(0.2, 0.1, 1.0),
    polarization="linear",
)  # fmt: skip


@pytest.mark.parametrize("method", ["direct", "transform"])
@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize(
    "repeats, options",
    [
        ((4, 5, 6), {}),
        ((12, 3, 1), {"taper": 0.0, "anomalous": {"Cu": (-2.0, 3.0)}}),
        ((3, 3, 20), {"weights": {"Al": 1.5}}),
        ((1, 1, 1), {}),
    ],
)
def test_as_on_the_processor(repeats, options, precision, method):
    system = crystal(repeats, turn=0.3)
    options = {"method": method, **options}
    cpu = DetectorDiffraction(BEAM, DETECTOR, **options).compute(system)
    gpu = DetectorDiffraction(
        BEAM, DETECTOR, device="cuda", precision=precision, **options
    ).compute(system)
    assert gpu.method == method and gpu.nodes == cpu.nodes
    # of the amplitude: a dark pixel is a difference of large waves
    largest = np.sqrt(cpu.intensity.max())
    error = np.abs(np.sqrt(gpu.intensity) - np.sqrt(cpu.intensity)).max() / largest
    assert error < (1e-12 if precision == "double" else 3e-6)


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_many_tiles_of_modes(precision):
    # a long sample, several elements, one of them rare, and a detector in several
    # tiles of the wave vectors
    system = crystal((60, 20, 2), elements=("Al",) * 30 + ("Cu", "Ni"))
    detector = FlatDetector(70.0, 1.5, (90, 110))
    beam = XrayBeam(15.0, bandwidth=0.002)
    cpu = DetectorDiffraction(beam, detector, method="transform").compute(system)
    gpu = [
        DetectorDiffraction(
            beam, detector, method="transform", device="cuda", precision=precision
        ).compute(system)
        for _ in range(2)
    ]
    np.testing.assert_array_equal(gpu[0].intensity, gpu[1].intensity)
    largest = np.sqrt(cpu.intensity.max())
    error = np.abs(np.sqrt(gpu[0].intensity) - np.sqrt(cpu.intensity)).max() / largest
    assert error < (1e-12 if precision == "double" else 3e-6)


@pytest.mark.parametrize("method", ["direct", "transform"])
def test_progress_and_cancel(method):
    system = crystal((6, 6, 6))
    run = DetectorDiffraction(BEAM, DETECTOR, method=method, device="cuda")
    calls = []
    run.compute(system, progress=lambda done, total: calls.append((done, total)))
    assert calls[-1][0] == calls[-1][1]
    assert all(a[0] <= b[0] for a, b in zip(calls[:-1], calls[1:]))
    token = mp.CancelToken()
    with pytest.raises(Cancelled):
        run.compute(system, progress=lambda *_: token.cancel(), cancel=token)


@pytest.mark.parametrize("method", ["direct", "transform"])
def test_too_little_memory(method):
    system = crystal((8, 8, 8))
    run = DetectorDiffraction(
        BEAM, DETECTOR, method=method, device="cuda", precision="double"
    )
    want = run.compute(system).intensity
    held = cuda.device_memory()["held"]
    cuda._refuse_beyond(held + 50000)
    try:
        with pytest.raises(MemoryError, match='2048 atoms.*precision="mixed"'):
            run.compute(system)
    finally:
        cuda._refuse_beyond(0)
    assert cuda.device_memory()["held"] == held
    np.testing.assert_array_equal(run.compute(system).intensity, want)
