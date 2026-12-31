# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The state of a positron on the GPU: the same as on the processor.
Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.calculators import _gpu
from mdapy.errors import Cancelled
from mdapy.properties.defects import positron_lifetime

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

FCC = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])


def alloy(repeats, matrix=np.eye(3), seed=1, without=(0,)):
    """Al and Cu on shaken sites of a crystal with vacancies."""
    rng = np.random.default_rng(seed)
    cells = np.stack(np.meshgrid(*map(np.arange, repeats), indexing="ij"), axis=-1)
    x = (cells.reshape(-1, 1, 3) + FCC).reshape(-1, 3)
    x = np.delete(x, list(without), axis=0) * 4.0
    x = (x + rng.normal(0, 0.05, x.shape)) @ matrix
    elements = np.array(["Al", "Cu"])[rng.integers(0, 2, len(x))]
    box = np.diag(np.array(repeats) * 4.0) @ matrix
    return mp.System(positions=x, box=box, elements=elements)


SKEW = np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.2, 0.0, 0.95]])


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize(
    "repeats, matrix, spacing",
    [
        ((2, 2, 2), np.eye(3), 0.25),
        ((1, 2, 3), SKEW, 0.25),
        # grids by all radices, with lines of 140 and of 4 points
        ((3, 1, 5), np.eye(3), 0.142),
        ((1, 1, 1), np.eye(3), 1.0),
        ((4, 4, 4), SKEW, 0.3),
    ],
)
def test_as_on_the_processor(repeats, matrix, spacing, precision):
    system = alloy(repeats, matrix)
    options = {"spacing": spacing, "precision": precision}
    cpu = positron_lifetime(system, **options)
    gpu = positron_lifetime(system, device="cuda", **options)
    close = 1e-6 if precision == "double" else 1e-3
    assert gpu.lifetime == pytest.approx(cpu.lifetime, abs=close)
    assert gpu.energy == pytest.approx(cpu.energy, abs=close)
    assert gpu.core == pytest.approx(cpu.core, abs=1e-5)
    np.testing.assert_allclose(gpu.atoms, cpu.atoms, atol=1e-5)
    top = cpu.density.values.max()
    np.testing.assert_allclose(gpu.density.values, cpu.density.values, atol=1e-3 * top)
    again = positron_lifetime(system, device="cuda", **options)
    np.testing.assert_array_equal(again.density.values, gpu.density.values)
    assert again.lifetime == gpu.lifetime


@pytest.mark.parametrize("functional", ["bn", "bn-gga", "ap", "ap-gga", "qmc"])
def test_functionals(functional):
    system = alloy((2, 2, 2))
    options = {"functional": functional, "precision": "double"}
    if functional.startswith("bn"):
        options["high_frequency_dielectric"] = 10.0
    cpu = positron_lifetime(system, **options)
    gpu = positron_lifetime(system, device="cuda", **options)
    assert gpu.lifetime == pytest.approx(cpu.lifetime, abs=1e-6)


def test_region():
    system = alloy((4, 4, 4), without=(0, 130))
    region = ((0.5, 0, 0), 5.0)
    cpu = positron_lifetime(system, region=region)
    gpu = positron_lifetime(system, region=region, device="cuda")
    assert gpu.lifetime == pytest.approx(cpu.lifetime, abs=1e-3)
    np.testing.assert_allclose(gpu.atoms, cpu.atoms, atol=1e-5)


def test_progress_and_cancel():
    system = alloy((2, 2, 2))
    seen = []
    positron_lifetime(system, device="cuda", progress=lambda *at: seen.append(at))
    assert [done for done, _ in seen] == list(range(1, len(seen) + 1))
    token = mp.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        positron_lifetime(system, device="cuda", cancel=token)
