# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Elastic constants of third order and under pressure with a potential on the
GPU against the same potential on the processor. Skipped without the GPU part of
MDAPY or a device."""

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM, _gpu
from mdapy.properties.elastic import (
    pressure_elastic_constants,
    third_order_elastic_constants,
)
from mdapy.simulation import minimize

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_higher_elasticity_of_hcp(precision):
    """A crystal whose atoms relax under strain."""
    cpu = EAM.zhou(["Zr"])
    gpu = EAM.zhou(["Zr"], device="cuda", precision=precision)
    crystal = minimize(
        build_crystal("hcp", 3.23, c=5.15, elements="Zr"),
        cpu, cell="full", max_force=1e-6, max_stress=1e-5,
    ).system  # fmt: skip
    a, b = (third_order_elastic_constants(crystal, c) for c in (cpu, gpu))
    np.testing.assert_allclose(b.second, a.second, rtol=0, atol=0.01)
    np.testing.assert_allclose(b.third, a.third, rtol=0, atol=1.0)
    a, b = (pressure_elastic_constants(crystal, c, [0.0, 10.0]) for c in (cpu, gpu))
    np.testing.assert_allclose(b.volumes, a.volumes, rtol=1e-4)
    np.testing.assert_allclose(b.constants, a.constants, rtol=0, atol=0.1)
