# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Elastic constants, also of third order and under pressure with a potential on the
GPU against the same potential on the processor. Skipped without the GPU part of
MDAPY or a device."""

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM, Morse, StillingerWeber, _gpu
from mdapy.properties.elastic import (
    elastic_constants,
    pressure_elastic_constants,
    third_order_elastic_constants,
)
from mdapy.simulation import minimize

from calculators.potential_files import write_sw

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)


def made(name, folder, **options):
    if name == "eam":
        return EAM.zhou(["Zr"], **options)
    if name == "morse":
        return Morse({"Cu": (0.3429, 1.3588, 2.866)}, 5.0, **options)
    return StillingerWeber(write_sw(folder / "Si.sw", ("Si",)), **options)


# crystals whose atoms relax under strain
CRYSTALS = {
    "eam": build_crystal("hcp", 3.23, c=5.15, elements="Zr"),
    "morse": build_crystal("hcp", 2.6, c=4.25, elements="Cu"),
    "stillinger_weber": build_crystal("diamond", 5.431, elements="Si"),
}


@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("name", list(CRYSTALS))
def test_elasticity(tmp_path, name, precision):
    """In mixed precision too, the default: the relaxations go below its noise,
    and the differences lose its digits."""
    cpu = made(name, tmp_path)
    gpu = made(name, tmp_path, device="cuda", precision=precision)
    crystal = minimize(
        CRYSTALS[name], cpu, cell="full", max_force=1e-6, max_stress=1e-5,
        max_steps=20000,
    ).system  # fmt: skip
    a, b = (elastic_constants(crystal, c) for c in (cpu, gpu))
    np.testing.assert_allclose(b.constants, a.constants, rtol=0, atol=0.01)
    a, b = (third_order_elastic_constants(crystal, c) for c in (cpu, gpu))
    np.testing.assert_allclose(b.second, a.second, rtol=0, atol=0.01)
    np.testing.assert_allclose(b.third, a.third, rtol=0, atol=1.0)
    a, b = (pressure_elastic_constants(crystal, c, [0.0, 5.0]) for c in (cpu, gpu))
    np.testing.assert_allclose(b.volumes, a.volumes, rtol=1e-4)
    np.testing.assert_allclose(b.constants, a.constants, rtol=0, atol=0.1)
    assert gpu.precision == precision
