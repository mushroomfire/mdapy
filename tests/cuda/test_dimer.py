# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dimer method with a potential on the GPU against the same potential on
the processor. Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM, _gpu
from mdapy.simulation import dimer, minimize

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)


def pushed_vacancy():
    """A vacancy in copper with a neighbor pushed toward it, and the hop."""
    a = 3.615
    crystal = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
    relaxed = minimize(
        add_vacancies(crystal, atoms=[0]), EAM.zhou(["Cu"]), max_force=1e-6
    ).system
    x = relaxed["positions"]
    neighbor = np.argmin(np.linalg.norm(x - [a / 2, a / 2, 0.0], axis=1))
    hop = np.zeros_like(x)
    hop[neighbor] = -x[neighbor]
    return relaxed.with_columns(positions=x + hop / 20), hop


@pytest.mark.parametrize(
    "precision, energy, curvature", [("double", 1e-8, 1e-6), ("mixed", 1e-4, 1e-2)]
)
def test_the_saddle_on_the_gpu_is_the_saddle_on_the_processor(
    precision, energy, curvature
):
    start, hop = pushed_vacancy()
    cpu = dimer(start, EAM.zhou(["Cu"]), mode=hop, max_force=1e-4)
    gpu = dimer(
        start, EAM.zhou(["Cu"], device="cuda", precision=precision), mode=hop,
        max_force=1e-4,
    )  # fmt: skip
    assert cpu.converged and gpu.converged
    assert gpu.energy == pytest.approx(cpu.energy, abs=energy)
    assert gpu.curvature == pytest.approx(cpu.curvature, abs=curvature)
    assert abs(np.sum(gpu.mode * cpu.mode)) > 1 - curvature
    np.testing.assert_allclose(
        gpu.system["positions"], cpu.system["positions"], rtol=0, atol=1e-3
    )
