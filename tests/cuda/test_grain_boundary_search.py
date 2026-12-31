# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The search for the structure of a grain boundary with a potential on the GPU: its
structures are relaxed, and of the energy that the processor computes for them. Skipped
without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

from mdapy import units
from mdapy.build import GrainBoundary, build_crystal
from mdapy.calculators import EAM, _gpu
from mdapy.properties.defects import grain_boundary_search
from mdapy.simulation import minimize

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_the_search(precision):
    host = EAM.zhou(["Cu"])
    unit = minimize(
        build_crystal("fcc", 3.615, elements="Cu"),
        host,
        cell="isotropic",
        max_stress=1e-6,
    ).system
    result = grain_boundary_search(
        unit,
        GrainBoundary((0, 0, 1), 5, (3, 1, 0)),
        EAM.zhou(["Cu"], device="cuda", precision=precision),
        temperature=(500, 900),
        starts=6,
        repeats=[(2, 1), (2, 2)],
        steps=500,
        thickness=20,
        region=8,
    )
    assert np.isfinite(result.annealed_energies).all()
    assert any(one.annealed for one in result.structures)
    bulk = host.compute(unit).energy / 4
    for one in (result.lowest, *result.structures):
        there = host.compute(one.system)
        a, b = one.system.box.matrix[:2]
        area = 2 * np.linalg.norm(np.cross(a, b))
        energy = (there.energy - len(one.system) * bulk) / area
        assert energy * units.EV_PER_A2_TO_J_PER_M2 == pytest.approx(
            one.energy, abs=1e-6 if precision == "double" else 1e-4
        )
        assert np.linalg.norm(there.forces, axis=1).max() < 2e-3
