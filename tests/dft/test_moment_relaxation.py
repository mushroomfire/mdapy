# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""DFT(relax_moments=True): a field of iron cut short of convergence relaxes
its moments by held fields and reaches the energy and magnetization of the
field run to convergence."""

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.calculators import DFT
from mdapy.errors import CalculationFailed, InvalidParameter

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)


def iron():
    h = 2.83 / 2
    cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]])
    return System(np.zeros((1, 3)), Box(cell), elements=["Fe"])


def test_a_field_cut_short_relaxes_to_the_ground_state():
    common = dict(kpoints=(4, 4, 4), smearing="gaussian", sigma=0.1, magmoms={"Fe": 2.5},
                  pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")})  # fmt: skip
    reference = DFT(680.0, **common)
    energy = reference.compute(iron()).energy
    with pytest.raises(CalculationFailed):
        DFT(680.0, max_iterations=6, **common).compute(iron())
    dft = DFT(680.0, max_iterations=6, relax_moments=True, **common)
    result = dft.compute(iron())
    assert result.energy == pytest.approx(energy, abs=1e-6)
    assert dft.last["magnetization"] == pytest.approx(
        reference.last["magnetization"], abs=1e-3
    )
    record = dft.last["moment_relaxation"]
    assert (
        record["fields"][-1] < 2e-3
        and len(record["steps"]) >= 1
        and record["free_steps"] <= 6
    )
    # a field that converges does not relax
    plain = DFT(680.0, relax_moments=True, **common)
    plain.compute(iron())
    assert "moment_relaxation" not in plain.last


def test_what_relax_moments_takes():
    with pytest.raises(InvalidParameter, match="relax_moments must be True or False"):
        DFT(680.0, relax_moments=1)
