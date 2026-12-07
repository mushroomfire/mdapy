# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""DFT(relax_moments=True): a field of iron cut short of convergence relaxes
its moments by held fields and reaches the energy and magnetization of the
field run to convergence."""

import warnings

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


def test_what_relax_moments_takes(tmp_path):
    with pytest.raises(InvalidParameter, match="relax_moments must be True or False"):
        DFT(680.0, pseudopotentials=tmp_path, relax_moments=1)


def test_the_held_field_when_the_free_one_wanders(monkeypatch):
    """A free field that does not converge after held fields whose fields
    vanish: the last held field is the result, its energy less that of the
    constraint, with a warning."""
    from mdapy.calculators._dft import scf

    common = dict(kpoints=(4, 4, 4), smearing="gaussian", sigma=0.1, magmoms={"Fe": 2.5},
                  pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")})  # fmt: skip
    reference = DFT(680.0, **common)
    energy = reference.compute(iron()).energy
    run = scf.run

    def wandering(*args, **kwargs):
        r = run(*args, **kwargs)
        if "start_density" in kwargs and "constraint" not in kwargs:
            r = dict(r, converged=False)  # the free field after the held ones
        return r

    monkeypatch.setattr(scf, "run", wandering)
    dft = DFT(680.0, max_iterations=6, relax_moments=True, **common)
    # recorded: pytest.warns would raise again the warnings of spglib, which
    # the settings of the tests ignore by their module
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = dft.compute(iron())
    assert any("the last held field" in str(w.message) for w in caught)
    record = dft.last["moment_relaxation"]
    assert record["returned"] == "held" and record["fields"][-1] < 2e-3
    assert result.energy == pytest.approx(energy, abs=1e-5)
    assert "constraint_energy" not in dft.last
    # the held moment off the free one by its field over the stiffness, 0.002
    # eV/muB over ~1.5 eV/muB^2; the energy off by the square of that
    assert dft.last["magnetization"] == pytest.approx(
        reference.last["magnetization"], abs=3e-3
    )
