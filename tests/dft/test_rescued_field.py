# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The fields of DFT(rescue=True) on a GPU: iron cut short of convergence ends
at the energy, forces, stress and moment of the field run to its end, with
what is held held; a field that converges is the same to the bit. The order of
the remedies is in test_rescue.py."""

import warnings

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

EVERYTHING = ("energy", "forces", "virial")


def iron():
    a = 2.83
    return System([[0.0, 0, 0], [0.52 * a, 0.5 * a, 0.5 * a]], Box(np.eye(3) * a),
                  elements=["Fe", "Fe"])  # fmt: skip


def dft(**options):
    file = "pd-fr/Fe-sp_r.upf" if options.get("spin_orbit") else "Fe_std.upf"
    options = dict(kpoints=(3, 3, 3), smearing="gaussian", sigma=0.1, magmoms={"Fe": 2.5},
                   pseudopotentials={"Fe": espresso.pseudo(file)}) | options  # fmt: skip
    return DFT(680.0, **options)


def failing(monkeypatch, attempts):
    """scf.run whose first attempts end before they converge."""
    run, count = scf.run, [0]

    def cut(*args, **options):
        count[0] += 1
        if count[0] <= attempts:
            options["max_iterations"] = 5
        return run(*args, **options)

    monkeypatch.setattr(scf, "run", cut)


@pytest.mark.parametrize(
    ("options", "attempts", "remedy"),
    [({}, 1, "mixing"), ({}, 2, "preconditioner"), ({}, 3, "moments"),
     ({"magmoms": None}, 1, "mixing"), ({"magmoms": None}, 2, "preconditioner"),
     ({"total_magnetization": 5.0}, 1, "mixing"), ({"total_magnetization": 5.0}, 2, "preconditioner"),
     ({"constrain_moments": True}, 1, "mixing"), ({"constrain_moments": True}, 2, "preconditioner"),
     ({"hubbard": {"Fe": ("3D", 2.0)}}, 1, "mixing"), ({"hubbard": {"Fe": ("3D", 2.0)}}, 3, "moments"),
     ({"charge": 0.5}, 1, "mixing"), ({"charge": 0.5}, 3, "moments"),
     ({"spin_orbit": True}, 1, "mixing"), ({"spin_orbit": True}, 2, "preconditioner")],
)  # fmt: skip
def test_a_rescued_field_is_the_field(monkeypatch, options, attempts, remedy):
    plain = dft(tolerance=1e-7, **options)
    expected = plain.compute(iron(), EVERYTHING)
    failing(monkeypatch, attempts)
    rescued = dft(tolerance=1e-7, rescue=True, **options)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        result = rescued.compute(iron(), EVERYTHING)
    assert any("converged only by" in str(w.message) for w in told)
    record = rescued.last["rescue"]
    assert record["remedy"] == remedy and record["returned"] == "free"
    assert record.get("turned", 0) == record.get("gone", 0) == 0
    assert result.energy == pytest.approx(expected.energy, abs=2e-6)
    assert np.allclose(result.forces, expected.forces, atol=2e-3)
    assert np.allclose(result.virial, expected.virial, atol=5e-3)
    if options.get("magmoms", 1) is not None:
        assert np.allclose(
            rescued.last["magnetic_moments"], plain.last["magnetic_moments"], atol=2e-3
        )
    # what was held is held
    if "total_magnetization" in options:
        assert rescued.last["magnetization"] == pytest.approx(5.0, abs=1e-6)
    if "constrain_moments" in options:
        assert np.allclose(rescued.last["magnetic_moments"], 2.5, atol=1e-4)
    assert rescued.last["charge"] == options.get("charge", 0.0)
    if "charge" in options:
        assert rescued.last["electrons"] == pytest.approx(
            plain.last["electrons"], abs=1e-12
        )


@pytest.mark.parametrize("options", [{}, {"magmoms": None, "preconditioner": "ldos"}])
def test_a_field_that_converges_is_the_same_to_the_bit(options):
    a, b = dft(**options), dft(rescue=True, **options)
    x, y = a.compute(iron(), EVERYTHING), b.compute(iron(), EVERYTHING)
    assert x.energy == y.energy
    assert np.array_equal(x.forces, y.forces) and np.array_equal(x.virial, y.virial)
    assert a.last["iterations"] == b.last["iterations"] and "rescue" not in b.last
