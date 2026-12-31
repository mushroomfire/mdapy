# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The thermal conductivity by phonons on the GPU against the processor, mode
by mode: by tetrahedra and Gaussians, with masses and boundaries, solved with
the collision matrix on the GPU and taken from it row by row, in batches of
little memory, and in mixed precision; cells of 3, 12 and 24 branches; four
phonons in the same ways; sheets.
Skipped without the GPU part of MDAPY or a device."""

import sys

import numpy as np
import pytest
from properties.springs import with_springs
from properties.test_conductivity_sheets import graphene, slanted  # noqa: F401

from mdapy.build import build_crystal
from mdapy.calculators import EAM, _gpu
from mdapy.properties import _conductivity_device
from mdapy.properties.phonons import (
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.properties.transport import thermal_conductivity

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

TEMPERATURES = [100.0, 400.0]
EVERYTHING = dict(method="direct", mass_variances=True, boundary=1000.0)


@pytest.fixture(scope="module")
def constants():
    """By the number of branches."""
    potential = EAM.zhou(["Cu", "Ni"])
    alloy = build_crystal("l1_2", 3.6, elements=("Cu", "Ni"))
    double = build_crystal("l1_2", 3.6, elements=("Cu", "Ni"), repeat=(2, 1, 1))
    # no two atoms alike
    double = double.with_columns(mass=55.0 + 4.0 * np.arange(8))
    copper = primitive_cell(build_crystal("fcc", 3.615, elements="Cu"))
    out = {}
    for cell, supercell in ((copper, 4), (alloy, 2), (double, (1, 2, 2))):
        frames = displaced_supercells(
            cell, supercell=supercell, method="random", count=3, seed=1
        )
        frames = [
            f.with_columns(forces=potential.compute(f, ("forces",)).forces)
            for f in frames
        ]
        out[3 * len(cell)] = force_constants(cell, frames, cutoff_third=2.8)
    return out


@pytest.fixture(scope="module")
def quartic(constants):
    """Those with a fourth order, that of springs between neighbors."""
    return {b: with_springs(c, 2.8) for b, c in constants.items()}


def compare(constants, tolerance, precision=None, **options):
    expected = thermal_conductivity(constants, TEMPERATURES, **options)
    found = thermal_conductivity(
        constants, TEMPERATURES, device="cuda", precision=precision, **options
    )
    assert expected.kappa.max() > 0
    for name in ("gamma", "gamma_four", "gamma_masses", "mean_free_paths", "kappa"):
        there, here = getattr(found, name), getattr(expected, name)
        np.testing.assert_allclose(
            there, here, rtol=0, atol=tolerance * np.abs(here).max(), err_msg=name
        )


@pytest.mark.parametrize("options", [{}, {"sigma": 0.4}, EVERYTHING, {"sigma": 0.4, **EVERYTHING}])  # fmt: skip
@pytest.mark.parametrize("branches, mesh", [(3, 5), (3, (3, 4, 5)), (12, 3), (24, 2)])
def test_as_on_the_processor(constants, branches, mesh, options):
    compare(constants[branches], 1e-11, mesh=mesh, **options)


@pytest.mark.parametrize("branches, room", [(3, 200_000), (12, 300_000), (24, 500_000)])
def test_little_memory(constants, monkeypatch, branches, room):
    """In batches, of some modes at a time where one pair of wave vectors
    does not fit, the collision matrix row by row."""
    monkeypatch.setattr(_conductivity_device, "_BYTES", room)
    compare(constants[branches], 1e-11, mesh=3, **EVERYTHING)


@pytest.mark.parametrize("branches", [3, 12, 24])
def test_mixed_precision(constants, branches):
    compare(constants[branches], 1e-5, precision="mixed", mesh=3, method="direct")


@pytest.mark.parametrize("sigma", [None, 0.3])
@pytest.mark.parametrize("branches, mesh", [(3, 6), (3, (3, 4, 5)), (12, (2, 3, 2)), (24, (1, 2, 2))])  # fmt: skip
def test_four_phonons(quartic, branches, mesh, sigma):
    options = dict(mesh=mesh, sigma=sigma, four_phonons=True)
    compare(quartic[branches], 1e-10, **options)
    compare(quartic[branches], 1e-5, precision="mixed", **options)


@pytest.mark.parametrize("branches, room", [(3, 200_000), (12, 2_000_000), (24, 6_000_000)])  # fmt: skip
def test_four_phonons_in_little_memory(quartic, monkeypatch, branches, room):
    """The quadruplets in batches, of some modes at a time, and more
    temperatures than a thread sums."""
    monkeypatch.setattr(_conductivity_device, "_BYTES", room)
    monkeypatch.setattr(sys.modules[__name__], "TEMPERATURES", [100.0 * (t + 1) for t in range(9)])  # fmt: skip
    compare(quartic[branches], 1e-10, mesh=(1, 2, 2), four_phonons=True)


@pytest.mark.parametrize("sigma", [None, 0.6])
@pytest.mark.parametrize("name, mesh", [("graphene", 9), ("slanted", (6, 5, 1))])
def test_sheets(request, monkeypatch, name, mesh, sigma):
    """With every scattering at once, in batches too."""
    options = dict(mesh=mesh, sigma=sigma, thickness=3.0, **EVERYTHING)
    sheet = request.getfixturevalue(name)
    compare(sheet, 1e-10, four_phonons=True, **options)
    compare(sheet, 1e-5, precision="mixed", four_phonons=True, **options)
    monkeypatch.setattr(_conductivity_device, "_BYTES", 2_000_000)
    compare(sheet, 1e-10, **options)


def test_freed(constants):
    """The memory of the GPU goes with the calculation."""
    thermal_conductivity(constants[3], 300.0, mesh=3, device="cuda")
    held = cuda.device_memory()["held"]
    thermal_conductivity(constants[24], 300.0, mesh=2, device="cuda")
    assert cuda.device_memory()["held"] <= held
