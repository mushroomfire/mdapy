# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Field evaporation on the GPU: the same ions as on the processor.
Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

import mdapy as mp
from mdapy import Box, System
from mdapy.analysis import atom_probe
from mdapy.analysis.atom_probe import Lateral, RollUp
from mdapy.build import build_crystal
from mdapy.calculators import _gpu
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)


def shaken_tip(radius=22, length=45, structure="fcc", a=4.05, noise=0.05, seed=3):
    """A tip of two elements whose atoms are off their sites, so that no two have
    the same field."""
    tip = atom_probe.cut_tip(
        build_crystal(structure, a, elements="Al"),
        (0, 1, 2),
        radius=radius,
        length=length,
        shank_angle=2,
    )
    rng = np.random.default_rng(seed)
    p = tip["positions"] + noise * rng.normal(size=(len(tip), 3))
    elements = np.array(["Al", "Sc"])[rng.integers(0, 2, len(p))]
    return System(p, Box.enclosing(p), elements=elements)


FIELDS = {"Al": 1.9, "Sc": 2.0}


def both(tip, count, **options):
    cpu, gpu = (
        atom_probe.evaporate(
            tip, FIELDS, count, shank_angle=2, device=device, **options
        )
        for device in ("cpu", "cuda")
    )
    return cpu, gpu


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"shank": None},
        {"emission": Lateral(0.3, 0.1), "voltage": 1.0},
        {"emission": RollUp(0.2, 0.1)},
        {"temperature": 300.0},
    ],
    ids=["shank", "alone", "lateral", "roll-up", "rates"],
)
def test_the_ions_of_the_processor(options):
    """Without equal sites the order is the same, and the directions agree better
    than the tolerance of a flight."""
    tip = shaken_tip()
    cpu, gpu = both(tip, 700, **options)
    np.testing.assert_array_equal(gpu.atom, cpu.atom)
    np.testing.assert_allclose(gpu.voltage, cpu.voltage, rtol=1e-6)
    np.testing.assert_allclose(gpu.direction, cpu.direction, atol=2e-5)
    a, b = gpu.remaining, cpu.remaining
    np.testing.assert_array_equal(a["atom"], b["atom"])
    np.testing.assert_allclose(a["surface_field"], b["surface_field"], rtol=1e-6)


def test_bcc_and_more_new_sites_than_points():
    tip = shaken_tip(structure="bcc", a=3.16)
    cpu, gpu = both(tip, 200)
    np.testing.assert_array_equal(gpu.atom, cpu.atom)
    # with a wide shell an atom leaves up to 200 others at the surface
    wide = {"cutoff": 9.0, "coordination": 60, "shank": None}
    cpu, gpu = both(tip, 3, **wide)
    np.testing.assert_array_equal(gpu.atom, cpu.atom)
    a, b = gpu.remaining["surface_field"], cpu.remaining["surface_field"]
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_equal_sites():
    """In a perfect crystal rounding may pick another of two equal sites: until
    then the ions are the same, and there both have the same field."""
    tip = atom_probe.cut_tip(
        build_crystal("fcc", 4.05, elements="Al"), (0, 1, 2), 30, 60, shank_angle=2
    )
    cpu, gpu = both(tip, 600)
    other = np.flatnonzero(cpu.atom != gpu.atom)
    first = other[0] if len(other) else len(cpu)
    np.testing.assert_allclose(
        gpu.voltage[: first + 1], cpu.voltage[: first + 1], rtol=1e-5
    )
    np.testing.assert_allclose(gpu.direction[:first], cpu.direction[:first], atol=2e-5)
    assert len(np.intersect1d(cpu.atom, gpu.atom)) > 0.98 * len(cpu)


def test_repeats():
    tip = shaken_tip()
    a, b = (
        atom_probe.evaporate(tip, FIELDS, 130, shank=None, device="cuda")
        for _ in range(2)
    )
    np.testing.assert_array_equal(a.atom, b.atom)
    np.testing.assert_array_equal(a.direction, b.direction)
    np.testing.assert_array_equal(a.voltage, b.voltage)


def test_progress_cancel_and_refusals():
    tip = shaken_tip(12, 30)
    seen = []
    atom_probe.evaporate(
        tip,
        FIELDS,
        100,
        shank=None,
        device="cuda",
        progress=lambda *at: seen.append(at),
    )
    assert seen == [(64, 100), (100, 100)]
    token = mp.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        atom_probe.evaporate(tip, FIELDS, 1, shank=None, device="cuda", cancel=token)
    p = np.concatenate([tip["positions"], tip["positions"] + (200, 0, 0)])
    pair = System(p, Box.enclosing(p), elements="Al")
    with pytest.raises(InvalidParameter, match="one piece"):
        atom_probe.evaporate(pair, FIELDS, 1, shank=None, device="cuda")
    # atoms almost on top of each other
    p = np.concatenate([tip["positions"], tip["positions"][:20] + 0.3])
    with pytest.raises(CalculationFailed, match="did not converge"):
        atom_probe.evaporate(
            System(p), 1.9, 5, shank=None, fixed=np.zeros(len(p), bool), device="cuda"
        )
