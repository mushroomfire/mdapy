# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electronic stopping power through the DFT calculator, hydrogen in small
cells: the energy gained is the work of the projectile; aluminium stops it
in proportion to its speed at low speed; a run gone on from its folder is the
run; both spins alike are none; the systems and calculators it refuses. The propagation itself is tested in
test_propagation.py, the averages and the files in
tests/properties/test_stopping.py."""

import os

import numpy as np
import pytest

from mdapy import Box, System, units
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.elements import atomic_masses
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.properties import _stopping
from mdapy.properties.electronic import electronic_stopping

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

A = 4.05
BOHR_VELOCITY = 21876.912  # Å/ps


@pytest.fixture(scope="module")
def folder():
    for element in ("Al", "H"):
        espresso.pseudo(f"{element}_std.upf")
    return os.environ["MDAPY_PSEUDO_DIR"]


@pytest.fixture(scope="module")
def system():
    crystal = build_crystal("fcc", A, elements="Al", repeat=(2, 1, 1))
    x = np.vstack([crystal["positions"], [[A / 4, A / 4, A / 4]]])
    return System(x, crystal.box, elements=["Al"] * 8 + ["H"])


def energies(speeds):
    """The energies in eV of hydrogen at speeds in atomic units."""
    mass = atomic_masses(["H"])[0] * units.AMU_A2_PER_PS2_TO_EV
    return 0.5 * mass * (np.asarray(speeds) * BOHR_VELOCITY) ** 2


def calculator(folder, **options):
    return DFT(350, **{"pseudopotentials": folder, "kpoints": (1, 2, 2), "sigma": 0.3,
                       **options})  # fmt: skip


OPTIONS = {"distance": 8.0, "skip": 2.0, "step": 0.1, "timestep": 1e-5}


def test_a_metal_slows_it_in_proportion_to_its_speed(folder, system, tmp_path):
    log = tmp_path / "log"
    s = electronic_stopping(system, calculator(folder), energies([0.25, 0.5, 1.0]),
                            (1, 0, 0), log=log, **OPTIONS)  # fmt: skip
    # the work of the projectile is the energy gained
    np.testing.assert_allclose(s.force_stopping, s.stopping, rtol=0.02)
    for x, gain, force in zip(s.paths, s.gains, s.forces):
        work = np.concatenate([[0], np.cumsum(0.5 * (force[1:] + force[:-1]) * np.diff(x))])  # fmt: skip
        np.testing.assert_allclose(work, gain, atol=0.02 * gain[-1])
    ratio = s.stopping[1] / s.stopping[0]
    assert 1.5 < ratio < 2.6
    # the size of it, from 4 (0.25) to 13 eV/Å (1.0) in larger cells
    assert 6 < s.stopping[2] < 18
    rows = np.loadtxt(log)
    assert len(rows) == sum(len(p) - 1 for p in s.paths)
    assert rows[:, 7].max() < 1e-6


def test_gone_on_from_its_folder(folder, system, tmp_path, monkeypatch):
    dft = calculator(folder)
    options = {**OPTIONS, "distance": 3.0, "skip": 0.5}
    whole = electronic_stopping(system, dft, energies(1.0), (1, 0, 0), **options)
    monkeypatch.setattr(_stopping, "_SAVE", -1.0)
    taken = _stopping._record
    calls = []

    def stops(*arguments):
        calls.append(1)
        if len(calls) == 12:
            raise KeyboardInterrupt
        return taken(*arguments)

    monkeypatch.setattr(_stopping, "_record", stops)
    with pytest.raises(KeyboardInterrupt):
        electronic_stopping(system, dft, energies(1.0), (1, 0, 0), restart=tmp_path,
                            **options)  # fmt: skip
    s = electronic_stopping(system, dft, energies(1.0), (1, 0, 0), restart=tmp_path,
                            **options)  # fmt: skip
    assert len(calls) == 12 + len(whole.paths[0]) - 11
    np.testing.assert_allclose(s.gains[0], whole.gains[0], atol=1e-5)
    np.testing.assert_allclose(s.forces[0], whole.forces[0], atol=1e-4)


def test_both_spins_alike_are_none(folder, system):
    options = {**OPTIONS, "distance": 2.0, "skip": 0.0}
    found = [
        electronic_stopping(
            system,
            calculator(folder, magmoms=m, tolerance=1e-8),
            energies(1.0),
            (1, 0, 0),
            **options,
        )  # fmt: skip
        for m in (None, {"H": 0.0, "Al": 0.0})
    ]
    np.testing.assert_allclose(found[1].gains[0], found[0].gains[0], atol=1e-4)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"functional": "r2scan"}, "not the functional 'r2scan'"),
        ({"functional": "hse"}, "not the functional 'hse'"),
        ({"hubbard": {"Al": ("3P", 1.0)}}, "not hubbard"),
        ({"spin_orbit": True}, "not spin_orbit"),
        ({"magmoms": {"H": (0, 0, 1.0)}}, "not noncollinear magmoms"),
        ({"total_magnetization": 1.0}, "not total_magnetization"),
        ({"charge": 1.0}, "not charge"),
        (
            {
                "excitation": {("up", 0): -1, ("up", 1): 1},
                "smearing": "fixed",
                "total_magnetization": 1.0,
                "magmoms": {"H": 1.0},
                "kpoints": (1, 1, 1),
            },
            "excitation",
        ),
        ({"magmoms": {"H": 1.0}, "relax_moments": True}, "not relax_moments"),
        ({"rescue": True}, "not rescue"),
        ({"sigma": 0.1, "electron_temperature": 20000}, "not electron_temperature"),
        ({"ecutrho": 2000}, "not an ecutrho above 4 encut"),
        ({"dipole_correction": 2}, "not dipole_correction"),
    ],
)
def test_calculators_it_refuses(folder, system, options, message):
    with pytest.raises(InvalidParameter, match=message):
        electronic_stopping(system, calculator(folder, **options), 1e4, (1, 0, 0))


def test_systems_it_refuses(folder, system):
    dft = calculator(folder)
    x = system["positions"]
    with pytest.raises(MissingProperty, match="element"):
        electronic_stopping(System(x, system.box), dft, 1e4, (1, 0, 0))
    open_box = system.box.matrix
    slab = System(x, Box(open_box, pbc=(True, True, False)), elements=["Al"] * 8 + ["H"])  # fmt: skip
    with pytest.raises(InvalidParameter, match="periodic along a, b and c"):
        electronic_stopping(slab, dft, 1e4, (1, 0, 0))
    mixed = DFT(350, pseudopotentials={
        "Al": espresso.pseudo("Al_std.upf"),
        "H": espresso.pseudo("H_std.upf"),
    }, max_iterations=2)  # fmt: skip
    with pytest.raises(CalculationFailed, match="did not converge in 2 steps"):
        electronic_stopping(system, mixed, 1e4, (1, 0, 0), **OPTIONS)
