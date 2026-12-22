# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The random numbers of a seed over the runs of the LAMMPS engine, whose
fixes are defined again in every run: the first run with a seed takes the
seed itself and each later run another, mixed from the seed, the kind of
noise and the number of the run, so that no run draws the numbers of an
earlier one again, and the same runs give the same atoms."""

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS
from mdapy.errors import Cancelled
from mdapy.simulation import MolecularDynamics, _dynamics
from mdapy.simulation.controls import Langevin, TwoTemperature

pytest.importorskip("lammps")


def thermostat(part):
    return {"ensemble": "nvt", "temperature": 300, "thermostat": "langevin",
            "thermostat_damping": 10.0, "seed": 5}  # fmt: skip


def bath(part):
    everyone = np.ones(864, dtype=bool)
    return {"controls": [Langevin(everyone, 300.0, damping=10.0, seed=5)]}


def electrons(part):
    # a heat capacity that keeps them at their temperature
    return {
        "controls": [
            TwoTemperature((1, 1, 1), 3e7, 50.0, 1e16, seed=5,
                           temperature=None if part else 3000.0)
        ]
    }  # fmt: skip


CASES = {"thermostat": thermostat, "bath": bath, "two-temperature": electrons}


def kicks(options, runs=2):
    """The velocities that each of the runs gave atoms that do not
    interact and start at rest, with a damping too long to count: the sums
    of the random forces of the run."""
    system = build_crystal("fcc", 8.0, elements="Ar", repeat=(6, 6, 6))
    zero = LAMMPS("pair_style zero 3.0\npair_coeff * *", ["Ar"])
    out = []
    with MolecularDynamics(system, zero, timestep=0.001) as md:
        before = np.zeros((len(system), 3))
        for part in range(runs):
            md.run(5, **options(part))
            now = md.system["velocities"]
            out.append(now - before)
            before = now
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_a_later_run_draws_other_numbers(case):
    first, second, third = kicks(CASES[case], 3)
    scale = np.abs(first).max()
    assert scale > 0.01
    # LAMMPS orders its atoms anew between runs: the same numbers again
    # would be the same kicks on other atoms, alike once sorted, to the
    # damping, a thousandth of them
    for a, b in ((first, second), (first, third), (second, third)):
        apart = np.abs(np.sort(a.ravel()) - np.sort(b.ravel())).max()
        assert apart > 0.05 * scale
        assert np.abs(a.sum(axis=0) - b.sum(axis=0)).max() > 0.05 * scale
    # of the same width
    assert second.std() == pytest.approx(first.std(), rel=0.1)
    assert third.std() == pytest.approx(first.std(), rel=0.1)


@pytest.mark.parametrize("case", list(CASES))
def test_the_same_runs_give_the_same_atoms(case):
    a, b = kicks(CASES[case]), kicks(CASES[case])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_the_first_run_takes_the_seed_itself(monkeypatch):
    """One run with a seed is the run it was before the seeds of later
    runs were mixed: with the mixing made to fail, the same atoms."""
    whole = kicks(thermostat, 1)[0]

    def never(seed, stream, run):
        assert run == 0
        return seed

    monkeypatch.setattr(_dynamics, "_run_seed", never)
    np.testing.assert_array_equal(kicks(thermostat, 1)[0], whole)
    with pytest.raises(AssertionError):
        kicks(thermostat, 2)


def test_a_run_stopped_before_its_first_step_does_not_count():
    whole = kicks(thermostat, 1)[0]
    system = build_crystal("fcc", 8.0, elements="Ar", repeat=(6, 6, 6))
    zero = LAMMPS("pair_style zero 3.0\npair_coeff * *", ["Ar"])
    token = mdapy.CancelToken()
    token.cancel()
    with MolecularDynamics(system, zero, timestep=0.001) as md:
        with pytest.raises(Cancelled):
            md.run(5, cancel=token, **thermostat(0))
        assert md.step == 0
        md.run(5, **thermostat(0))
        np.testing.assert_array_equal(md.system["velocities"], whole)
        # and the run that ran counts
        md.run(5, **thermostat(0))
        again = md.system["velocities"] - whole
    np.testing.assert_array_equal(again, kicks(thermostat, 2)[1])


def test_the_seed_of_a_run():
    seed_of = _dynamics._run_seed
    # the first run: the seed as it was given, the largest of LAMMPS too
    for seed in (1, 5, 12345, 900_000_000):
        assert seed_of(seed, 0, 0) == seed
    # later runs: a seed LAMMPS takes on every process, of the three alone
    seeds = [
        seed_of(seed, stream, run)
        for seed in (1, 2, 5, 12345, 900_000_000, 2**31 - 1)
        for stream in (0, 1, 4)
        for run in range(1, 200)
    ]
    assert all(isinstance(s, int) and 1 <= s <= 899_000_000 for s in seeds)
    assert len(set(seeds)) == len(seeds)  # 3582 of 899 million: none twice
    assert seed_of(5, 1, 3) == seed_of(5, 1, 3)
    assert (
        len({seed_of(5, 1, 3), seed_of(5, 0, 3), seed_of(5, 1, 4), seed_of(6, 1, 3)})
        == 4
    )
    # the numbers of splitmix64 from 0, as its reference gives them
    assert _dynamics._mixed(0) == 0xE220A8397B1DCDAF
    assert _dynamics._mixed(0x9E3779B97F4A7C15) == 0x6E789E6AA1B965F4
    # spread over the range: the mean of many near its middle
    many = np.array([seed_of(7, 1, run) for run in range(1, 4001)])
    assert many.mean() == pytest.approx(449_500_000, rel=0.03)
