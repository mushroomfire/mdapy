# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dimer method: the saddle point of the surface of Müller and Brown
against Newton's method, its direction and curvature against the Hessian,
and the saddle point of a vacancy hop against the climbing image of a nudged
elastic band."""

import io
from functools import cache

import numpy as np
import polars as pl
import pytest

from mdapy.calculators import EAM
from mdapy.core.system import System
from mdapy.elements import atomic_masses
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.simulation import DimerResult, dimer, neb
from simulation.test_neb import (
    Energies,
    Failing,
    MullerBrown,
    atom,
    minimum,
    muller_brown,
    newton,
    vacancy_hop,
)

# the plane of the surface: z held
_PLANE = np.array([[True, True, False]])


def near_minimum(dx: float, dy: float) -> System:
    x, y, _ = minimum(0.62, 0.03)["positions"][0]
    return atom(x + dx, y + dy).with_columns(movable=_PLANE)


# from a random direction, from the way out of the minimum, and from the
# stiffest direction of the saddle point, a turn by about a right angle
@pytest.mark.parametrize(
    "away, mode",
    [
        ((0.1, 0.1), None),
        ((-0.1, 0.15), [[-1.0, 1.0, 0.0]]),
        ((0.1, 0.1), [[0.87, 0.5, 0.0]]),
    ],
)
def test_the_dimer_climbs_to_the_saddle_of_an_analytic_surface(away, mode):
    result = dimer(near_minimum(*away), MullerBrown(), mode=mode, max_force=1e-8,
                   max_steps=5000)  # fmt: skip
    assert isinstance(result, DimerResult) and result.converged
    assert result.max_force < 1e-8 and 0 < result.steps < 5000
    saddle = result.system["positions"][0]
    exact, hessian = newton(saddle[:2])
    np.testing.assert_allclose(saddle[:2], exact, atol=1e-8)
    np.testing.assert_allclose(exact, [0.212, 0.293], atol=1e-3)  # Müller and Brown
    assert result.energy == pytest.approx(muller_brown(*exact)[0], abs=1e-12)
    assert result.system.info["energy"] == result.energy
    np.testing.assert_allclose(
        result.system["forces"], MullerBrown().compute(result.system).forces
    )
    # the direction of lowest curvature, in the plane, and its curvature to
    # the second order in the separation
    curvatures, directions = np.linalg.eigh(hessian)
    assert result.mode.shape == (1, 3) and result.mode[0, 2] == 0.0
    assert np.linalg.norm(result.mode) == pytest.approx(1.0, abs=1e-12)
    assert abs(result.mode[0, :2] @ directions[:, 0]) > 1 - 1e-6
    assert result.curvature < 0 < curvatures[1]
    assert result.curvature == pytest.approx(curvatures[0], abs=2e-2)
    assert not result.mode.flags.writeable


def test_the_curvature_is_second_order_in_the_separation():
    errors = []
    for separation in (0.004, 0.002, 0.001):
        result = dimer(near_minimum(0.1, 0.1), MullerBrown(), separation=separation,
                       max_force=1e-8, max_steps=5000)  # fmt: skip
        assert result.converged
        exact, hessian = newton(result.system["positions"][0, :2])
        errors.append(result.curvature - np.linalg.eigvalsh(hessian)[0])
    assert errors[0] > errors[1] > errors[2] > 0
    np.testing.assert_allclose(np.divide(errors[:2], errors[1:]), 4.0, rtol=0.05)


@cache
def band_saddle() -> System:
    initial, final = vacancy_hop()
    band = neb(initial, final, EAM.zhou(["Cu"]), images=3, max_force=1e-6,
               max_steps=5000)  # fmt: skip
    assert band.converged
    return band.images[band.highest]


def hop_start(share: float) -> tuple[System, np.ndarray]:
    """The relaxed vacancy with its neighbor moved a share of the way into
    it, and the hop."""
    initial, final = vacancy_hop()
    step = final["positions"] - initial["positions"]
    hop = int(np.argmax(np.abs(step).sum(axis=1)))
    x = initial["positions"].copy()
    x[hop] += share * step[hop]
    along = np.zeros_like(x)
    along[hop] = step[hop]
    return initial.with_columns(positions=x), along


def hessian(system: System, calculator) -> np.ndarray:
    x = system["positions"]
    h, n = 1e-4, x.size
    columns = np.empty((n, n))
    for k in range(n):
        step = np.zeros(n)
        step[k] = h
        up = calculator.compute(
            system.with_columns(positions=x + step.reshape(x.shape))
        )
        down = calculator.compute(
            system.with_columns(positions=x - step.reshape(x.shape))
        )
        columns[:, k] = -(up.forces - down.forces).ravel() / (2 * h)
    return 0.5 * (columns + columns.T)


@pytest.mark.parametrize("share, along", [(0.3, True), (0.2, False)])
def test_a_vacancy_hop_reaches_the_saddle_of_the_band(share, along):
    eam = EAM.zhou(["Cu"])
    start, hop = hop_start(share)
    result = dimer(start, eam, mode=hop if along else None, max_force=1e-6,
                   max_steps=5000)  # fmt: skip
    assert result.converged
    saddle = band_saddle()
    assert result.energy == pytest.approx(saddle.info["energy"], abs=1e-9)
    # the same configuration, but for a shift of all the atoms
    shift = result.system["positions"] - saddle["positions"]
    np.testing.assert_allclose(shift - shift.mean(axis=0), 0.0, atol=1e-5)
    # no part of the dimer shifts all the atoms
    np.testing.assert_allclose(result.mode.sum(axis=0), 0.0, atol=1e-12)
    # one negative curvature, its direction to the second order in the
    # separation
    curvatures, directions = np.linalg.eigh(hessian(result.system, eam))
    assert curvatures[0] < -1.0 and curvatures[4] > 0.5
    assert abs(result.mode.ravel() @ directions[:, 0]) > 1 - 1e-7
    assert result.curvature == pytest.approx(curvatures[0], abs=3e-4)


def test_atoms_held_still():
    eam = EAM.zhou(["Cu"])
    start, hop = hop_start(0.3)
    x = start["positions"]
    held = int(np.argmax(np.linalg.norm(x - x[np.abs(hop).sum(axis=1) > 0], axis=1)))
    movable = np.ones((len(start), 3), bool)
    movable[held] = False
    result = dimer(start.with_columns(movable=movable), eam, mode=hop,
                   max_force=1e-6, max_steps=5000)  # fmt: skip
    assert result.converged
    np.testing.assert_array_equal(result.system["positions"][held], x[held])
    np.testing.assert_array_equal(result.mode[held], 0.0)
    # the atom held where it was beside the vacancy, not where the saddle
    # point puts it: a little higher
    assert 0 < result.energy - band_saddle().info["energy"] < 1e-8


def test_out_of_a_minimum_by_the_largest_steps():
    # no force, a positive curvature: up along the dimer by max_step
    start = minimum(0.62, 0.03).with_columns(movable=_PLANE)
    seen = [(start["positions"][0], start.info["energy"])]

    def record(step, system, energy, curvature, max_force):
        seen.append((system["positions"][0], energy))

    result = dimer(start, MullerBrown(), max_steps=2, max_step=0.05, callback=record)
    assert not result.converged and result.steps == 2 and result.curvature > 0
    positions, energies = (np.array(column) for column in zip(*seen))
    np.testing.assert_allclose(np.abs(np.diff(positions, axis=0)).max(axis=1), 0.05)
    assert np.all(np.diff(energies) > 0)
    # along the dimer, turned to the direction of lowest curvature
    step = positions[-1] - positions[-2]
    curvatures, directions = np.linalg.eigh(newton(positions[0, :2])[1])
    assert curvatures[0] > 0
    assert abs(step[:2] @ directions[:, 0]) / np.linalg.norm(step) > 0.99


def test_a_log_a_callback_and_max_steps():
    stream = io.StringIO()
    result = dimer(near_minimum(0.1, 0.1), MullerBrown(), max_force=1e-6,
                   log=stream, log_every=7)  # fmt: skip
    text = stream.getvalue()
    assert "dimer (FIRE 2.0)" in text and "converged after" in text
    rows = np.loadtxt(io.StringIO(text), ndmin=2)
    assert rows.shape[1] == 6 and rows[0, 0] == 0  # and the wall time
    assert np.all(rows[1:-1, 0] % 7 == 0)
    # the last row: the result, with the dimer turned at the saddle point
    assert rows[-1, 0] == result.steps and rows[-1, 1] == pytest.approx(
        result.max_force, rel=1e-6
    )
    assert rows[-1, 2] == pytest.approx(result.energy, abs=1e-8)
    assert rows[-1, 3] == pytest.approx(result.curvature, abs=1e-6)
    seen = []

    def stop(step, system, energy, curvature, max_force):
        seen.append((step, len(system), energy, curvature, max_force))
        assert system.info["energy"] == energy and "forces" in system.table.columns
        return step == 3

    stream = io.StringIO()
    stopped = dimer(near_minimum(0.1, 0.1), MullerBrown(), callback=stop, log=stream)
    assert stopped.steps == 3 and not stopped.converged
    assert [s[0] for s in seen] == [1, 2, 3] and seen[-1][2] == stopped.energy
    assert "stopped by the callback after 3 steps" in stream.getvalue()
    assert len(np.loadtxt(io.StringIO(stream.getvalue()), ndmin=2)) == 2
    none = dimer(near_minimum(0.1, 0.1), MullerBrown(), max_steps=0)
    assert none.steps == 0 and not none.converged and none.computations > 1
    stream = io.StringIO()
    dimer(near_minimum(0.1, 0.1), MullerBrown(), max_steps=10, log=stream,
          log_every=5)  # fmt: skip
    assert "reached max_steps after 10 steps" in stream.getvalue()
    assert list(np.loadtxt(io.StringIO(stream.getvalue()))[:, 0]) == [0, 5, 10]


def test_the_log_of_a_start_at_the_saddle_point(tmp_path):
    first = dimer(near_minimum(0.1, 0.1), MullerBrown(), max_force=1e-8,
                  max_steps=5000)  # fmt: skip
    path = tmp_path / "dimer.log"
    again = dimer(first.system.with_columns(movable=_PLANE), MullerBrown(),
                  mode=first.mode, max_force=1e-6, log=path)  # fmt: skip
    assert again.converged and again.steps == 0
    rows = np.loadtxt(path, ndmin=2)
    assert len(rows) == 1 and rows[0, 3] == pytest.approx(again.curvature)
    assert again.curvature == pytest.approx(first.curvature, abs=1e-6)


def test_invalid_options():
    start = near_minimum(0.1, 0.1)
    calculator = MullerBrown()
    for bad in (
        {"separation": 0.0},
        {"max_force": -1.0},
        {"max_steps": -1},
        {"max_step": 0.0},
        {"timestep": 0.0},
        {"turns": 0},
        {"turns": True},
        {"turns": 2.0},
        {"log_every": 0},
        {"log_every": False},
        {"mode": np.ones((2, 3))},
        {"mode": [[np.nan, 1.0, 0.0]]},
    ):
        with pytest.raises(InvalidParameter):
            dimer(start, calculator, **bad)
    with pytest.raises(InvalidParameter, match="no part along"):
        dimer(start, calculator, mode=[[0.0, 0.0, 1.0]])
    with pytest.raises(InvalidParameter, match="energies and forces"):
        dimer(start, Energies())
    with pytest.raises(InvalidParameter, match="energies and forces"):
        dimer(start, "eam")
    with pytest.raises(CalculationFailed, match="not finite"):
        dimer(start, Failing())
    with pytest.raises(MissingProperty):
        dimer(System(table=start.table.drop("element"), box=start.box), calculator)


def test_a_mass_column_takes_the_place_of_elements():
    start = near_minimum(0.1, 0.1)
    mass = float(atomic_masses(np.array(["Cu"]))[0])
    table = start.table.drop("element").with_columns(mass=pl.lit(mass))
    result = dimer(System(table=table, box=start.box), MullerBrown(), max_force=1e-6)
    same = dimer(start, MullerBrown(), max_force=1e-6)
    assert result.converged and result.steps == same.steps
    np.testing.assert_allclose(result.system["positions"], same.system["positions"])
