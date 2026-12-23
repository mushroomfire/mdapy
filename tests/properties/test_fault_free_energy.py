# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The free energy of a stacking fault against its energy at rest, its harmonic
vibrations and a slip that leaves the crystal as it is, in MDAPY's own dynamics
and in LAMMPS where it is installed.

Nickel, whose fault costs 0.1 J/m²; that of argon costs 2e-4, less than any bound here.
Under 10 GPa, as the potential jumps at its cutoff, where the fifth neighbors of the
crystal at rest without pressure are: the forces near rest would not be linear."""

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.build._defects import slip
from mdapy.calculators import EAM, LAMMPS
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty
from mdapy.properties import _fault_free_energy
from mdapy.properties._defect_energies import _options, _relaxed
from mdapy.properties._fault_free_energy import _between_layers
from mdapy.properties.defects import stacking_fault_energy, stacking_fault_free_energy
from mdapy.simulation import minimize

PRESSURE = 10.0
ORIENTATION = [(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
FAST = dict(timestep=0.003, equilibration=1.0, switching=4.0, repeats=3, seed=2)


@pytest.fixture(scope="module", params=["mdapy", "lammps"])
def potential(request, tmp_path_factory):
    nickel = EAM.zhou(["Ni"])
    if request.param == "mdapy":
        return nickel
    pytest.importorskip("lammps")
    path = tmp_path_factory.mktemp("potential") / "Ni.eam.alloy"
    nickel.write(path)
    return LAMMPS(f"pair_style eam/alloy\npair_coeff * * {path} Ni", ["Ni"])


def crystal(potential, repeat):
    return minimize(
        build_crystal(
            "fcc", 3.46, elements="Ni", orientation=ORIENTATION, repeat=repeat
        ),
        potential,
        cell="full",
        pressure=PRESSURE,
        max_stress=1e-3,
    ).system


@pytest.fixture(scope="module")
def layers(potential):
    return crystal(potential, (2, 3, 3))


def partial(system):
    """1/6 [11-2], in a box that holds two periods of 1/2 [11-2] along x."""
    return np.array([system.box.matrix[0, 0] / 6, 0, 0])


def test_the_plane_lies_between_layers(layers):
    plane = _between_layers(layers, 2)
    heights = layers.box.to_fractional(layers["positions"])[:, 2] % 1.0
    assert 0.4 < plane < 0.6
    assert np.abs(heights - plane).min() > 0.01


def test_a_whole_lattice_vector_makes_no_fault(potential, layers):
    # half of the box along x, which holds two periods of 1/2 [11-2]
    whole = [layers.box.matrix[0, 0] / 2, 0, 0]
    result = stacking_fault_free_energy(
        layers, potential, whole, 30.0, pressure=PRESSURE, **FAST
    )
    assert abs(result.energy[0]) < 3 * result.error[0] + 2e-3


@pytest.mark.long_dynamics
def test_cold_as_at_rest(potential, layers):
    direction = partial(layers)
    plane = _between_layers(layers, 2)
    rest = stacking_fault_energy(
        layers, potential, direction, points=2, height=plane
    ).energy[1]
    assert rest > 0.1  # far above the bound
    result = stacking_fault_free_energy(
        layers, potential, direction, 5.0, pressure=PRESSURE, **FAST
    )
    assert result.energy[0] == pytest.approx(rest, abs=2 * result.error[0] + 1e-3)
    assert result.temperatures.tolist() == [5.0]
    assert result.area == pytest.approx(
        np.linalg.norm(np.cross(layers.box.matrix[0], layers.box.matrix[1])), rel=0.01
    )
    assert result.dissipation[0] < 1e-3
    assert not result.energy.flags.writeable


def stiffness(cell, potential):
    """The sum of ln λ over the curvatures λ of the energy in eV/Å², without the
    three of a shift of all atoms, by differences of the forces."""
    step = 2e-3
    rows = []
    for shift in np.eye(3 * len(cell)).reshape(-1, len(cell), 3) * step:
        there, back = (
            potential.compute(
                cell.with_columns(positions=cell["positions"] + sign * shift)
            ).forces
            for sign in (1, -1)
        )
        rows.append((back - there).ravel() / (2 * step))
    curvatures = np.linalg.eigvalsh(0.5 * (np.array(rows) + np.array(rows).T))
    assert abs(curvatures[:3]).max() < 1e-5 and curvatures[3] > 0.1
    return np.log(curvatures[3:]).sum()


@pytest.mark.long_dynamics
def test_the_vibrations_of_the_two_cells(potential, monkeypatch):
    """In a box that does not grow, a few layers at 10 K: what the energy at rest
    leaves of the free energy is kT/2 of the sum of ln λ of the fault less that of
    the crystal, some kT that the bound of the other tests would hide."""
    thin = crystal(potential, (2, 4, 1))
    monkeypatch.setattr(
        _fault_free_energy,
        "_solid_state",
        lambda cell, *_: (cell, None, cell.box.volume / len(cell)),
    )
    direction = partial(thin)
    moved = slip(thin, direction, height=_between_layers(thin, 2))
    movable = np.zeros((len(thin), 3), dtype=bool)
    movable[:, 2] = True
    energy, fault = _relaxed(
        moved.with_columns(movable=movable), potential, _options(1e-6, 5000)
    )
    rest = energy - potential.compute(thin).energy
    vibrations = 0.5 * (
        stiffness(fault.drop("movable"), potential) - stiffness(thin, potential)
    )
    assert vibrations < -2.4  # twice the bound
    options = dict(FAST, timestep=0.005, switching=16.0, repeats=4)
    result = stacking_fault_free_energy(thin, potential, direction, 10.0, **options)
    found = result.energy[0] * result.area / units.EV_PER_A2_TO_J_PER_M2 - rest
    assert found / (units.BOLTZMANN * 10.0) == pytest.approx(vibrations, abs=1.2)


def test_one_repeat_has_no_error_and_several_temperatures(potential, layers):
    result = stacking_fault_free_energy(
        layers,
        potential,
        partial(layers),
        [50.0, 200.0],
        pressure=PRESSURE,
        **dict(FAST, repeats=1, switching=1.0, equilibration=0.2),
    )
    assert (result.error == 0).all() and len(result.energy) == 2
    assert result.volume[0] < result.volume[1]


def test_progress_and_cancel(potential, layers):
    seen = []
    options = dict(FAST, repeats=1, switching=0.2, equilibration=0.1)
    stacking_fault_free_energy(
        layers,
        potential,
        partial(layers),
        20.0,
        progress=lambda d, t: seen.append((d, t)),
        **options,
    )
    assert seen[-1][0] == seen[-1][1]
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        stacking_fault_free_energy(
            layers, potential, partial(layers), 20.0, cancel=token, **options
        )


def test_invalid_input(potential, layers):
    direction = partial(layers)
    for wrong, match in (
        (dict(timestep=0.0), "positive"),
        (dict(equilibration=0.0), "positive"),
        (dict(switching=0.0), "positive"),
        (dict(repeats=0), "positive"),
        (dict(seed=0), "positive"),
    ):
        with pytest.raises(InvalidParameter, match=match):
            stacking_fault_free_energy(layers, potential, direction, 20.0, **wrong)
    with pytest.raises(InvalidParameter, match="temperatures"):
        stacking_fault_free_energy(layers, potential, direction, 0.0)
    with pytest.raises(InvalidParameter, match="three"):
        stacking_fault_free_energy(layers, potential, [1.0, 0.0], 20.0)
    with pytest.raises(InvalidParameter, match="calculator"):
        stacking_fault_free_energy(layers, object(), direction, 20.0)
    with pytest.raises(MissingProperty, match="element"):
        stacking_fault_free_energy(layers.drop("element"), potential, direction, 20.0)
    with pytest.raises(InvalidParameter, match="periodic"):
        stacking_fault_free_energy(
            layers.with_box(mdapy.Box(layers.box.matrix, pbc=(True, True, False))),
            potential,
            direction,
            20.0,
        )
    tilted = build_crystal("fcc", 3.46, elements="Ni")
    with pytest.raises(InvalidParameter, match="normal"):
        stacking_fault_free_energy(
            tilted.with_box(
                mdapy.Box(tilted.box.matrix + [[0, 0, 1.0], [0, 0, 0], [0, 0, 0]])
            ),
            potential,
            direction,
            20.0,
        )
