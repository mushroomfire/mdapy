# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the simulations warn of: a minimization that does not converge, and
atoms that begin at rest and that the thermostat has not heated. The suite
turns warnings into errors, so a run outside pytest.warns shows that it gives
none."""

import importlib.util
import re
import warnings

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS
from mdapy.errors import InvalidParameter
from mdapy.properties.defects import vacancy_formation_energy
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import AddForce, Hold, Move

COLD = r"began at rest and are still at .*md\.velocities"


@pytest.fixture(scope="module")
def copper():
    return EAM.zhou(["Cu"])


@pytest.fixture(scope="module")
def crystal():
    return build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))


def moved(system, by, seed=0):
    noise = np.random.default_rng(seed).normal(0, by, (len(system), 3))
    return system.with_columns(positions=system["positions"] + noise)


def test_a_minimization_that_stops_before_it_converges(crystal, copper):
    shaken = moved(crystal, 0.1)
    with pytest.warns(UserWarning, match="stopped at max_steps=3 before") as caught:
        result = minimize(shaken, copper, max_steps=3)
    assert not result.converged and result.steps == 3
    assert len(caught) == 1 and caught[0].filename == __file__
    with pytest.warns(UserWarning, match="max_stress 0.01 GPa"):
        minimize(shaken, copper, max_steps=2, cell="full")
    assert minimize(shaken, copper).converged
    # what was asked for: a stop by the callback, and the forces of the start
    stopped = minimize(shaken, copper, callback=lambda step, *_: step == 2)
    assert not stopped.converged and stopped.steps == 2
    assert not minimize(shaken, copper, max_steps=0).converged


def test_functions_that_look_at_the_convergence_do_not_warn(crystal, copper):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(InvalidParameter, match="converge"):
            vacancy_formation_energy(crystal, copper, max_steps=2)
    assert not caught


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_atoms_at_rest_under_a_thermostat_that_rescales(crystal, copper, ensemble):
    options = {"pressure": 0.0} if ensemble == "npt" else {}
    with MolecularDynamics(crystal, copper, timestep=0.002) as md:
        # ten damping times of 0.05 ps
        with pytest.warns(UserWarning, match=COLD) as caught:
            md.run(600, ensemble=ensemble, temperature=300, thermostat_damping=0.05,
                   thermo=50, **options)  # fmt: skip
        assert len(caught) == 1 and caught[0].filename == __file__
        assert "0.5 ps" in str(caught[0].message)
        assert md.thermo["temperature"][-1] < 3
        # as the warning says
        md.velocities(300, seed=1)
        md.run(300, ensemble=ensemble, temperature=300, thermostat_damping=0.05,
               **options)  # fmt: skip


def test_the_end_of_a_short_run_and_frames_read_one_by_one(crystal, copper):
    run = {"ensemble": "nvt", "temperature": (100, 300), "thermostat_damping": 0.05}
    with MolecularDynamics(crystal, copper, timestep=0.002) as md:
        md.run(20, **run)  # less than a damping time: too early to tell
        with pytest.warns(UserWarning, match="a thermostat at 300 K") as caught:
            md.run(50, **run)
        assert caught[0].filename == __file__
    with MolecularDynamics(crystal, copper, timestep=0.002) as md:
        with pytest.warns(UserWarning, match=COLD) as caught:
            for _ in md.iterate(50, save_every=25, **run):
                pass
        assert caught[0].filename == __file__


def test_atoms_that_warm_up_or_that_nobody_wants_warm(crystal, copper):
    run = {"ensemble": "nvt", "temperature": 300.0, "thermostat_damping": 0.05}
    some = np.arange(len(crystal)) < 50

    def dynamics(system, steps=300, controls=(), **options):
        with MolecularDynamics(system, copper, timestep=0.002) as md:
            md.run(steps, controls=controls, **{**run, **options})
            return md.thermo["temperature"][-1]

    # Langevin dynamics heats them, and without a thermostat rest is as asked
    assert dynamics(crystal, thermostat="langevin", seed=1) > 100
    assert dynamics(crystal, ensemble="nve", temperature=None,
                    thermostat_damping=None) < 1e-6  # fmt: skip
    # off the equilibrium positions, the forces move them
    assert dynamics(moved(crystal, 0.02)) > 30
    # a force on some, or some moved past the others
    assert dynamics(crystal, controls=[AddForce(some, (0.5, 0, 0))]) > 3
    assert dynamics(crystal, controls=[Move(some, (2.0, 0, 0))]) > 3
    # those held do not count, the free ones do
    with pytest.warns(UserWarning, match=COLD):
        dynamics(crystal, controls=[Hold(some)])
    free = np.repeat(~some[:, None], 3, axis=1)
    with pytest.warns(UserWarning, match=COLD):
        dynamics(crystal.with_columns(movable=free))


def test_the_dynamics_of_lammps_warns_too(crystal, copper, tmp_path):
    pytest.importorskip("lammps")
    path = tmp_path / "Cu.eam.alloy"
    copper.write(path)
    run = {"ensemble": "nvt", "temperature": 300.0, "thermostat_damping": 0.05}
    everyone = np.ones(len(crystal), dtype=bool)
    lmp = LAMMPS(f"pair_style eam/alloy\npair_coeff * * {path} Cu", ["Cu"])
    with MolecularDynamics(crystal, lmp, timestep=0.002) as md:
        with pytest.warns(UserWarning, match=COLD) as caught:
            md.run(100, **run)
        assert caught[0].filename == __file__
        # no atom is free to be heated
        md.run(100, controls=[Hold(everyone)], **run)
        md.run(100, controls=[Move(everyone, (0.0, 0, 0))], **run)
        md.velocities(300, seed=1)
        md.run(100, **run)


def engines(copper, folder):
    copper.write(folder / "cu.eam.alloy")
    commands = f"pair_style eam/alloy\npair_coeff * * {folder / 'cu.eam.alloy'} Cu"
    yield copper
    if importlib.util.find_spec("lammps"):
        yield LAMMPS(commands, ["Cu"])


def test_options_that_a_run_does_not_read(crystal, copper, tmp_path):
    """A temperature or a pressure without a thermostat or barostat is refused;
    what else has no effect is named in one warning."""
    nvt = {"ensemble": "nvt", "temperature": 300}
    langevin = nvt | {"thermostat": "langevin"}
    refused = {
        '"nvt", or md.velocities': {"temperature": 300},
        '"npt", or md.velocities': {
            "ensemble": "nph", "pressure": 0.0, "temperature": 300
        },
        'use "nph"': {"pressure": 0.0},
        'use "npt"': nvt | {"pressure": 0.0},
    }  # fmt: skip
    warned = {
        "thermostat and seed": {"thermostat": "langevin", "seed": 3},
        "barostat": {"barostat": "tri"},
        "seed and barostat": nvt | {"barostat": "aniso", "seed": 3},
        "seed": nvt | {"seed": 3},
    }
    for potential in engines(copper, tmp_path):
        with MolecularDynamics(crystal, potential) as md:
            md.velocities(300, seed=1)
            for message, options in refused.items():
                with pytest.raises(InvalidParameter, match=re.escape(message)):
                    md.run(2, **options)
                with pytest.raises(InvalidParameter, match=re.escape(message)):
                    md.iterate(2, save_every=1, **options)
            for names, options in warned.items():
                with pytest.warns(UserWarning, match=f"^{names} without") as caught:
                    md.run(2, **options)
                assert len(caught) == 1 and caught[0].filename == __file__
            # what is read gives no warning, nor do dampings, which runs of
            # several ensembles share
            md.run(2, thermostat_damping=0.1, barostat_damping=1.0)
            md.run(2, **langevin, seed=3, thermostat_damping=0.1)
            md.run(2, ensemble="nph", pressure=0.0, barostat="tri", barostat_damping=1)
            md.run(2, ensemble="nphug", pressure=9.0, thermostat_damping=0.1)
