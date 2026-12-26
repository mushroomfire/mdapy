# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Warnings of options of a run that nothing in it reads. The suite turns
warnings into errors, so a run outside pytest.warns shows that it gives none."""

import importlib.util
from functools import partial

import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS
from mdapy.simulation import MolecularDynamics


@pytest.fixture(scope="module")
def copper():
    return EAM.zhou(["Cu"])


@pytest.fixture
def crystal():
    return build_crystal("fcc", 3.615, elements="Cu", repeat=4)


def engines(copper, folder):
    copper.write(folder / "cu.eam.alloy")
    commands = f"pair_style eam/alloy\npair_coeff * * {folder / 'cu.eam.alloy'} Cu"
    yield copper
    if importlib.util.find_spec("lammps"):
        yield LAMMPS(commands, ["Cu"])


def test_options_that_a_run_does_not_read(crystal, copper, tmp_path):
    """Named in one warning, which says what holds a temperature or pressure."""
    nvt = {"ensemble": "nvt", "temperature": 300}
    langevin = nvt | {"thermostat": "langevin"}
    warned = {
        'temperature without .*"npt" hold a temp': {"temperature": 300},
        "temperature without effect: nph": {
            "ensemble": "nph", "pressure": 0.0, "temperature": 300
        },
        'pressure without .*"npt" hold a pressure': {"pressure": 0.0},
        "pressure without effect: nvt": nvt | {"pressure": 0.0},
        "thermostat and seed without": {"thermostat": "langevin", "seed": 3},
        "barostat without": {"barostat": "tri"},
        "seed and barostat without": nvt | {"barostat": "aniso", "seed": 3},
        "seed without effect: nvt with the nose": nvt | {"seed": 3},
    }  # fmt: skip
    for potential in engines(copper, tmp_path):
        with MolecularDynamics(crystal, potential) as md:
            md.velocities(300, seed=1)
            for message, options in warned.items():
                for run in (md.run, partial(md.iterate, save_every=1)):
                    with pytest.warns(UserWarning, match=f"^{message}") as caught:
                        run(2, **options)
                    assert len(caught) == 1 and caught[0].filename == __file__
            # what is read gives no warning, nor do dampings, which runs of
            # several ensembles share
            md.run(2, thermostat_damping=0.1, barostat_damping=1.0)
            md.run(2, **langevin, seed=3, thermostat_damping=0.1)
            md.run(2, ensemble="nph", pressure=0.0, barostat="tri", barostat_damping=1)
            md.run(2, ensemble="nphug", pressure=9.0, thermostat_damping=0.1)
