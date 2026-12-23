# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the passes at the density of a field refuse: every setting of DFT that
they would leave out in silence, by its name and before anything is computed.
With a stand-in for the field, on any machine."""

import types

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import loader
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure

HELD = {"magmoms": [1.0], "constrain_moments": True}
# the settings, their names in the message, and what refuses them by that name
# (phonons with moments refuse the spin first)
TABLE = [
    ({"hubbard": {"Al": ("3p", 3.0)}}, "hubbard", ("dielectric", "phonons")),
    ({"functional": "hse"}, 'functional="hse"', ("dielectric", "phonons", "bands")),
    (HELD, "constrain_moments", ("dielectric", "bands")),
    ({**HELD, "constrain_moments": "penalty"}, "constrain_moments", ("dielectric", "bands")),
    ({}, None, ()),
]  # fmt: skip


class Computed(Exception):
    """The pass went on to the GPU."""


def structure(monkeypatch, **settings):
    def computes(self):
        raise Computed

    monkeypatch.setattr(
        loader,
        "module",
        lambda: types.SimpleNamespace(
            monkhorst_pack=lambda counts, offset, reversal: (np.zeros((1, 3)), [1.0])
        ),
    )
    dft = DFT(300.0, pseudopotentials={"Al": "Al.upf"}, smearing="gaussian", sigma=0.2,
              kpoints=(1, 1, 1), **settings)  # fmt: skip
    pseudo = types.SimpleNamespace(ultrasoft=False, functional="PBE", valence=3.0)
    field = {
        "fermi": 0.0, "spins": 2 if "magmoms" in settings else 1, "bands": 8,
        "moments": settings.get("magmoms"), "pseudos": [pseudo], "mesh": np.array([1, 1, 1]),
        "files": [types.SimpleNamespace(spin_orbit=True, ultrasoft=False)], "dipole": None,
        "hubbard": {0: ("3p", 0.1)} if dft.hubbard else None, "cell": 7.6 * np.eye(3),
        "reciprocal": np.eye(3), "positions": np.zeros((1, 3)), "kinds": [0], "grid": (8, 8, 8),
    }  # fmt: skip
    monkeypatch.setattr(DFT, "_DFT__select_device", computes)
    monkeypatch.setattr(DFT, "_fixed_density", lambda self, system: field)
    system = mdapy.System(np.zeros((1, 3)), mdapy.Box(4.0 * np.eye(3)), elements=["Al"])
    return electronic_structure(system, dft)


@pytest.mark.parametrize("what", ["dielectric", "phonons", "bands"])
@pytest.mark.parametrize(("settings", "name", "refusing"), TABLE)
def test_the_settings_of_a_pass(monkeypatch, settings, name, refusing, what):
    found = structure(monkeypatch, **settings)
    call = {
        "dielectric": lambda: found.dielectric(1),
        "phonons": lambda: found.phonons(1, symmetry=False),
        "bands": lambda: found.energies([0.0, 0.0, 0.0]),
    }[what]
    if what in refusing:
        with pytest.raises(InvalidParameter, match="not take") as caught:
            call()
        assert name in str(caught.value)
    elif what == "phonons" and "magmoms" in settings:
        with pytest.raises(InvalidParameter, match="take no spin"):
            call()
    else:
        with pytest.raises(Computed):
            call()


def test_the_other_passes(monkeypatch):
    """The Hamiltonians of the error of the mesh and of the force theorem
    leave out the field of the constraint too."""
    held = structure(monkeypatch, **HELD)
    with pytest.raises(InvalidParameter, match="not take constrain_moments"):
        held.mesh_error()
    held = structure(monkeypatch, **HELD)
    with pytest.raises(InvalidParameter, match="not take constrain_moments"):
        held.magnetic_anisotropy([[0.0, 0.0, 1.0]])


def test_every_setting_is_named(monkeypatch):
    found = structure(monkeypatch, functional="hse", hubbard={"Al": ("3p", 3.0)})
    with pytest.raises(InvalidParameter, match='phonons does not take hubbard, functional="hse" yet'):  # fmt: skip
        found.phonons(1, symmetry=False)
