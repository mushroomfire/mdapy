# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the responses of ElectronicStructure refuse: every setting of DFT that
their pass at the density of the field would leave out in silence, by its name
and before anything is computed. With stand-ins for the GPU part and for the
field, on any machine."""

import types

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import loader, scf
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import ElectronicStructure, electronic_structure

EVERY = ("dielectric", "phonons", "electron_phonon")
HOT = {"electron_temperature": 5000.0, "sigma": 0.1}
HELD = {"total_magnetization": 0.0, "smearing": "fixed"}
# the settings, their names in the message, and the responses that refuse them
TABLE = [
    ({"hubbard": {"Al": ("3p", 3.0)}}, "hubbard", EVERY),
    ({"functional": "hse"}, 'functional="hse"', EVERY),
    ({"functional": "r2scan"}, 'functional="r2scan"', EVERY),
    ({"functional": "lda_gdsmfb", **HOT}, 'functional="lda_gdsmfb"', EVERY),
    ({"functional": "kdt16", **HOT}, 'functional="kdt16"', EVERY),
    ({"excitation": {("down", 0): -1, ("down", 1): 1}, **HELD}, "excitation", EVERY),
    ({"total_magnetization": 0.0}, "total_magnetization", EVERY),
    ({"magmoms": [1.0], "constrain_moments": True}, "constrain_moments", EVERY),
    ({"charge": 1.0}, "charge", EVERY),
    ({"dipole_correction": "z"}, "dipole_correction", EVERY),
    ({"spin_orbit": True}, "spin_orbit", EVERY),
    ({"magmoms": [[0.0, 0.0, 1.0]]}, "noncollinear magmoms", EVERY),
    ({"magmoms": [[1.0, 0.0, 0.0]], "spin_spiral": (0.0, 0.0, 0.25)}, "spin_spiral", EVERY),
    ({"magmoms": [1.0]}, "magmoms", ("electron_phonon",)),
    ({"ultrasoft": True}, "ultrasoft pseudopotentials or PAW datasets", ("dielectric", "electron_phonon")),
    ({}, None, ()),
    ({"precision": "mixed", "bands_on_host": True, "restart": True}, None, ()),
]  # fmt: skip


class Computed(Exception):
    """The response went on to its pass."""


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch):
    monkeypatch.setattr(loader, "module", lambda: types.SimpleNamespace())


def structure(monkeypatch, ultrasoft=False, **settings):
    settings = {"smearing": "gaussian", "sigma": 0.2, "kpoints": (1, 1, 1), **settings}
    dft = DFT(300.0, pseudopotentials={"Al": "Al.upf"}, **settings)
    moments = None if dft.magmoms is None else np.asarray(dft.magmoms, dtype=float)
    spinors = dft.spin_orbit or np.ndim(moments) == 2
    collinear = moments is not None or dft.total_magnetization is not None
    field = {
        "fermi": 0.0, "spins": 4 if spinors else 2 if collinear else 1, "bands": 8, "moments": moments,
        "pseudos": [types.SimpleNamespace(ultrasoft=ultrasoft, functional="PBE")],
        "hubbard": {0: ("3p", 0.1)} if dft.hubbard else None, "mesh": np.array([2, 2, 2]),
        "reciprocal": np.eye(3), "positions": np.zeros((1, 3)), "kinds": [0], "grid": (8, 8, 8),
    }  # fmt: skip
    monkeypatch.setattr(DFT, "_fixed_density", lambda self, system: field)
    system = mdapy.System(np.zeros((1, 3)), mdapy.Box(4.0 * np.eye(3)), elements=["Al"])
    return dft, field, electronic_structure(system, dft)


@pytest.mark.parametrize("response", EVERY)
@pytest.mark.parametrize(("settings", "name", "refusing"), TABLE)
def test_the_settings_of_a_response(monkeypatch, settings, name, refusing, response):
    dft, field, bands = structure(monkeypatch, **settings)
    call = getattr(bands, response)
    if response in refusing:
        with pytest.raises(InvalidParameter) as caught:
            call(1)
        words = str(caught.value)
        assert words.startswith(f"{response} does not take ") and name in words
        # nor do the passes themselves, for those that call them without it
        if response != "electron_phonon":
            run = dft._dielectric if response == "dielectric" else dft._dynamical
            with pytest.raises(InvalidParameter, match="does not take"):
                run(field, np.ones(3, dtype=int), np.zeros(3)) if response == "phonons" else run(field, np.ones(3, dtype=int))  # fmt: skip
    else:

        def computes(self, *args, **kwargs):
            raise Computed

        # the first that each response computes
        monkeypatch.setattr(DFT, "_dielectric", computes)
        monkeypatch.setattr(DFT, "_dynamical", computes)
        monkeypatch.setattr(
            ElectronicStructure, "_ElectronicStructure__level", computes
        )
        with pytest.raises(Computed):
            call(1)


def test_every_setting_is_named(monkeypatch):
    """Two at once, both named."""
    _, _, bands = structure(monkeypatch, functional="hse", charge=1.0)
    with pytest.raises(InvalidParameter, match='phonons does not take functional="hse", charge yet'):  # fmt: skip
        bands.phonons(1)


@pytest.mark.parametrize(
    "settings",
    [{"functional": "hse"}, {"magmoms": [1.0], "constrain_moments": True}, {"magmoms": [1.0], "constrain_moments": "penalty"}],
)  # fmt: skip
def test_the_bands_at_the_density(monkeypatch, settings):
    """The pass of the bands would solve them without the field that holds the
    moments; so would the Hamiltonians of the error of the mesh and of the
    force theorem, and these without the exact exchange of HSE06. The bands
    take it from those of the field, where a process has them whole."""
    name = "constrain_moments" if "magmoms" in settings else 'functional="hse"'
    dft, field, bands = structure(monkeypatch, **settings)
    field.update(
        files=[types.SimpleNamespace(spin_orbit=True, ultrasoft=False)], dipole=None
    )
    hse = "functional" in settings
    with pytest.raises(
        InvalidParameter,
        match=f"does not take {name} " + ("with more processes" if hse else "yet"),
    ):
        bands.energies([0.0, 0.0, 0.0])
    for call in (bands.mesh_error,
                 lambda: dft._force_theorem({**field, "spins": 2}, np.eye(3)[2:], np.ones(3, dtype=int))):  # fmt: skip
        with pytest.raises(InvalidParameter, match=f"does not take {name} yet"):
            call()


@pytest.mark.parametrize("held", [None, {"kpoints": np.zeros((1, 3))}])
@pytest.mark.parametrize("screened", [None, np.zeros(2)])
def test_the_response_to_displacements_refuses_hse(held, screened):
    """In the exchange that is held too, whose change with the atoms it
    lacks; and so the elements of the electron-phonon coupling, which take
    the same pass."""
    pseudo = types.SimpleNamespace(ultrasoft=False)
    phonon = {"q": (0.0, 0.0, 0.0), "screened": screened}
    with pytest.raises(ValueError, match="hse takes none of phonon yet"):
        scf.run(np.eye(3), np.zeros((1, 3)), [0], [pseudo], 10.0, functional="hse", phonon=phonon, held_exchange=held)  # fmt: skip
