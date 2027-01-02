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

EVERY = (
    "dielectric",
    "phonons",
    "electron_phonon",
    "dielectric_function",
    "rpa",
    "gw",
    "energy_loss",
)
TO_FIRST_ORDER = (*EVERY[:3], "rpa", "gw", "energy_loss")
HOT = {"electron_temperature": 5000.0, "sigma": 0.1}
HELD = {"total_magnetization": 0.0, "smearing": "fixed"}
# the settings, their names in the message, and the responses that refuse them
TABLE = [
    ({"hubbard": {"Al": ("3p", 3.0)}}, "hubbard", TO_FIRST_ORDER),
    ({"hubbard": {"Al": ("3p", 3.0)}, "ultrasoft": True}, "hubbard", EVERY),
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
    ({"ultrasoft": True}, "ultrasoft pseudopotentials or PAW datasets", ("electron_phonon", "rpa", "gw")),
    (HOT, "electron_temperature", ("rpa", "gw")),
    ({"smearing": "marzari-vanderbilt"}, 'smearing="marzari-vanderbilt"', ("rpa", "gw", "energy_loss")),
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
        "pseudos": [types.SimpleNamespace(ultrasoft=ultrasoft, functional="PBE", element="Al", valence=3.0)],
        "hubbard": {0: ("3p", 0.1)} if dft.hubbard else None, "mesh": np.array([2, 2, 2]),
        "occupations": np.ones((1, 1, 8)), "symmetric": False,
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
    if response == "energy_loss":  # of a momentum transfer, not of a mesh

        def call(mesh):
            return bands.energy_loss([2.0, 0.0, 0.0], mesh=mesh, broadening=5.0)

    if response == "gw":  # of states on a mesh

        def call(mesh):
            return bands.gw(mesh=mesh)

    if response in refusing:
        with pytest.raises(InvalidParameter) as caught:
            call(1)
        words = str(caught.value)
        assert words.startswith(f"{response} does not take ") and name in words
        # nor do the passes themselves, for those that call them without it
        if response == "dielectric_function":
            with pytest.raises(InvalidParameter, match="does not take"):
                dft._velocities(field, np.zeros((1, 3)), 8)
        elif response not in ("electron_phonon", "rpa", "gw", "energy_loss"):
            run = dft._dielectric if response == "dielectric" else dft._dynamical
            with pytest.raises(InvalidParameter, match="does not take"):
                run(field, np.ones(3, dtype=int), np.zeros(3)) if response == "phonons" else run(field, np.ones(3, dtype=int))  # fmt: skip
    else:

        def computes(self, *args, **kwargs):
            raise Computed

        # the first that each response computes
        monkeypatch.setattr(DFT, "_dielectric", computes)
        monkeypatch.setattr(DFT, "_dynamical", computes)
        monkeypatch.setattr(DFT, "_bands", computes)
        monkeypatch.setattr(DFT, "_rpa", computes)
        monkeypatch.setattr(DFT, "_gw", computes)
        monkeypatch.setattr(DFT, "_energy_loss", computes)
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


@pytest.mark.parametrize(("settings", "name", "refusing"), TABLE)
def test_the_settings_of_a_label(monkeypatch, settings, name, refusing):
    """hessian=True refuses what phonons does, before the field."""
    dft, field, _ = structure(monkeypatch, **settings)
    if "phonons" not in refusing:
        dft._check_response(field, "hessian")
        return
    with pytest.raises(InvalidParameter) as caught:
        dft._check_response(field, "hessian")
    assert str(caught.value).startswith("hessian does not take ")
    assert name in str(caught.value) and "displaces" not in str(caught.value)


@pytest.mark.parametrize("spins", [1, 2])
def test_what_a_label_says(monkeypatch, spins):
    """Of a made-up response of two atoms: the shifts taken out and their
    sizes, and the unit, the order and the moments in words."""
    from mdapy.calculators._dft import constraint

    rng = np.random.default_rng(4)
    raw, change = 0.01 * rng.normal(size=(6, 6)), rng.normal(size=(2, 6))
    dft, _, _ = structure(monkeypatch, moment_radius=1.0)
    up, down = rng.random((2, 20, 20, 20))
    dft._DFT__fixed = {
        "kinds": [0, 0], "spins": spins, "mesh": np.array([2, 2, 2]), "cell": 10.0 * np.eye(3),
        "grid": (20, 20, 20), "positions": np.array([[0.0] * 3, [0.5] * 3]),
    }  # fmt: skip
    monkeypatch.setattr(DFT, "_dynamical", lambda self, *a, radii, **k: (raw + 0j, None if radii is None else change, 0.0))  # fmt: skip
    dft.last = {}
    said = dft._DFT__hessian({"density": np.array([up, down])})
    assert said["unit"] == "eV/Å²" and said["order"] == "1x 1y 1z 2x 2y 2z ..."
    blocks = raw.reshape(2, 3, 2, 3)
    assert said["asr_residual"] == pytest.approx(np.abs(blocks.sum(axis=2)).max())
    assert said["sym_error"] == pytest.approx(np.abs(raw - raw.T).max())
    away = np.eye(6) - np.kron(np.full((2, 2), 0.5), np.eye(3))
    np.testing.assert_allclose(dft.last["hessian"], away @ (raw + raw.T) @ away / 2, atol=1e-14)  # fmt: skip
    if spins == 1:
        assert "moments" not in said and "moment_response" not in dft.last
        assert "moment_response_of" not in said
        return
    assert said["moments"] == "relaxed" and said["moment_response_of"] == "magmoms"
    assert said["radius"] == 1.0 and said["inner_radius"] == 1.0 / constraint.OUTER
    np.testing.assert_allclose(dft.last["moment_response"], change @ away, atol=1e-14)
    mean = change.reshape(2, 2, 3).mean(axis=1)
    assert said["moment_mean_residual"] == pytest.approx(np.abs(mean).max())
    raw += 1.0  # a shift that the calculator warns of
    with pytest.warns(UserWarning, match="shift of all atoms together changes a force"):
        dft._DFT__hessian({"density": np.array([up, down])})


def test_the_label_of_a_repeated_crystal(monkeypatch):
    """The matrix and the changes of the moments of the repeated cell, in the
    order of its atoms: of a pair potential, whose dynamical matrices stand
    in for the response, against differences of the forces of the repeated
    cell; the moment of an atom there is minus its force along x."""
    from mdapy.calculators import CalculatorResult, LennardJones
    from mdapy.properties import _dynamical
    from mdapy.properties.phonons import phonons
    from mdapy.transform import replicate

    counts, pair = np.array([2, 3, 1]), LennardJones({"Al": (0.4, 2.3)}, 3.9)
    box = np.array([[3.0, 0.1, 0.0], [0.0, 3.1, 0.2], [0.3, 0.0, 3.3]])
    places = np.array([[0.0, 0.0, 0.0], [0.45, 0.52, 0.55]])
    cell = mdapy.System(places @ box, mdapy.Box(box), elements=["Al", "Al"])
    constants = phonons(cell, pair, supercell=counts, displacement=1e-3).force_constants
    dft, field, _ = structure(monkeypatch, moment_radius=0.8, magmoms=[1.0, 1.0])
    # two moments, so that no operation takes one atom to the other and x to -x
    field.update(moments=np.array([1.0, 2.0]), positions=places, kinds=[0, 0], mesh=np.array([4, 6, 2]), grid=(12, 12, 12))  # fmt: skip

    def dynamical(self, ground, mesh, q, *, raw, radii, atoms=None, operations=None):
        assert raw
        found = _dynamical.from_force_constants(counts, constants, q)
        moments = None if radii is None else found[::3]
        return found, moments, 0.25 if q.any() else 0.0

    def label(self, system, ground, unfolded):
        matrix, change, crossing, said = unfolded(np.ones(2))
        assert unfolded(None)[1] is None
        assert crossing == 0.25 and said["irreducible_displacements"] > 0
        said["kpoints"] = (4, 6, 2)
        return CalculatorResult(
            energy=1.5, forces=np.ones((2, 3)) * [[1], [2]], virial=np.eye(3), volume=1.0, entropy_term=-0.5,
            info={"magnetization": 2.0, "fermi": 3.0, "hessian": matrix.ravel(), "moment_response": change,
                  "dft": {"arguments": {"kpoints": [4, 6, 2], "bands": 5, "magmoms": given, "sigma": 0.1}, "hessian": said}})  # fmt: skip

    monkeypatch.setattr(DFT, "_dynamical", dynamical)
    monkeypatch.setattr(DFT, "_repeated_label", label)
    monkeypatch.setattr(DFT, "_response_density", lambda self, system, ground: ground)
    for given, repeated in (({"Al": 1.0}, {"Al": 1.0}), ((1.0, 2.0), (1.0, 2.0) * 6)):
        frame = electronic_structure(cell, dft).hessian(counts)
        # the settings of the twelve atoms, and those of the two computed
        said = frame.info["dft"]
        assert said["arguments"] == {"kpoints": (2, 2, 2), "bands": 30, "magmoms": repeated, "sigma": 0.1}  # fmt: skip
        assert said["hessian"]["kpoints"] == (2, 2, 2)
        assert said["hessian"]["cell"] == {
            "atoms": 2, "repeats": (2, 3, 1), "kpoints": (4, 6, 2), "bands": 5, "magmoms": given,
        }  # fmt: skip
    whole = replicate(cell, counts)
    np.testing.assert_array_equal(frame["positions"], whole["positions"])
    np.testing.assert_array_equal(frame["forces"][:, 0], np.tile([1.0, 2.0], 6))
    assert frame.info["energy"] == 9.0 and frame.info["entropy_term"] == -3.0
    assert frame.info["magnetization"] == 12.0 and frame.info["fermi"] == 3.0
    np.testing.assert_array_equal(frame.info["virial"], 6 * np.eye(3))
    move = np.random.default_rng(2).normal(size=(12, 3))
    ends = [np.asarray(pair.compute(mdapy.System(whole["positions"] + h * move, whole.box, elements=["Al"] * 12)).forces)
            for h in (1e-4, -1e-4)]  # fmt: skip
    slope = (ends[0] - ends[1]) / 2e-4
    predicted = -(np.reshape(frame.info["hessian"], (36, 36)) @ move.ravel())
    np.testing.assert_allclose(predicted.reshape(12, 3), slope, atol=1e-3 * np.abs(slope).max())  # fmt: skip
    np.testing.assert_allclose(
        -np.asarray(frame.info["moment_response"]) @ move.ravel(), slope[:, 0],
        atol=1e-3 * np.abs(slope).max(),
    )  # fmt: skip


def test_what_a_repeated_crystal_refuses(monkeypatch):
    _, _, bands = structure(monkeypatch)
    with pytest.raises(InvalidParameter, match=r"\(2, 2, 2\), must be a multiple of the supercell \(3, 1, 1\)"):  # fmt: skip
        bands.hessian((3, 1, 1))
    _, _, bands = structure(monkeypatch, functional="hse")
    with pytest.raises(InvalidParameter, match='hessian does not take functional="hse"'):  # fmt: skip
        bands.hessian(2)


def test_the_spheres_of_a_label(monkeypatch):
    dft, field, _ = structure(monkeypatch, magmoms=[1.0], moment_radius=2.01)
    check = dft._DFT__check_hessian
    given = ({"hubbard": None}, field["pseudos"], np.ones(1), 4.0 * np.eye(3), np.zeros((1, 3)))  # fmt: skip
    with pytest.raises(InvalidParameter, match="2.01 Å meet: two atoms are 4.000 Å"):
        check(*given)
    dft.moment_radius = 1.99
    check(*given)
    dft.moment_radius = None
    with pytest.raises(InvalidParameter, match="needs moment_radius"):
        check(*given)
    dft.relax_moments = True
    dft.comm = types.SimpleNamespace(Get_size=lambda: 2)
    with pytest.raises(InvalidParameter, match="relax_moments, comm yet"):
        check(*given)


def test_the_velocities_of_several_passes(monkeypatch):
    """Put together from the passes of the bands, in eV Å."""
    dft, field, _ = structure(monkeypatch)
    rng = np.random.default_rng(0)
    v = rng.normal(size=(1, 5, 3, 4, 4)) + 1j * rng.normal(size=(1, 5, 3, 4, 4))

    def passes(self, ground, kpoints, bands, *, on_result, shared, extra):
        assert extra == {"velocities": True} and shared[0].shape == v.shape
        on_result(0, {"velocities": v[:, :3]})
        on_result(3, {"velocities": v[:, 3:]})
        return np.zeros((1, 5, 4))

    monkeypatch.setattr(DFT, "_bands", passes)
    e, out = dft._velocities(field, np.zeros((5, 3)), 4)
    assert e.shape == (1, 5, 4)
    np.testing.assert_allclose(out, v * 27.211386245988 * 0.529177210903, rtol=1e-12)


@pytest.mark.parametrize("held", [None, {"kpoints": np.zeros((1, 3))}])
def test_the_velocities_refuse_hse(held):
    """In the exchange that is held too, whose part of dH/dk they lack."""
    pseudo = types.SimpleNamespace(ultrasoft=False)
    with pytest.raises(ValueError, match="hse takes none of velocities"):
        scf.run(np.eye(3), np.zeros((1, 3)), [0], [pseudo], 10.0, functional="hse", velocities=True, held_exchange=held)  # fmt: skip
