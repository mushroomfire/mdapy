# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Electrons at a temperature of their own, through the DFT calculator:
``DFT(electron_temperature=)`` is Fermi-Dirac of the width k_B T with the
bands its occupations need; its forces and its pressure are the derivatives
of the free energy at k_B T of 2 and 5 eV, by central differences; molecular
dynamics keeps the free energy and the kinetic energy together, and not the
energy; ``hot_electrons``: the heat capacity from the energies of the fields
is that from their entropies, with the bands of 1e-5 that of 1e-7, at low
temperatures that of the density of states of the ground state, and on the
density of states of MDAPY the tables of Lin, Zhigilei and Celli (2008); the
moment of nickel falls with the temperature; the errors. Without the DFT in
tests/properties/test_hot_electrons.py."""

import contextlib
import os
import warnings

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.calculators import DFT, LennardJones
from mdapy.calculators._dft import calculator
from mdapy.errors import InvalidParameter
from mdapy.properties import _electronic
from mdapy.properties.electronic import HotElectrons, hot_electrons

from dft import espresso, gpu, public

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

KB = units.BOLTZMANN
EV = 1.0 / KB  # K


@pytest.fixture(scope="module")
def folder():
    espresso.pseudo("Al_std.upf")
    return os.environ["MDAPY_PSEUDO_DIR"]


@contextlib.contextmanager
def warned(text):
    """One UserWarning with the text among the warnings of the block; not
    pytest.warns, which gives back the others without the modules that the
    filters of the tests know them by."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    found = [w for w in caught if issubclass(w.category, UserWarning)]
    assert any(text in str(w.message) for w in found), [str(w.message) for w in caught]


def fcc(a, element):
    h = a / 2
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    return mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=[element])


def pair(element, a, c, shift):
    """Two atoms in a tetragonal cell, the second off its site."""
    positions = np.array([[0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.5 * c]]) + [
        [0.0, 0.0, 0.0],
        shift,
    ]
    return mdapy.System(positions, mdapy.Box([a, a, c]), elements=[element] * 2)


def test_an_electron_temperature_is_fermi_dirac_with_its_bands(folder, tmp_path):
    al = fcc(4.04, "Al")
    options = dict(pseudopotentials=folder, kpoints=(6, 6, 6), tolerance=1e-9)
    log = tmp_path / "hot.log"
    hot = DFT(300.0, electron_temperature=4 * EV, log=log, **options)
    assert hot.smearing == "fermi-dirac" and hot.sigma == pytest.approx(4.0)
    result = hot.compute(al)
    last = hot.last
    # the default, 6 bands, would leave a fifth of a band in the highest
    assert last["bands"] > 12 and last["top_occupation"] <= 1e-5
    arguments = last["parameters"]["arguments"]
    assert arguments["bands"] == last["bands"]
    assert arguments["electron_temperature"] == pytest.approx(4 * EV)
    assert last["entropy"] < -10.0  # -TS, eV
    # the same field with the smearing, its width and these bands given, but
    # for the electrons above the bands
    same = DFT(300.0, smearing="fermi-dirac", sigma=4.0, bands=last["bands"], **options)
    gas = last["free_gas"]
    alone = result.energy - gas["free_energy"]
    assert same.compute(al).energy == pytest.approx(alone, abs=1e-7)
    assert "free_gas" not in same.last
    # not variational as the free energy is: first order in what the fields left
    alone = last["entropy"] - gas["entropy"]
    assert same.last["entropy"] == pytest.approx(alone, abs=1e-5)
    # the next computation takes the bands of the last at once
    text = log.read_text()
    hot.compute(al)
    assert hot.last["bands"] == last["bands"]
    assert "bands from here" not in log.read_text()[len(text) :]
    # bands given are taken as they are, with a warning when they are too few
    few = DFT(300.0, electron_temperature=4 * EV, bands=8, **options)
    with warned("8 bands given leave"):
        few.compute(al)
    assert few.last["bands"] == 8 and few.last["top_occupation"] > 1e-3


def test_more_bands_where_the_first_count_is_short(folder, tmp_path, monkeypatch):
    al = fcc(4.04, "Al")
    options = dict(pseudopotentials=folder, kpoints=(4, 4, 4), tolerance=1e-8)
    reference = DFT(300.0, electron_temperature=2 * EV, **options)
    energy = reference.compute(al).energy
    # a first count of the default, 6: more bands until the highest is empty
    monkeypatch.setattr(calculator, "_hot_bands", lambda *a: 0)
    log = tmp_path / "hot.log"
    short = DFT(300.0, electron_temperature=2 * EV, log=log, **options)
    assert short.compute(al).energy == pytest.approx(energy, abs=2e-6)
    assert short.last["top_occupation"] <= 1e-5 and short.last["bands"] > 6
    assert "of a full band in the highest band" in log.read_text()
    assert short.last["parameters"]["arguments"]["bands"] == short.last["bands"]
    # and a failure where they may not be added
    monkeypatch.setattr(calculator, "_HOT_TRIES", 1)
    from mdapy.errors import CalculationFailed

    with pytest.raises(CalculationFailed, match="6 bands still leave"):
        DFT(300.0, electron_temperature=2 * EV, **options).compute(al)
    # more bands than the cutoff has plane waves
    monkeypatch.setattr(calculator, "_hot_bands", lambda *a: 5000)
    with pytest.raises(InvalidParameter, match="more than the plane waves of encut"):
        DFT(300.0, electron_temperature=2 * EV, **options).compute(al)


@pytest.mark.parametrize(
    ("element", "a", "c", "kt"),
    [("Al", 2.86, 4.04, 2.0), ("Al", 2.86, 4.04, 5.0), ("Si", 3.84, 5.43, 2.0),
     ("Si", 3.84, 5.43, 5.0)],
)  # fmt: skip
def test_forces_and_pressure_are_those_of_the_free_energy(folder, element, a, c, kt):
    """Two atoms, one off its site, with k_B T of 2 and 5 eV in LDA: the
    force on it against central differences of the free energy by 0.01 Å,
    and the pressure against those by a strain of 0.2 % with the same plane
    waves, the cutoff following the cell, as the virial is their derivative."""
    espresso.pseudo(f"{element}_std.upf")
    shift = np.array([0.11, -0.07, 0.05])
    options = dict(pseudopotentials=folder, kpoints=(3, 3, 3), symmetry=False,
                   functional="lda_pw", tolerance=1e-10, electron_temperature=kt * EV)  # fmt: skip
    dft = DFT(350.0, **options)
    system = pair(element, a, c, shift)
    result = dft.compute(system, ("energy", "forces", "virial"))
    bands = dft.last["bands"]
    assert dft.last["top_occupation"] <= 1e-5

    # the same bands for the cells beside it
    def free_energy(other, scale=1.0):
        fixed = DFT(350.0 / scale**2, bands=bands, **options)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the bands given, a little short
            return fixed.compute(other).energy

    step = 0.01
    numeric = []
    for d in range(3):
        move = np.zeros(3)
        move[d] = step
        numeric.append(
            -(free_energy(pair(element, a, c, shift + move))
              - free_energy(pair(element, a, c, shift - move))) / (2 * step)
        )  # fmt: skip
    off = np.abs(result.forces[1] - numeric).max()
    print(
        f"\n{element} at {kt} eV, {bands} bands: force {result.forces[1]}, off {off:.1e}"
    )
    largest = np.abs(result.forces[1]).max()
    assert largest > 5e-3 and off < min(2e-4, 0.01 * largest), off
    strain = 2e-3
    energies = []
    for sign in (1, -1):
        scale = 1 + sign * strain
        box = mdapy.Box(system.box.matrix * scale)
        energies.append(free_energy(system.with_box(box, scale_positions=True), scale))
    volume = system.box.volume
    numeric = -(energies[0] - energies[1]) / (
        volume * ((1 + strain) ** 3 - (1 - strain) ** 3)
    )
    pressure = np.trace(result.virial) / (3 * volume)
    gpa = units.EV_PER_A3_TO_GPA
    print(f"   pressure {pressure * gpa:.4f} GPa, differences {numeric * gpa:.4f} GPa")
    assert abs(pressure - numeric) * gpa < max(0.01, 1e-3 * abs(pressure) * gpa)


def test_dynamics_keeps_the_free_energy_with_the_kinetic_energy(folder):
    """Four aluminium atoms off their sites with their electrons at 2 eV, 60
    steps of 2 fs: the free energy and the kinetic energy together stay
    within 3 % of what the entropy term changes by (1.6 % measured, the
    error of the steps), which the energy alone would not keep."""
    from mdapy.build import build_crystal
    from mdapy.simulation import MolecularDynamics

    system = build_crystal("fcc", 4.04, elements="Al")
    rng = np.random.default_rng(5)
    system = system.with_columns(
        positions=system["positions"] + rng.normal(scale=0.12, size=(4, 3))
    )
    dft = DFT(250.0, pseudopotentials=folder, kpoints=(2, 2, 2), tolerance=1e-9,
              electron_temperature=2 * EV, restart="second_order", symmetry=False)  # fmt: skip
    heat = []
    with MolecularDynamics(system, dft, timestep=0.002) as md:
        md.velocities(1500.0, seed=3)
        for _ in range(6):
            md.run(10, thermo=1)
            heat.append(dft.last["entropy"])
        thermo = md.thermo
    total = thermo["total_energy"].to_numpy()
    drift = np.ptp(total)
    print(
        f"\nF + K over {len(total) - 1} steps: {drift:.2e} eV; -TS: {np.ptp(heat):.2e} eV"
    )
    assert np.ptp(thermo["kinetic_energy"].to_numpy()) > 0.05
    assert np.ptp(heat) > 0.01
    assert drift < 0.03 * np.ptp(heat)


def test_the_entropy_term_goes_with_the_result(folder):
    """entropy_term is -TS with an electron temperature, T dF/dT by central
    differences, in the info of the label and as the internal energy of a
    run; a smearing, which is numerical, has none."""
    system = fcc(4.04, "Al")
    options = dict(pseudopotentials=folder, kpoints=(6, 6, 6), tolerance=1e-10)
    t, step = 2 * EV, 0.005 * 2 * EV
    dft = DFT(300.0, electron_temperature=t, **options)
    result = dft.compute(system)
    assert result.entropy_term == dft.last["entropy"] < -1.0
    assert result.attach(system).info["entropy_term"] == result.entropy_term
    more, less = (
        DFT(300.0, electron_temperature=t + s, **options).compute(system).energy
        for s in (step, -step)
    )
    slope = t * (more - less) / (2 * step)
    print(f"\n-TS {result.entropy_term:.6f} eV, T dF/dT {slope:.6f} eV")
    assert result.entropy_term == pytest.approx(slope, rel=1e-4)
    from mdapy.simulation import MolecularDynamics

    with MolecularDynamics(system, dft, timestep=0.001) as md:
        md.run(0)
        row = md.thermo[0]
    found = row["total_energy"][0] - row["internal_energy"][0]
    assert found == pytest.approx(result.entropy_term, abs=1e-6)
    smeared = DFT(300.0, smearing="fermi-dirac", sigma=0.2, **options)
    assert smeared.compute(system).entropy_term is None
    assert smeared.last["entropy"] < 0.0


def test_cores_that_overlap_are_told_once(folder):
    """Two aluminium atoms far closer than their cores: a warning, once for a
    calculator, and the depth in last each time."""
    close = pair("Al", 4.0, 4.0, [-2.0, -2.0, -0.9])  # 1.1 Å apart
    dft = DFT(300.0, pseudopotentials=folder, kpoints=(2, 2, 2))
    told = "the cores of their pseudopotentials reach"
    with warned(told):
        dft.compute(close)
    depth = dft.last["core_overlap"]
    assert depth == pytest.approx(1 - 1.1 / (2 * 1.79 * 0.529177), abs=1e-4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dft.compute(close)
        assert dft.last["core_overlap"] == depth
        dft.compute(fcc(4.04, "Al"))
        assert dft.last["core_overlap"] == 0.0
    assert not any(told in str(w.message) for w in caught)


@pytest.fixture(scope="module")
def aluminium(folder):
    al = fcc(4.04, "Al")
    dft = DFT(300.0, pseudopotentials=folder, kpoints=(12, 12, 12), tolerance=1e-10)
    return (
        al,
        dft,
        hot_electrons(
            al, dft, np.array([1.0, 2.0, 4.5]) * EV, coupling_moment=185.9, mesh=16
        ),
    )


def test_the_heat_capacity_from_the_energies_is_that_from_the_entropies(aluminium):
    al, dft, hot = aluminium
    assert isinstance(hot, HotElectrons) and hot.method == "self-consistent"
    print(
        "\nAl: C_e (k_B per atom)",
        hot.heat_capacity / KB,
        "consistency",
        hot.consistency,
    )
    print("   fixed DOS", hot.fixed_dos.heat_capacity / KB, "bands", hot.bands)
    print("   mu", hot.chemical_potential, hot.fixed_dos.chemical_potential)
    print(
        "   p_e (GPa)",
        hot.electronic_pressure,
        "G",
        hot.coupling,
        hot.fixed_dos.coupling,
    )
    assert (hot.consistency < 1e-3).all()
    # F = E - T S, per atom, and the volume
    np.testing.assert_allclose(
        hot.free_energy, hot.energy - hot.temperatures * hot.entropy, atol=1e-9
    )
    assert hot.volume == pytest.approx(al.box.volume)
    assert hot.pressure.shape == hot.bands.shape == (3,) and hot.magnetization is None
    assert (np.diff(hot.bands) > 0).all() and hot.bands.dtype == np.int32
    # the electrons push outward, more the hotter they are: of free electrons
    # 2/3 of their energy per volume, here within a quarter of it
    gas = 2 / 3 * hot.energy / hot.volume * units.EV_PER_A3_TO_GPA
    assert (np.diff(hot.electronic_pressure) > 0).all()
    np.testing.assert_allclose(hot.electronic_pressure, gas, rtol=0.25)
    # aluminium keeps its bands: the density of states of the ground state
    # gives the same within 3 % up to 2 eV
    fixed = hot.fixed_dos
    assert fixed.method == "fixed-dos" and fixed.pressure is None
    np.testing.assert_allclose(
        hot.heat_capacity[:2], fixed.heat_capacity[:2], rtol=0.03
    )
    # the coupling takes the density of states at the Fermi level itself,
    # which a mesh of 16 holds to a few per cent
    np.testing.assert_allclose(hot.coupling[:2], fixed.coupling[:2], rtol=0.06)
    # the tables go into the two-temperature model
    from mdapy.simulation.controls import TwoTemperature

    control = TwoTemperature(
        (1, 1, 2), hot.table("heat_capacity"), 100.0, hot.table("coupling")
    )
    assert control.tables


def test_fewer_electrons_left_out_change_nothing(folder, monkeypatch):
    """Bands that leave 1e-7 in the highest in place of 1e-5: the heat
    capacity and the pressure of aluminium at 2 eV within 0.5 %."""
    al = fcc(4.04, "Al")
    options = dict(pseudopotentials=folder, kpoints=(8, 8, 8), tolerance=1e-10)
    # the default mesh of the densities of states, which are not looked at, of
    # 16 in place of 54
    monkeypatch.setattr(_electronic, "_THERMAL_SPACING", 0.17)
    loose = hot_electrons(al, DFT(300.0, **options), [2 * EV])
    monkeypatch.setattr(calculator, "_TOP_OCCUPATION", 1e-7)
    tight = hot_electrons(al, DFT(300.0, **options), [2 * EV])
    print(f"\nbands {loose.bands} {tight.bands}; C {loose.heat_capacity / KB} "
          f"{tight.heat_capacity / KB}; p {loose.pressure} {tight.pressure}")  # fmt: skip
    assert tight.bands[0] > loose.bands[0]
    assert loose.heat_capacity[0] == pytest.approx(tight.heat_capacity[0], rel=5e-3)
    assert loose.electronic_pressure[0] == pytest.approx(
        tight.electronic_pressure[0], rel=5e-3
    )
    assert loose.coupling is None and loose.fixed_dos.coupling is None


def test_at_low_temperatures_the_density_of_states_of_the_ground_state(folder):
    """Aluminium at 3000 and 6000 K on a mesh of 16: the self-consistent heat
    capacity within 4 % (2.8 and 0.4 % measured) of that of the density of states of the ground
    state, whose bands these temperatures barely change."""
    al = fcc(4.04, "Al")
    dft = DFT(300.0, pseudopotentials=folder, kpoints=(16, 16, 16), tolerance=1e-10)
    hot = hot_electrons(al, dft, [3000.0, 6000.0], mesh=16)
    print(
        "\nAl C_e (k_B)",
        hot.heat_capacity / KB,
        "fixed",
        hot.fixed_dos.heat_capacity / KB,
    )
    np.testing.assert_allclose(
        hot.heat_capacity, hot.fixed_dos.heat_capacity, rtol=0.04
    )
    np.testing.assert_allclose(
        hot.chemical_potential, hot.fixed_dos.chemical_potential, atol=0.02
    )
    assert (hot.consistency < 5e-3).all()


@pytest.mark.parametrize(("metal", "lattice"), [("Al", 4.05), ("Cu", 3.615)])
def test_the_tables_of_lin_zhigilei_and_celli_on_our_density_of_states(
    folder, metal, lattice
):
    """The heat capacity and the coupling of the density of states of MDAPY
    (PBE) against the tables the authors distribute, made from theirs (VASP,
    PW91), at 5000, 10 000 and 20 000 K. The heat capacity within 3 %, of
    copper at 5000 K within 12 %; the coupling over that at 5000 K (of
    copper, at 20 000 K over 10 000 K) within 5 % (10 %). Not the coupling
    over that at 300 K: it takes the density of states at the Fermi level
    itself, 0.33 per eV in their aluminium, 0.38 in ours on meshes of 24 and
    more, and the first excitations of the d electrons of copper follow the
    edge of its d band as exp(-edge / k_B T)."""
    espresso.pseudo(f"{metal}_std.upf")
    capacity, coupling = (
        np.loadtxt(public.path(f"{name}_{metal}.dat")) for name in ("Ce", "G")
    )
    system = fcc(lattice, metal)
    dft = DFT(500.0 if metal == "Al" else 1100.0, pseudopotentials=folder,
              kpoints=(12, 12, 12), tolerance=1e-9)  # fmt: skip
    t = np.array([5000.0, 10000.0, 20000.0])
    hot = hot_electrons(
        system, dft, t, method="fixed-dos", coupling_moment=1.0, mesh=32
    )
    assert hot.method == "fixed-dos" and hot.fixed_dos is None and hot.bands is None
    ours = hot.table("heat_capacity")[1]
    theirs = np.interp(t / 1e4, *capacity.T) * 1e5
    g, their_g = hot.coupling, np.interp(t / 1e4, *coupling.T)
    print(f"\n{metal}: C_e ours/theirs {ours / theirs}, G/G(5000 K) ours {g / g[0]} "
          f"theirs {their_g / their_g[0]}")  # fmt: skip
    if metal == "Al":
        np.testing.assert_allclose(ours, theirs, rtol=0.03)
        np.testing.assert_allclose(g / g[0], their_g / their_g[0], rtol=0.05)
    else:
        np.testing.assert_allclose(ours, theirs, rtol=0.12)
        np.testing.assert_allclose(ours[1:], theirs[1:], rtol=0.03)
        assert g[1] / g[0] > 1.5  # the d band is reached
        assert g[2] / g[1] == pytest.approx(their_g[2] / their_g[1], rel=0.10)


def test_the_moment_of_nickel_falls_with_the_temperature(folder):
    """Nickel with spin: its moment at 1500 K, and none at 12 000 K, which
    is a result and no warning; the heat capacity finite and the two ways to
    it alike at both."""
    espresso.pseudo("Ni_std.upf")
    ni = fcc(3.52, "Ni")
    dft = DFT(1000.0, pseudopotentials=folder, kpoints=(8, 8, 8), tolerance=1e-8,
              magmoms={"Ni": 1.0})  # fmt: skip
    # the mesh is that of the density of states, which is not looked at
    hot = hot_electrons(ni, dft, [1500.0, 12000.0], mesh=16)
    print("\nNi moment", hot.magnetization, "C_e (k_B)", hot.heat_capacity / KB,
          "consistency", hot.consistency)  # fmt: skip
    assert 0.3 < hot.magnetization[0] < 0.75 and hot.magnetization[1] < 0.02
    assert (hot.heat_capacity > 0).all() and np.isfinite(hot.heat_capacity).all()
    assert (hot.consistency < 1e-2).all()


def test_errors(folder, monkeypatch):
    al = fcc(4.04, "Al")
    dft = DFT(300.0, pseudopotentials=folder, kpoints=(4, 4, 4))
    for arguments, message in (
        (dict(dft=LennardJones({"Al": (0.1, 2.6)}, 5.0)), "needs the calculator DFT"),
        (dict(dft=DFT(300.0, pseudopotentials=folder, electron_temperature=1e4)),
         "without electron_temperature"),
        (dict(method="mermin"), "method must be one of"),
        (dict(temperatures=[]), "temperatures must be positive"),
        (dict(temperatures=[0.0, 5000.0]), "temperatures must be positive"),
        (dict(temperatures=[[5000.0]]), "temperatures must be positive"),
        (dict(temperatures=[500.0, 5000.0]), "method='fixed-dos' is the one"),
        (dict(temperatures=[5000.0, 115000.0]), "self-consistent method reaches 113769 K"),
        (dict(coupling_moment=0.0), "coupling_moment must be positive"),
        (dict(coupling_moment=[1.0]), "coupling_moment must be positive"),
    ):  # fmt: skip
        with pytest.raises(InvalidParameter, match=message):
            hot_electrons(al, **{"dft": dft, "temperatures": [5000.0], **arguments})
    # one k-point below 0.2 eV
    monkeypatch.setattr(_electronic, "_HOT_LEAST", 100.0)
    gamma = DFT(200.0, pseudopotentials=folder, kpoints=(1, 1, 1))
    with warned("one k-point at 2000 K"):
        hot_electrons(al, gamma, [2000.0], mesh=2)
    # silicon has no states at its Fermi level to couple
    espresso.pseudo("Si_std.upf")
    h = 5.431 / 2
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    si = mdapy.System(
        np.array([[0, 0, 0], [0.25, 0.25, 0.25]]) @ cell,
        mdapy.Box(cell),
        elements=["Si"] * 2,
    )
    for smearing, message in (
        ("gaussian", "zero at the Fermi level"),
        ("fixed", "with smearing='fixed'"),
    ):
        insulator = DFT(
            300.0, pseudopotentials=folder, kpoints=(4, 4, 4), smearing=smearing
        )
        with pytest.raises(InvalidParameter, match=message):
            hot_electrons(
                si, insulator, [300.0], method="fixed-dos", coupling_moment=1.0, mesh=4
            )
