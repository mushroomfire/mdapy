# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Laser pulses without the DFT: the field against the derivative of the vector
potential, its peak, its width, its energy; pulses from any vector potential;
and laser_excitation with an electron in a harmonic well, whose motion in the
field is known in closed form, in place of the electrons: the units of the
current, the work and the energy, the steps, the log, runs stopped and gone
on, what is refused; the current after a kick, whose spectrum is that of the
well; atoms on springs that move in the field. The operations of a crystal that keep a field and those
that keep a shifted mesh. With the electrons in tests/dft/test_laser.py."""

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from simulation import processes

from mdapy import System, units
from mdapy.build import build_crystal
from mdapy.calculators._dft import symmetry as symmetries
from mdapy.calculators._dft.calculator import BOHR, DFT, HARTREE
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties import _stopping
from mdapy.properties.electronic import (
    KickSpectrum,
    LaserExcitation,
    LaserPulse,
    kick_spectrum,
    laser_excitation,
)

AU = units.PLANCK / (2 * math.pi) / HARTREE  # ps
LIGHT, VACUUM = 299792458.0, 8.8541878188e-12  # SI


def pulses():
    given = {"field": 0.7, "duration": 0.01}
    times = np.linspace(0.0, 0.01, 4001)
    linear = LaserPulse(1.55, polarization=(0, 0, 2), **given)
    circular = LaserPulse(
        2.0, polarization=(1, 1j, 0), envelope="cos2", phase=0.4, **given
    )
    return {
        "linear": linear,
        "circular": circular,
        "given": LaserPulse.from_vector_potential(
            times, circular.vector_potential(times)
        ),
    }


@pytest.mark.parametrize("name", ["linear", "circular", "given"])
def test_the_field_is_the_derivative_of_the_vector_potential(name):
    pulse = pulses()[name]
    t, h = np.linspace(1e-5, 0.00999, 501), 1e-7
    slope = (pulse.vector_potential(t + h) - pulse.vector_potential(t - h)) / (2 * h)
    np.testing.assert_allclose(pulse.electric_field(t), -slope, atol=1e-6)
    for f in (pulse.vector_potential, pulse.electric_field):
        assert not f([-1.0, 0.0, 0.01, 0.02]).any()
        assert f(0.004).shape == (3,)
        np.testing.assert_array_equal(f(0.004), f([0.004])[0])
    # no less than the largest vector potential, and not much more
    a = np.linalg.norm(pulse.vector_potential(np.linspace(0, 0.01, 20001)), axis=1)
    assert a.max() <= pulse._largest() < 1.5 * a.max()
    # a sum of its directions
    d = pulse._directions()
    v = pulse.vector_potential(t)
    np.testing.assert_allclose(
        v @ np.linalg.pinv(d) @ d, v, atol=1e-10 * np.abs(v).max()
    )


def test_a_pulse_from_its_values_is_the_pulse():
    a, b = pulses()["circular"], pulses()["given"]
    t = np.linspace(0, 0.01, 1777)
    np.testing.assert_allclose(b.vector_potential(t), a.vector_potential(t), atol=1e-12)
    np.testing.assert_allclose(b.electric_field(t), a.electric_field(t), atol=1e-7)
    e = np.linspace(0.5, 4, 8)
    np.testing.assert_allclose(
        b.spectrum(e), a.spectrum(e), atol=1e-6 * a.spectrum(e).max()
    )
    assert b.duration == 0.01 and b.photon_energy is b.fwhm is b.intensity is None
    assert b.field == pytest.approx(a.field / math.sqrt(2), rel=1e-3)
    assert "4001 times" in repr(b)


@pytest.mark.parametrize(("envelope", "part"), [("cos2", 0.3641), ("cos4", 0.2613)])
def test_the_peak_and_the_width(envelope, part):
    pulse = LaserPulse(1.55, field=0.5, duration=0.05, polarization=(1, 0, 0),
                       envelope=envelope)  # fmt: skip
    np.testing.assert_allclose(pulse.electric_field(0.025), [0.5, 0, 0], atol=1e-12)
    assert pulse.fwhm == pytest.approx(part * 0.05, rel=1e-3)
    # the envelope of the vector potential squared at half the width
    x = math.pi * 0.5 * pulse.fwhm / 0.05
    assert math.cos(x) ** (2 * int(envelope[3])) == pytest.approx(0.5)
    turned = LaserPulse(1.55, field=0.5, duration=0.05, polarization=(1, 0, 0),
                        envelope=envelope, phase=math.pi)  # fmt: skip
    np.testing.assert_allclose(turned.electric_field(0.025), [-0.5, 0, 0], atol=1e-12)


def test_wavelength_and_intensity():
    pulse = LaserPulse(
        wavelength=800, intensity=1e12, duration=0.02, polarization=(0, 1, 0)
    )
    assert pulse.photon_energy == pytest.approx(1.549802, abs=1e-6)
    # I = c eps0 E^2 / 2 in SI
    assert 0.5 * LIGHT * VACUUM * (pulse.field * 1e10) ** 2 == pytest.approx(1e16)
    assert pulse.intensity == pytest.approx(1e12)
    assert "1.5498 eV" in repr(pulse)
    with pytest.raises(ValueError):
        pulse.polarization[0] = 1.0


@pytest.mark.parametrize("name", ["linear", "circular", "given"])
def test_the_spectrum_adds_up_to_the_fluence(name):
    pulse = pulses()[name]
    t = np.linspace(0, 0.01, 40001)
    square = ((pulse.electric_field(t) * 1e10) ** 2).sum(axis=1)
    fluence = LIGHT * VACUUM * np.trapezoid(square, t * 1e-12)
    e = np.linspace(0, 12, 3001)
    assert np.trapezoid(pulse.spectrum(e), e) == pytest.approx(fluence, rel=1e-5)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"photon_energy": None}, "photon_energy or wavelength"),
        ({"wavelength": 800}, "photon_energy or wavelength"),
        ({"field": None}, "field or intensity"),
        ({"intensity": 1e12}, "field or intensity"),
        ({"photon_energy": -1.0}, "photon_energy must be positive"),
        ({"field": 0.0}, "field must be positive"),
        ({"duration": math.inf}, "duration must be positive"),
        ({"polarization": (0, 0, 0)}, "polarization must be a vector"),
        ({"polarization": (1, 0)}, "polarization must be a vector"),
        ({"envelope": "gaussian"}, "envelope must be 'cos4' or 'cos2'"),
        ({"phase": math.nan}, "phase must be a number"),
    ],
)
def test_pulses_that_are_refused(change, message):
    given = {"photon_energy": 1.55, "field": 1.0, "duration": 0.01,
             "polarization": (0, 0, 1), **change}  # fmt: skip
    with pytest.raises(InvalidParameter, match=message):
        LaserPulse(**given)


def test_vector_potentials_that_are_refused():
    t = np.linspace(0, 0.01, 5)
    a = np.zeros((5, 3))
    a[2, 0] = 1e-4
    make = LaserPulse.from_vector_potential
    for times, values, message in (
        (t[:2], a[:2], "3 or more"),
        (t, a[:, 0], "3 or more"),
        (t, np.where(a > 0, math.nan, a), "must be numbers"),
        (t - 0.001, a, "ascending, from 0"),
        (t[::-1], a, "ascending, from 0"),
        (t, np.zeros((5, 3)), "must start at zero and not stay"),
        (t, a + 1e-4, "must start at zero"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            make(times, values)
    a[-1, 1] = 1e-5
    with pytest.warns(UserWarning, match="does not end at zero"):
        pulse = make(t + 0.001, a)
    assert not pulse.vector_potential([0.0005, 0.001]).any()
    np.testing.assert_allclose(pulse.vector_potential([0.011, 1.0]), [a[-1]] * 2)
    # through its values
    np.testing.assert_allclose(pulse.vector_potential(t + 0.001), a, atol=1e-18)


# ---- the runs

OMEGA, CHARGE = 0.25, 1.7  # of the well in hartree, and its electrons
CELL = 4.0  # Å


class Well:
    """What laser_excitation takes of a Propagation: CHARGE electrons in a
    harmonic well of their own, x'' = -OMEGA^2 x + dA/dt, whose p = x' - A,
    exact over a step for dA/dt constant in it. dE/dA = CHARGE x'."""

    rows = 2
    row = None  # that of its process, of several

    def __init__(self, broken=None, factor=1.0):
        self.x, self.v, self.time = np.zeros(3), np.zeros(3), 0.0
        self.a, self.steps, self.broken, self.factor = np.zeros(3), [], broken, factor
        self.__field = [0.0, 0.0, 0.0]

    @property
    def vector_potential(self):
        return self.__field

    @vector_potential.setter
    def vector_potential(self, a):
        if self.time == 0.0:  # a kick at the start
            self.v = self.v + np.array(a) - self.__field
        self.__field = a

    def advance(self, dt, corrections, middle, end):
        self.steps.append((dt, corrections))
        push = (np.array(end) - np.array(self.vector_potential)) / dt / OMEGA**2
        c, s = math.cos(OMEGA * dt), math.sin(OMEGA * dt)
        x = self.x - push
        self.x, self.v = push + c * x + s / OMEGA * self.v, c * self.v - OMEGA * s * x
        self.time += dt
        self.vector_potential = end

    def measure(self, forces, momentum, motion=False):
        assert momentum and forces == motion
        if self.broken and len(self.steps) >= self.broken:
            raise RuntimeError("the bands lost their norm")
        energy = 0.5 * CHARGE * (self.v @ self.v + OMEGA**2 * self.x @ self.x)
        out = {"energy": -7.0 + energy, "momentum": self.factor * CHARGE * self.v,
               "norm_error": 1e-11}  # fmt: skip
        return self.ions(out) if motion else out

    def start(self, taken):
        pass

    def excited(self, starts):
        shapes = [None if s is None else s.shape for s in starts]
        every = [(2, 3), (1, 3)]
        assert shapes == [s if self.row in (None, i) else None for i, s in enumerate(every)]  # fmt: skip
        return self.measure(False, True)["energy"] + 7.0

    def bands(self, row):
        if self.row not in (None, row):
            return np.zeros((0, 0), complex)
        return np.full((2 - row, 3), row + 1j * self.time)

    @property
    def history(self):
        return np.array([[*self.x, *self.v]]), self.steps[-1][0]

    def restore(self, time, step, history):
        self.x, self.v, self.time = history[0, :3], history[0, 3:], time


class Electrons(DFT):
    """The calculator with a Well for its electrons."""

    well = Well
    occupations = (((1.0, 0.5, 1e-12), (1.0, 0, 0)),)

    def __init__(self, comm=None, **options):
        self.grounds, self.runs, self.options, self.asked = 0, [], options, []
        self.comm = comm

    def _real_time(self, system, field, shift, moving=False):
        self.asked.append((field, shift))
        return {
            "pseudos": [SimpleNamespace(valence=3.0)], "positions": system.box.to_fractional(system["positions"]),
            "kinds": [0] * len(system), "mesh": (2, 2, 2), "offset": (0.0, 0.0, 0.5 * shift),
            "options": {"functional": "lda_pw"}, "symmetry": None,
            "points": (np.zeros((2, 3)), np.full(2, 0.5)),
            "cell": system.box.matrix / BOHR, "key": f"{len(system)} {shift}",
        }  # fmt: skip

    def _real_time_ground(self, taken, on_step=None):
        self.grounds += 1
        on_step(1, -190.0, 1e-3)
        rows = range(2) if self.comm is None else [self.comm.Get_rank()]
        return {"kpoints": np.zeros((2, 3)),
                "occupations": np.array(self.occupations),
                **{f"bands_{i}": np.zeros((3, 3), complex) for i in rows}}  # fmt: skip

    def _propagation(self, taken, ground, velocities, largest, frozen=False):
        assert velocities.shape == (len(taken["kinds"]), 3) and not velocities.any()
        self.runs.append(self.well(**self.options))
        self.runs[-1].frozen = frozen
        self.runs[-1].start(taken)
        if self.comm is not None:
            self.runs[-1].row = self.comm.Get_rank()
        self.runs[-1].largest = largest
        self.runs[-1].bands_given = ground.get("bands_0")
        return self.runs[-1]


@pytest.fixture
def system():
    return System(
        np.zeros((2, 3)) + [[0], [1.0]], CELL * np.eye(3), elements=["Al"] * 2
    )


PULSE = LaserPulse(
    7.0, field=0.5, duration=0.003, polarization=(0, 1, 2), envelope="cos2"
)


SHORT = LaserPulse(7.0, field=0.5, duration=0.002, polarization=(0, 0, 1))


def test_a_well_in_closed_form(system):
    dft = Electrons()
    r = laser_excitation(system, dft, PULSE, after=0.0005, timestep=2e-6)
    assert isinstance(r, LaserExcitation) and r.pulse is PULSE
    # x'' + W^2 x = -E: the energy left is |the transform of E at W|^2 / 2
    t = np.linspace(0, 0.003, 40001)
    field = PULSE.electric_field(t) * BOHR / HARTREE
    wave = np.exp(1j * OMEGA * t / AU)
    kick = np.trapezoid(field * wave[:, None], t / AU, axis=0)
    left = 0.5 * CHARGE * (np.abs(kick) ** 2).sum() * HARTREE
    assert left > 0.01
    assert r.absorbed_energy == pytest.approx(left / 2, rel=1e-4)
    joule = left * 1.602176634e-19 / (CELL * 1e-10) ** 3
    assert r.absorbed_density == pytest.approx(joule, rel=1e-4)
    np.testing.assert_allclose(r.work, r.energies, atol=1e-4 * left)
    # the power is the current times the field times the volume, in SI
    power = (r.current * r.field * 1e10).sum(axis=1) * (CELL * 1e-10) ** 3
    gained = np.gradient(r.energies * 1.602176634e-19, r.times * 1e-12)
    np.testing.assert_allclose(power, gained, atol=2e-3 * np.abs(gained).max())
    assert len(r.times) == len(r.field) == 1501 + 250
    np.testing.assert_allclose(np.diff(r.times), 2e-6)
    beyond = r.times >= 0.003
    assert np.isnan(r.excited_electrons[1:1500]).all()
    np.testing.assert_allclose(r.excited_electrons[beyond] * HARTREE, left, rtol=1e-4)
    assert r.excited_electrons[0] == 0
    run = dft.runs[0]
    assert len(run.steps) == 1750 and run.steps[0][1] == 0
    assert run.steps[0][0] == pytest.approx(2e-6 / AU)
    largest = PULSE._largest() * BOHR / HARTREE / AU
    assert 0.97 * largest < run.largest <= largest * (1 + 1e-12)
    field, shift = dft.asked[0]
    np.testing.assert_allclose(field[0], np.array([0, 1, 2]) / 5**0.5)
    assert shift is True
    with pytest.raises(ValueError):
        r.energies[0] = 1.0


def test_steps_that_do_not_fit(system):
    r = laser_excitation(system, Electrons(), PULSE, after=0.0, timestep=7e-6)
    assert len(r.times) == 430 and r.times[-1] == 0.003
    assert not np.isnan(r.excited_electrons[-1])
    given = LaserPulse.from_vector_potential(r.times, PULSE.vector_potential(r.times))
    s = laser_excitation(system, Electrons(), given, after=0.0, timestep=7e-6)
    np.testing.assert_allclose(s.energies, r.energies, atol=1e-6)


def test_a_work_that_is_not_the_gain(system):
    with pytest.warns(UserWarning, match="the work of the field and the energy gained"):
        laser_excitation(system, Electrons(factor=1.03), PULSE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        laser_excitation(system, Electrons(), PULSE)


def test_the_log_is_a_table(system, tmp_path):
    path = tmp_path / "laser.log"
    r = laser_excitation(system, Electrons(), PULSE, log=path)
    rows = np.loadtxt(path)
    assert len(rows) == len(r.times) - 1
    np.testing.assert_allclose(rows[:, 1], r.times[1:] * 1e3, atol=1e-5)
    np.testing.assert_allclose(rows[:, 2:5], r.field[1:], atol=1e-5)
    np.testing.assert_allclose(rows[:, 5:8], r.current[1:], rtol=1e-3)
    np.testing.assert_allclose(rows[:, 8], r.energies[1:], atol=1e-6)
    np.testing.assert_allclose(rows[:, 9], r.work[1:], atol=1e-6)
    text = path.read_text(encoding="utf-8")
    assert "laser pulse" in text and "shifted by half a step along c" in text
    assert "2 of them computed, 1 operations keep the field" in text and "cos2" in text
    assert "ground state: step" in text
    assert f"absorbed {r.absorbed_energy:.6f} eV per atom" in text


def test_a_run_that_stopped_goes_on(system, tmp_path, monkeypatch):
    whole = laser_excitation(system, Electrons(), PULSE)
    folder, log = tmp_path / "a" / "restart", tmp_path / "log"
    options = {"restart": folder, "log": log}
    monkeypatch.setattr(_stopping, "_SAVE", -1.0)  # every step
    with pytest.raises(CalculationFailed, match="the bands lost their norm"):
        laser_excitation(system, Electrons(broken=60), PULSE, **options)
    dft = Electrons()
    r = laser_excitation(system, dft, PULSE, **options)
    assert dft.grounds == 0
    assert len(dft.runs[0].steps) == len(whole.times) - 60
    assert dft.runs[0].bands_given[0, 0].imag > 0
    for name in ("energies", "work", "current", "excited_electrons"):
        np.testing.assert_allclose(getattr(r, name), getattr(whole, name), rtol=1e-9, atol=1e-9)  # fmt: skip
    assert "goes on after step 59" in log.read_text(encoding="utf-8")
    again = Electrons()
    s = laser_excitation(system, again, PULSE, **options)
    assert not again.runs and "done before" in log.read_text(encoding="utf-8")
    np.testing.assert_array_equal(s.energies, r.energies)
    other = LaserPulse(7.0, field=0.6, duration=0.003, polarization=(0, 1, 2))
    with pytest.raises(InvalidParameter, match="another system, calculator or pulse"):
        laser_excitation(system, again, other, **options)
    (folder / "pulse.npz").write_bytes(b"nothing")
    with pytest.raises(InvalidParameter, match="is not a file of a laser pulse"):
        laser_excitation(system, again, PULSE, **options)


def test_several_processes(system, tmp_path, monkeypatch):
    whole = laser_excitation(system, Electrons(), PULSE)
    folder, log = tmp_path / "restart", tmp_path / "log"
    options = {"restart": folder, "log": log}
    monkeypatch.setattr(_stopping, "_SAVE", -1.0)  # every step

    def broken(rank):
        dft = Electrons(comm=processes.world(), broken=60)
        with pytest.raises(CalculationFailed, match="the bands lost their norm"):
            laser_excitation(system, dft, PULSE, **options)

    def rest(rank):
        dft = Electrons(comm=processes.world())
        r = laser_excitation(system, dft, PULSE, **options)
        assert dft.grounds == 0 and len(dft.runs[0].steps) == len(whole.times) - 60
        return r

    def another(rank):
        with pytest.raises(InvalidParameter, match="another system, calculator or"):
            laser_excitation(system, Electrons(comm=processes.world()), SHORT, **options)  # fmt: skip

    processes.run(2, broken, monkeypatch)
    # the bands of both, which one process or more go on from
    with np.load(folder / "pulse.npz") as file:
        assert file["bands_0"].shape == (2, 3) and file["bands_1"].shape == (1, 3)
    found = processes.run(2, rest, monkeypatch)
    for r in found:
        np.testing.assert_allclose(r.energies, whole.energies, rtol=1e-9, atol=1e-9)
    # one of them writes the log
    assert log.read_text(encoding="utf-8").count("goes on after step 59") == 1
    processes.run(2, another, monkeypatch)


def test_energies_that_are_not_numbers(system, monkeypatch):
    monkeypatch.setattr(Well, "measure", lambda *_, **__: {"energy": math.nan, "momentum": [0, 0, 0]})  # fmt: skip
    with pytest.raises(CalculationFailed, match="is not a number"):
        laser_excitation(system, Electrons(), PULSE)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dft": None}, "needs the calculator DFT"),
        ({"pulse": 1.0}, "pulse must be a LaserPulse"),
        ({"timestep": 0.0}, "timestep must be positive"),
        ({"timestep": 6e-5}, "at most a tenth of the period"),
        ({"after": -1.0}, "after must be 0 or more"),
        ({"after": math.nan}, "after must be 0 or more"),
        ({"corrections": -1}, "corrections must be an integer"),
        ({"corrections": True}, "corrections must be an integer"),
    ],
)
def test_what_is_refused(system, change, message):
    given = {"dft": Electrons(), "pulse": PULSE, **change}
    with pytest.raises(InvalidParameter, match=message):
        laser_excitation(system, **given)


# ---- a kick


class Insulator(Electrons):
    occupations = (((1.0, 1.0, 0.0), (1.0, 1.0, 0.0)),)


def closed(photons, sigma):
    """The dielectric function of the well with a Gaussian for its line, by the
    integral of its imaginary part, and its squared plasma frequency (eV)."""
    unit = 4 * math.pi * CHARGE * (BOHR / CELL) ** 3 / OMEGA * HARTREE  # eV
    line = OMEGA * HARTREE
    x = np.linspace(line - 10 * sigma, line + 10 * sigma, 20001)
    height = np.exp(-0.5 * ((x - line) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
    part = 0.5 * math.pi * unit * height
    imaginary = np.interp(photons, x, part, left=0, right=0)
    far = np.abs(photons - line) > 10 * sigma
    real = [2 / math.pi * np.trapezoid(part * x / (x * x - w * w), x) for w in photons[far]]  # fmt: skip
    return imaginary, far, 1 + np.array(real)


@pytest.mark.parametrize("sigma", [0.1, 0.25])
def test_the_spectrum_of_a_well(system, sigma):
    dft = Insulator()
    w = np.linspace(0.5, 12.0, 231)
    r = kick_spectrum(system, dft, w, (0, 3, 4), sigma=sigma)
    assert isinstance(r, KickSpectrum)
    np.testing.assert_allclose(r.direction, [0, 0.6, 0.8])
    imaginary, far, real = closed(w, sigma)
    # the run ends where the window is 4e-5
    np.testing.assert_allclose(r.epsilon.imag, imaginary, atol=1e-4 * imaginary.max())
    np.testing.assert_allclose(r.epsilon.real[far], real, atol=2e-3)
    assert abs(r.plasma_frequency) < 1e-3
    assert r.times[-1] == pytest.approx(4.5 * AU * HARTREE / sigma)
    assert not dft.runs[0].frozen
    np.testing.assert_allclose(r.energy_loss, (-1 / r.epsilon).imag)
    # the electrons, of charge -1, are pushed by dA/dt > 0 along the kick
    start = -CHARGE * 5e-4 * (BOHR / CELL) ** 3 * 1.602176634e-19 / (AU * 1e-12) / (BOHR * 1e-10) ** 2  # fmt: skip
    assert r.current[0] == pytest.approx(start, rel=1e-6)
    assert dft.asked[0][0].tolist() == [[0.0, 0.6, 0.8]]


def test_a_kicked_metal(system, tmp_path):
    with pytest.raises(InvalidParameter, match="a metal needs damping"):
        kick_spectrum(system, Electrons(), 1.0, (1, 0, 0))
    log = tmp_path / "log"
    r = kick_spectrum(system, Electrons(), [1.0, 2.0], (1, 0, 0), damping=0.05,
                      interacting=False, log=log)  # fmt: skip
    # nothing is free in the well
    w = np.array([1.0, 2.0])
    line = 4 * math.pi * CHARGE * (BOHR / CELL) ** 3 / (OMEGA**2 - (w / HARTREE) ** 2)
    np.testing.assert_allclose(r.epsilon, 1 + line, rtol=2e-3)
    free = Electrons(factor=1.0)
    free.well = Free
    r = kick_spectrum(system, free, w, (1, 0, 0), damping=0.05)
    plasma = 4 * math.pi * CHARGE * (BOHR / CELL) ** 3 * HARTREE**2
    assert r.plasma_frequency == pytest.approx(plasma)
    np.testing.assert_allclose(r.epsilon, 1 - plasma / (w * (w + 0.05j)))
    text = log.read_text(encoding="utf-8")
    assert "a kick along [1.0, 0.0, 0.0]" in text and "independent electrons" in text
    assert np.isnan(np.loadtxt(log)[:, 8]).all()
    unequal = Insulator()
    unequal.occupations = (((1.0, 1.0, 0.0), (1.0, 0.0, 0.0)),)
    with pytest.raises(InvalidParameter, match="a metal needs damping"):
        kick_spectrum(system, unequal, 1.0, (1, 0, 0))


class Free(Well):
    def advance(self, dt, corrections, middle, end):
        self.time += dt


def test_a_kick_goes_on(system, tmp_path, monkeypatch):
    w = np.linspace(1, 9, 9)
    whole = kick_spectrum(system, Insulator(), w, (0, 0, 1))
    monkeypatch.setattr(_stopping, "_SAVE", -1.0)
    with pytest.raises(CalculationFailed, match="the bands lost their norm"):
        kick_spectrum(system, Insulator(broken=60), w, (0, 0, 1), restart=tmp_path)
    dft = Insulator()
    r = kick_spectrum(system, dft, w, (0, 0, 1), restart=tmp_path)
    assert dft.grounds == 0 and len(dft.runs[0].steps) == len(whole.times) - 60
    np.testing.assert_allclose(r.epsilon, whole.epsilon, rtol=1e-9)
    # other photon energies of the same run
    again = Insulator()
    r = kick_spectrum(system, again, 3.0, (0, 0, 1), restart=tmp_path)
    assert not again.runs and r.epsilon[0] == pytest.approx(whole.epsilon[2])
    with pytest.raises(InvalidParameter, match="another system, calculator or"):
        kick_spectrum(system, again, 3.0, (0, 1, 0), restart=tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dft": None}, "kick_spectrum needs the calculator DFT"),
        ({"energies": [0.0, 1.0]}, "energies must be positive"),
        ({"energies": []}, "energies must be positive"),
        ({"direction": (0, 0, 0)}, "direction must be a vector"),
        ({"direction": (0, 1)}, "direction must be a vector"),
        ({"sigma": 0.0}, "sigma must be positive"),
        ({"damping": -1.0}, "damping must be positive"),
        ({"corrections": -1}, "corrections must be an integer"),
    ],
)
def test_kicks_that_are_refused(system, change, message):
    given = {"dft": Insulator(), "energies": 1.0, "direction": (0, 0, 1), **change}
    with pytest.raises(InvalidParameter, match=message):
        kick_spectrum(system, **given)


# ---- atoms that move

SPRING, MOTION = 0.02, 40.0  # hartree / bohr^2, and in place of the electrons


class Springs(Well):
    """The well, and two atoms at the ends of a spring along x, each with an
    energy MOTION v^2 / 2 of its velocity, as projectors that move give."""

    def start(self, taken):
        self.cell = taken["cell"]
        self.places = taken["positions"] @ self.cell
        self.speeds = np.zeros((2, 3))

    def set_velocities(self, v):
        self.speeds = v @ self.cell

    def advance(self, dt, *arguments, **options):
        super().advance(dt, *arguments, **options)
        self.places = self.places + dt * self.speeds

    def ions(self, out):
        apart = self.places[1] - self.places[0]
        apart[0] -= REST
        out["energy"] += 0.5 * SPRING * apart @ apart
        out["energy"] += 0.5 * MOTION * (self.speeds**2).sum()
        out["forces"] = SPRING * np.array([apart, -apart])
        out["motion"] = MOTION * self.speeds
        return out


REST = 1.2 / BOHR


def light(speeds=None):
    """Two atoms of mass 1 u at 1 Å, of which the spring is 1.2 Å long."""
    s = System(np.array([[1.0, 1, 1], [2.0, 1, 1]]), CELL * np.eye(3), elements=["Al"] * 2)  # fmt: skip
    s = s.with_columns(mass=np.ones(2))
    return s if speeds is None else s.with_columns(velocities=np.asarray(speeds, float))


def springs(**options):
    dft = Electrons(**options)
    dft.well = Springs
    return dft


def test_atoms_that_move_in_closed_form():
    speeds = [[30.0, 0, 0], [30.0, 20.0, 0]]  # Å/ps
    r = laser_excitation(light(speeds), springs(), PULSE, move_atoms=True, after=0.02,
                         timestep=1e-5)  # fmt: skip
    # the mass that p = M v - dE/dv leaves is that less MOTION
    unit = 1.66053906892e-27 / 9.1093837139e-31
    mass = unit - MOTION
    w = math.sqrt(2 * SPRING / mass)
    t = r.times / AU
    first = np.array(speeds) * AU / BOHR
    apart = np.array([1.0 / BOHR - REST, 0, 0])
    swing = apart * np.cos(w * t)[:, None] + (first[1] - first[0]) / w * np.sin(w * t)[:, None]  # fmt: skip
    # both of the charge 3 in the field: v = -Z A / M
    drift = -3.0 / mass * PULSE.vector_potential(r.times) * BOHR / HARTREE / AU
    np.testing.assert_allclose(
        r.positions[:, 1] - r.positions[:, 0], (swing + [REST, 0, 0]) * BOHR, atol=2e-5
    )
    middle = r.velocities.mean(axis=1) * AU / BOHR
    np.testing.assert_allclose(middle, first.mean(axis=0) + drift, atol=1e-7)
    assert r.positions.shape == (len(t), 2, 3)
    np.testing.assert_allclose(r.velocities[0], speeds, rtol=1e-14)
    # nothing is lost to the atoms, which the field moves too
    still = laser_excitation(light(), Electrons(), PULSE, after=0.02)
    assert np.ptp(r.energies[r.times >= 0.003]) < 1e-6
    np.testing.assert_allclose(r.energies[-1], still.energies[-1], atol=1e-5)
    assert np.isnan(r.excited_electrons[1:]).all()
    # the ions carry their own current
    ions = 3.0 * (r.velocities.sum(axis=1)) * 1e2 / (CELL * 1e-10) ** 3 * 1.602176634e-19  # fmt: skip
    np.testing.assert_allclose(r.current - still.current, ions, rtol=1e-6)


def test_atoms_that_move_go_on(tmp_path, monkeypatch):
    log = tmp_path / "log"
    given = {"move_atoms": True, "after": 0.001}
    whole = laser_excitation(light(), springs(), PULSE, log=log, **given)
    rows = np.loadtxt(log)
    kinetic = 0.5 * 1.66053906892e-27 * (whole.velocities**2).sum(axis=(1, 2)) * 1e4 / 1.602176634e-19  # fmt: skip
    np.testing.assert_allclose(rows[:, 12], kinetic[1:], atol=1e-6)
    monkeypatch.setattr(_stopping, "_SAVE", -1.0)
    with pytest.raises(CalculationFailed, match="the bands lost their norm"):
        laser_excitation(light(), springs(broken=60), PULSE, restart=tmp_path, **given)
    dft = springs()
    r = laser_excitation(light(), dft, PULSE, restart=tmp_path, **given)
    assert dft.grounds == 0 and len(dft.runs[0].steps) == len(whole.times) - 60
    for name in ("energies", "current", "positions", "velocities"):
        a, b = getattr(r, name), getattr(whole, name)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * np.abs(b).max())
    # from other velocities it is another run
    with pytest.raises(InvalidParameter, match="another system, calculator or"):
        laser_excitation(light(np.ones((2, 3))), dft, PULSE, restart=tmp_path, **given)


# ---- the operations of a crystal in a field


def crystal(structure, a, vectors=None):
    """The operations of a crystal, of the primitive cell of rows vectors."""
    if vectors is not None:
        return symmetries.operations(a * np.array(vectors), np.zeros((1, 3)), [0])
    s = build_crystal(structure, a, elements="Al")
    return symmetries.operations(
        s.box.matrix, s.box.to_fractional(s["positions"]), [0] * len(s)
    )


FCC = [[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
BCC = [[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]]
SIMPLE = np.eye(3)


@pytest.mark.parametrize("vectors", [FCC, BCC, SIMPLE])
def test_the_operations_that_keep_a_field(vectors):
    group = crystal(None, 4.0, vectors)
    assert len(group) == 48
    counts = [
        ([[0, 0, 1.0]], 8),
        ([[1.0, 1, 1]], 6),
        ([[1.0, 1, 0]], 4),
        ([[0.3, 0.2, 0.7]], 1),
        ([[1.0, 0, 0], [0, 1.0, 0]], 2),  # circular light: the mirror of its plane
        (np.zeros((1, 3)), 48),
    ]
    for directions, count in counts:
        kept = symmetries.keeping(group, directions)
        assert len(kept) == count
        turned = np.einsum("kij,mj->kmi", kept.cartesian, np.array(directions))
        np.testing.assert_allclose(turned, [directions] * count, atol=1e-9)


def mesh(counts, offset):
    n = np.stack(np.meshgrid(*(np.arange(c) for c in counts), indexing="ij"), -1)
    return (n.reshape(-1, 3) + offset) / counts


@pytest.mark.parametrize(
    ("group", "counts", "offset"),
    [
        (crystal(None, 4.0, BCC), (4, 4, 4), (0.5, 0.5, 0.5)),
        (crystal(None, 4.0, SIMPLE), (3, 3, 3), (0.5, 0.5, 0.5)),
        (crystal(None, 4.0, SIMPLE), (4, 4, 2), (0.5, 0.5, 0.5)),
        # an odd or a hexagonal mesh loses operations by a step in the plane
        (crystal("hcp", 3.0), (4, 4, 3), (0.0, 0.0, 0.5)),
        (crystal("hcp", 3.0), (3, 3, 1), (0.0, 0.0, 0.5)),
    ],
)
def test_half_a_step_keeps_the_symmetry(group, counts, offset):
    assert symmetries.half_step(group, counts) == offset
    centred, shifted = (symmetries.on_mesh(group, counts, o) for o in ((0, 0, 0), offset))  # fmt: skip
    assert len(shifted) == len(centred)
    for part, o in ((centred, (0, 0, 0)), (shifted, offset)):
        k = mesh(counts, o)
        held = {tuple(x) for x in np.round((k % 1.0) * 1e6).astype(int) % 1000000}
        for r in part.k_rotations():
            turned = np.round((k @ r % 1.0) * 1e6).astype(int) % 1000000
            assert {tuple(x) for x in turned} == held
    # the weights of the irreducible ones are those of whole stars
    _, weights = symmetries.irreducible(
        mesh(counts, offset), shifted.k_rotations(), False
    )
    assert weights.sum() == pytest.approx(1)


def test_half_a_step_in_the_face_centred_cell():
    """No shifted mesh has all the operations: it keeps a three-fold axis."""
    group = crystal(None, 4.0, FCC)
    for counts in ((4, 4, 4), (3, 3, 3)):
        offset = symmetries.half_step(group, counts)
        assert offset == (0.5, 0.5, 0.5)
        assert len(symmetries.on_mesh(group, counts, (0, 0, 0))) == 48
        kept = symmetries.on_mesh(group, counts, offset)
        assert len(kept) == 12
        # those that keep [111]
        turned = kept.cartesian @ np.ones(3)
        np.testing.assert_allclose(np.abs(turned), 1.0, atol=1e-9)
        np.testing.assert_allclose(np.abs(turned.sum(axis=1)), 3.0, atol=1e-9)


def test_a_mesh_with_its_images():
    group = symmetries.keeping(crystal(None, 4.0, FCC), [[0, 0, 1.0]])
    shifted = mesh((4, 4, 4), (0.5, 0.5, 0.5))
    k, weights = symmetries.completed(shifted, group.k_rotations())
    # four of the eight halves of a step: those of the points L
    assert len(k) == 4 * 64 and weights.sum() == pytest.approx(1)
    np.testing.assert_allclose((k[:64] - shifted + 0.5) % 1.0, 0.5, atol=1e-9)
    held = {tuple(x) for x in np.round((k % 1.0) * 1e6).astype(int) % 1000000}
    for r in group.k_rotations():
        turned = np.round((k @ r % 1.0) * 1e6).astype(int) % 1000000
        assert {tuple(x) for x in turned} == held
    # no more irreducible ones than those of the mesh without its images
    owner = symmetries.stars(k, group.k_rotations(), False)
    assert owner.max() < 64
    # a mesh of the group is itself
    k, weights = symmetries.completed(mesh((4, 4, 4), 0.0), group.k_rotations())
    assert len(k) == 64
    np.testing.assert_allclose(weights, 1 / 64)


def test_a_mesh_without_the_symmetry_of_the_crystal():
    group = crystal(None, 4.0, SIMPLE)
    assert len(symmetries.on_mesh(group, (4, 4, 2), (0, 0, 0))) == 16
    assert len(symmetries.on_mesh(group, (4, 4, 4), (0.5, 0, 0))) == 16
    lone = symmetries.on_mesh(crystal(None, 4.0, FCC), (4, 3, 2), (0.0, 0.0, 0.0))
    assert len(lone) == 2  # the inversion stays
