# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electronic stopping power without the DFT: a projectile whose friction
and lattice force are known in closed form in place of the electrons. The
average takes the friction out of the oscillation; energies and speeds; the
number and the length of the steps; the log; runs stopped and gone on; the table in
ElectronicStopping; the paths that come back; what is refused. With the
electrons in tests/dft/test_stopping.py."""

import math
import warnings

import numpy as np
import pytest

from mdapy import System, units
from mdapy.build import build_crystal
from mdapy.calculators._dft.calculator import BOHR, DFT, HARTREE
from mdapy.elements import atomic_masses
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties import _stopping
from mdapy.properties.electronic import StoppingPower, electronic_stopping
from mdapy.simulation.controls import ElectronicStopping

A = 4.05
FRICTION = 12.0  # eV/Å per atomic unit of velocity
WAVE = 3.0  # eV/Å, the amplitude of the force of the lattice
AU = units.PLANCK / (2 * math.pi) / HARTREE  # ps


class Run:
    """What _stopping takes of a Propagation: the force -(c v + A sin(4 pi x / a))
    on the last atom along its path x, and the energy of its work."""

    rows = 2

    def __init__(self, velocities, broken=None):
        self.velocity = np.linalg.norm(velocities, axis=1).max()
        self.atom = int(np.argmax(np.linalg.norm(velocities, axis=1)))
        self.line = velocities[self.atom] / self.velocity
        self.count, self.time, self.steps = len(velocities), 0.0, []
        self.broken = broken

    def advance(self, dt, corrections):
        self.time += dt
        self.steps.append((dt, corrections))

    def measure(self):
        if self.broken and len(self.steps) >= self.broken:
            raise RuntimeError("the bands lost their norm")
        x = self.velocity * self.time * BOHR
        k = 4 * math.pi / A
        force = FRICTION * self.velocity + WAVE * math.sin(k * x)
        gain = FRICTION * self.velocity * x + WAVE * (1 - math.cos(k * x)) / k
        forces = np.zeros((self.count, 3))
        forces[self.atom] = -force * self.line * BOHR / HARTREE
        return {"energy": -7.0 + gain / HARTREE, "forces": forces, "norm_error": 1e-11}

    def bands(self, row):
        return np.full((2, 3), row + 1j * self.time)

    @property
    def history(self):
        return np.full((3, 5), self.time), self.steps[-1][0]

    def restore(self, time, step, history):
        assert (history == time).all()
        self.time = time


class Friction(DFT):
    """The calculator with a Run for its electrons."""

    def __init__(self, broken=None):
        self.grounds, self.runs, self.broken, self.comm = 0, [], broken, None

    def _real_time(self, system):
        return {
            "kinds": [0] * len(system),
            "mesh": (1, 1, 1),
            "options": {"functional": "lda_pw"},
            "key": f"{np.round(system['positions'], 6).tolist()}",
        }

    def _real_time_ground(self, taken, on_step=None):
        self.grounds += 1
        on_step(1, -190.0, 1e-3)
        return {"grid": np.array([4, 4, 4]), "bands_0": np.zeros((2, 3), complex)}

    def _propagation(self, taken, ground, velocities):
        self.runs.append(Run(velocities, self.broken))
        self.runs[-1].bands_given = ground["bands_0"]
        return self.runs[-1]


@pytest.fixture
def system():
    crystal = build_crystal("fcc", A, elements="Al", repeat=(5, 2, 2))
    x = np.vstack([crystal["positions"], [[A / 4, A / 4, A / 4]]])
    return System(x, crystal.box, elements=["Al"] * len(crystal) + ["H"])


MASS = atomic_masses(["H"])[0] * units.AMU_A2_PER_PS2_TO_EV


def energy_of(v):
    """The energy in eV of hydrogen at v atomic units."""
    return 0.5 * MASS * (v * BOHR / AU) ** 2


ENERGIES = [energy_of(0.2), energy_of(1.0)]


def test_the_friction_out_of_the_oscillation(system):
    dft = Friction()
    s = electronic_stopping(system, dft, ENERGIES, (2, 0, 0), distance=20.0, skip=4.0)
    assert isinstance(s, StoppingPower)
    assert s.projectile == "H" and dft.grounds == 1
    np.testing.assert_allclose(s.direction, [1, 0, 0])
    np.testing.assert_allclose(s.velocities, np.array([0.2, 1.0]) * BOHR / AU)
    exact = FRICTION * np.array([0.2, 1.0])
    # eight oscillations in 16 Å: what a window of sin^2 leaves of them
    np.testing.assert_allclose(s.stopping, exact, atol=0.02 * WAVE)
    np.testing.assert_allclose(s.force_stopping, exact, atol=0.02 * WAVE)
    # a straight mean keeps more
    x, f = s.paths[0], s.forces[0]
    assert abs(f[x > 4.0].mean() - exact[0]) < WAVE
    # the largest steps: 0.05 Å, and 5e-6 ps below 100 Å/ps
    np.testing.assert_allclose([p[1] for p in s.paths], [0.02188, 0.05], rtol=1e-2)
    for run, v in zip(dft.runs, (0.2, 1.0)):
        dt, corrections = run.steps[0]
        assert corrections == 0
        assert len(run.steps) * dt * v * BOHR == pytest.approx(20.0)
        assert dt * AU <= 5e-6 * (1 + 1e-12)
    for x, gain in zip(s.paths, s.gains):
        assert x[0] == gain[0] == 0 and x[-1] == pytest.approx(20.0)
    with pytest.raises(ValueError):
        s.gains[0][0] = 1.0


def test_other_parts_of_the_path(system):
    s = electronic_stopping(system, Friction(), ENERGIES, (1, 0, 0), distance=20.0)
    # whole or not, the periods of the oscillation in the window
    for skip, distance in ((0.0, None), (2.0, 19.0), (3.3, 17.1)):
        t = s.averaged(skip, distance)
        assert t.skip == skip and t.paths is s.paths
        np.testing.assert_allclose(t.stopping, FRICTION * np.array([0.2, 1.0]), atol=0.03 * WAVE)  # fmt: skip
        np.testing.assert_allclose(t.force_stopping, t.stopping, atol=0.01 * WAVE)
    for skip, distance in ((20.0, None), (-1.0, None), (2.0, 21.0), (5.0, 4.0)):
        with pytest.raises(InvalidParameter, match="is not within the path"):
            s.averaged(skip, distance)
    with pytest.raises(InvalidParameter, match="fewer than 8 steps"):
        s.averaged(1.0, 1.05)


def test_the_table_is_that_of_the_control(system):
    s = electronic_stopping(system, Friction(), ENERGIES, (1, 0, 0))
    control = ElectronicStopping({"H": s.table()})
    np.testing.assert_allclose(control.energies, ENERGIES)
    np.testing.assert_allclose(control.stopping["H"], s.stopping)
    below = StoppingPower(
        **{**s.__dict__, "stopping": np.array([-1e-3, 2.0])}
    ).table()[1]  # fmt: skip
    np.testing.assert_array_equal(below, [0.0, 2.0])


def test_the_projectile_and_its_mass(system):
    # any atom, and the mass of the column
    first = system.with_columns(mass=np.full(len(system), 30.0))
    dft = Friction()
    s = electronic_stopping(first, dft, 5000.0, (0, 1, 1), projectile=3, distance=4.0,
                            skip=1.0)  # fmt: skip
    assert s.projectile == "Al" and dft.runs[0].atom == 3
    assert s.energies.shape == (1,)
    speed = math.sqrt(2 * 5000.0 / (30.0 * units.AMU_A2_PER_PS2_TO_EV))
    assert s.velocities[0] == pytest.approx(speed)
    np.testing.assert_allclose(dft.runs[0].line, [0, 0.5**0.5, 0.5**0.5])


def test_the_log_is_a_table(system, tmp_path):
    path = tmp_path / "stopping.log"
    s = electronic_stopping(system, Friction(), ENERGIES, (1, 0, 0), log=path)
    rows = np.loadtxt(path)
    assert len(rows) == sum(len(p) - 1 for p in s.paths)
    last = rows[-1]
    assert last[3] == pytest.approx(s.paths[1][-1])
    assert last[4] == pytest.approx(s.gains[1][-1], abs=1e-5)
    assert last[5] == pytest.approx(last[4], rel=1e-3)  # the work
    assert last[6] == pytest.approx(s.forces[1][-1], abs=1e-5)
    text = path.read_text(encoding="utf-8")
    assert "electronic stopping" in text and "1.0000 atomic units" in text
    assert "ground state: step" in text and "  1 -190.00000000 1.00e-03" in text
    assert f"stopping {s.stopping[1]:.5f} eV/Å from the energy" in text


def test_a_run_that_stopped_goes_on(system, tmp_path, monkeypatch):
    whole = electronic_stopping(system, Friction(), ENERGIES, (1, 0, 0))
    folder, log = tmp_path / "a" / "restart", tmp_path / "log"
    options = {"restart": folder, "log": log}
    monkeypatch.setattr(_stopping, "_SAVE", -1.0)  # every step
    broken = Friction(broken=30)
    with pytest.raises(CalculationFailed, match="the bands lost their norm"):
        electronic_stopping(system, broken, ENERGIES, (1, 0, 0), **options)
    assert not list(folder.glob("*.part"))
    dft = Friction()
    s = electronic_stopping(system, dft, ENERGIES, (1, 0, 0), **options)
    assert dft.grounds == 0  # from the folder
    assert len(dft.runs[0].steps) == len(whole.paths[0]) - 30
    assert dft.runs[0].bands_given[0, 0].imag > 0  # those of the run
    for a, b in zip(s.gains + s.forces, whole.gains + whole.forces):
        np.testing.assert_allclose(a, b, atol=1e-9)
    text = log.read_text()
    assert text.count("electronic stopping") == 2  # added to
    assert "goes on after step 29" in text
    # all of it done
    again = Friction()
    t = electronic_stopping(system, again, ENERGIES, (1, 0, 0), **options)
    assert not again.runs
    np.testing.assert_array_equal(t.stopping, s.stopping)
    assert log.read_text().count("done before") == 2
    # another path, another crystal
    with pytest.raises(InvalidParameter, match="belongs to a run of another system"):
        electronic_stopping(system, again, ENERGIES, (0, 1, 0), distance=8.0, **options)
    moved = System(system["positions"] + 0.1, system.box,
                   elements=system.table["element"].to_list())  # fmt: skip
    with pytest.raises(InvalidParameter, match=r"ground\.npz belongs to a run"):
        electronic_stopping(moved, again, ENERGIES, (1, 0, 0), **options)
    (folder / "ground.npz").write_bytes(b"nothing")
    with pytest.raises(InvalidParameter, match="is not a file of a stopping"):
        electronic_stopping(system, again, ENERGIES, (1, 0, 0), **options)


def test_a_path_that_comes_back(system):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 5 cells of 4.05 Å along x
        electronic_stopping(system, Friction(), ENERGIES, (1, 0, 0), distance=20.0)
    with pytest.warns(UserWarning, match=r"after 8\.1 Å the path comes back"):
        electronic_stopping(system, Friction(), ENERGIES, (0, 1, 0), distance=12.0)
    cell = np.diag([10.0, 8.0, 8.0])
    line = np.array([1.0, 0.5, 0.0]) / math.sqrt(1.25)
    assert _stopping._returns(cell, np.array([1.0, 0, 0]), 9.0) == math.inf
    # (20, 8) Å passes 1.8 Å beside the line, (30, 16) Å 0.9 Å
    found = _stopping._returns(cell, line, 100.0)
    assert found == pytest.approx(np.array([30.0, 16.0, 0.0]) @ line)


def test_energies_that_are_not_numbers(system):
    class Lost(Run):
        def measure(self):
            return {**super().measure(), "energy": math.nan}

    class Calculator(Friction):
        def _propagation(self, taken, ground, velocities):
            return Lost(velocities)

    with pytest.raises(CalculationFailed, match="is not a number"):
        electronic_stopping(system, Calculator(), ENERGIES, (1, 0, 0))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dft": None}, "needs the calculator DFT"),
        ({"energies": []}, "energies must be positive"),
        ({"energies": [2.0, 1.0]}, "energies must be positive and ascending"),
        ({"energies": [0.0, 1.0]}, "energies must be positive"),
        ({"direction": (0, 0, 0)}, "direction must be a vector"),
        ({"direction": (1, 0)}, "direction must be a vector"),
        ({"projectile": 81}, "projectile must be the index of an atom of the 81"),
        ({"projectile": 1.0}, "projectile must be the index"),
        ({"projectile": True}, "projectile must be the index"),
        ({"distance": 0.0}, "distance must be positive"),
        ({"step": -0.1}, "step must be positive"),
        ({"timestep": math.nan}, "timestep must be positive"),
        ({"skip": 20.0}, "skip must be from 0"),
        ({"skip": -1.0}, "skip must be from 0"),
        ({"corrections": -1}, "corrections must be an integer of at least 0"),
        ({"corrections": 1.5}, "corrections must be an integer"),
        ({"corrections": True}, "corrections must be an integer"),
    ],
)
def test_what_is_refused(system, change, message):
    given = {"dft": Friction(), "energies": ENERGIES, "direction": (1, 0, 0), **change}
    with pytest.raises(InvalidParameter, match=message):
        electronic_stopping(system, **given)
