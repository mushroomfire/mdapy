# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Electrons in a laser pulse: the pulse as a uniform vector potential, and the
energy that a crystal takes from it while its electrons follow the
time-dependent equations of Kohn and Sham. The electrons are on the GPU
(src/dft/propagation); the pulses, the runs, their log and their files are
here."""

import contextlib
import hashlib
import json
import math
import os
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.calculators._base import Calculator
from mdapy.calculators._dft.calculator import BOHR, DFT, HARTREE
from mdapy.core._together import together
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties import _stopping
from mdapy.properties._optics import _NEEDS_DAMPING
from mdapy.properties._phonons import _masses
from mdapy.properties._stopping import _TIME, _ground, _positive

# m/s, and F/m (CODATA 2022)
_LIGHT = 299792458.0
_VACUUM = 8.8541878188e-12
# c eps0 / 2 in W/cm^2 of a peak field in V/Å
_INTENSITY = 0.5 * _LIGHT * _VACUUM * 1e20 * 1e-4
# the photon energy in eV of a wavelength in nm, times it
_NANOMETRE = units.PLANCK_SI * _LIGHT / units.ELEMENTARY_CHARGE * 1e9
# a field in V/Å and a vector potential in V ps/Å to atomic units
_FIELD = BOHR / HARTREE
_POTENTIAL = _FIELD / _TIME
# an electric current density in atomic units to A/m^2
_CURRENT = units.ELEMENTARY_CHARGE / (_TIME * 1e-12) / (BOHR * 1e-10) ** 2
# the mass of an atom in atomic units, of one in u
_MASS = units.AMU_A2_PER_PS2_TO_EV / HARTREE * (BOHR / _TIME) ** 2
# the power of the cosine of each envelope, and the full width of its intensity
# at half maximum in units of the length of the pulse, 2 arccos(2^(-1 / 2n)) / pi
_ENVELOPES = {"cos2": 2, "cos4": 4}
# the work of the field and the gain of the energy may differ by this part of
# the largest gain of the run
_BALANCE = 0.01
# the vector potential of a kick in atomic units, whose square is the error of
# the response; the length of its run in units of 1 / sigma
_KICK = 5e-4
_LONG = 4.5

_COLUMNS = (
    ("step", "{:d}", 8),
    ("time", "{:.5f}", 11),
    *((f"field_{x}", "{:.5f}", 11) for x in "xyz"),
    *((f"current_{x}", "{:.4e}", 13) for x in "xyz"),
    ("gain", "{:.6f}", 14),
    ("work", "{:.6f}", 14),
    ("excited", "{:.6f}", 11),
    ("norm_error", "{:.1e}", 12),
)
_MOVING = (("kinetic", "{:.6f}", 12),)


def _spline(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The slopes (T, 3) at the knots x (T,) of the cubic spline through y (T,
    3) that is flat at both ends."""
    h = np.diff(x)
    rise = np.diff(y, axis=0) / h[:, None]
    n = len(x)
    slopes = np.zeros_like(y)
    # h_i s_i-1 + 2 (h_i-1 + h_i) s_i + h_i-1 s_i+1 = 3 (h_i r_i-1 + h_i-1 r_i)
    upper, right = np.zeros(n), np.zeros_like(y)
    for i in range(1, n - 1):
        pivot = 2.0 * (h[i - 1] + h[i]) - h[i] * upper[i - 1]
        upper[i] = h[i - 1] / pivot
        right[i] = (
            3.0 * (h[i] * rise[i - 1] + h[i - 1] * rise[i]) - h[i] * right[i - 1]
        ) / pivot
    for i in range(n - 2, 0, -1):
        slopes[i] = right[i] - upper[i] * slopes[i + 1]
    return slopes


class LaserPulse:
    """A laser pulse as the uniform field inside a crystal.

    Give the photon energy or the wavelength, and the peak field or the peak
    intensity. The field and the intensity are those inside the crystal, not
    those of the light that comes in.

    Parameters
    ----------
    photon_energy : float64, optional
        In eV.
    wavelength : float64, optional
        In vacuum, in nm, in place of the photon energy.
    field : float64, optional
        The peak electric field in V/Å; that of linear light, any other
        polarization has the same mean intensity.
    intensity : float64, optional
        The peak intensity in W/cm², in place of the field.
    duration : float64
        The whole length of the pulse in ps, after which the field is zero.
    polarization : array_like of float64 or complex128
        (3,) the direction of the field, of any length; complex for circular
        or elliptic light, as ``(1, 1j, 0)``.
    envelope : {"cos4", "cos2"}, optional
        The envelope of the vector potential, a power of a cosine. Default
        ``"cos4"``.
    phase : float64, optional
        The phase of the field at the middle of the pulse in radians, 0 for a
        field at its peak there. Default 0.

    Attributes
    ----------
    photon_energy : float64 or None
        In eV; None for a pulse of ``from_vector_potential``.
    field : float64
        The peak electric field in V/Å.
    intensity : float64 or None
        The peak intensity in W/cm²; None for a pulse of
        ``from_vector_potential``.
    duration : float64
        The whole length in ps.
    fwhm : float64 or None
        The full width at half maximum of the intensity in ps; None for a
        pulse of ``from_vector_potential``.
    polarization : numpy.ndarray or None
        (3,) complex128 of length 1; None for a pulse of
        ``from_vector_potential``.
    envelope : str or None
        ``"cos4"`` or ``"cos2"``; None for a pulse of
        ``from_vector_potential``.
    phase : float64 or None
        In radians; None for a pulse of ``from_vector_potential``.

    Raises
    ------
    InvalidParameter
        For none or both of two parameters of which one is needed, or values
        that are not as above.
    """

    def __init__(
        self,
        photon_energy: float | None = None,
        *,
        wavelength: float | None = None,
        field: float | None = None,
        intensity: float | None = None,
        duration: float,
        polarization: ArrayLike,
        envelope: str = "cos4",
        phase: float = 0.0,
    ):
        if (photon_energy is None) == (wavelength is None):
            raise InvalidParameter("give photon_energy or wavelength, one of them")
        if (field is None) == (intensity is None):
            raise InvalidParameter("give field or intensity, one of them")
        if photon_energy is None:
            photon_energy = _NANOMETRE / _positive(wavelength, "wavelength")
        if field is None:
            field = math.sqrt(_positive(intensity, "intensity") / _INTENSITY)
        p = np.array(polarization, dtype=complex)
        if p.shape != (3,) or not np.isfinite(p).all() or not p.any():
            raise InvalidParameter(
                f"polarization must be a vector that is not zero, not {polarization!r}"
            )
        if envelope not in _ENVELOPES:
            raise InvalidParameter(
                f"envelope must be 'cos4' or 'cos2', not {envelope!r}"
            )
        if np.ndim(phase) or not np.isfinite(phase):
            raise InvalidParameter(f"phase must be a number, not {phase!r}")
        self.photon_energy = _positive(photon_energy, "photon_energy")
        self.field = _positive(field, "field")
        self.intensity = _INTENSITY * self.field**2
        self.duration = _positive(duration, "duration")
        self.polarization = p / np.linalg.norm(p)
        self.polarization.flags.writeable = False
        self.envelope = envelope
        self.phase = float(phase)
        power = _ENVELOPES[envelope]
        self.fwhm = self.duration * 2.0 * math.acos(0.5 ** (0.5 / power)) / math.pi
        self.__knots = None

    @classmethod
    def from_vector_potential(cls, times: ArrayLike, values: ArrayLike) -> "LaserPulse":
        """A pulse of any form from its vector potential A, whose field is
        E = -dA/dt.

        Parameters
        ----------
        times : array_like of float64
            (T,) ascending times in ps, from 0 or later.
        values : array_like of float64
            (T, 3) the vector potential in V ps/Å, zero at the first time. It
            is interpolated by a cubic spline that is flat at both ends, and
            stays at its last value afterwards.

        Returns
        -------
        LaserPulse
            The pulse, which ends at the last time.

        Warns
        -----
        UserWarning
            If the last value is not zero: a current then stays, and the
            energy holds the motion of all the electrons.

        Raises
        ------
        InvalidParameter
            For arrays that are not as above.
        """
        x = np.array(times, dtype=float)
        y = np.array(values, dtype=float)
        if x.ndim != 1 or len(x) < 3 or y.shape != (len(x), 3):
            raise InvalidParameter(
                "times (T,) of 3 or more and values (T, 3), not of shapes "
                f"{x.shape} and {y.shape}"
            )
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise InvalidParameter("times and values must be numbers")
        if x[0] < 0 or not (np.diff(x) > 0).all():
            raise InvalidParameter("times must be ascending, from 0 or later")
        largest = np.abs(y).max()
        if largest == 0.0 or np.abs(y[0]).max() > 1e-9 * largest:
            raise InvalidParameter(
                "the vector potential must start at zero and not stay there"
            )
        y[0] = 0.0
        if np.abs(y[-1]).max() > 1e-6 * largest:
            warnings.warn(
                "the vector potential does not end at zero: the field leaves a current "
                "of all the electrons behind, which the energy holds",
                stacklevel=2,
            )
        pulse = cls.__new__(cls)
        pulse.photon_energy = pulse.intensity = pulse.fwhm = None
        pulse.polarization = pulse.envelope = pulse.phase = None
        pulse.duration = float(x[-1])
        pulse.__knots = (x, y, _spline(x, y))
        pulse.field = float(
            np.linalg.norm(pulse.electric_field(pulse.__samples()), axis=1).max()
        )
        return pulse

    def __repr__(self) -> str:
        if self.__knots is not None:
            return (
                f"LaserPulse.from_vector_potential({len(self.__knots[0])} times to "
                f"{self.duration:g} ps, field up to {self.field:g} V/Å)"
            )
        return (
            f"LaserPulse({self.photon_energy:g} eV, {self.field:g} V/Å = "
            f"{self.intensity:.3g} W/cm², {self.duration:g} ps, fwhm {self.fwhm:.3g} ps, "
            f"{self.envelope})"
        )

    def __samples(self) -> np.ndarray:
        """Times that resolve the pulse, from 0 to its end."""
        if self.__knots is None:
            cycles = self.duration * self.photon_energy / units.PLANCK
            return np.linspace(0.0, self.duration, 64 * math.ceil(cycles + 8) + 1)
        x = self.__knots[0]
        inner = x[:-1, None] + np.diff(x)[:, None] * np.arange(16) / 16
        return np.append(inner.ravel(), x[-1])

    def __piece(self, t: np.ndarray) -> tuple[np.ndarray, ...]:
        """Of times within the knots: the length of the interval, the place in
        it from 0 to 1, the values and the slopes at its two ends."""
        x, y, s = self.__knots
        i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
        h = x[i + 1] - x[i]
        return h[:, None], ((t - x[i]) / h)[:, None], y[i], y[i + 1], s[i], s[i + 1]

    def vector_potential(self, times: ArrayLike) -> np.ndarray:
        """The vector potential, with E = -dA/dt.

        Parameters
        ----------
        times : float64 or array_like of float64
            (T,) in ps; the pulse starts at 0.

        Returns
        -------
        numpy.ndarray
            (T, 3) float64 in V ps/Å, (3,) for one time.
        """
        t = np.atleast_1d(np.asarray(times, dtype=float))
        out = np.zeros((len(t), 3))
        if self.__knots is not None:
            x, y, _ = self.__knots
            on = (t > x[0]) & (t < x[-1])
            out[t >= x[-1]] = y[-1]
            h, u, a, b, sa, sb = self.__piece(t[on])
            out[on] = (
                a + u * u * (3 - 2 * u) * (b - a)
                + h * u * (1 - u) * ((1 - u) * sa - u * sb)
            )  # fmt: skip
        else:
            on = (t > 0) & (t < self.duration)
            x = t[on] - 0.5 * self.duration
            omega = 2.0 * math.pi * self.photon_energy / units.PLANCK
            envelope = np.cos(math.pi * x / self.duration) ** _ENVELOPES[self.envelope]
            wave = 1j * np.exp(-1j * (omega * x + self.phase))
            wave = (envelope * wave)[:, None] * self.polarization
            out[on] = -self.field / omega * wave.real
        return out if np.ndim(times) else out[0]

    def electric_field(self, times: ArrayLike) -> np.ndarray:
        """The electric field inside the crystal.

        Parameters
        ----------
        times : float64 or array_like of float64
            (T,) in ps; the pulse starts at 0.

        Returns
        -------
        numpy.ndarray
            (T, 3) float64 in V/Å, (3,) for one time.
        """
        t = np.atleast_1d(np.asarray(times, dtype=float))
        out = np.zeros((len(t), 3))
        if self.__knots is not None:
            x = self.__knots[0]
            on = (t > x[0]) & (t < x[-1])
            h, u, a, b, sa, sb = self.__piece(t[on])
            out[on] = -(
                6 * u * (1 - u) * (b - a) / h
                + (1 - u) * (1 - 3 * u) * sa + u * (3 * u - 2) * sb
            )  # fmt: skip
        else:
            on = (t > 0) & (t < self.duration)
            x = t[on] - 0.5 * self.duration
            omega = 2.0 * math.pi * self.photon_energy / units.PLANCK
            power = _ENVELOPES[self.envelope]
            angle = math.pi * x / self.duration
            envelope = np.cos(angle) ** power
            slope = (
                -power * math.pi / self.duration
                * np.cos(angle) ** (power - 1) * np.sin(angle)
            )  # fmt: skip
            wave = np.exp(-1j * (omega * x + self.phase))
            out[on] = (
                self.field
                * (
                    ((envelope + 1j * slope / omega) * wave)[:, None]
                    * self.polarization
                ).real
            )
        return out if np.ndim(times) else out[0]

    def spectrum(self, energies: ArrayLike) -> np.ndarray:
        """The energy of the pulse at each photon energy.

        Parameters
        ----------
        energies : array_like of float64
            (E,) photon energies in eV.

        Returns
        -------
        numpy.ndarray
            (E,) float64 the energy that light of this field in vacuum carries
            per area and photon energy, J/m²/eV; its integral over the photon
            energies above 0 is the fluence.
        """
        t = self.__samples()
        weights = np.zeros(len(t))
        weights[1:] += 0.5 * np.diff(t)
        weights[:-1] += 0.5 * np.diff(t)
        weighted = weights[:, None] * self.electric_field(t)
        out = []
        for energy in np.atleast_1d(np.asarray(energies, dtype=float)):
            wave = np.exp(2j * math.pi * energy / units.PLANCK * t)
            out.append((np.abs(wave @ weighted) ** 2).sum())
        # c eps0 |E(w)|^2 / (pi hbar), E(w) in V/Å ps
        factor = _LIGHT * _VACUUM * 1e20 * 1e-12
        return factor * np.array(out) / (0.5 * units.PLANCK)

    def _largest(self) -> float:
        """No less than the largest vector potential, V ps/Å."""
        if self.__knots is None:
            return self.field * units.PLANCK / (2.0 * math.pi * self.photon_energy)
        a = np.linalg.norm(self.vector_potential(self.__samples()), axis=1)
        return 1.01 * float(a.max())

    def _directions(self) -> np.ndarray:
        """(M, 3) vectors that the vector potential is a sum of at all times."""
        if self.__knots is None:
            return np.array([self.polarization.real, self.polarization.imag])
        return self.vector_potential(self.__samples())

    def _parts(self) -> list:
        """What tells it from another pulse, for a file."""
        if self.__knots is None:
            p = self.polarization
            return [self.photon_energy, self.field, self.duration, p.real.tolist(),
                    p.imag.tolist(), self.envelope, self.phase]  # fmt: skip
        return [self.__knots[0].tolist(), self.__knots[1].tolist()]


@dataclass(frozen=True)
class LaserExcitation(Result):
    """What a crystal took from a laser pulse.

    Attributes
    ----------
    pulse : LaserPulse
        The pulse.
    times : numpy.ndarray
        (T,) float64 the times of the steps in ps, from 0.
    field : numpy.ndarray
        (T, 3) float64 the electric field in V/Å.
    current : numpy.ndarray
        (T, 3) float64 the density of the electric current in A/m², that of
        atoms that move included.
    energies : numpy.ndarray
        (T,) float64 the energy in eV per cell gained since the start, that
        of the motion of the atoms included.
    work : numpy.ndarray
        (T,) float64 the work of the field on the current in eV per cell,
        which is the energy gained up to the error of the time step.
    excited_electrons : numpy.ndarray
        (T,) float64 the electrons per cell that left the bands they started
        in; NaN during the pulse, after one that leaves a vector potential,
        and with atoms that move.
    absorbed_energy : float64
        The energy gained in eV per atom, the mean of the times after the
        pulse.
    absorbed_density : float64
        The same in J/m³.
    positions : numpy.ndarray or None
        (T, N, 3) float64 the positions of atoms that move in Å, not folded
        back into the cell; None for atoms at rest.
    velocities : numpy.ndarray or None
        (T, N, 3) float64 their velocities in Å/ps; None for atoms at rest.
    """

    pulse: LaserPulse
    times: np.ndarray
    field: np.ndarray
    current: np.ndarray
    energies: np.ndarray
    work: np.ndarray
    excited_electrons: np.ndarray
    absorbed_energy: float
    absorbed_density: float
    positions: np.ndarray | None = None
    velocities: np.ndarray | None = None


_UNITS = (
    "units: time fs, field V/Å, current A/m², gain and work eV per cell, excited "
    "electrons per cell"
)


def _crystal(taken: dict) -> Iterator[str]:
    """The line of the log on what runs."""
    group = taken["symmetry"]
    shifted = [name for name, o in zip("abc", taken["offset"]) if o]
    yield (
        f"{len(taken['kinds'])} atoms, k-points {' x '.join(map(str, taken['mesh']))}"
        + (f" shifted by half a step along {', '.join(shifted)}" if shifted else "")
        + (f", {len(taken['points'][1])} of them computed" if taken["points"] else "")
        + f", {1 if group is None else len(group)} operations keep the field, "
        f"functional {taken['options']['functional']}"
    )


class _Atoms:
    """Atoms that move in the forces of the electrons, of each other and of the
    field, by the leapfrog; atomic units. The projectors of an atom move with
    it, so that the energy E of the electrons depends on its velocity: the
    momentum that the forces change is p = M v - dE/dv, and what stays is
    E + sum M v^2 / 2 - sum v . dE/dv."""

    def __init__(self, taken: dict, system: System):
        self.cell = taken["cell"]
        self.masses = _masses(system)[:, None] * _MASS
        self.charges = np.array([taken["pseudos"][s].valence for s in taken["kinds"]])
        self.positions = taken["positions"] @ self.cell
        self.velocities = np.zeros_like(self.positions)
        if "velocities" in system.table.columns:
            self.velocities = system["velocities"].astype(float) * _TIME / BOHR
        # p, the forces and dE/dv a step ago and now, None before the first
        self.__momenta = self.__forces = self.__motion = None
        self.__middle, self.__dt = self.velocities, 0.0  # of the step

    def __set(self, run: Any, velocities: np.ndarray) -> None:
        run.set_velocities(np.ascontiguousarray(velocities @ np.linalg.inv(self.cell)))

    def push(self, run: Any, dt: float) -> None:
        """The velocities of the step of dt from now to the electrons."""
        self.__dt = dt
        before, now = self.__motion
        # dE/dv at the middle of the step
        self.__momenta = self.__momenta + 0.5 * dt * self.__forces
        self.__middle = (self.__momenta + 1.5 * now - 0.5 * before) / self.masses
        self.__set(run, self.__middle)

    def arrive(self, run: Any, field: np.ndarray) -> tuple[dict, float, np.ndarray]:
        """What the electrons give at the end of the step, in the field then:
        their measure, what to add to their energy, and to dE/dA."""
        first = self.__momenta is None
        if first:
            guess = self.velocities
        else:
            self.positions = self.positions + self.__dt * self.__middle
            guess = self.__middle + 0.5 * self.__dt * self.__forces / self.masses
        # the energy and dE/dv change by less than their rounding between the
        # guess and the velocity, whose difference is of the third order
        self.__set(run, guess)
        now = run.measure(forces=True, momentum=True, motion=True)
        motion = np.asarray(now["motion"])
        self.__forces = np.asarray(now["forces"]) + self.charges[:, None] * field
        if first:
            self.__momenta = self.masses * guess - motion
            self.__motion = motion, motion
        else:
            self.__momenta = self.__momenta + 0.5 * self.__dt * self.__forces
            self.velocities = (self.__momenta + motion) / self.masses
            self.__motion = self.__motion[1], motion
        added = self.kinetic() - float((self.velocities * motion).sum())
        return now, added, -(self.charges @ self.velocities)

    def kinetic(self) -> float:
        """The kinetic energy."""
        return 0.5 * float((self.masses * self.velocities**2).sum())

    def state(self) -> np.ndarray:
        """What ``restore`` needs, (6, N, 3)."""
        return np.stack([self.positions, self.velocities, self.__momenta,
                         self.__forces, *self.__motion])  # fmt: skip

    def restore(self, state: np.ndarray) -> None:
        self.positions, self.velocities, self.__momenta, self.__forces = state[:4]
        self.__motion = state[4], state[5]


@dataclass(frozen=True)
class _Path:
    """The vector potential of a run in atomic units at its times (T,) in ps:
    here (T, 3), middle (T - 1, 3) of each step, field (T, 3) = -dA/dt, and
    still (T,), where it is that of the start."""

    times: np.ndarray
    here: np.ndarray
    middle: np.ndarray
    field: np.ndarray
    still: np.ndarray


def _measured(
    run: Any, rotation: np.ndarray, starts: list | None, atoms: _Atoms | None = None,
    field: np.ndarray | None = None,
) -> tuple:  # fmt: skip
    """The energy (hartree), the momentum dE/dA, the electrons that left the
    bands starts (NaN without) and the error of the norm now."""
    added, carried = 0.0, 0.0
    try:
        if atoms is None:
            now = run.measure(forces=False, momentum=True)
        else:
            now, added, carried = atoms.arrive(run, field)
    except RuntimeError as error:
        raise CalculationFailed(str(error)) from None
    energy = float(now["energy"]) + added
    momentum = rotation @ np.asarray(now["momentum"]) + carried
    if not (math.isfinite(energy) and np.isfinite(momentum).all()):
        raise CalculationFailed("the energy of the electrons is not a number")
    excited = math.nan if starts is None else float(run.excited(starts))
    return energy, momentum, excited, float(now["norm_error"])


def _evolve(
    dft: Any, taken: dict, path: _Path, corrections: int, restart: Any, log: Any,
    name: str, key: str, lines: list[str], atoms: _Atoms | None = None,
    interacting: bool = True, check: Any = None, summary: Any = None,
) -> tuple[np.ndarray, np.ndarray | None]:  # fmt: skip
    """The electrons of the ground state along a path of the vector potential:
    a row of each time, (T, 7), its energy (hartree), dE/dA, the work done
    (hartree), the electrons that left the bands of the start and the error of
    the norm; and of atoms that move the (T, 2, N, 3) positions and velocities.
    name: "pulse" or "kick", for the log and the file; interacting: False
    for the potential of the start throughout, without an energy. check: called
    with the ground state; summary: makes the last line of the log of the rows."""
    from mdapy.calculators._dft import scf
    from mdapy.simulation._log import _Log, _machine

    of = f"a laser {name}" if name == "pulse" else f"a {name}"
    steps, dt = len(path.times) - 1, float(path.times[1] - path.times[0])
    group = taken["symmetry"]
    rotation = np.eye(3) if group is None else group.cartesian.mean(axis=0)
    volume = abs(float(np.linalg.det(taken["cell"])))
    folder = file = None
    if restart is not None:
        folder = Path(restart)
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / f"{name}.npz"
    going_on = folder is not None and (folder / "ground.npz").exists()
    processes = _stopping._Processes(dft.comm)
    out = _Log(log if processes.first else None, append=going_on)
    moved = [] if atoms is None else [np.stack([atoms.positions, atoms.velocities])]
    with together(dft.comm), contextlib.closing(out):
        if out.on:
            out.title(of[2:])
            out.comment(f"machine: {_machine()}", *lines)
        held = processes.read(file, key, of)
        rows = [] if held is None else held["rows"].tolist()
        if held is not None and atoms is not None:
            moved = list(held["moved"])
        if len(rows) <= steps:
            ground = _ground(dft, taken, folder, out, processes, of)
            if check is not None:
                check(ground)
            still = np.zeros((len(taken["kinds"]), 3))
            largest = float(np.linalg.norm(np.concatenate([path.here, path.middle]), axis=1).max())  # fmt: skip
            bands = {} if held is None else {k: v for k, v in held.items() if k.startswith("bands_")}  # fmt: skip
            placed = taken
            if held is not None and atoms is not None:
                atoms.restore(held["atoms"])
                fractions = atoms.positions @ np.linalg.inv(taken["cell"]) % 1.0
                placed = {**taken, "positions": np.ascontiguousarray(fractions)}
            options = {} if interacting else {"frozen": True}
            unit = HARTREE if interacting else math.nan
            run = dft._propagation(
                placed, {**ground, **bands}, still, largest, **options
            )
            filled = scf.filled(ground)
            starts = [
                ground[f"bands_{i}"][: len(f)]
                if i in scf.own_rows(dft.comm, len(filled))
                else None
                for i, f in enumerate(filled)
            ]
            if held is None:
                run.vector_potential = path.here[0].tolist()
                energy, momentum, excited, off = _measured(
                    run, rotation, starts if path.still[0] else None, atoms, path.field[0]
                )  # fmt: skip
                rows.append([energy, *momentum, 0.0, excited, off])
            else:
                history = np.ascontiguousarray(held["history"])
                run.restore(float(held["time"]), dt / _TIME, history)
                run.vector_potential = path.here[len(rows) - 1].tolist()
                out.comment(f"goes on after step {len(rows) - 1}, from {file}")
            out.columns(_COLUMNS if atoms is None else _COLUMNS + _MOVING)
            # dE/dt = P . dA/dt = -P . E
            before = -float(np.array(rows[-1][1:4]) @ path.field[len(rows) - 1])
            saved = time.monotonic()
            for step in range(len(rows), steps + 1):
                if atoms is not None:
                    atoms.push(run, dt / _TIME)
                run.advance(
                    dt / _TIME, int(corrections),
                    middle=path.middle[step - 1].tolist(), end=path.here[step].tolist(),
                )  # fmt: skip
                energy, momentum, excited, off = _measured(
                    run, rotation, starts if path.still[step] else None, atoms,
                    path.field[step],
                )  # fmt: skip
                now = -float(momentum @ path.field[step])
                work = rows[-1][4] + 0.5 * (before + now) * dt / _TIME
                before = now
                rows.append([energy, *momentum, work, excited, off])
                more = []
                if atoms is not None:
                    moved.append(np.stack([atoms.positions, atoms.velocities]))
                    more = [atoms.kinetic() * HARTREE]
                out.row(step, path.times[step] * units.PS_TO_FS,
                        *(path.field[step] / _FIELD).tolist(),
                        *(-momentum / volume * _CURRENT).tolist(),
                        (energy - rows[0][0]) * unit, work * unit, excited, off,
                        *more)  # fmt: skip
                if file is None:
                    continue
                kept = {"key": np.array(key), "rows": np.array(rows)}
                if atoms is not None:
                    kept.update(moved=np.array(moved), atoms=atoms.state())
                if step == steps:
                    processes.write(file, kept)
                elif processes.agreed(time.monotonic() - saved > _stopping._SAVE):
                    history, _ = run.history
                    processes.write(file, {
                        **kept, **processes.bands(run),
                        "time": np.array(run.time), "history": history,
                    })  # fmt: skip
                    saved = time.monotonic()
        else:
            out.comment(f"done before, from {file}")
            if check is not None:
                check(_ground(dft, taken, folder, out, processes, of))
        if summary is not None:
            out.comment(summary(np.array(rows)))
    return np.array(rows), None if atoms is None else np.array(moved)


def _taken(dft: Any, name: str, corrections: Any, timestep: Any) -> float:
    """The time step, of parameters that both runs share, checked."""
    if not isinstance(dft, DFT):
        raise InvalidParameter(f"{name} needs the calculator DFT, not {dft!r}")
    if isinstance(corrections, bool) or not (
        isinstance(corrections, (int, np.integer)) and corrections >= 0
    ):
        raise InvalidParameter(
            f"corrections must be an integer of at least 0, not {corrections!r}"
        )
    return _positive(timestep, "timestep")


def laser_excitation(
    system: System,
    dft: Calculator,
    pulse: LaserPulse,
    *,
    after: float = 0.002,
    timestep: float = 1e-5,
    corrections: int = 0,
    shift: bool = True,
    move_atoms: bool = False,
    restart: str | os.PathLike | None = None,
    log: Any = None,
) -> LaserExcitation:
    """The energy that the electrons of a crystal take from a laser pulse, by
    time-dependent density-functional theory in real time, the atoms at rest
    or moving in the forces of the electrons and of the field.

    Parameters
    ----------
    system : System
        The crystal, periodic along a, b and c, with an ``element`` column.
    dft : Calculator
        The calculator ``DFT`` of the ground state, with norm-conserving
        pseudopotentials and LDA, PBE or PBEsol, without spin or with
        collinear moments; hot electrons with its ``electron_temperature``.
    pulse : LaserPulse
        The pulse, its field that inside the crystal.
    after : float64, optional
        The time in ps to go on after the pulse, over which the absorbed
        energy is averaged. Default 0.002.
    timestep : float64, optional
        The largest time step in ps. Default 1e-5.
    corrections : int32, optional
        How often each step is taken again from the potential of its own end.
        Default 0.
    shift : bool, optional
        Shifts the mesh of wave vectors by half a step along the reciprocal
        vectors where the crystal keeps its symmetry. A crystal with a gap
        then needs fewer of them; for a metal neither mesh is clearly better,
        and the shifted one costs more. Default True.
    move_atoms : bool, optional
        Whether the atoms move, from the ``velocities`` of the system in Å/ps
        if it has them, else from rest. The whole mesh is then computed.
        Default False.
    restart : str or os.PathLike, optional
        A folder, made if it is not there, that keeps the ground state and,
        every five minutes, the state of the run: the same call goes on from
        there. Default none.
    log : str, os.PathLike or stream, optional
        Where a line of every step goes. Default none.

    Returns
    -------
    LaserExcitation
        The energy, the current and the excited electrons at each step, and
        the energy absorbed.

    Warns
    -----
    UserWarning
        If the work of the field and the energy gained differ by more than a
        hundredth of the largest gain: the time step is too large.

    Raises
    ------
    InvalidParameter
        For another calculator or one with what the propagation lacks,
        parameters that are not as above, a time step of more than a tenth of
        the period of the light, or a ``restart`` of another run.
    CalculationFailed
        If the self-consistent field does not converge or the bands lose
        their norm.
    MemoryError
        If the GPU has too little memory.
    """
    timestep = _taken(dft, "laser_excitation", corrections, timestep)
    if not isinstance(pulse, LaserPulse):
        raise InvalidParameter(f"pulse must be a LaserPulse, not {pulse!r}")
    if isinstance(after, bool) or np.ndim(after) or not (0 <= after < math.inf):
        raise InvalidParameter(f"after must be 0 or more, not {after!r}")
    if pulse.photon_energy is not None:
        period = units.PLANCK / pulse.photon_energy
        if timestep > 0.1 * period:
            raise InvalidParameter(
                f"timestep must be at most a tenth of the period of the light, "
                f"{0.1 * period:.3g} ps, not {timestep:g} ps"
            )
    move_atoms = bool(move_atoms)
    taken = dft._real_time(
        system, field=pulse._directions(), shift=bool(shift), moving=move_atoms
    )
    inside = math.ceil(pulse.duration / timestep - 1e-9)
    dt = pulse.duration / inside
    beyond = math.ceil(after / dt - 1e-9)
    times = np.concatenate([
        np.linspace(0.0, pulse.duration, inside + 1),
        pulse.duration + dt * np.arange(1, beyond + 1),
    ])  # fmt: skip
    here = pulse.vector_potential(times) * _POTENTIAL
    middle = pulse.vector_potential(0.5 * (times[1:] + times[:-1])) * _POTENTIAL
    field = pulse.electric_field(times)
    # where the bands of the start mean something
    still = (times >= pulse.duration) & ~here.any(axis=1) & (not move_atoms)
    still[0] = True
    volume = abs(float(np.linalg.det(taken["cell"])))
    parts = [taken["key"], pulse._parts(), inside, beyond, int(corrections)]
    atoms = None
    if move_atoms:
        atoms = _Atoms(taken, system)
        parts += [atoms.velocities.tolist(), atoms.masses.tolist()]
    key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    lines = [*_crystal(taken), repr(pulse), f"{len(times) - 1} steps of {dt * 1e6:.4g} as", _UNITS]  # fmt: skip
    if move_atoms:
        lines.append("the atoms move; the gain and the work are those of all")
    count = len(taken["kinds"])

    def left(rows: np.ndarray) -> float:
        return float((rows[inside:, 0] - rows[0, 0]).mean()) * HARTREE

    table, moved = _evolve(
        dft, taken, _Path(times, here, middle, field * _FIELD, still), corrections,
        restart, log, "pulse", key, lines, atoms,
        summary=lambda rows: f"absorbed {left(rows) / count:.6f} eV per atom",
    )  # fmt: skip
    gains = (table[:, 0] - table[0, 0]) * HARTREE
    work = table[:, 4] * HARTREE
    absorbed = left(table)
    apart = abs(float(np.mean(work[inside:] - gains[inside:])))
    if apart > _BALANCE * np.abs(gains).max():
        warnings.warn(
            f"the work of the field and the energy gained differ by {apart:.2g} eV of "
            f"{np.abs(gains).max():.3g}: a smaller timestep brings them together",
            stacklevel=2,
        )
    return LaserExcitation(
        pulse=pulse,
        times=times,
        field=field,
        current=-table[:, 1:4] / volume * _CURRENT,
        energies=gains,
        work=work,
        excited_electrons=table[:, 5].copy(),
        absorbed_energy=absorbed / count,
        absorbed_density=absorbed * units.ELEMENTARY_CHARGE / (volume * BOHR**3) * 1e30,
        positions=None if moved is None else moved[:, 0] * BOHR,
        velocities=None if moved is None else moved[:, 1] * BOHR / _TIME,
    )


@dataclass(frozen=True)
class KickSpectrum(Result):
    """The dielectric function along one direction from the current after a
    kick.

    Attributes
    ----------
    direction : numpy.ndarray
        (3,) float64 unit vector of the kick.
    energies : numpy.ndarray
        (W,) float64 photon energies in eV.
    epsilon : numpy.ndarray
        (W,) complex128 the dielectric function along the direction at each
        energy. A positive imaginary part absorbs.
    plasma_frequency : float64
        The square of the plasma frequency of the free carriers times ħ², in
        eV²; what a mesh of too few wave vectors leaves of it in an insulator,
        where it should be zero and is not in ``epsilon``.
    times : numpy.ndarray
        (T,) float64 the times of the steps in ps, from the kick.
    current : numpy.ndarray
        (T,) float64 the density of the electric current along the direction in
        A/m².
    """

    direction: np.ndarray
    energies: np.ndarray
    epsilon: np.ndarray
    plasma_frequency: float
    times: np.ndarray
    current: np.ndarray

    @property
    def energy_loss(self) -> np.ndarray:
        """(W,) float64 the energy-loss function of a small momentum along
        the direction."""
        return -np.imag(1.0 / self.epsilon)


def _response(
    momentum: np.ndarray, dt: float, frequencies: np.ndarray, sigma: float
) -> tuple[np.ndarray, float]:
    """The integral from 0 of e^{iwt} w(t) S(t) at each frequency (W,), S(t)
    the integral of momentum (T,), even in t, less its constant part, and that
    part. w(t) = exp(-(sigma t)^2 / 2) makes a Gaussian of each line."""
    t = dt * np.arange(len(momentum))
    window = np.exp(-0.5 * (sigma * t) ** 2)
    weights = window.copy()
    weights[0] *= 0.5
    # half of an even integral: the lines leave exp(-w^2 / 2 sigma^2) of theirs
    constant = float(weights @ momentum / weights.sum())
    f = momentum - constant
    # of the cubic through four points; the window hides the last interval
    g = np.concatenate([f[1:2], f, f[-1:]])
    parts = dt / 24.0 * (13.0 * (g[1:-2] + g[2:-1]) - g[:-3] - g[3:])
    s = np.concatenate([[0.0], np.cumsum(parts)])
    out = np.empty(len(frequencies), dtype=complex)
    for i, w in enumerate(frequencies):
        # the slope of the real part at 0, of Euler and Maclaurin
        out[i] = dt * (np.exp(1j * w * t) @ (weights * s)) + dt**2 / 12.0 * f[0]
    return out, constant


def _is_metal(ground: dict) -> bool:
    """Whether a band is partly filled, or not at all k-points alike."""
    f = np.asarray(ground["occupations"])
    return bool((f * (1.0 - f) > 1e-6).any() or np.ptp(f, axis=1).max() > 1e-6)


def kick_spectrum(
    system: System,
    dft: Calculator,
    energies: ArrayLike,
    direction: ArrayLike,
    *,
    sigma: float = 0.1,
    damping: float | None = None,
    interacting: bool = True,
    timestep: float = 1e-5,
    corrections: int = 0,
    shift: bool = True,
    restart: str | os.PathLike | None = None,
    log: Any = None,
) -> KickSpectrum:
    """The dielectric function of a crystal along one direction from its
    current after a weak and sudden kick of the electric field, by
    time-dependent density-functional theory in real time, the atoms at rest.

    Parameters
    ----------
    system : System
        The crystal, as for ``laser_excitation``.
    dft : Calculator
        The calculator ``DFT``, as for ``laser_excitation``.
    energies : array_like of float64
        (W,) photon energies in eV, positive.
    direction : array_like of float64
        (3,) the direction of the kick, of any length.
    sigma : float64, optional
        Width in eV of a Gaussian for each transition. The time of the run
        grows as its inverse, 0.03 ps for the default 0.1.
    damping : float64, optional
        The energy ħ/τ in eV of the damping of the free carriers, needed for a
        metal and without effect on an insulator.
    interacting : bool, optional
        Whether the potential follows the density. False for independent
        electrons, those of ``dielectric_function``. Default True.
    timestep : float64, optional
        The largest time step in ps. Default 1e-5.
    corrections : int32, optional
        As for ``laser_excitation``. Default 0.
    shift : bool, optional
        As for ``laser_excitation``. Default True.
    restart : str or os.PathLike, optional
        As for ``laser_excitation``. Default none.
    log : str, os.PathLike or stream, optional
        Where a line of every step goes. Default none.

    Returns
    -------
    KickSpectrum
        The dielectric function at the photon energies, the squared plasma
        frequency, and the current after the kick.

    Raises
    ------
    InvalidParameter
        For another calculator or one with what the propagation lacks,
        parameters that are not as above, a metal without ``damping``, or a
        ``restart`` of another run.
    CalculationFailed
        If the self-consistent field does not converge or the bands lose
        their norm.
    MemoryError
        If the GPU has too little memory.
    """
    timestep = _taken(dft, "kick_spectrum", corrections, timestep)
    photons = np.atleast_1d(np.array(energies, dtype=float))
    if photons.ndim != 1 or not photons.size or not (
        np.isfinite(photons).all() and photons.min() > 0
    ):  # fmt: skip
        raise InvalidParameter("energies must be positive, (W,) in eV")
    e = np.array(direction, dtype=float)
    if e.shape != (3,) or not np.isfinite(e).all() or not e.any():
        raise InvalidParameter(
            f"direction must be a vector that is not zero, not {direction!r}"
        )
    e /= np.linalg.norm(e)
    sigma = _positive(sigma, "sigma")
    if damping is not None:
        damping = _positive(damping, "damping")
    taken = dft._real_time(system, field=e[None], shift=bool(shift))
    length = _LONG * _TIME * HARTREE / sigma
    steps = math.ceil(length / timestep - 1e-9)
    times = np.linspace(0.0, length, steps + 1)
    here = np.tile(_KICK * e, (steps + 1, 1))
    parts = [taken["key"], "kick", e.tolist(), steps, length, int(corrections), bool(interacting)]  # fmt: skip
    key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    lines = [
        *_crystal(taken),
        f"a kick along {np.round(e, 6).tolist()}, sigma {sigma:g} eV, "
        + ("the potential follows the density" if interacting else "independent electrons"),
        f"{steps} steps of {length / steps * 1e6:.4g} as", _UNITS,
    ]  # fmt: skip
    metal = []

    def check(ground: dict) -> None:
        metal.append(_is_metal(ground))
        if metal[0] and damping is None:
            raise InvalidParameter(_NEEDS_DAMPING)

    table, _ = _evolve(
        dft, taken, _Path(times, here, here[1:], np.zeros_like(here), np.zeros(steps + 1, bool)),
        corrections, restart, log, "kick", key, lines, interacting=bool(interacting), check=check,
    )  # fmt: skip
    momentum = table[:, 1:4] @ e
    volume = abs(float(np.linalg.det(taken["cell"])))
    w = photons / HARTREE
    line, constant = _response(momentum / _KICK, times[1] / _TIME, w, sigma / HARTREE)
    epsilon = 1.0 + 4.0 * math.pi / volume * line
    plasma = 4.0 * math.pi / volume * constant * HARTREE**2
    if metal[0]:
        epsilon = epsilon - plasma / (photons * (photons + 1j * damping))
    return KickSpectrum(
        direction=e, energies=photons, epsilon=epsilon, plasma_frequency=plasma,
        times=times, current=-momentum / volume * _CURRENT,
    )  # fmt: skip
