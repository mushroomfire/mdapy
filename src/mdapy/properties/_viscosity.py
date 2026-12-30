# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The shear and the bulk viscosity of a liquid from the fluctuations of its
stress in equilibrium molecular dynamics, by the Green-Kubo relations."""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.calculators._base import Calculator
from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.errors import InvalidParameter
from mdapy.simulation._dynamics import MolecularDynamics

# mPa s of 1 GPa² Å³ ps/K over the Boltzmann constant in J/K
_MPA_S = 1e3 * 1e18 * 1e-30 * 1e-12 / units.BOLTZMANN_SI
# the integral is read from this many mean times of its correlation on
_MEAN_TIMES = 6.0
# the standard errors within which it stays there
_WITHIN = 2.0
# the normal quantile of one in a thousand
_RARE = 3.09
# the constant of a cubic lattice of points, of Yeh and Hummer (2004)
_LATTICE = 2.837297


@dataclass(frozen=True, eq=False, repr=False)
class Viscosity:
    """The shear and the bulk viscosity of a liquid. A viscosity whose
    integral has not converged is nan, and so are its error and its time.

    Attributes
    ----------
    temperature : float64
        The temperature in K.
    volume : float64
        The volume in Å³.
    shear : float64
        The shear viscosity in mPa s, the mean of ``shear_running`` from
        ``shear_time`` to twice that time.
    shear_error : float64
        Its standard error in mPa s.
    shear_time : float64
        The time in ps from which the integral is read.
    bulk, bulk_error, bulk_time : float64 or None
        The same of the bulk viscosity; None if the runs were not at
        constant energy.
    times : numpy.ndarray
        (C,) float64 the lags of the correlations in ps, from 0 to half a
        block.
    shear_correlation : numpy.ndarray
        (C,) float64 the correlation of a shear stress in GPa² at each lag,
        the mean over the five independent components of the traceless stress.
    shear_running : numpy.ndarray
        (C,) float64 the shear viscosity in mPa s of the integral of the
        correlation up to each lag.
    shear_running_error : numpy.ndarray
        (C,) float64 the standard error of ``shear_running`` in mPa s, from
        the blocks and the five components.
    bulk_correlation, bulk_running, bulk_running_error : numpy.ndarray or None
        The same of the bulk viscosity, with the correlation of the pressure
        less its mean in each run.
    stress : numpy.ndarray
        (R, S, 6) float64 the stress in GPa of each run at the samples, Voigt
        order.
    """

    temperature: float
    volume: float
    shear: float
    shear_error: float
    shear_time: float
    bulk: float | None
    bulk_error: float | None
    bulk_time: float | None
    times: np.ndarray
    shear_correlation: np.ndarray
    shear_running: np.ndarray
    shear_running_error: np.ndarray
    bulk_correlation: np.ndarray | None
    bulk_running: np.ndarray | None
    bulk_running_error: np.ndarray | None
    stress: np.ndarray

    def __post_init__(self):
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False

    def diffusion_correction(self, length: float) -> float:
        """What a periodic box takes from the self-diffusion coefficient of
        this liquid, to be added to a coefficient computed in that box.

        Parameters
        ----------
        length : float64
            The edge of the cubic box in Å in which the diffusion was
            computed.

        Returns
        -------
        float64
            The correction in Å²/ps; nan if the shear viscosity is.

        Raises
        ------
        InvalidParameter
            If length is not positive.
        """
        if not length > 0:
            raise InvalidParameter(f"length must be positive, not {length!r}")
        energy = units.BOLTZMANN_SI * self.temperature
        drag = 6 * math.pi * self.shear * 1e-3 * length * 1e-10
        return _LATTICE * energy / drag * 1e8

    def __repr__(self) -> str:
        def told(value: float, error: float) -> str:
            if math.isnan(value):
                return "not converged"
            return f"{value:.4g} ± {error:.2g} mPa s"

        text = f"shear {told(self.shear, self.shear_error)}"
        if self.bulk is not None:
            text += f", bulk {told(self.bulk, self.bulk_error)}"
        return f"Viscosity({text} at {self.temperature:.6g} K)"


def _shears(stress: np.ndarray) -> np.ndarray:
    """(..., 5) the five independent components of the traceless part of
    stresses (..., 6), each with the correlation of a shear stress in an
    isotropic liquid."""
    xx, yy, zz = stress[..., 0], stress[..., 1], stress[..., 2]
    return np.stack(
        [
            stress[..., 3],
            stress[..., 4],
            stress[..., 5],
            (xx - yy) / 2,
            (2 * zz - xx - yy) / math.sqrt(12),
        ],
        axis=-1,
    )


def _correlations(series: np.ndarray, lags: int) -> np.ndarray:
    """(..., lags) the correlation of each series (..., S) with itself, each
    lag the mean over all its time origins."""
    count = series.shape[-1]
    size = 1 << math.ceil(math.log2(count + lags))
    spectrum = np.abs(np.fft.rfft(series, n=size)) ** 2
    return np.fft.irfft(spectrum, n=size)[..., :lags] / (count - np.arange(lags))


def _integrals(values: np.ndarray) -> np.ndarray:
    """The cumulative trapezoid integrals along the last axis, from 0."""
    out = np.zeros_like(values)
    np.cumsum(0.5 * (values[..., 1:] + values[..., :-1]), axis=-1, out=out[..., 1:])
    return out


def _error(parts: np.ndarray) -> np.ndarray:
    """The standard error of the mean of independent parts along the first
    axis."""
    return parts.std(axis=0, ddof=1) / math.sqrt(len(parts))


def _plateau(
    correlation: np.ndarray, running: np.ndarray, parts: np.ndarray
) -> int | None:
    """The first lag m, in steps of 3 %, of at least six mean times of the
    correlation up to it, from which the integral stays within about two standard
    errors of its value there until 2m; None if there is none."""
    lags = np.arange(len(correlation))
    moment = _integrals(lags * correlation)
    whole = _integrals(correlation)
    last = (len(correlation) - 1) // 2
    steps = np.arange(int(math.log(last) / math.log(1.03)) + 1)
    # wider for few parts, about as the quantiles of Student's distribution are
    within = _WITHIN * (1 + 1.5 / (len(parts) - 1))
    for m in np.unique(np.round(1.03**steps).astype(int)):
        if whole[m] <= 0 or m * whole[m] < _MEAN_TIMES * moment[m]:
            continue
        after = slice(m + 1, 2 * m + 1)
        change = np.abs(running[after] - running[m])
        if (change <= within * _error(parts[:, after] - parts[:, [m]])).all():
            return int(m)
    return None


def _rare(degrees: int) -> float:
    """The value that a chi-squared number exceeds once in a thousand, by the
    cube root that is nearly normal (Wilson and Hilferty)."""
    a = 2 / (9 * degrees)
    return degrees * (1 - a + _RARE * math.sqrt(a)) ** 3


@dataclass
class _Integral:
    """The integral of the correlation of series (R, K, S) of runs and
    independent components, in the units of scale times that of the series
    squared times the interval."""

    series: np.ndarray
    blocks: int
    interval: float
    scale: float
    known: bool  # whether the mean of the series is known to be zero

    def __post_init__(self):
        runs, kinds, count = self.series.shape
        length = count // self.blocks
        lags = length // 2 + 1
        correlations = np.mean(
            [_correlations(run, lags).mean(axis=0) for run in self.series], axis=0
        )
        pieces = np.stack(
            [
                self.series[:, :, b * length : (b + 1) * length]
                for b in range(self.blocks)
            ]
        ).reshape(-1, length)
        factor = self.scale * self.interval
        self.correlation = correlations
        self.running = _integrals(correlations) * factor
        parts = _integrals(_correlations(pieces, lags)) * factor
        self.running_error = _error(parts)
        self.value = self.error = self.time = math.nan
        self.reason = ""
        m = _plateau(correlations, self.running, parts)
        if m is None:
            self.reason = "its integral reaches no plateau within half a block"
            return
        read = slice(m, 2 * m + 1)
        value = self.running[read].mean()
        # the error of Gaussian fluctuations with this window, or that of the
        # blocks if it is larger
        window = 4 / 3 * m / (runs * kinds * count)
        error = max(_error(parts[:, read].mean(axis=1)), 2 * value * math.sqrt(window))
        # slower motions than those of the window: the means over whole blocks,
        # and over whole runs, scatter more than the viscosity allows
        spans = [(pieces, len(pieces) - (0 if self.known else runs * kinds))]
        if self.known:
            spans.append((self.series.reshape(-1, count), runs * kinds))
        for series, degrees in spans:
            whole = series.shape[-1] / 2 * factor
            spread = (series.mean(axis=1) ** 2).sum() * whole
            if spread > _rare(degrees) * (value + 2 * error):
                self.reason = (
                    "the means of the stress over whole blocks or runs scatter more "
                    "than the integral allows, as with motions slower than half a "
                    "block"
                )
                return
        self.value, self.error = float(value), float(error)
        self.time = m * self.interval


def _count(value: int, name: str, least: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < least
    ):
        raise InvalidParameter(
            f"{name} must be an integer of {least} or more, not {value!r}"
        )
    return int(value)


def _evaluated(
    stress: np.ndarray,
    interval: float,
    volume: float,
    temperature: float,
    blocks: int,
    constant_energy: bool,
    solid: str = "",
) -> Viscosity:
    """The viscosity from stresses (R, S, 6) that have been checked; solid:
    why the atoms are no liquid, if they are not."""
    scale = volume / temperature * _MPA_S
    shear = _Integral(_shears(stress).transpose(0, 2, 1), blocks, interval, scale, True)
    bulk = None
    if constant_energy:
        pressure = stress[..., :3].mean(axis=-1)
        pressure = pressure - pressure.mean(axis=1, keepdims=True)
        bulk = _Integral(pressure[:, None, :], blocks, interval, scale, False)
    signs = []
    for name, part in (("shear", shear), ("bulk", bulk)):
        if part is not None and solid:
            part.value = part.error = part.time = math.nan
        elif part is not None and part.reason:
            signs.append(f"no {name} viscosity, because {part.reason}")
    if solid:
        signs.append(f"no viscosity, because {solid}")
    elif signs:
        signs.append("a longer run may help, but not for a glass")
    if shear.correlation[1] < 0.5 * shear.correlation[0]:
        signs.append(
            "the shear stress loses more than half of its correlation from one "
            "sample to the next: record it more often"
        )
    if signs:
        warnings.warn("; ".join(signs), stacklevel=3)
    lags = len(shear.correlation)
    return Viscosity(
        temperature=float(temperature),
        volume=float(volume),
        shear=shear.value,
        shear_error=shear.error,
        shear_time=shear.time,
        bulk=None if bulk is None else bulk.value,
        bulk_error=None if bulk is None else bulk.error,
        bulk_time=None if bulk is None else bulk.time,
        times=np.arange(lags) * float(interval),
        shear_correlation=shear.correlation,
        shear_running=shear.running,
        shear_running_error=shear.running_error,
        bulk_correlation=None if bulk is None else bulk.correlation,
        bulk_running=None if bulk is None else bulk.running,
        bulk_running_error=None if bulk is None else bulk.running_error,
        stress=stress,
    )


def viscosity_from_stress(
    stress: ArrayLike,
    *,
    interval: float,
    volume: float,
    temperature: float,
    blocks: int = 5,
    constant_energy: bool = False,
) -> Viscosity:
    """The viscosity of a liquid from its stress in equilibrium molecular
    dynamics of any kind, by the Green-Kubo relations.

    Parameters
    ----------
    stress : array_like of float64
        (S, 6) the stress or the pressure tensor in GPa of the whole box, the
        three normal components first, sampled at equal intervals; (R, S, 6)
        for several runs of one length.
    interval : float64
        The time between samples in ps.
    volume : float64
        The volume in Å³.
    temperature : float64
        The temperature in K.
    blocks : int32, optional
        The number of blocks of each run for the standard error; the
        correlation is computed up to half a block. Default 5.
    constant_energy : bool, optional
        Whether the runs were at constant energy and volume, which the bulk
        viscosity needs. Default False: the shear viscosity alone.

    Returns
    -------
    Viscosity
        The viscosity, its integral up to each lag and its error. A viscosity
        whose integral has not converged is nan, with a warning.

    Raises
    ------
    InvalidParameter
        If the stress is not (S, 6) or (R, S, 6) and finite, the interval,
        volume or temperature is not positive, blocks is less than 2, or a
        block has fewer than 10 samples.
    """
    stress = np.array(stress, dtype=float)
    if stress.ndim == 2:
        stress = stress[None]
    if (
        stress.ndim != 3
        or stress.shape[2] != 6
        or 0 in stress.shape
        or not np.isfinite(stress).all()
    ):
        raise InvalidParameter("stress must be (S, 6) or (R, S, 6) finite values")
    for name, value in (
        ("interval", interval),
        ("volume", volume),
        ("temperature", temperature),
    ):
        if not value > 0:
            raise InvalidParameter(f"{name} must be positive, not {value!r}")
    blocks = _count(blocks, "blocks", 2)
    _check_blocks(stress.shape[1], blocks)
    return _evaluated(
        stress, float(interval), volume, temperature, blocks, bool(constant_energy)
    )


def _check_blocks(samples: int, blocks: int) -> None:
    if samples // blocks < 10:
        raise InvalidParameter(
            f"each of {blocks} blocks of {samples} samples has fewer than 10: "
            "a longer run, or fewer blocks"
        )


def _places(system: System) -> np.ndarray:
    """(N, 3) the positions in Å with the images of the box."""
    return system["positions"] + system["image"] @ system.box.matrix


def viscosity(
    system: System,
    potential: Calculator,
    temperature: float,
    *,
    timestep: float = 0.001,
    equilibration: int = 10000,
    production: int = 100000,
    every: int = 5,
    runs: int = 1,
    blocks: int = 5,
    seed: int = 1,
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> Viscosity:
    """The shear and the bulk viscosity of a liquid at a temperature, from the
    fluctuations of its stress in equilibrium molecular dynamics at constant
    energy, by the Green-Kubo relations. The dynamics run in MDAPY, or in
    LAMMPS for a LAMMPS calculator.

    Parameters
    ----------
    system : System
        The atoms of the liquid, already molten, in a box periodic in every
        direction, of its size at the temperature, with an ``element`` column.
    potential : Calculator
        The interaction: any calculator that gives the virial.
    temperature : float64
        Temperature in K, positive.
    timestep : float64, optional
        Time step in ps. Default 0.001.
    equilibration : int32, optional
        Steps of each run at constant temperature first. Default 10000.
    production : int32, optional
        Steps of each run at constant energy whose stress is recorded.
        Default 100000.
    every : int32, optional
        Steps between the samples of the stress. Default 5.
    runs : int32, optional
        The number of independent runs, each from the atoms of ``system``
        with velocities of its own. Default 1.
    blocks : int32, optional
        The number of blocks of each run for the standard error; the
        correlation is computed up to half a block. Default 5.
    seed : int32, optional
        Seed of the starting velocities of the first run; the next runs take
        the next integers. Default 1.
    progress : callable, optional
        Called as ``progress(done, total)`` with the steps run.
    cancel : CancelToken, optional
        Stops the calculation, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    Viscosity
        The viscosity at the mean temperature of the runs at constant energy,
        its integral up to each lag and its error. A viscosity whose integral
        has not converged is nan, with a warning, and so is that of atoms
        that stay in their places.

    Raises
    ------
    InvalidParameter
        For a box that is not periodic, a potential without the virial, a
        temperature that is not positive, numbers of steps, samples, runs or
        blocks that are too small, or the errors of ``MolecularDynamics``.
    Cancelled
        If cancelled.
    """
    if not isinstance(potential, Calculator):
        raise InvalidParameter("potential must be a mdapy calculator")
    if "virial" not in potential.implemented:
        raise InvalidParameter(
            f"the viscosity needs the virial, which {type(potential).__name__} does "
            "not give"
        )
    if not system.box.pbc.all():
        raise InvalidParameter("the viscosity needs a box periodic in every direction")
    if not temperature > 0:
        raise InvalidParameter(f"temperature must be positive, not {temperature!r}")
    equilibration = _count(equilibration, "equilibration", 1)
    production = _count(production, "production", 1)
    every = _count(every, "every", 1)
    runs = _count(runs, "runs", 1)
    blocks = _count(blocks, "blocks", 2)
    _check_blocks(production // every + 1, blocks)
    total = runs * (equilibration + production)
    done = 0

    def counted(steps_done: int, _: int) -> None:
        if progress is not None:
            progress(done + steps_done, total)

    told = {"progress": counted, "cancel": cancel}
    spacing = (system.box.volume / len(system)) ** (1 / 3)
    stresses, temperatures, moved = [], [], []
    for run in range(runs):
        with MolecularDynamics(system, potential, timestep=timestep) as md:
            md.velocities(temperature, seed=int(seed) + run)
            md.run(
                equilibration,
                ensemble="nvt",
                temperature=temperature,
                thermo=max(1, equilibration // 1000),
                **told,
            )
            done += equilibration
            rows = md.thermo
            liquid = md.system
        # the velocities scaled to the mean energy at the temperature, not that
        # of the moment at which the thermostat ends
        energies = rows["total_energy"].to_numpy()
        excess = energies[len(energies) // 2 :].mean() - energies[-1]
        kinetic = rows["kinetic_energy"][-1]
        factor = math.sqrt(max(1 + excess / kinetic, 0.0))
        liquid = liquid.with_columns(velocities=liquid["velocities"] * factor)
        with MolecularDynamics(liquid, potential, timestep=timestep) as md:
            start = md.step
            md.run(production, ensemble="nve", thermo=every, **told)
            done += production
            rows = md.thermo
            rows = rows.filter((rows["step"] - start) % every == 0)
            moves = _places(md.system) - _places(liquid)
        stresses.append(np.stack(rows["stress"].to_numpy()))
        temperatures.append(rows["temperature"].mean())
        moved.append((moves**2).sum(axis=1).mean())
    mean = float(np.mean(temperatures))
    far = math.sqrt(np.mean(moved))
    solid = ""
    if far < 0.5 * spacing:
        solid = (
            f"the atoms moved by only {far:.2g} Å in {production * timestep:.4g} ps, "
            f"less than half the {spacing:.2g} Å between them: a crystal, a glass, or "
            "a run that is much too short"
        )
    if abs(mean - temperature) > 0.05 * temperature:
        warnings.warn(
            f"the mean temperature at constant energy is {mean:.4g} K, not "
            f"{temperature:.4g} K: the liquid was not in equilibrium, or it changed "
            "its phase",
            stacklevel=2,
        )
    return _evaluated(
        np.array(stresses),
        every * float(timestep),
        system.box.volume,
        mean,
        blocks,
        True,
        solid,
    )
