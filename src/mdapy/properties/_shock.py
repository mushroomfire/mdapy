# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Hugoniot of a shock from equilibrium runs at given volumes and
temperatures."""

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from mdapy import units
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.elements import atomic_masses
from mdapy.errors import InvalidParameter, MissingProperty

_K = units.BOLTZMANN
_GPA = units.EV_PER_A3_TO_GPA
# runs whose volumes agree to this part are at one volume
_SAME = 1e-6
# the window of the sum of the autocorrelation, in correlation times (Sokal)
_WINDOW = 5.0
# correlation times a run needs for its error to mean something
_ENOUGH = 20.0
# the mean temperature of a run is that of its thermostat within this many
# standard errors and this part of it
_SIGMAS, _PART = 5.0, 0.03
# of several states on the Hugoniot at a volume, the one nearest to the line of
# the neighbors is theirs when the next is this many times farther
_CLEAR = 2.0


@dataclass(frozen=True)
class ShockHugoniot(Result):
    """States on the Hugoniot of a shock, one per phase and volume, from the
    largest volume to the smallest; NaN where the runs at a volume do not
    enclose one. The errors are standard errors of the runs.

    Attributes
    ----------
    phases : tuple of str or None
        The phase of each state, or None without ``phases``.
    volume : numpy.ndarray
        (S,) float64 volumes of the cell in Å³.
    density : numpy.ndarray
        (S,) float64 densities in g/cm³.
    temperature : numpy.ndarray
        (S,) float64 temperatures in K.
    temperature_error : numpy.ndarray
        (S,) float64 errors of ``temperature`` in K.
    pressure : numpy.ndarray
        (S,) float64 pressures in GPa.
    pressure_error : numpy.ndarray
        (S,) float64 errors of ``pressure`` in GPa.
    energy : numpy.ndarray
        (S,) float64 internal energies of the cell in eV, those of the
        Hugoniot.
    shock_velocity : numpy.ndarray
        (S,) float64 velocities of the shock in Å/ps.
    shock_velocity_error : numpy.ndarray
        (S,) float64 errors of ``shock_velocity`` in Å/ps.
    particle_velocity : numpy.ndarray
        (S,) float64 velocities of the matter behind the shock in Å/ps.
    particle_velocity_error : numpy.ndarray
        (S,) float64 errors of ``particle_velocity`` in Å/ps.
    curvature : numpy.ndarray
        (S,) float64, how much in K the temperature moves from a line between
        the two runs that enclose it to the parabola through three; NaN with
        two temperatures.
    states : polars.DataFrame
        A row for each run: ``phase``, ``volume`` (Å³), ``temperature`` (K),
        ``pressure`` and ``pressure_error`` (GPa), ``energy`` and
        ``energy_error``, the internal energy (eV), ``distance`` and
        ``distance_error``, the internal energy less that of the Hugoniot at
        its volume and pressure (eV), ``kinetic_missing``, the kinetic energy
        added to that of the run (eV), and ``correlation_time`` of the
        distance in rows of the run.
    """

    phases: tuple[str, ...] | None
    volume: np.ndarray
    density: np.ndarray
    temperature: np.ndarray
    temperature_error: np.ndarray
    pressure: np.ndarray
    pressure_error: np.ndarray
    energy: np.ndarray
    shock_velocity: np.ndarray
    shock_velocity_error: np.ndarray
    particle_velocity: np.ndarray
    particle_velocity_error: np.ndarray
    curvature: np.ndarray
    states: pl.DataFrame


def _error(values: np.ndarray) -> tuple[float, float]:
    """The standard error of the mean of correlated values, and their
    integrated autocorrelation time in samples (0.5 of independent ones),
    summed over the window that is _WINDOW times itself."""
    n = len(values)
    x = values - values.mean()
    variance = float(x @ x) / n
    # of a constant only rounding is left
    if variance <= (1e-13 * float(np.abs(values).max(initial=0.0))) ** 2:
        return 0.0, 0.5
    spectrum = np.fft.rfft(x, 2 * n)
    rho = np.fft.irfft(spectrum * spectrum.conj(), 2 * n)[:n] / (n * variance)
    times = np.cumsum(rho) - 0.5
    beyond = np.flatnonzero(np.arange(n) >= _WINDOW * times)
    window = int(beyond[0]) if len(beyond) else n - 1
    # the mean taken out lowers every term by about the error squared (Wolff)
    time = max(float(times[window]) * (1.0 + (2 * window + 1) / n), 0.5)
    return math.sqrt(2.0 * time * variance / n), time


class _Run:
    """The series of a run: the distance from the Hugoniot, the pressure and
    the energy at each row, the kinetic parts at their mean."""

    def __init__(self, k, table, temperature, atoms, reference):
        e0, v0, p0 = reference
        needed = ("temperature", "kinetic_energy", "total_energy", "pressure", "volume")
        missing = [c for c in needed if c not in table.columns]
        if missing:
            raise MissingProperty(f"run {k} lacks the columns {missing} of a thermo")
        columns = {c: table[c].to_numpy().astype(float) for c in needed}
        if "internal_energy" in table.columns:  # with hot electrons
            columns["total_energy"] = table["internal_energy"].to_numpy().astype(float)
        if len(table) < 2 or not all(np.isfinite(c).all() for c in columns.values()):
            raise InvalidParameter(f"run {k} needs two rows or more, all finite")
        volume = columns["volume"]
        self.volume = float(volume.mean())
        if np.ptp(volume) > _SAME * self.volume:
            raise InvalidParameter(f"the volume of run {k} changes: give runs of one")
        self.temperature = temperature
        kinetic = columns["kinetic_energy"]
        self.pressure = columns["pressure"].copy()
        self.energy = columns["total_energy"].copy()
        self.missing = 0.0
        # path integrals: the kinetic energy is an estimator of the quantum one,
        # with the centre of the atoms in it
        if "ring_polymer_energy" not in table.columns:
            # the directions that move by the kinetic energy and the temperature
            free = float(np.median(2.0 * kinetic / (_K * columns["temperature"])))
            if not 3 * atoms - 3.5 < free < 3 * atoms + 0.5:
                raise InvalidParameter(
                    f"run {k} has the kinetic energy of {free:.0f} directions, not "
                    f"that of the {atoms} atoms of the crystal: give the cell of the runs"
                )
            # in the canonical ensemble the mean kinetic energy is known: at each
            # row the kinetic energy, and its part of the pressure, replaced by it
            whole = 1.5 * atoms * _K * temperature
            self.missing = whole - float(kinetic.mean())
            self.energy += whole - kinetic
            self.pressure += (whole - kinetic) * 2.0 / (3.0 * self.volume) * _GPA
        found = columns["temperature"]
        off = abs(float(found.mean()) - temperature)
        allowed = _SIGMAS * _error(found)[0] + (_PART + 1.0 / atoms) * temperature
        if off > allowed:
            warnings.warn(
                f"the mean temperature of run {k} is {found.mean():.0f} K, not "
                f"{temperature:.0f} K: it is not in equilibrium with its thermostat",
                stacklevel=3,
            )
        self.work = 0.5 * (v0 - self.volume) / _GPA
        self.distance = self.energy - e0 - (self.pressure + p0) * self.work
        self.means = [float(x.mean()) for x in (self.distance, self.pressure)]
        self.distance_error, self.time = _error(self.distance)
        if len(table) < _ENOUGH * self.time:
            warnings.warn(
                f"run {k} is {len(table) / self.time:.0f} correlation times long: its "
                f"errors are not known below {_ENOUGH:.0f}",
                stacklevel=3,
            )


def _weights(nodes: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    """The weights of values at the nodes in the polynomial through them at t,
    and in its derivative."""
    n = len(nodes)
    value, slope = np.ones(n), np.zeros(n)
    for i in range(n):
        for j in range(n):
            if j != i:
                gap = nodes[i] - nodes[j]
                slope[i] = (slope[i] * (t - nodes[j]) + value[i]) / gap
                value[i] *= (t - nodes[j]) / gap
    return value, slope


def _roots(runs: list[_Run]) -> list[tuple[float, list[_Run], float]]:
    """Where the distance of runs at one volume, by rising temperature,
    crosses zero: the temperature, the runs whose polynomial gives it, and how
    far the line of the two about it is from the parabola of the three."""
    out = []
    t = np.array([r.temperature for r in runs])
    h = np.array([r.means[0] for r in runs])
    for k in range(len(runs) - 1):
        # a run on the Hugoniot itself belongs to the interval that ends there,
        # the first to that which starts there
        ends = h[k] < 0.0 <= h[k + 1] or h[k] > 0.0 >= h[k + 1]
        if not ends and not (k == 0 and h[0] == 0.0 != h[1]):
            continue
        line = float(t[k] - h[k] * (t[k + 1] - t[k]) / (h[k + 1] - h[k]))
        third = [i for i in (k - 1, k + 2) if 0 <= i < len(runs)]
        if not third:
            out.append((line, [runs[k], runs[k + 1]], math.nan))
            continue
        near = min(third, key=lambda i: abs(t[i] - line))
        use = sorted((k, k + 1, near))
        # the parabola crosses zero once between the two, whose signs differ
        low, high = float(t[k]), float(t[k + 1])
        rising = h[k + 1] > h[k]
        for _ in range(200):
            middle = 0.5 * (low + high)
            above = float(_weights(t[use], middle)[0] @ h[use]) > 0.0
            low, high = (low, middle) if above == rising else (middle, high)
        root = 0.5 * (low + high)
        out.append((root, [runs[i] for i in use], abs(root - line)))
    return out


def _chosen(
    volume: float, roots: list, single: dict[float, float], what: str
) -> tuple | None:
    """Of several states at a volume the one that goes on from those of the
    neighboring volumes, single by volume, or None; either with a warning."""
    if len(roots) == 1:
        return roots[0]
    listed = ", ".join(f"{r[0]:.0f}" for r in roots)
    text = f"the runs {what} have {len(roots)} states on the Hugoniot, at {listed} K"
    near = sorted(single, key=lambda v: abs(v - volume))[:2]
    if near:
        expected = single[near[0]]
        if len(near) == 2:
            slope = (single[near[1]] - expected) / (near[1] - near[0])
            expected += slope * (volume - near[0])
        by = sorted(roots, key=lambda r: abs(r[0] - expected))
        if abs(by[1][0] - expected) > _CLEAR * abs(by[0][0] - expected):
            warnings.warn(
                f"{text}: {by[0][0]:.0f} K is taken, which goes on from the "
                f"neighboring volumes ({expected:.0f} K). A phase may change between "
                "them: give the phase of each run",
                stacklevel=3,
            )
            return by[0]
    warnings.warn(
        f"{text}, and the neighboring volumes do not tell which goes on from "
        "theirs: none is taken. Give the phase of each run",
        stacklevel=3,
    )
    return None


def shock_hugoniot(
    crystal: System,
    hugoniot: tuple[float, float, float],
    temperatures: Sequence[float],
    runs: Sequence[pl.DataFrame],
    *,
    phases: Sequence[str] | None = None,
) -> ShockHugoniot:
    """States on the Hugoniot of a shock from runs at constant volume and
    temperature: at each volume the temperature between those of the runs
    where the internal energy is that of the Hugoniot.

    Parameters
    ----------
    crystal : System
        The cell of the runs, at any volume: its atoms and their masses.
    hugoniot : (float64, float64, float64)
        The state before the shock, as the ensemble ``"nphug"`` takes it: the
        internal energy in eV and the volume in Å³ of as many atoms as those
        of ``crystal``, and the pressure in GPa.
    temperatures : sequence of float64
        (R,) temperature of the thermostat of each run in K.
    runs : sequence of polars.DataFrame
        The ``thermo`` of each run without its equilibration, from
        ``MolecularDynamics`` with ``ensemble="nvt"``, evenly spaced in time;
        two temperatures or more at each volume.
    phases : sequence of str, optional
        (R,) name of the phase of each run, such as "solid" and "liquid": the
        states of each phase are found from its runs alone. Default None, all
        of one.

    Returns
    -------
    ShockHugoniot
        The states, their velocities and errors, and the table of the runs.

    Warns
    -----
    UserWarning
        If no state lies between the temperatures at a volume, if several do,
        if a run is short against its correlation time, or if its mean
        temperature is not that of its thermostat.

    Raises
    ------
    InvalidParameter
        If the numbers of runs, temperatures and phases differ, a value is
        out of range, the volume of a run changes, the runs have another
        number of atoms than the crystal, or two runs of one phase have the
        same volume and temperature.
    MissingProperty
        If a run lacks a column, or the crystal both masses and elements.
    """
    try:
        e0, v0, p0 = (float(v) for v in hugoniot)
    except (TypeError, ValueError):
        raise InvalidParameter(
            f"hugoniot must be (energy, volume, pressure), not {hugoniot!r}"
        ) from None
    if not (np.isfinite([e0, p0]).all() and 0.0 < v0 < np.inf):
        raise InvalidParameter(
            "hugoniot needs a finite energy and pressure and a positive volume"
        )
    given = np.asarray(temperatures, dtype=float)
    if given.ndim != 1 or not ((given > 0) & np.isfinite(given)).all():
        raise InvalidParameter("temperatures must be positive, one for each run")
    names = [None] * len(runs) if phases is None else [str(p) for p in phases]
    if not len(runs) or not len(runs) == len(given) == len(names):
        raise InvalidParameter(
            f"{len(runs)} runs need as many temperatures and phases, not "
            f"{len(given)} and {len(names)}"
        )
    if "mass" in crystal.table.columns:
        mass = float(crystal["mass"].sum())
    elif "element" in crystal.table.columns:
        mass = float(
            atomic_masses(crystal.table["element"].to_physical().to_numpy()).sum()
        )
    else:
        raise MissingProperty("the crystal needs a mass or an element column")
    states = [
        _Run(k, table, float(t), len(crystal), (e0, v0, p0))
        for k, (table, t) in enumerate(zip(runs, given))
    ]

    # the runs of each phase and volume, by rising temperature
    groups: dict[str | None, list[list[_Run]]] = {}
    order = sorted(range(len(states)), key=lambda k: -states[k].volume)
    for k in order:
        found = groups.setdefault(names[k], [])
        if found and abs(found[-1][0].volume - states[k].volume) <= (
            _SAME * states[k].volume
        ):
            found[-1].append(states[k])
        else:
            found.append([states[k]])
    rows = []
    for phase, volumes in groups.items():
        roots = []
        for group in volumes:
            group.sort(key=lambda r: r.temperature)
            t = [r.temperature for r in group]
            if len(set(t)) < len(t):
                raise InvalidParameter(
                    f"two runs at {group[0].volume:.3f} Å³ have the same temperature: "
                    "join them, or give the phase of each"
                )
            roots.append(_roots(group))
        single = {g[0].volume: r[0][0] for g, r in zip(volumes, roots) if len(r) == 1}
        for group, found in zip(volumes, roots):
            volume = group[0].volume
            what = f"at {volume:.3f} Å³" + ("" if phase is None else f" of {phase}")
            if found:
                chosen = _chosen(volume, found, single, what)
            else:
                chosen = None
                h = ", ".join(
                    f"{r.means[0]:.3g} eV at {r.temperature:.0f} K" for r in group
                )
                warnings.warn(
                    f"no state on the Hugoniot between the runs {what}: their energies "
                    f"less that of the Hugoniot are {h}; give "
                    + ("lower" if group[0].means[0] > 0 else "higher")
                    + " temperatures",
                    stacklevel=2,
                )
            rows.append((phase, volume, *_state(chosen, volume, (e0, v0, p0), mass)))
    rows.sort(key=lambda r: -r[1])
    columns = [np.array(c, dtype=float) for c in list(zip(*rows))[1:]]
    return ShockHugoniot(
        None if phases is None else tuple(r[0] for r in rows), columns[0],
        mass / (units.AVOGADRO * 1e-24 * columns[0]), *columns[1:],
        states=_table(names, states),
    )  # fmt: skip


def _state(
    chosen: tuple | None, volume: float, reference: tuple, mass: float
) -> tuple[float, ...]:
    """The temperature, the pressure, the energy and the velocities of a state,
    with their errors, in the order of ShockHugoniot."""
    if chosen is None:
        return (math.nan,) * 10
    e0, v0, p0 = reference
    t, runs, curvature = chosen
    nodes = np.array([r.temperature for r in runs])
    value, slope = _weights(nodes, t)
    h, p = np.array([r.means for r in runs]).T
    pressure, rise = float(value @ p), float(slope @ p)
    steep = float(slope @ h)
    # to first order the temperature moves by -sum(value dh) / steep, and the
    # pressure by sum(value dp) + rise dT: for each run the error of the mean
    # of one series, whose correlations are then in it; the runs independent
    of_t, of_p = 0.0, 0.0
    for r, w in zip(runs, value):
        of_t += (w * r.distance_error / steep) ** 2
        of_p += (w * _error(r.pressure - rise / steep * r.distance)[0]) ** 2
    t_error, p_error = math.sqrt(of_t), math.sqrt(of_p)
    energy = e0 + 0.5 * (pressure + p0) / _GPA * (v0 - volume)
    shock = particle = shock_error = particle_error = math.nan
    strain, jump = 1.0 - volume / v0, (pressure - p0) / _GPA
    if strain > 0.0 and jump > 0.0:  # a compression
        density = mass * units.AMU_A2_PER_PS2_TO_EV / v0
        shock = math.sqrt(jump / (density * strain))
        particle = shock * strain
        part = 0.5 * p_error / _GPA / jump
        shock_error, particle_error = shock * part, particle * part
    return (t, t_error, pressure, p_error, energy, shock, shock_error, particle,
            particle_error, curvature)  # fmt: skip


def _table(names: list, states: list[_Run]) -> pl.DataFrame:
    """The table of the runs, in their order."""
    return pl.DataFrame(
        {
            "phase": pl.Series(names, dtype=pl.String),
            "volume": [r.volume for r in states],
            "temperature": [r.temperature for r in states],
            "pressure": [r.means[1] for r in states],
            "pressure_error": [_error(r.pressure)[0] for r in states],
            "energy": [float(r.energy.mean()) for r in states],
            "energy_error": [_error(r.energy)[0] for r in states],
            "distance": [r.means[0] for r in states],
            "distance_error": [r.distance_error for r in states],
            "kinetic_missing": [r.missing for r in states],
            "correlation_time": [r.time for r in states],
        }
    )
