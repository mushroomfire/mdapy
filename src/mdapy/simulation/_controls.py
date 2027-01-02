# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Controls of a molecular dynamics run: what is done to groups of atoms,
each a boolean mask over the atoms of the system, during one run."""

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np

from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter


def _mask(mask: Any) -> np.ndarray:
    out = np.asarray(mask)
    if out.dtype != bool or out.ndim != 1:
        raise InvalidParameter("a group must be an (N,) bool mask over the atoms")
    return out.copy()


def _vector(value: Any, name: str) -> np.ndarray:
    out = np.asarray(value, dtype=float)
    if out.shape != (3,) or not np.isfinite(out).all():
        raise InvalidParameter(f"{name} must be three finite numbers, not {value!r}")
    return out


def _name(name: Any) -> str | None:
    if name is None:
        return None
    if not isinstance(name, str) or not name.isidentifier():
        raise InvalidParameter(f"name must be a word, not {name!r}")
    return name


class Hold:
    """Atoms kept still along some directions for a run: their velocities
    there are zero and their forces do nothing, as a ``movable`` column that
    is False there. A barostat or a ``Deform`` carries them with the box.

    Parameters
    ----------
    mask : numpy.ndarray
        (N,) bool, the atoms held.
    directions : str, optional
        The axes of the system along which they are held, any of "x", "y"
        and "z". Default "xyz", still.
    """

    def __init__(self, mask: Any, *, directions: str = "xyz"):
        self.mask = _mask(mask)
        if (
            not isinstance(directions, str)
            or not directions
            or any(c not in "xyz" for c in directions)
            or len(set(directions)) != len(directions)
        ):
            raise InvalidParameter(
                f"directions must be some of x, y and z, not {directions!r}"
            )
        self.directions = directions

    @property
    def axes(self) -> np.ndarray:
        """(3,) bool, the axes held."""
        return np.array([c in self.directions for c in "xyz"])

    def __repr__(self) -> str:
        return f"Hold({int(self.mask.sum())} atoms, directions={self.directions!r})"


class Move:
    """Atoms moved together at a velocity for a run, whatever the forces on
    them: a rigid part that drives the rest, such as a wall that shears a
    crystal or a piston. The force the rest of the atoms exert on the group
    is recorded.

    Parameters
    ----------
    mask : numpy.ndarray
        (N,) bool, the atoms moved.
    velocity : (float64, float64, float64)
        Their velocity in Å/ps, in the axes of the system.
    name : str, optional
        With a name, ``thermo`` records ``<name>_force``, the force of the
        potential on the group in eV/Å. Default None, recording none.
    """

    def __init__(self, mask: Any, velocity: Any, *, name: str | None = None):
        self.mask = _mask(mask)
        self.velocity = _vector(velocity, "velocity")
        self.name = _name(name)

    def __repr__(self) -> str:
        return (
            f"Move({int(self.mask.sum())} atoms, velocity={self.velocity.tolist()!r}, "
            f"name={self.name!r})"
        )


class AddForce:
    """A force added to each atom of a group for a run, as LAMMPS's fix
    addforce: a load on a part of the system.

    Parameters
    ----------
    mask : numpy.ndarray
        (N,) bool, the atoms pushed.
    force : (float64, float64, float64)
        The force on each in eV/Å, in the axes of the system.
    """

    def __init__(self, mask: Any, force: Any):
        self.mask = _mask(mask)
        self.force = _vector(force, "force")

    def __repr__(self) -> str:
        return f"AddForce({int(self.mask.sum())} atoms, force={self.force.tolist()!r})"


class Langevin:
    """A Langevin thermostat on a group of atoms for a run, friction and
    random forces on them alone: a heat bath, such as the source and the
    sink of heat that flows through a crystal, or the borders that take up
    the heat of a cascade. With a name, ``thermo`` records the heat it gave
    the group since the run began.

    Parameters
    ----------
    mask : numpy.ndarray
        (N,) bool, the atoms of the bath.
    temperature : float64 or (float64, float64)
        Its temperature in K, positive, or its values at the start and the
        end of the run.
    damping : float64, optional
        Its damping time in ps, positive. Default 100 time steps.
    seed : int32, optional
        Seed of its random forces, positive; unpredictable when None. In
        MDAPY's dynamics the runs of one MolecularDynamics with a seed draw
        one sequence of random numbers, each run going on where the last
        with that seed stopped; in LAMMPS each later run with a seed draws
        other numbers than the runs before.
    name : str, optional
        With a name, ``thermo`` records ``<name>_energy``, the heat in eV
        the bath gave the group since the run began, negative when it took
        heat away. Default None, recording none.
    """

    def __init__(
        self,
        mask: Any,
        temperature: Any,
        *,
        damping: float | None = None,
        seed: int | None = None,
        name: str | None = None,
    ):
        self.mask = _mask(mask)
        values = np.atleast_1d(np.asarray(temperature, dtype=float))
        if values.size == 1:
            values = np.repeat(values, 2)
        if (
            values.shape != (2,)
            or not (values > 0).all()
            or not np.isfinite(values).all()
        ):
            raise InvalidParameter(
                f"temperature must be positive, or (start, stop), not {temperature!r}"
            )
        self.temperature = (float(values[0]), float(values[1]))
        if damping is not None and not (np.isfinite(damping) and damping > 0):
            raise InvalidParameter(f"damping must be positive, not {damping!r}")
        self.damping = None if damping is None else float(damping)
        if seed is not None and (
            isinstance(seed, bool) or int(seed) != seed or seed < 1
        ):
            raise InvalidParameter(f"seed must be a positive integer, not {seed!r}")
        self.seed = None if seed is None else int(seed)
        self.name = _name(name)

    def __repr__(self) -> str:
        first, last = self.temperature
        heat = f"{first!r} K" if first == last else f"{first!r} to {last!r} K"
        return (
            f"Langevin({int(self.mask.sum())} atoms, {heat}, damping={self.damping!r}, "
            f"seed={self.seed!r}, name={self.name!r})"
        )


class Deform:
    """The box deformed at constant rates for a run: stretched, compressed or
    sheared, the atoms carried with it, as LAMMPS's fix deform with erate
    or trate, remap x. With a barostat, the barostat holds the pressure of
    the lengths the deformation leaves: a crystal stretched along x at zero
    pressure along y and z.

    Parameters
    ----------
    xx, yy, zz : float64, optional
        Strain rates of the lengths of the box along x, y and z, in 1/ps;
        positive stretches. Default 0, the length left.
    yz, xz, xy : float64, optional
        Shear strain rates in 1/ps: the tilt yz grows by the rate times the
        length along z at the start, every ps, xz the same, and xy by the
        rate times the length along y. Default 0.
    kind : {"engineering", "true"}, optional
        Of the lengths: growing by the rate times their length at the start
        every ps (LAMMPS erate), or by the rate times their length now (trate,
        exponentially). Default "engineering".
    """

    def __init__(
        self,
        *,
        xx: float = 0.0,
        yy: float = 0.0,
        zz: float = 0.0,
        yz: float = 0.0,
        xz: float = 0.0,
        xy: float = 0.0,
        kind: str = "engineering",
    ):
        rates = np.array([xx, yy, zz, yz, xz, xy], dtype=float)
        if not np.isfinite(rates).all():
            raise InvalidParameter("the strain rates must be finite")
        if not rates.any():
            raise InvalidParameter("a deformation needs a strain rate that is not zero")
        if kind not in ("engineering", "true"):
            raise InvalidParameter(f"kind must be engineering or true, not {kind!r}")
        self.rates = rates
        self.kind = kind

    def _periodic(self, pbc: np.ndarray) -> None:
        """Refuses rates on lengths that are not periodic, and tilts across
        them (yz and xz across z, xy across y)."""
        needs = np.array([pbc[0], pbc[1], pbc[2], pbc[2], pbc[2], pbc[1]])
        if (self.rates[~needs] != 0.0).any():
            raise InvalidParameter(
                "a deformation changes periodic lengths only, and tilts across them"
            )

    def __repr__(self) -> str:
        names = ("xx", "yy", "zz", "yz", "xz", "xy")
        rates = ", ".join(f"{n}={r!r}" for n, r in zip(names, self.rates.tolist()) if r)
        return f"Deform({rates}, kind={self.kind!r})"


class AdaptiveTimestep:
    """The time step of a run set by the fastest atom, as LAMMPS's fix
    dt/reset: at the start of the run and every ``every`` steps, the largest
    step in which no atom moves more than ``max_distance``, by its velocity
    and its force, within the bounds; for the collisions of a cascade, whose
    atoms start fast and slow down.

    Parameters
    ----------
    max_distance : float64
        The largest distance an atom moves in a step, in Å, positive.
    min_timestep : float64, optional
        The smallest time step in ps, positive, less than the largest.
        Default None, no bound.
    max_timestep : float64, optional
        The largest time step in ps, positive. Default None, the time step
        of ``MolecularDynamics``.
    every : int32, optional
        Steps between the settings of the time step, positive. Default 1.
    """

    def __init__(
        self,
        max_distance: float,
        *,
        min_timestep: float | None = None,
        max_timestep: float | None = None,
        every: int = 1,
    ):
        def positive(value: Any, name: str) -> float:
            if isinstance(value, bool) or not (np.isfinite(value) and float(value) > 0):
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
            return float(value)

        self.max_distance = positive(max_distance, "max_distance")
        self.min_timestep = (
            None if min_timestep is None else positive(min_timestep, "min_timestep")
        )
        self.max_timestep = (
            None if max_timestep is None else positive(max_timestep, "max_timestep")
        )
        if (
            self.min_timestep is not None
            and self.max_timestep is not None
            and self.min_timestep >= self.max_timestep
        ):
            raise InvalidParameter("min_timestep must be less than max_timestep")
        if isinstance(every, bool) or int(every) != every or every < 1:
            raise InvalidParameter(f"every must be a positive integer, not {every!r}")
        self.every = int(every)

    def __repr__(self) -> str:
        return (
            f"AdaptiveTimestep(max_distance={self.max_distance!r}, "
            f"min_timestep={self.min_timestep!r}, "
            f"max_timestep={self.max_timestep!r}, every={self.every!r})"
        )


def smoothstep(t: float) -> float:
    """The switching function of LAMMPS's fix ti/spring with function 2,
    from 0 at t = 0 to 1 at t = 1 with zero slopes at both ends."""
    t2 = t * t
    return (
        (70.0 * t2 * t2 - 315.0 * t2 * t + 540.0 * t2 - 420.0 * t + 126.0) * t2 * t2 * t
    )


class Switch:
    """The potential of a run turned into another along the run, for
    thermodynamic integration: the forces and the energy of (1 − λ) times
    the potential plus λ times the target, λ going from ``start`` to
    ``stop`` by the switching function of LAMMPS's fix ti/spring, whose
    slope is zero at both ends, or staying at ``start`` when the two are
    equal. With a name, ``thermo`` records ``<name>_lambda`` and
    ``<name>_difference``, the energy of the target minus that of the
    potential, whose integral over λ is the difference of their free
    energies.

    Parameters
    ----------
    target : Calculator or None
        The other interaction, such as ``Springs`` or ``UhlenbeckFord``;
        None for none, the ideal gas.
    start : float64, optional
        λ at the start of the run, from 0 to 1. Default 0.
    stop : float64, optional
        λ at the end of the run, from 0 to 1. Default 1.
    name : str, optional
        With a name, ``thermo`` records λ and the difference of the
        energies. Default None, recording none.
    """

    def __init__(
        self,
        target: Any,
        *,
        start: float = 0.0,
        stop: float = 1.0,
        name: str | None = None,
    ):
        from mdapy.calculators._base import Calculator

        if target is not None and not isinstance(target, Calculator):
            raise InvalidParameter(
                f"target must be a calculator or None, not {target!r}"
            )
        for value, what in ((start, "start"), (stop, "stop")):
            if isinstance(value, bool) or not (0.0 <= float(value) <= 1.0):
                raise InvalidParameter(f"{what} must be from 0 to 1, not {value!r}")
        self.target = target
        self.start = float(start)
        self.stop = float(stop)
        self.name = _name(name)

    def weight(self, fraction: float) -> float:
        """λ when this fraction of the run is done."""
        if self.start == self.stop:
            return self.start
        return self.start + (self.stop - self.start) * smoothstep(fraction)

    def __repr__(self) -> str:
        return (
            f"Switch({self.target!r}, start={self.start!r}, stop={self.stop!r}, "
            f"name={self.name!r})"
        )


class Wall:
    """A flat wall across an axis that reflects the atoms that pass it, still
    or moving at a constant velocity: a momentum mirror that a crystal hits,
    or a piston that drives a shock into it, as LAMMPS's fix wall/reflect
    and fix wall/piston. After the atoms move in a step, an atom past the
    wall is put back by as much and its velocity across the wall becomes
    2 u - v, u that of the wall.

    Parameters
    ----------
    axis : {"x", "y", "z"}, optional
        The axis of the system the wall is across; the periodic vectors of
        the box must be normal to it. Default "z".
    side : {"low", "high"}, optional
        The atoms are kept above the wall ("low") or below it ("high").
        Default "low".
    position : float64, optional
        The coordinate of the wall along the axis at the start of the run in
        Å. Default None, the face of the box on that side at the start of
        the run.
    velocity : float64, optional
        The velocity of the wall along the axis in Å/ps; positive moves it
        along the axis. Default 0, a still wall. In LAMMPS a wall moves on
        the low side of z only, up z.
    """

    def __init__(
        self,
        axis: str = "z",
        *,
        side: str = "low",
        position: float | None = None,
        velocity: float = 0.0,
    ):
        if not isinstance(axis, str) or axis not in ("x", "y", "z"):
            raise InvalidParameter(f"axis must be x, y or z, not {axis!r}")
        if side not in ("low", "high"):
            raise InvalidParameter(f"side must be low or high, not {side!r}")
        if position is not None and not np.isfinite(position):
            raise InvalidParameter(f"position must be finite, not {position!r}")
        if isinstance(velocity, bool) or not np.isfinite(velocity):
            raise InvalidParameter(f"velocity must be finite, not {velocity!r}")
        self.axis = axis
        self.side = side
        self.position = None if position is None else float(position)
        self.velocity = float(velocity)

    @property
    def _sign(self) -> float:
        """+1 for a wall that keeps the atoms above it, -1 below."""
        return 1.0 if self.side == "low" else -1.0

    @property
    def _normal(self) -> np.ndarray:
        """(3,) the unit vector into the side the atoms are kept on."""
        out = np.zeros(3)
        out["xyz".index(self.axis)] = self._sign
        return out

    def _start(self, matrix: np.ndarray, origin: np.ndarray, pbc: Any) -> float:
        """The coordinate of the wall at the start in a box of the system:
        its position, or the face of the box on its side. Refuses a box with
        a periodic vector that is not normal to the axis, across which the
        wall would cut its images."""
        k = "xyz".index(self.axis)
        for vector, periodic in zip(matrix, pbc):
            if periodic and abs(vector[k]) > 1e-9 * np.linalg.norm(vector):
                raise InvalidParameter(
                    f"a wall across {self.axis} needs a box whose periodic vectors "
                    f"are normal to {self.axis}"
                )
        if self.position is not None:
            return self.position
        cube = np.array([[i, j, m] for i in (0, 1) for j in (0, 1) for m in (0, 1)])
        corners = origin + cube @ matrix
        return float(corners[:, k].min() if self.side == "low" else corners[:, k].max())

    def __repr__(self) -> str:
        return (
            f"Wall(axis={self.axis!r}, side={self.side!r}, position={self.position!r}, "
            f"velocity={self.velocity!r})"
        )


class Indenter:
    """A virtual indenter that pushes the atoms out of it, as LAMMPS's fix
    indent: an atom at a distance r inside a sphere or a cylinder of radius R
    feels K (R - r)^2 away from it, and one past a plane K d^2 back across
    it, d how far past. Still or moving at a constant velocity; with a name,
    ``thermo`` records the force of the atoms on it and its energy.

    Parameters
    ----------
    shape : {"sphere", "cylinder", "plane"}, optional
        A sphere, a cylinder along ``axis``, or the region beyond a plane
        across ``axis``. Default "sphere".
    center : (3,) float64, optional
        The center of the sphere, or a point on the axis of the cylinder, at
        the start of the run in Å; for a sphere and a cylinder.
    radius : float64, optional
        The radius of the sphere or of the cylinder in Å, not negative; for
        a sphere and a cylinder.
    axis : {"x", "y", "z"}, optional
        The axis of the cylinder, or that across the plane.
    position : float64, optional
        The coordinate of the plane along its axis at the start of the run in
        Å; for a plane.
    side : str, optional
        For a sphere or a cylinder "out", pushing the atoms out of it, or
        "in", keeping them inside (default "out"); for a plane the side it
        fills, "low" or "high".
    stiffness : float64, optional
        K in eV/Å³, not negative. Default 10.
    velocity : (3,) float64 or float64, optional
        The velocity of the center in Å/ps, or of the plane along its axis.
        Default None, still.
    name : str, optional
        Records ``<name>_force``, (3,) the force of the atoms on the
        indenter in eV/Å, and ``<name>_energy`` in eV.
    """

    def __init__(
        self,
        shape: str = "sphere",
        *,
        center: Any = None,
        radius: float | None = None,
        axis: str | None = None,
        position: float | None = None,
        side: str | None = None,
        stiffness: float = 10.0,
        velocity: Any = None,
        name: str | None = None,
    ):
        if shape not in ("sphere", "cylinder", "plane"):
            raise InvalidParameter(
                f"shape must be sphere, cylinder or plane, not {shape!r}"
            )
        if isinstance(stiffness, bool) or not (
            np.isfinite(stiffness) and stiffness >= 0
        ):
            raise InvalidParameter(
                f"stiffness must be a number not negative, not {stiffness!r}"
            )
        self.shape = shape
        self.stiffness = float(stiffness)
        self.name = _name(name)
        if shape == "plane":
            if axis not in ("x", "y", "z"):
                raise InvalidParameter(f"a plane needs an axis x, y or z, not {axis!r}")
            if position is None or not np.isfinite(position):
                raise InvalidParameter(
                    f"a plane needs a finite position, not {position!r}"
                )
            if side not in ("low", "high"):
                raise InvalidParameter(
                    f"a plane needs a side low or high, not {side!r}"
                )
            if center is not None or radius is not None:
                raise InvalidParameter(
                    "a plane takes a position, not a center or radius"
                )
            velocity = 0.0 if velocity is None else velocity
            if (
                isinstance(velocity, bool)
                or np.ndim(velocity)
                or not np.isfinite(velocity)
            ):
                raise InvalidParameter(
                    f"the velocity of a plane is one number, not {velocity!r}"
                )
            self.axis, self.position, self.side = axis, float(position), side
            self.center, self.radius = None, None
            self.velocity = float(velocity)
            return
        if shape == "cylinder" and axis not in ("x", "y", "z"):
            raise InvalidParameter(f"a cylinder needs an axis x, y or z, not {axis!r}")
        if shape == "sphere" and axis is not None:
            raise InvalidParameter("a sphere takes no axis")
        if position is not None:
            raise InvalidParameter(f"a {shape} takes a center, not a position")
        if center is None:
            raise InvalidParameter(f"a {shape} needs a center")
        if (
            radius is None
            or isinstance(radius, bool)
            or not (np.isfinite(radius) and radius >= 0)
        ):
            raise InvalidParameter(
                f"radius must be a number not negative, not {radius!r}"
            )
        side = "out" if side is None else side
        if side not in ("out", "in"):
            raise InvalidParameter(f"side must be out or in, not {side!r}")
        self.axis, self.position, self.side = axis, None, side
        self.center = _vector(center, "center")
        self.radius = float(radius)
        still = velocity is None
        self.velocity = _vector((0.0, 0.0, 0.0) if still else velocity, "velocity")

    @property
    def moving(self) -> bool:
        return bool(np.any(self.velocity != 0.0))

    def _at(self, time: float) -> Any:
        """The center, or the position of the plane, after a time in ps."""
        if self.shape == "plane":
            return self.position + self.velocity * time
        return self.center + self.velocity * time

    def __repr__(self) -> str:
        where = (
            f"axis={self.axis!r}, position={self.position!r}"
            if self.shape == "plane"
            else f"center={self.center.tolist()!r}, radius={self.radius!r}"
            + (f", axis={self.axis!r}" if self.axis else "")
        )
        velocity = self.velocity if self.shape == "plane" else self.velocity.tolist()
        return (
            f"Indenter({self.shape!r}, {where}, side={self.side!r}, "
            f"stiffness={self.stiffness!r}, velocity={velocity!r}, name={self.name!r})"
        )


class ElectronicStopping:
    """Electronic stopping for a run: each atom fast enough slowed by a
    friction force against its velocity, F = -S_e(E) v / |v|, its stopping
    power at its kinetic energy E, the energy it loses to the electrons per
    unit length, as LAMMPS's fix electron/stopping. ``thermo`` records
    ``electronic_loss``, the energy in eV the atoms lost to the electrons
    since the run began, the sum over the steps of S_e |v| dt.

    Parameters
    ----------
    stopping : mapping
        For each element of the atoms, (energies, values): the kinetic
        energies in eV, positive and ascending, the same for every element,
        and the stopping power in eV/Å at each, as SRIM tabulates it; linear
        in between. An atom slower than the first energy feels none; one faster
        than the last stops the run.
    min_energy : float64, optional
        The kinetic energy in eV below which an atom feels none. Default
        10.
    min_neighbors : int32, optional
        The neighbors an atom needs within the cutoff of the potential to
        feel it, so that atoms that left the material feel none. Default 1.
    mask : numpy.ndarray, optional
        (N,) bool, the atoms that may feel it. Default every atom.
    """

    def __init__(
        self,
        stopping: Any,
        *,
        min_energy: float = 10.0,
        min_neighbors: int = 1,
        mask: Any = None,
    ):
        if not isinstance(stopping, dict) or not stopping:
            raise InvalidParameter(
                "stopping must map each element to (energies, values)"
            )
        energies = None
        self.stopping = {}
        for element, table in stopping.items():
            try:
                grid, values = (np.asarray(a, dtype=float) for a in table)
            except (TypeError, ValueError):
                raise InvalidParameter(
                    f"the stopping of {element} must be (energies, values)"
                ) from None
            if (
                grid.ndim != 1
                or grid.shape != values.shape
                or len(grid) < 2
                or not (np.isfinite(grid).all() and np.isfinite(values).all())
                or not (np.diff(grid) > 0).all()
                or grid[0] <= 0
                or (values < 0).any()
            ):
                raise InvalidParameter(
                    f"the stopping of {element} needs two or more positive ascending "
                    "energies and as many values that are not negative"
                )
            if energies is None:
                energies = grid
            elif not np.array_equal(grid, energies):
                raise InvalidParameter(
                    "the stopping of every element must be at the same energies"
                )
            grid.flags.writeable = values.flags.writeable = False
            self.stopping[str(element)] = values
        energies.flags.writeable = False
        self.energies = energies
        if not (np.isfinite(min_energy) and min_energy >= 0):
            raise InvalidParameter(
                f"min_energy must not be negative, not {min_energy!r}"
            )
        self.min_energy = float(min_energy)
        if isinstance(min_neighbors, bool) or int(min_neighbors) != min_neighbors or (
            min_neighbors < 0
        ):  # fmt: skip
            raise InvalidParameter(
                f"min_neighbors must be an integer that is not negative, not "
                f"{min_neighbors!r}"
            )
        self.min_neighbors = int(min_neighbors)
        self.mask = None if mask is None else _mask(mask)

    @classmethod
    def read(cls, path: Any, elements: Any, **options: Any) -> "ElectronicStopping":
        """The stopping of a table of LAMMPS's fix electron/stopping: a line
        for each energy in eV, followed by the stopping power in eV/Å of each
        element in turn; lines from # on are comments.

        Parameters
        ----------
        path : str or os.PathLike
            The file.
        elements : sequence of str
            The element of each column after the energy.
        **options
            min_energy, min_neighbors and mask, as ElectronicStopping takes
            them.

        Returns
        -------
        ElectronicStopping
            The stopping of the table.

        Raises
        ------
        InvalidParameter
            For a file that cannot be read, or not a column for each element.
        """
        elements = [str(e) for e in elements]
        try:
            table = np.loadtxt(path, comments="#", ndmin=2)
        except (OSError, ValueError) as error:
            raise InvalidParameter(f"cannot read the stopping table: {error}") from None
        if table.shape[1] != len(elements) + 1:
            raise InvalidParameter(
                f"the stopping table has {table.shape[1] - 1} columns after the "
                f"energies, not one for each of {len(elements)} elements"
            )
        return cls(
            {e: (table[:, 0], table[:, k + 1]) for k, e in enumerate(elements)},
            **options,
        )

    def __repr__(self) -> str:
        span = f"{float(self.energies[0])!r} to {float(self.energies[-1])!r} eV"
        return (
            f"ElectronicStopping({sorted(self.stopping)}, {span}, "
            f"min_energy={self.min_energy!r}, min_neighbors={self.min_neighbors})"
        )


def _property(value: Any, name: str, unit: str, positive: bool) -> Any:
    """A coefficient of the electrons: a number, or (temperatures, values) a
    table of two or more ascending positive temperatures."""
    least = "positive" if positive else "not negative"
    if isinstance(value, str):
        raise InvalidParameter(
            f"{name} must be a number in {unit} or (temperatures, values)"
        )
    if np.ndim(value) == 0:
        number = float(value)
        if not (np.isfinite(number) and (number > 0 if positive else number >= 0)):
            raise InvalidParameter(f"{name} must be {least}, in {unit}, not {value!r}")
        return number
    try:
        temperatures, values = (np.array(a, dtype=float) for a in value)
    except (TypeError, ValueError):
        raise InvalidParameter(
            f"{name} must be a number in {unit} or (temperatures, values)"
        ) from None
    if (
        temperatures.ndim != 1
        or temperatures.shape != values.shape
        or len(temperatures) < 2
        or not (np.isfinite(temperatures).all() and np.isfinite(values).all())
        or not (np.diff(temperatures) > 0).all()
        or temperatures[0] <= 0
        or not ((values > 0).all() if positive else (values >= 0).all())
    ):
        raise InvalidParameter(
            f"the table of {name} needs two or more positive ascending temperatures "
            f"and as many values that are {least}"
        )
    temperatures.flags.writeable = values.flags.writeable = False
    return temperatures, values


class TwoTemperature:
    """The electrons of a metal as a second system for a run, the
    two-temperature model of LAMMPS's fix ttm: their temperature on a grid of
    cells over the box, heat that diffuses between the cells, and heat that
    each cell exchanges with the atoms in it, which feel friction and random
    forces of its temperature. Only the cells with atoms hold electrons, so
    that the box may hold vacuum: no heat crosses it, and the cells the
    atoms move into or leave gain or lose their electrons, whose energy is
    kept. With an ElectronicStopping in the same run, the energy each atom
    loses to it goes to the electrons of its cell. ``thermo`` records
    ``electron_temperature``, the mean over the cells with electrons in K,
    and ``electron_energy``, the energy of the electrons in eV;
    ``MolecularDynamics.electron_temperatures`` holds the grid.

    Parameters
    ----------
    cells : (int32, int32, int32)
        The cells along the three vectors of the box.
    heat_capacity : float64 or (numpy.ndarray, numpy.ndarray)
        The heat capacity of the electrons per volume in J/(m³ K),
        positive; or (temperatures, values), (M,) float64 each: positive
        ascending temperatures in K and the heat capacity at each, linear in
        between and the first or the last value beyond them.
    conductivity : float64 or (numpy.ndarray, numpy.ndarray)
        The thermal conductivity of the electrons in W/(m K), not negative;
        or a table of it, as heat_capacity.
    coupling : float64 or (numpy.ndarray, numpy.ndarray)
        The electron–phonon coupling in W/(m³ K), positive: the heat that
        goes from the electrons to the atoms per volume, time and degree of
        difference between their temperatures; or a table of it with the
        temperature of the electrons, as heat_capacity.
    temperature : float64 or numpy.ndarray, optional
        The temperature of the electrons at the start in K, positive: one
        value, or (nx, ny, nz) float64, one for each cell, those of the
        cells without atoms not used. Default None, the grid the last run
        left.
    density : float64, optional
        The atoms of the material per volume in 1/Å³, positive: the
        coupling is that of this density, and a cell holds electrons from a
        tenth of its atoms. Default None, that of the atoms in the cells
        they fill at the start, kept by the runs that go on from the grid of
        the last.
    mask : numpy.ndarray, optional
        (N,) bool, the atoms coupled to the electrons. Default every atom.
    seed : int32, optional
        Seed of the random forces, positive; unpredictable when None. In
        MDAPY's dynamics the runs of one MolecularDynamics with a seed draw
        one sequence of random numbers, each run going on where the last
        with that seed stopped; in LAMMPS each later run with a seed draws
        other numbers than the runs before.
    """

    def __init__(
        self,
        cells: Any,
        heat_capacity: Any,
        conductivity: Any,
        coupling: Any,
        *,
        temperature: Any = None,
        density: float | None = None,
        mask: Any = None,
        seed: int | None = None,
    ):
        counts = np.asarray(cells)
        if (
            counts.shape != (3,)
            or counts.dtype.kind not in "iu"
            or not (counts >= 1).all()
        ):
            raise InvalidParameter(
                f"cells must be three positive integers, not {cells!r}"
            )
        self.cells = tuple(int(c) for c in counts)
        self.heat_capacity = _property(heat_capacity, "heat_capacity", "J/(m³ K)", True)
        self.conductivity = _property(conductivity, "conductivity", "W/(m K)", False)
        self.coupling = _property(coupling, "coupling", "W/(m³ K)", True)
        if temperature is not None:
            values = np.array(temperature, dtype=float)
            if values.ndim == 0:
                values = np.full(self.cells, float(values))
            if (
                values.shape != self.cells
                or not np.isfinite(values).all()
                or not (values > 0).all()
            ):
                raise InvalidParameter(
                    f"temperature must be positive, one value or one for each of the "
                    f"{self.cells} cells"
                )
            values.flags.writeable = False
            temperature = values
        self.temperature = temperature
        if density is not None:
            if (
                isinstance(density, (str, bool))
                or np.ndim(density) != 0
                or not (np.isfinite(density) and density > 0)
            ):
                raise InvalidParameter(
                    f"density must be positive, in atoms per Å³, not {density!r}"
                )
            density = float(density)
        self.density = density
        self.mask = None if mask is None else _mask(mask)
        if seed is not None and (
            isinstance(seed, bool) or int(seed) != seed or seed < 1
        ):
            raise InvalidParameter(f"seed must be a positive integer, not {seed!r}")
        self.seed = None if seed is None else int(seed)

    @property
    def tables(self) -> bool:
        """Whether a coefficient changes with the temperature."""
        return not (
            isinstance(self.heat_capacity, float)
            and isinstance(self.conductivity, float)
            and isinstance(self.coupling, float)
        )

    def __repr__(self) -> str:
        def shown(value: Any) -> str:
            if isinstance(value, float):
                return repr(value)
            return f"table of {len(value[0])}"

        atoms = "every atom" if self.mask is None else f"{int(self.mask.sum())} atoms"
        return (
            f"TwoTemperature({self.cells}, heat_capacity={shown(self.heat_capacity)}, "
            f"conductivity={shown(self.conductivity)}, coupling={shown(self.coupling)}, "
            f"density={self.density!r}, {atoms}, seed={self.seed!r})"
        )


class SpinLangevin:
    """A bath for the magnetic moments for a run: the damping of Gilbert,
    which turns each moment toward the field it feels, and random fields
    that keep the moments at a temperature; with ``longitudinal``, a bath
    that changes the sizes of the moments too. The moments are those of the
    potential, a ``mdapy.calculators.SpinHamiltonian`` or any calculator
    that gives ``mforces``. At 0 K the bath only damps, and the moments
    settle into a state of low energy. Without ``precession`` the bath
    alone moves the moments: a way to their averages at the temperature,
    in which the time of the moments means nothing.

    Parameters
    ----------
    temperature : float64 or (float64, float64)
        Its temperature in K, not negative, or its values at the start and
        the end of the run.
    damping : float64
        The damping of Gilbert, a number without unit, positive: 0.01 to
        0.1 for the moments of metals. It may be 0 with ``longitudinal``.
    longitudinal : float64, optional
        The constant of the bath of Ma and Dudarev, Phys. Rev. B 86, 054416
        (2012), positive, in squared Bohr magnetons per eV and ps: each
        moment m, as a vector, moves by this constant times the field
        -dE/dm it feels, with a random motion that keeps it at the
        temperature. The part along the moment changes its size; the part
        across it damps its turn as Gilbert's damping does, by this constant
        times ħ / (g |m|), g = 2.
        Default None: the sizes of the moments stay.
    precession : bool, optional
        Whether the moments precess about their fields. Without, the bath
        alone moves them, with one computation of the potential in a time
        step: for the averages of moments at a temperature, not for how
        they move in time. With ``longitudinal`` the damping is then 0.
        Default True.
    seed : int32, optional
        Seed of its random fields, positive; unpredictable when None. The
        runs of one MolecularDynamics with a seed draw one sequence of
        random numbers, each run going on where the last with that seed
        stopped.
    """

    def __init__(
        self,
        temperature: Any,
        damping: float,
        *,
        longitudinal: float | None = None,
        precession: bool = True,
        seed: int | None = None,
    ):
        values = np.atleast_1d(np.asarray(temperature, dtype=float))
        if values.size == 1:
            values = np.repeat(values, 2)
        if (
            values.shape != (2,)
            or not (values >= 0).all()
            or not np.isfinite(values).all()
        ):
            raise InvalidParameter(
                "temperature must not be negative, or (start, stop), not "
                f"{temperature!r}"
            )
        self.temperature = (float(values[0]), float(values[1]))
        if longitudinal is not None and not (
            isinstance(longitudinal, (int, float, np.number))
            and np.isfinite(longitudinal)
            and longitudinal > 0
        ):
            raise InvalidParameter(
                f"longitudinal must be positive, not {longitudinal!r}"
            )
        self.longitudinal = None if longitudinal is None else float(longitudinal)
        if not (
            np.ndim(damping) == 0
            and np.isfinite(damping)
            and (damping > 0 or (damping == 0 and longitudinal is not None))
        ):
            raise InvalidParameter(
                f"damping must be positive, or 0 with longitudinal, not {damping!r}"
            )
        self.damping = float(damping)
        if not isinstance(precession, (bool, np.bool_)):
            raise InvalidParameter(f"precession must be a bool, not {precession!r}")
        self.precession = bool(precession)
        if not self.precession and self.longitudinal is not None and self.damping:
            raise InvalidParameter(
                "without precession the bath of longitudinal moves the moments "
                f"alone: damping must be 0, not {damping!r}"
            )
        if seed is not None and (
            isinstance(seed, bool) or int(seed) != seed or seed < 1
        ):
            raise InvalidParameter(f"seed must be a positive integer, not {seed!r}")
        self.seed = None if seed is None else int(seed)

    def __repr__(self) -> str:
        first, last = self.temperature
        heat = f"{first!r} K" if first == last else f"{first!r} to {last!r} K"
        sizes = (
            "" if self.longitudinal is None else f", longitudinal={self.longitudinal!r}"
        ) + ("" if self.precession else ", precession=False")
        return (
            f"SpinLangevin({heat}, damping={self.damping!r}{sizes}, seed={self.seed!r})"
        )


def _positive_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise InvalidParameter(f"{what} must be a positive integer, not {value!r}")
    return int(value)


def _temperatures(temperature: Any) -> tuple[float, float] | None:
    """The temperature of a Monte Carlo at the start and the end of a run, from
    one or both; None for that of the thermostat."""
    if temperature is None:
        return None
    values = np.atleast_1d(np.asarray(temperature, dtype=float))
    if values.size == 1:
        values = np.repeat(values, 2)
    if values.shape != (2,) or not (values > 0).all() or not np.isfinite(values).all():
        raise InvalidParameter(
            f"temperature must be positive, or (start, stop), not {temperature!r}"
        )
    return float(values[0]), float(values[1])


def _heat(temperature: tuple[float, float] | None) -> str:
    if temperature is None:
        return "None"
    first, last = temperature
    return f"{first!r} K" if first == last else f"{first!r} to {last!r} K"


class SwapAtoms:
    """Monte Carlo of swaps during a run: every so many steps, atoms of
    different elements trade places, each swap accepted or rejected by the
    change of the potential energy at a temperature, at constant composition.
    The two atoms take their velocities along, so that the kinetic energy and
    the momentum stay, and the forces are computed again. The dynamics
    relaxes the atoms between the swaps. For an EAM, a
    NEP or a MIRAP potential, in MDAPY's dynamics.

    Parameters
    ----------
    every : int32
        Steps between the swaps, positive: they are done at the end of a
        step, first after ``every`` steps of the run.
    swaps : int64
        Number of swaps drawn each time, positive, rounded up to whole
        batches. Fewer are attempted: a swap that overlaps an earlier one of
        its batch is dropped.
    temperature : float64 or (float64, float64), optional
        Temperature of the swaps in K, positive, or its values at the start
        and the end of the run. Default None, that of the thermostat of
        "nvt" or "npt" at the step; "nve" and "nph" need one.
    pairs : sequence of (str, str), optional
        The pairs of elements that trade places, each drawn as often as any
        other. Default every two elements of the atoms that may move.
    mask : numpy.ndarray, optional
        (N,) bool, the places whose atoms may trade. Default all.
    max_distance : float64, optional
        Only atoms closer than this, in Å, where they are when the swaps are
        made, trade places, at most the cutoff of the potential. Every two
        such places are then drawn alike, also when their atoms have nothing
        to swap. Default None, atoms at any distance.
    seed : int32, optional
        Seed of the draws, positive; unpredictable when None. The runs of
        one MolecularDynamics with a seed draw one sequence of random
        numbers, each run going on where the last with that seed stopped.
    name : str, optional
        With a name, ``thermo`` records ``<name>_attempted`` and
        ``<name>_accepted``, the swaps attempted and accepted since the run
        began, and ``<name>_energy``, the potential energy they added in eV;
        with ``max_distance`` also ``<name>_sweeps``, how often each pair of
        neighbors was tried in the mean. Default None, recording none.
    """

    def __init__(
        self,
        *,
        every: int,
        swaps: int,
        temperature: Any = None,
        pairs: Any = None,
        mask: Any = None,
        max_distance: float | None = None,
        seed: int | None = None,
        name: str | None = None,
    ):
        from mdapy.simulation.monte_carlo._swap import _distance_of, _pairs_of

        self.every = _positive_int(every, "every")
        self.swaps = _positive_int(swaps, "swaps")
        self.temperature = _temperatures(temperature)
        self.pairs = _pairs_of(pairs)
        self.mask = None if mask is None else _mask(mask)
        self.max_distance = _distance_of(max_distance)
        self.seed = None if seed is None else _positive_int(seed, "seed")
        self.name = _name(name)

    def __repr__(self) -> str:
        atoms = "every atom" if self.mask is None else f"{int(self.mask.sum())} atoms"
        return (
            f"SwapAtoms({atoms}, every={self.every!r}, swaps={self.swaps!r}, "
            f"temperature={_heat(self.temperature)}, pairs={self.pairs!r}, "
            f"max_distance={self.max_distance!r}, seed={self.seed!r}, "
            f"name={self.name!r})"
        )


class ChangeElements:
    """Monte Carlo of changes of element during a run: every so many steps,
    atoms become of another element at given chemical potentials, the
    semi-grand canonical ensemble, each change accepted or rejected by the
    change of the energy at a temperature. The number of atoms stays, the
    composition does not. The velocities become those of the new masses, with
    the kinetic energy and a total momentum of zero kept, and the forces are
    computed again. The dynamics relaxes the atoms between the changes. For an
    EAM, a NEP or a MIRAP potential, in MDAPY's dynamics.

    Parameters
    ----------
    every : int32
        Steps between the changes, positive: they are done at the end of a
        step, first after ``every`` steps of the run.
    changes : int64
        Number of changes drawn each time, positive, rounded up to whole
        batches. Fewer are attempted: a change that overlaps an earlier one of
        its batch is dropped.
    chemical_potentials : mapping of str to float64
        The elements that atoms change between, at least two, and the chemical
        potential of each in eV. Only differences matter, and a larger one
        gives more atoms of its element. They are whole chemical potentials,
        with the part of the masses, as ``chemical_potential_difference`` and
        ``free_energy`` compute them. Elements without atoms are allowed;
        atoms of other elements stay as they are.
    fractions : mapping of str to float64, optional
        Holds the fraction of these elements near a target, over the places
        that may change; for all elements of ``chemical_potentials`` but one
        at most. Default None, no constraint.
    stiffness : float64, optional
        How strongly the fractions are held, in eV per atom: the energy
        N * stiffness * (x - target)^2 is added for each, N the number of
        places. Needed with ``fractions``.
    temperature : float64 or (float64, float64), optional
        Temperature of the changes in K, positive, or its values at the start
        and the end of the run. Default None, that of the thermostat of
        "nvt" or "npt" at the step; "nve" and "nph" need one.
    mask : numpy.ndarray, optional
        (N,) bool, the atoms that may change. Default all.
    seed : int32, optional
        Seed of the draws, positive; unpredictable when None. The runs of
        one MolecularDynamics with a seed draw one sequence of random
        numbers, each run going on where the last with that seed stopped.
    name : str, optional
        With a name, ``thermo`` records ``<name>_attempted`` and
        ``<name>_accepted``, the changes attempted and accepted since the run
        began, ``<name>_energy``, the potential energy they added in eV, and
        ``<name>_n_<element>``, the number of places with each element; with
        ``fractions`` also ``<name>_mu_<element>``, the chemical potential in eV
        that acts on each constrained element at that number, whose mean is
        the chemical potential at the mean fraction. Default None, recording
        none.
    """

    def __init__(
        self,
        *,
        every: int,
        changes: int,
        chemical_potentials: Mapping[str, float],
        fractions: Mapping[str, float] | None = None,
        stiffness: float | None = None,
        temperature: Any = None,
        mask: Any = None,
        seed: int | None = None,
        name: str | None = None,
    ):
        from mdapy.simulation.monte_carlo._semi_grand import _Ensemble

        self.every = _positive_int(every, "every")
        self.changes = _positive_int(changes, "changes")
        self._ensemble = _Ensemble.of(chemical_potentials, fractions, stiffness)
        self.temperature = _temperatures(temperature)
        self.mask = None if mask is None else _mask(mask)
        self.seed = None if seed is None else _positive_int(seed, "seed")
        self.name = _name(name)

    @property
    def chemical_potentials(self) -> dict[str, float]:
        """The chemical potential of each element in eV."""
        return dict(self._ensemble.potentials)

    @property
    def fractions(self) -> dict[str, float] | None:
        """The targets of the elements that are held, None without."""
        return dict(self._ensemble.fractions) or None

    @property
    def stiffness(self) -> float | None:
        """How strongly they are held, in eV per atom, None without."""
        return self._ensemble.stiffness or None

    def __repr__(self) -> str:
        atoms = "every atom" if self.mask is None else f"{int(self.mask.sum())} atoms"
        return (
            f"ChangeElements({atoms}, every={self.every!r}, changes={self.changes!r}, "
            f"chemical_potentials={self.chemical_potentials!r}, "
            f"fractions={self.fractions!r}, stiffness={self.stiffness!r}, "
            f"temperature={_heat(self.temperature)}, seed={self.seed!r}, "
            f"name={self.name!r})"
        )


class ExchangeAtoms:
    """Grand canonical Monte Carlo during a run: every so many steps, atoms of one
    element come and go at a given chemical potential, as
    ``mdapy.simulation.monte_carlo.grand_canonical_monte_carlo`` lets them, and the
    dynamics moves them and relaxes the others between: hydrogen in a metal,
    segregation, adsorption. The velocities are those of the temperature for the
    atoms that come, and a total momentum of zero stays; the forces are computed
    again. For an EAM, a NEP or a MIRAP potential, in MDAPY's dynamics, in any
    ensemble with a temperature.

    ``thermo`` records ``atoms`` (int64), the number of all atoms. The atoms that come
    are in no group of the run; those held or moved do not go.

    Parameters
    ----------
    element : str
        The element that comes and goes, such as ``"H"``.
    every : int32
        Steps between the rounds, positive: one is done at the end of a step, first
        after ``every`` steps of the run.
    chemical_potential : float64
        The chemical potential of the element in eV: the whole one, with the part of
        the momenta, and with the zero of the energy that the potential has, in
        which an atom alone may have an energy of its own. That of a gas is
        ``gas_chemical_potential``.
    trials : float64, optional
        Mean number of random points at which an atom is tried in a round; every atom
        of the element is tried to leave. Default as many as there are atoms at the
        start of the run.
    min_distance : float64, optional
        An atom closer than this to another neither comes nor goes, in Å, at most
        the cutoff of the potential. Default 1.0.
    temperature : float64 or (float64, float64), optional
        Temperature of the rounds in K, positive, or its values at the start and the
        end of the run. Default None, that of the thermostat of "nvt" or "npt" at the
        step; "nve" and "nph" need one.
    seed : int32, optional
        Seed of the random numbers, positive; unpredictable when None. The runs of
        one MolecularDynamics with a seed draw one sequence of random numbers, each
        run going on where the last with that seed stopped.
    name : str, optional
        With a name, ``thermo`` records ``<name>_n`` (int64), the atoms of the
        element, ``<name>_inserted`` and ``<name>_removed`` (int64), those that came
        and went since the run began, and ``<name>_energy``, the potential energy
        they added in eV. Default None, recording none.
    """

    def __init__(
        self,
        element: str,
        *,
        every: int,
        chemical_potential: float,
        trials: float | None = None,
        min_distance: float = 1.0,
        temperature: Any = None,
        seed: int | None = None,
        name: str | None = None,
    ):
        from mdapy.simulation.monte_carlo import _exchange

        self.element = _exchange._element(element)
        self.every = _positive_int(every, "every")
        self.chemical_potential = _exchange._finite(
            "chemical_potential", chemical_potential
        )
        self.trials = None if trials is None else _exchange._positive("trials", trials)
        self.min_distance = _exchange._positive("min_distance", min_distance)
        self.temperature = _temperatures(temperature)
        self.seed = None if seed is None else _positive_int(seed, "seed")
        self.name = _name(name)

    def __repr__(self) -> str:
        return (
            f"ExchangeAtoms({self.element!r}, every={self.every!r}, "
            f"chemical_potential={self.chemical_potential!r}, trials={self.trials!r}, "
            f"min_distance={self.min_distance!r}, "
            f"temperature={_heat(self.temperature)}, seed={self.seed!r}, "
            f"name={self.name!r})"
        )


class ForceBias:
    """Force-bias Monte Carlo during a run: every so many steps, moves in which
    every atom goes at random, drawn towards the force on it, all accepted, as
    ``mdapy.simulation.monte_carlo.force_bias_monte_carlo`` makes them. The
    velocities, the box and the time stay, and the dynamics goes on from the
    places the moves leave. For any potential in MDAPY's dynamics.

    Parameters
    ----------
    every : int32
        Steps between the moves, positive: they are made at the end of a
        step, first after ``every`` steps of the run.
    moves : int32
        Number of moves each time, positive, each of every atom with one
        computation of the forces.
    max_move : float64
        The longest move along an axis of the lightest atom in Å, positive,
        among the atoms at the start of the run and the elements that a
        ``Deposit``, a ``ChangeElements`` or an ``ExchangeAtoms`` may bring.
        That of an atom of mass m is shorter by the fourth root of the ratio
        of the masses.
    temperature : float64 or (float64, float64), optional
        Temperature of the moves in K, positive, or its values at the start
        and the end of the run. Default None, that of the thermostat of
        "nvt" or "npt" at the step; "nve" and "nph" need one.
    mask : numpy.ndarray, optional
        (N,) bool, the atoms that move. Default all. Atoms held or moved by
        other controls stay in either case.
    seed : int32, optional
        Seed of the draws, positive; unpredictable when None. The runs of
        one MolecularDynamics with a seed draw one sequence of random
        numbers, each run going on where the last with that seed stopped.
    name : str, optional
        With a name, ``thermo`` records ``<name>_energy``, the potential
        energy in eV that the moves added since the run began, and
        ``<name>_sampled_temperature`` in K, the temperature at which atoms
        of a solid near equilibrium feel the forces that the atoms felt after
        the last moves, null before the first. Default None, recording none.
    """

    def __init__(
        self,
        *,
        every: int,
        moves: int,
        max_move: float,
        temperature: Any = None,
        mask: Any = None,
        seed: int | None = None,
        name: str | None = None,
    ):
        self.every = _positive_int(every, "every")
        self.moves = _positive_int(moves, "moves")
        if isinstance(max_move, bool) or not (np.isfinite(max_move) and max_move > 0):
            raise InvalidParameter(f"max_move must be positive, not {max_move!r}")
        self.max_move = float(max_move)
        self.temperature = _temperatures(temperature)
        self.mask = None if mask is None else _mask(mask)
        self.seed = None if seed is None else _positive_int(seed, "seed")
        self.name = _name(name)

    def __repr__(self) -> str:
        atoms = "every atom" if self.mask is None else f"{int(self.mask.sum())} atoms"
        return (
            f"ForceBias({atoms}, every={self.every!r}, moves={self.moves!r}, "
            f"max_move={self.max_move!r}, temperature={_heat(self.temperature)}, "
            f"seed={self.seed!r}, name={self.name!r})"
        )


class Deposit:
    """Atoms that arrive at a surface during a run, for the growth of films,
    sputtering and implantation: every so many steps, atoms start on a plane
    above the surface, normal to z, at random places and move down, and the
    atoms above the plane that move up are taken out. In the ensemble "nve",
    with ``Langevin`` layers that take the heat away.

    ``thermo`` records ``atoms`` (int64), their number, and
    ``MolecularDynamics.departed`` lists those taken out. The atoms that
    arrive are in no group of the run.

    Parameters
    ----------
    elements : str or mapping of str to float64
        The element of the atoms, or the fraction of each element, positive,
        normalized to sum to 1, by which that of each atom is drawn.
    every : int32
        Steps between the arrivals, positive: the first come at the start of
        the run.
    energy : float64 or numpy.ndarray
        The kinetic energy of each atom in eV, positive, or (K,) float64,
        samples of which each atom draws one, all alike.
    atoms : int32, optional
        Atoms that arrive at a time, positive. Default 1.
    angle : float64 or numpy.ndarray, optional
        The angle in degrees between the velocity and the normal, from 0 to
        below 90, or (K,) float64, samples of which each atom draws one, all
        alike, whatever its energy. Default 0, straight down.
    azimuth : float64, optional
        The direction of the velocity in the plane, in degrees from x towards
        y. Default None, drawn for each atom.
    position : float64, optional
        The z of the plane in Å, above every atom. Default None, the upper
        face of the box.
    seed : int32, optional
        Seed of the draws, positive; unpredictable when None. The runs of
        one MolecularDynamics with a seed draw one sequence of random
        numbers, each run going on where the last with that seed stopped.
    name : str, optional
        With a name, ``thermo`` records ``<name>_arrived`` and
        ``<name>_left``, the atoms that arrived and those taken out since the
        run began, and ``<name>_energy``, the energy that both added in eV.
        Default None, recording none.
    """

    def __init__(
        self,
        elements: Any,
        *,
        every: int,
        energy: Any,
        atoms: int = 1,
        angle: Any = 0.0,
        azimuth: float | None = None,
        position: float | None = None,
        seed: int | None = None,
        name: str | None = None,
    ):
        if isinstance(elements, str):
            elements = {elements: 1.0}
        if not isinstance(elements, Mapping) or not elements:
            raise InvalidParameter(
                f"elements must be an element or the fractions of some, not {elements!r}"
            )
        for element, fraction in elements.items():
            if element not in SYMBOLS[1:]:
                raise InvalidParameter(f"unknown element {element!r} in elements")
            if not 0 < fraction < np.inf:
                raise InvalidParameter(f"the fraction of {element} must be positive")
        total = float(sum(elements.values()))
        self.elements = {e: float(f) / total for e, f in elements.items()}

        def whole(value: Any, what: str) -> int:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise InvalidParameter(
                    f"{what} must be a positive integer, not {value!r}"
                )
            return int(value)

        def samples(values: Any, what: str) -> np.ndarray:
            out = np.atleast_1d(np.array(values, dtype=float))
            if out.ndim != 1 or not len(out) or not np.isfinite(out).all():
                raise InvalidParameter(
                    f"{what} must be a finite number or (K,) samples, not {values!r}"
                )
            return out

        self.every = whole(every, "every")
        self.atoms = whole(atoms, "atoms")
        self.energy = samples(energy, "energy")
        if not (self.energy > 0).all():
            raise InvalidParameter("energy must be positive")
        self.angle = samples(angle, "angle")
        if not ((self.angle >= 0) & (self.angle < 90)).all():
            raise InvalidParameter("angle must be from 0 to below 90 degrees")
        for value, what in ((azimuth, "azimuth"), (position, "position")):
            if value is not None and not np.isfinite(value):
                raise InvalidParameter(f"{what} must be finite, not {value!r}")
        self.azimuth = None if azimuth is None else float(azimuth)
        self.position = None if position is None else float(position)
        self.seed = None if seed is None else whole(seed, "seed")
        self.name = _name(name)

    def _drawn(self, u: np.ndarray) -> tuple[str, float, np.ndarray]:
        """The element, the energy and the direction of the velocity of an
        atom, of four random numbers from 0 to below 1."""
        names = list(self.elements)
        below = np.cumsum([self.elements[e] for e in names])
        element = names[min(int(np.searchsorted(below, u[0], "right")), len(names) - 1)]
        energy = float(self.energy[int(u[1] * len(self.energy))])
        angle = np.radians(self.angle[int(u[2] * len(self.angle))])
        turn = 2.0 * np.pi * u[3] if self.azimuth is None else np.radians(self.azimuth)
        along = np.sin(angle)
        return element, energy, np.array(
            [along * np.cos(turn), along * np.sin(turn), -np.cos(angle)]
        )  # fmt: skip

    def __repr__(self) -> str:
        def shown(values: np.ndarray) -> str:
            if len(values) == 1:
                return repr(float(values[0]))
            return f"{len(values)} samples of mean {float(values.mean()):.6g}"

        elements = (
            repr(next(iter(self.elements)))
            if len(self.elements) == 1
            else repr(self.elements)
        )
        return (
            f"Deposit({elements}, every={self.every!r}, energy={shown(self.energy)}, "
            f"atoms={self.atoms!r}, angle={shown(self.angle)}, "
            f"azimuth={self.azimuth!r}, position={self.position!r}, "
            f"seed={self.seed!r}, name={self.name!r})"
        )


class _HeatField:
    """The driving field of homogeneous nonequilibrium molecular dynamics
    (HNEMD) for a run: each atom pushed by the field through its virial, the
    pushes less their mean, so that heat flows along the field; ``thermo``
    records ``heat_flux``, the potential part of the heat flux times the
    volume. The field is in 1/Å, in the axes of the system. convective: each
    atom pushed by the field times its energy less their mean too, and the
    energy each atom carries in the flux (Evans 1982), for atoms of one
    mass."""

    def __init__(self, field: Any, convective: bool = False):
        self.field = _vector(field, "field")
        if not self.field.any():
            raise InvalidParameter("the field must not be zero")
        self.convective = bool(convective)


CONTROLS = (
    Hold,
    Move,
    AddForce,
    Langevin,
    Deform,
    AdaptiveTimestep,
    Switch,
    Wall,
    Indenter,
    ElectronicStopping,
    TwoTemperature,
    SpinLangevin,
    SwapAtoms,
    ChangeElements,
    ExchangeAtoms,
    ForceBias,
    Deposit,
    _HeatField,
)


def of_atoms(controls: tuple, before: np.ndarray, now: np.ndarray) -> tuple:
    """The controls of a run whose masks are of the atoms of the rows before,
    with masks of the atoms of the rows now, some gone and others arrived
    since: those are in no group, but swap, take part in force-bias Monte Carlo
    and feel the electronic stopping."""
    kept = np.isin(before, now)
    arrived = len(now) - int(kept.sum())
    out = []
    for control in controls:
        mask = getattr(control, "mask", None)
        if mask is not None:
            control = copy.copy(control)
            feel = isinstance(control, (SwapAtoms, ForceBias, ElectronicStopping))
            control.mask = np.append(mask[kept], np.full(arrived, feel))
        out.append(control)
    return tuple(out)


def checked(controls: Any, n: int) -> tuple:
    """The controls of a run, checked for n atoms: groups of n atoms, no atom
    both held and moved or moved by two, names that differ."""
    if controls is None:
        return ()
    if isinstance(controls, CONTROLS):
        controls = (controls,)
    out = tuple(controls)
    names = set()
    moved = np.zeros(n, dtype=bool)
    held = np.zeros(n, dtype=bool)
    bathed = np.zeros(n, dtype=bool)
    deforms = adaptive = switches = fields = stopping = spin_baths = 0
    electrons: TwoTemperature | None = None
    trades: SwapAtoms | None = None
    alters: ChangeElements | None = None
    visits: ExchangeAtoms | None = None
    biasing = False
    deposit: Deposit | None = None
    walls: set = set()
    moving_walls = False
    indenters = moving_indenters = 0
    for control in out:
        if not isinstance(control, CONTROLS):
            raise InvalidParameter(
                "a control must be one of Hold, Move, AddForce, Langevin, Deform, "
                "AdaptiveTimestep, Switch, Wall, Indenter, ElectronicStopping, "
                "TwoTemperature, SpinLangevin, SwapAtoms, ChangeElements, "
                "ExchangeAtoms, ForceBias or Deposit, not "
                f"{control!r}"
            )
        if isinstance(control, Deposit):
            if deposit is not None:
                raise InvalidParameter("a run takes one Deposit")
            deposit = control
            if control.name is not None:
                if control.name in names:
                    raise InvalidParameter(f"two controls are named {control.name!r}")
                names.add(control.name)
            continue
        if isinstance(control, ExchangeAtoms):
            if visits is not None:
                raise InvalidParameter("a run takes one ExchangeAtoms")
            visits = control
            if control.name is not None:
                if control.name in names:
                    raise InvalidParameter(f"two controls are named {control.name!r}")
                names.add(control.name)
            continue
        if isinstance(control, SpinLangevin):
            if spin_baths:
                raise InvalidParameter("a run takes one SpinLangevin")
            spin_baths += 1
            continue
        if isinstance(control, (SwapAtoms, ChangeElements)):
            if isinstance(control, SwapAtoms):
                if trades is not None:
                    raise InvalidParameter("a run takes one SwapAtoms")
                trades = control
            else:
                if alters is not None:
                    raise InvalidParameter("a run takes one ChangeElements")
                alters = control
            if control.mask is not None and len(control.mask) != n:
                raise InvalidParameter(
                    f"a group must have one value for each of the {n} atoms"
                )
            if control.name is not None:
                if control.name in names:
                    raise InvalidParameter(f"two controls are named {control.name!r}")
                names.add(control.name)
            continue
        if isinstance(control, ForceBias):
            if biasing:
                raise InvalidParameter("a run takes one ForceBias")
            biasing = True
            if control.mask is not None and len(control.mask) != n:
                raise InvalidParameter(
                    f"a group must have one value for each of the {n} atoms"
                )
            if control.name is not None:
                if control.name in names:
                    raise InvalidParameter(f"two controls are named {control.name!r}")
                names.add(control.name)
            continue
        if isinstance(control, TwoTemperature):
            if electrons is not None:
                raise InvalidParameter("a run takes one TwoTemperature")
            electrons = control
            if control.mask is not None and len(control.mask) != n:
                raise InvalidParameter(
                    f"a group must have one value for each of the {n} atoms"
                )
            continue
        if isinstance(control, Deform):
            if deforms:
                raise InvalidParameter("a run takes one Deform")
            deforms += 1
            continue
        if isinstance(control, AdaptiveTimestep):
            if adaptive:
                raise InvalidParameter("a run takes one AdaptiveTimestep")
            adaptive += 1
            continue
        if isinstance(control, Wall):
            if (control.axis, control.side) in walls:
                raise InvalidParameter(
                    f"two walls on the {control.side} side of {control.axis}"
                )
            walls.add((control.axis, control.side))
            moving_walls = moving_walls or control.velocity != 0.0
            continue
        if isinstance(control, Indenter):
            indenters += 1
            moving_indenters += control.moving
            if control.name is not None:
                if control.name in names:
                    raise InvalidParameter(f"two controls are named {control.name!r}")
                names.add(control.name)
            continue
        if isinstance(control, _HeatField):
            if fields:
                raise InvalidParameter("a run takes one heat field")
            fields += 1
            continue
        if isinstance(control, ElectronicStopping):
            if stopping:
                raise InvalidParameter("a run takes one ElectronicStopping")
            stopping += 1
            if control.mask is not None and len(control.mask) != n:
                raise InvalidParameter(
                    f"a group must have one value for each of the {n} atoms"
                )
            continue
        if isinstance(control, Switch):
            if switches:
                raise InvalidParameter("a run takes one Switch")
            switches += 1
            if control.name is not None:
                if control.name in names:
                    raise InvalidParameter(f"two controls are named {control.name!r}")
                names.add(control.name)
            continue
        if not isinstance(control, Deform) and control.mask.shape != (n,):
            raise InvalidParameter(
                f"the group of {control!r} has {control.mask.size} values, not one "
                f"for each of the {n} atoms"
            )
        if isinstance(control, Move):
            if (moved & control.mask).any() or (held & control.mask).any():
                raise InvalidParameter(
                    "an atom moved by one control is held or moved by another"
                )
            moved |= control.mask
        if isinstance(control, Hold):
            if (moved & control.mask).any():
                raise InvalidParameter(
                    "an atom moved by one control is held or moved by another"
                )
            held |= control.mask
        if isinstance(control, Langevin):
            if (bathed & control.mask).any():
                raise InvalidParameter("an atom is in two Langevin baths")
            bathed |= control.mask
        name = getattr(control, "name", None)
        if name is not None:
            if name in names:
                raise InvalidParameter(f"two controls are named {name!r}")
            names.add(name)
    if (moved & bathed).any():
        raise InvalidParameter("an atom moved by a control is in a Langevin bath")
    if electrons is not None:
        coupled = np.ones(n, dtype=bool) if electrons.mask is None else electrons.mask
        if (coupled & bathed).any():
            raise InvalidParameter(
                "an atom coupled to the electrons is in a Langevin bath"
            )
        if (coupled & moved).any():
            raise InvalidParameter(
                "an atom moved by a control is coupled to the electrons"
            )
        if deforms:
            raise InvalidParameter(
                "a TwoTemperature with a Deform is not supported: the grid of the "
                "electrons needs a box that does not change"
            )
    if deforms and moved.any():
        raise InvalidParameter(
            "atoms moved by a Move with a Deform are not supported: the box would "
            "carry them as well. Atoms held by a Hold go with the box"
        )
    if spin_baths and (switches or fields):
        raise InvalidParameter(
            "a SpinLangevin with a Switch or a heat field is not supported"
        )
    if fields and (switches or deforms or moved.any()):
        raise InvalidParameter(
            "a heat field with a Switch, a Deform or moved atoms is not supported"
        )
    if trades is not None:
        if switches or stopping or fields or electrons is not None:
            raise InvalidParameter(
                "a SwapAtoms with a Switch, an ElectronicStopping, a TwoTemperature "
                "or a heat field is not supported: the swaps know the energy of the "
                "potential alone"
            )
        trading = np.ones(n, dtype=bool) if trades.mask is None else trades.mask
        if (trading & (held | moved)).any():
            raise InvalidParameter(
                "atoms held or moved do not swap: leave them out of the mask of the "
                "SwapAtoms"
            )
    if alters is not None:
        others = (electrons, deposit)
        if switches or stopping or fields or any(c is not None for c in others):
            raise InvalidParameter(
                "a ChangeElements with a Switch, an ElectronicStopping, a "
                "TwoTemperature, a Deposit or a heat field is not supported"
            )
        changing = np.ones(n, dtype=bool) if alters.mask is None else alters.mask
        if (changing & (held | moved)).any():
            raise InvalidParameter(
                "atoms held or moved do not change their element: leave them out of "
                "the mask of the ChangeElements"
            )
    if visits is not None:
        others = (electrons, deposit)
        if (
            switches
            or stopping
            or fields
            or spin_baths
            or walls
            or indenters
            or any(c is not None for c in others)
        ):
            raise InvalidParameter(
                "an ExchangeAtoms with a Switch, an ElectronicStopping, a "
                "TwoTemperature, a SpinLangevin, a Deposit, a Wall, an Indenter or a "
                "heat field is not supported: it knows the energy of the potential "
                "alone"
            )
        if alters is not None and visits.element in alters.chemical_potentials:
            raise InvalidParameter(
                f"atoms of {visits.element} come and go by an ExchangeAtoms and change "
                "their element by a ChangeElements: one of them only"
            )
    if biasing:
        if stopping:
            raise InvalidParameter(
                "a ForceBias with an ElectronicStopping is not supported: the friction of "
                "the electrons is not the force of a potential. Slow the atoms in one "
                "run, then move them in a second run with the ForceBias, or with "
                "mdapy.simulation.monte_carlo.force_bias_monte_carlo"
            )
        if switches or fields or spin_baths or walls or electrons is not None:
            raise InvalidParameter(
                "a ForceBias with a Switch, a TwoTemperature, a SpinLangevin, a Wall or "
                "a heat field is not supported"
            )
    if deposit is not None:
        if (
            switches
            or deforms
            or fields
            or spin_baths
            or electrons is not None
            or ("z", "high") in walls
        ):
            raise InvalidParameter(
                "a Deposit with a Deform, a Switch, a TwoTemperature, a SpinLangevin, "
                "a heat field or a high wall across z is not supported"
            )
        if trades is not None and trades.max_distance is None:
            raise InvalidParameter(
                "a SwapAtoms with a Deposit needs max_distance: without it the atoms "
                "in flight trade places with those of the film"
            )
    if walls and deforms:
        raise InvalidParameter("a wall with a Deform is not supported")
    if indenters and deforms:
        raise InvalidParameter("an indenter with a Deform is not supported")
    if adaptive and moving_indenters:
        raise InvalidParameter(
            "an adaptive time step with a moving indenter is not supported"
        )
    if adaptive and moving_walls:
        raise InvalidParameter(
            "an adaptive time step with a moving wall is not supported"
        )
    if adaptive and deforms:
        raise InvalidParameter("an adaptive time step with a Deform is not supported")
    if adaptive and moved.any():
        raise InvalidParameter(
            "an adaptive time step with moved atoms is not supported"
        )
    return out
