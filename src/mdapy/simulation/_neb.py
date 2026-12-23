# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The minimum energy path between two states by the nudged elastic band,
with the improved tangent of Henkelman and Jónsson (2000) and the climbing
image of Henkelman, Uberuaga and Jónsson (2000), as LAMMPS's neb; with the
box of each image free under a pressure, the generalized solid-state band of
Sheppard et al. (2012); the shifts of whole images, which change no energy,
kept out of the band as by Melander, Laasonen and Jónsson (2015)."""

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mdapy import units
from mdapy.calculators._base import Calculator
from mdapy.core._together import together
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.neighbor import NeighborList
from mdapy.simulation import _domain
from mdapy.simulation._log import _Log, _machine, _on_gpu
from mdapy.simulation._minimize import (
    _FTM2V,
    CELL_MODES,
    _Fire,
    _masses,
    _Neighbors,
    _projector,
    _rows_times,
)

# How the boxes of a band may change: the strains without rotation of minimize.
_STRAINS = tuple(mode for mode in CELL_MODES if mode != "c")

#: How the images between the two states start.
INTERPOLATIONS = ("linear", "idpp")

# the columns of the log: name, format, width
_LOG_COLUMNS = (
    ("step", "{:d}", 10),
    ("max_force", "{:.6e}", 14),
    ("barrier", "{:.8f}", 16),
    ("highest", "{:d}", 8),
    ("max_stress", "{:.6f}", 14),
)

# The image dependent pair potential of Smidstrup et al. (2014): the pairs
# within this distance, in Å, in either state; its band relaxes until no
# force exceeds this, in 1/Å³, or for this many steps.
_IDPP_CUTOFF = 6.0
_IDPP_MAX_FORCE = 0.01
_IDPP_MAX_STEPS = 500


@dataclass(frozen=True)
class NEBResult(Result):
    """The outcome of ``neb``.

    Attributes
    ----------
    images : tuple of System
        The band, the two states first and last, each with a ``forces``
        column and ``energy`` in ``info``: the forces of the calculator, not
        those of the band. With ``cell``, each in its own box, with the
        ``virial`` in ``info`` too, and the final state turned, if its box
        was, to the orientation of the initial state's.
    energies : numpy.ndarray
        (M,) float64 energy of each image in eV; with ``cell``, the enthalpy,
        the energy plus the pressure times the volume.
    distances : numpy.ndarray
        (M,) float64 distance of each image from the first along the band, in
        Å: the sums of the lengths of the steps between images, over all
        atoms; with ``cell``, also over the strain of the box, which counts
        as three atoms. Unless atoms are held, the mean step of the atoms of
        each image, a shift of the whole image, does not count.
    barrier : float64
        Highest energy of the band less that of the first state, in eV.
    highest : int32
        Index of the image of highest energy; with ``climb``, it is on the
        saddle point.
    converged : bool
        Whether no force of the band on an atom of the images between the
        states exceeds ``max_force`` and, with ``cell``, no stress of the
        band on their boxes exceeds ``max_stress``.
    steps : int32
        Number of steps taken.
    max_force : float64
        Largest force of the band on an atom of the images between the
        states, in eV/Å.
    max_stress : float64 or None
        Largest component of the stress of the band on the boxes of the
        images between the states, in GPa; None without ``cell``.
    """

    images: tuple[System, ...]
    energies: np.ndarray
    distances: np.ndarray
    barrier: float
    highest: int
    converged: bool
    steps: int
    max_force: float
    max_stress: float | None = None
    # the slope of the energy along the band at each image, from the forces
    # on all its variables, with a moving box more than those on the atoms,
    # along the steps that the distances measure
    _slopes: np.ndarray | None = field(default=None, repr=False, compare=False)

    def profile(self, points: int = 200) -> tuple[np.ndarray, np.ndarray]:
        """The energy along the band between the images: a cubic between each
        two, through their energies, with the slopes the forces give along
        the band.

        Parameters
        ----------
        points : int32, optional
            Number of points, from the first image to the last. Default 200.

        Returns
        -------
        distances : numpy.ndarray
            (points,) float64 distance along the band in Å.
        energies : numpy.ndarray
            (points,) float64 energy in eV.

        Raises
        ------
        InvalidParameter
            If ``points`` is less than 2.
        """
        if isinstance(points, bool) or not isinstance(points, int) or points < 2:
            raise InvalidParameter(
                f"points must be an integer of 2 or more, not {points!r}"
            )
        if self._slopes is not None:
            slopes = self._slopes
        else:
            band = np.stack([image["positions"] for image in self.images])
            forces = np.stack([image["forces"] for image in self.images])
            slopes = _slopes(band, forces)
        s, e = self.distances, self.energies
        grid = np.linspace(s[0], s[-1], points)
        k = np.clip(np.searchsorted(s, grid, side="right") - 1, 0, len(s) - 2)
        h = s[k + 1] - s[k]
        u = np.where(h > 0, (grid - s[k]) / np.where(h > 0, h, 1.0), 0.0)
        # cubic Hermite polynomials
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        values = (
            h00 * e[k] + h10 * h * slopes[k] + h01 * e[k + 1] + h11 * h * slopes[k + 1]
        )
        return grid, values


def _slopes(band: np.ndarray, forces: np.ndarray) -> np.ndarray:
    """The slope of the energy along a band at each image, from the forces
    on its variables and the direction of the band: to its neighbors, or to
    its one neighbor at the ends."""
    ahead = np.concatenate([band[1:2], band[2:], band[-1:]])
    behind = np.concatenate([band[:1], band[:-2], band[-2:-1]])
    directions = ahead - behind
    lengths = np.sqrt((directions * directions).sum(axis=(1, 2)))
    return -(forces * directions).sum(axis=(1, 2)) / np.where(lengths > 0, lengths, 1.0)


def _deformation(box0: Box, box: Box) -> tuple[np.ndarray, np.ndarray]:
    """The strain without rotation F of box0 and the rotation R that give
    box: box R = box0 F, rows of box vectors, F symmetric."""
    w, s, vt = np.linalg.svd(np.linalg.solve(box0.matrix, box.matrix))
    return (w * s) @ w.T, vt.T @ w.T


def _tangent(
    plus: np.ndarray, minus: np.ndarray, before: float, here: float, after: float
) -> np.ndarray:
    """The unit tangent of an image, from the steps to the next image and
    from the previous, and the energies of the three."""
    if after > here > before:
        tangent = plus
    elif after < here < before:
        tangent = minus
    else:
        # at an extremum, mixed by the energies so that the tangent turns
        # smoothly between the two
        big = max(abs(after - here), abs(before - here))
        small = min(abs(after - here), abs(before - here))
        if after > before:
            tangent = big * plus + small * minus
        elif after < before:
            tangent = small * plus + big * minus
        else:
            tangent = plus + minus
    length = math.sqrt(float((tangent * tangent).sum()))
    return tangent / length if length > 0.0 else tangent


def _band_forces(
    band: np.ndarray,
    energies: np.ndarray,
    forces: np.ndarray,
    spring: float,
    climber: int | None,
) -> np.ndarray:
    """The forces of the band on the images between the states: the forces
    across the band and the springs along it, or for the climbing image the
    forces with their part along the band reversed."""
    out = np.empty_like(forces)
    for k in range(1, len(band) - 1):
        plus, minus = band[k + 1] - band[k], band[k] - band[k - 1]
        tangent = _tangent(plus, minus, energies[k - 1], energies[k], energies[k + 1])
        force = forces[k - 1]
        along = float((force * tangent).sum())
        if k == climber:
            out[k - 1] = force - 2.0 * along * tangent
        else:
            stretch = math.sqrt(float((plus * plus).sum())) - math.sqrt(
                float((minus * minus).sum())
            )
            out[k - 1] = force - along * tangent + spring * stretch * tangent
    return out


def _largest(forces: np.ndarray) -> float:
    """The largest force on an atom of rows of (N, 3) forces."""
    return float(np.sqrt((forces * forces).sum(axis=-1)).max(initial=0.0))


def _idpp(
    band: np.ndarray,
    initial: System,
    spring: float,
    movable: np.ndarray | None,
) -> np.ndarray:
    """The band relaxed on the image dependent pair potential: the distances
    of each pair of atoms of each image near those interpolated between the
    states, closer pairs weighing more."""
    first, last = band[0], band[-1]
    pairs: dict[tuple[int, int, int, int, int], None] = {}
    for positions in (first, last):
        state = initial.with_columns(positions=positions)
        neighbors = NeighborList.build(state, _IDPP_CUTOFF)
        for i, j, shift in zip(neighbors.i, neighbors.j, neighbors.shifts):
            if i < j:
                pairs[(int(i), int(j), *map(int, shift))] = None
    if not pairs:
        return band
    keys = np.array(list(pairs), dtype=np.int64)
    i, j = keys[:, 0], keys[:, 1]
    offsets = keys[:, 2:].astype(float) @ initial.box.matrix

    def pair_vectors(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vectors = positions[j] - positions[i] + offsets
        return vectors, np.sqrt((vectors * vectors).sum(axis=1))

    start, end = pair_vectors(first)[1], pair_vectors(last)[1]
    count = len(band) - 1

    def evaluate(moving: np.ndarray):
        # the energies of the band and the forces on its moving images
        images = moving.reshape(count - 1, *first.shape)
        energies = np.empty(count + 1)
        forces = np.empty_like(images)
        for k, positions in enumerate(images, start=1):
            vectors, d = pair_vectors(positions)
            target = start + k / count * (end - start)
            weight = d**-4
            energies[k] = float((weight * (target - d) ** 2).sum())
            # the derivative of each term by its distance, along its vector
            slope = -4.0 * weight / d * (target - d) ** 2 - 2.0 * weight * (target - d)
            pull = (slope / d)[:, None] * vectors
            f = np.zeros_like(positions)
            np.add.at(f, i, pull)
            np.add.at(f, j, -pull)
            forces[k - 1] = f if movable is None else f * movable
        energies[0] = energies[count] = 0.0
        full = np.concatenate([first[None], images, last[None]])
        out = _band_forces(full, energies, forces, spring, None)
        return (out if movable is None else out * movable).reshape(-1, 3)

    moving = band[1:-1].reshape(-1, 3).copy()
    fire = _Fire(moving, evaluate(moving), np.ones((len(moving), 1)), 0.1, 0.1)
    while _largest(fire.forces) > _IDPP_MAX_FORCE and fire.step < _IDPP_MAX_STEPS:
        fire.advance(evaluate)
    return np.concatenate(
        [first[None], fire.variables.reshape(count - 1, *first.shape), last[None]]
    )


def _check_states(initial: System, final: System, cell: str | None = None) -> None:
    if len(initial) != len(final):
        raise InvalidParameter(
            f"the states have {len(initial)} and {len(final)} atoms; the band needs "
            "the same atoms in the same order"
        )
    same_pbc = np.array_equal(initial.box.pbc, final.box.pbc)
    if cell is None:
        if not (
            np.allclose(initial.box.matrix, final.box.matrix, rtol=0, atol=1e-8)
            and same_pbc
        ):
            raise InvalidParameter("the states need the same box")
    elif not same_pbc:
        raise InvalidParameter("the states need the same periodic directions")
    for column in ("element", "type"):
        if column in initial.table.columns and column in final.table.columns:
            if initial.table[column].to_list() != final.table[column].to_list():
                raise InvalidParameter(
                    f"the {column} of the atoms differ between the states: the band "
                    "needs the same atoms in the same order"
                )


def neb(
    initial: System,
    final: System,
    calculator: Calculator | Sequence[Calculator],
    *,
    images: int | Sequence[System] = 5,
    climb: bool = True,
    spring: float = 1.0,
    interpolation: str = "linear",
    max_force: float = 0.01,
    max_steps: int = 1000,
    max_step: float = 0.1,
    timestep: float = 0.001,
    cell: str | None = None,
    pressure: float = 0.0,
    max_stress: float = 1e-2,
    callback: Any = None,
    log: Any = None,
    log_every: int = 10,
    comm: Any = None,
) -> NEBResult:
    """Finds the minimum energy path between two states with the nudged
    elastic band, its highest image climbing to the saddle point; with
    ``cell``, the path of least enthalpy at a pressure, the box of each image
    changing along it, as in a phase transition.

    Parameters
    ----------
    initial, final : System
        The two states, each a minimum of the energy (relaxed with
        ``minimize``), or with ``cell`` of the enthalpy at ``pressure``
        (relaxed with ``minimize`` and the same ``cell`` and ``pressure``),
        with the same atoms in the same order and the same box, or with
        ``cell`` the same periodic directions and a box that the initial
        box turns into by a strain the mode allows, after a rotation; a
        ``mass`` or an ``element`` column; a ``movable`` column of the
        initial state, (N, 3) bool, keeps each atom still along the
        directions where it is False, with ``cell`` the directions of the
        initial box.
    calculator : Calculator or sequence of Calculator
        Computes energies and forces, and with ``cell`` the virial; or one
        for each image between the states, which then compute at the same
        time, each in a thread of its own: for calculators that each run on
        their own, such as VASP in directories of their own.
    images : int32 or sequence of System, optional
        Number of images between the states, interpolated by
        ``interpolation``, or the images themselves to start from. Default 5.
    climb : bool, optional
        Whether the image of highest energy climbs to the saddle point.
        Default True.
    spring : float64, optional
        Constant of the springs between the images along the band, in
        eV/Å². Default 1.0.
    interpolation : {"linear", "idpp"}, optional
        How the images start: on the straight line between the states, each
        atom by its shortest periodic displacement, or relaxed from it on the
        image dependent pair potential, which keeps the distances between
        atoms near those of the states; with ``cell``, the boxes on the
        straight line between the strains of the states and the atoms
        relaxed in the initial box. Default "linear".
    max_force : float64, optional
        Convergence: the largest force of the band on an atom of an image, in
        eV/Å. Default 0.01.
    max_steps : int32, optional
        Largest number of steps. Default 1000.
    max_step : float64, optional
        Largest displacement of an atom along x, y or z in one step, in Å;
        with ``cell``, also of the box vectors, scaled to the size of an
        atom's. Default 0.1.
    timestep : float64, optional
        First time step of the FIRE 2.0 dynamics of the band, in ps. Default
        0.001.
    cell : {None, "isotropic", "axes", "full"}, optional
        How the box of each image may change along its periodic directions,
        as for ``minimize``: not at all (default), by one scale factor, by a
        scale factor along each Cartesian axis, or by any strain without
        rotation. The strain of the box counts in the band as three atoms of
        the mean mass, as the generalized solid-state band of Sheppard et
        al. (2012).
    pressure : float64, optional
        External hydrostatic pressure in GPa when the boxes change: the
        energies of the band are the enthalpies. Default 0.
    max_stress : float64, optional
        Convergence when the boxes change: the largest component of the
        stress of the band on the box of an image, in GPa. Default 0.01.
    callback : callable, optional
        Called after every step as ``callback(step, images, energies,
        max_force)``, with the band as a tuple of System; returning True
        stops it.
    log : str, os.PathLike or stream, optional
        Writes the band's relaxation to this file, which it overwrites, or to
        this stream: a heading, the largest force, the barrier, the image of
        highest energy and, when the boxes change, the largest stress every
        ``log_every`` steps and at the last, and how it ended. Lines that are
        not rows of numbers start with #. Default None, writing none.
    log_every : int32, optional
        Writes a row to the log every this many steps. Default 10.
    comm : mpi4py communicator, optional
        The processes that share the images of this band, each computing
        its own; ``MPI.COMM_SELF`` runs the band on each process alone,
        as with a LAMMPS calculator on several processes, which computes
        every image on all of them. Default None: every process that MPI
        started.

    Returns
    -------
    NEBResult
        The band, its energies and the barrier.

    Raises
    ------
    InvalidParameter
        For invalid options, states that differ in their atoms or box,
        images that do not fit them, calculators that do not compute
        energies and forces (and virials with ``cell``), comm that is not a
        communicator, processes of one band that hold different states or
        options, or a LAMMPS calculator on several processes while the
        images are shared.
    MissingProperty
        If the system has neither masses nor elements.
    CalculationFailed
        If an energy or a force is not finite.
    """
    if cell not in _STRAINS:
        raise InvalidParameter(f"cell must be one of {_STRAINS}, not {cell!r}")
    _check_states(initial, final, cell)
    if isinstance(images, int) and not isinstance(images, bool):
        if images < 1:
            raise InvalidParameter(f"images must be at least 1, not {images}")
        count, given = images, None
    elif isinstance(images, Sequence) and len(images) > 0:
        given = list(images)
        for image in given:
            if not isinstance(image, System):
                raise InvalidParameter(
                    "images must be an integer or a sequence of System"
                )
            _check_states(initial, image, cell)
        count = len(given)
    else:
        raise InvalidParameter("images must be an integer or a sequence of System")
    if interpolation not in INTERPOLATIONS:
        raise InvalidParameter(
            f"interpolation must be one of {INTERPOLATIONS}, not {interpolation!r}"
        )
    if not spring > 0 or not max_force > 0:
        raise InvalidParameter("spring and max_force must be positive")
    if max_steps < 0 or not max_step > 0 or not timestep > 0:
        raise InvalidParameter(
            "max_steps must be at least 0, and max_step and timestep positive"
        )
    if cell is not None and not max_stress > 0:
        raise InvalidParameter("max_stress must be positive")
    if isinstance(log_every, bool) or not isinstance(log_every, int) or log_every < 1:
        raise InvalidParameter(
            f"log_every must be a positive integer, not {log_every!r}"
        )
    if isinstance(calculator, Calculator):
        calculators = [calculator] * count
    else:
        calculators = list(calculator)
        if len(calculators) != count or not all(
            isinstance(c, Calculator) for c in calculators
        ):
            raise InvalidParameter(
                f"give one calculator, or one for each of the {count} images"
            )
    properties = ("energy", "forces", "virial") if cell else ("energy", "forces")
    for c in calculators:
        if not set(properties) <= c.implemented:
            raise InvalidParameter(
                f"{type(c).__name__} does not compute energies and forces"
                + (" and virials" if cell else "")
            )
    from mdapy.calculators._lammps import LAMMPS

    comm = _domain.resolved(comm)
    # the processes of each LAMMPS that computes on several
    lammps_comms = [
        _domain.resolved(c.comm)
        for c in {id(c): c for c in calculators}.values()
        if isinstance(c, LAMMPS) and c._mpi
    ]
    if comm is not None and any(c is not None for c in lammps_comms):
        raise InvalidParameter(
            "neb shares its images among the processes, each computing its own, "
            "while a LAMMPS calculator on several processes computes every image "
            "on all of them: give the calculator comm=MPI.COMM_SELF, or neb "
            "comm=MPI.COMM_SELF"
        )
    inputs = (*_domain.of_system(initial), *_domain.of_system(final), count, climb,
              spring, interpolation, max_force, max_steps, max_step, timestep,
              cell, pressure, max_stress, log_every,
              *(type(c).__name__ for c in calculators),
              *(image["positions"] for image in given or ()),
              *(image.box.matrix for image in given or ()))  # fmt: skip
    for c in (comm, *lammps_comms):
        _domain.agree(c, "the states, the images or the options of a band", *inputs)

    masses = _masses(initial)
    movable = (
        initial.table["movable"].to_numpy().astype(bool)
        if "movable" in initial.table.columns
        else None
    )
    n = len(initial)
    # A shift of all the atoms of an image together changes neither its
    # energy nor its forces, yet the springs would count it: unless atoms are
    # held, or the calculator ties them to places, the band measures its
    # steps without the mean step of the atoms of each image and takes the
    # mean out of the forces on them (Melander et al. 2015).
    shifts = (
        n > 1
        and (movable is None or bool(movable.all()))
        and all(c._translation_invariant for c in calculators)
    )

    def unshifted(rows: np.ndarray) -> np.ndarray:
        # rows of images, (..., n, 3) or with cell (..., n + 3, 3), the rows
        # of the atoms of each less their mean
        if not shifts:
            return rows
        out = rows.copy()
        out[..., :n, :] -= rows[..., :n, :].mean(axis=-2, keepdims=True)
        return out

    # With cell, the variables of an image are those of minimize: the
    # positions u in the initial box, less its origin, and s F, F the
    # symmetric strain of the initial box into the image's, s =
    # N^(1/6) V^(1/3) of the initial box, so that the rows of s F move about
    # as the atoms, three more of the mean mass.
    box, origin = initial.box, initial.box.origin
    project = _projector(cell, box.pbc)
    scale = float(max(n, 1)) ** (1 / 6) * float(box.volume) ** (1 / 3)
    if cell:
        masses = np.concatenate([masses, np.full(3, float(masses.mean()))])
        if movable is not None:
            movable = np.vstack([movable, np.ones((3, 3), dtype=bool)])
    start = initial["positions"] - origin if cell else initial["positions"]
    inverse = np.linalg.inv(box.matrix)

    def nearest(positions: np.ndarray) -> np.ndarray:
        # each atom moved by whole box vectors to within half a box of its
        # place in the initial state, so that the images change continuously
        # along the band
        whole = np.where(box.pbc, np.round((positions - start) @ inverse), 0.0)
        return positions - whole @ box.matrix

    def variables_of(state: System) -> np.ndarray:
        # the variables of a state: its positions, or with cell its positions
        # turned to the initial box and unstrained, and the strain
        if not cell:
            return nearest(state["positions"])
        strain, turn = _deformation(box, state.box)
        allowed = project(strain - np.eye(3))
        if np.linalg.det(turn) < 0 or not np.allclose(
            allowed, strain - np.eye(3), rtol=0, atol=1e-8
        ):
            raise InvalidParameter(
                f"the box of a state is not a strain of the initial box that cell "
                f"{cell!r} allows, after a rotation"
            )
        # the exact strain the mode allows, from the box given to 1e-8
        strain = np.eye(3) + allowed
        unstrained = (state["positions"] - state.box.origin) @ turn
        u = nearest(np.linalg.solve(strain, unstrained.T).T)
        return np.vstack([u, scale * strain])

    def place(row: np.ndarray) -> System:
        if not cell:
            return initial.with_columns(positions=row)
        strain = row[n:] / scale
        strained = Box(box.matrix @ strain.T, origin=origin, pbc=box.pbc)
        return initial.with_box(strained).with_columns(
            positions=origin + _rows_times(row[:n], strain.T)
        )

    first_row = (
        np.vstack([start, scale * np.eye(3)]) if cell else start
    )  # the initial state
    end = variables_of(final)
    if given is None:
        fractions = np.arange(1, count + 1)[:, None, None] / (count + 1)
        middle = first_row[None] + fractions * (end - first_row)[None]
    else:
        middle = np.stack([variables_of(image) for image in given])
    band = np.concatenate([first_row[None], middle, end[None]])
    if interpolation == "idpp":
        if cell:
            atoms = _idpp(
                band[:, :n] + origin,
                initial,
                spring,
                None if movable is None else movable[:n],
            )
            band = np.concatenate([atoms - origin, band[:, n:]], axis=1)
        else:
            band = _idpp(band, initial, spring, movable)

    lists = [_Neighbors(c) for c in calculators]
    ends = [_Neighbors(calculators[0]), _Neighbors(calculators[-1])]
    # the images that share a calculator compute one after another, the
    # groups at the same time
    groups: dict[int, list[int]] = {}
    for k, c in enumerate(calculators):
        groups.setdefault(id(c), []).append(k)
    pool = ThreadPoolExecutor(len(groups)) if len(groups) > 1 else None

    def computed(c: Calculator, system: System, neighbors: _Neighbors):
        result = c.compute(system, properties, neighbors=neighbors.of(system))
        if not (np.isfinite(result.energy) and np.isfinite(result.forces).all()):
            raise CalculationFailed(
                "the energy or the forces are not finite: atoms may overlap"
            )
        return result

    def generalized(row: np.ndarray, result: Any) -> tuple[float, np.ndarray]:
        # the energy, or with cell the enthalpy, of an image and the forces
        # on its variables
        forces = result.forces
        if not cell:
            return result.energy, forces
        strain = row[n:] / scale
        work = pressure * units.GPA_TO_EV_PER_A3 * box.volume * np.linalg.det(strain)
        on_box = project(result.virial - work * np.eye(3)) @ np.linalg.inv(strain).T
        on_box = on_box / scale
        return result.energy + work, np.vstack(
            [_rows_times(forces, strain), 0.5 * (on_box + on_box.T)]
        )

    shared = next((c for c in (comm, *lammps_comms) if c is not None), None)
    try:
        with together(shared):
            first_system, last_system = place(band[0]), place(end)
            first = computed(calculators[0], first_system, ends[0])
            last = computed(calculators[-1], last_system, ends[1])
            systems: list[System] = [initial] * count
            results: list[Any] = [None] * count
            # under MPI, the images shared among the processes, each computing its
            # own whole, image k on process k modulo their number, every process
            # then holding the whole band
            rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
            mine = [k for k in range(count) if k % size == rank]

            def compute(moving: np.ndarray) -> None:
                for k in range(count):
                    systems[k] = place(moving[k])

                def run(indices: list[int]) -> None:
                    for k in indices:
                        results[k] = computed(calculators[k], systems[k], lists[k])

                if pool is None:
                    run(mine)
                else:
                    shares = [[k for k in g if k in mine] for g in groups.values()]
                    for done in [pool.submit(run, share) for share in shares if share]:
                        done.result()
                if comm is not None:
                    for part in comm.allgather({k: results[k] for k in mine}):
                        for k, result in part.items():
                            results[k] = result

            energies = np.empty(count + 2)
            energies[0] = generalized(band[0], first)[0]
            energies[-1] = generalized(end, last)[0]
            climber: int | None = None
            largest, stress = math.inf, math.inf if cell else 0.0
            rows = band

            def measured(out: np.ndarray) -> tuple[float, float]:
                # the largest force of the band on an atom, in eV/Å, and with cell
                # the largest stress of the band on a box, in GPa
                if not cell:
                    return _largest(out), 0.0
                force, stress = 0.0, 0.0
                for row, f in zip(rows[1:-1], out):
                    strain = row[n:] / scale
                    force = max(
                        force, _largest(_rows_times(f[:n], np.linalg.inv(strain)))
                    )
                    on_box = scale * f[n:] @ strain.T
                    volume = box.volume * np.linalg.det(strain)
                    component = float(np.abs(on_box + on_box.T).max()) / 2 / volume
                    stress = max(stress, component * units.EV_PER_A3_TO_GPA)
                return force, stress

            def evaluate(variables: np.ndarray) -> np.ndarray:
                nonlocal climber, largest, stress, rows
                moving = variables.reshape(count, *first_row.shape)
                compute(moving)
                done = [generalized(row, r) for row, r in zip(moving, results)]
                forces = np.stack([f for _, f in done])
                if movable is not None:
                    forces = forces * movable
                energies[1:-1] = [e for e, _ in done]
                climber = 1 + int(np.argmax(energies[1:-1])) if climb else None
                rows = np.concatenate([band[:1], moving, end[None]])
                out = _band_forces(
                    unshifted(rows), energies, unshifted(forces), spring, climber
                )
                if movable is not None:
                    out = out * movable
                largest, stress = measured(out)
                return out.reshape(-1, 3)

            inverse_mass = np.tile((_FTM2V / masses)[:, None], (count, 1))
            writer = _Log(
                log,
                active=rank == 0
                and all(c is None or c.Get_rank() == 0 for c in lammps_comms),
            )

            def band_now() -> tuple[System, ...]:
                middle = tuple(r.attach(s) for r, s in zip(results, systems))
                return (
                    (first.attach(first_system),) + middle + (last.attach(last_system),)
                )

            def converged() -> bool:
                return largest < max_force and (not cell or stress < max_stress)

            def write() -> None:
                top = int(np.argmax(energies))
                writer.row(
                    fire.step,
                    largest,
                    float(energies[top] - energies[0]),
                    top,
                    stress if cell else math.nan,
                )

            variables = band[1:-1].reshape(-1, 3).copy()
            fire = _Fire(
                variables, evaluate(variables), inverse_mass, timestep, max_step
            )
            try:
                if writer.on:
                    writer.title("nudged elastic band (FIRE 2.0)")
                    writer.comment(
                        f"{len(initial)} atoms; {count} images between the states, "
                        f"{'with' if climb else 'without'} a climbing image; "
                        f"interpolation {interpolation}",
                        f"potential: {calculators[0]!r}",
                        *(
                            [f"GPU: {on}"]
                            if (on := _on_gpu(calculators[0])) is not None
                            else []
                        ),
                        f"machine: {_machine()}",
                        *(
                            [f"{size} processes, the images shared among them"]
                            if size > 1
                            else []
                        ),
                        f"spring {spring!r} eV/Å², max_force {max_force!r} eV/Å, "
                        f"max_steps {max_steps}, "
                        + (
                            f"the boxes change ({cell}) at {pressure!r} GPa, "
                            f"max_stress {max_stress!r} GPa"
                            if cell
                            else "the box is kept"
                        ),
                        "",
                    )
                    writer.columns(_LOG_COLUMNS)
                    write()
                while not converged() and fire.step < max_steps:
                    fire.advance(evaluate)
                    if fire.step % log_every == 0:
                        write()
                    stop = callback is not None and bool(
                        callback(fire.step, band_now(), energies.copy(), largest)
                    )
                    # every process stops when the callback of one says so
                    if comm is not None:
                        stop = bool(comm.allreduce(int(stop)))
                    if stop:
                        break
                if writer.on:
                    if fire.step % log_every != 0:
                        write()
                    how = (
                        "converged"
                        if converged()
                        else (
                            "stopped by the callback"
                            if fire.step < max_steps
                            else "reached max_steps"
                        )
                    )
                    writer.comment(
                        f"{how} after {fire.step} steps, {writer.wall:.2f} s"
                    )
            finally:
                writer.close()
    finally:
        # after the others know of a failure: an image may wait for them
        if pool is not None:
            pool.shutdown()

    measuring = unshifted(rows)
    steps = measuring[1:] - measuring[:-1]
    distances = np.concatenate(
        [[0.0], np.cumsum(np.sqrt((steps * steps).sum(axis=(1, 2))))]
    )
    # the slopes of the energy, or the enthalpy, along the band, from the
    # forces on all the variables of each image
    forces = np.stack(
        [generalized(row, r)[1] for row, r in zip(rows, [first, *results, last])]
    )
    slopes = _slopes(measuring, forces if movable is None else forces * movable)
    top = int(np.argmax(energies))
    return NEBResult(
        images=band_now(),
        energies=energies.copy(),
        distances=distances,
        barrier=float(energies[top] - energies[0]),
        highest=top,
        converged=converged(),
        steps=fire.step,
        max_force=largest,
        max_stress=stress if cell else None,
        _slopes=slopes,
    )
