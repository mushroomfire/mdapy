# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Self-consistent phonons at a temperature: the harmonic crystal whose density
gives the lowest free energy of the anharmonic one."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.analysis._symmetry import _symmetry, _with_moments
from mdapy.calculators._base import Calculator
from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.properties._clusters import _cluster_design, _Clusters, _clusters
from mdapy.properties._curvature import FreeEnergyCurvature, _curvature, _Samples
from mdapy.properties._force_constants import _basis, _design
from mdapy.properties._gaussian import _expanded, _Gaussian, _harmonic_free_energy
from mdapy.properties._phonons import (
    _IMAGINARY,
    _LOWEST,
    Phonons,
    _default_supercell,
    _kept,
    _masses,
    _mesh,
    _moves,
    _phonons,
    _read_only,
    _supercell,
    _supercell_matrix,
    _translated,
)

# groups of frames whose results without one of them give the statistical errors
_GROUPS = 10
# frames whose equations are set up at once
_CHUNK = 20
# the bytes of the third and fourth order equations set up at once
_LOT = 3e8
# the least and the most part of the way to the new force constants that a round
# goes
_LEAST_STEP, _MOST_STEP = 0.03, 0.5
# a step leaves at least this part of each eigenvalue of the dynamical matrix,
# so that the displacements grow slowly and the crystal stays bound
_LEFT = 0.25
# free force constants that the frames determine less than this, of the best
# determined one, are not determined
_RANK = 1e-9
# the most memory in bytes that third and fourth order force constants may take
_MEMORY = 2e9


@dataclass(frozen=True, eq=False, repr=False)
class SelfConsistentPhonons:
    """The result of ``self_consistent_phonons``. Errors are standard errors
    of the random displacements.

    Attributes
    ----------
    phonons : Phonons
        The phonons of the self-consistent force constants. Their ``cell``
        has the atoms at their mean places.
    temperature : float64
        The temperature in K.
    quantum : bool
        Whether the statistics are quantum, else classical.
    converged : bool
        Whether the change of the frequencies in the last round and their
        error came below the tolerance.
    frequency_error : float64
        The error of the frequencies in THz, the root mean square over the
        modes at the wave vectors of the supercell.
    anharmonic_energy : float64
        The mean of the potential energy less that of the harmonic crystal, in
        eV per atom. It holds the energy of the crystal at rest.
    free_energy_error : float64
        The error in eV per atom of ``anharmonic_energy`` and so of the free
        energy.
    stress : numpy.ndarray or None
        (3, 3) float64 stress in GPa, positive under tension, with the motion
        of the atoms; None for a calculator without the virial.
    stress_error : numpy.ndarray or None
        (3, 3) float64 its error in GPa.
    pressure : float64 or None
        The pressure in GPa, minus the mean of the diagonal of the stress.
    pressure_error : float64 or None
        Its error in GPa.
    num_frames : int64
        The number of supercells computed.
    effective_frames : float64
        The number of frames of equal weight that hold as much as the weighted
        ones.
    history : dict of numpy.ndarray
        One float64 value of each round: ``change`` and ``error`` of the
        frequencies in THz, ``lowest_frequency`` in THz, imaginary ones
        negative, all of the new force constants; ``free_energy`` and
        ``free_energy_error`` in eV per atom at the wave vectors of the
        supercell, and ``effective_frames``, of those of the round's frames.
    """

    phonons: Phonons
    temperature: float
    quantum: bool
    converged: bool
    frequency_error: float
    anharmonic_energy: float
    free_energy_error: float
    stress: np.ndarray | None
    stress_error: np.ndarray | None
    pressure: float | None
    pressure_error: float | None
    num_frames: int
    effective_frames: float
    history: dict[str, np.ndarray]
    _harmonic: float = field(default=0.0)
    _samples: _Samples | None = field(default=None)

    def __post_init__(self):
        _read_only(self.stress, self.stress_error, *self.history.values())

    def __repr__(self) -> str:
        kind = "quantum" if self.quantum else "classical"
        state = "" if self.converged else ", not converged"
        return (
            f"SelfConsistentPhonons({self.temperature:g} K, {kind}, "
            f"{self.num_frames} frames{state})"
        )

    def free_energy(self, mesh: int | ArrayLike | None = 20) -> float:
        """The free energy per atom, with the energy of the crystal at rest.

        Parameters
        ----------
        mesh : int32 or array_like or None, optional
            Number of wave vectors along each reciprocal lattice vector for
            the harmonic part, of a mesh through Γ. None for the wave vectors
            of the supercell, without the translations: the free energy that
            the calculation minimizes. Default 20.

        Returns
        -------
        float64
            The free energy in eV per atom. Modes below 1e-3 THz are left out.

        Raises
        ------
        InvalidParameter
            For a mesh that is not positive, or imaginary frequencies between
            the wave vectors of the supercell.
        """
        if mesh is None:
            return self.anharmonic_energy + self._harmonic
        values = self.phonons.frequencies(_mesh(mesh))
        if values.min() < _IMAGINARY:
            raise InvalidParameter(
                f"imaginary frequencies down to {values.min():.3g} THz between the "
                "wave vectors of the supercell: take a larger supercell, or mesh=None"
            )
        parts = _harmonic_free_energy(
            values[values > _LOWEST], self.temperature, self.quantum
        )
        return self.anharmonic_energy + float(parts.sum()) * 3 / values.size

    def curvature(
        self,
        cutoff_third: float,
        cutoff_fourth: float | None = None,
        *,
        cancel: CancelToken | None = None,
    ) -> FreeEnergyCurvature:
        """The curvature of the free energy when the mean places of the atoms
        shift, with its phonons: whether the crystal is stable. The third and
        fourth derivatives of the energy it needs, averaged over the density
        of the atoms, are fitted to the forces of the supercells computed so
        far.

        Parameters
        ----------
        cutoff_third : float64
            Third derivatives of three atoms each no farther than this from
            the others, in Å, at most half the shortest vector of the
            supercell less 1e-3 Å.
        cutoff_fourth : float64, optional
            Fourth derivatives too, of four atoms, with the same limit.
            Default None, without them.
        cancel : CancelToken, optional
            Stops the calculation, which raises ``mdapy.errors.Cancelled``.

        Returns
        -------
        FreeEnergyCurvature
            The phonons of the curvature, the squares of their frequencies
            with errors, and the averaged derivatives.

        Raises
        ------
        InvalidParameter
            For a cutoff that is not positive or too long for the supercell,
            too few frames for the free parameters, fits too large for memory,
            or fourth derivatives with which the self-consistent phonons are
            not a minimum of the free energy.
        Cancelled
            If cancelled.
        """
        samples = self._samples
        cell, matrix, symmetry = samples.cell, samples.matrix, samples.symmetry
        n, count = self.phonons.force_constants.shape[:2]
        if n * count * count * 27 * 8 > _MEMORY:
            raise InvalidParameter(
                f"third order force constants of {n} atoms in a supercell of "
                f"{count} take {n * count * count * 27 * 8 / 1e9:.0f} GB: too many"
            )
        cutoffs = [float(cutoff_third)]
        if cutoff_fourth is not None:
            cutoffs.append(float(cutoff_fourth))
        problem = _Problem(cell, matrix, symmetry)
        for order, cutoff in enumerate(cutoffs, 3):
            what = ("cutoff_third", "cutoff_fourth")[order - 3]
            problem.clusters.append(
                _clusters(cell, matrix, cutoff, symmetry, order, what, _MEMORY)
            )
        return _curvature(
            problem,
            self.phonons,
            samples,
            self.temperature,
            self.quantum,
            *(cutoffs + [None])[:2],
            cancel,
        )


class _Problem:
    """The free parameters of a crystal in a supercell, and the best ones for the
    forces of weighted frames: the force constants, by a basis, the places of
    the atoms that the symmetry leaves free, and the force constants of third
    and fourth order of the ``clusters`` that it is given."""

    def __init__(self, cell: System, matrix: np.ndarray, symmetry: bool | None):
        self.cell, self.matrix = cell, matrix
        self.basis, self.parameters = _basis(cell, matrix, None, symmetry)
        self.moved = _translated(cell, matrix)
        self.masses = np.tile(_masses(cell), len(self.moved))
        self.clusters: list[_Clusters] = []
        n = len(cell)
        # the vectors on the atoms of the cell that every operation keeps, less
        # those that move all atoms together
        _, cartesian, atoms, _ = _kept(_symmetry(cell, symmetry), matrix, n)
        self.moves = _moves(cartesian, atoms)
        mean = np.zeros((n, 3, n, 3))
        for turn, to in zip(cartesian, atoms):
            mean[to, :, np.arange(n), :] += turn / len(cartesian)
        mean = mean.reshape(3 * n, 3 * n)
        together = np.tile(np.eye(3), (n, 1)) / np.sqrt(n)
        mean = mean - mean @ together @ together.T
        u, s, _ = np.linalg.svd(mean - together @ (together.T @ mean))
        self.free = u[:, s > 0.5]  # (3n, C)

    @property
    def size(self) -> int:
        """The number of free parameters."""
        higher = sum(c.null.shape[1] for c in self.clusters)
        return self.parameters + self.free.shape[1] + higher

    def constants(self, parameters: np.ndarray) -> np.ndarray:
        """(n, N, 3, 3) the force constants of the parameters."""
        n = len(self.cell)
        return (self.basis @ parameters).reshape(n, -1, 3, 3)

    def product(self, one: np.ndarray, two: np.ndarray) -> float:
        """The sum of the products of the dynamical matrices of two sets of
        parameters."""
        n = len(self.cell)
        scale = 1 / np.outer(self.masses[:n], self.masses)[:, :, None, None]
        return float((self.constants(one) * self.constants(two) * scale).sum())

    def of(self, constants: np.ndarray) -> np.ndarray:
        """The parameters of the force constants (n, N, 3, 3), those nearest."""
        return np.linalg.solve(
            self.basis.T @ self.basis, self.basis.T @ constants.reshape(-1)
        )

    def full(self, parameters: np.ndarray) -> np.ndarray:
        """(3N, 3N) the force constants between all atoms of the supercell."""
        return _expanded(self.constants(parameters), self.moved)

    def gaussian(
        self, parameters: np.ndarray, temperature: float, quantum: bool
    ) -> tuple[np.ndarray, _Gaussian]:
        """The density of the parameters, and the parameters, which change where
        the crystal of them is not stable."""
        made = _Gaussian(
            self.full(parameters), self.masses, temperature, quantum, lift=True
        )
        if not made.stable:
            raise InvalidParameter("no force constants bind the atoms of the crystal")
        if made.lifted:
            n = len(self.cell)
            rows = made.constants()[: 3 * n].reshape(n, 3, -1, 3)
            parameters = self.of(rows.transpose(0, 2, 1, 3))
        return parameters, made

    def equations(
        self,
        parameters: np.ndarray,
        moves: np.ndarray,
        forces: np.ndarray,
        weights: np.ndarray,
        groups: np.ndarray,
        check: Callable[[], None] = lambda: None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The normal equations of each group of frames, for the change of the
        parameters, the mean forces on the free places, and the force constants
        of the clusters."""
        size = self.size
        count = groups.max() + 1
        left, right = np.zeros((count, size, size)), np.zeros((count, size))
        full = self.full(parameters)
        rests = forces.reshape(len(forces), -1) + moves.reshape(len(moves), -1) @ full
        constant = np.tile(self.free, (len(self.moved), 1))  # (3N, C)
        # more frames at once where the clusters are turned for each lot
        raw = sum(c.null.shape[0] for c in self.clusters)
        chunk = max(_CHUNK, int(_LOT // (8 * len(full) * raw)) if raw else 0)
        for start in range(0, len(moves), chunk):
            frames = np.arange(start, min(start + chunk, len(moves)))
            matched = [(moves[f], forces[f]) for f in frames]
            rows, _ = _design(self.cell, self.matrix, self.basis, matched)
            rows = rows.reshape(len(frames), -1, self.parameters)
            higher = [
                _cluster_design(self.cell, self.matrix, c, moves[frames]).reshape(
                    len(frames), len(full), -1
                )
                for c in self.clusters
            ]
            check()
            for k, f in enumerate(frames):
                design = np.hstack([rows[k], constant] + [part[k] for part in higher])
                weighted = weights[f] * design.T
                left[groups[f]] += weighted @ design
                right[groups[f]] += weighted @ rests[f]
        return left, right

    def solve(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        scale = np.sqrt(np.diag(left))
        scale[scale == 0] = 1.0
        scaled = left / np.outer(scale, scale)
        values = np.linalg.eigvalsh(scaled)
        if values[0] < _RANK * values[-1]:
            known = int((values >= _RANK * values[-1]).sum())
            raise InvalidParameter(
                f"the frames of a round determine {known} of the {len(values)} free "
                "parameters: raise num_frames"
            )
        return np.linalg.solve(scaled, right / scale) / scale

    def places(self, parameters: np.ndarray, mean: np.ndarray) -> np.ndarray:
        """(3n,) the places, from those of the cell, at which the mean force
        vanishes, for the forces on the free places of atoms at the cell's."""
        n = len(self.cell)
        between = self.constants(parameters).reshape(n, -1, n, 3, 3).sum(axis=1)
        between = between.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        reduced = self.free.T @ between @ self.free
        return self.free @ np.linalg.solve(reduced, mean)


def _weights(own: np.ndarray, others: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The weights, of mean 1, that make frames of several densities frames of
    one: its density over the mean density of the frames. Logarithms: (F,) of the
    one, (R, F) of each round, of counts (R,) frames."""
    logs = others + np.log(counts)[:, None]
    top = logs.max(axis=0)
    mixture = top + np.log(np.exp(logs - top).sum(axis=0))
    ratio = own - mixture
    weights = np.exp(ratio - ratio.max())
    return weights / weights.mean()


def _jackknife(values: np.ndarray) -> np.ndarray:
    """The standard error from the values (G, ...) without each of G groups."""
    rest = values - values.mean(axis=0)
    return np.sqrt((len(values) - 1) / len(values) * (rest**2).sum(axis=0))


def _means(values: np.ndarray, weights: np.ndarray, groups: np.ndarray):
    """The weighted mean of values (F, ...) and its standard error."""
    count = groups.max() + 1
    weighted = values.reshape(len(values), -1) * weights[:, None]
    sums = np.stack([weighted[groups == g].sum(axis=0) for g in range(count)])
    norms = np.bincount(groups, weights, count)[:, None]
    without = (sums.sum(axis=0) - sums) / (norms.sum() - norms)
    shape = values.shape[1:]
    mean = sums.sum(axis=0) / norms.sum()
    return mean.reshape(shape), _jackknife(without).reshape(shape)


def self_consistent_phonons(
    cell: System,
    potential: Calculator,
    temperature: float,
    *,
    supercell: int | ArrayLike | None = None,
    quantum: bool = True,
    start: Phonons | None = None,
    num_frames: int = 100,
    max_rounds: int = 30,
    tolerance: float = 0.02,
    symmetry: bool | None = None,
    seed: int = 1,
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> SelfConsistentPhonons:
    """Phonons of a crystal at a temperature with quantum statistics: the
    harmonic crystal whose density of the atoms gives the lowest free energy
    with the potential, found from the forces on supercells with random
    displacements. The box is kept.

    Parameters
    ----------
    cell : System
        The cell of the crystal, periodic in every direction, best its
        primitive cell. Each atom needs an element or a mass.
    potential : Calculator
        The interaction: any calculator of energies and forces.
    temperature : float64
        Temperature in K; 0 for the zero point motion alone.
    supercell : int32 or array_like, optional
        As that of ``phonons``, with the same default. With start, the default
        is its supercell.
    quantum : bool, optional
        Quantum statistics, or classical ones when False. Default True.
    start : Phonons, optional
        The phonons to start from, of the same cell and supercell, such as
        those of a temperature nearby. Default the harmonic phonons.
    num_frames : int32, optional
        Number of supercells of each round, even and at least 4: random
        displacements and their opposites. Default 100.
    max_rounds : int32, optional
        The most rounds. Default 30.
    tolerance : float64, optional
        The calculation ends when the root mean square of the changes of the
        frequencies, and that of their errors, are below this, in THz.
        Default 0.02.
    symmetry : bool, optional
        Use the symmetry of the cell, found by spglib. Default None, which
        means True.
    seed : int32, optional
        Seed of the random displacements, not negative. Default 1.
    progress : callable, optional
        Called as ``progress(done, total)`` with the supercells computed, the
        total for max_rounds.
    cancel : CancelToken, optional
        Stops the calculation, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    SelfConsistentPhonons
        The phonons, the free energy, the stress, their errors and the history
        of the rounds.

    Raises
    ------
    InvalidParameter
        For invalid options, a box not periodic in every direction, a crystal
        of one atom in the supercell, a potential without energies or forces,
        a start of another crystal or supercell, or too few frames for the free
        parameters.
    Cancelled
        If cancelled.
    """
    if not isinstance(potential, Calculator):
        raise InvalidParameter("potential must be a mdapy calculator")
    if not {"energy", "forces"} <= potential.implemented:
        raise InvalidParameter(
            f"{type(potential).__name__} does not compute energies and forces"
        )
    if not cell.box.pbc.all() or len(cell) == 0:
        raise InvalidParameter(
            "phonons need a box periodic in every direction with atoms"
        )
    if not (np.isfinite(temperature) and temperature >= 0):
        raise InvalidParameter(f"temperature must not be negative, not {temperature!r}")
    if temperature == 0 and not quantum:
        raise InvalidParameter("classical atoms do not move at 0 K")
    if int(num_frames) != num_frames or num_frames < 4 or num_frames % 2:
        raise InvalidParameter(
            f"num_frames must be even and at least 4, not {num_frames!r}"
        )
    if int(max_rounds) < 1 or int(seed) < 0:
        raise InvalidParameter("max_rounds must be positive and seed not negative")
    if not tolerance > 0:
        raise InvalidParameter(f"tolerance must be positive, not {tolerance!r}")
    if supercell is not None:
        matrix = _supercell_matrix(supercell)
    elif start is not None:
        matrix = start.supercell
    else:
        matrix = _default_supercell(cell.box.matrix, 2 * potential.cutoff)
    matrix = matrix.astype(np.int64)
    if len(cell) * round(np.linalg.det(matrix)) < 2:
        raise InvalidParameter("the supercell must hold two atoms or more")
    if start is not None and (
        len(start.cell) != len(cell) or not np.array_equal(start.supercell, matrix)
    ):
        raise InvalidParameter("start must be of the same cell and supercell")
    if cancel is not None and cancel.cancelled:
        raise Cancelled("the phonons were cancelled")
    cell = _with_moments(cell, potential)
    problem = _Problem(cell, matrix, symmetry)
    if start is None:
        start = _phonons(cell, potential, matrix, 0.01, symmetry)
    temperature, quantum = float(temperature), bool(quantum)
    present, density = problem.gaussian(
        problem.of(start.force_constants), temperature, quantum
    )
    n, size = len(cell), len(problem.masses)
    big = _supercell(cell, matrix)
    generator = np.random.default_rng(int(seed))
    wanted = ("energy", "forces") + (
        ("virial",) if "virial" in potential.implemented else ()
    )
    total = int(max_rounds) * int(num_frames)
    # of every frame so far: the displacements from the places of the cell, the
    # forces, energies and virials; of every round: its density and its places
    moves, forces = np.empty((0, size, 3)), np.empty((0, size, 3))
    energies, virials = np.empty(0), np.empty((0, 3, 3))
    places = np.zeros(3 * n)
    rounds: list[tuple[_Gaussian, np.ndarray]] = []
    logs = np.empty((0, 0))
    names = ("change", "error", "lowest_frequency", "free_energy")
    names += ("free_energy_error", "effective_frames")
    history: dict[str, list[float]] = {name: [] for name in names}

    def shifted(x: np.ndarray, center: np.ndarray) -> np.ndarray:
        return x - np.tile(center.reshape(n, 3), (len(problem.moved), 1))

    def means(density: _Gaussian, parameters: np.ndarray, center: np.ndarray):
        """The free energy per atom of a density, its error, and the weights
        of the frames for it."""
        around = shifted(moves, center)
        weights = _weights(density.log_density(around), logs, counts)
        flat = around.reshape(len(around), -1)
        harmonic = 0.5 * ((flat @ problem.full(parameters)) * flat).sum(axis=1)
        mean, error = _means((energies - harmonic) / size, weights, groups)
        return float(mean) + density.free_energy() / size, float(error), weights

    step, last = _MOST_STEP, None
    for _ in range(int(max_rounds)):
        new = shifted(density.draw(generator, int(num_frames) // 2), -places)
        results = []
        for move in new:
            frame = big.with_columns(positions=big["positions"] + move)
            results.append(potential.compute(frame, wanted))
            if progress is not None:
                progress(len(moves) + len(results), total)
            if cancel is not None and cancel.cancelled:
                raise Cancelled("the phonons were cancelled")
        # the density of each round at the frames of each round
        older = [d.log_density(shifted(new, c)) for d, c in rounds]
        rounds.append((density, places))
        moves = np.concatenate([moves, new])
        forces = np.concatenate([forces, [r.forces for r in results]])
        energies = np.concatenate([energies, [r.energy for r in results]])
        if len(wanted) == 3:
            virials = np.concatenate([virials, [r.virial for r in results]])
        own = density.log_density(shifted(moves, places))
        logs = np.vstack(
            [np.hstack([logs, np.reshape(older, (len(older), len(new)))]), own]
        )
        counts = np.full(len(rounds), int(num_frames))
        # the best force constants and places for the present density
        pairs = np.arange(len(moves)) // 2
        groups = pairs % min(_GROUPS, int(num_frames) // 2)
        weights = _weights(own, logs, counts)
        left, right = problem.equations(present, moves, forces, weights, groups)
        solution = problem.solve(left.sum(axis=0), right.sum(axis=0))
        split = problem.parameters
        best = present + solution[:split]
        found = _Gaussian(problem.full(best), problem.masses, temperature, quantum)
        change = _rms(found.frequencies - density.frequencies)
        # the frequencies without each group of frames, to first order
        shifts = []
        for a, b in zip(left, right):
            other = problem.solve(left.sum(axis=0) - a, right.sum(axis=0) - b)
            rest = problem.full(other[:split] - solution[:split])
            rest = rest / np.outer(found.root, found.root)
            values = ((rest @ found.vectors) * found.vectors).sum(axis=0)
            shifts.append(values)
        lowest = np.abs(found.values).max() * 1e-6
        slope = found.frequencies / (2 * np.maximum(np.abs(found.values), lowest))
        error = _rms(_jackknife(np.array(shifts) * slope))
        energy, energy_error, _ = means(density, present, places)
        effective = weights.sum() ** 2 / (weights**2).sum()
        for name, value in zip(
            names,
            (change, error, found.frequencies[0], energy, energy_error, effective),
        ):
            history[name].append(float(value))
        # a crystal that the forces do not bind keeps the density of the round
        final, parameters, center = density, present, places
        if found.stable:
            final, parameters = found, best
            center = problem.places(best, solution[split:])
        converged = found.stable and max(change, error) < tolerance
        if converged:
            break
        # a step along which the forces change much, as in a double well, goes
        # beyond the solution: its length by the secant of the last step
        if last is not None:
            moved, turned = present - last[0], last[1] - solution[:split]
            along = problem.product(moved, turned)
            if along > 0:
                step = problem.product(moved, moved) / along
        step = min(max(step, _LEAST_STEP), _MOST_STEP)
        fall = -density.least_change(problem.full(solution[:split]))
        if step * fall > 1 - _LEFT:
            step = (1 - _LEFT) / fall
        last = present, solution[:split]
        present, density = problem.gaussian(
            present + step * solution[:split], temperature, quantum
        )
        places = (1 - step) * places + step * center
    harmonic = final.free_energy() / size
    # the means over the density of the last force constants
    energy, energy_error, weights = means(final, parameters, center)
    stress = stress_error = pressure = pressure_error = None
    if len(wanted) == 3:
        # the change of the energy with the strain, the displacements kept
        around = shifted(moves, center)
        parts = virials - np.einsum("fia,fib->fab", around, forces)
        parts = -0.5 * (parts + parts.transpose(0, 2, 1))
        parts *= units.EV_PER_A3_TO_GPA / big.box.volume
        stress, stress_error = _means(parts, weights, groups)
        traces = -np.trace(parts, axis1=1, axis2=2) / 3
        pressure, pressure_error = (float(x) for x in _means(traces, weights, groups))
    rested = cell.with_columns(positions=cell["positions"] + center.reshape(n, 3))
    return SelfConsistentPhonons(
        phonons=Phonons(rested, matrix, problem.constants(parameters), _masses(cell)),
        temperature=temperature,
        quantum=quantum,
        converged=converged,
        frequency_error=history["error"][-1],
        anharmonic_energy=energy - harmonic,
        free_energy_error=energy_error,
        stress=stress,
        stress_error=stress_error,
        pressure=pressure,
        pressure_error=pressure_error,
        num_frames=len(moves),
        effective_frames=float(weights.sum() ** 2 / (weights**2).sum()),
        history={name: np.array(values) for name, values in history.items()},
        _harmonic=harmonic,
        _samples=_Samples(
            cell=cell,
            matrix=matrix,
            symmetry=symmetry,
            parameters=parameters,
            moves=shifted(moves, center),
            forces=forces,
            weights=weights,
            groups=groups,
        ),
    )


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2)))
