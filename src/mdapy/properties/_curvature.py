# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The curvature of the free energy of self-consistent phonons with respect to
the mean places of the atoms: the force constants that tell whether a crystal is
stable at a temperature."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.properties._clusters import _cluster_values, _Clusters
from mdapy.properties._force_constants import ForceConstants
from mdapy.properties._fourth_order import FourthOrder
from mdapy.properties._gaussian import _Gaussian
from mdapy.properties._phonons import Phonons, _commensurate, _read_only

# the most memory in bytes that the equations of a fit may take
_MEMORY = 2e9
# the response to a displacement is solved to this part of its size
_SOLVED = 1e-9
# the numbers gathered at once
_ELEMENTS = 20_000_000


@dataclass(frozen=True, eq=False, repr=False)
class FreeEnergyCurvature:
    """The result of ``SelfConsistentPhonons.curvature``. Errors are standard
    errors of the random displacements.

    Attributes
    ----------
    phonons : Phonons
        The phonons whose force constants are the second derivatives of the
        free energy with respect to the mean places of the atoms. An imaginary
        frequency means that the crystal is not stable.
    bubble : Phonons
        The same without the fourth order force constants; ``phonons`` itself
        when these were not asked for.
    temperature : float64
        The temperature in K.
    quantum : bool
        Whether the statistics are quantum, else classical.
    frequency_error : float64
        The error of the frequencies of ``phonons`` in THz, the root mean
        square over the modes at the wave vectors of the supercell.
    wave_vectors : numpy.ndarray
        (S, 3) float64 the wave vectors of the supercell, in units of the
        reciprocal lattice vectors of the cell, the first zero.
    constants : ForceConstants
        The self-consistent second order force constants and the third and
        fourth derivatives of the energy, averaged over the density of the
        atoms.
    """

    phonons: Phonons
    bubble: Phonons
    temperature: float
    quantum: bool
    frequency_error: float
    wave_vectors: np.ndarray
    constants: ForceConstants
    _without: tuple[Phonons, ...] = field(default=())

    def __post_init__(self):
        _read_only(self.wave_vectors)

    def __repr__(self) -> str:
        kind = "quantum" if self.quantum else "classical"
        order = "third order" if self.constants.fourth is None else "fourth order"
        return f"FreeEnergyCurvature({self.temperature:g} K, {kind}, {order})"

    def squared_frequencies(self, q: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """The squares of the frequencies of ``phonons`` and their errors.
        A square passes through zero where the crystal becomes unstable.

        Parameters
        ----------
        q : array_like of float64
            A wave vector or (K, 3) wave vectors, in units of the reciprocal
            lattice vectors of the cell.

        Returns
        -------
        squares : numpy.ndarray
            (3n,) or (K, 3n) float64 squares in THz², ascending; negative for
            imaginary frequencies.
        errors : numpy.ndarray
            Their errors in THz², of the same shape.

        Raises
        ------
        InvalidParameter
            For a q of another shape.
        """
        return _squares(self.phonons, self._without, q)


def _squares(
    phonons: Phonons, without: tuple[Phonons, ...], q: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    values = phonons.frequencies(q)
    others = np.array([other.frequencies(q) for other in without])
    others *= np.abs(others)
    rest = others - others.mean(axis=0)
    count = len(without)
    return values * np.abs(values), np.sqrt((count - 1) / count * (rest**2).sum(axis=0))


@dataclass(frozen=True)
class _Samples:
    """The frames of self-consistent phonons: the displacements (F, N, 3) from the
    mean places, the forces, the weights for the final density and the group of
    each, and the parameters of that density."""

    cell: System
    matrix: np.ndarray
    symmetry: bool | None
    parameters: np.ndarray
    moves: np.ndarray
    forces: np.ndarray
    weights: np.ndarray
    groups: np.ndarray


class _Contraction:
    """The force constants of third or fourth order times half a symmetric
    matrix (3N, 3N) on their last two atoms."""

    def __init__(self, clusters: _Clusters, values: np.ndarray, moved: np.ndarray):
        self.moved = moved  # (S, N)
        # the last two atoms in one order of each two, which counts twice
        last = clusters.members[:, -2:]
        kept = np.flatnonzero(last[:, 0] <= last[:, 1])
        weight = np.where(last[kept, 0] == last[kept, 1], 0.5, 1.0)
        self.values = values[kept].reshape(len(kept), -1, 9) * weight[:, None, None]
        self.sites = clusters.sites[kept, -2:]
        # the sets come in the order of their atoms, so those that share the atoms
        # before the last two are neighbors
        before = np.column_stack([clusters.first[kept], clusters.members[kept, :-2]])
        new = (np.diff(before, axis=0) != 0).any(axis=1)
        self.starts = np.append(0, np.flatnonzero(new) + 1)
        self.first = clusters.first[kept][self.starts]
        self.second = clusters.sites[kept, 0][self.starts]

    def __call__(self, matrix: np.ndarray) -> np.ndarray:
        """(S, sets of the first atoms, components) for each cell of the
        supercell."""
        cells, count = self.moved.shape
        flat = matrix.reshape(count, 3, count, 3).transpose(0, 2, 1, 3).reshape(-1, 9)
        out = np.empty((len(self.values), self.values.shape[1], cells))
        step = max(1, _ELEMENTS // (9 * cells))
        for start in range(0, len(self.values), step):
            part = slice(start, start + step)
            one, two = (self.moved[:, self.sites[part, m]] for m in (0, 1))
            chosen = flat[one * count + two].transpose(1, 2, 0)
            np.matmul(self.values[part], chosen, out=out[part])
        return np.add.reduceat(out, self.starts, axis=0).transpose(2, 0, 1)

    def full(self, matrix: np.ndarray) -> np.ndarray:
        """(3N, 3N) the result of the fourth order for all atoms."""
        count = self.moved.shape[1]
        out = np.zeros((count * count, 9))
        rows = self.moved[:, self.first] * count + self.moved[:, self.second]
        out[rows] = self(matrix)
        return (
            out.reshape(count, count, 3, 3)
            .transpose(0, 2, 1, 3)
            .reshape(3 * count, 3 * count)
        )


def _response(
    density: _Gaussian,
    source: np.ndarray,
    fourth: _Contraction | None,
    start: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The change (3N, 3N) of the covariance of the self-consistent density when
    an atom moves, from the third order force constants of the atom, by
    conjugate gradients; and the solution, to start another from."""
    to_modes = density.vectors / density.root[:, None]
    size = density.response_root

    def covariance(y: np.ndarray) -> np.ndarray:
        return -to_modes @ (size * y) @ to_modes.T

    wanted = size * (to_modes.T @ source @ to_modes)
    if fourth is None:
        return covariance(wanted), wanted

    def applied(y: np.ndarray) -> np.ndarray:
        change = fourth.full(covariance(y))
        return y - size * (to_modes.T @ change @ to_modes)

    y = wanted if start is None else start
    rest = wanted - applied(y)
    along, norm = rest, float((rest**2).sum())
    enough = (_SOLVED**2) * float((wanted**2).sum())
    for _ in range(y.size):
        if norm <= enough:
            break
        turned = applied(along)
        curve = float((along * turned).sum())
        if curve <= 0:
            raise InvalidParameter(
                "with these fourth order force constants, the self-consistent phonons "
                "are not a minimum of the free energy: the frames are too few (lower "
                "the tolerance of self_consistent_phonons), or the crystal is about "
                "to be no longer bound at this temperature"
            )
        y = y + norm / curve * along
        rest = rest - norm / curve * turned
        before, norm = norm, float((rest**2).sum())
        along = rest + norm / before * along
    return covariance(y), y


def _curvature(
    problem,
    phonons: Phonons,
    samples: _Samples,
    temperature: float,
    quantum: bool,
    cutoff_third: float,
    cutoff_fourth: float | None,
    cancel: CancelToken | None,
) -> FreeEnergyCurvature:
    """The curvature from the frames, with ``problem`` the ``_Problem`` of the
    crystal with its third and fourth order clusters."""
    clusters = problem.clusters
    n = len(samples.cell)
    count = samples.groups.max() + 1
    size = problem.size
    if 8 * count * size**2 > _MEMORY:
        raise InvalidParameter(
            f"a fit of {size} force constants with errors needs "
            f"{8 * count * size**2 / 1e9:.0f} GB: take shorter cutoffs"
        )

    def check() -> None:
        if cancel is not None and cancel.cancelled:
            raise Cancelled("the curvature was cancelled")

    left, right = problem.equations(
        samples.parameters,
        samples.moves,
        samples.forces,
        samples.weights,
        samples.groups,
        check,
    )
    whole = left.sum(axis=0), right.sum(axis=0)
    second = problem.parameters + problem.free.shape[1]
    ends = np.cumsum([second] + [c.null.shape[1] for c in clusters])

    def solved(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """The change of the second order parameters, and those of the others,
        of these equations."""
        check()
        low = problem.solve(a[:second, :second], b[:second])
        parts = np.split(problem.solve(a, b), ends[:-1])
        values = [_cluster_values(c, x) for c, x in zip(clusters, parts[1:])]
        return low[: problem.parameters], values

    # the rows of the force constants that symmetry makes all others of
    rows = [(a, axis) for a, _, axes, _ in problem.moves for axis in axes]
    basis = problem.basis.reshape(n, -1, 3, 3, problem.parameters)
    chosen = np.stack([basis[a, :, axis] for a, axis in rows])
    inverse = np.linalg.pinv(chosen.reshape(-1, problem.parameters))
    sites = clusters[0].sites
    total = len(problem.masses)

    def hessian(parameters: np.ndarray, values: list, starts: list | None):
        """The parameters of the curvature without and with the fourth order,
        and the solutions for all rows."""
        density = _Gaussian(
            problem.full(parameters), problem.masses, temperature, quantum, lift=True
        )
        third = _Contraction(clusters[0], values[0], problem.moved)
        fourth = None
        if len(values) > 1:
            fourth = _Contraction(clusters[1], values[1], problem.moved)
        found, solutions = [], []
        for row, (a, axis) in enumerate(rows):
            check()
            mine = clusters[0].first == a
            source = np.zeros((total, total, 3, 3))
            source[sites[mine, 0], sites[mine, 1]] = values[0][mine, axis]
            source = source.transpose(0, 2, 1, 3).reshape(3 * total, 3 * total)
            changes = [_response(density, source, None, None)[0]]
            if fourth is not None:
                start = None if starts is None else starts[row]
                change, solution = _response(density, source, fourth, start)
                changes.append(change)
                solutions.append(solution)
            found.append([third(change).reshape(total, 3) for change in changes])
        found = np.array(found)  # (rows, 1 or 2, N, 3)
        return [
            parameters + inverse @ found[:, k].reshape(-1)
            for k in range(found.shape[1])
        ], solutions

    change, values = solved(*whole)
    best, solutions = hessian(samples.parameters, values, None)
    others = []
    for a, b in zip(left, right):
        other, less = solved(whole[0] - a, whole[1] - b)
        parameters = samples.parameters + other - change
        others.append(hessian(parameters, less, solutions or None)[0][-1])

    def made(parameters: np.ndarray) -> Phonons:
        return Phonons(
            phonons.cell,
            samples.matrix,
            problem.constants(parameters),
            problem.masses[:n],
        )

    without = tuple(made(p) for p in others)
    bubble, result = made(best[0]), made(best[-1])
    if len(best) == 1:
        bubble = result
    q = _commensurate(samples.cell.box.matrix, samples.matrix)
    squares, errors = _squares(result, without, q)
    # near a square of zero, the frequency is known to the root of its error
    slope = np.maximum(2 * np.sqrt(np.abs(squares)), np.sqrt(errors))
    errors = errors / np.maximum(slope, 1e-12)
    return FreeEnergyCurvature(
        phonons=result,
        bubble=bubble,
        temperature=temperature,
        quantum=quantum,
        frequency_error=float(np.sqrt(np.mean(errors**2))),
        wave_vectors=q,
        constants=_averaged(phonons, clusters, values, cutoff_third, cutoff_fourth),
        _without=without,
    )


def _averaged(
    phonons: Phonons,
    clusters: list[_Clusters],
    values: list[np.ndarray],
    cutoff_third: float,
    cutoff_fourth: float | None,
) -> ForceConstants:
    n, count = phonons.force_constants.shape[:2]
    third = np.zeros((n, count, count, 3, 3, 3))
    sets = clusters[0]
    third[sets.first, sets.sites[:, 0], sets.sites[:, 1]] = values[0]
    fourth = None
    if len(clusters) > 1:
        sets = clusters[1]
        atoms = np.column_stack([sets.first, sets.atoms])
        fourth = FourthOrder(phonons.cell, atoms, sets.cells, values[1])
    result = ForceConstants(
        phonons.cell, phonons.supercell, phonons.force_constants, third, fourth=fourth
    )
    object.__setattr__(result, "cutoff_third", cutoff_third)
    object.__setattr__(result, "parameters_third", int(clusters[0].null.shape[1]))
    if fourth is not None:
        object.__setattr__(result, "cutoff_fourth", cutoff_fourth)
        object.__setattr__(result, "parameters_fourth", int(clusters[1].null.shape[1]))
    return result
