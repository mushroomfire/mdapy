# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Linear spin-wave theory of the magnetic structures of a SpinHamiltonian:
the energies of the magnons, their density of states, the moment they take
away and what they scatter of neutrons.

The energy and the sense of the precession are those of SpinHamiltonian,

    E = -sum_{i != j} e_i . J_ij e_j - sum_i K_i (e_i . n_i)^2 - mu_B sum_i m_i e_i . B
    hbar de/dt = g (-dE/dm) x e,    g = 2,    S = m / 2.

With v the moments of the structure, H_ij(k) = -2 sum_R J_ij(R) exp(i k . r)
+ delta_ij (h_i . v_i - 2 K_i n_i n_i^T) is the second derivative of E for small
turns t of the moments, h_i = -dE/de_i. In the frame a x b = v of each moment,
w = a - i b (the spin points along -v), t = (conj(w) b + w b^+) / sqrt(2 S) makes

    E = 1/2 sum_k x^+ M(k) x,    x = (b_k, b^+_-k),
    M = [[A(k), B(k)], [B(k)^+, conj(A(-k))]],
    A_ij = w_i^T H_ij conj(w_j) / (2 sqrt(S_i S_j)),  B_ij the same with w_j.

With M = K^+ K from its eigenvectors, which a zero mode does not stop, the
eigenvalues of K g K^+, g = diag(1, -1), are the energies w(k) and -w(-k), and
of its eigenvectors V the amplitudes T = g K^+ V |w|^(-1/2) g diagonalize M.

A spiral, whose moments turn by 2 pi q . R about n from cell to cell, is solved
in the frame that turns with it. That is exact where its turns leave the
Hamiltonian as it is, which is checked."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy._magnetic_tables import J0
from mdapy.calculators._spin import SpinHamiltonian
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.properties import _paths
from mdapy.properties._phonons import (
    _mesh,
    _repeat,
    _sections,
    _tetrahedra,
    _tetrahedron_dos,
)
from mdapy.units import BOLTZMANN

_KB = 1e3 * BOLTZMANN  # meV/K
_G = 2.0
# a structure is at rest when the torque on each moment is below this fraction of
# the largest field, and at a minimum when no eigenvalue of M lies further below
# 0 than this fraction of its largest; waves below the same are zero modes, whose
# energy is the root of a rounding error
_REST = 1e-6
_ZERO = 1e-6
# the memory of the matrices of the wave vectors solved at once, bytes
_AT_ONCE = 32e6
# the loss of moment on meshes of N, N/2 and N/4 points settles when its last
# change is at most this part of the one before: 1/2 where it goes as 1/N, 1 where
# it grows as ln N
_SETTLED = 0.8


def _cross_matrix(n: np.ndarray) -> np.ndarray:
    return np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]], float)


def _turn(n: np.ndarray, angle: ArrayLike) -> np.ndarray:
    """(..., 3, 3) the turns about n by an angle, counterclockwise seen from +n."""
    angle = np.asarray(angle, float)[..., None, None]
    nn = np.outer(n, n)
    return np.cos(angle) * (np.eye(3) - nn) + np.sin(angle) * _cross_matrix(n) + nn


def _occupation(energies: np.ndarray, temperature: float) -> np.ndarray:
    """The mean number of magnons of each energy, meV."""
    if temperature == 0:
        return np.zeros_like(energies)
    with np.errstate(over="ignore", divide="ignore"):
        return 1.0 / np.expm1(energies / (_KB * temperature))


def _gaussians(lines: np.ndarray, weights: np.ndarray, grid: np.ndarray, fwhm: float):
    """(E,) the sum of Gaussians of the lines at each energy of grid; lines
    without a weight (NaN) are left out."""
    sigma = fwhm / math.sqrt(8 * math.log(2))
    known = np.isfinite(weights) & (weights != 0)
    shape = np.exp(-0.5 * ((grid[:, None] - lines[known]) / sigma) ** 2)
    return shape @ weights[known] / (sigma * math.sqrt(2 * math.pi))


def _grid(energies: ArrayLike, resolution: float) -> np.ndarray:
    grid = np.asarray(energies, dtype=float)
    if grid.ndim != 1 or len(grid) == 0 or not np.isfinite(grid).all():
        raise InvalidParameter("energies must be (E,) finite numbers in meV")
    if not (np.isfinite(resolution) and resolution > 0):
        raise InvalidParameter(f"resolution must be positive, in meV, not {resolution}")
    return grid


def _temperatures(values: ArrayLike) -> np.ndarray:
    t = np.atleast_1d(np.asarray(values, dtype=float))
    if t.ndim != 1 or not (np.isfinite(t) & (t >= 0)).all():
        raise InvalidParameter("a temperature must be finite and not negative, in K")
    return t


@dataclass(frozen=True)
class MagnonBandStructure(Result):
    """The energies of magnons along a path through the Brillouin zone.

    Attributes
    ----------
    q : numpy.ndarray
        (P, 3) float64 wave vectors in units of the reciprocal lattice vectors
        of the cell.
    distances : numpy.ndarray
        (P,) float64 distance of each wave vector along the path, in 1/Å.
    energies : numpy.ndarray
        (P, N) float64 energies in meV, ascending at each wave vector, one for
        each magnetic atom of the cell.
    labels : tuple of (float64, str)
        The distance and the label of each special point; two points that
        meet at a break of the path share a label such as "U|K".
    """

    q: np.ndarray
    distances: np.ndarray
    energies: np.ndarray
    labels: tuple[tuple[float, str], ...]


@dataclass(frozen=True)
class MagnonDOS(Result):
    """The density of states of magnons per magnetic atom.

    Attributes
    ----------
    energies : numpy.ndarray
        (E,) float64 energies in meV.
    dos : numpy.ndarray
        (E,) float64 states per meV per magnetic atom; it integrates to 1.
    """

    energies: np.ndarray
    dos: np.ndarray


@dataclass(frozen=True)
class MagnonMoments(Result):
    """The mean moments of the atoms, less what the magnons take away.

    Attributes
    ----------
    temperatures : numpy.ndarray
        (T,) float64 the temperatures in K.
    moments : numpy.ndarray
        (T, N) float64 the mean moment of each atom of the cell along its
        direction in the structure, Bohr magnetons, for an infinitely fine
        mesh; 0 for an atom without a moment and NaN where the meshes do not
        settle.
    errors : numpy.ndarray
        (T, N) float64 the change of the moments when they are found from
        meshes half as fine, Bohr magnetons.
    settled : numpy.ndarray
        (T, N) bool whether the loss of moment goes to a limit on finer meshes.
    losses : numpy.ndarray
        (3, T, N) float64 the loss of moment on meshes of a quarter, a half and
        all of ``mesh``, Bohr magnetons.
    mesh : numpy.ndarray
        (3,) int64 the wave vectors along each reciprocal lattice vector.
    """

    temperatures: np.ndarray
    moments: np.ndarray
    errors: np.ndarray
    settled: np.ndarray
    losses: np.ndarray
    mesh: np.ndarray


@dataclass(frozen=True)
class MagnonSpectrum(Result):
    """The intensity of unpolarized neutrons scattered by magnons, as a map.

    Attributes
    ----------
    energies : numpy.ndarray
        (E,) float64 the energy that the neutron loses, meV.
    intensity : numpy.ndarray
        (Q, E) float64 μB² per meV per atom of the cell.
    lengths : numpy.ndarray
        (Q,) float64 the length of each wave vector, 1/Å.
    distances : numpy.ndarray or None
        (Q,) float64 the distance of each along the path of a band structure,
        1/Å; None for other wave vectors.
    labels : tuple of (float64, str) or None
        The distance and the label of each special point of the path, or None.
    """

    energies: np.ndarray
    intensity: np.ndarray
    lengths: np.ndarray
    distances: np.ndarray | None = None
    labels: tuple[tuple[float, str], ...] | None = None


@dataclass(frozen=True)
class MagnonScattering(Result):
    """What magnons scatter of neutrons at each wave vector, line by line.

    There are two lines for each magnon, where the neutron makes it and where it
    takes one up; in a spiral each magnon is seen at up to three wave vectors.

    Attributes
    ----------
    energies : numpy.ndarray
        (Q, L) float64 the energy that the neutron loses, meV; negative where it
        gains energy.
    tensor : numpy.ndarray
        (Q, L, 3, 3) complex128 the correlation S of the x, y and z components
        of the moments in each line, μB² per atom of the cell. NaN for a magnon
        of zero energy, whose intensity has no limit.
    intensity : numpy.ndarray
        (Q, L) float64 what unpolarized neutrons see of it, the part across the
        wave vector, μB² per atom; at a wave vector of zero the mean over its
        directions.
    lengths : numpy.ndarray
        (Q,) float64 the length of each wave vector, 1/Å.
    distances : numpy.ndarray or None
        (Q,) float64 the distance of each along the path of a band structure,
        1/Å; None for other wave vectors.
    labels : tuple of (float64, str) or None
        The distance and the label of each special point of the path, or None.
    """

    energies: np.ndarray
    tensor: np.ndarray
    intensity: np.ndarray
    lengths: np.ndarray
    distances: np.ndarray | None = None
    labels: tuple[tuple[float, str], ...] | None = None

    def spectrum(self, energies: ArrayLike, resolution: float) -> MagnonSpectrum:
        """The intensity of unpolarized neutrons against energy, each line a
        Gaussian. Magnons of zero energy, whose intensity has no limit, are left
        out.

        Parameters
        ----------
        energies : array_like of float64
            (E,) the energies in meV.
        resolution : float64
            The full width at half maximum of a line, meV.

        Returns
        -------
        MagnonSpectrum
            The map, which ``mdapy.visualization.plot.magnon_spectrum`` draws.

        Raises
        ------
        InvalidParameter
            If the energies are not a list of finite numbers or the resolution
            is not positive.
        """
        grid = _grid(energies, resolution)
        rows = [
            _gaussians(e, w, grid, resolution)
            for e, w in zip(self.energies, self.intensity)
        ]
        return MagnonSpectrum(
            energies=grid.copy(),
            intensity=np.array(rows),
            lengths=self.lengths,
            distances=self.distances,
            labels=self.labels,
        )


class SpinWaves:
    """The magnons of a magnetic structure in linear spin-wave theory.

    Made by ``spin_waves``. Wave vectors are in units of the reciprocal lattice
    vectors of the cell, as in ``mdapy.properties.phonons.Phonons``. For a spiral
    they are those of the frame that turns with the moments, except in
    ``scattering`` and ``powder``, where they are those of the neutron.

    Attributes
    ----------
    system : System
        The cell with the moments of the structure, those found with ``relax``.
    spiral : numpy.ndarray or None
        (3,) float64 the wave vector of a spiral.
    axis : numpy.ndarray
        (3,) float64 the unit vector about which the moments of a spiral turn.
    """

    def __init__(
        self,
        system: System,
        hamiltonian: SpinHamiltonian,
        spiral: np.ndarray | None,
        axis: np.ndarray,
        relax: bool,
    ):
        terms = hamiltonian._spin_terms(system, None)
        atoms = len(terms.sizes)
        has = np.flatnonzero(terms.sizes > 0)
        if len(has) == 0:
            raise InvalidParameter("no atom has a moment")
        place = np.full(atoms, -1)
        place[has] = np.arange(len(has))
        i = np.repeat(np.arange(atoms), np.diff(terms.offsets))
        full = terms.couplings[:, None, None] * np.eye(3)
        if terms.kinds is not None:
            full = full + terms.table[terms.kinds]
        live = np.abs(full).max(axis=(1, 2)) > 0
        # of each magnetic atom and of each pair that interacts, energies in meV
        self.__has, self.__atoms = has, atoms
        self.__i, self.__j = place[i[live]], place[np.asarray(terms.j)[live]]
        self.__couplings = 1e3 * full[live]
        self.__vectors = np.asarray(terms.vectors)[live]
        self.__sizes = terms.sizes[has]
        self.__spins = self.__sizes / _G
        self.__anisotropy = 1e3 * np.broadcast_to(terms.anisotropy, atoms)[has]
        self.__axes = np.broadcast_to(terms.axis, (atoms, 3))[has]
        self.__magnet = 1e3 * terms.fields[has]
        self.__v = terms.directions[has].copy()
        self.__positions = np.array(system["positions"], dtype=float)[has]
        self.__reciprocal = 2 * np.pi * np.linalg.inv(np.array(system.box.matrix)).T
        # the turns after which a spiral is as it was: 1, 2, or 0 for more
        self.__order = 1
        self.spiral, self.axis = spiral, axis
        self.axis.flags.writeable = False
        scale = np.abs(self.__fields()).max()
        if scale == 0:
            raise InvalidParameter("nothing acts on the moments")
        if spiral is not None:
            self.spiral.flags.writeable = False
            self.__into_turning_frame(system, scale)
        if relax:
            self.__relax(scale)
        self.__check_rest(relax)
        moments = np.zeros((atoms, 3))
        moments[has] = self.__v * self.__sizes[:, None]
        self.system = system.with_columns(magmoms=moments) if relax else system
        self.__prepare()

    def __repr__(self) -> str:
        n = len(self.__has)
        spiral = "" if self.spiral is None else f", spiral={self.spiral.tolist()}"
        return f"SpinWaves({n} magnetic atom{'s' if n > 1 else ''}{spiral})"

    def __into_turning_frame(self, system: System, scale: float) -> None:
        turns = self.spiral - np.round(self.spiral)
        half = 2 * turns - np.round(2 * turns)
        if np.abs(turns).max() > 1e-8:
            self.__order = 2 if np.abs(half).max() < 1e-8 else 0
            # a tensor of rank two that a third of a turn or less leaves as it is
            # is left so by every turn: one turn by any other angle tells
            r = _turn(self.axis, np.pi if self.__order == 2 else 1.0)
            easy = self.__anisotropy[:, None, None] * np.einsum(
                "ia,ib->iab", self.__axes, self.__axes
            )
            for what, change in (
                ("exchange or its dmi", r.T @ self.__couplings @ r - self.__couplings),
                ("anisotropy", r.T @ easy @ r - easy),
                ("field", self.__magnet @ r - self.__magnet),
            ):
                if change.size and np.abs(change).max() > 1e-8 * scale:
                    raise InvalidParameter(
                        f"the {what} does not stay the same when the moments turn "
                        f"about the axis {self.axis.tolist()}, so that this spiral "
                        "has no cell of its own: make a supercell of it with "
                        "mdapy.properties.magnetism.spiral_supercell"
                    )
        x = self.__positions
        cells = (self.__vectors - x[self.__j] + x[self.__i]) @ np.linalg.inv(
            np.array(system.box.matrix)
        )
        self.__couplings = self.__couplings @ _turn(
            self.axis, 2 * np.pi * np.round(cells) @ self.spiral
        )

    def __fields(self) -> np.ndarray:
        """(N, 3) -dE/de of each moment, meV."""
        pull = np.einsum("pab,pb->pa", self.__couplings, self.__v[self.__j])
        out = np.stack(
            [
                np.bincount(self.__i, weights=pull[:, a], minlength=len(self.__v))
                for a in range(3)
            ],
            axis=1,
        )
        along = np.einsum("ia,ia->i", self.__v, self.__axes)
        easy = 2 * (self.__anisotropy * along)[:, None] * self.__axes
        return 2 * out + easy + self.__magnet

    def __torques(self) -> np.ndarray:
        return np.linalg.norm(np.cross(self.__v, self.__fields()), axis=1)

    def __check_rest(self, relaxed: bool) -> None:
        torques = self.__torques()
        scale = np.abs(self.__fields()).max()
        worst = int(torques.argmax())
        if torques[worst] <= _REST * scale:
            return
        size = (
            f"the torque on atom {self.__has[worst]} is {torques[worst]:.3g} meV, "
            f"{torques[worst] / scale:.2g} of the largest field"
        )
        if relaxed:
            raise CalculationFailed(f"the moments did not come to rest: {size}")
        raise InvalidParameter(
            f"the moments are not at rest: {size}, and {_REST:g} is allowed. "
            "relax=True turns them to the nearest structure at rest, also where "
            "they are only rounded"
        )

    def __relax(self, scale: float) -> None:
        """Turns the moments to the nearest minimum of the energy: into their
        fields, held back so that the energy never rises, then Newton's steps."""
        for _ in range(5000):
            new = self.__fields() + scale * self.__v
            self.__v = new / np.linalg.norm(new, axis=1)[:, None]
            if self.__torques().max() < 1e-3 * scale:
                break
        n = len(self.__v)
        for _ in range(50):
            h = self.__fields()
            if self.__torques().max() < 1e-13 * scale:
                break
            frame = np.stack(self.__frames(), 1)  # (N, 2, 3)
            second = np.einsum("iua,iajb,jvb->iujv", frame, self.__hessian(), frame)
            values, modes = np.linalg.eigh(second.reshape(2 * n, 2 * n))
            # what costs no energy, such as a turn of all moments, is left alone
            stiff = np.abs(values) > 1e-7 * np.abs(values).max()
            push = modes[:, stiff].T @ np.einsum("iua,ia->iu", frame, h).reshape(-1)
            step = modes[:, stiff] @ (push / np.abs(values[stiff]))
            step *= min(1.0, 0.3 / max(np.abs(step).max(), 1e-300))
            new = self.__v + np.einsum("iu,iua->ia", step.reshape(n, 2), frame)
            self.__v = new / np.linalg.norm(new, axis=1)[:, None]

    def __hessian(self) -> np.ndarray:
        """(N, 3, N, 3) the second derivative of the energy for turns that are the
        same in every cell, meV."""
        n = len(self.__v)
        out = np.zeros((n, n, 3, 3))
        np.add.at(out, (self.__i, self.__j), -2 * self.__couplings)
        d = np.arange(n)
        along = np.einsum("ia,ia->i", self.__fields(), self.__v)
        out[d, d] += along[:, None, None] * np.eye(3)
        out[d, d] -= 2 * np.einsum(
            "i,ia,ib->iab", self.__anisotropy, self.__axes, self.__axes
        )
        return out.transpose(0, 2, 1, 3)

    def __frames(self) -> tuple[np.ndarray, np.ndarray]:
        """Two unit vectors across each moment, a x b = v."""
        pick = np.eye(3)[np.argmin(np.abs(self.__v), axis=1)]
        a = np.cross(pick, self.__v)
        a /= np.linalg.norm(a, axis=1)[:, None]
        return a, np.cross(self.__v, a)

    def __prepare(self) -> None:
        """What M(k) is made of: for each pair its parts of A and B, pairs of the
        same two atoms of the cell together, and the diagonals."""
        a, b = self.__frames()
        w = a - 1j * b
        i, j, s = self.__i, self.__j, self.__spins
        n = len(s)
        left = np.einsum("pa,pab->pb", w[i], -self.__couplings)
        left /= np.sqrt(s[i] * s[j])[:, None]
        part_a = np.einsum("pb,pb->p", left, w[j].conj())
        part_b = np.einsum("pb,pb->p", left, w[j])
        along = np.einsum("ia,ia->i", self.__fields(), self.__v)
        across = np.einsum("ia,ia->i", w, self.__axes)
        self.__diagonal_a = (along - self.__anisotropy * np.abs(across) ** 2) / s
        self.__diagonal_b = -self.__anisotropy * across**2 / s
        block = i * n + j
        order = np.argsort(block, kind="stable")
        self.__blocks, self.__starts = np.unique(block[order], return_index=True)
        self.__ordered = self.__vectors[order]
        self.__parts = np.stack([part_a, part_b, part_a.conj(), part_b.conj()])
        self.__parts = self.__parts[:, order]
        self.__w = w

    def __matrices(self, k: np.ndarray) -> np.ndarray:
        """(Q, 2N, 2N) M of wave vectors k, 1/Å."""
        n, count = len(self.__spins), len(k)
        m = np.zeros((count, 2 * n, 2 * n), complex)
        if len(self.__blocks):
            phase = np.exp(1j * (k @ self.__ordered.T))
            corners = ((0, 0), (0, 1), (1, 1), (1, 0))
            for part, (r, s) in zip(self.__parts, corners):
                block = np.zeros((count, n * n), complex)
                block[:, self.__blocks] = np.add.reduceat(
                    phase * part, self.__starts, axis=1
                )
                m[:, r * n : (r + 1) * n, s * n : (s + 1) * n] = block.reshape(
                    count, n, n
                )
        d = np.arange(n)
        m[:, d, d] += self.__diagonal_a
        m[:, n + d, n + d] += self.__diagonal_a
        m[:, d, n + d] += self.__diagonal_b
        m[:, n + d, d] += self.__diagonal_b.conj()
        return m

    def __solve(self, k: np.ndarray, vectors: bool):
        """For wave vectors k in 1/Å the energies (Q, 2N) in meV, the first N those
        of k, ascending, and the others minus those of -k; which are zero modes,
        (Q, 2N) bool; and with vectors T, (Q, 2N, 2N)."""
        n = len(self.__spins)
        size = 16 * (4 * n * n * 6 + len(self.__ordered))
        step = max(1, int(_AT_ONCE // size))
        parts = [
            self.__solve_some(k[at : at + step], vectors)
            for at in range(0, len(k), step)
        ]
        energies, zero, amplitudes = zip(*parts)
        return (
            np.concatenate(energies),
            np.concatenate(zero),
            np.concatenate(amplitudes) if vectors else None,
        )

    def __solve_some(self, k: np.ndarray, vectors: bool):
        n = len(self.__spins)
        g = np.repeat([1.0, -1.0], n)
        values, modes = np.linalg.eigh(self.__matrices(k))
        scale = np.abs(values).max(axis=1)
        low = values[:, 0] + _ZERO * scale
        if low.min() < 0:
            at = int(low.argmin())
            q = np.round(k[at] @ np.linalg.inv(self.__reciprocal), 4) + 0.0
            raise InvalidParameter(
                f"the magnetic structure is not a minimum of the energy: waves of "
                f"q = {tuple(q.tolist())} lower it (curvature {values[at, 0]:.3g} meV)"
            )
        root = np.sqrt(np.clip(values, 0, None))[:, :, None]
        root = root * modes.conj().transpose(0, 2, 1)
        product = (root * g) @ root.conj().transpose(0, 2, 1)
        pick = np.r_[np.arange(n, 2 * n), np.arange(n - 1, -1, -1)]
        if not vectors:
            energies = np.linalg.eigvalsh(product)[:, pick]
            return energies, np.abs(energies) < _ZERO * scale[:, None], None
        energies, turned = np.linalg.eigh(product)
        energies, turned = energies[:, pick], turned[:, :, pick]
        zero = np.abs(energies) < _ZERO * scale[:, None]
        norm = np.sqrt(np.where(zero, 1.0, np.abs(energies)))
        t = root.conj().transpose(0, 2, 1) @ turned / norm[:, None, :]
        return energies, zero, g[:, None] * t * g

    def __wave_vectors(self, q: ArrayLike) -> np.ndarray:
        q = np.atleast_2d(np.asarray(q, dtype=float))
        if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
            raise InvalidParameter("q must be (3,) or (Q, 3) finite numbers")
        return q

    def energies(self, q: ArrayLike) -> np.ndarray:
        """The energies of the magnons at wave vectors.

        Parameters
        ----------
        q : array_like of float64
            (3,) or (Q, 3) wave vectors in units of the reciprocal lattice
            vectors.

        Returns
        -------
        numpy.ndarray
            (Q, N) float64 meV, ascending at each wave vector, one for each
            magnetic atom of the cell.

        Raises
        ------
        InvalidParameter
            If a wave of one of these wave vectors lowers the energy of the
            structure.
        """
        k = self.__wave_vectors(q) @ self.__reciprocal
        return self.__solve(k, vectors=False)[0][:, : len(self.__spins)]

    def band_structure(
        self,
        path: str | Sequence[Sequence[tuple[str, ArrayLike]]],
        *,
        points: int = 51,
    ) -> MagnonBandStructure:
        """The energies of the magnons along a path through the Brillouin zone.

        Parameters
        ----------
        path : str or sequence of sequences of (str, array_like)
            As in ``Phonons.band_structure``: "auto" for the standard path of the
            crystal by its symmetry, which does not see the moments; "sc",
            "fcc", "bcc" or "hexagonal"; or the sections of a path, each a
            sequence of labeled wave vectors.
        points : int32, optional
            Number of wave vectors on each line, its ends included. Default 51.

        Returns
        -------
        MagnonBandStructure
            The wave vectors, their distances along the path, the energies and
            the labels of the special points.

        Raises
        ------
        InvalidParameter
            For a path that is none of these, or as ``energies``.
        """
        q, distances, labels, _ = _paths.sample(
            _sections(self.system, path), points, self.__reciprocal
        )
        return MagnonBandStructure(
            q=q, distances=distances, energies=self.energies(q), labels=labels
        )

    def dos(
        self, mesh: int | ArrayLike = 20, *, energies: ArrayLike | None = None
    ) -> MagnonDOS:
        """The density of states of the magnons, by the tetrahedron method.

        Parameters
        ----------
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, of a mesh
            through Γ. Default 20.
        energies : array_like of float64, optional
            The energies in meV at which to compute it. Default 501 from 0 to a
            little above the highest.

        Returns
        -------
        MagnonDOS
            The energies and the density of states per magnetic atom.

        Raises
        ------
        InvalidParameter
            For a mesh that is not positive, or as ``energies``.
        """
        counts = _repeat(mesh, "mesh")
        values = self.energies(_mesh(counts))
        if energies is None:
            grid = np.linspace(0.0, 1.05 * values.max(), 501)
        else:
            grid = _grid(energies, 1.0).copy()
        corners = _tetrahedra(counts, self.__reciprocal)
        dos = np.zeros(len(grid))
        for band in values.T:
            for at in range(0, len(corners), 4096):
                dos += _tetrahedron_dos(band[corners[at : at + 4096]], grid).sum(axis=0)
        return MagnonDOS(energies=grid, dos=dos / (len(corners) * values.shape[1]))

    def moments(
        self, temperatures: ArrayLike, mesh: int | ArrayLike = 32
    ) -> MagnonMoments:
        """The mean moment of each atom at low temperatures, less what the magnons
        take away: at 0 K by their zero-point motion, above it also by heat.

        The loss is computed on meshes of ``mesh``, a half and a quarter of it,
        and taken to an infinitely fine one. Where it grows without a limit, as in
        a plane or a chain without anisotropy above 0 K, ``settled`` is False and
        the moment NaN.

        Parameters
        ----------
        temperatures : float64 or array_like of float64
            (T,) the temperatures in K.
        mesh : int32 or array_like, optional
            Number of wave vectors along each reciprocal lattice vector, a
            multiple of 4, or 1 along a direction without interactions. Default 32.

        Returns
        -------
        MagnonMoments
            The moments, their errors and the losses on the three meshes.

        Raises
        ------
        InvalidParameter
            For a negative temperature or another mesh, or as ``energies``.
        """
        t = _temperatures(temperatures)
        counts = _repeat(mesh, "mesh")
        if ((counts % 4 != 0) & (counts != 1)).any() or (counts == 1).all():
            raise InvalidParameter(f"a mesh has multiples of 4, or 1, not {mesh!r}")
        losses = np.zeros((3, len(t), self.__atoms))
        for at, part in enumerate((4, 2, 1)):
            losses[at][:, self.__has] = self.__loss(
                np.where(counts == 1, 1, counts // part), t
            )
        before, last = losses[1] - losses[0], losses[2] - losses[1]
        sizes = np.zeros(self.__atoms)
        sizes[self.__has] = self.__sizes
        settled = np.abs(last) <= np.maximum(_SETTLED * np.abs(before), 1e-7 * sizes)
        return MagnonMoments(
            temperatures=t.copy(),
            moments=np.where(settled, sizes - losses[2] - last, np.nan),
            errors=np.abs(2 * last - before),
            settled=settled,
            losses=losses,
            mesh=counts,
        )

    def __loss(self, counts: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
        """(T, N) g <b^+ b> of each moment on a mesh half a step off Γ."""
        n = len(self.__spins)
        q = _mesh(counts) + np.where(counts == 1, 0.0, 0.5 / counts)
        total = np.zeros((len(temperatures), n))
        step = max(1, int(_AT_ONCE // (64 * n * n)))
        for at in range(0, len(q), step):
            e, zero, t = self.__solve(q[at : at + step] @ self.__reciprocal, True)
            weight = np.abs(t[:, :n]) ** 2  # (Q, N, 2N)
            for row, temperature in zip(total, temperatures):
                number = _occupation(np.abs(e), temperature)
                number[:, n:] += 1.0
                row += np.einsum("qin,qn->i", weight, np.where(zero, 0.0, number))
        return _G * total / len(q)

    def __form_factors(
        self, form_factors: Mapping[str, str | Sequence[float]] | None, k: np.ndarray
    ) -> np.ndarray:
        """(Q, N) the form factor of each magnetic atom at wave vectors k, 1/Å."""
        out = np.ones((len(k), len(self.__has)))
        if form_factors is None:
            return out
        if "element" not in self.system.table.columns:
            raise MissingProperty("form factors need the column element")
        elements = self.system.table["element"].cast(str).to_numpy()[self.__has]
        s2 = (k * k).sum(axis=1) / (4 * np.pi) ** 2
        for element in np.unique(elements):
            if element not in form_factors:
                raise InvalidParameter(f"form_factors has none for {element}")
            ion = form_factors[element]
            if isinstance(ion, str):
                if ion not in J0:
                    raise InvalidParameter(
                        f"no form factor of {ion!r} is known: give its coefficients "
                        "(A, a, B, b, C, c, D), or one of "
                        + ", ".join(x for x in J0 if x.startswith(element))
                    )
                ion = J0[ion]
            c = np.asarray(ion, dtype=float)
            if c.ndim != 1 or len(c) % 2 == 0 or not np.isfinite(c).all():
                raise InvalidParameter(
                    f"the form factor of {element} must be the name of an ion or "
                    "coefficients (A, a, B, b, ..., D)"
                )
            f = np.exp(-np.outer(s2, c[1:-1:2])) @ c[:-1:2] + c[-1]
            out[:, elements == element] = f[:, None]
        return out

    def __lines(self, k: np.ndarray, temperature: float, form: np.ndarray):
        """The energies (Q, L), the tensors (Q, L, 3, 3) and the unpolarized
        intensities (Q, L) of the lines at wave vectors k, 1/Å."""
        n = len(self.__spins)
        nn = np.outer(self.axis, self.axis)
        parts = [(np.eye(3) + 0j, 0.0)]
        if self.__order == 2:
            # k - Q and k + Q are one wave, so their amplitudes add
            parts = [(nn + 0j, 0.0), (np.eye(3) - nn + 0j, 1.0)]
        elif self.__order == 0:
            turning = 0.5 * (np.eye(3) - nn - 1j * _cross_matrix(self.axis))
            parts = [(nn + 0j, 0.0), (turning, 1.0), (turning.conj(), -1.0)]
        turn = np.zeros(3) if self.spiral is None else self.spiral @ self.__reciprocal
        energies, tensors = [], []
        for part, sign in parts:
            e, zero, t = self.__solve(k - sign * turn, True)
            # the moments of M_k = sum_i m_i f_i exp(-i k . r_i) e_i. The phase of
            # the turn belongs to the cell, those of the waves to the positions
            c = form * self.__sizes / np.sqrt(2 * self.__spins)
            c = c * np.exp(-1j * sign * self.__positions @ turn)
            down = self.__w.conj() @ part.T
            up = self.__w @ part.T
            f = np.einsum("qi,ia,qin->qna", c, down, t[:, :n])
            f += np.einsum("qi,ia,qin->qna", c, up, t[:, n:])
            number = _occupation(np.abs(e), temperature)
            number[:, :n] += 1.0
            number = np.where(zero, np.nan, number)
            energies.append(e)
            tensors.append(
                np.einsum("qna,qnb->qnab", f, f.conj())
                * (number / self.__atoms)[..., None, None]
            )
        tensor = np.concatenate(tensors, axis=1)
        square = (k * k).sum(axis=1)
        direction = k / np.sqrt(np.where(square == 0, 1.0, square))[:, None]
        trace = np.einsum("qnaa->qn", tensor).real
        along = np.einsum("qa,qnab,qb->qn", direction, tensor, direction).real
        seen = np.where(square[:, None] == 0, 2 / 3 * trace, trace - along)
        return np.concatenate(energies, axis=1), tensor, seen

    def scattering(
        self,
        q: ArrayLike | MagnonBandStructure,
        temperature: float = 0.0,
        *,
        form_factors: Mapping[str, str | Sequence[float]] | None = None,
    ) -> MagnonScattering:
        """What the magnons scatter of neutrons at wave vectors, each magnon a
        line without width.

        Parameters
        ----------
        q : array_like of float64 or MagnonBandStructure
            (3,) or (Q, 3) the wave vectors that the neutron gives to the
            crystal, in units of the reciprocal lattice vectors, of any
            Brillouin zone; or a band structure, for those of its path.
        temperature : float64, optional
            The temperature of the magnons in K. Default 0.
        form_factors : mapping of str to str or sequence of float64, optional
            For each magnetic element its ion, such as ``{"Mn": "Mn2+"}``, or the
            coefficients (A, a, B, b, C, c, D) of f = A exp(-a s²) + B exp(-b s²)
            + C exp(-c s²) + D, s = q / 4π in 1/Å. Default 1 at every q.

        Returns
        -------
        MagnonScattering
            The energies and intensities of the lines.

        Raises
        ------
        InvalidParameter
            For a negative temperature, an element without a form factor or an
            unknown ion, or as ``energies``.
        MissingProperty
            For form factors without the column element.
        """
        path = isinstance(q, MagnonBandStructure)
        k = self.__wave_vectors(q.q if path else q) @ self.__reciprocal
        t = self.__one_temperature(temperature)
        energies, tensor, seen = self.__lines(
            k, t, self.__form_factors(form_factors, k)
        )
        return MagnonScattering(
            energies=energies,
            tensor=tensor,
            intensity=seen,
            lengths=np.linalg.norm(k, axis=1),
            distances=q.distances if path else None,
            labels=q.labels if path else None,
        )

    @staticmethod
    def __one_temperature(temperature: float) -> float:
        t = _temperatures(temperature)
        if len(t) != 1:
            raise InvalidParameter("temperature must be one number, in K")
        return float(t[0])

    def powder(
        self,
        lengths: ArrayLike,
        energies: ArrayLike,
        resolution: float,
        temperature: float = 0.0,
        *,
        form_factors: Mapping[str, str | Sequence[float]] | None = None,
        directions: int = 1000,
    ) -> MagnonSpectrum:
        """The intensity of unpolarized neutrons from a powder, the mean over the
        directions of the wave vector. Magnons of zero energy, whose intensity has
        no limit, are left out.

        Parameters
        ----------
        lengths : array_like of float64
            (Q,) the lengths of the wave vectors in 1/Å, positive.
        energies : array_like of float64
            (E,) the energies in meV.
        resolution : float64
            The full width at half maximum of a line, meV.
        temperature : float64, optional
            The temperature of the magnons in K. Default 0.
        form_factors : mapping of str to str or sequence of float64, optional
            As in ``scattering``.
        directions : int32, optional
            The number of directions, spread evenly over the sphere. Default
            1000.

        Returns
        -------
        MagnonSpectrum
            The map, which ``mdapy.visualization.plot.magnon_spectrum`` draws.

        Raises
        ------
        InvalidParameter
            For lengths, a resolution or a number of directions that are not
            positive, or as ``scattering``.
        """
        grid = _grid(energies, resolution)
        t = self.__one_temperature(temperature)
        size = np.atleast_1d(np.asarray(lengths, dtype=float))
        if size.ndim != 1 or not (np.isfinite(size) & (size > 0)).all():
            raise InvalidParameter("lengths must be positive, in 1/Å")
        if int(directions) < 1:
            raise InvalidParameter(f"directions must be positive, not {directions!r}")
        # the points of Fibonacci's spiral on the sphere
        at = np.arange(int(directions)) + 0.5
        z = 1 - 2 * at / len(at)
        angle = np.pi * (1 + math.sqrt(5)) * at
        across = np.sqrt(1 - z * z)
        sphere = np.stack([across * np.cos(angle), across * np.sin(angle), z], axis=1)
        rows = []
        for q in size:
            k = q * sphere
            e, _, seen = self.__lines(k, t, self.__form_factors(form_factors, k))
            # lines of one bin of a tenth of the resolution drawn as one
            width = 0.1 * resolution
            kept = np.isfinite(seen) & (seen != 0)
            bins = np.round(e[kept] / width)
            bins, where = np.unique(bins, return_inverse=True)
            weights = np.bincount(where, weights=seen[kept], minlength=len(bins))
            centers = np.bincount(where, weights=(e * seen)[kept], minlength=len(bins))
            centers = centers / np.where(weights == 0, 1.0, weights)
            rows.append(_gaussians(centers, weights, grid, resolution) / len(at))
        return MagnonSpectrum(
            energies=grid.copy(), intensity=np.array(rows), lengths=size.copy()
        )


def spin_waves(
    system: System,
    hamiltonian: SpinHamiltonian,
    *,
    spiral: ArrayLike | None = None,
    axis: ArrayLike = (0.0, 0.0, 1.0),
    relax: bool = False,
) -> SpinWaves:
    """The magnons of a magnetic structure in linear spin-wave theory: of a
    ferromagnet, antiferromagnet, ferrimagnet, a canted structure or a spiral.

    Parameters
    ----------
    system : System
        The magnetic cell, with the moments of the structure in Bohr magnetons in
        the column ``magmoms``, (N, 3) float64. Atoms with a zero moment take no
        part.
    hamiltonian : SpinHamiltonian
        The energy of the moments, with every term it has except ``landau``, which
        does not turn them. An ``Exchange`` is given as
        ``SpinHamiltonian(exchange, cutoff)``.
    spiral : array_like of float64, optional
        (3,) the wave vector of a spiral in units of the reciprocal lattice
        vectors: the moments of the cell at the lattice vector R are those of
        ``system`` turned about ``axis`` by 2π q · R. Default none.
    axis : array_like of float64, optional
        (3,) the axis of the turns, of any length. Default z.
    relax : bool, optional
        Turn the moments to the nearest structure at rest first, as where a field
        cants them, or where their directions are rounded. Default False.

    Returns
    -------
    SpinWaves
        The magnons: their energies, bands, density of states, and what neutrons
        see of them.

    Raises
    ------
    InvalidParameter
        If the hamiltonian is no SpinHamiltonian, no atom has a moment or nothing
        acts on one, the moments are not at rest, or the exchange, anisotropy or
        field changes when the moments of a spiral turn, which then needs
        ``spiral_supercell``.
    MissingProperty
        If the system has no column magmoms, or no type although the hamiltonian
        goes by type.
    CalculationFailed
        If ``relax`` does not bring the moments to rest.
    """
    if not isinstance(hamiltonian, SpinHamiltonian):
        raise InvalidParameter("spin_waves needs a SpinHamiltonian")
    wave = None
    if spiral is not None:
        wave = np.array(spiral, dtype=float)
        if wave.shape != (3,) or not np.isfinite(wave).all():
            raise InvalidParameter("spiral must be three finite numbers")
    n = np.array(axis, dtype=float)
    if n.shape != (3,) or not np.isfinite(n).all() or not n.any():
        raise InvalidParameter("axis must be three finite numbers, not all 0")
    return SpinWaves(system, hamiltonian, wave, n / np.linalg.norm(n), bool(relax))
