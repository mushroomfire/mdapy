# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The inverse dielectric function at a wave vector Q and real frequencies, of
the bands of a self-consistent field: what the host does around the spectrum of
the class Rpa of the GPU part (src/dft/response/rpa.h), in hartree atomic units.

  1 / eps(Q, z) = 1 + 4 pi / Q^2 chi_00(Q, z),  chi = (1 - chi0 K)^-1 chi0,
  chi0(z) = sum_j A(E_j) [1 / (z - E_j) - 1 / (z + E_j)],  z = w + i eta,

K the Coulomb interaction and, but in the random-phase approximation, the kernel
of exchange and correlation; the component 0 is that of Q itself. All bands of
the plane waves take part. The electrons are those of the mesh: a pair counts
f_n (1 - f_n') from k to k + Q, which needs no wave vector beyond the mesh where Q
joins two of its own, and solves the bands at k + Q where it does not."""

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import loader, rpa
from . import symmetry as symmetries
from .augmented import Augmented

# nodes of the spectrum for each width eta, up to a few widths beyond the
# highest frequency; from there they part by this share of their distance
_NODES_PER_WIDTH = 20
_WIDTHS_BEYOND = 5.0
_SHARE = 0.02
# how far Q may be from joining two wave vectors of the mesh, in their steps
_ON_MESH = 1e-5
# the lowest density of a spin, 1/bohr^3, at which the kernel of exchange and
# correlation, which grows as its power -2/3, is still one for plane waves
LEAST_DENSITY = 1e-5
# the highest transition may lie this much beyond those of the mesh, a part
_BEYOND = 1.2
# bytes of the response of the frequencies worked on together
_BLOCK = 2.5e8


def nodes(top: float, eta: float, highest: float) -> np.ndarray:
    """The energies, ascending from 0 to beyond highest, between which the
    transitions are shared, for frequencies up to top and a width eta."""
    step = eta / _NODES_PER_WIDTH
    fine = step * np.arange(math.ceil((top + _WIDTHS_BEYOND * eta) / step) + 1)
    far, gap = [fine[-1]], fine[-1] - top
    while far[-1] <= highest:
        far.append(far[-1] + max(step, _SHARE * gap))
        gap = far[-1] - top
    return np.concatenate([fine, far[1:]])


def mesh_of(
    ground: dict[str, Any], q: np.ndarray, lengths: np.ndarray, spacing: float
) -> np.ndarray:
    """(3,) the counts of the coarsest mesh whose neighbours along the
    reciprocal vectors, of these lengths, are at most spacing apart, which keeps
    the symmetry of the crystal, and in which every q (Q, 3) joins two points
    where up to half as many more along a vector do that."""
    counts = np.maximum(1, np.ceil(lengths / spacing - 1e-9)).astype(np.int64)
    coupled = np.eye(3, dtype=bool)
    if ground["symmetric"]:
        rotations = symmetries.operations(
            ground["cell"], ground["positions"], np.asarray(ground["kinds"]),
            ground["moments"],
        ).k_rotations()  # fmt: skip
        coupled |= (np.abs(rotations) > 1e-8).any(axis=0)
    coupled = np.linalg.matrix_power((coupled | coupled.T).astype(np.int64), 2) > 0
    for axis in range(3):
        together = coupled[axis]
        if axis > int(np.argmax(together)):  # done with an axis before
            continue
        least = int(counts[together].max())
        tried = np.arange(least, least + least // 2 + 1)
        off = q[:, together, None] * tried
        fits = np.abs(off - np.rint(off)).max(axis=(0, 1)) < _ON_MESH
        counts[together] = tried[np.argmax(fits)]  # the first where none fits
    return counts


def group_of(
    q: np.ndarray, mesh: rpa.Mesh, rotations: np.ndarray, itself: bool = False
) -> tuple[list[tuple[int, float]], np.ndarray, np.ndarray]:
    """What the operations that keep q, modulo the reciprocal lattice or itself, and
    those that reverse it with time reversal make of a mesh: these, as pairs of
    an index and a sign, the points of which every other is an image, and how
    many each stands for."""
    counts = mesh.counts
    images, kept = [], []
    for i, r in enumerate(rotations):
        for sign in (1.0, -1.0):
            moved = sign * (r.T @ q) - q
            if np.abs(moved - (0 if itself else np.rint(moved))).max() > 1e-8:
                continue
            k = sign * (mesh.points * (1.0 / counts) @ r) * counts
            inside = np.rint(k).astype(np.int64)
            if np.abs(k - inside).max() > 1e-6:  # a mesh of less symmetry
                continue
            kept.append((i, sign))
            images.append(np.ravel_multi_index(tuple((inside % counts).T), counts))
    first, size = np.unique(np.min(images, axis=0), return_counts=True)
    return kept, first, size


def _moved(
    q: np.ndarray, miller: np.ndarray, operations: Any, index: int, sign: float
) -> tuple[np.ndarray, np.ndarray]:
    """Of an operation and sign (group_of) the components from which those of
    miller come, and the phases they get."""
    place = {tuple(m): i for i, m in enumerate(miller.tolist())}
    back = np.linalg.inv(operations.rotations[index].T)
    came = np.rint(sign * (miller + q) @ back.T - q).astype(np.int64)
    source = np.array([place[tuple(m)] for m in came.tolist()])
    return source, np.exp(2j * math.pi * (came @ operations.translations[index]))


def symmetrized(
    x: np.ndarray, q: np.ndarray, miller: np.ndarray, kept: list, operations: Any
) -> np.ndarray:
    """The mean over the operations kept (group_of) of what they make of a
    response x (W, n, n) between the components miller of q."""
    total = np.zeros_like(x)
    for index, sign in kept:
        source, phase = _moved(q, miller, operations, index, sign)
        part = x[:, source][:, :, source]
        if sign < 0:  # the conjugate of a Hermitian spectrum
            part, phase = part.transpose(0, 2, 1), phase.conj()
        total += part * np.outer(phase, phase.conj())
    return total / len(kept)


@dataclass(frozen=True)
class Invariants:
    """What of a response the beam can reach: the combinations of its rows that
    the operations kept leave as they leave the beam, a response being the mean
    over them. vectors (n, m) are an orthonormal basis of these, the beam, a sum
    of rows, the first; reverse (m, m) what time reversal with an operation makes
    of them, or None."""

    vectors: np.ndarray
    reverse: np.ndarray | None

    @classmethod
    def of(
        cls, q: np.ndarray, miller: np.ndarray, kept: list, operations: Any,
        turns: list, beam: list,
    ) -> "Invariants":  # fmt: skip
        """Of the operations kept, each of which keeps the beam, with the
        matrices turns (Augmented.turns) of the rows after the components miller
        of q."""
        n = len(miller)
        rows = n + len(turns[0])
        mean = np.zeros((rows, rows), dtype=complex)
        reverse = None
        for (index, sign), turn in zip(kept, turns):
            source, phase = _moved(q, miller, operations, index, sign)
            matrix = np.zeros((rows, rows), dtype=complex)
            matrix[np.arange(n), source] = phase if sign > 0 else phase.conj()
            matrix[n:, n:] = turn
            matrix /= matrix[beam[0], beam[0]]  # the beam itself stays
            if sign > 0:
                mean += matrix
            else:
                reverse = matrix
        mean /= sum(sign > 0 for _, sign in kept)
        values, vectors = np.linalg.eigh(0.5 * (mean + mean.conj().T))
        found = vectors[:, values > 0.5]  # 0 or 1
        first = np.zeros((rows, 1), dtype=complex)
        first[beam] = 1 / math.sqrt(len(beam))
        rest = found - first @ (first.conj().T @ found)
        u, _, _ = np.linalg.svd(rest, full_matrices=False)
        basis = np.hstack([first, u[:, : found.shape[1] - 1]])
        if reverse is not None:
            reverse = basis.conj().T @ reverse @ basis.conj()
        return cls(basis, reverse)

    def reduced(self, x: np.ndarray) -> np.ndarray:
        """(W, m, m) the mean over the operations of a response x (W, n, n)
        between these."""
        x = self.vectors.conj().T @ x @ self.vectors
        if self.reverse is None:
            return x
        back = self.reverse @ x.transpose(0, 2, 1) @ self.reverse.conj().T
        return 0.5 * (x + back)


def screened(x: np.ndarray, kernel: np.ndarray, zero: int) -> np.ndarray:
    """(W,) the component zero of the response of the whole
    density to a potential on both spins: x (S, W, n, n) of each spin alone,
    kernel (S n, S n) between them."""
    spins, count, n, _ = x.shape
    product = np.concatenate(
        [x[s] @ kernel[s * n : (s + 1) * n] for s in range(spins)], axis=1
    )
    right = np.concatenate([x[s][:, :, zero] for s in range(spins)], axis=1)
    found = np.linalg.solve(np.eye(spins * n) - product, right[:, :, None])[:, :, 0]
    return found.reshape(count, spins, n)[:, :, zero].sum(axis=1)


def _occupations(energies: np.ndarray, level: float, smearing: str, sigma: float):
    """The occupations at a Fermi level, 0 to 1."""
    x = (energies - level) / sigma
    if smearing == "gaussian":
        return 0.5 * np.array([math.erfc(y) for y in x])
    return 1 / (1 + np.exp(np.clip(x, -700, 700)))


def _kernel(
    ground: dict[str, Any], functional: str, q: np.ndarray, miller: np.ndarray,
    kernels: str,
) -> np.ndarray:  # fmt: skip
    """(S n, S n) the kernel of exchange and correlation between the
    components of q, of each spin. A ValueError where a density vanishes."""
    density, core, _ = rpa.densities(ground)
    spins = len(density)
    least = [float(n.min()) for n in density + (0 if core is None else core / spins)]
    if spins == 1:
        least = [least[0] / 2]
    if min(least) < LEAST_DENSITY:
        spin = ("up", "down")[int(np.argmin(least))]
        which = f"of the electrons with spin {spin} " if spins == 2 else ""
        raise ValueError(
            f"the density {which}falls to almost zero in the cell, where the "
            'adiabatic kernel has no limit: kernel="rpa" takes such a system'
        )
    return loader.module().exchange_correlation_kernel(
        np.ascontiguousarray(ground["cell"], dtype=float), ground["density_cutoff"],
        functional, density, core, q.tolist(), miller, kernels=kernels,
    ).T  # fmt: skip


def _on_grid(v: np.ndarray, grid: tuple) -> np.ndarray:
    """The functions v (S, n1, n2, n3) on a coarser grid, without the
    components that it does not hold."""
    parts = np.fft.fftn(v, axes=(1, 2, 3))
    for axis, count in enumerate(grid, 1):
        waves = np.rint(np.fft.fftfreq(count, 1 / count)).astype(int)
        parts = np.take(parts, waves % v.shape[axis], axis=axis)
        if count % 2 == 0:  # the one of two signs
            parts[(slice(None),) * axis + (count // 2,)] = 0
    scale = np.prod(grid) / np.prod(v.shape[1:])
    return np.ascontiguousarray(np.fft.ifftn(parts, axes=(1, 2, 3)).real * scale)


def _augmented(
    crystal: rpa.Crystal, ground: dict[str, Any], functional: str, adiabatic: bool,
    kernels: str,
) -> tuple[rpa.Crystal, Augmented]:  # fmt: skip
    """The augmentation of a field of ultrasoft pseudopotentials or PAW, and
    the crystal with its potential on a grid of the bands."""
    arguments = list(crystal.arguments)
    cell, cutoff, potential = arguments[0], crystal.cutoff, arguments[9]
    found = Augmented.of(
        ground, functional, potential, "adiabatic" if adiabatic else "rpa", kernels
    )
    grid = tuple(loader.module().fft_grid(cell, 4 * cutoff))
    if all(a <= b for a, b in zip(grid, crystal.grid)):
        arguments[1], arguments[9] = list(grid), _on_grid(potential, grid)
        crystal = replace(crystal, arguments=tuple(arguments), grid=grid)
    return crystal, found


def inverse_dielectric(
    ground: dict[str, Any], functional: str, cutoff: float, mesh: np.ndarray,
    q: np.ndarray, w: np.ndarray, eta: float, response_cutoff: float,
    adiabatic: bool = True, smearing: str = "fixed", sigma: float = 0.0,
    comm: Any = None, kernels: str = "mdapy",
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """1 / eps(Q, w + i eta) of wave vectors q (Q, 3), fractions of the
    reciprocal vectors, (Q, W) complex, and the electrons of the cell that the
    transitions count by the sum rule, (Q,). A ValueError says what does not
    go."""
    gpu = loader.module()
    crystal = rpa.Crystal.of(ground, functional, cutoff, comm, kernels)
    augmented = None
    if any(pp.ultrasoft for pp in ground["pseudos"]):
        crystal, augmented = _augmented(crystal, ground, functional, adiabatic, kernels)
    extra = 0 if augmented is None else augmented.extra
    cell, operations = crystal.arguments[0], crystal.operations
    spins, full = crystal.spins, crystal.full
    volume = abs(float(np.linalg.det(cell)))
    reciprocal = 2 * math.pi * np.linalg.inv(cell).T
    steps = q * mesh
    joins = np.abs(steps - np.rint(steps)).max(axis=1) < _ON_MESH
    bands = crystal.bands(mesh, spare=int(not joins.all()))
    if augmented is not None:
        bands.calls.set_augmentation(
            augmented.overlaps, augmented.strengths, augmented.left, augmented.right
        )
    points = len(bands.mesh.points)
    length = np.linalg.norm(q @ reciprocal, axis=1)
    if (0.5 * length**2 > response_cutoff).any():
        raise ValueError(
            "a wave vector lies beyond the cutoff of the response: a larger cutoff "
            "takes it"
        )
    around = len(nodes(float(w.max()), eta, 2 * cutoff))
    rpa._check_memory(
        gpu, volume, cutoff, response_cutoff, spins * bands.slots, around, extra
    )
    energies = bands.solve()
    f, metal, level = rpa._occupied(
        energies, bands.mesh.weights, crystal.electrons, full, smearing, sigma
    )
    bands.occupy(f)
    held = f[:, 0].sum(axis=1).round().astype(int)
    energy = nodes(float(w.max()), eta, _BEYOND * float(bands.highest - energies.min()))
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    z = w + 1j * eta
    inverse = np.empty((len(q), len(w)), dtype=complex)
    counted = np.empty(len(q))

    for i, wave in enumerate(q):
        if joins[i]:
            at = np.rint(steps[i]).astype(np.int64) % mesh
            index = int(np.ravel_multi_index(tuple(at), tuple(mesh)))
            first_zone = bands.mesh.k[index]
            second, shift = bands.mesh.moved(index)
        else:
            first_zone = wave - np.floor(wave)
        zero = np.rint(wave - first_zone).astype(np.int64)
        # the row of the beam is that of its own wave vector alone
        kept, first, star = group_of(
            wave if extra else first_zone, bands.mesh, operations.rotations, extra > 0
        )
        mine = np.arange(rank, len(first), size)
        first, star = first[mine].astype(np.int32), star[mine].astype(float)
        scale = full / (points * volume) * star
        if not joins[i]:
            beyond = [bands.beyond(bands.mesh.k[k] + first_zone) for k in first]
            second = np.array([b[0] for b in beyond], dtype=np.int32)
            shift = np.array([b[1] for b in beyond], dtype=np.int32).reshape(-1, 3)
        else:
            second, shift = second[first], shift[first]
        miller, kinetic, _, _ = gpu.sphere(
            cell, first_zone.tolist(), response_cutoff, list(crystal.grid)
        )
        miller = np.ascontiguousarray(miller)
        head = int(np.flatnonzero((miller == zero).all(axis=1))[0])
        coulomb = np.diag(2 * math.pi / kinetic)
        kernel = np.tile(coulomb, (spins, spins)).astype(complex)
        if adiabatic:
            kernel += _kernel(ground, functional, first_zone, miller, kernels)
        pairs, beam, weight = None, head, 1

        def mean(x, wave=first_zone, miller=miller, kept=kept):
            return symmetrized(x, wave, miller, kept, operations)

        if augmented is not None:
            pairs = augmented.rows(first_zone, miller, head)
            kernel = augmented.kernel(kernel, spins)
        if extra:
            turns = augmented.turns(first_zone, zero, kept, operations)
            # the density of the beam, a sum of two rows
            of = [head, len(miller) + extra - 1]
            invariants = Invariants.of(first_zone, miller, kept, operations, turns, of)
            v = np.kron(np.eye(spins), invariants.vectors)
            kernel = v.conj().T @ kernel @ v
            beam, weight, mean = 0, len(of), invariants.reduced
        rows = max(1, int(_BLOCK / (16 * (len(miller) + extra) ** 2)))
        blocks = [slice(a, a + rows) for a in range(0, len(w), rows)]
        parts = [[] for _ in blocks]
        moment = 0.0
        for s in range(spins):
            if augmented is None:
                bands.calls.begin_spectrum(miller, energy)
            else:
                bands.calls.begin_spectrum(miller, energy, pairs)
            if joins[i]:
                bands.calls.add_spectrum(s, first, second, shift, scale)
            else:
                slot = (s + 1) * bands.slots - 1
                for j, k in enumerate(first):
                    point = bands.mesh.k[k] + first_zone
                    found = bands.calls.solve(
                        slot, s, (point - np.floor(point)).tolist()
                    )
                    f_beyond = (
                        _occupations(found, level, smearing, sigma)
                        if metal
                        else (np.arange(len(found)) < held[s]).astype(float)
                    )
                    bands.calls.occupy(slot, f_beyond)
                    one = slice(j, j + 1)
                    bands.calls.add_spectrum(
                        s, first[one], second[one], shift[one], scale[one]
                    )
            if size > 1:
                bands.calls.set_matrices(bands.sum(bands.calls.matrices()))
            moments = bands.calls.combine(energy[None].astype(complex))
            moment += weight * float(
                mean(moments.transpose(0, 2, 1))[0, beam, beam].real
            )
            for part, block in zip(parts, blocks):
                factors = 1 / (z[block, None] - energy) - 1 / (z[block, None] + energy)
                part.append(mean(bands.calls.combine(factors).transpose(0, 2, 1)))
        for part, block in zip(parts, blocks):
            chi = weight * screened(np.array(part), kernel, beam)
            inverse[i, block] = 1 + 4 * math.pi / length[i] ** 2 * chi
        counted[i] = 2 * volume / length[i] ** 2 * moment
    return inverse, counted
