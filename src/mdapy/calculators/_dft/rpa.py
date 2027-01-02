# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The exact exchange and the correlation energy of the random-phase
approximation of the bands of a self-consistent field: what the host does around
the class Rpa of the GPU part (src/dft/response/rpa.h), in hartree atomic units.

  E_c = sum_q w_q int_0^inf dw / 2 pi [ln det(1 + X(q, iw)) - tr X(q, iw)]
  E_x = -(f_max / 2) / (N Omega) sum_q w_q sum_k nn' min(f, f') sum_G v |rho|^2,

the occupations f between 0 and 1, f_max electrons a band. The smaller of the two
occupations is what the integral of the coupling constant leaves in the exchange
of a metal (Harl, Schimka and Kresse, Phys. Rev. B 81, 115126 (2010)).

At q = 0 the sum of both has the finite term <ln(q.L.q)>, L = 1 + X of the three
first rows less what the wings screen, averaged over the directions of q. An
insulator takes its trace back, so that exchange and correlation are each
converged, and its exchange has the Coulomb interaction cut at the radius of the
sphere of the volume of the N cells (Spencer and Alavi, Phys. Rev. B 77, 193110
(2008)). Of a metal L has the free carriers D / w^2 as well, D what the
transitions between the bands leave of the sum rule, and the exchange has the
Madelung constant of the N cells: the errors of the two then cancel."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import ewald, loader, radial, scf
from . import symmetry as symmetries

# the cutoffs of the response, parts of the largest
SHARES = 1.0 - 0.05 * np.arange(8)
# where the window of the response starts to fall, a part of the cutoff
_FALLS = 0.8
# the frequency in hartree that half of those of a metal lie below
_METAL_SCALE = 0.15
# the lowest gap in hartree for which the scale of the frequencies is made
_LEAST_GAP = 4e-3
# the gap in hartree below which a crystal has none
_LEAST_BETWEEN = 1e-5
# occupations this close to 0 or 1 are those of an insulator
_WHOLE = 1e-6


def frequencies(count: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and weights of an integral from 0 to infinity: those of
    Gauss and Legendre in x of w = scale x / (1 - x)."""
    x, weights = np.polynomial.legendre.leggauss(count)
    x, weights = (x + 1) / 2, weights / 2
    return scale * x / (1 - x), weights * scale / (1 - x) ** 2


def _pair_errors(count: int, scale: float, d: np.ndarray, strength: np.ndarray):
    """The errors of the integrals of ln(1 + x) - x and of ln(1 + x), x =
    4 g d / (d^2 + w^2), which a transition of energy d and strength g gives."""
    w, weights = frequencies(count, scale)
    x = 4 * strength * d / (d**2 + w[:, None] ** 2)
    raised = np.sqrt(d**2 + 4 * strength * d)
    whole = weights / (2 * math.pi) @ np.log1p(x)
    trace = weights / (2 * math.pi) @ x
    return whole - trace - ((raised - d) / 2 - strength), whole - (raised - d) / 2


def frequency_scale(count: int, lowest: float, highest: float) -> float:
    """The scale of frequencies with the smallest largest error of the
    transitions of energies from lowest to highest."""
    d = np.geomspace(max(lowest, _LEAST_GAP), highest, 200)
    strength = 0.1 / (1 + d) ** 2
    scales = np.geomspace(0.01, 10.0, 90)
    worst = [
        max(np.abs(e).max() for e in _pair_errors(count, s, d, strength))
        for s in scales
    ]
    return float(scales[int(np.argmin(worst))])


def window(x: np.ndarray) -> np.ndarray:
    """What is left of the response at a part x of the cutoff: 1 up to 0.8,
    then half a period of a cosine down to 0 at 1."""
    x = np.clip(x, _FALLS, 1.0)
    return 0.5 * (1 + np.cos(math.pi * (x - _FALLS) / (1 - _FALLS)))


def lattice_tail(cell: np.ndarray, mesh: np.ndarray, cutoffs: np.ndarray) -> np.ndarray:
    """(C,) what the cutoffs take away of sum_Q |Q|^-6, Q = q + G over the
    wave vectors of the mesh and the reciprocal lattice, per wave vector: the
    second order of the correlation energy of pairs of electrons that meet."""
    fine = 2 * math.pi * np.linalg.inv(cell).T / np.asarray(mesh)[:, None]
    points = float(np.prod(mesh))
    top = math.sqrt(2 * 4 * float(np.max(cutoffs)))
    reach = np.floor(top * np.linalg.norm(np.linalg.inv(fine), axis=0)).astype(int) + 1
    total = np.zeros(len(cutoffs))
    others = np.stack(
        np.meshgrid(*(np.arange(-r, r + 1) for r in reach[1:]), indexing="ij"), axis=-1
    ).reshape(-1, 2)
    for i in range(-reach[0], reach[0] + 1):
        square = np.square(i * fine[0] + others @ fine[1:]).sum(axis=1)
        square = square[(square > 1e-12) & (square < top * top)]
        for c, cutoff in enumerate(cutoffs):
            far = square[square > 2 * _FALLS * cutoff]
            total[c] += ((1 - window(far / (2 * cutoff)) ** 2) * far**-3.0).sum()
    # beyond, the integral
    beyond = abs(np.linalg.det(cell)) / (2 * math.pi) ** 3 * 4 * math.pi / (3 * top**3)
    return total / points + beyond


def extrapolated(tails: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """The value without a cutoff, of a straight line in the tails, and how
    much it changes when the line goes through the upper half alone."""
    limit = float(np.polyfit(tails, values, 1)[1])
    half = len(tails) // 2
    return limit, abs(limit - float(np.polyfit(tails[:half], values[:half], 1)[1]))


def madelung(cell: np.ndarray, mesh: np.ndarray) -> float:
    """sum'_Q v(Q) / (N Omega) - int d3Q / (2 pi)^3 v(Q) over the wave vectors
    Q = q + G but zero, v = 4 pi / Q^2: twice the energy of a charge of one in
    the N cells with a background that makes them neutral."""
    large = cell * np.asarray(mesh)[:, None]
    return 2 * float(ewald.ewald(large, np.zeros((1, 3)), np.ones(1)))


def coulomb(square: np.ndarray, radius: float | None = None) -> np.ndarray:
    """4 pi / Q^2 of the squares of Q, 0 at Q = 0; with a radius, of the
    interaction 1/r up to there and 0 beyond."""
    zero = square < 1e-12
    v = 4 * math.pi / np.where(zero, 1.0, square)
    if radius is None:
        return np.where(zero, 0.0, v)
    v = v * (1 - np.cos(np.sqrt(square) * radius))
    return np.where(zero, 2 * math.pi * radius**2, v)


def directional_logarithm(tensor: np.ndarray) -> np.ndarray:
    """(...,) ln(q.L.q) of tensors (..., 3, 3), averaged over the directions
    q."""
    z, weights = np.polynomial.legendre.leggauss(24)
    phi = math.pi * (np.arange(24) + 0.5) / 24  # q and -q are the same
    ring = np.sqrt(1 - z**2)
    q = np.stack([
        np.outer(ring, np.cos(phi)), np.outer(ring, np.sin(phi)),
        np.broadcast_to(z[:, None], (len(z), len(phi))),
    ], axis=-1)  # fmt: skip
    along = np.einsum("zpa,...ab,zpb->...zp", q, tensor, q)
    return np.einsum("z,...zp->...", weights / (2 * len(phi)), np.log(along))


@dataclass(frozen=True)
class Mesh:
    """A mesh of wave vectors through Γ and how the operations of the crystal
    and time reversal make them from a few: counts (3,), points (K, 3) their
    indices, and of each the one of its star that is solved (owner, its place
    among those of first), the operation and the sign with k = sign R^T k_first
    + shift."""

    counts: np.ndarray
    points: np.ndarray
    first: np.ndarray
    owner: np.ndarray
    operation: np.ndarray
    sign: np.ndarray
    weights: np.ndarray

    @classmethod
    def of(cls, counts, operations: symmetries.Symmetry) -> "Mesh":
        counts = np.asarray(counts, dtype=np.int64)
        points = np.indices(counts).reshape(3, -1).T
        k = points / counts
        owner, operation, sign = symmetries.star_operations(
            k, operations.k_rotations(), True
        )
        first, place, size = np.unique(owner, return_inverse=True, return_counts=True)
        return cls(counts, points, first, place, operation, sign, size / len(points))

    @property
    def k(self) -> np.ndarray:
        """(K, 3) the wave vectors, fractions of the reciprocal vectors."""
        return self.points / self.counts

    def moved(self, q: int) -> tuple[np.ndarray, np.ndarray]:
        """Of each k the index of k + q and the reciprocal vector by which
        k + q is beyond it, int32."""
        total = self.points + self.points[q]
        shift, inside = np.divmod(total, self.counts)
        index = np.ravel_multi_index(tuple(inside.T), tuple(self.counts))
        return index.astype(np.int32), shift.astype(np.int32)


def image(
    k: np.ndarray, miller: np.ndarray, k_first: np.ndarray, miller_first: np.ndarray,
    rotation: np.ndarray, translation: np.ndarray, sign: float,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The bands of k = sign R^T k_first + G0 from those of k_first, the
    operation x -> R x + t: of each plane wave of k (miller, (n, 3)) the index of
    the plane wave of k_first it comes from, int32, and the phase, complex128; the
    bands of sign -1 are then conjugated."""
    gone = np.rint(k - sign * (rotation.T @ k_first)).astype(np.int64)
    # m = sign R^T m_first - G0
    back = np.rint(np.linalg.inv(rotation.T)).astype(np.int64)
    wanted = (sign * (miller + gone)).astype(np.int64) @ back.T
    low = np.minimum(miller_first.min(axis=0), wanted.min(axis=0))
    span = np.maximum(miller_first.max(axis=0), wanted.max(axis=0)) - low + 1
    keys = np.ravel_multi_index(tuple((miller_first - low).T), tuple(span))
    order = np.argsort(keys)
    sought = np.ravel_multi_index(tuple((wanted - low).T), tuple(span))
    at = np.minimum(np.searchsorted(keys[order], sought), len(keys) - 1)
    source = order[at]
    if len(miller) != len(miller_first) or (keys[source] != sought).any():
        raise ValueError("the image of a wave vector has other plane waves")
    return source.astype(np.int32), np.exp(2j * math.pi * (wanted @ translation))


class Response:
    """The bands of a mesh on the GPU, in the potential of a field."""

    def __init__(
        self, arguments: tuple, cell: np.ndarray, grid: tuple, cutoff: float,
        mesh: Mesh, operations: symmetries.Symmetry, spins: int, comm: Any = None,
        spare: int = 0, real: bool = False,
    ):  # fmt: skip
        """With spare each spin has as many slots more, for wave vectors beyond the
        mesh. With real the bands of Γ, the only wave vector, are real functions, as
        the quasiparticle energies take them."""
        self.__gpu = loader.module()
        self.calls = (self.__gpu.GammaRpa if real else self.__gpu.Rpa)(*arguments)
        self.cell, self.mesh, self.spins, self.comm = cell, mesh, spins, comm
        self.grid, self.cutoff, self.operations = list(grid), cutoff, operations
        self.volume = abs(float(np.linalg.det(cell)))
        self.reciprocal = 2 * math.pi * np.linalg.inv(cell).T
        rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
        self.__own = np.arange(rank, len(mesh.points), size, dtype=np.int32)
        self.__share = (rank, size)
        self.slots = len(mesh.first) + spare  # of each spin
        self.__more = 0  # wave vectors beyond the mesh

    def sum(self, x: np.ndarray) -> np.ndarray:
        """x summed over the processes."""
        if self.comm is None or self.comm.Get_size() == 1:
            return x
        total = np.zeros_like(x)
        self.comm.Allreduce(x, total)
        return total

    def solve(self, keep: int = -1) -> np.ndarray:
        """(S, I, B) the energies of the bands at the irreducible wave
        vectors, as many as the one with the fewest has (of keep, keep)."""
        mesh, k = self.mesh, self.mesh.k
        energies = []
        for s in range(self.spins):
            for i, point in enumerate(mesh.first):
                slot = s * self.slots + i
                energies.append(self.calls.solve(slot, s, k[point].tolist(), keep))
        spheres = [
            self.__gpu.sphere(self.cell, k[i].tolist(), self.cutoff, self.grid)[0]
            for i in mesh.first
        ]
        self.calls.set_mesh(self.slots)
        for i, x in enumerate(k):
            own = mesh.owner[i]
            miller = self.__gpu.sphere(self.cell, x.tolist(), self.cutoff, self.grid)[0]
            source, phase = image(
                x, miller, k[mesh.first[own]], spheres[own],
                self.operations.rotations[mesh.operation[i]],
                self.operations.translations[mesh.operation[i]], mesh.sign[i],
            )  # fmt: skip
            self.calls.add_point(
                x.tolist(), int(own), source, phase, bool(mesh.sign[i] < 0)
            )
        fewest = min(len(e) for e in energies)
        self.highest = max(float(e[-1]) for e in energies)
        # of each spin and irreducible wave vector, all of them
        self.energies = [
            energies[s * len(mesh.first) : (s + 1) * len(mesh.first)]
            for s in range(self.spins)
        ]
        return np.array([e[:fewest] for e in energies]).reshape(
            self.spins, len(mesh.first), fewest
        )

    def beyond(self, k: np.ndarray) -> tuple[int, np.ndarray]:
        """A wave vector beyond the mesh, whose bands are those that the last
        slot of a spin holds when it is used: its index, and the reciprocal
        vector by which k is beyond the point of that index."""
        shift = np.floor(k)
        return self.add(k - shift, self.slots - 1), shift.astype(np.int32)

    def add(
        self, k: np.ndarray, slot: int, first: np.ndarray | None = None,
        operation: int = 0, sign: float = 1.0,
    ) -> int:  # fmt: skip
        """The index of a wave vector k beyond the mesh, whose bands are those of
        a slot of each spin: of k, or of the wave vector first of which k is the
        image by an operation and a sign."""
        miller = self.__gpu.sphere(self.cell, k.tolist(), self.cutoff, self.grid)[0]
        if first is None:
            source = np.arange(len(miller), dtype=np.int32)
            phase = np.ones(len(miller), dtype=complex)
        else:
            source, phase = image(
                k, miller, first,
                self.__gpu.sphere(self.cell, first.tolist(), self.cutoff, self.grid)[0],
                self.operations.rotations[operation],
                self.operations.translations[operation], sign,
            )  # fmt: skip
        self.calls.add_point(k.tolist(), slot, source, phase, bool(sign < 0))
        self.__more += 1
        return len(self.mesh.points) + self.__more - 1

    def occupy(self, occupations: np.ndarray) -> None:
        """The occupations (S, I, B), 0 to 1."""
        for s, of_spin in enumerate(occupations):
            for i, f in enumerate(of_spin):
                self.calls.occupy(s * self.slots + i, np.ascontiguousarray(f))

    def exchange(self, full: float, radius: float | None) -> float:
        """The exact exchange per cell but for the Madelung constant, full
        electrons in a band, of the interaction cut at a radius."""
        mesh = self.mesh
        total = 0.0
        for i, q in enumerate(mesh.first):
            second, shift = mesh.moved(q)
            own = self.__own
            squares = sum(
                self.calls.exchange(s, own, second[own], shift[own])
                for s in range(self.spins)
            )
            axes = [np.rint(np.fft.fftfreq(n, 1 / n)) for n in squares.shape]
            g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1) + mesh.k[q]
            v = coulomb(np.square(g @ self.reciprocal).sum(axis=-1), radius)
            total += mesh.weights[i] * float((v * squares).sum())
        count = len(mesh.points)
        total = float(self.sum(np.array([total]))[0])
        return -0.5 * full * total / (count * self.volume)

    def correlation(
        self, full: float, cutoffs: np.ndarray, w: np.ndarray, weights: np.ndarray,
        metal: bool, curvature: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:  # fmt: skip
        """The correlation energy per cell for each cutoff of the response,
        with its part of q = 0: ``energies`` (C,), ``dielectric`` and ``bare``
        (F, 3, 3) with and without the local fields, and ``plasma`` (3, 3), the
        squared plasma frequency of the free carriers; ``rest`` (C,) the
        energies without the part of q = 0 of the sum of both, and ``heads``
        (C, F, 3, 3) the tensors that it takes."""
        mesh, count = self.mesh, len(self.mesh.points)
        scale = 2 * full / (count * self.volume)
        rank, size = self.__share
        mine = np.arange(rank, len(w), size, dtype=np.int32)
        out = {
            "energies": np.zeros(len(cutoffs)),
            "rest": np.zeros(len(cutoffs)),
            "plasma": np.zeros((3, 3)),
        }
        for i, q in enumerate(mesh.first):
            zero = not mesh.points[q].any()
            miller, kinetic, _, _ = self.__gpu.sphere(
                self.cell, mesh.k[q].tolist(), float(max(cutoffs)), self.grid
            )
            order = np.argsort(kinetic, kind="stable")
            order = order[kinetic[order] > 1e-12]
            miller, kinetic = np.ascontiguousarray(miller[order]), kinetic[order]
            self.calls.begin(miller, 1 / np.sqrt(2 * kinetic), w, zero)
            second, shift = mesh.moved(q)
            for s in range(self.spins):
                self.calls.add(
                    s, self.__own, second[self.__own], shift[self.__own], scale
                )
            if size > 1:
                self.calls.set_matrices(self.sum(self.calls.matrices()))
            counts = np.array([(kinetic < c).sum() for c in cutoffs], dtype=np.int32)
            left = np.sqrt(window(kinetic / np.asarray(cutoffs)[:, None]))
            found = self.calls.determinants(counts, left, mine)
            logarithm, trace = np.zeros((2, len(cutoffs), len(w)))
            logarithm[:, mine], trace[:, mine] = found[0], found[1]
            part = self.sum(logarithm - trace)
            share = mesh.weights[i] * weights / (2 * math.pi)
            out["rest"] += part @ share
            if zero:
                head, bare = np.zeros((2, len(cutoffs), len(w), 3, 3))
                head[:, mine], bare[:, mine] = found[2], found[3]
                head, bare = self.sum(head), self.sum(bare)
                inner = head
                if metal:
                    left_over = curvature - self.sum(self.calls.transitions.copy())
                    values, vectors = np.linalg.eigh(0.5 * (left_over + left_over.T))
                    out["plasma"] = (vectors * np.maximum(values, 0.0)) @ vectors.T
                    inner = head + out["plasma"] / w[:, None, None] ** 2
                part += directional_logarithm(inner)
                if not metal:
                    part -= np.trace(bare, axis1=2, axis2=3) / 3
                out["dielectric"], out["bare"] = head[0], bare[0] + np.eye(3)
                out["heads"] = head
            out["energies"] += part @ share
        return out

    def curvature(self, full: float) -> np.ndarray:
        """(3, 3) the sum of the sum rule of the squared plasma frequency:
        4 pi / Omega of the second derivatives of H by k in the bands."""
        mesh, total = self.mesh, np.zeros((3, 3))
        for s in range(self.spins):
            for i, point in enumerate(mesh.first):
                slot = s * self.slots + i
                total += mesh.weights[i] * self.calls.curvature(
                    slot, s, mesh.k[point].tolist()
                )
        total = symmetries.tensor(self.operations, total)
        return 4 * math.pi * full / self.volume * total


def densities(
    ground: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """On the grid of a field the densities of its electrons (S, n1, n2, n3),
    the charge of the cores for the exchange and correlation (n1, n2, n3), None
    without one, and the local part of the pseudopotentials (n1, n2, n3)."""
    gpu = loader.module()
    cell = np.ascontiguousarray(ground["cell"], dtype=float)
    grid, cutoff = list(ground["grid"]), ground["density_cutoff"]
    density = np.ascontiguousarray(ground["density"], dtype=float)
    density = density.reshape(-1, *grid)
    miller, _, _, _ = gpu.sphere(cell, [0.0, 0.0, 0.0], cutoff, grid)
    miller = np.ascontiguousarray(miller, dtype=np.int32)
    kinds = np.ascontiguousarray(ground["kinds"], dtype=np.int32)
    index = tuple(np.mod(miller, grid).T)

    def on_grid(factors):
        box = np.zeros(grid, dtype=complex)
        box[index] = gpu.structure_sum(
            miller, np.ascontiguousarray(ground["positions"], dtype=float), kinds,
            np.ones(len(kinds)), np.ascontiguousarray(factors),
        )  # fmt: skip
        return np.ascontiguousarray(np.fft.ifftn(box).real * box.size)

    local, core, _ = scf.form_factors(cell, ground["pseudos"], miller)
    return density, None if core is None else on_grid(core), on_grid(local)


def field(ground: dict[str, Any], functional: str) -> tuple[np.ndarray, float]:
    """The potential of the bands (S, n1, n2, n3) of a field without the
    nonlocal part, and the exchange-correlation energy of its valence density
    without that of the cores."""
    gpu = loader.module()
    cell = np.ascontiguousarray(ground["cell"], dtype=float)
    cutoff = ground["density_cutoff"]
    density, core, local = densities(ground)
    potential, _ = gpu.potentials(cell, cutoff, functional, density, core)
    _, (_, semilocal, _) = gpu.potentials(cell, cutoff, functional, density)
    return np.ascontiguousarray(potential + local), float(semilocal)


def _occupied(
    energies: np.ndarray, weights: np.ndarray, electrons: float, full: float,
    smearing: str, sigma: float,
) -> tuple[np.ndarray, bool, float]:  # fmt: skip
    """The occupations (S, I, B) of the bands, 0 to 1, whether they are those
    of a metal, and the Fermi level."""
    spins, points, bands = energies.shape
    f, level = loader.module().occupy(
        np.ascontiguousarray(energies.reshape(-1, bands)), np.tile(weights, spins),
        electrons, full, smearing, sigma,
    )[:2]  # fmt: skip
    f = np.asarray(f).reshape(spins, points, bands)
    metal = bool((np.minimum(f, 1 - f) > _WHOLE).any())
    if metal:
        return f, True, float(level)
    f = np.rint(f)
    held = f.sum(axis=2)
    gap = energies[f == 0].min() - energies[f > 0].max()
    if np.ptp(held, axis=1).any() or gap < _LEAST_BETWEEN:
        raise ValueError(
            'the bands have no gap at the Fermi level: smearing="fermi-dirac" or '
            '"gaussian" takes a metal'
        )
    return f, False, float(level)


@dataclass(frozen=True)
class Crystal:
    """What the bands of a field need on the GPU: the arguments of Rpa, the
    operations of the crystal, the spins, the electrons of a full band and those
    of the cell, and the exchange-correlation energy of the valence density."""

    arguments: tuple
    grid: tuple
    cutoff: float
    operations: symmetries.Symmetry
    spins: int
    full: float
    electrons: float
    semilocal: float
    comm: Any = None

    @classmethod
    def of(
        cls, ground: dict[str, Any], functional: str, cutoff: float, comm: Any,
        kernels: str,
    ) -> "Crystal":  # fmt: skip
        cell = np.ascontiguousarray(ground["cell"], dtype=float)
        volume = abs(float(np.linalg.det(cell)))
        pseudos, kinds = ground["pseudos"], np.asarray(ground["kinds"])
        spins = 2 if ground["spins"] == 2 else 1
        if ground["symmetric"]:
            operations = symmetries.operations(
                cell, ground["positions"], kinds, ground["moments"]
            )
        else:
            operations = symmetries.identity(len(kinds))
        potential, semilocal = field(ground, functional)
        qmax = math.sqrt(2 * cutoff) + 1.0
        arguments = (
            cell, list(ground["grid"]), cutoff,
            [radial.projector_table(pp, qmax, volume) for pp in pseudos],
            [[p.angular for p in pp.projectors] for pp in pseudos],
            [np.ascontiguousarray(pp.dij, dtype=float) for pp in pseudos], radial.DQ,
            np.ascontiguousarray(ground["positions"], dtype=float),
            np.ascontiguousarray(kinds, dtype=np.int32), potential, kernels,
        )  # fmt: skip
        electrons = float(sum(pseudos[i].valence for i in kinds))
        return cls(
            arguments, tuple(ground["grid"]), cutoff, operations, spins, 2.0 / spins,
            electrons, semilocal, comm,
        )  # fmt: skip

    def bands(self, counts, spare: int = 0, real: bool = False) -> "Response":
        """The bands of a mesh, not yet solved."""
        return Response(
            self.arguments, self.arguments[0], self.grid, self.cutoff,
            Mesh.of(counts, self.operations), self.operations, self.spins, self.comm,
            spare, real,
        )  # fmt: skip


def energy(
    ground: dict[str, Any], functional: str, cutoff: float, mesh, exchange_mesh=None,
    response_cutoff: float | None = None, count: int = 16, smearing: str = "fixed",
    sigma: float = 0.0, comm: Any = None, kernels: str = "mdapy",
) -> dict[str, Any]:  # fmt: skip
    """The exact exchange and the correlation energy of the random-phase
    approximation of the field ground (DFT._fixed_density), hartree per cell.
    cutoff: of the plane waves of the bands; response_cutoff: the largest of the
    response, half of it by default. A ValueError says what does not go."""
    gpu = loader.module()
    cell = np.ascontiguousarray(ground["cell"], dtype=float)
    volume = abs(float(np.linalg.det(cell)))
    crystal = Crystal.of(ground, functional, cutoff, comm, kernels)
    spins, full, electrons = crystal.spins, crystal.full, crystal.electrons

    largest = cutoff / 2 if response_cutoff is None else response_cutoff
    cutoffs = largest * SHARES
    mesh = np.asarray(mesh, dtype=np.int64)
    bands = crystal.bands(mesh)
    _check_memory(gpu, volume, cutoff, largest, spins * len(bands.mesh.first), count)
    energies = bands.solve()
    f, metal, _ = _occupied(
        energies, bands.mesh.weights, electrons, full, smearing, sigma
    )
    bands.occupy(f)
    curvature = None
    if metal:
        if exchange_mesh is not None and (np.asarray(exchange_mesh) != mesh).any():
            raise ValueError(
                "the exchange of a metal takes the mesh of its correlation, whose "
                "errors then cancel: give no exchange_mesh"
            )
        finer = mesh
        scale, curvature = _METAL_SCALE, bands.curvature(full)
        exchange = bands.exchange(full, None) + 0.5 * electrons * madelung(cell, mesh)
    else:
        held = f.sum(axis=2).astype(int)
        filled = np.arange(energies.shape[2]) < held[..., None]
        gap = energies[~filled].min() - energies[filled].max()
        lowest = energies.min()
        scale = frequency_scale(count, float(gap), float(bands.highest - lowest))
        finer = 2 * mesh if exchange_mesh is None else np.asarray(exchange_mesh)
        finer = finer.astype(np.int64)
        fine = bands
        if (finer != mesh).any():
            fine = crystal.bands(finer)
            keep = int(held.max())
            fine.solve(keep)
            points = len(fine.mesh.first)
            fine.occupy(
                np.broadcast_to(
                    (np.arange(keep) < held[:, :1, None]).astype(float),
                    (spins, points, keep),
                )
            )
        radius = (3 * len(fine.mesh.points) * volume / (4 * math.pi)) ** (1 / 3)
        exchange = fine.exchange(full, radius)
    w, weights = frequencies(count, scale)
    found = bands.correlation(full, cutoffs, w, weights, metal, curvature)
    limit, error = extrapolated(lattice_tail(cell, mesh, cutoffs), found["energies"])
    return {
        "exchange": exchange,
        "correlation": limit,
        "error": error,
        "semilocal": crystal.semilocal,
        "cutoffs": cutoffs,
        "correlations": found["energies"],
        "frequencies": w,
        "weights": weights,
        "rest": found["rest"],
        "heads": found["heads"],
        "dielectric": found["dielectric"],
        "bare": found["bare"],
        "plasma": found["plasma"],
        "metal": metal,
        "mesh": mesh.astype(np.int32),
        "exchange_mesh": finer.astype(np.int32),
        "bands": int(energies.shape[2]),
    }


def _check_memory(
    gpu: Any, volume: float, cutoff: float, largest: float, points: int, count: int,
    extra: int = 0, real: bool = False,
) -> None:  # fmt: skip
    """Refuses a system whose bands and response, with extra rows beside its
    components, do not fit the GPU."""
    need, free, waves = _memory(
        gpu, volume, cutoff, largest, points, count, extra, real
    )
    if need > free:
        raise ValueError(
            f"all {waves:.0f} bands of {points} wave vectors and their response take "
            f"about {need / 1e9:.1f} GB, and the GPU has {free / 1e9:.1f} GB: a smaller "
            "cell, encut or mesh, or a GPU with more memory"
        )


def _memory(
    gpu: Any, volume: float, cutoff: float, largest: float, points: int, count: int,
    extra: int = 0, real: bool = False,
) -> tuple[float, float, float]:  # fmt: skip
    """The bytes that these take, half of it as real numbers, those that are free,
    and the plane waves of a wave vector."""
    waves = volume * (2 * cutoff) ** 1.5 / (6 * math.pi**2)
    response = volume * (2 * largest) ** 1.5 / (6 * math.pi**2) + extra
    need = (8.0 if real else 16.0) * (
        waves**2 * (points + 4) + response**2 * (count + 2)
    ) + 2e9
    memory = gpu.memory()
    return need, memory["free"] + memory["reserved"] - memory["in_use"], waves
